// The GPU packer and PilotProxy kernels are compared with CPU references for the
// packed samples, row sums, fine powers, and the fine decision v3 statistic. The fine
// powers are checked against the vendored fixed-point FFT reference, and the statistic
// against a C++ port of fine_stat_v3 from pilot-proxy. The pipeline and metadata tests
// are in tests/test_pilotproxy_integration.py.

#include "Config.hpp"                     // for Config
#include "Stage.hpp"                      // for Stage
#include "StageFactory.hpp"               // for REGISTER_KOTEKAN_STAGE
#include "bufferContainer.hpp"            // for bufferContainer
#include "cudaPilotProxyPacker.hpp"       // for launch_pilotproxy_pack, cpu_pilotproxy_pack
#include "cudaUtils.hpp"                  // for CHECK_CUDA_ERROR
#include "cuda_runtime.h"                 // for cudaMalloc, cudaMemcpy, ...
#include "errors.h"                       // for TEST_PASSED
#include "kotekanLogging.hpp"             // for FATAL_ERROR, INFO
#include "pilotproxy/pilotproxy_core.hpp" // for PilotProxyCore, pilotproxy_core

// The frozen fxfft256 v1 reference transform (vendored C source) is compiled into
// this translation unit without its standalone file harness. The vendored
// reference library keeps its own copy internal.
#define FXFFT256_REF_NO_MAIN
#include "pilotproxy/fxfft256_ref.c"

#include <algorithm>  // for max, nth_element
#include <array>      // for array
#include <cstddef>    // for ptrdiff_t
#include <cstdint>    // for uint64_t, int32_t, int8_t, uint8_t
#include <functional> // for function
#include <random>     // for mt19937_64
#include <string>     // for string
#include <vector>     // for vector

using kotekan::bufferContainer;
using kotekan::Config;

namespace {

constexpr int NUM_TERMS = 3;   // target, lower reference, upper reference
constexpr int FINE_BINS = 256; // frozen fxfft256 v1 output bins

////////////////////////////////////////////////////////////////////////////////
// CPU model of the fine reduction. The frozen fxfft256 v1 transform is applied to
// the row sums of each stream, and the powers are summed over feeds exactly in
// uint64. The row sums follow the PilotProxy_Compute_RowSums_I32 layout of
// term-major, stream-major rows with interleaved re and im int32 values.

void cpu_fine_powers(const std::vector<std::int32_t>& row_sums, const int num_streams,
                     const int windows_per_stream,
                     std::vector<std::uint64_t>& fine_powers_out /* [3][256] */) {
    if (windows_per_stream != FX_NIN)
        FATAL_ERROR_NON_OO("cpu_fine_powers requires the frozen window count {:d}", FX_NIN);
    fine_powers_out.assign(std::size_t(NUM_TERMS) * FINE_BINS, 0);
    const std::ptrdiff_t rows = std::ptrdiff_t(num_streams) * windows_per_stream;
    std::int32_t in[FX_NIN][2];
    std::int32_t out[FX_N][2];
    for (int term = 0; term < NUM_TERMS; ++term) {
        for (int s = 0; s < num_streams; ++s) {
            for (int w = 0; w < windows_per_stream; ++w) {
                const std::ptrdiff_t m = std::ptrdiff_t(s) * windows_per_stream + w;
                const std::ptrdiff_t base = (std::ptrdiff_t(term) * rows + m) * 2;
                in[w][0] = row_sums[base + 0];
                in[w][1] = row_sums[base + 1];
            }
            fxfft256(in, out);
            for (int bin = 0; bin < FX_N; ++bin) {
                const std::int64_t re = out[bin][0], im = out[bin][1];
                fine_powers_out[std::size_t(term) * FINE_BINS + bin] +=
                    std::uint64_t(re * re + im * im);
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
// C++ port of the pilot-proxy fine decision v3 statistic (fine_stat_v3 in
// src/pilot_proxy/fine_decision.py), with num[bin] = 2 S_target[bin] and
// den[bin] = S_lo[bin] + S_up[bin]: n_peak is the largest num over all 256 bins,
// and d_rho the den of zero-based rank 63 over the 128 even bins, zeros included.

constexpr int V3_RANK = 63;

std::array<std::uint64_t, 2> cpu_fine_stat_v3(const std::vector<std::uint64_t>& S /* [3][256] */) {
    using u128 = unsigned __int128;
    u128 n_peak = 0;
    std::vector<u128> even_den;
    for (int b = 0; b < FINE_BINS; ++b) {
        n_peak = std::max(n_peak, u128(2) * S[b]);
        if (b % 2 == 0)
            even_den.push_back(u128(S[std::size_t(FINE_BINS) + b])
                               + S[std::size_t(2) * FINE_BINS + b]);
    }
    std::nth_element(even_den.begin(), even_den.begin() + V3_RANK, even_den.end());
    const u128 d_rho = even_den[V3_RANK];
    if (n_peak >> 64 || d_rho >> 64)
        FATAL_ERROR_NON_OO("cpu_fine_stat_v3: the statistic does not fit in uint64");
    return {std::uint64_t(n_peak), std::uint64_t(d_rho)};
}

} // namespace

////////////////////////////////////////////////////////////////////////////////

class testPilotProxyDetector : public kotekan::Stage {
public:
    testPilotProxyDetector(Config& config, const std::string& unique_name,
                           bufferContainer& buffer_container) :
        Stage(config, unique_name, buffer_container, [](const kotekan::Stage& stage) {
            return const_cast<kotekan::Stage&>(stage).main_thread();
        }) {}

    virtual ~testPilotProxyDetector() {}

    void main_thread() override {
        for (const int window : {64, 128}) {
            const int cases = check_core(*pilotproxy_core(window));
            INFO("testPilotProxyDetector: all GPU-vs-CPU products matched over {:d} cases for "
                 "{:d} samples per window.",
                 cases, window);
        }
        TEST_PASSED();
    }

    // Returns the number of cases checked.
    int check_core(const PilotProxyCore& core) {
        using std::ptrdiff_t;
        using std::uint64_t;

        std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);

        int K = 0, terms = 0, bits = 0;
        core.GetSpecs(&K, &terms, &bits, nullptr);
        if (terms != NUM_TERMS || bits != 4)
            FATAL_ERROR("unexpected compiled kernel contract: terms={:d} bits={:d}", terms, bits);
        int fine_windows = 0, fine_bins = 0;
        core.GetFineSpecs(&fine_windows, nullptr, &fine_bins);
        if (fine_bins != FINE_BINS)
            FATAL_ERROR("unexpected fine bins {:d}", fine_bins);

        // The array is kept small for the CPU reference, and every dimension is
        // still tested (F channels, P*D streams, and 128 windows per stream).
        const ptrdiff_t num_dishes = 4;
        const ptrdiff_t num_polarizations = 2;
        const ptrdiff_t num_frequencies = 3;
        const ptrdiff_t num_streams = num_polarizations * num_dishes;
        const int windows = fine_windows; // 128: enables the fine entries
        const ptrdiff_t num_time_samples = ptrdiff_t(windows) * K;
        const ptrdiff_t detector_rows = num_streams * windows;
        const ptrdiff_t packed_count = detector_rows * K;

        // Random weights: packed complex int4 with the symmetric component
        // range [-7, 7] (the generated-ROM convention).
        std::uniform_int_distribution<int> weight_component(-7, 7);
        std::vector<std::int8_t> weights(std::size_t(NUM_TERMS) * K);
        for (auto& w : weights) {
            const int real = weight_component(rng), imag = weight_component(rng);
            w = std::int8_t(((real & 0xF) << 4) | (imag & 0xF));
        }

        // ring positions with no wrap, a wrap at a window boundary, and a wrap
        // in the middle of a window
        const ptrdiff_t ring_size = 2 * num_time_samples; // power of two
        const std::array<ptrdiff_t, 3> ring_positions = {0, 5 * ring_size / 8, ring_size - K / 2};

        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::vector<std::uint8_t> ring(std::size_t(ring_size) * num_frequencies * num_polarizations
                                       * num_dishes);
        for (auto& v : ring)
            v = std::uint8_t(byte_dist(rng));

        // Device buffers.
        std::uint8_t* d_ring = nullptr;
        std::int8_t* d_packed = nullptr;
        std::int32_t* d_row_sums = nullptr;
        unsigned long long* d_fine_powers = nullptr;
        unsigned long long* d_stat = nullptr;
        CHECK_CUDA_ERROR(cudaMalloc(&d_ring, ring.size()));
        CHECK_CUDA_ERROR(cudaMalloc(&d_packed, packed_count));
        CHECK_CUDA_ERROR(
            cudaMalloc(&d_row_sums, std::size_t(NUM_TERMS) * detector_rows * 2 * sizeof(int)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_fine_powers, std::size_t(NUM_TERMS) * FINE_BINS
                                                        * sizeof(unsigned long long)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_stat, 2 * sizeof(unsigned long long)));
        CHECK_CUDA_ERROR(cudaMemcpy(d_ring, ring.data(), ring.size(), cudaMemcpyHostToDevice));

        void* const handle = core.Create(d_packed, int(detector_rows));
        if (!handle)
            FATAL_ERROR("PilotProxy_Create failed: {:s}", core.LastError());

        std::vector<std::int8_t> packed_gpu(packed_count), packed_cpu(packed_count);
        std::vector<std::int8_t> packed_masked(packed_count);
        std::vector<std::int8_t> stream_good(std::size_t(num_polarizations) * num_dishes);
        for (std::size_t s = 0; s < stream_good.size(); ++s)
            stream_good[s] = s % 3 != 0;
        std::int8_t* d_stream_good = nullptr;
        CHECK_CUDA_ERROR(cudaMalloc(&d_stream_good, stream_good.size()));
        CHECK_CUDA_ERROR(cudaMemcpy(d_stream_good, stream_good.data(), stream_good.size(),
                                    cudaMemcpyHostToDevice));
        std::vector<std::int32_t> row_sums_gpu(std::size_t(NUM_TERMS) * detector_rows * 2);
        std::vector<std::int32_t> row_sums_cpu(row_sums_gpu.size());
        std::vector<uint64_t> fine_gpu(std::size_t(NUM_TERMS) * FINE_BINS);
        std::vector<uint64_t> fine_cpu;

        int cases = 0;
        for (const bool reverse : {false, true}) {
            for (int freq_index = 0; freq_index < num_frequencies; ++freq_index) {
                for (const ptrdiff_t pos : ring_positions) {
                    // A bad input packs as zero and the good inputs are unchanged.
                    launch_pilotproxy_pack(d_packed, d_ring, num_dishes, num_polarizations,
                                           num_frequencies, freq_index, num_time_samples, ring_size,
                                           pos, K, reverse, d_stream_good, /*stream=*/nullptr);
                    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
                    CHECK_CUDA_ERROR(cudaMemcpy(packed_masked.data(), d_packed, packed_count,
                                                cudaMemcpyDeviceToHost));
                    cpu_pilotproxy_pack(packed_cpu.data(), ring.data(), num_dishes,
                                        num_polarizations, num_frequencies, freq_index,
                                        num_time_samples, ring_size, pos, K, reverse,
                                        stream_good.data());
                    for (ptrdiff_t i = 0; i < packed_count; ++i) {
                        const bool good = stream_good[i / num_time_samples] != 0;
                        if (packed_masked[i] != packed_cpu[i] || (!good && packed_cpu[i] != 0))
                            FATAL_ERROR("masked packer mismatch at index {:d}", i);
                    }

                    // The GPU and CPU packer outputs are compared bit for bit.
                    launch_pilotproxy_pack(d_packed, d_ring, num_dishes, num_polarizations,
                                           num_frequencies, freq_index, num_time_samples, ring_size,
                                           pos, K, reverse, /*stream_good=*/nullptr,
                                           /*stream=*/nullptr);
                    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
                    CHECK_CUDA_ERROR(cudaMemcpy(packed_gpu.data(), d_packed, packed_count,
                                                cudaMemcpyDeviceToHost));
                    cpu_pilotproxy_pack(packed_cpu.data(), ring.data(), num_dishes,
                                        num_polarizations, num_frequencies, freq_index,
                                        num_time_samples, ring_size, pos, K, reverse,
                                        /*stream_good=*/nullptr);
                    for (ptrdiff_t i = 0; i < packed_count; ++i)
                        if (packed_gpu[i] != packed_cpu[i])
                            FATAL_ERROR("packer mismatch: case(rev={:d},f={:d},pos={:d}) "
                                        "index {:d}: gpu={:d} cpu={:d}",
                                        int(reverse), freq_index, pos, i, packed_gpu[i],
                                        packed_cpu[i]);

                    // The GPU row sums are compared with the vendored CPU reference.
                    core.Compute_RowSums_I32(handle, weights.data(), d_row_sums);
                    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
                    CHECK_CUDA_ERROR(cudaMemcpy(row_sums_gpu.data(), d_row_sums,
                                                row_sums_gpu.size() * sizeof(std::int32_t),
                                                cudaMemcpyDeviceToHost));
                    core.row_sums_i32(packed_cpu.data(), weights.data(), int(detector_rows),
                                      row_sums_cpu.data());
                    if (row_sums_gpu != row_sums_cpu)
                        FATAL_ERROR("row-sum mismatch (rev={:d},f={:d},pos={:d})", int(reverse),
                                    freq_index, pos);

                    // The fused GPU fine powers are compared with fxfft256 v1
                    // and exact feed sums over the CPU row sums.
                    core.Compute_FusedFine_U64(handle, weights.data(), d_fine_powers, nullptr);
                    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
                    CHECK_CUDA_ERROR(cudaMemcpy(fine_gpu.data(), d_fine_powers,
                                                fine_gpu.size() * sizeof(uint64_t),
                                                cudaMemcpyDeviceToHost));
                    cpu_fine_powers(row_sums_cpu, int(num_streams), windows, fine_cpu);
                    if (fine_gpu != fine_cpu)
                        FATAL_ERROR("fine power mismatch (rev={:d},f={:d},pos={:d})", int(reverse),
                                    freq_index, pos);
                    // The port above must match the vendored reference.
                    unsigned long long fine_ref[NUM_TERMS][FINE_BINS];
                    core.fine_powers_u64(row_sums_cpu.data(), int(num_streams), fine_ref);
                    for (int t = 0; t < NUM_TERMS; ++t)
                        for (int bin = 0; bin < FINE_BINS; ++bin)
                            if (fine_ref[t][bin] != fine_cpu[std::size_t(t) * FINE_BINS + bin])
                                FATAL_ERROR("fine reference mismatch: term {:d} bin {:d}", t, bin);

                    // The fine decision v3 statistic of the GPU epilogue is compared with
                    // the port above, and its fine powers with the fused fine powers.
                    std::array<unsigned long long, 2> stat_gpu = {0, 0};
                    core.Compute_FineStatV3_U64(handle, weights.data(), d_fine_powers, d_stat,
                                                nullptr);
                    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
                    CHECK_CUDA_ERROR(cudaMemcpy(stat_gpu.data(), d_stat,
                                                2 * sizeof(unsigned long long),
                                                cudaMemcpyDeviceToHost));
                    CHECK_CUDA_ERROR(cudaMemcpy(fine_gpu.data(), d_fine_powers,
                                                fine_gpu.size() * sizeof(uint64_t),
                                                cudaMemcpyDeviceToHost));
                    if (fine_gpu != fine_cpu)
                        FATAL_ERROR("fine statistic powers mismatch (rev={:d},f={:d},pos={:d})",
                                    int(reverse), freq_index, pos);
                    const auto stat_cpu = cpu_fine_stat_v3(fine_cpu);
                    if (stat_gpu[0] != stat_cpu[0] || stat_gpu[1] != stat_cpu[1])
                        FATAL_ERROR("fine statistic mismatch (rev={:d},f={:d},pos={:d}): "
                                    "gpu=[{:d},{:d}] cpu=[{:d},{:d}]",
                                    int(reverse), freq_index, pos, stat_gpu[0], stat_gpu[1],
                                    stat_cpu[0], stat_cpu[1]);

                    ++cases;
                }
            }
        }

        core.Destroy(handle);
        CHECK_CUDA_ERROR(cudaFree(d_stream_good));
        CHECK_CUDA_ERROR(cudaFree(d_ring));
        CHECK_CUDA_ERROR(cudaFree(d_packed));
        CHECK_CUDA_ERROR(cudaFree(d_row_sums));
        CHECK_CUDA_ERROR(cudaFree(d_fine_powers));
        CHECK_CUDA_ERROR(cudaFree(d_stat));

        return cases;
    }
};

REGISTER_KOTEKAN_STAGE(testPilotProxyDetector);
