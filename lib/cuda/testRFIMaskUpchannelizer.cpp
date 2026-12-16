// Standalone test for the RFI-mask upchannelizer GPU kernel: runs the GPU launcher and the CPU
// reference on the same made-up data and compares them bit-for-bit. This tests the kernel only, not
// the ring-buffer handling of cudaRFIMaskUpchannelizer. Modeled on testPLMaskUpchannelizer.

#include "Config.hpp"                   // for Config
#include "Stage.hpp"                    // for Stage
#include "StageFactory.hpp"             // for REGISTER_KOTEKAN_STAGE
#include "bufferContainer.hpp"          // for bufferContainer
#include "cudaRFIMaskUpchannelizer.hpp" // for launch_upchannelize_rfi_mask, cpu_upchannelize_rfi_mask
#include "cudaUtils.hpp"                // for CHECK_CUDA_ERROR
#include "cuda_runtime.h"               // for cudaMalloc, cudaMemcpy, ...
#include "errors.h"                     // for TEST_PASSED
#include "kotekanLogging.hpp"           // for FATAL_ERROR, INFO
#include "upchannelizeReference.hpp"    // for upchan_default_num_taps

#include <cmath>   // for pow
#include <cstddef> // for ptrdiff_t
#include <cstdint> // for uint64_t
#include <random>  // for mt19937_64, uniform_real_distribution
#include <string>  // for string
#include <vector>  // for vector

using kotekan::bufferContainer;
using kotekan::Config;

class testRFIMaskUpchannelizer : public kotekan::Stage {
public:
    testRFIMaskUpchannelizer(Config& config, const std::string& unique_name,
                             bufferContainer& buffer_container) :
        Stage(config, unique_name, buffer_container, [](const kotekan::Stage& stage) {
            return const_cast<kotekan::Stage&>(stage).main_thread();
        }) {}

    virtual ~testRFIMaskUpchannelizer() {}

    void main_thread() override {
        using std::ptrdiff_t;
        using std::uint64_t;

        std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
        constexpr int words_per_row = 16; // 1024 time samples per row

        // Invent input [size_in][num_frequencies][16], run GPU and CPU, compare the written output
        // words. The kernel reads input channels [Fmin, Fmax) and writes each to U output channels.
        const auto run_case = [&](const int U, const ptrdiff_t num_frequencies,
                                  const ptrdiff_t num_frequencies_out, const int Fmin,
                                  const int Fmax, const ptrdiff_t num_words_out,
                                  const ptrdiff_t size_in, const ptrdiff_t pos_in,
                                  const int bit_offset, const ptrdiff_t size_out,
                                  const ptrdiff_t pos_out, const int word_offset,
                                  const double ones_prob) {
            const ptrdiff_t in_count = size_in * num_frequencies * words_per_row;
            const ptrdiff_t out_count = size_out * num_frequencies_out * words_per_row;

            std::vector<uint64_t> h_in(in_count);
            std::uniform_real_distribution<double> ud(0.0, 1.0);
            for (auto& x : h_in) {
                uint64_t v = 0;
                for (int b = 0; b < 64; ++b)
                    if (ud(rng) < ones_prob)
                        v |= uint64_t(1) << b;
                x = v;
            }

            uint64_t* d_in = nullptr;
            uint64_t* d_out = nullptr;
            CHECK_CUDA_ERROR(cudaMalloc(&d_in, in_count * sizeof(uint64_t)));
            CHECK_CUDA_ERROR(cudaMalloc(&d_out, out_count * sizeof(uint64_t)));
            CHECK_CUDA_ERROR(
                cudaMemcpy(d_in, h_in.data(), in_count * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CHECK_CUDA_ERROR(cudaMemset(d_out, 0, out_count * sizeof(uint64_t)));
            launch_upchannelize_rfi_mask(d_out, d_in, num_frequencies, num_frequencies_out, Fmin,
                                         Fmax, num_words_out, size_in, pos_in, bit_offset, size_out,
                                         pos_out, word_offset, U, /*stream=*/0);
            CHECK_CUDA_ERROR(cudaDeviceSynchronize());
            std::vector<uint64_t> out_gpu(out_count, 0);
            CHECK_CUDA_ERROR(cudaMemcpy(out_gpu.data(), d_out, out_count * sizeof(uint64_t),
                                        cudaMemcpyDeviceToHost));
            CHECK_CUDA_ERROR(cudaFree(d_in));
            CHECK_CUDA_ERROR(cudaFree(d_out));

            std::vector<uint64_t> out_cpu(out_count, 0);
            cpu_upchannelize_rfi_mask(out_cpu.data(), h_in.data(), num_frequencies,
                                      num_frequencies_out, Fmin, Fmax, num_words_out, size_in,
                                      pos_in, bit_offset, size_out, pos_out, word_offset, U);

            // Both leave the unwritten parts zero, so compare everything
            for (ptrdiff_t i = 0; i < out_count; ++i)
                if (out_gpu[i] != out_cpu[i])
                    FATAL_ERROR(
                        "Mismatch: U={}, nfreq={}, Fmin={}, Fmax={}, size_in={}, "
                        "pos_in={}, bit_offset={}, size_out={}, pos_out={}, word_offset={}, "
                        "num_words={}, density={}, word={}: gpu={:#018x} cpu={:#018x}",
                        U, num_frequencies, Fmin, Fmax, size_in, pos_in, bit_offset, size_out,
                        pos_out, word_offset, num_words_out, ones_prob, i, out_gpu[i], out_cpu[i]);
        };

        // {num_frequencies_in, Fmin, Fmax}
        const ptrdiff_t ranges[][3] = {{3, 0, 3}, {7, 2, 5}};
        // {size_in, pos_in, size_out, pos_out}; positions near the end make both rings wrap
        const ptrdiff_t geoms[][4] = {{32, 3, 4, 1}, {32, 29, 4, 3}};
        // 1012 occurs for U=8 with an output aligned to a whole 8192-sample frame
        const int bit_offsets[] = {0, 1, 63, 64, 1012, 1023};

        for (const int U : {1, 2, 8, 16}) {
            // An output bit is the AND of M*U input bits; at this density half of them are 1
            constexpr int M = kotekan::upchan_default_num_taps;
            const double half_density = std::pow(0.5, 1.0 / (M * U));
            for (const auto& r : ranges)
                for (const auto& g : geoms)
                    for (const int b : bit_offsets)
                        for (const double d : {0.5, half_density, 1.0}) {
                            // Leave room in the input ring for the look-ahead
                            const ptrdiff_t num_rows_out = (g[0] - 2) / U;
                            run_case(U, r[0], (r[2] - r[1]) * U + 1, int(r[1]), int(r[2]),
                                     16 * (num_rows_out < g[2] ? num_rows_out : g[2]), g[0], g[1],
                                     b, g[2], g[3], 0, d);
                        }
        }

        // Partial rows, as cudaRFIMaskUpchannelizer produces them when a frame holds less than one
        // output row (U = 32): output that starts and ends inside a row, and that crosses a row
        // boundary or the end of the output ring
        for (const int U : {1, 8, 32}) {
            constexpr int M = kotekan::upchan_default_num_taps;
            const double half_density = std::pow(0.5, 1.0 / (M * U));
            for (const auto& g : geoms)
                for (const int b : bit_offsets)
                    for (const int word_offset : {0, 5, 15})
                        for (const ptrdiff_t num_words : {1, 3, 12, 20}) {
                            // Skip cases that would read past the end of the input ring
                            if (b + ptrdiff_t(U) * (64 * num_words + M) > 1024 * g[0])
                                continue;
                            for (const double d : {0.5, half_density})
                                run_case(U, 7, 3 * U + 1, 2, 5, num_words, g[0], g[1], b, g[2],
                                         g[3], word_offset, d);
                        }
        }

        INFO("testRFIMaskUpchannelizer: all GPU-vs-CPU cases matched.");
        TEST_PASSED();
    }
};

REGISTER_KOTEKAN_STAGE(testRFIMaskUpchannelizer);
