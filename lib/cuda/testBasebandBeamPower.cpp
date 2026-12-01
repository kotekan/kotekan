// Standalone test for the baseband beam power GPU kernel: runs the GPU launcher and the CPU
// reference on the same made-up data and compares them exactly, and checks a few values by hand.
// This tests the kernel only, not the kotekan ring-buffer / pipeline integration. Modeled on
// testPLMaskBasebandBeamformer.

#include "Config.hpp"                // for Config
#include "Stage.hpp"                 // for Stage
#include "StageFactory.hpp"          // for REGISTER_KOTEKAN_STAGE
#include "bufferContainer.hpp"       // for bufferContainer
#include "cudaBasebandBeamPower.hpp" // for launch_bb_power, cpu_bb_power
#include "cudaUtils.hpp"             // for CHECK_CUDA_ERROR
#include "cuda_runtime.h"            // for cudaMalloc, cudaMemcpy, ...
#include "errors.h"                  // for TEST_PASSED
#include "kotekanLogging.hpp"        // for FATAL_ERROR, INFO

#include <cstddef>    // for ptrdiff_t
#include <cstdint>    // for uint8_t, uint16_t, uint64_t
#include <functional> // for function
#include <random>     // for mt19937_64, uniform_int_distribution
#include <string>     // for string
#include <vector>     // for vector

using kotekan::bufferContainer;
using kotekan::Config;

class testBasebandBeamPower : public kotekan::Stage {
public:
    testBasebandBeamPower(Config& config, const std::string& unique_name,
                          bufferContainer& buffer_container) :
        Stage(config, unique_name, buffer_container, [](const kotekan::Stage& stage) {
            return const_cast<kotekan::Stage&>(stage).main_thread();
        }) {}

    virtual ~testBasebandBeamPower() {}

    // Run GPU and CPU on the same input and compare; returns the CPU output
    std::vector<std::uint16_t> compare(const std::vector<std::uint8_t>& J,
                                       const std::vector<std::uint64_t>& mask,
                                       const std::ptrdiff_t num_beams,
                                       const std::ptrdiff_t num_frequencies,
                                       const std::ptrdiff_t num_times,
                                       const std::ptrdiff_t num_times_per_output,
                                       const std::ptrdiff_t ringbuf_size,
                                       const std::ptrdiff_t ringbuf_pos) {
        const std::ptrdiff_t out_count = num_times / num_times_per_output * num_beams
                                         * num_frequencies;

        std::uint8_t* d_J = nullptr;
        std::uint64_t* d_mask = nullptr;
        std::uint16_t* d_out = nullptr;
        CHECK_CUDA_ERROR(cudaMalloc(&d_J, J.size()));
        CHECK_CUDA_ERROR(cudaMalloc(&d_mask, mask.size() * sizeof(std::uint64_t)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_out, out_count * sizeof(std::uint16_t)));
        CHECK_CUDA_ERROR(cudaMemcpy(d_J, J.data(), J.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_mask, mask.data(), mask.size() * sizeof(std::uint64_t),
                                    cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemset(d_out, 0xff, out_count * sizeof(std::uint16_t)));

        launch_bb_power(d_out, d_J, d_mask, num_beams, num_frequencies, num_times,
                        num_times_per_output, ringbuf_size, ringbuf_pos, /*stream=*/0);
        CHECK_CUDA_ERROR(cudaGetLastError());
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());

        std::vector<std::uint16_t> out_gpu(out_count);
        CHECK_CUDA_ERROR(cudaMemcpy(out_gpu.data(), d_out, out_count * sizeof(std::uint16_t),
                                    cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERROR(cudaFree(d_J));
        CHECK_CUDA_ERROR(cudaFree(d_mask));
        CHECK_CUDA_ERROR(cudaFree(d_out));

        std::vector<std::uint16_t> out_cpu(out_count);
        cpu_bb_power(out_cpu.data(), J.data(), mask.data(), num_beams, num_frequencies, num_times,
                     num_times_per_output, ringbuf_size, ringbuf_pos);

        for (std::ptrdiff_t i = 0; i < out_count; ++i)
            if (out_gpu[i] != out_cpu[i])
                FATAL_ERROR("Mismatch: num_beams={}, num_frequencies={}, num_times={}, "
                            "num_times_per_output={}, ringbuf_size={}, ringbuf_pos={}, index={}: "
                            "gpu={} cpu={}",
                            num_beams, num_frequencies, num_times, num_times_per_output,
                            ringbuf_size, ringbuf_pos, i, out_gpu[i], out_cpu[i]);
        return out_cpu;
    }

    void main_thread() override {
        using std::ptrdiff_t;

        std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
        std::uniform_int_distribution<int> byte(0, 255);

        // {num_beams, num_frequencies, num_times, num_times_per_output, ringbuf_size, ringbuf_pos}
        const ptrdiff_t cases[][6] = {
            {16, 464, 8192, 256, 4 * 128, 3 * 128}, // the CHORD pathfinder, last frame of the ring
            {3, 5, 4096, 64, 200, 150},             // the ring wraps inside the frame
            {2, 7, 8192, 8192, 128, 0},             // one output bin
        };
        for (const auto& c : cases) {
            const ptrdiff_t num_beams = c[0], num_frequencies = c[1], num_times = c[2],
                            num_times_per_output = c[3], ringbuf_size = c[4], ringbuf_pos = c[5];
            std::vector<std::uint8_t> J(num_beams * num_frequencies * 2 * num_times);
            for (auto& x : J)
                x = std::uint8_t(byte(rng));
            std::vector<std::uint64_t> mask(ringbuf_size * num_frequencies * 2);
            // All valid, about half valid, none valid
            for (const int density : {2, 1, 0}) {
                for (auto& m : mask) {
                    m = 0;
                    for (int b = 0; b < 64; ++b)
                        if (density == 2 || (density == 1 && byte(rng) < 128))
                            m |= std::uint64_t(1) << b;
                }
                compare(J, mask, num_beams, num_frequencies, num_times, num_times_per_output,
                        ringbuf_size, ringbuf_pos);
            }
        }

        // Values by hand: one beam, one frequency, 128 samples per polarization, two bins.
        // Byte 0x88 is 0 + 0i, 0x98 is 1 + 0i, 0x00 is -8 - 8i (power 128).
        {
            const ptrdiff_t num_times = 128;
            std::vector<std::uint8_t> J(2 * num_times, 0x88);
            for (ptrdiff_t t = 0; t < 64; ++t)
                J[t] = 0x98; // X, first bin: power 1 per sample
            for (ptrdiff_t t = 64; t < 128; ++t)
                J[num_times + t] = 0x00; // Y, second bin: power 128 per sample
            std::vector<std::uint64_t> mask(2 * 2, ~std::uint64_t(0));
            // First bin: X and Y valid, mean 1/2 per polarization sample, times 2 and 256: 256
            // Second bin: only Y valid, mean 128, times 512: saturates
            mask[1 * 2 + 0] = 0;
            const std::vector<std::uint16_t> out = compare(J, mask, 1, 1, num_times, 64, 2, 0);
            if (out[0] != 256 || out[1] != 65535)
                FATAL_ERROR("By hand: expected 256 and 65535, got {} and {}", out[0], out[1]);
            // No valid sample in a bin gives 0
            mask.assign(mask.size(), 0);
            const std::vector<std::uint16_t> none = compare(J, mask, 1, 1, num_times, 64, 2, 0);
            if (none[0] != 0 || none[1] != 0)
                FATAL_ERROR("No valid samples: expected 0 and 0, got {} and {}", none[0], none[1]);
        }

        INFO("testBasebandBeamPower: all GPU-vs-CPU cases matched.");
        TEST_PASSED();
    }
};

REGISTER_KOTEKAN_STAGE(testBasebandBeamPower);
