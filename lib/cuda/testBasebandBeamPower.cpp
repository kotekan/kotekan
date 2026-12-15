// Tests for the baseband beam power. testBasebandBeamPower is standalone: it runs the GPU
// launcher and the CPU reference on the same made-up data and compares them exactly, and checks a
// few values by hand. checkBasebandBeamPower checks the output of the cudaBasebandBeamPower
// command in a pipeline.

#include "Config.hpp"                // for Config
#include "Stage.hpp"                 // for Stage
#include "StageFactory.hpp"          // for REGISTER_KOTEKAN_STAGE
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "chordMetadata.hpp"         // for chordMetadata, get_chord_metadata
#include "cudaBasebandBeamPower.hpp" // for launch_bb_power, cpu_bb_power
#include "cudaUtils.hpp"             // for CHECK_CUDA_ERROR
#include "cuda_runtime.h"            // for cudaMalloc, cudaMemcpy, ...
#include "errors.h"                  // for TEST_PASSED
#include "kotekanLogging.hpp"        // for FATAL_ERROR, INFO

#include <cstddef>    // for ptrdiff_t
#include <cstdint>    // for int8_t, int16_t, uint8_t, uint64_t
#include <functional> // for function
#include <memory>     // for shared_ptr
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
    std::vector<std::int16_t>
    compare(const std::vector<std::int8_t>& J, const std::vector<std::uint64_t>& mask,
            const std::ptrdiff_t num_beams, const std::ptrdiff_t num_frequencies,
            const std::ptrdiff_t num_times, const std::ptrdiff_t num_times_per_output,
            const std::ptrdiff_t ringbuf_size, const std::ptrdiff_t ringbuf_pos) {
        const std::ptrdiff_t out_count =
            num_times / num_times_per_output * num_beams * num_frequencies * bb_power_num_products;

        std::int8_t* d_J = nullptr;
        std::uint64_t* d_mask = nullptr;
        std::int16_t* d_out = nullptr;
        CHECK_CUDA_ERROR(cudaMalloc(&d_J, J.size()));
        CHECK_CUDA_ERROR(cudaMalloc(&d_mask, mask.size() * sizeof(std::uint64_t)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_out, out_count * sizeof(std::int16_t)));
        CHECK_CUDA_ERROR(cudaMemcpy(d_J, J.data(), J.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_mask, mask.data(), mask.size() * sizeof(std::uint64_t),
                                    cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemset(d_out, 0xff, out_count * sizeof(std::int16_t)));

        launch_bb_power(d_out, d_J, d_mask, num_beams, num_frequencies, num_times,
                        num_times_per_output, ringbuf_size, ringbuf_pos, /*stream=*/0);
        CHECK_CUDA_ERROR(cudaGetLastError());
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());

        std::vector<std::int16_t> out_gpu(out_count);
        CHECK_CUDA_ERROR(cudaMemcpy(out_gpu.data(), d_out, out_count * sizeof(std::int16_t),
                                    cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERROR(cudaFree(d_J));
        CHECK_CUDA_ERROR(cudaFree(d_mask));
        CHECK_CUDA_ERROR(cudaFree(d_out));

        std::vector<std::int16_t> out_cpu(out_count);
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

    // Stop with an error unless the first values of `out` are those of `want`
    void expect(const char* const what, const std::vector<std::int16_t>& out,
                const std::vector<int>& want) {
        for (std::size_t i = 0; i < want.size(); ++i)
            if (out[i] != want[i])
                FATAL_ERROR("{:s}: value {:d} is {:d}, expected {:d}", what, i, out[i], want[i]);
    }

    void main_thread() override {
        using std::ptrdiff_t;

        std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
        std::uniform_int_distribution<int> byte(0, 255);

        // {num_beams, num_frequencies, num_times, num_times_per_output, ringbuf_size, ringbuf_pos}
        const ptrdiff_t cases[][6] = {
            {16, 464, 8192, 256, 4 * 128, 3 * 128}, // the CHORD pathfinder, last frame of the ring
            {3, 5, 4096, 64, 200, 150},             // the ring wraps inside the frame
            {2, 3, 9 * 320, 320, 47, 2 * 47 + 46},  // partial warp iteration and partial last block
            {2, 7, 8192, 8192, 128, 0},             // one output bin
        };
        for (const auto& c : cases) {
            const ptrdiff_t num_beams = c[0], num_frequencies = c[1], num_times = c[2],
                            num_times_per_output = c[3], ringbuf_size = c[4], ringbuf_pos = c[5];
            std::vector<std::int8_t> J(2 * num_beams * num_frequencies * 2 * num_times);
            for (auto& x : J)
                x = std::int8_t(std::uint8_t(byte(rng)));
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

        // Values by hand: one beam, one frequency, 64 samples per bin
        const auto set = [](std::vector<std::int8_t>& J, const ptrdiff_t i, const int re,
                            const int im) {
            J[2 * i] = std::int8_t(re);
            J[2 * i + 1] = std::int8_t(im);
        };
        {
            // Three bins. First: X = 3 + 4i, Y = 1 - 2i, so X conj(Y) = -5 + 10i. Second: the
            // largest values, where the last 32 samples of Y are lost and hold other values.
            // Third: X lost in the first half and Y in the second.
            const ptrdiff_t num_times = 192;
            std::vector<std::int8_t> J(2 * 2 * num_times, 0);
            std::vector<std::uint64_t> mask(3 * 2, ~std::uint64_t(0));
            for (ptrdiff_t t = 0; t < 64; ++t) {
                set(J, t, 3, 4);
                set(J, num_times + t, 1, -2);
                set(J, 64 + t, -127, 127);
                set(J, num_times + 64 + t, t < 32 ? 127 : 5, t < 32 ? 127 : 5);
                set(J, 128 + t, 10, 0);
                set(J, num_times + 128 + t, 10, 0);
            }
            mask[1 * 2 + 1] = 0xffffffffULL;
            mask[2 * 2 + 0] = ~std::uint64_t(0) << 32;
            mask[2 * 2 + 1] = 0xffffffffULL;
            const std::vector<std::int16_t> out = compare(J, mask, 1, 1, num_times, 64, 3, 0);
            expect("By hand", out, {25, 5, -5, 10, 32258, 32258, 0, 32258, -1, -1, 0, 0});
        }
        {
            // One sample of unit power among 32 valid samples rounds to zero.
            const ptrdiff_t num_times = 64;
            std::vector<std::int8_t> J(2 * 2 * num_times, 0);
            std::vector<std::uint64_t> mask(2, 0x5555555555555555ULL);
            set(J, 0, 1, 0);
            set(J, num_times, 1, 0);
            expect("Valid bin rounded to zero", compare(J, mask, 1, 1, num_times, 64, 1, 0),
                   {0, 0, 0, 0});

            // Round ties away from zero, then check saturation at -128 - 128i in X and Y.
            for (ptrdiff_t t = 0; t < 64; ++t) {
                set(J, t, t % 4 == 0 ? 1 : 0, t % 4 == 0 ? 2 : 0);
                set(J, num_times + t, t % 4 == 0 ? -2 : 0, t % 4 == 0 ? 1 : 0);
            }
            // Sums over 32 samples: 16 * 5, 16 * 5, 0, -16 * 5: means 2.5, 2.5, 0, -2.5
            expect("Rounding", compare(J, mask, 1, 1, num_times, 64, 1, 0), {3, 3, 0, -3});
            for (ptrdiff_t t = 0; t < 64; ++t)
                set(J, num_times + t, t % 4 == 0 ? 2 : 0, t % 4 == 0 ? -1 : 0);
            expect("Rounding, other sign", compare(J, mask, 1, 1, num_times, 64, 1, 0),
                   {3, 3, 0, 3});
            for (ptrdiff_t t = 0; t < 2 * num_times; ++t)
                set(J, t, -128, -128);
            expect("Saturation", compare(J, mask, 1, 1, num_times, 64, 1, 0),
                   {32767, 32767, 32767, 0});
        }

        {
            // Twice the sum of 32768 maximum powers exceeds int32.
            const ptrdiff_t num_times = 32768;
            std::vector<std::int8_t> J(2 * 2 * num_times, -128);
            std::vector<std::uint64_t> mask(num_times / 64 * 2, ~std::uint64_t(0));
            expect("Long bin", compare(J, mask, 1, 1, num_times, num_times, num_times / 64, 0),
                   {32767, 32767, 32767, 0});
        }

        INFO("testBasebandBeamPower: all GPU-vs-CPU cases matched.");
        TEST_PASSED();
    }
};

REGISTER_KOTEKAN_STAGE(testBasebandBeamPower);

/**
 * @class checkBasebandBeamPower
 * @brief Compare the output of cudaBasebandBeamPower in a pipeline with the CPU reference.
 *
 * Frame `k` of the beams, of their PL mask and of the power must begin at the same FPGA sample.
 * The products must be what `cpu_bb_power` makes of the beams and the mask, and have the time axis
 * and the frequencies that its metadata claims. The test passes after `num_frames_to_test`
 * frames, if they held a lost sample and a positive, unsaturated power.
 *
 * @par Buffers
 * @buffer bb_beams    The beams, [Thi=1][B][F][P][T][C], int8
 * @buffer bb_pl_mask  The PL mask of the beams, [Thi64][F][P][Tlo64], uint1; `num_times` samples
 *                     per frame
 * @buffer bb_power    The products, [Tbp][B][F][PP], int16
 *
 * @conf num_times             Int. Time samples per frame.
 * @conf num_times_per_output  Int. Time samples per output bin.
 * @conf num_frequencies       Int. Number of frequencies.
 * @conf bb_num_beams          Int. Number of beams.
 * @conf num_frames_to_test    Int. Frames to compare.
 */
class checkBasebandBeamPower : public kotekan::Stage {
    const std::ptrdiff_t num_times = config.get<int>(unique_name, "num_times");
    const std::ptrdiff_t num_times_per_output =
        config.get<int>(unique_name, "num_times_per_output");
    const std::ptrdiff_t num_frequencies = config.get<int>(unique_name, "num_frequencies");
    const std::ptrdiff_t num_beams = config.get<int>(unique_name, "bb_num_beams");
    const int num_frames_to_test = config.get<int>(unique_name, "num_frames_to_test");

    Buffer* const beams_buffer;
    Buffer* const mask_buffer;
    Buffer* const power_buffer;

public:
    checkBasebandBeamPower(Config& config, const std::string& unique_name,
                           bufferContainer& buffer_container) :
        Stage(config, unique_name, buffer_container,
              [](const kotekan::Stage& stage) {
                  return const_cast<kotekan::Stage&>(stage).main_thread();
              }),
        beams_buffer(get_buffer("bb_beams")), mask_buffer(get_buffer("bb_pl_mask")),
        power_buffer(get_buffer("bb_power")) {
        const std::ptrdiff_t num_outputs = num_times / num_times_per_output;
        if (std::ptrdiff_t(beams_buffer->frame_size)
                != num_beams * num_frequencies * 2 * num_times * 2
            || std::ptrdiff_t(mask_buffer->frame_size) != num_times / 64 * num_frequencies * 2 * 8
            || std::ptrdiff_t(power_buffer->frame_size)
                   != num_outputs * num_beams * num_frequencies * bb_power_num_products * 2)
            FATAL_ERROR("The frame sizes of the buffers are not those of the configured shape");
        beams_buffer->register_consumer(unique_name);
        mask_buffer->register_consumer(unique_name);
        power_buffer->register_consumer(unique_name);
    }

    virtual ~checkBasebandBeamPower() {}

    void main_thread() override {
        const std::ptrdiff_t num_rows = num_times / 64;
        const std::ptrdiff_t num_outputs = num_times / num_times_per_output;
        std::vector<std::int16_t> want(num_outputs * num_beams * num_frequencies
                                       * bb_power_num_products);
        bool any_lost = false, any_power = false;

        for (int frame = 0; frame < num_frames_to_test; ++frame) {
            const int beams_id = frame % beams_buffer->num_frames;
            const int mask_id = frame % mask_buffer->num_frames;
            const int power_id = frame % power_buffer->num_frames;
            const std::int8_t* const J = reinterpret_cast<const std::int8_t*>(
                beams_buffer->wait_for_full_frame(unique_name, beams_id));
            const std::uint64_t* const mask = reinterpret_cast<const std::uint64_t*>(
                mask_buffer->wait_for_full_frame(unique_name, mask_id));
            const std::int16_t* const power = reinterpret_cast<const std::int16_t*>(
                power_buffer->wait_for_full_frame(unique_name, power_id));
            if (!J || !mask || !power)
                return;

            const std::shared_ptr<const chordMetadata> beams_meta =
                get_chord_metadata(beams_buffer, beams_id);
            const std::shared_ptr<const chordMetadata> mask_meta =
                get_chord_metadata(mask_buffer, mask_id);
            const std::shared_ptr<const chordMetadata> power_meta =
                get_chord_metadata(power_buffer, power_id);
            if (mask_meta->get_fpga_seq_num() != beams_meta->get_fpga_seq_num()
                || power_meta->get_fpga_seq_num() != beams_meta->get_fpga_seq_num())
                FATAL_ERROR("Frame {}: the beams begin at FPGA sample {}, the PL mask at {} and "
                            "the power at {}",
                            frame, beams_meta->get_fpga_seq_num(), mask_meta->get_fpga_seq_num(),
                            power_meta->get_fpga_seq_num());
            if (std::ptrdiff_t(power_meta->get_time_downsampling_fpga()) != num_times_per_output
                || power_meta->get_coarse_freq() != beams_meta->get_coarse_freq())
                FATAL_ERROR("Frame {}: the power has {} FPGA samples per bin, expected {}, or not "
                            "the frequencies of the beams",
                            frame, power_meta->get_time_downsampling_fpga(), num_times_per_output);
            power_meta->check_frame_desc(power_buffer->get_frame_desc<kotekan::GenericNDArray>());

            cpu_bb_power(want.data(), J, mask, num_beams, num_frequencies, num_times,
                         num_times_per_output, num_rows, 0);
            for (std::size_t i = 0; i < want.size(); ++i) {
                if (power[i] != want[i])
                    FATAL_ERROR("Frame {}, index {}: the power is {}, expected {}", frame, i,
                                power[i], want[i]);
                any_power = any_power
                            || (i % bb_power_num_products < 2 && power[i] > 0 && power[i] != 32767);
            }
            for (std::ptrdiff_t i = 0; i < num_rows * num_frequencies * 2; ++i)
                any_lost = any_lost || mask[i] != ~std::uint64_t(0);

            beams_buffer->mark_frame_empty(unique_name, beams_id);
            mask_buffer->mark_frame_empty(unique_name, mask_id);
            power_buffer->mark_frame_empty(unique_name, power_id);
        }

        if (!any_lost || !any_power)
            FATAL_ERROR("The frames held {:s}", !any_lost ? "no lost sample" : "no power");
        INFO("checkBasebandBeamPower: {:d} frames matched the CPU reference.", num_frames_to_test);
        TEST_PASSED();
    }
};

REGISTER_KOTEKAN_STAGE(checkBasebandBeamPower);
