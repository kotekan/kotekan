#include "cudaRFIMaskUpchannelizer.hpp" // for launch_upchannelize_rfi_mask

#include "Config.hpp"                   // for Config
#include "DataType.hpp"                 // for uint1x8_t
#include "NDArray.hpp"                  // for NDArray
#include "NDArrayRingBuffer.hpp"        // for NDArrayRingBuffer, read_descriptor_t
#include "UpchannelizationSchedule.hpp" // for upchan_output_offset
#include "bufferContainer.hpp"          // for bufferContainer
#include "chordMetadata.hpp"            // for chordMetadata
#include "cudaCommand.hpp" // for cudaCommand, cudaCommandState, REGISTER_CUDA_COMMAND_WITH_STATE
#include "cudaDeviceInterface.hpp"   // for cudaDeviceInterface
#include "cudaUtils.hpp"             // for CHECK_CUDA_ERROR
#include "div.hpp"                   // for div_ceil, div_noremainder
#include "gpuCommand.hpp"            // for gpuCommandType
#include "kotekanLogging.hpp"        // for DEBUG, FATAL_ERROR
#include "upchannelizeReference.hpp" // for upchan_default_num_taps

#include "fmt.hpp" // for compile_string_to_view

#include <algorithm>      // for min
#include <array>          // for array
#include <cstddef>        // for ptrdiff_t
#include <cstdint>        // for uint64_t
#include <cuda_runtime.h> // for cudaMemcpyAsync
#include <driver_types.h> // for cudaEvent_t
#include <memory>         // for shared_ptr
#include <string>         // for string
#include <vector>         // for vector

using kotekan::div_ceil;
using kotekan::div_noremainder;

// clang-format off
/**
 * @class cudaRFIMaskUpchannelizer
 * @brief cudaCommand for upchannelizing the RFI mask.
 *
 * Carries the RFI mask of the coarse channels onto the time grid and the fine channels of an
 * upchannelizer, for a correlator of the upchannelized voltages. An upchannelized sample depends
 * on `M*U` consecutive input samples (M = PFB taps, U = upchannelization factor), so it is valid
 * only if all of them are valid -- a logical AND that also downsamples the time axis by `U`. Each
 * input channel `f` in [Fmin, Fmax) is written to the `U` output channels
 * [(f-Fmin)*U, (f-Fmin+1)*U). As for the voltage upchannelizers, the output begins at input
 * sample `T_offset`.
 *
 * The output comes in rows of 1024 samples, which the correlators need. For large U a frame
 * holds less than one output row (8192 / 32 = 256 samples for U = 32), and one output row needs
 * more input rows than half the input ring buffer. This command therefore produces 64 output
 * samples (one word) at a time: each frame it produces the words its input allows into a private
 * staging buffer, and it publishes an output row once the row is complete.
 *
 * @par GPU Memory
 * @gpu_mem Input RFI mask
 *   @gpu_mem_buffer       @c ring
 *   @gpu_mem_quantity     @c RFImask
 *   @gpu_mem_type         @c uint1x8
 *   @gpu_mem_dim_name     [@c T8hi128][@c F][@c T8lo128]
 *   @gpu_mem_shape        [@c buffer_depth * num_times / 1024][@c num_frequencies][@c 128]
 *   @gpu_mem_metadata     @c chordMetadata
 * @gpu_mem Output upchannelized RFI mask
 *   @gpu_mem_buffer       @c ring
 *   @gpu_mem_quantity     @c RFImask
 *   @gpu_mem_type         @c uint1x8
 *   @gpu_mem_dim_name     [@c T8hi128][@c F][@c T8lo128]
 *   @gpu_mem_shape        [@c output_ring_num_times / 1024][@c num_frequencies_out][@c 128]
 *   @gpu_mem_metadata     @c chordMetadata
 * @conf  buffer_depth                     Int.  The number of GPU frames used for pipelining.
 * @conf  num_times                        Int.  Number of time samples per frame (input cadence).
 * @conf  num_frequencies                  Int.  Number of input frequencies on this node.
 * @conf  num_frequencies_out              Int.  Output frequency count (total available; only
 *                                               (Fmax-Fmin)*U is written).
 * @conf  upchannelization_factor          Int.  Upchannelization factor U.
 * @conf  output_ring_num_times            Int.  Optional. Size of the output ring buffer in
 *                                               output samples; a multiple of 1024. Default:
 *                                               buffer_depth * num_times / U.
 * @conf  max_upchannelization_factor      Int.  As for the voltage upchannelizers, the output
 *                                               begins at input sample
 *                                               (M-1) * max_upchannelization_factor / 2.
 * @conf  upchan_output_alignment          Int.  Optional. As for the voltage upchannelizers, the
 *                                               output start is rounded up to a multiple of this
 *                                               many FPGA samples.
 * @conf  Fmin                             Int.  First input coarse channel to process.
 * @conf  Fmax                             Int.  One past the last input coarse channel.
 * @conf  rfi_RFImask_name                 String.  Name of the input RFI mask.
 * @conf  upchannelized_rfi_RFImask_name   String.  Name of the output RFI mask.
 */
// clang-format on
// State shared by all instances: the number of output words (64 output samples) produced so far.
// Our position in the input stream is derived from it.
class cudaRFIMaskUpchannelizerState : public cudaCommandState {
public:
    cudaRFIMaskUpchannelizerState(kotekan::Config& config, const std::string& unique_name,
                                  kotekan::bufferContainer& host_buffers,
                                  cudaDeviceInterface& device) :
        cudaCommandState(config, unique_name, host_buffers, device), num_words(0) {}
    // `wait_on_precondition` runs in frame order on the gpuProcess thread, so this needs no lock
    std::ptrdiff_t num_words;
};

class cudaRFIMaskUpchannelizer : public cudaCommand {
public:
    cudaRFIMaskUpchannelizer(kotekan::Config& config, const std::string& unique_name,
                             kotekan::bufferContainer& host_buffers, cudaDeviceInterface& device,
                             const int instance_num,
                             const std::shared_ptr<cudaCommandState>& state);
    virtual ~cudaRFIMaskUpchannelizer();

    int wait_on_precondition() override;
    cudaEvent_t execute(cudaPipelineState& pipestate,
                        const std::vector<cudaEvent_t>& pre_events) override;
    void finalize_frame() override;

private:
    // Number of PFB taps
    static constexpr int cuda_number_of_taps = kotekan::upchan_default_num_taps;
    // Number of `uint64` words per output row and frequency (a row holds 1024 samples)
    static constexpr int words_per_row = 1024 / 64;

    // Parameters
    const int buffer_depth;
    const int num_times;
    const int num_frequencies;
    const int num_frequencies_out;
    const int upchannelization_factor;
    // Output time offset relative to the input, in input samples
    const std::ptrdiff_t T_offset;
    // Number of input samples we skip at startup; output word `w` begins at input sample
    // `T_skip + 64 * U * w`
    const std::ptrdiff_t T_skip;
    const int Fmin;
    const int Fmax;

    // Buffers
    NDArrayRingBuffer<kotekan::uint1x8_t, 3> rfi_RFImask;
    NDArrayRingBuffer<kotekan::uint1x8_t, 3> upchannelized_rfi_RFImask;

    // Input rows we read at most per frame
    const std::ptrdiff_t read_max;
    // Output rows we publish at most per frame
    const std::ptrdiff_t write_max;
    // Private ring of output rows, holding the rows the kernel writes this frame
    const std::ptrdiff_t staging_rows;
    std::uint64_t* const staging;

    // State shared by all instances
    const std::shared_ptr<cudaRFIMaskUpchannelizerState> shared_state;

    // This frame's work: the first output word, the number of output words, where the input
    // begins in the first input row, and the number of output rows completed
    std::ptrdiff_t first_word;
    std::ptrdiff_t num_words_out;
    int bit_offset;
    std::ptrdiff_t num_rows_out;

    // Set once, on the first frame; see `NDArrayRingBuffer::set_metadata`
    bool did_set_metadata;
};

REGISTER_CUDA_COMMAND_WITH_STATE(cudaRFIMaskUpchannelizer, cudaRFIMaskUpchannelizerState);

cudaRFIMaskUpchannelizer::cudaRFIMaskUpchannelizer(kotekan::Config& config,
                                                   const std::string& unique_name,
                                                   kotekan::bufferContainer& host_buffers,
                                                   cudaDeviceInterface& device,
                                                   const int instance_num,
                                                   const std::shared_ptr<cudaCommandState>& state) :
    cudaCommand(config, unique_name, host_buffers, device, instance_num, state,
                "cudaRFIMaskUpchannelizer"),
    buffer_depth(config.get<int>(unique_name, "buffer_depth")),
    num_times(config.get<int>(unique_name, "num_times")),
    num_frequencies(config.get<int>(unique_name, "num_frequencies")),
    num_frequencies_out(config.get<int>(unique_name, "num_frequencies_out")),
    upchannelization_factor(config.get<int>(unique_name, "upchannelization_factor")),
    T_offset(upchan_output_offset(config, unique_name)),
    T_skip(T_offset - (cuda_number_of_taps - 1) * std::ptrdiff_t(upchannelization_factor) / 2),
    Fmin(config.get<int>(unique_name, "Fmin")), Fmax(config.get<int>(unique_name, "Fmax")),
    rfi_RFImask(config.get<std::string>(unique_name, "rfi_RFImask_name"), "RFImask",
                std::array<std::ptrdiff_t, 3>{buffer_depth * div_noremainder(num_times, 1024),
                                              num_frequencies, 128},
                std::array<std::string, 3>{"T8hi128", "F", "T8lo128"},
                std::array<std::ptrdiff_t, 3>{1024, 1, 8}, *this),
    upchannelized_rfi_RFImask(
        config.get<std::string>(unique_name, "upchannelized_rfi_RFImask_name"), "RFImask",
        std::array<std::ptrdiff_t, 3>{
            div_noremainder(config.get_default<int>(
                                unique_name, "output_ring_num_times",
                                div_noremainder(buffer_depth * num_times, upchannelization_factor)),
                            1024),
            num_frequencies_out, 128},
        std::array<std::string, 3>{"T8hi128", "F", "T8lo128"},
        std::array<std::ptrdiff_t, 3>{1024 * upchannelization_factor, 1,
                                      8 * upchannelization_factor},
        *this),
    read_max(rfi_RFImask.get_ndarray().extent(0) / 2),
    write_max(std::max(std::ptrdiff_t(1), upchannelized_rfi_RFImask.get_ndarray().extent(0) / 2)),
    // A frame's output words touch at most this many rows
    staging_rows(div_ceil(words_per_row - 1
                              + (1024 * read_max) / (64 * std::ptrdiff_t(upchannelization_factor)),
                          words_per_row)
                 + 1),
    staging(static_cast<std::uint64_t*>(device.get_gpu_memory(
        unique_name + "/staging",
        staging_rows * num_frequencies_out * words_per_row * sizeof(std::uint64_t)))),
    shared_state(std::static_pointer_cast<cudaRFIMaskUpchannelizerState>(state)), first_word(0),
    num_words_out(0), bit_offset(0), num_rows_out(0), did_set_metadata(false)
//
{
    if (!(T_skip >= 0))
        FATAL_ERROR("Upchannelization factor {:d}: max_upchannelization_factor is too small",
                    upchannelization_factor);
    if (!(0 <= Fmin && Fmin <= Fmax && Fmax <= num_frequencies))
        FATAL_ERROR("Invalid channel range: require 0 <= Fmin ({:d}) <= Fmax ({:d}) <= "
                    "num_frequencies ({:d})",
                    Fmin, Fmax, num_frequencies);
    if ((Fmax - Fmin) * upchannelization_factor > num_frequencies_out)
        FATAL_ERROR("Output buffer too small: (Fmax-Fmin)*U ({:d}*{:d}) > num_frequencies_out "
                    "({:d})",
                    Fmax - Fmin, upchannelization_factor, num_frequencies_out);
    // One output word, starting anywhere in an input row, must fit into what we read per frame
    const std::ptrdiff_t word_rows = div_ceil(
        1023 + (64 + cuda_number_of_taps - 1) * std::ptrdiff_t(upchannelization_factor), 1024);
    if (word_rows > read_max)
        FATAL_ERROR("The input ring buffer holds {:d} rows; half of that is too small for one "
                    "output word, which needs {:d}",
                    rfi_RFImask.get_ndarray().extent(0), word_rows);

    rfi_RFImask.register_consumer();
    upchannelized_rfi_RFImask.register_producer();

    set_command_type(gpuCommandType::KERNEL);
}

cudaRFIMaskUpchannelizer::~cudaRFIMaskUpchannelizer() {}

int cudaRFIMaskUpchannelizer::wait_on_precondition() {
    const std::ptrdiff_t U = upchannelization_factor;
    const std::ptrdiff_t M = cuda_number_of_taps;

    // Output word `w` covers the input samples [T_skip + 64*U*w, T_skip + 64*U*(w+1) + (M-1)*U),
    // so that its samples are centred on the voltage upchannelizers' outputs. Skip the whole rows
    // of `T_skip` once, at startup; the kernel skips the remaining bits.
    {
        const int errcode = rfi_RFImask.skip_at_start(T_skip / 1024);
        if (errcode < 0)
            return errcode;
    }

    first_word = shared_state->num_words;
    const std::ptrdiff_t T_begin = T_skip + 64 * U * first_word;
    const std::ptrdiff_t read_head = rfi_RFImask.peek_read_head();
    if (read_head < 0)
        return -1; // shutting down
    if (read_head != T_begin / 1024)
        FATAL_ERROR("Input ring buffer is at row {:d}, but the next output word begins at input "
                    "sample {:d}",
                    read_head, T_begin);
    bit_offset = int(T_begin % 1024);
    const int word_offset = int(first_word % words_per_row);

    const int in_errcode = rfi_RFImask.wait_and_claim_readable([&](const std::ptrdiff_t available) {
        using std::min;
        // Produce the output words the readable rows hold, and complete at most `write_max`
        // output rows
        const std::ptrdiff_t rows = min(available, read_max);
        num_words_out = min((1024 * rows - bit_offset - (M - 1) * U) / (64 * U),
                            words_per_row * (write_max + 1) - 1 - word_offset);
        if (num_words_out <= 0) {
            num_words_out = 0;
            return read_descriptor_t{.claimed = 0, .read = 0};
        }
        // Claim the rows we finished; the rows the next word needs are read again next time
        const std::ptrdiff_t T_end = bit_offset + 64 * U * num_words_out;
        return read_descriptor_t{.claimed = T_end / 1024,
                                 .read = div_ceil(T_end + (M - 1) * U, 1024)};
    });
    if (in_errcode < 0)
        return in_errcode;
    shared_state->num_words += num_words_out;
    num_rows_out = (word_offset + num_words_out) / words_per_row;

    DEBUG("Will produce {:d} output words starting at word {:d} and complete {:d} output rows for "
          "frame {:d}",
          num_words_out, first_word, num_rows_out, gpu_frame_id);

    if (num_rows_out > 0)
        return upchannelized_rfi_RFImask.wait_for_writable(num_rows_out);
    return 0;
}

cudaEvent_t cudaRFIMaskUpchannelizer::execute(cudaPipelineState& /*pipestate*/,
                                              const std::vector<cudaEvent_t>& /*pre_events*/) {
    pre_execute();
    record_start_event();

    rfi_RFImask.check_metadata();
    // Set the ring buffer metadata once; see `NDArrayRingBuffer::set_metadata`
    if (instance_num == 0 && !did_set_metadata) {
        did_set_metadata = true;
        upchannelized_rfi_RFImask.set_metadata(rfi_RFImask.get_metadata());
        const auto& in_meta = rfi_RFImask.get_metadata();
        const auto& out_meta = upchannelized_rfi_RFImask.get_metadata();
        const int U = upchannelization_factor;
        out_meta->set_time_downsampling_fpga(in_meta->get_time_downsampling_fpga() * U);
        const std::vector<int> in_coarse_freq = in_meta->get_coarse_freq();
        const std::vector<int> in_freq_upchan_factor = in_meta->get_freq_upchan_factor();
        const std::vector<int> in_freq_upchan_index = in_meta->get_freq_upchan_index();
        if (!(std::ptrdiff_t(in_coarse_freq.size()) == num_frequencies
              && in_freq_upchan_factor.size() == in_coarse_freq.size()
              && in_freq_upchan_index.size() == in_coarse_freq.size()))
            FATAL_ERROR("Input buffer rfi_RFImask has {:d} frequencies, but its metadata list "
                        "{:d} coarse frequencies, {:d} upchannelization factors and {:d} "
                        "upchannelization indices",
                        num_frequencies, in_coarse_freq.size(), in_freq_upchan_factor.size(),
                        in_freq_upchan_index.size());
        std::vector<int> out_coarse_freq, out_freq_upchan_factor, out_freq_upchan_index;
        for (int f = Fmin; f < Fmax; ++f) {
            for (int u = 0; u < U; ++u) {
                out_coarse_freq.push_back(in_coarse_freq.at(f));
                out_freq_upchan_factor.push_back(in_freq_upchan_factor.at(f) * U);
                out_freq_upchan_index.push_back(in_freq_upchan_index.at(f) * U + u);
            }
        }
        out_meta->set_coarse_freq(out_coarse_freq);
        out_meta->set_freq_upchan_factor(out_freq_upchan_factor);
        out_meta->set_freq_upchan_index(out_freq_upchan_index);
        // Output bit `tbar` begins at input sample `T_offset + U * tbar`, as for the voltage
        // upchannelizers. (`time_downsampling_fpga` counts whole rows, i.e. 1024 input samples.)
        if (in_meta->has_fpga_seq_num())
            out_meta->set_fpga_seq_num(
                in_meta->get_fpga_seq_num()
                + T_offset * div_noremainder(in_meta->get_time_downsampling_fpga(), 1024));
    }

    const std::ptrdiff_t size_in = rfi_RFImask.get_ndarray().extent(0);
    const std::ptrdiff_t pos_in = rfi_RFImask.get_read_valid().begin() % size_in;
    const std::ptrdiff_t first_row = first_word / words_per_row;

    launch_upchannelize_rfi_mask(
        staging, reinterpret_cast<const std::uint64_t*>(rfi_RFImask.get_ndarray().data()),
        num_frequencies, num_frequencies_out, Fmin, Fmax, num_words_out, size_in, pos_in,
        bit_offset, staging_rows, first_row % staging_rows, int(first_word % words_per_row),
        upchannelization_factor, device.getStream(cuda_stream_id));

    // Publish the completed rows
    if (num_rows_out > 0) {
        std::uint64_t* const out =
            reinterpret_cast<std::uint64_t*>(upchannelized_rfi_RFImask.get_ndarray().data());
        const std::ptrdiff_t size_out = upchannelized_rfi_RFImask.get_ndarray().extent(0);
        const std::ptrdiff_t pos_out =
            upchannelized_rfi_RFImask.get_write_valid().begin() % size_out;
        const std::ptrdiff_t row_words = std::ptrdiff_t(num_frequencies_out) * words_per_row;
        // Only the written frequencies
        const std::size_t bytes = std::size_t(Fmax - Fmin) * upchannelization_factor * words_per_row
                                  * sizeof(std::uint64_t);
        for (std::ptrdiff_t r = 0; r < num_rows_out; ++r)
            CHECK_CUDA_ERROR(cudaMemcpyAsync(out + (pos_out + r) % size_out * row_words,
                                             staging + (first_row + r) % staging_rows * row_words,
                                             bytes, cudaMemcpyDeviceToDevice,
                                             device.getStream(cuda_stream_id)));
    }

    return record_end_event();
}

void cudaRFIMaskUpchannelizer::finalize_frame() {
    rfi_RFImask.finish_read();
    if (num_rows_out > 0)
        upchannelized_rfi_RFImask.finish_write();

    cudaCommand::finalize_frame();
}
