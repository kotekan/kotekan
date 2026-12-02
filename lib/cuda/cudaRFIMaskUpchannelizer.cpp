#include "cudaRFIMaskUpchannelizer.hpp" // for launch_upchannelize_rfi_mask

#include "Config.hpp"                   // for Config
#include "DataType.hpp"                 // for uint1x8_t
#include "NDArray.hpp"                  // for NDArray
#include "NDArrayRingBuffer.hpp"        // for NDArrayRingBuffer, read_descriptor_t
#include "UpchannelizationSchedule.hpp" // for upchan_output_offset
#include "bufferContainer.hpp"          // for bufferContainer
#include "chordMetadata.hpp"            // for chordMetadata
#include "cudaCommand.hpp"              // for cudaCommand, cudaPipelineState, REGISTER_CUDA_COMMAND
#include "cudaDeviceInterface.hpp"      // for cudaDeviceInterface
#include "div.hpp"                      // for div_ceil, div_noremainder, round_down
#include "gpuCommand.hpp"               // for gpuCommandType
#include "kotekanLogging.hpp"           // for DEBUG, FATAL_ERROR
#include "upchannelizeReference.hpp"    // for upchan_default_num_taps

#include "fmt.hpp" // for compile_string_to_view

#include <algorithm>      // for min
#include <array>          // for array
#include <cstddef>        // for ptrdiff_t
#include <cstdint>        // for uint64_t
#include <driver_types.h> // for cudaEvent_t
#include <memory>         // for shared_ptr
#include <string>         // for string
#include <vector>         // for vector

using kotekan::div_ceil;
using kotekan::div_noremainder;
using kotekan::round_down;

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
 *   @gpu_mem_shape        [@c buffer_depth * num_times / (1024 * upchannelization_factor)]
 *                         [@c num_frequencies_out][@c 128]
 *   @gpu_mem_metadata     @c chordMetadata
 * @conf  buffer_depth                     Int.  The number of GPU frames used for pipelining.
 * @conf  num_times                        Int.  Number of time samples per frame (input cadence).
 * @conf  num_frequencies                  Int.  Number of input frequencies on this node.
 * @conf  num_frequencies_out              Int.  Output frequency count (total available; only
 *                                               (Fmax-Fmin)*U is written).
 * @conf  upchannelization_factor          Int.  Upchannelization factor U.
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
class cudaRFIMaskUpchannelizer : public cudaCommand {
public:
    cudaRFIMaskUpchannelizer(kotekan::Config& config, const std::string& unique_name,
                             kotekan::bufferContainer& host_buffers, cudaDeviceInterface& device,
                             const int instance_num);
    virtual ~cudaRFIMaskUpchannelizer();

    int wait_on_precondition() override;
    cudaEvent_t execute(cudaPipelineState& pipestate,
                        const std::vector<cudaEvent_t>& pre_events) override;
    void finalize_frame() override;

private:
    // Number of PFB taps
    static constexpr int cuda_number_of_taps = kotekan::upchan_default_num_taps;

    // Parameters
    const int buffer_depth;
    const int num_times;
    const int num_frequencies;
    const int num_frequencies_out;
    const int upchannelization_factor;
    // Output time offset relative to the input, in input samples
    const std::ptrdiff_t T_offset;
    // Number of input samples we skip at startup: whole rows via the ring buffer, and the
    // remaining bits in the kernel
    const std::ptrdiff_t T_skip;
    const std::ptrdiff_t skip_rows;
    const int bit_offset;
    // Input rows past the consumed ones that the kernel reads (the PFB forward stencil)
    const std::ptrdiff_t overlap;
    const int Fmin;
    const int Fmax;

    // Buffers
    NDArrayRingBuffer<kotekan::uint1x8_t, 3> rfi_RFImask;
    NDArrayRingBuffer<kotekan::uint1x8_t, 3> upchannelized_rfi_RFImask;
    // Set once, on the first frame; see `NDArrayRingBuffer::set_metadata`
    bool did_set_metadata;
};

REGISTER_CUDA_COMMAND(cudaRFIMaskUpchannelizer);

cudaRFIMaskUpchannelizer::cudaRFIMaskUpchannelizer(kotekan::Config& config,
                                                   const std::string& unique_name,
                                                   kotekan::bufferContainer& host_buffers,
                                                   cudaDeviceInterface& device,
                                                   const int instance_num) :
    cudaCommand(config, unique_name, host_buffers, device, instance_num, no_cuda_command_state,
                "cudaRFIMaskUpchannelizer"),
    buffer_depth(config.get<int>(unique_name, "buffer_depth")),
    num_times(config.get<int>(unique_name, "num_times")),
    num_frequencies(config.get<int>(unique_name, "num_frequencies")),
    num_frequencies_out(config.get<int>(unique_name, "num_frequencies_out")),
    upchannelization_factor(config.get<int>(unique_name, "upchannelization_factor")),
    T_offset(upchan_output_offset(config, unique_name)),
    T_skip(T_offset - (cuda_number_of_taps - 1) * std::ptrdiff_t(upchannelization_factor) / 2),
    skip_rows(T_skip / 1024), bit_offset(int(T_skip % 1024)),
    overlap(div_ceil(
        bit_offset + (cuda_number_of_taps - 1) * std::ptrdiff_t(upchannelization_factor), 1024)),
    Fmin(config.get<int>(unique_name, "Fmin")), Fmax(config.get<int>(unique_name, "Fmax")),
    rfi_RFImask(config.get<std::string>(unique_name, "rfi_RFImask_name"), "RFImask",
                std::array<std::ptrdiff_t, 3>{buffer_depth * div_noremainder(num_times, 1024),
                                              num_frequencies, 128},
                std::array<std::string, 3>{"T8hi128", "F", "T8lo128"},
                std::array<std::ptrdiff_t, 3>{1024, 1, 8}, *this),
    upchannelized_rfi_RFImask(
        config.get<std::string>(unique_name, "upchannelized_rfi_RFImask_name"), "RFImask",
        std::array<std::ptrdiff_t, 3>{
            buffer_depth * div_noremainder(num_times, 1024 * upchannelization_factor),
            num_frequencies_out, 128},
        std::array<std::string, 3>{"T8hi128", "F", "T8lo128"},
        std::array<std::ptrdiff_t, 3>{1024 * upchannelization_factor, 1,
                                      8 * upchannelization_factor},
        *this),
    did_set_metadata(false)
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
    // Each output row needs U input rows plus the overlap; see `wait_on_precondition`
    if (upchannelization_factor + overlap > rfi_RFImask.get_ndarray().extent(0) / 2)
        FATAL_ERROR("The input ring buffer holds {:d} rows, but one output row needs {:d}",
                    rfi_RFImask.get_ndarray().extent(0), upchannelization_factor + overlap);

    rfi_RFImask.register_consumer();
    upchannelized_rfi_RFImask.register_producer();

    set_command_type(gpuCommandType::KERNEL);
}

cudaRFIMaskUpchannelizer::~cudaRFIMaskUpchannelizer() {}

int cudaRFIMaskUpchannelizer::wait_on_precondition() {
    // Output bit `tbar` covers the M*U input samples starting at `T_skip + U * tbar`, so that its
    // centre is aligned with the voltage upchannelizers' outputs. Skip the whole rows of `T_skip`
    // once, at startup; the kernel skips the remaining `bit_offset` bits.
    {
        const int errcode = rfi_RFImask.skip_at_start(skip_rows);
        if (errcode < 0)
            return errcode;
    }

    const std::ptrdiff_t read_max = rfi_RFImask.get_ndarray().extent(0) / 2;
    std::ptrdiff_t consumed = 0;
    const int in_errcode = rfi_RFImask.wait_and_claim_readable([&](const std::ptrdiff_t available) {
        using std::min;
        // Leave room for the look-ahead, then consume whole output rows (U input rows each)
        const std::ptrdiff_t usable = min(available, read_max) - overlap;
        consumed = usable <= 0 ? 0 : round_down(usable, upchannelization_factor);
        const std::ptrdiff_t read = consumed == 0 ? 0 : consumed + overlap;
        return read_descriptor_t{.claimed = consumed, .read = read};
    });
    if (in_errcode < 0)
        return in_errcode;

    const std::ptrdiff_t written = consumed / upchannelization_factor;
    DEBUG("Will consume {:d} input rows of rfi_RFImask and produce {:d} output rows for frame "
          "{:d}",
          consumed, written, gpu_frame_id);

    return upchannelized_rfi_RFImask.wait_for_writable(written);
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
    const std::ptrdiff_t size_out = upchannelized_rfi_RFImask.get_ndarray().extent(0);
    const std::ptrdiff_t pos_out = upchannelized_rfi_RFImask.get_write_valid().begin() % size_out;
    const std::ptrdiff_t num_rows_out =
        rfi_RFImask.get_read_claimed().size() / upchannelization_factor;

    launch_upchannelize_rfi_mask(
        reinterpret_cast<std::uint64_t*>(upchannelized_rfi_RFImask.get_ndarray().data()),
        reinterpret_cast<const std::uint64_t*>(rfi_RFImask.get_ndarray().data()), num_frequencies,
        num_frequencies_out, Fmin, Fmax, num_rows_out, size_in, pos_in, bit_offset, size_out,
        pos_out, upchannelization_factor, device.getStream(cuda_stream_id));

    return record_end_event();
}

void cudaRFIMaskUpchannelizer::finalize_frame() {
    rfi_RFImask.finish_read();
    upchannelized_rfi_RFImask.finish_write();

    cudaCommand::finalize_frame();
}
