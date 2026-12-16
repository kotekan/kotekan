#include "cudaPLMaskUpchannelizer.hpp" // for launch_upchannelize_pl_mask

#include "Config.hpp"                   // for Config
#include "DataType.hpp"                 // for uint1x8_t
#include "NDArray.hpp"                  // for NDArray
#include "NDArrayRingBuffer.hpp"        // for NDArrayRingBuffer, extent_t, read_descriptor_t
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
#include <functional>     // for function
#include <memory>         // for shared_ptr
#include <string>         // for string
#include <vector>         // for vector

using kotekan::div_ceil;
using kotekan::div_noremainder;
using kotekan::round_down;

// clang-format off
/**
 * @class cudaPLMaskUpchannelizer
 * @brief cudaCommand for upchannelizing the packet loss (PL) mask.
 *
 * @author Erik Schnetter
 *
 * Propagates the (already expanded) PL mask onto the upchannelized time grid. An upchannelized
 * sample depends on `M*U` consecutive input samples (M = PFB taps, U = upchannelization
 * factor), so an output sample is valid only if all of them are valid -- a logical AND that also
 * downsamples the time axis by `U`. Only input frequency channels [Fmin, Fmax) are processed; the
 * result is written to the output's channels [0, Fmax-Fmin), or, with `output_fine_frequencies`,
 * each coarse channel's mask to its `U` fine channels [0, (Fmax-Fmin)*U).
 *
 * @par GPU Memory
 * @gpu_mem Input expanded PL mask
 *   @gpu_mem_buffer       @c ring
 *   @gpu_mem_quantity     @c pl_mask
 *   @gpu_mem_type         @c uint1x8
 *   @gpu_mem_dim_name     [@c Thi64][@c F][@c P][@c D8][@c Tlo64]
 *   @gpu_mem_dim_scaling  [@c Thi64][@c F][@c P][@c D8][@c Tlo64]
 *   @gpu_mem_shape        [@c buffer_depth * num_times / 64][@c num_frequencies][@c num_polarizations]
 *                         [@c num_dishes / 8][@c 64 / 8]
 *   @gpu_mem_metadata     @c chordMetadata
 * @gpu_mem Output upchannelized expanded PL mask
 *   @gpu_mem_buffer       @c ring
 *   @gpu_mem_quantity     @c pl_mask
 *   @gpu_mem_type         @c uint1x8
 *   @gpu_mem_dim_name     [@c Thi64][@c F][@c P][@c D8][@c Tlo64]
 *   @gpu_mem_dim_scaling  [@c Thi64][@c F][@c P][@c D8][@c Tlo64]
 *   @gpu_mem_shape        [@c output_ring_num_times / 64]
 *                         [@c num_frequencies_out][@c num_polarizations][@c num_dishes / 8][@c 64 / 8]
 *   @gpu_mem_metadata     @c chordMetadata
 * @conf  buffer_depth                         Int.  The number of GPU frames used for pipelining.
 * @conf  num_times                            Int.  Number of time samples per frame (input cadence).
 * @conf  num_frequencies                      Int.  Number of (input) frequencies on this node.
 * @conf  num_frequencies_out                  Int.  Output frequency count (total available; the
 *                                                   buffer may over-allocate, only Fmax-Fmin, or
 *                                                   (Fmax-Fmin)*U, used).
 * @conf  num_polarizations                    Int.  Number of polarizations (2).
 * @conf  num_dishes                           Int.  Number of dishes.
 * @conf  upchannelization_factor              Int.  Time downsampling factor U (power of two).
 * @conf  output_ring_num_times                Int.  Optional. Size of the output ring buffer in
 *                                                   output samples. Default:
 *                                                   buffer_depth * num_times / U.
 * @conf  max_upchannelization_factor          Int.  The largest upchannelization factor used in
 *                                                   this run. As for the voltage upchannelizers,
 *                                                   the output begins at input sample
 *                                                   (M-1) * max_upchannelization_factor / 2.
 * @conf  upchan_output_alignment              Int.  Optional. As for the voltage upchannelizers,
 *                                                   the output start is rounded up to a multiple
 *                                                   of this many FPGA samples.
 * @conf  Fmin                                 Int.  First input coarse channel to process.
 * @conf  Fmax                                 Int.  One past the last input coarse channel.
 * @conf  output_fine_frequencies              Bool. Optional, default false. Write the mask
 *                                                   once per fine channel, as a consumer of the
 *                                                   upchannelized voltages needs it.
 * @conf  expanded_pl_mask_name                String.  Base name for the input pl_mask buffers.
 * @conf  upchannelized_expanded_pl_mask_name  String.  Base name for the output pl_mask buffers.
 */
// clang-format on
class cudaPLMaskUpchannelizer : public cudaCommand {
public:
    cudaPLMaskUpchannelizer(kotekan::Config& config, const std::string& unique_name,
                            kotekan::bufferContainer& host_buffers, cudaDeviceInterface& device,
                            const int instance_num);
    virtual ~cudaPLMaskUpchannelizer();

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
    const int num_frequencies;     // input frequency count
    const int num_frequencies_out; // output frequency count (total available; over-allocated)
    const int num_polarizations;
    const int num_dishes;
    const int upchannelization_factor;
    const int max_upchannelization_factor;
    // Output time offset relative to the input, in input samples
    const std::ptrdiff_t T_offset;
    // Number of input samples we skip at startup: whole `time_64` rows via the ring buffer, and the
    // remaining bits in the kernel
    const std::ptrdiff_t T_skip;
    const std::ptrdiff_t skip_rows;
    const int bit_offset;
    // Input coarse-channel range [Fmin, Fmax) to process; the output is written densely to channels
    // [0, Fmax-Fmin).
    const int Fmin;
    const int Fmax;
    // Number of output channels per input channel: 1, or U with `output_fine_frequencies`
    const int num_output_frequencies_per_input;
    const bool poison_buffers;

    // Kotekan buffer names
    const std::string expanded_pl_mask_name;
    const std::string upchannelized_expanded_pl_mask_name;

    // Buffers
    NDArrayRingBuffer<kotekan::uint1x8_t, 5> pl_expanded_mask;
    NDArrayRingBuffer<kotekan::uint1x8_t, 5> pl_upchannelized_expanded_mask;
    // Set once, on the first frame; see `NDArrayRingBuffer::set_metadata`
    bool did_set_metadata;
};

REGISTER_CUDA_COMMAND(cudaPLMaskUpchannelizer);

cudaPLMaskUpchannelizer::cudaPLMaskUpchannelizer(kotekan::Config& config,
                                                 const std::string& unique_name,
                                                 kotekan::bufferContainer& host_buffers,
                                                 cudaDeviceInterface& device,
                                                 const int instance_num) :
    cudaCommand(config, unique_name, host_buffers, device, instance_num, no_cuda_command_state,
                "cudaPLMaskUpchannelizer"),
    // Parameters
    buffer_depth(config.get<int>(unique_name, "buffer_depth")),
    num_times(config.get<int>(unique_name, "num_times")),
    num_frequencies(config.get<int>(unique_name, "num_frequencies")),
    num_frequencies_out(config.get<int>(unique_name, "num_frequencies_out")),
    num_polarizations(config.get<int>(unique_name, "num_polarizations")),
    num_dishes(config.get<int>(unique_name, "num_dishes")),
    upchannelization_factor(config.get<int>(unique_name, "upchannelization_factor")),
    max_upchannelization_factor(config.get<int>(unique_name, "max_upchannelization_factor")),
    T_offset(upchan_output_offset(config, unique_name)),
    T_skip(T_offset - (cuda_number_of_taps - 1) * std::ptrdiff_t(upchannelization_factor) / 2),
    skip_rows(T_skip / 64), bit_offset(int(T_skip % 64)),
    Fmin(config.get<int>(unique_name, "Fmin")), Fmax(config.get<int>(unique_name, "Fmax")),
    num_output_frequencies_per_input(
        config.get_default<bool>(unique_name, "output_fine_frequencies", false)
            ? upchannelization_factor
            : 1),
    poison_buffers(config.get_default<bool>(unique_name, "poison_buffers", false)),
    // Buffer names
    expanded_pl_mask_name(config.get<std::string>(unique_name, "expanded_pl_mask_name")),
    upchannelized_expanded_pl_mask_name(
        config.get<std::string>(unique_name, "upchannelized_expanded_pl_mask_name")),
    // Buffers. The output keeps the same elements; its frequency dimension is the (possibly
    // over-allocated) num_frequencies_out, of which only [0, (Fmax-Fmin)*R) is written.
    pl_expanded_mask(expanded_pl_mask_name, "pl_mask_exp",
                     std::array<std::ptrdiff_t, 5>{buffer_depth * div_noremainder(num_times, 64),
                                                   num_frequencies, num_polarizations,
                                                   div_noremainder(num_dishes, 8), 64 / 8},
                     std::array<std::string, 5>{"Thi64", "F", "P", "D8", "Tlo64"},
                     std::array<std::ptrdiff_t, 5>{64, 1, 1, 8, 8}, *this),
    pl_upchannelized_expanded_mask(
        upchannelized_expanded_pl_mask_name, "pl_mask_exp",
        std::array<std::ptrdiff_t, 5>{
            div_noremainder(config.get_default<int>(
                                unique_name, "output_ring_num_times",
                                div_noremainder(buffer_depth * num_times, upchannelization_factor)),
                            64),
            num_frequencies_out, num_polarizations, div_noremainder(num_dishes, 8), 64 / 8},
        std::array<std::string, 5>{"Thi64", "F", "P", "D8", "Tlo64"},
        std::array<std::ptrdiff_t, 5>{64 * upchannelization_factor, 1, 1, 8,
                                      8 * upchannelization_factor},
        *this),
    did_set_metadata(false)
//
{
    if (!(max_upchannelization_factor >= upchannelization_factor
          && (cuda_number_of_taps - 1) * max_upchannelization_factor % 2 == 0))
        FATAL_ERROR("Upchannelization factor {:d} with {:d} taps: max_upchannelization_factor={:d} "
                    "must not be smaller, and (taps-1)*max_upchannelization_factor must be even",
                    upchannelization_factor, cuda_number_of_taps, max_upchannelization_factor);
    if (!(0 <= Fmin && Fmin <= Fmax && Fmax <= num_frequencies))
        FATAL_ERROR("Invalid channel range: require 0 <= Fmin ({:d}) <= Fmax ({:d}) <= "
                    "num_frequencies ({:d})",
                    Fmin, Fmax, num_frequencies);
    if ((Fmax - Fmin) * num_output_frequencies_per_input > num_frequencies_out)
        FATAL_ERROR("Output buffer too small: (Fmax-Fmin)*R ({:d}*{:d}) > num_frequencies_out "
                    "({:d})",
                    Fmax - Fmin, num_output_frequencies_per_input, num_frequencies_out);

    // The kernel wraps ring indices with a power-of-two bitmask, so both ring sizes (the slowest,
    // "Thi64" dimension) must be powers of two.
    const std::ptrdiff_t in_size = pl_expanded_mask.get_ndarray().extent(0);
    const std::ptrdiff_t out_size = pl_upchannelized_expanded_mask.get_ndarray().extent(0);
    if (in_size <= 0 || (in_size & (in_size - 1)) != 0)
        FATAL_ERROR("pl_expanded_mask ring size {:d} is not a power of two", in_size);
    if (out_size <= 0 || (out_size & (out_size - 1)) != 0)
        FATAL_ERROR("pl_upchannelized_expanded_mask ring size {:d} is not a power of two",
                    out_size);

    pl_expanded_mask.register_consumer();
    pl_upchannelized_expanded_mask.register_producer();

    set_command_type(gpuCommandType::KERNEL);
}

cudaPLMaskUpchannelizer::~cudaPLMaskUpchannelizer() {}

int cudaPLMaskUpchannelizer::wait_on_precondition() {
    // The kernel starts `bit_offset` bits into the first row and reads (M-1)*U input bits past the
    // data it consumes (the PFB forward stencil). In time_64 row units that is `overlap` extra rows
    // that must be readable but are not advanced; the next invocation reads them again.
    const std::ptrdiff_t overlap = div_ceil(
        bit_offset + (cuda_number_of_taps - 1) * std::ptrdiff_t(upchannelization_factor), 64);
    const std::ptrdiff_t in_ringbuf = pl_expanded_mask.get_ndarray().extent(0);
    const std::ptrdiff_t read_max = in_ringbuf / 4;

    // Output bit `tbar` covers the M*U input samples starting at `T_skip + U * tbar`, so that its
    // centre is aligned with the voltage upchannelizers' outputs (see `execute`). Skip the whole
    // rows of `T_skip` once, at startup; the kernel skips the remaining `bit_offset` bits.
    {
        const int errcode = pl_expanded_mask.skip_at_start(skip_rows);
        if (errcode < 0)
            return errcode;
    }

    DEBUG("Waiting for pl_expanded_mask input ringbuffer data for frame {:d}...", gpu_frame_id);
    std::ptrdiff_t consumed = 0;
    const int in_errcode =
        pl_expanded_mask.wait_and_claim_readable([&](const std::ptrdiff_t available) {
            using std::min;
            // Leave room for the look-ahead, then round the consumed amount down to a multiple of U
            // (so the output is a whole number of `time_64` rows).
            const std::ptrdiff_t usable = min(available, read_max) - overlap;
            consumed = usable <= 0 ? 0 : round_down(usable, upchannelization_factor);
            const std::ptrdiff_t read = consumed == 0 ? 0 : consumed + overlap;
            return read_descriptor_t{.claimed = consumed, .read = read};
        });
    if (in_errcode < 0)
        return in_errcode;

    const std::ptrdiff_t written = consumed / upchannelization_factor;
    DEBUG("Done waiting for pl_expanded_mask for frame {:d}; will consume {:d} input rows and "
          "produce {:d} output rows",
          gpu_frame_id, consumed, written);

    const int out_errcode = pl_upchannelized_expanded_mask.wait_for_writable(written);
    if (out_errcode < 0)
        return out_errcode;

    return 0;
}

cudaEvent_t cudaPLMaskUpchannelizer::execute(cudaPipelineState& /*pipestate*/,
                                             const std::vector<cudaEvent_t>& /*pre_events*/) {
    pre_execute();
    record_start_event();

    pl_expanded_mask.check_metadata();
    // Set the ring buffer metadata once; see `NDArrayRingBuffer::set_metadata`
    if (instance_num == 0 && !did_set_metadata) {
        did_set_metadata = true;
        pl_upchannelized_expanded_mask.set_metadata(pl_expanded_mask.get_metadata());
        // The upchannelizer downsamples the time axis by `upchannelization_factor`, and output
        // frequencies `R*f` to `R*f+R-1` are input frequency `Fmin + f` (all other metadata is
        // copied by set_metadata above).
        const auto& in_meta = pl_expanded_mask.get_metadata();
        const auto& out_meta = pl_upchannelized_expanded_mask.get_metadata();
        out_meta->set_time_downsampling_fpga(in_meta->get_time_downsampling_fpga()
                                             * upchannelization_factor);
        const std::vector<int> in_coarse_freq = in_meta->get_coarse_freq();
        const std::vector<int> in_freq_upchan_factor = in_meta->get_freq_upchan_factor();
        const std::vector<int> in_freq_upchan_index = in_meta->get_freq_upchan_index();
        if (!(std::ptrdiff_t(in_coarse_freq.size()) == num_frequencies
              && in_freq_upchan_factor.size() == in_coarse_freq.size()
              && in_freq_upchan_index.size() == in_coarse_freq.size()))
            FATAL_ERROR("Input buffer pl_expanded_mask has {:d} frequencies, but its metadata "
                        "list {:d} coarse frequencies, {:d} upchannelization factors and {:d} "
                        "upchannelization indices",
                        num_frequencies, in_coarse_freq.size(), in_freq_upchan_factor.size(),
                        in_freq_upchan_index.size());
        const int R = num_output_frequencies_per_input;
        std::vector<int> out_coarse_freq, out_freq_upchan_factor, out_freq_upchan_index;
        for (int f = Fmin; f < Fmax; ++f) {
            for (int r = 0; r < R; ++r) {
                out_coarse_freq.push_back(in_coarse_freq.at(f));
                out_freq_upchan_factor.push_back(in_freq_upchan_factor.at(f) * R);
                out_freq_upchan_index.push_back(in_freq_upchan_index.at(f) * R + r);
            }
        }
        out_meta->set_coarse_freq(out_coarse_freq);
        out_meta->set_freq_upchan_factor(out_freq_upchan_factor);
        out_meta->set_freq_upchan_index(out_freq_upchan_index);
        // Output bit `tbar` covers input samples [T_skip + U * tbar, T_skip + U * tbar + M * U).
        // Timestamps point to the beginning of a sample, so the output sample centred on this
        // window begins at input sample `T_offset + U * tbar`, as for the voltage upchannelizers.
        // (`time_downsampling_fpga` counts whole `time_64` rows, i.e. 64 input samples.)
        if (in_meta->has_fpga_seq_num())
            out_meta->set_fpga_seq_num(
                in_meta->get_fpga_seq_num()
                + T_offset * div_noremainder(in_meta->get_time_downsampling_fpga(), 64));
    }

    kotekan::uint1x8_t* const in_memory = pl_expanded_mask.get_ndarray().data();
    kotekan::uint1x8_t* const out_memory = pl_upchannelized_expanded_mask.get_ndarray().data();

    // Ring buffer geometry, in time_64 rows. The positions wrap into the actual array index to
    // avoid overflow inside the kernel.
    const std::ptrdiff_t size_in = pl_expanded_mask.get_ndarray().extent(0);
    const std::ptrdiff_t pos_in = pl_expanded_mask.get_read_valid().begin() % size_in;
    const std::ptrdiff_t size_out = pl_upchannelized_expanded_mask.get_ndarray().extent(0);
    const std::ptrdiff_t pos_out =
        pl_upchannelized_expanded_mask.get_write_valid().begin() % size_out;

    // Number of input rows to consume (excludes the look-ahead); the kernel produces
    // num_times_64 / U output rows.
    const std::ptrdiff_t num_times_64 = pl_expanded_mask.get_read_claimed().size();
    // Inner (fast) dimension as `uint64` elements: P * (D/8). Each such element packs the 64
    // "Tlo64" time bits; the frequency axis (read range [Fmin, Fmax)) is handled separately.
    const std::ptrdiff_t num_elements =
        std::ptrdiff_t(num_polarizations) * div_noremainder(num_dishes, 8);

    launch_upchannelize_pl_mask(reinterpret_cast<std::uint64_t*>(out_memory),
                                reinterpret_cast<const std::uint64_t*>(in_memory), num_elements,
                                num_frequencies, num_frequencies_out, Fmin, Fmax,
                                num_output_frequencies_per_input, num_times_64, size_in, pos_in,
                                bit_offset, size_out, pos_out, upchannelization_factor,
                                device.getStream(cuda_stream_id));

    return record_end_event();
}

void cudaPLMaskUpchannelizer::finalize_frame() {
    // Advance the ring buffers
    pl_expanded_mask.finish_read();
    pl_upchannelized_expanded_mask.finish_write();

    cudaCommand::finalize_frame();
}
