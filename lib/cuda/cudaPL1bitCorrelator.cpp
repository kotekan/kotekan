#include "Config.hpp"              // for Config
#include "DataType.hpp"            // for uint1x8_t
#include "NDArray.hpp"             // for NDArray
#include "NDArrayBuffer.hpp"       // for NDArrayBuffer
#include "NDArrayRingBuffer.hpp"   // for NDArrayRingBuffer, extent_t, read_descriptor_t
#include "bufferContainer.hpp"     // for bufferContainer
#include "chordMetadata.hpp"       // for chordMetadata
#include "cudaCommand.hpp"         // for cudaCommand, cudaPipelineState, REGISTER_CUDA_COMMAND
#include "cudaDeviceInterface.hpp" // for cudaDeviceInterface
#include "cudaMemsetInt.hpp"       // for cudaMemsetInt
#include "div.hpp"                 // for div_noremainder, num_triangle_blocks, round_down
#include "gpuCommand.hpp"          // for gpuCommandType
#include "kotekanLogging.hpp"      // for DEBUG, ERROR, FATAL_ERROR
#include "n2k/pl_kernels.hpp"      // for launch_pl_1bit_correlator

#include "fmt.hpp" // for compile_string_to_view

#include <array>          // for array
#include <cassert>        // for assert
#include <cstddef>        // for ptrdiff_t
#include <cstdint>        // for int32_t
#include <driver_types.h> // for cudaEvent_t, CUevent_st, CUstream_st
#include <functional>     // for function
#include <memory>         // for allocator, shared_ptr, __shared_ptr_access
#include <string>         // for basic_string, string
#include <sys/types.h>    // for uint, ulong
#include <vector>         // for vector

using kotekan::div_noremainder;
using kotekan::num_triangle_blocks;
using kotekan::round_down;

namespace {} // namespace

/**
 * @class cudaPL1bitCorrelator
 * @brief cudaCommand for the 1-bit correlator generating the N2 counts.
 *
 * @author Erik Schnetter
 *
 * @par GPU Memory
 * @gpu_mem Input expanded PL mask
 *   @gpu_mem_buffer    @c ring
 *   @gpu_mem_quantity  @c pl_mask
 *   @gpu_mem_type      @c uint1x8
 *   @gpu_mem_dim_name  [@c Thi64][@c F][@c P][@c D8][@c Tlo64]
 *   @gpu_mem_shape     [@c input_ring_num_times / 64][@c num_frequencies][@c num_polarizations]
 *                      [@c num_dishes / 8][@c 64 / 8]
 *   @gpu_mem_metadata  @c chordMetadata
 * @gpu_mem Input RFI mask ringbuffer
 *   @gpu_mem_buffer    @c ring
 *   @gpu_mem_quantity  @c RFImask
 *   @gpu_mem_type      @c uint1x8
 *   @gpu_mem_dim_name  [@c T8hi128][@c F][@c T8lo128]
 *   @gpu_mem_shape     [@c input_ring_num_times / 8 / 128][@c num_local_freq][@c 2][@c 128]
 *   @gpu_mem_metadata  @c chordMetadata
 * @gpu_mem Output N2 counts array
 *   @gpu_mem_buffer    @c standard
 *   @gpu_mem_quantity  @c n2k_counts
 *   @gpu_mem_type      @c int32
 *   @gpu_mem_dim_name  [@c Tc][@c F][@c D8Phi][@c D8Plo1[@c D8Plo2]
 *   @gpu_mem_shape     [@c num_subintegrations][@c num_frequencies][@c triangle_num_blocks]
 *                      [@c blocksize][@c blocksize]
 *   @gpu_mem_metadata  @c chordMetadata
 * @conf  buffer_depth           Int.     The number of GPU frames used for pipelining commands.
 * @conf  num_times              Int.     Number of time samples per frame.
 * @conf  num_frequenciees       Int.     Number of frequencies handled by this X-Engine node.
 * @conf  num_polarizations      Int.     Number of polarizations (2)
 * @conf  num_dishes             Int.     Number of dishes
 * @conf  sub_integration_ntime  Int.     Number of time samples that will be summed into the
 * @conf  input_ring_num_times   Int.     Optional. Size of the input ring buffers in time
 *                                        samples. Default: buffer_depth * num_times.
 * @conf  pl_expanded_mask_name  String.  Base name for the pl_expanded_mask buffers.
 * @conf  rfi_RFImask_name       String.  Base name for the RFI mask buffers.
 * @conf  n2k_counts_name        String.  Base name for the N2 counts buffers.
 * @conf  input_upchannelization_factor Int. Optional, default 1. For U > 1 the inputs are masks for
 *                                        the output of a U-fold upchannelizer; the times above
 *                                        count upchannelized samples, U FPGA samples each.
 */
class cudaPL1bitCorrelator : public cudaCommand {
public:
    cudaPL1bitCorrelator(kotekan::Config& config, const std::string& unique_name,
                         kotekan::bufferContainer& host_buffers, cudaDeviceInterface& device,
                         const int instance_num);
    virtual ~cudaPL1bitCorrelator();

    int wait_on_precondition() override;
    cudaEvent_t execute(cudaPipelineState& pipestate,
                        const std::vector<cudaEvent_t>& pre_events) override;
    void finalize_frame() override;

private:
    // Parameters
    const int buffer_depth;
    const int num_times;
    const int num_frequencies;
    const int num_polarizations;
    const int num_dishes;
    const int n2k_sub_integration_ntime;
    // FPGA samples per input time sample
    const int upchannelization_factor;
    // Size of the input ring buffers in time samples
    const int input_ring_num_times;
    const bool poison_buffers;

    // Kotekan buffer names
    const std::string pl_expanded_mask_name;
    const std::string rfi_RFImask_name;
    const std::string n2k_counts_name;

    // Buffers
    NDArrayRingBuffer<kotekan::uint1x8_t, 5> pl_expanded_mask;
    NDArrayRingBuffer<kotekan::uint1x8_t, 3> rfi_RFImask;
    NDArrayBuffer<std::int32_t, 5> n2k_counts;
};

REGISTER_CUDA_COMMAND(cudaPL1bitCorrelator);

cudaPL1bitCorrelator::cudaPL1bitCorrelator(kotekan::Config& config, const std::string& unique_name,
                                           kotekan::bufferContainer& host_buffers,
                                           cudaDeviceInterface& device, const int instance_num) :
    cudaCommand(config, unique_name, host_buffers, device, instance_num, no_cuda_command_state,
                "cudaPL1bitCorrelator"),
    // Parameters
    buffer_depth(config.get<int>(unique_name, "buffer_depth")),
    num_times(config.get<int>(unique_name, "num_times")),
    num_frequencies(config.get<int>(unique_name, "num_frequencies")),
    num_polarizations(config.get<int>(unique_name, "num_polarizations")),
    num_dishes(config.get<int>(unique_name, "num_dishes")),
    n2k_sub_integration_ntime(config.get<int>(unique_name, "sub_integration_ntime")),
    upchannelization_factor(
        config.get_default<int>(unique_name, "input_upchannelization_factor", 1)),
    input_ring_num_times(
        config.get_default<int>(unique_name, "input_ring_num_times", buffer_depth * num_times)),
    poison_buffers(config.get_default<bool>(unique_name, "poison_buffers", false)),
    // Buffer names
    pl_expanded_mask_name(config.get<std::string>(unique_name, "pl_expanded_mask_name")),
    rfi_RFImask_name(config.get<std::string>(unique_name, "rfi_RFImask_name")),
    n2k_counts_name(config.get<std::string>(unique_name, "n2k_counts_name")),
    // Buffers
    pl_expanded_mask(pl_expanded_mask_name, "pl_mask_exp",
                     std::array<std::ptrdiff_t, 5>{div_noremainder(input_ring_num_times, 64),
                                                   num_frequencies, num_polarizations,
                                                   div_noremainder(num_dishes, 8), 64 / 8},
                     std::array<std::string, 5>{"Thi64", "F", "P", "D8", "Tlo64"},
                     {64 * upchannelization_factor, 1, 1, 8, 8 * upchannelization_factor}, *this),
    rfi_RFImask(rfi_RFImask_name, "RFImask",
                std::array<std::ptrdiff_t, 3>{div_noremainder(input_ring_num_times, 8 * 128),
                                              num_frequencies, 128},
                std::array<std::string, 3>{"T8hi128", "F", "T8lo128"},
                {8 * 128 * upchannelization_factor, 1, 8 * upchannelization_factor}, *this),
    n2k_counts([&]() {
        const auto pl_mask_dimscaling_time = pl_expanded_mask.get_ndarray().dimscaling(0);
        const auto n2k_dimscaling_time =
            n2k_sub_integration_ntime * div_noremainder(pl_mask_dimscaling_time, 64);

        // aka "nt_outer" in n2k.hpp
        const int num_subintegrations = div_noremainder(num_times, n2k_sub_integration_ntime);
        const int blocksize = 8;
        const int triangle_num_blocks =
            num_triangle_blocks(num_polarizations * num_dishes / 8, blocksize);
        const std::array<std::ptrdiff_t, 5> n2k_lengths{num_subintegrations, num_frequencies,
                                                        triangle_num_blocks, blocksize, blocksize};
        const std::array<std::string, 5> n2k_dimnames{"Tc", "F", "D8Phi", "D8Plo1", "D8Plo2"};
        const std::array<std::ptrdiff_t, 5> n2k_dimscalings{n2k_dimscaling_time, 1, 64, 8, 8};
        return NDArrayBuffer<std::int32_t, 5>(n2k_counts_name, "n2k_counts", n2k_lengths,
                                              n2k_dimnames, n2k_dimscalings, *this);
    }())
//
{
    if (num_polarizations <= 0 || num_dishes <= 0)
        FATAL_ERROR("num_polarizations ({:d}) and num_dishes ({:d}) must be positive",
                    num_polarizations, num_dishes);

    if (num_dishes % 8 != 0)
        FATAL_ERROR("num_dishes ({:d}) must be divisible by eight", num_dishes);
    // The n2k count kernel currently implements 16 and 128 stations (after downsampling by 8);
    // every other geometry takes the fallback in execute(), which pretends there is no packet loss.
    {
        const int Sds = num_dishes / 8 * num_polarizations;
        if (Sds != 16 && Sds != 128)
            ERROR("The 1-bit correlator calculating the n2k counts is not yet implemented for {:d} "
                  "dishes. Pretending there is no packet loss; the n2k counts will be wrong if "
                  "there is.",
                  num_dishes);
    }

    pl_expanded_mask.register_consumer();
    rfi_RFImask.register_consumer();
    n2k_counts.register_producer();

    set_command_type(gpuCommandType::KERNEL);
}

cudaPL1bitCorrelator::~cudaPL1bitCorrelator() {}

int cudaPL1bitCorrelator::wait_on_precondition() {
    // Wait for data to be available in input ringbuffers
    DEBUG("Waiting for pl_expanded_mask input ringbuffer data for frame {:d}...", gpu_frame_id);
    const int pl_expanded_mask_errcode =
        pl_expanded_mask.wait_and_claim_readable([&](const std::ptrdiff_t available_elements) {
            // We measure the expanded pl mask in "coarse" time samples
            const auto pl_num_times = div_noremainder(num_times, 64);
            if (available_elements < pl_num_times)
                return read_descriptor_t{.claimed = 0, .read = 0};
            else
                return read_descriptor_t{.claimed = pl_num_times, .read = pl_num_times};
        });
    if (pl_expanded_mask_errcode < 0)
        return pl_expanded_mask_errcode;
    DEBUG("Done waiting for pl_expanded_mask input ringbuffer data for frame {:d}.", gpu_frame_id);

    DEBUG("Waiting for rfi_RFImask input ringbuffer data for frame {:d}...", gpu_frame_id);
    const int rfi_RFImask_errcode =
        rfi_RFImask.wait_and_claim_readable([&](const std::ptrdiff_t available_elements) {
            // We measure the rfi mask in "coarse" time samples
            const auto rfi_num_times = div_noremainder(num_times, 8 * 128);
            if (available_elements < rfi_num_times)
                return read_descriptor_t{.claimed = 0, .read = 0};
            else
                return read_descriptor_t{.claimed = rfi_num_times, .read = rfi_num_times};
        });
    if (rfi_RFImask_errcode < 0)
        return rfi_RFImask_errcode;
    DEBUG("Done waiting for rfi_RFImask input ringbuffer data for frame {:d}.", gpu_frame_id);

    return 0;
}

cudaEvent_t cudaPL1bitCorrelator::execute(cudaPipelineState& /*pipestate*/,
                                          const std::vector<cudaEvent_t>& /*pre_events*/) {
    pre_execute();
    record_start_event();

    pl_expanded_mask.check_metadata();
    rfi_RFImask.check_metadata();
    n2k_counts.set_metadata(pl_expanded_mask.get_metadata());

    const std::shared_ptr<const chordMetadata> pl_meta = pl_expanded_mask.get_metadata();
    const std::shared_ptr<const chordMetadata> rfi_meta = rfi_RFImask.get_metadata();
    const std::shared_ptr<chordMetadata> n2k_counts_meta = n2k_counts.get_metadata();

    // Ensure consistency
    assert(pl_meta->get_fpga_seq_num()
               + pl_expanded_mask.get_read_valid().begin() * pl_meta->get_time_downsampling_fpga()
           == rfi_meta->get_fpga_seq_num()
                  + rfi_RFImask.get_read_valid().begin() * rfi_meta->get_time_downsampling_fpga());

    // The input ringbuffers do not contain time-dependent metadata,
    // so we must reconstruct it here. (fpga_seq_num)
    n2k_counts_meta->set_fpga_seq_num(rfi_meta->get_fpga_seq_num()
                                      + rfi_RFImask.get_read_valid().begin()
                                            * rfi_meta->get_time_downsampling_fpga());

    // The PL mask time_downsampling_factor includes a factor of 64 from
    // the fast time axis which is eaten up by the correlator.
    n2k_counts_meta->set_time_downsampling_fpga(
        n2k_sub_integration_ntime * div_noremainder(pl_meta->get_time_downsampling_fpga(), 64));

    // Set poison for debug checks.
    if (poison_buffers)
        n2k_counts.set_to_poison(0xff);

    // The ringbuffering here is fishy. We should fix the kernel instead.

    const std::ptrdiff_t pl_time_offset =
        pl_expanded_mask.get_read_valid().begin() % pl_expanded_mask.get_ndarray().extent(0);
    // Ensure there is no ring-buffer wrap-around
    assert((pl_expanded_mask.get_read_valid().end() - 1) % pl_expanded_mask.get_ndarray().extent(0)
           >= pl_time_offset);
    const kotekan::uint1x8_t* const pl_expanded_mask_memory =
        &pl_expanded_mask.get_ndarray()(pl_time_offset, 0, 0, 0, 0);

    const std::ptrdiff_t rfi_time_offset =
        rfi_RFImask.get_read_valid().begin() % rfi_RFImask.get_ndarray().extent(0);
    assert((rfi_RFImask.get_read_valid().end() - 1) % rfi_RFImask.get_ndarray().extent(0)
           >= rfi_time_offset);
    // Ensure there is no ring-buffer wrap-around
    assert((rfi_RFImask.get_read_valid().end() - 1) % rfi_RFImask.get_ndarray().extent(0)
           >= rfi_time_offset);
    const kotekan::uint1x8_t* const rfi_RFImask_memory =
        &rfi_RFImask.get_ndarray()(rfi_time_offset, 0, 0);

    std::int32_t* const n2k_counts_memory = n2k_counts.get_ndarray().data();

    // This is a "fake" stride, it just needs to be large enough to linearize array indices without
    // overlapping
    const int rfimask_fstride = num_times;
    const int T = num_times;
    const int F = num_frequencies;
    const int Sds = num_dishes / 8 * num_polarizations;
    const int Nds = n2k_sub_integration_ntime;

    if (Sds == 16 || Sds == 128) {
        // These cases are implemented in n2k
        n2k::launch_pl_1bit_correlator(
            n2k_counts_memory, (const ulong*)pl_expanded_mask_memory,
            (const uint*)rfi_RFImask_memory, rfimask_fstride,
            T,   // number of time samples before correlation
            F,   // number of frequency channels
            Sds, // number of stations (after downsampling by 8)
            Nds, // downsampling factor of counts array, relative to baseband
            device.getStream(cuda_stream_id));
    } else {
        // Not implemented in n2k for this geometry (reported once in the constructor): pretend
        // that there is no packet loss.
        cudaMemsetInt(n2k_counts_memory, Nds, n2k_counts.get_ndarray().size());
    }

    if (poison_buffers)
        n2k_counts.check_for_poison(0xff);

    return record_end_event();
}

void cudaPL1bitCorrelator::finalize_frame() {
    // Advance the ring buffers
    pl_expanded_mask.finish_read();
    rfi_RFImask.finish_read();

    cudaCommand::finalize_frame();
}
