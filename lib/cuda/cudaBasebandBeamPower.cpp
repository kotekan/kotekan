#include "cudaBasebandBeamPower.hpp" // for launch_bb_power

#include "Config.hpp"              // for Config
#include "DataType.hpp"            // for uint1x8_t, int4x2_swapped_withoffset, GetType_t
#include "NDArray.hpp"             // for NDArray
#include "NDArrayBuffer.hpp"       // for NDArrayBuffer
#include "NDArrayRingBuffer.hpp"   // for NDArrayRingBuffer, read_descriptor_t
#include "bufferContainer.hpp"     // for bufferContainer
#include "chordMetadata.hpp"       // for chordMetadata
#include "cudaCommand.hpp"         // for cudaCommand, cudaPipelineState, REGISTER_CUDA_COMMAND
#include "cudaDeviceInterface.hpp" // for cudaDeviceInterface
#include "div.hpp"                 // for div_noremainder
#include "gpuCommand.hpp"          // for gpuCommandType
#include "kotekanLogging.hpp"      // for DEBUG, FATAL_ERROR

#include "fmt.hpp" // for compile_string_to_view

#include <array>          // for array
#include <cstddef>        // for ptrdiff_t
#include <cstdint>        // for uint8_t, uint16_t, uint64_t, uintptr_t
#include <driver_types.h> // for cudaEvent_t
#include <memory>         // for shared_ptr
#include <string>         // for string
#include <vector>         // for vector

using kotekan::div_noremainder;

/**
 * @class cudaBasebandBeamPower
 * @brief cudaCommand for the power of the baseband beams, averaged in time.
 *
 * For each beam, frequency and output time bin: 512 times the mean of |J|^2 over the bin's
 * samples of both polarizations that the baseband beamformer PL mask marks valid, as uint16. If
 * X and Y have the same valid samples, that is 256 times the mean of |J_X|^2 + |J_Y|^2. If they
 * do not, the polarization with more valid samples has more weight. The value is 0 for a bin
 * without a valid sample, as it is for a beam that is off. The beamformer limits each component
 * to ±7, so the value is at most 50176; a larger value would saturate at 65535.
 *
 * The power is that of the beamformer's int4 output. It is too low where the beam voltage
 * reaches the int4 range, so `bb_gain` must leave room for the brightest source. The number of
 * clipped samples is not reported.
 *
 * The beams are read from the baseband beamformer's per-frame output, and one frame of the PL mask
 * ring buffer is claimed with each frame of beams; the two must start at the same FPGA sample.
 *
 * @par GPU Memory
 * @gpu_mem Input baseband beams
 *   @gpu_mem_buffer    @c array
 *   @gpu_mem_quantity  @c J
 *   @gpu_mem_type      @c int4x2_swapped_withoffset
 *   @gpu_mem_dim_name  [@c Thi][@c B][@c F][@c P][@c T]
 *   @gpu_mem_shape     [1][@c bb_num_beams][@c num_frequencies][2][@c num_times]
 *   @gpu_mem_metadata  @c chordMetadata
 * @gpu_mem Input baseband beamformer PL mask
 *   @gpu_mem_buffer    @c ring
 *   @gpu_mem_quantity  @c bb_pl_mask
 *   @gpu_mem_type      @c uint1x8
 *   @gpu_mem_dim_name  [@c Thi64][@c F][@c P][@c Tlo64]
 *   @gpu_mem_shape     [@c buffer_depth * num_times / 64][@c num_frequencies][2][@c 64 / 8]
 *   @gpu_mem_metadata  @c chordMetadata
 * @gpu_mem Output power
 *   @gpu_mem_buffer    @c array
 *   @gpu_mem_quantity  @c bb_power
 *   @gpu_mem_type      @c uint16
 *   @gpu_mem_dim_name  [@c Tbp][@c B][@c F]
 *   @gpu_mem_shape     [@c num_times / num_times_per_output][@c bb_num_beams][@c num_frequencies]
 *   @gpu_mem_metadata  @c chordMetadata
 * @conf  buffer_depth          Int.     The number of GPU frames used for pipelining commands.
 * @conf  num_times             Int.     Number of time samples per frame.
 * @conf  num_times_per_output  Int.     Time samples per output bin. A multiple of 64 that
 *                                       divides num_times into at most 512 bins.
 * @conf  num_frequencies       Int.     Number of frequencies handled by this GPU.
 * @conf  bb_num_beams          Int.     Number of beams.
 * @conf  bb_beams_name         String.  Base name for the input beams.
 * @conf  bb_pl_mask_name       String.  Base name for the input PL mask.
 * @conf  bb_power_name         String.  Base name for the output power.
 */
class cudaBasebandBeamPower : public cudaCommand {
public:
    cudaBasebandBeamPower(kotekan::Config& config, const std::string& unique_name,
                          kotekan::bufferContainer& host_buffers, cudaDeviceInterface& device,
                          const int instance_num);
    virtual ~cudaBasebandBeamPower();

    int wait_on_precondition() override;
    cudaEvent_t execute(cudaPipelineState& pipestate,
                        const std::vector<cudaEvent_t>& pre_events) override;
    void finalize_frame() override;

private:
    /// Stops kotekan unless `value` is a multiple of 64 that divides num_times into at most
    /// bb_power_max_num_outputs bins; returns `value`
    int check_num_times_per_output(int value);

    // Parameters
    const int buffer_depth;
    const int num_times;
    const int num_times_per_output;
    const int num_frequencies;
    const int bb_num_beams;

    // Buffers
    NDArrayBuffer<kotekan::GetType_t<kotekan::int4x2_swapped_withoffset>, 5> bb_beams;
    NDArrayRingBuffer<kotekan::uint1x8_t, 4> bb_pl_mask;
    NDArrayBuffer<std::uint16_t, 3> bb_power;
};

REGISTER_CUDA_COMMAND(cudaBasebandBeamPower);

cudaBasebandBeamPower::cudaBasebandBeamPower(kotekan::Config& config,
                                             const std::string& unique_name,
                                             kotekan::bufferContainer& host_buffers,
                                             cudaDeviceInterface& device, const int instance_num) :
    cudaCommand(config, unique_name, host_buffers, device, instance_num, no_cuda_command_state,
                "cudaBasebandBeamPower"),
    // Parameters
    buffer_depth(config.get<int>(unique_name, "buffer_depth")),
    num_times(config.get<int>(unique_name, "num_times")),
    num_times_per_output(
        check_num_times_per_output(config.get<int>(unique_name, "num_times_per_output"))),
    num_frequencies(config.get<int>(unique_name, "num_frequencies")),
    bb_num_beams(config.get<int>(unique_name, "bb_num_beams")),
    // Buffers
    bb_beams(config.get<std::string>(unique_name, "bb_beams_name"), "J",
             std::array<std::ptrdiff_t, 5>{1, bb_num_beams, num_frequencies, 2, num_times},
             std::array<std::string, 5>{"Thi", "B", "F", "P", "T"},
             std::array<std::ptrdiff_t, 5>{num_times, 1, 1, 1, 1}, *this),
    bb_pl_mask(config.get<std::string>(unique_name, "bb_pl_mask_name"), "bb_pl_mask",
               std::array<std::ptrdiff_t, 4>{buffer_depth * div_noremainder(num_times, 64),
                                             num_frequencies, 2, 64 / 8},
               std::array<std::string, 4>{"Thi64", "F", "P", "Tlo64"},
               std::array<std::ptrdiff_t, 4>{64, 1, 1, 8}, *this),
    bb_power(config.get<std::string>(unique_name, "bb_power_name"), "bb_power",
             std::array<std::ptrdiff_t, 3>{div_noremainder(num_times, num_times_per_output),
                                           bb_num_beams, num_frequencies},
             std::array<std::string, 3>{"Tbp", "B", "F"},
             std::array<std::ptrdiff_t, 3>{num_times_per_output, 1, 1}, *this)
//
{
    bb_beams.register_consumer();
    bb_pl_mask.register_consumer();
    bb_power.register_producer();

    set_command_type(gpuCommandType::KERNEL);
}

cudaBasebandBeamPower::~cudaBasebandBeamPower() {}

int cudaBasebandBeamPower::check_num_times_per_output(const int value) {
    if (value <= 0 || value % 64 != 0)
        FATAL_ERROR("num_times_per_output is {:d}, but must be a positive multiple of 64", value);
    if (num_times <= 0 || num_times % value != 0)
        FATAL_ERROR("num_times is {:d}, but must be a positive multiple of num_times_per_output "
                    "({:d})",
                    num_times, value);
    if (num_times / value > bb_power_max_num_outputs)
        FATAL_ERROR("num_times / num_times_per_output is {:d}, but must be at most {:d}",
                    num_times / value, bb_power_max_num_outputs);
    return value;
}

int cudaBasebandBeamPower::wait_on_precondition() {
    // One frame of the PL mask per frame of beams
    const std::ptrdiff_t rows = div_noremainder(num_times, 64);
    DEBUG("Waiting for {:d} rows of the bb_pl_mask input ringbuffer for frame {:d}...", rows,
          gpu_frame_id);
    return bb_pl_mask.wait_and_claim_readable([&](const std::ptrdiff_t available) {
        return available >= rows ? read_descriptor_t{.claimed = rows, .read = rows}
                                 : read_descriptor_t{.claimed = 0, .read = 0};
    });
}

cudaEvent_t cudaBasebandBeamPower::execute(cudaPipelineState& /*pipestate*/,
                                           const std::vector<cudaEvent_t>& /*pre_events*/) {
    pre_execute();
    record_start_event();

    bb_beams.check_metadata();
    bb_pl_mask.check_metadata();

    // The beams and the PL mask rows just claimed must cover the same samples
    const std::shared_ptr<const chordMetadata> beams_meta = bb_beams.get_metadata();
    const std::shared_ptr<const chordMetadata> mask_meta = bb_pl_mask.get_metadata();
    const std::int64_t mask_seq =
        mask_meta->get_fpga_seq_num()
        + bb_pl_mask.get_read_valid().begin() * bb_pl_mask.get_ndarray().dimscaling(0);
    if (std::int64_t(beams_meta->get_fpga_seq_num()) != mask_seq)
        FATAL_ERROR("The beams begin at FPGA sequence number {:d}, but the PL mask rows read "
                    "with them at {:d}",
                    beams_meta->get_fpga_seq_num(), mask_seq);

    // Time axis and frequencies are those of the beams; the frame covers num_times samples
    bb_power.set_metadata(beams_meta);
    bb_power.get_metadata()->set_time_downsampling_fpga(num_times_per_output);

    // The kernel reads the beams 16 bytes at a time
    if (reinterpret_cast<std::uintptr_t>(bb_beams.get_ndarray().data()) % 16 != 0)
        FATAL_ERROR("The beams in GPU memory are not 16-byte aligned");

    const std::ptrdiff_t ringbuf_size = bb_pl_mask.get_ndarray().extent(0);
    launch_bb_power(reinterpret_cast<std::uint16_t*>(bb_power.get_ndarray().data()),
                    reinterpret_cast<const std::uint8_t*>(bb_beams.get_ndarray().data()),
                    reinterpret_cast<const std::uint64_t*>(bb_pl_mask.get_ndarray().data()),
                    bb_num_beams, num_frequencies, num_times, num_times_per_output, ringbuf_size,
                    bb_pl_mask.get_read_valid().begin() % ringbuf_size,
                    device.getStream(cuda_stream_id));

    return record_end_event();
}

void cudaBasebandBeamPower::finalize_frame() {
    bb_pl_mask.finish_read();
    cudaCommand::finalize_frame();
}
