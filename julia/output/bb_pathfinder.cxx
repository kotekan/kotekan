/**
 * @file
 * @brief CUDA BasebandBeamformer_pathfinder kernel
 *
 * This file has been generated automatically.
 * Do not modify this C++ file, your changes will be lost.
 */

#include "DataType.hpp"
#include "NDArrayBuffer.hpp"
#include "NDArrayRingBuffer.hpp"
#include "bufferContainer.hpp"
#include "chordMetadata.hpp"
#include "cudaCommand.hpp"
#include "cudaDeviceInterface.hpp"
#include "cudaUtils.hpp"
#include "div.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <fmt.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::round_down, kotekan::div_noremainder, kotekan::div, kotekan::mod;

namespace {
template<typename T, std::size_t D>
std::array<T, D> reverse(const std::array<T, D>& values) {
    std::array<T, D> result;
    for (std::size_t d = 0; d < D; ++d)
        result[d] = values[D - 1 - d];
    return result;
}

// Override the leading (slowest) dimension's scaling with a run-time value. Used for inputs
// that are valid for a configurable number of FPGA samples, such as the phase matrix.
template<std::size_t D>
std::array<std::ptrdiff_t, D> with_leading_dimscaling(std::array<std::ptrdiff_t, D> dimscalings,
                                                      const std::ptrdiff_t dimscaling) {
    static_assert(D > 0);
    dimscalings[0] = dimscaling;
    return dimscalings;
}
}

/**
 * @class cudaBasebandBeamformer_pathfinder
 * @brief cudaCommand for BasebandBeamformer_pathfinder
 */
class cudaBasebandBeamformer_pathfinder : public cudaCommand {
public:
    cudaBasebandBeamformer_pathfinder(Config& config, const std::string& unique_name,
                                      bufferContainer& host_buffers, cudaDeviceInterface& device,
                                      const int instance_num);
    virtual ~cudaBasebandBeamformer_pathfinder();

    int wait_on_precondition() override;
    cudaEvent_t execute(cudaPipelineState& pipestate,
                        const std::vector<cudaEvent_t>& pre_events) override;
    void finalize_frame() override;

private:
    // Julia's `CuDevArray` type
    template<typename T, std::int64_t N>
    struct CuDeviceArray {
        T* ptr;
        std::int64_t maxsize; // bytes
        std::int64_t dims[N]; // elements
        std::int64_t len;     // elements
        CuDeviceArray(void* const ptr, const std::ptrdiff_t bytes) :
            ptr(static_cast<T*>(ptr)), maxsize(bytes), dims{std::int64_t(maxsize / sizeof(T))},
            len(maxsize / sizeof(T)) {}
    };
    using array_desc = CuDeviceArray<std::int32_t, 1>;

    // Kernel design parameters:
    static constexpr int cuda_number_of_beams = 16;
    static constexpr int cuda_number_of_complex_components = 2;
    static constexpr int cuda_number_of_dishes = 64;
    static constexpr int cuda_number_of_frequencies = 464;
    static constexpr int cuda_number_of_polarizations = 2;
    static constexpr int cuda_number_of_timesamples = 32768;
    static constexpr int cuda_granularity_number_of_timesamples = 8192;

    // Kernel compile parameters:
    static constexpr int minthreads = 128;
    static constexpr int blocks_per_sm = 7;

    // Kernel call parameters:
    static constexpr int threads_x = 32;
    static constexpr int threads_y = 4;
    static constexpr int blocks = 464;
    static constexpr int shmem_bytes = 13568;

    // Kernel name:
    static constexpr const char* kernel_symbol =
        "_Z2bb5Int32S_13CuDeviceArrayI6Int8x4Li1ELi1EES0_I6Int4x8Li1ELi1EES0_IS_Li1ELi1EES2_S5_S5_";

    // Kernel arguments:
    enum class args { T_min, T_max, A, E, S, J, info, log, count };

    // T_min: T_min
    static constexpr const char* T_min_quantity = "T_min";
    static constexpr kotekan::DataType T_min_type = kotekan::int32;
    //
    // T_max: T_max
    static constexpr const char* T_max_quantity = "T_max";
    static constexpr kotekan::DataType T_max_type = kotekan::int32;
    //
    // A: bb_phase_name
    static constexpr const char* A_quantity = "A";
    static constexpr kotekan::DataType A_type = kotekan::int8;
    enum A_indices {
        A_index_C,
        A_index_D,
        A_index_B,
        A_index_P,
        A_index_F,
        A_index_Tbb,
        A_rank,
    };
    static constexpr std::array<const char*, A_rank> A_labels = {
        "C", "D", "B", "P", "F", "Tbb",
    };
    static constexpr std::array<std::ptrdiff_t, A_rank> A_lengths = {
        2, 64, 16, 2, 464, 4,
    };
    static constexpr std::array<std::ptrdiff_t, A_rank> A_dimscalings = {
        1, 1, 1, 1, 1, 1,
    };
    static constexpr auto A_calc_stride = [](int dim) {
        std::ptrdiff_t str = 1;
        for (int d = 0; d < dim; ++d)
            str *= A_lengths[d];
        return str;
    };
    static constexpr std::array<std::ptrdiff_t, A_rank + 1> A_strides = {
        A_calc_stride(A_index_C), A_calc_stride(A_index_D), A_calc_stride(A_index_B),
        A_calc_stride(A_index_P), A_calc_stride(A_index_F), A_calc_stride(A_index_Tbb),
        A_calc_stride(A_rank),
    };
    static constexpr std::ptrdiff_t A_length = A_strides[A_rank];
    static constexpr std::ptrdiff_t A_length_in_bytes = type_total_bytes(A_type) * A_length;
    //
    // E: voltage_name
    static constexpr const char* E_quantity = "E";
    static constexpr kotekan::DataType E_type = kotekan::int4x2_swapped_withoffset;
    enum E_indices {
        E_index_D,
        E_index_P,
        E_index_F,
        E_index_T,
        E_rank,
    };
    static constexpr std::array<const char*, E_rank> E_labels = {
        "D",
        "P",
        "F",
        "T",
    };
    static constexpr std::array<std::ptrdiff_t, E_rank> E_lengths = {
        64,
        2,
        464,
        32768,
    };
    static constexpr std::array<std::ptrdiff_t, E_rank> E_dimscalings = {
        1,
        1,
        1,
        1,
    };
    static constexpr auto E_calc_stride = [](int dim) {
        std::ptrdiff_t str = 1;
        for (int d = 0; d < dim; ++d)
            str *= E_lengths[d];
        return str;
    };
    static constexpr std::array<std::ptrdiff_t, E_rank + 1> E_strides = {
        E_calc_stride(E_index_D), E_calc_stride(E_index_P), E_calc_stride(E_index_F),
        E_calc_stride(E_index_T), E_calc_stride(E_rank),
    };
    static constexpr std::ptrdiff_t E_length = E_strides[E_rank];
    static constexpr std::ptrdiff_t E_length_in_bytes = type_total_bytes(E_type) * E_length;
    //
    // S: bb_scale_name
    static constexpr const char* S_quantity = "S";
    static constexpr kotekan::DataType S_type = kotekan::int32;
    enum S_indices {
        S_index_B,
        S_index_P,
        S_index_F,
        S_index_Tbb,
        S_rank,
    };
    static constexpr std::array<const char*, S_rank> S_labels = {
        "B",
        "P",
        "F",
        "Tbb",
    };
    static constexpr std::array<std::ptrdiff_t, S_rank> S_lengths = {
        16,
        2,
        464,
        4,
    };
    static constexpr std::array<std::ptrdiff_t, S_rank> S_dimscalings = {
        1,
        1,
        1,
        1,
    };
    static constexpr auto S_calc_stride = [](int dim) {
        std::ptrdiff_t str = 1;
        for (int d = 0; d < dim; ++d)
            str *= S_lengths[d];
        return str;
    };
    static constexpr std::array<std::ptrdiff_t, S_rank + 1> S_strides = {
        S_calc_stride(S_index_B),   S_calc_stride(S_index_P), S_calc_stride(S_index_F),
        S_calc_stride(S_index_Tbb), S_calc_stride(S_rank),
    };
    static constexpr std::ptrdiff_t S_length = S_strides[S_rank];
    static constexpr std::ptrdiff_t S_length_in_bytes = type_total_bytes(S_type) * S_length;
    //
    // J: bb_beams_name
    static constexpr const char* J_quantity = "J";
    static constexpr kotekan::DataType J_type = kotekan::int8;
    enum J_indices {
        J_index_C,
        J_index_T,
        J_index_P,
        J_index_F,
        J_index_B,
        J_index_Thi,
        J_rank,
    };
    static constexpr std::array<const char*, J_rank> J_labels = {
        "C", "T", "P", "F", "B", "Thi",
    };
    static constexpr std::array<std::ptrdiff_t, J_rank> J_lengths = {
        2, 8192, 2, 464, 16, 1,
    };
    static constexpr std::array<std::ptrdiff_t, J_rank> J_dimscalings = {
        1, 1, 1, 1, 1, 8192,
    };
    static constexpr auto J_calc_stride = [](int dim) {
        std::ptrdiff_t str = 1;
        for (int d = 0; d < dim; ++d)
            str *= J_lengths[d];
        return str;
    };
    static constexpr std::array<std::ptrdiff_t, J_rank + 1> J_strides = {
        J_calc_stride(J_index_C), J_calc_stride(J_index_T), J_calc_stride(J_index_P),
        J_calc_stride(J_index_F), J_calc_stride(J_index_B), J_calc_stride(J_index_Thi),
        J_calc_stride(J_rank),
    };
    static constexpr std::ptrdiff_t J_length = J_strides[J_rank];
    static constexpr std::ptrdiff_t J_length_in_bytes = type_total_bytes(J_type) * J_length;
    //
    // info: gpu_mem_info
    static constexpr const char* info_quantity = "info";
    static constexpr kotekan::DataType info_type = kotekan::int32;
    enum info_indices {
        info_index_thread,
        info_index_warp,
        info_index_block,
        info_rank,
    };
    static constexpr std::array<const char*, info_rank> info_labels = {
        "thread",
        "warp",
        "block",
    };
    static constexpr std::array<std::ptrdiff_t, info_rank> info_lengths = {
        32,
        4,
        464,
    };
    static constexpr std::array<std::ptrdiff_t, info_rank> info_dimscalings = {
        1,
        1,
        1,
    };
    static constexpr auto info_calc_stride = [](int dim) {
        std::ptrdiff_t str = 1;
        for (int d = 0; d < dim; ++d)
            str *= info_lengths[d];
        return str;
    };
    static constexpr std::array<std::ptrdiff_t, info_rank + 1> info_strides = {
        info_calc_stride(info_index_thread),
        info_calc_stride(info_index_warp),
        info_calc_stride(info_index_block),
        info_calc_stride(info_rank),
    };
    static constexpr std::ptrdiff_t info_length = info_strides[info_rank];
    static constexpr std::ptrdiff_t info_length_in_bytes =
        type_total_bytes(info_type) * info_length;
    //
    // log: gpu_mem_log
    static constexpr const char* log_quantity = "log";
    static constexpr kotekan::DataType log_type = kotekan::int32;
    enum log_indices {
        log_index_block,
        log_rank,
    };
    static constexpr std::array<const char*, log_rank> log_labels = {
        "block",
    };
    static constexpr std::array<std::ptrdiff_t, log_rank> log_lengths = {
        464,
    };
    static constexpr std::array<std::ptrdiff_t, log_rank> log_dimscalings = {
        1,
    };
    static constexpr auto log_calc_stride = [](int dim) {
        std::ptrdiff_t str = 1;
        for (int d = 0; d < dim; ++d)
            str *= log_lengths[d];
        return str;
    };
    static constexpr std::array<std::ptrdiff_t, log_rank + 1> log_strides = {
        log_calc_stride(log_index_block),
        log_calc_stride(log_rank),
    };
    static constexpr std::ptrdiff_t log_length = log_strides[log_rank];
    static constexpr std::ptrdiff_t log_length_in_bytes = type_total_bytes(log_type) * log_length;
    //

    const bool poison_buffers;

    // Kotekan buffer names
    const std::string A_name;
    const std::string E_name;
    const std::string S_name;
    const std::string J_name;
    const std::string info_name;
    const std::string log_name;

    // Lifetimes of slowly varying inputs, in FPGA samples
    const std::ptrdiff_t A_lifetime_in_samples;
    const std::ptrdiff_t S_lifetime_in_samples;

    // Buffers
    NDArrayRingBuffer<kotekan::GetType_t<A_type>, A_rank> A_buffer;
    NDArrayRingBuffer<kotekan::GetType_t<E_type>, E_rank> E_buffer;
    NDArrayRingBuffer<kotekan::GetType_t<S_type>, S_rank> S_buffer;
    NDArrayBuffer<kotekan::GetType_t<J_type>, J_rank> J_buffer;
    NDArrayBuffer<kotekan::GetType_t<info_type>, info_rank> info_buffer;
    std::vector<kotekan::GetType_t<info_type>> host_info_buffer;
    NDArrayBuffer<kotekan::GetType_t<log_type>, log_rank> log_buffer;
    std::vector<kotekan::GetType_t<log_type>> host_log_buffer;

    // To avoid trailing comma below
    int dummy;
};

REGISTER_CUDA_COMMAND(cudaBasebandBeamformer_pathfinder);

cudaBasebandBeamformer_pathfinder::cudaBasebandBeamformer_pathfinder(Config& config,
                                                                     const std::string& unique_name,
                                                                     bufferContainer& host_buffers,
                                                                     cudaDeviceInterface& device,
                                                                     const int instance_num) :
    cudaCommand(config, unique_name, host_buffers, device, instance_num, no_cuda_command_state,
                "BasebandBeamformer_pathfinder", "BasebandBeamformer_pathfinder.ptx"),

    poison_buffers(config.get_default<bool>(unique_name, "poison_buffers", false)),

    A_name(config.get<std::string>(unique_name, "bb_phase_name")),
    E_name(config.get<std::string>(unique_name, "voltage_name")),
    S_name(config.get<std::string>(unique_name, "bb_scale_name")),
    J_name(config.get<std::string>(unique_name, "bb_beams_name")),
    info_name(unique_name + "/gpu_mem_info"), log_name(unique_name + "/gpu_mem_log"),

    A_lifetime_in_samples(config.get<std::int64_t>(unique_name, "bb_phase_lifetime_in_samples")),
    S_lifetime_in_samples(config.get<std::int64_t>(unique_name, "bb_phase_lifetime_in_samples")),

    A_buffer(A_name, A_quantity, reverse(A_lengths), reverse(A_labels),
             with_leading_dimscaling(reverse(A_dimscalings), A_lifetime_in_samples), *this),
    E_buffer(E_name, E_quantity, reverse(E_lengths), reverse(E_labels), reverse(E_dimscalings),
             *this),
    S_buffer(S_name, S_quantity, reverse(S_lengths), reverse(S_labels),
             with_leading_dimscaling(reverse(S_dimscalings), S_lifetime_in_samples), *this),
    J_buffer(J_name, J_quantity, reverse(J_lengths), reverse(J_labels), reverse(J_dimscalings),
             *this),
    info_buffer(info_name, info_quantity, reverse(info_lengths), reverse(info_labels),
                reverse(info_dimscalings), *this),
    host_info_buffer(info_length), log_buffer(log_name, log_quantity, reverse(log_lengths),
                                              reverse(log_labels), reverse(log_dimscalings), *this),
    host_log_buffer(log_length),

    dummy() // avoid trailing comma
{
    // Register host memory
    CHECK_CUDA_ERROR(cudaHostRegister(
        host_info_buffer.data(), host_info_buffer.size() * sizeof *host_info_buffer.data(), 0));
    CHECK_CUDA_ERROR(cudaHostRegister(host_log_buffer.data(),
                                      host_log_buffer.size() * sizeof *host_log_buffer.data(), 0));

    A_buffer.register_consumer();
    E_buffer.register_consumer();
    S_buffer.register_consumer();
    J_buffer.register_producer();
    register_gpu_buffer_user(
        {.name = info_name, .is_array = true, .does_read = true, .does_write = true});
    register_gpu_buffer_user(
        {.name = log_name, .is_array = true, .does_read = true, .does_write = true});

    // Slowly varying inputs are held in a ring buffer and read without claiming, one element
    // per lifetime. The output `J` is a regular buffer, so the number of time samples per
    // kernel invocation is fixed by the output frame size and cannot be shrunk to fit a
    // lifetime -- hence the lifetime has to be a whole number of invocations instead.
    {
        const std::ptrdiff_t T_read_max = E_buffer.get_ndarray().extent(0) / 4;
        if (A_lifetime_in_samples <= 0 || A_lifetime_in_samples % T_read_max != 0)
            FATAL_ERROR("bb_phase_lifetime_in_samples {:d} must be a positive multiple of the "
                        "processing cadence of {:d} time samples",
                        A_lifetime_in_samples, T_read_max);
    }
    {
        const std::ptrdiff_t T_read_max = E_buffer.get_ndarray().extent(0) / 4;
        if (S_lifetime_in_samples <= 0 || S_lifetime_in_samples % T_read_max != 0)
            FATAL_ERROR("bb_phase_lifetime_in_samples {:d} must be a positive multiple of the "
                        "processing cadence of {:d} time samples",
                        S_lifetime_in_samples, T_read_max);
    }

    set_command_type(gpuCommandType::KERNEL);

    // Build the PTX once per device: the kernels live in this device's `runtime_kernels`, shared
    // by the `buffer_depth` instances of this command (building twice is fatal), while a stage on
    // another GPU has its own device. (A static flag would be shared by the stages of all GPUs.)
    if (!device.runtime_kernels.count("BasebandBeamformer_pathfinder_"
                                      + std::string(kernel_symbol))) {
        const std::vector<std::string> opts = {
            "--gpu-name=sm_86",
            "--verbose",
        };
        const char* const kernel_code =
#include "BasebandBeamformer_pathfinder.ptx"
            ;
        device.build_ptx(kernel_code, "lib/cuda/generated/BasebandBeamformer_pathfinder.ptx",
                         {kernel_symbol}, opts, "BasebandBeamformer_pathfinder_");
    }
}

cudaBasebandBeamformer_pathfinder::~cudaBasebandBeamformer_pathfinder() {}

int cudaBasebandBeamformer_pathfinder::wait_on_precondition() {
    {
        const int errcode = cudaCommand::wait_on_precondition();
        if (errcode < 0)
            return errcode;
    }

    // Wait for data to be available in input ringbuffer
    const std::ptrdiff_t T_ringbuf = E_buffer.get_ndarray().extent(0);
    const std::ptrdiff_t T_read_max = T_ringbuf / 4;
    {
        const int errcode = E_buffer.wait_and_claim_readable([&](const std::ptrdiff_t T_available) {
            using std::min;
            const std::ptrdiff_t T_read =
                round_down(min(T_available, T_read_max), cuda_granularity_number_of_timesamples);
            return read_descriptor_t{.claimed = T_read, .read = T_read};
        });
        if (errcode < 0)
            return errcode;
    }

    // Slowly varying inputs: locate the element covering the voltage samples we just claimed,
    // then read it. We read the same element on every invocation within its lifetime, and claim
    // it only on the last one, so that the producer can recycle it afterwards.
    {
        const std::ptrdiff_t T_begin = E_buffer.get_read_valid().begin();
        const std::ptrdiff_t T_end = E_buffer.get_read_valid().end();
        const std::ptrdiff_t element = kotekan::div(T_begin, A_lifetime_in_samples);
        const std::ptrdiff_t lifetime_end = (element + 1) * A_lifetime_in_samples;
        // The constructor checks the cadences against each other; a short read (a starved
        // voltage ring buffer) can still push a window across a boundary.
        if (T_end > lifetime_end)
            FATAL_ERROR("voltage samples [{:d},{:d}) straddle the end {:d} of A "
                        "element {:d}; bb_phase_lifetime_in_samples {:d} and the voltage stream "
                        "are not aligned",
                        T_begin, T_end, lifetime_end, element, A_lifetime_in_samples);
        const bool last_use = T_end == lifetime_end;
        DEBUG("Waiting for A input ringbuffer data for frame {:d}...", gpu_frame_id);
        const int errcode =
            A_buffer.wait_and_claim_readable([&](const std::ptrdiff_t available_elements) {
                if (available_elements < 1)
                    return read_descriptor_t{.claimed = 0, .read = 0};
                return read_descriptor_t{.claimed = last_use ? 1 : 0, .read = 1};
            });
        if (errcode < 0)
            return errcode;
        DEBUG("Done waiting for A input ringbuffer data for frame {:d}; "
              "using element {:d}{:s}",
              gpu_frame_id, element, last_use ? " (last use)" : "");
        assert(A_buffer.get_read_valid().begin() == element);
    }
    {
        const std::ptrdiff_t T_begin = E_buffer.get_read_valid().begin();
        const std::ptrdiff_t T_end = E_buffer.get_read_valid().end();
        const std::ptrdiff_t element = kotekan::div(T_begin, S_lifetime_in_samples);
        const std::ptrdiff_t lifetime_end = (element + 1) * S_lifetime_in_samples;
        // The constructor checks the cadences against each other; a short read (a starved
        // voltage ring buffer) can still push a window across a boundary.
        if (T_end > lifetime_end)
            FATAL_ERROR("voltage samples [{:d},{:d}) straddle the end {:d} of S "
                        "element {:d}; bb_phase_lifetime_in_samples {:d} and the voltage stream "
                        "are not aligned",
                        T_begin, T_end, lifetime_end, element, S_lifetime_in_samples);
        const bool last_use = T_end == lifetime_end;
        DEBUG("Waiting for S input ringbuffer data for frame {:d}...", gpu_frame_id);
        const int errcode =
            S_buffer.wait_and_claim_readable([&](const std::ptrdiff_t available_elements) {
                if (available_elements < 1)
                    return read_descriptor_t{.claimed = 0, .read = 0};
                return read_descriptor_t{.claimed = last_use ? 1 : 0, .read = 1};
            });
        if (errcode < 0)
            return errcode;
        DEBUG("Done waiting for S input ringbuffer data for frame {:d}; "
              "using element {:d}{:s}",
              gpu_frame_id, element, last_use ? " (last use)" : "");
        assert(S_buffer.get_read_valid().begin() == element);
    }

    return 0;
}

cudaEvent_t
cudaBasebandBeamformer_pathfinder::execute(cudaPipelineState& /*pipestate*/,
                                           const std::vector<cudaEvent_t>& /*pre_events*/) {
    pre_execute();
    record_start_event();

    void* const A_memory = A_buffer.get_ndarray().data();
    void* const E_memory = E_buffer.get_ndarray().data();
    void* const S_memory = S_buffer.get_ndarray().data();
    void* const J_memory = J_buffer.get_ndarray().data();
    void* const info_memory = info_buffer.get_ndarray().data();
    void* const log_memory = log_buffer.get_ndarray().data();

    A_buffer.check_metadata();
    E_buffer.check_metadata();
    S_buffer.check_metadata();
    J_buffer.set_metadata(E_buffer.get_metadata());

    const char* exc_arg = "exception";
    std::int32_t T_min_arg;
    std::int32_t T_max_arg;
    array_desc A_arg(A_memory, A_length_in_bytes);
    array_desc E_arg(E_memory, E_length_in_bytes);
    array_desc S_arg(S_memory, S_length_in_bytes);
    array_desc J_arg(J_memory, J_length_in_bytes);
    array_desc info_arg(info_memory, info_length_in_bytes);
    array_desc log_arg(log_memory, log_length_in_bytes);
    void* args[] = {
        &exc_arg, &T_min_arg, &T_max_arg, &A_arg, &E_arg, &S_arg, &J_arg, &info_arg, &log_arg,
    };

    // Set E_memory to beginning of input ring buffer
    E_arg = array_desc(E_memory, E_length_in_bytes);

    // Slowly varying inputs: the kernel wants a single element, not the whole ring buffer.
    {
        const std::ptrdiff_t ring_length = A_buffer.get_ndarray().extent(0);
        const std::ptrdiff_t element = A_buffer.get_read_valid().begin();
        A_arg = array_desc(A_buffer.get_ndarray().data()
                               + A_buffer.get_ndarray().stride(0) * (element % ring_length),
                           A_length_in_bytes / ring_length);
    }
    {
        const std::ptrdiff_t ring_length = S_buffer.get_ndarray().extent(0);
        const std::ptrdiff_t element = S_buffer.get_read_valid().begin();
        S_arg = array_desc(S_buffer.get_ndarray().data()
                               + S_buffer.get_ndarray().stride(0) * (element % ring_length),
                           S_length_in_bytes / ring_length);
    }

    // Ringbuffer size
    const std::ptrdiff_t T_ringbuf = E_buffer.get_ndarray().extent(0);

    const std::ptrdiff_t T_min = E_buffer.get_read_valid().begin();
    const std::ptrdiff_t T_max = E_buffer.get_read_valid().end();

    const std::ptrdiff_t T_length = T_max - T_min;

    // Pass time spans to kernel
    // The kernel will wrap the upper bounds to make them fit into the ringbuffer
    T_min_arg = mod(T_min, T_ringbuf);
    T_max_arg = mod(T_min, T_ringbuf) + T_length;

    // Update metadata
    {
        const std::shared_ptr<const chordMetadata> E_meta = E_buffer.get_metadata();
        const std::shared_ptr<chordMetadata> J_meta = J_buffer.get_metadata();

        // Since we do not use a ring buffer we need to set `meta->fpga_seq_num`. The ring
        // buffer's `fpga_seq_num` is the sequence number of its logical beginning, not zero,
        // and `T_min` counts samples from there.
        J_meta->set_fpga_seq_num(E_meta->get_fpga_seq_num()
                                 + T_min * E_meta->get_time_downsampling_fpga());
        // The kernel's generated dim scalings assume the input is sampled at the FPGA rate
        if (E_meta->get_time_downsampling_fpga() != 1)
            FATAL_ERROR(
                "Input buffer E has time_downsampling_fpga={:d}, but the dim scalings "
                "generated for kernel BasebandBeamformer_pathfinder assume an input sampled at the "
                "FPGA rate",
                E_meta->get_time_downsampling_fpga());
        // `J` splits the time direction into a slow `Thi` (dimension 0, extent 1) and a fast
        // `T`. `time_downsampling_fpga` describes dimension 0, i.e. the whole frame, so it is
        // that dimension's scaling, not the input's value that `set_metadata` copied over.
        J_meta->set_time_downsampling_fpga(static_cast<int>(J_buffer.get_ndarray().dimscaling(0)));

        // Element `k` of a slowly varying input covers the samples `k * lifetime` onwards,
        // counted from the voltage ring buffer's logical beginning -- so the two streams have
        // to start at the same sequence number.
        // A misaligned slowly varying input would be applied to the wrong samples,
        // silently corrupting the output, so check this on every frame.
        if (A_buffer.get_metadata()->get_fpga_seq_num() != E_meta->get_fpga_seq_num())
            FATAL_ERROR(
                "Buffer A begins at FPGA sequence number {:d}, but the "
                "voltage buffer E begins at {:d}; kernel BasebandBeamformer_pathfinder requires "
                "them to be aligned",
                A_buffer.get_metadata()->get_fpga_seq_num(), E_meta->get_fpga_seq_num());
        // A misaligned slowly varying input would be applied to the wrong samples,
        // silently corrupting the output, so check this on every frame.
        if (S_buffer.get_metadata()->get_fpga_seq_num() != E_meta->get_fpga_seq_num())
            FATAL_ERROR(
                "Buffer S begins at FPGA sequence number {:d}, but the "
                "voltage buffer E begins at {:d}; kernel BasebandBeamformer_pathfinder requires "
                "them to be aligned",
                S_buffer.get_metadata()->get_fpga_seq_num(), E_meta->get_fpga_seq_num());
    }

    // Copy inputs to device memory

    if (poison_buffers) {
        J_buffer.set_to_poison(0x80);
        info_buffer.set_to_poison(0xff);
        log_buffer.set_to_poison(0xff);

        // Initialize host-side buffer arrays
        CHECK_CUDA_ERROR(cudaMemsetAsync(info_memory, 0xff, info_length_in_bytes,
                                         device.getStream(cuda_stream_id)));
        CHECK_CUDA_ERROR(cudaMemsetAsync(log_memory, 0xff, log_length_in_bytes,
                                         device.getStream(cuda_stream_id)));
    } // if (poison_buffers)

    const std::string symname = "BasebandBeamformer_pathfinder_" + std::string(kernel_symbol);
    CHECK_CU_ERROR(cuFuncSetAttribute(device.runtime_kernels[symname],
                                      CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                      shmem_bytes));

    const CUresult err =
        cuLaunchKernel(device.runtime_kernels[symname], blocks, 1, 1, threads_x, threads_y, 1,
                       shmem_bytes, device.getStream(cuda_stream_id), args, NULL);

    if (err != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(err, &errStr);
        ERROR("cuLaunchKernel: Error number: {}: {}", (int)err, errStr);
    }

    if (poison_buffers) {
        // Copy results back to host memory
        CHECK_CUDA_ERROR(cudaMemcpyAsync(host_info_buffer.data(), info_memory, info_length_in_bytes,
                                         cudaMemcpyDeviceToHost, device.getStream(cuda_stream_id)));
        CHECK_CUDA_ERROR(cudaMemcpyAsync(host_log_buffer.data(), log_memory, log_length_in_bytes,
                                         cudaMemcpyDeviceToHost, device.getStream(cuda_stream_id)));

        CHECK_CUDA_ERROR(cudaStreamSynchronize(device.getStream(cuda_stream_id)));

        // Check error codes
        // TODO: Introduce a new "unbuffered" buffer; do this there
        const std::int32_t error_code =
            *std::max_element((const std::int32_t*)&*host_info_buffer.begin(),
                              (const std::int32_t*)&*host_info_buffer.end());
        if (error_code != 0)
            ERROR("CUDA kernel returned error code: {}", error_code);

        // TODO: Introduce a new "unbuffered" buffer; do this there
        for (int block = 0; block < info_lengths[info_index_block]; ++block) {
            for (int warp = 0; warp < info_lengths[info_index_warp]; ++warp) {
                for (int thread = 0; thread < info_lengths[info_index_thread]; ++thread) {
                    const std::ptrdiff_t i = info_strides[info_index_thread] * thread
                                             + info_strides[info_index_warp] * warp
                                             + info_strides[info_index_block] * block;
                    const std::uint32_t val = host_info_buffer.data()[i];
                    if (val != 0)
                        ERROR(
                            "CUDA kernel BasebandBeamformer_pathfinder returned 'info' value {:d} "
                            "for thread {:d} warp {:d} block {:d} at index {:d} (zero indicates no "
                            "error)",
                            val, thread, warp, block, i);
                }
            }
        }

        // Check log codes
        const std::uint32_t log_code =
            *std::max_element((const std::uint32_t*)&*host_log_buffer.begin(),
                              (const std::uint32_t*)&*host_log_buffer.end());
        if (log_code != 0)
            WARN("CUDA kernel BasebandBeamformer_pathfinder returned log code cuLaunchKernel: {}",
                 log_code);

        // TODO: Introduce a new "unbuffered" buffer; do this there
        for (std::size_t i = 0; i < host_log_buffer.size(); ++i) {
            const std::uint32_t val = host_log_buffer.data()[i];
            if (val != 0)
                WARN("CUDA kernel BasebandBeamformer_pathfinder returned 'log' value {:d} at index "
                     "{:d} (zero "
                     "indicates success)",
                     val, i);
        }

        J_buffer.check_for_poison(0x80);
    } // if (poison_buffers)

    return record_end_event();
}

void cudaBasebandBeamformer_pathfinder::finalize_frame() {
    // Advance the input ring buffers
    E_buffer.finish_read();
    A_buffer.finish_read();
    S_buffer.finish_read();

    cudaCommand::finalize_frame();
}
