/**
 * @file
 * @brief CUDA Transpose256_hirax128 kernel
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
}

/**
 * @class cudaTranspose256_hirax128
 * @brief cudaCommand for Transpose256_hirax128
 */
class cudaTranspose256_hirax128 : public cudaCommand {
public:
    cudaTranspose256_hirax128(Config& config, const std::string& unique_name,
                              bufferContainer& host_buffers, cudaDeviceInterface& device,
                              const int instance_num);
    virtual ~cudaTranspose256_hirax128();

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
        CuDeviceArray(void* const ptr, const std::size_t bytes) :
            ptr(static_cast<T*>(ptr)), maxsize(bytes), dims{std::int64_t(maxsize / sizeof(T))},
            len(maxsize / sizeof(T)) {}
    };
    using array_desc = CuDeviceArray<std::int32_t, 1>;

    // Kernel design parameters:
    static constexpr int cuda_number_of_complex_components = 2;
    static constexpr int cuda_number_of_dishes = 128;
    static constexpr int cuda_number_of_frequencies = 128;
    static constexpr int cuda_number_of_polarizations = 2;
    static constexpr int cuda_max_number_of_timesamples = 65536;
    static constexpr int cuda_granularity_number_of_timesamples = 16384;

    // Kernel compile parameters:
    static constexpr int minthreads = 512;
    static constexpr int blocks_per_sm = 1;

    // Kernel call parameters:
    static constexpr int threads_x = 32;
    static constexpr int threads_y = 16;
    static constexpr int blocks = 128;
    static constexpr int shmem_bytes = 65536;

    // Kernel name:
    static constexpr const char* kernel_symbol =
        "_Z15xpose256_kernel5Int32S_S_S_13CuDeviceArrayI6Int4x8Li1ELi1EES2_S0_IS_Li1ELi1EES3_";

    // Kernel arguments:
    enum class args { Tin_min, Tin_max, T_min, T_max, Ein, E, scatter_indices, info, count };

    // Tin_min: Tin_min
    static constexpr const char* Tin_min_quantity = "Tin_min";
    static constexpr kotekan::DataType Tin_min_type = kotekan::int32;
    //
    // Tin_max: Tin_max
    static constexpr const char* Tin_max_quantity = "Tin_max";
    static constexpr kotekan::DataType Tin_max_type = kotekan::int32;
    //
    // T_min: T_min
    static constexpr const char* T_min_quantity = "T_min";
    static constexpr kotekan::DataType T_min_type = kotekan::int32;
    //
    // T_max: T_max
    static constexpr const char* T_max_quantity = "T_max";
    static constexpr kotekan::DataType T_max_type = kotekan::int32;
    //
    // Ein: input_voltage_name
    static constexpr const char* Ein_quantity = "E";
    static constexpr kotekan::DataType Ein_type = kotekan::int4x2_swapped_withoffset;
    enum Ein_indices {
        Ein_index_E,
        Ein_index_Flo8,
        Ein_index_Tlo16384,
        Ein_index_Fhi8,
        Ein_index_Thi16384,
        Ein_rank,
    };
    static constexpr std::array<const char*, Ein_rank> Ein_labels = {
        "E", "Flo8", "Tlo16384", "Fhi8", "Thi16384",
    };
    static constexpr std::array<std::ptrdiff_t, Ein_rank> Ein_lengths = {
        256, 8, 16384, 16, 4,
    };
    static constexpr std::array<std::ptrdiff_t, Ein_rank> Ein_dimscalings = {
        1, 1, 1, 1, 16384,
    };
    static constexpr auto Ein_calc_stride = [](int dim) {
        std::ptrdiff_t str = 1;
        for (int d = 0; d < dim; ++d)
            str *= Ein_lengths[d];
        return str;
    };
    static constexpr std::array<std::ptrdiff_t, Ein_rank + 1> Ein_strides = {
        Ein_calc_stride(Ein_index_E),        Ein_calc_stride(Ein_index_Flo8),
        Ein_calc_stride(Ein_index_Tlo16384), Ein_calc_stride(Ein_index_Fhi8),
        Ein_calc_stride(Ein_index_Thi16384), Ein_calc_stride(Ein_rank),
    };
    static constexpr std::ptrdiff_t Ein_length = Ein_strides[Ein_rank];
    static constexpr std::ptrdiff_t Ein_length_in_bytes = type_total_bytes(Ein_type) * Ein_length;
    //
    // E: output_voltage_name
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
        128,
        2,
        128,
        65536,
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
    // scatter_indices: scatter_indices_name
    static constexpr const char* scatter_indices_quantity = "scatter_indices";
    static constexpr kotekan::DataType scatter_indices_type = kotekan::int32;
    enum scatter_indices_indices {
        scatter_indices_index_D,
        scatter_indices_index_P,
        scatter_indices_rank,
    };
    static constexpr std::array<const char*, scatter_indices_rank> scatter_indices_labels = {
        "D",
        "P",
    };
    static constexpr std::array<std::ptrdiff_t, scatter_indices_rank> scatter_indices_lengths = {
        128,
        2,
    };
    static constexpr std::array<std::ptrdiff_t, scatter_indices_rank> scatter_indices_dimscalings =
        {
            1,
            1,
        };
    static constexpr auto scatter_indices_calc_stride = [](int dim) {
        std::ptrdiff_t str = 1;
        for (int d = 0; d < dim; ++d)
            str *= scatter_indices_lengths[d];
        return str;
    };
    static constexpr std::array<std::ptrdiff_t, scatter_indices_rank + 1> scatter_indices_strides =
        {
            scatter_indices_calc_stride(scatter_indices_index_D),
            scatter_indices_calc_stride(scatter_indices_index_P),
            scatter_indices_calc_stride(scatter_indices_rank),
        };
    static constexpr std::ptrdiff_t scatter_indices_length =
        scatter_indices_strides[scatter_indices_rank];
    static constexpr std::ptrdiff_t scatter_indices_length_in_bytes =
        type_total_bytes(scatter_indices_type) * scatter_indices_length;
    //
    // info: gpu_mem_info
    static constexpr const char* info_quantity = "";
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
        16,
        128,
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

    const bool poison_buffers;

    // Kotekan buffer names
    const std::string Ein_name;
    const std::string E_name;
    const std::string scatter_indices_name;
    const std::string info_name;

    // Buffers
    NDArrayRingBuffer<kotekan::GetType_t<Ein_type>, Ein_rank> Ein_buffer;
    NDArrayRingBuffer<kotekan::GetType_t<E_type>, E_rank> E_buffer;
    NDArrayBuffer<kotekan::GetType_t<scatter_indices_type>, scatter_indices_rank>
        scatter_indices_buffer;
    NDArrayBuffer<kotekan::GetType_t<info_type>, info_rank> info_buffer;
    std::vector<kotekan::GetType_t<info_type>> host_info_buffer;

    // Set once, on the first frame; see `NDArrayRingBuffer::set_metadata`
    bool did_set_metadata;

    // To avoid trailing comma below
    int dummy;
};

REGISTER_CUDA_COMMAND(cudaTranspose256_hirax128);

cudaTranspose256_hirax128::cudaTranspose256_hirax128(Config& config, const std::string& unique_name,
                                                     bufferContainer& host_buffers,
                                                     cudaDeviceInterface& device,
                                                     const int instance_num) :
    cudaCommand(config, unique_name, host_buffers, device, instance_num, no_cuda_command_state,
                "Transpose256_hirax128", "Transpose256_hirax128.ptx"),

    poison_buffers(config.get_default<bool>(unique_name, "poison_buffers", false)),

    Ein_name(config.get<std::string>(unique_name, "input_voltage_name")),
    E_name(config.get<std::string>(unique_name, "output_voltage_name")),
    scatter_indices_name(config.get<std::string>(unique_name, "scatter_indices_name")),
    info_name(unique_name + "/gpu_mem_info"),

    Ein_buffer(Ein_name, Ein_quantity, reverse(Ein_lengths), reverse(Ein_labels),
               reverse(Ein_dimscalings), *this),
    E_buffer(E_name, E_quantity, reverse(E_lengths), reverse(E_labels), reverse(E_dimscalings),
             *this),
    scatter_indices_buffer(scatter_indices_name, scatter_indices_quantity,
                           reverse(scatter_indices_lengths), reverse(scatter_indices_labels),
                           reverse(scatter_indices_dimscalings), *this, buffer_type_t::do_once),
    info_buffer(info_name, info_quantity, reverse(info_lengths), reverse(info_labels),
                reverse(info_dimscalings), *this),
    host_info_buffer(info_length),

    did_set_metadata(false), dummy() // avoid trailing comma
{
    // Register host memory
    CHECK_CUDA_ERROR(cudaHostRegister(
        host_info_buffer.data(), host_info_buffer.size() * sizeof *host_info_buffer.data(), 0));

    Ein_buffer.register_consumer();
    E_buffer.register_producer();
    scatter_indices_buffer.register_consumer();
    register_gpu_buffer_user(
        {.name = info_name, .is_array = true, .does_read = true, .does_write = true});

    set_command_type(gpuCommandType::KERNEL);

    // Build the PTX once per device: the kernels live in this device's `runtime_kernels`, shared
    // by the `buffer_depth` instances of this command (building twice is fatal), while a stage on
    // another GPU has its own device. (A static flag would be shared by the stages of all GPUs.)
    if (!device.runtime_kernels.count("Transpose256_hirax128_" + std::string(kernel_symbol))) {
        const std::vector<std::string> opts = {
            "--gpu-name=sm_86",
            "--verbose",
        };
        const char* const kernel_code =
#include "Transpose256_hirax128.ptx"
            ;
        device.build_ptx(kernel_code, "lib/cuda/generated/Transpose256_hirax128.ptx",
                         {kernel_symbol}, opts, "Transpose256_hirax128_");
    }
}

cudaTranspose256_hirax128::~cudaTranspose256_hirax128() {}

int cudaTranspose256_hirax128::wait_on_precondition() {
    {
        const int errcode = cudaCommand::wait_on_precondition();
        if (errcode < 0)
            return errcode;
    }

    // Wait for data to be available in input ringbuffer
    const std::ptrdiff_t Tin_read = 1;
    {
        const int errcode =
            Ein_buffer.wait_and_claim_readable([&](const std::ptrdiff_t Tin_available) {
                using std::min;
                if (Tin_available < Tin_read)
                    return read_descriptor_t{.claimed = 0, .read = 0};
                return read_descriptor_t{.claimed = Tin_read, .read = Tin_read};
            });
        if (errcode < 0)
            return errcode;
    }

    // Wait for space to be available in output ringbuffer
    const std::ptrdiff_t T_written = 16384 * Tin_read;
    {
        const int errcode = E_buffer.wait_for_writable(T_written);
        if (errcode < 0)
            return errcode;
    }

    return 0;
}

cudaEvent_t cudaTranspose256_hirax128::execute(cudaPipelineState& /*pipestate*/,
                                               const std::vector<cudaEvent_t>& /*pre_events*/) {
    pre_execute();
    record_start_event();

    void* const Ein_memory = Ein_buffer.get_ndarray().data();
    void* const E_memory = E_buffer.get_ndarray().data();
    void* const scatter_indices_memory = scatter_indices_buffer.get_ndarray().data();
    void* const info_memory = info_buffer.get_ndarray().data();

    // Since we use a ring buffer we need to set the metadata only once
    if (instance_num == 0 && !did_set_metadata) {
        did_set_metadata = true;

        if (args::Ein == args::Ein) {
            // Replace "Ein" with "E" etc.
            // Ein_buffer.check_metadata();
            const std::shared_ptr<const chordMetadata>& metadata = Ein_buffer.get_metadata();
            const auto& ndarray = Ein_buffer.get_ndarray();
            if (!(metadata->get_name() == ndarray.quantity_name()))
                FATAL_ERROR("buffer name: {:s}, quantity: {:s}, metadata name: {:s}",
                            Ein_buffer.get_buffer_name(), ndarray.quantity_name(),
                            metadata->get_name());
            if (!(metadata->type == ndarray.value_datatype))
                FATAL_ERROR("buffer name: {:s}, metadata type: {:s}, ndarray type: {:s}",
                            Ein_buffer.get_buffer_name(), kotekan::type_to_string(metadata->type),
                            kotekan::type_to_string(ndarray.value_datatype));
            if (!(metadata->dims == int(ndarray.rank)))
                FATAL_ERROR("buffer name: {:s}, metadata rank: {:d}, ndarray rank: {:d}",
                            Ein_buffer.get_buffer_name(), metadata->dims, int(ndarray.rank));
            for (std::size_t d = 0; d < ndarray.rank; ++d) {
                if (!(metadata->get_dimension_name(d) == ndarray.dimname(d)))
                    FATAL_ERROR("buffer name: {:s}, dimension: {:d}: dimension name: {:s}, "
                                "metadata name: {:s}",
                                Ein_buffer.get_buffer_name(), d, ndarray.dimname(d),
                                metadata->get_dimension_name(d));
                // The ring buffer direction is special
                if (d > 0 && !(metadata->dim[d] == int(ndarray.extent(d))))
                    FATAL_ERROR("buffer name: {:s}, dimension: {:d}: metadata extent: {:d}, "
                                "ndarray extent: {:d}",
                                Ein_buffer.get_buffer_name(), d, metadata->dim[d],
                                int(ndarray.extent(d)));
                if (!(metadata->dim_scaling[d] == ndarray.dimscaling(d)))
                    FATAL_ERROR("buffer name: {:s}, dimension: {:d}: metadata dim_scaling: {:d}, "
                                "ndarray dimscaling: {:d}",
                                Ein_buffer.get_buffer_name(), d, metadata->dim_scaling[d],
                                ndarray.dimscaling(d));
                if (!(metadata->stride[d] == ndarray.stride(d)))
                    FATAL_ERROR("buffer name: {:s}, dimension: {:d}: metadata stride: {:d}, "
                                "ndarray stride: {:d}",
                                Ein_buffer.get_buffer_name(), d, metadata->stride[d],
                                ndarray.stride(d));
            }
        } else {
            Ein_buffer.check_metadata();
        }
        E_buffer.set_metadata(Ein_buffer.get_metadata());
        if (args::scatter_indices == args::Ein) {
            // Replace "Ein" with "E" etc.
            // scatter_indices_buffer.check_metadata();
            const std::shared_ptr<const chordMetadata>& metadata = Ein_buffer.get_metadata();
            const auto& ndarray = Ein_buffer.get_ndarray();
            if (!(metadata->get_name() == ndarray.quantity_name()))
                FATAL_ERROR("buffer name: {:s}, quantity: {:s}, metadata name: {:s}",
                            Ein_buffer.get_buffer_name(), ndarray.quantity_name(),
                            metadata->get_name());
            if (!(metadata->type == ndarray.value_datatype))
                FATAL_ERROR("buffer name: {:s}, metadata type: {:s}, ndarray type: {:s}",
                            Ein_buffer.get_buffer_name(), kotekan::type_to_string(metadata->type),
                            kotekan::type_to_string(ndarray.value_datatype));
            if (!(metadata->dims == int(ndarray.rank)))
                FATAL_ERROR("buffer name: {:s}, metadata rank: {:d}, ndarray rank: {:d}",
                            Ein_buffer.get_buffer_name(), metadata->dims, int(ndarray.rank));
            for (std::size_t d = 0; d < ndarray.rank; ++d) {
                if (!(metadata->get_dimension_name(d) == ndarray.dimname(d)))
                    FATAL_ERROR("buffer name: {:s}, dimension: {:d}: dimension name: {:s}, "
                                "metadata name: {:s}",
                                Ein_buffer.get_buffer_name(), d, ndarray.dimname(d),
                                metadata->get_dimension_name(d));
                // The ring buffer direction is special
                if (d > 0 && !(metadata->dim[d] == int(ndarray.extent(d))))
                    FATAL_ERROR("buffer name: {:s}, dimension: {:d}: metadata extent: {:d}, "
                                "ndarray extent: {:d}",
                                Ein_buffer.get_buffer_name(), d, metadata->dim[d],
                                int(ndarray.extent(d)));
                if (!(metadata->dim_scaling[d] == ndarray.dimscaling(d)))
                    FATAL_ERROR("buffer name: {:s}, dimension: {:d}: metadata dim_scaling: {:d}, "
                                "ndarray dimscaling: {:d}",
                                Ein_buffer.get_buffer_name(), d, metadata->dim_scaling[d],
                                ndarray.dimscaling(d));
                if (!(metadata->stride[d] == ndarray.stride(d)))
                    FATAL_ERROR("buffer name: {:s}, dimension: {:d}: metadata stride: {:d}, "
                                "ndarray stride: {:d}",
                                Ein_buffer.get_buffer_name(), d, metadata->stride[d],
                                ndarray.stride(d));
            }
        } else {
            scatter_indices_buffer.check_metadata();
        }
    } // if !did_set_metadata

    const char* exc_arg = "exception";
    std::int32_t Tin_min_arg;
    std::int32_t Tin_max_arg;
    std::int32_t T_min_arg;
    std::int32_t T_max_arg;
    array_desc Ein_arg(Ein_memory, Ein_length_in_bytes);
    array_desc E_arg(E_memory, E_length_in_bytes);
    array_desc scatter_indices_arg(scatter_indices_memory, scatter_indices_length_in_bytes);
    array_desc info_arg(info_memory, info_length_in_bytes);
    void* args[] = {
        &exc_arg, &Tin_min_arg, &Tin_max_arg,         &T_min_arg, &T_max_arg,
        &Ein_arg, &E_arg,       &scatter_indices_arg, &info_arg,
    };

    // Ein_arg = array_desc(Ein_memory, Ein_length_in_bytes);
    // E_arg = array_desc_arg(E_memory, E_length_in_bytes);

    // Ringbuffer size
    const std::ptrdiff_t Tin_ringbuf = Ein_buffer.get_ndarray().extent(0);
    const std::ptrdiff_t T_ringbuf = E_buffer.get_ndarray().extent(0);

    const std::ptrdiff_t Tin_min = Ein_buffer.get_read_valid().begin();
    const std::ptrdiff_t Tin_max = Ein_buffer.get_read_valid().end();
    const std::ptrdiff_t T_min = E_buffer.get_write_valid().begin();
    const std::ptrdiff_t T_max = E_buffer.get_write_valid().end();

    const std::ptrdiff_t Tin_length = Tin_max - Tin_min;
    const std::ptrdiff_t T_length = T_max - T_min;

    // Pass time spans to kernel
    // The kernel will wrap the upper bounds to make them fit into the ringbuffer
    Tin_min_arg = mod(Tin_min, Tin_ringbuf);
    Tin_max_arg = Tin_min_arg + Tin_length;
    T_min_arg = mod(T_min, T_ringbuf);
    T_max_arg = T_min_arg + T_length;

    // Since we use a ring buffer we do not need to update `meta->fpga_seq_num`

    // Copy inputs to device memory

    if (poison_buffers) {
        E_buffer.set_to_poison(0x00);
        info_buffer.set_to_poison(0xff);
    } // if (poison_buffers)

    const std::string symname = "Transpose256_hirax128_" + std::string(kernel_symbol);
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

        CHECK_CUDA_ERROR(cudaStreamSynchronize(device.getStream(cuda_stream_id)));

        // Check error codes
        // TODO: Introduce a new "unbuffered" buffer; do this there
        for (int block = 0; block < info_lengths[info_index_block]; ++block) {
            for (int warp = 0; warp < info_lengths[info_index_warp]; ++warp) {
                for (int thread = 0; thread < info_lengths[info_index_thread]; ++thread) {
                    const std::ptrdiff_t i = info_strides[info_index_thread] * thread
                                             + info_strides[info_index_warp] * warp
                                             + info_strides[info_index_block] * block;
                    const std::uint32_t val = host_info_buffer.data()[i];
                    if (val != 0)
                        ERROR("CUDA kernel Transpose256_hirax128 returned 'info' value {:d} "
                              "for thread {:d} warp {:d} block {:d} at index {:d} (zero indicates "
                              "no error)",
                              val, thread, warp, block, i);
                }
            }
        }

        const std::int32_t error_code =
            *std::max_element((const std::int32_t*)&*host_info_buffer.begin(),
                              (const std::int32_t*)&*host_info_buffer.end());
        if (error_code != 0)
            FATAL_ERROR("CUDA kernel Transpose256_hirax128 returned error code: {}", error_code);

        E_buffer.check_for_poison(0x00);
    } // if (poison_buffers)

    return record_end_event();
}

void cudaTranspose256_hirax128::finalize_frame() {
    // Advance the input ring buffer
    Ein_buffer.finish_read();

    // Advance the output ring buffer
    E_buffer.finish_write();

    cudaCommand::finalize_frame();
}
