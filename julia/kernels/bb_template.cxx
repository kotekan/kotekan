/**
 * @file
 * @brief CUDA {{{kernel_name}}} kernel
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
    for (std::size_t d=0; d<D; ++d)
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
 * @class cuda{{{kernel_name}}}
 * @brief cudaCommand for {{{kernel_name}}}
 */
class cuda{{{kernel_name}}} : public cudaCommand {
public:
    cuda{{{kernel_name}}}(Config & config, const std::string& unique_name,
                          bufferContainer& host_buffers, cudaDeviceInterface& device, const int instance_num);
    virtual ~cuda{{{kernel_name}}}();
    
    int wait_on_precondition() override;
    cudaEvent_t execute(cudaPipelineState& pipestate, const std::vector<cudaEvent_t>& pre_events) override;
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
            ptr(static_cast<T*>(ptr)),
            maxsize(bytes),
            dims{std::int64_t(maxsize / sizeof(T))},
            len(maxsize / sizeof(T)) {}
    };
    using array_desc = CuDeviceArray<std::int32_t, 1>;

    // Kernel design parameters:
    {{#kernel_design_parameters}}
        static constexpr {{{type}}} {{{name}}} = {{{value}}};
    {{/kernel_design_parameters}}

    // Kernel compile parameters:
    static constexpr int minthreads = {{{minthreads}}};
    static constexpr int blocks_per_sm = {{{num_blocks_per_sm}}};

    // Kernel call parameters:
    static constexpr int threads_x = {{{num_threads}}};
    static constexpr int threads_y = {{{num_warps}}};
    static constexpr int blocks = {{{num_blocks}}};
    static constexpr int shmem_bytes = {{{shmem_bytes}}};

    // Kernel name:
    static constexpr const char* kernel_symbol = "{{{kernel_symbol}}}";

    // Kernel arguments:
    enum class args {
        {{#kernel_arguments}}
            {{{name}}},
        {{/kernel_arguments}}
        count
    };

    {{#kernel_arguments}}
        // {{{name}}}: {{{kotekan_name}}}
        static constexpr const char *{{{name}}}_quantity = "{{{name}}}";
        static constexpr kotekan::DataType {{{name}}}_type = kotekan::{{{type}}};
        {{^isscalar}}
            enum {{{name}}}_indices {
                {{#axes}}
                    {{{name}}}_index_{{{label}}},
                {{/axes}}
                {{{name}}}_rank,
            };
            static constexpr std::array<const char*, {{{name}}}_rank> {{{name}}}_labels = {
                {{#axes}}
                    "{{{label}}}",
                {{/axes}}
            };
            static constexpr std::array<std::ptrdiff_t, {{{name}}}_rank> {{{name}}}_lengths = {
                {{#axes}}
                    {{{length}}},
                {{/axes}}
            };
            static constexpr std::array<std::ptrdiff_t, {{{name}}}_rank> {{{name}}}_dimscalings = {
                {{#axes}}
                    {{{dimscaling}}},
                {{/axes}}
            };
            static constexpr auto {{{name}}}_calc_stride = [](int dim) {
                std::ptrdiff_t str = 1;
                for (int d = 0; d < dim; ++d)
                    str *= {{{name}}}_lengths[d];
                return str;
            };
            static constexpr std::array<std::ptrdiff_t, {{{name}}}_rank + 1> {{{name}}}_strides = {
                {{#axes}}
                    {{{name}}}_calc_stride({{{name}}}_index_{{{label}}}),
                {{/axes}}
                {{{name}}}_calc_stride({{{name}}}_rank),
            };
            static constexpr std::ptrdiff_t {{{name}}}_length = {{{name}}}_strides[{{{name}}}_rank];
            static constexpr std::ptrdiff_t {{{name}}}_length_in_bytes = type_total_bytes({{{name}}}_type) * {{{name}}}_length;
        {{/isscalar}}
        //
    {{/kernel_arguments}}

    const bool poison_buffers;

    // Kotekan buffer names
    {{#kernel_arguments}}
        {{^isscalar}}
            const std::string {{{name}}}_name;
        {{/isscalar}}
    {{/kernel_arguments}}

    // Lifetimes of slowly varying inputs, in FPGA samples
    {{#kernel_arguments}}
        {{#haslifetime}}
            const std::ptrdiff_t {{{name}}}_lifetime_in_samples;
        {{/haslifetime}}
    {{/kernel_arguments}}

    // Buffers
    {{#kernel_arguments}}
        {{^isscalar}}
            {{#hasbuffer}}
                {{#hasringbuffer}}
                    NDArrayRingBuffer<kotekan::GetType_t<{{{name}}}_type>, {{{name}}}_rank> {{{name}}}_buffer;
                {{/hasringbuffer}}
                {{^hasringbuffer}}
                    NDArrayBuffer<kotekan::GetType_t<{{{name}}}_type>, {{{name}}}_rank> {{{name}}}_buffer;
                {{/hasringbuffer}}
            {{/hasbuffer}}
            {{^hasbuffer}}
                NDArrayBuffer<kotekan::GetType_t<{{{name}}}_type>, {{{name}}}_rank> {{{name}}}_buffer;
                std::vector<kotekan::GetType_t<{{{name}}}_type>> host_{{{name}}}_buffer;
            {{/hasbuffer}}
        {{/isscalar}}
    {{/kernel_arguments}}

    // To avoid trailing comma below
    int dummy;
};

REGISTER_CUDA_COMMAND(cuda{{{kernel_name}}});

cuda{{{kernel_name}}}::cuda{{{kernel_name}}}(Config& config,
                                             const std::string& unique_name,
                                             bufferContainer& host_buffers,
                                             cudaDeviceInterface& device,
                                             const int instance_num):
    cudaCommand(config, unique_name, host_buffers, device, instance_num, no_cuda_command_state,
        "{{{kernel_name}}}", "{{{kernel_name}}}.ptx"),

    poison_buffers(config.get_default<bool>(unique_name, "poison_buffers", false)),

    {{#kernel_arguments}}
        {{^isscalar}}
            {{#hasbuffer}}
                {{{name}}}_name(config.get<std::string>(unique_name, "{{{kotekan_name}}}")),
            {{/hasbuffer}}
            {{^hasbuffer}}
                {{{name}}}_name(unique_name + "/{{{kotekan_name}}}"),
            {{/hasbuffer}}
        {{/isscalar}}
    {{/kernel_arguments}}

    {{#kernel_arguments}}
        {{#haslifetime}}
            {{{name}}}_lifetime_in_samples(config.get<std::int64_t>(unique_name, "{{{lifetime_config}}}")),
        {{/haslifetime}}
    {{/kernel_arguments}}

    {{#kernel_arguments}}
        {{^isscalar}}
            {{#hasbuffer}}
                {{#hasringbuffer}}
                    {{{name}}}_buffer(
                        {{{name}}}_name,
                        {{{name}}}_quantity,
                        reverse({{{name}}}_lengths),
                        reverse({{{name}}}_labels),
                        {{#haslifetime}}
                            with_leading_dimscaling(reverse({{{name}}}_dimscalings), {{{name}}}_lifetime_in_samples),
                        {{/haslifetime}}
                        {{^haslifetime}}
                            reverse({{{name}}}_dimscalings),
                        {{/haslifetime}}
                        *this
                    ),
                {{/hasringbuffer}}
                {{^hasringbuffer}}
                    {{{name}}}_buffer(
                        {{{name}}}_name,
                        {{{name}}}_quantity,
                        reverse({{{name}}}_lengths),
                        reverse({{{name}}}_labels),
                        reverse({{{name}}}_dimscalings),
                        *this
                        {{#do_once}}
                            , buffer_type_t::do_once
                        {{/do_once}}
                    ),
                {{/hasringbuffer}}
            {{/hasbuffer}}
            {{^hasbuffer}}
                {{{name}}}_buffer(
                    {{{name}}}_name,
                    {{{name}}}_quantity,
                    reverse({{{name}}}_lengths),
                    reverse({{{name}}}_labels),
                    reverse({{{name}}}_dimscalings),
                    *this
                ),
                host_{{{name}}}_buffer({{{name}}}_length),
            {{/hasbuffer}}
        {{/isscalar}}
    {{/kernel_arguments}}

    dummy()                      // avoid trailing comma
{
    // Register host memory
    {{#kernel_arguments}}
        {{^isscalar}}
            {{^hasbuffer}}
                CHECK_CUDA_ERROR(cudaHostRegister(host_{{{name}}}_buffer.data(),
                                                  host_{{{name}}}_buffer.size() * sizeof *host_{{{name}}}_buffer.data(),
                                                  0));
            {{/hasbuffer}}
        {{/isscalar}}
    {{/kernel_arguments}}

    {{#kernel_arguments}}
        {{^isscalar}}
            {{#hasbuffer}}
                {{^isoutput}}
                    {{{name}}}_buffer.register_consumer();
                {{/isoutput}}
                {{#isoutput}}
                    {{{name}}}_buffer.register_producer();
                {{/isoutput}}
            {{/hasbuffer}}
            {{^hasbuffer}}
                register_gpu_buffer_user({.name = {{{name}}}_name, .is_array = true, .does_read = true, .does_write = true});
            {{/hasbuffer}}
        {{/isscalar}}
    {{/kernel_arguments}}

    // Slowly varying inputs are held in a ring buffer and read without claiming, one element
    // per lifetime. The output `J` is a regular buffer, so the number of time samples per
    // kernel invocation is fixed by the output frame size and cannot be shrunk to fit a
    // lifetime -- hence the lifetime has to be a whole number of invocations instead.
    {{#kernel_arguments}}
        {{#haslifetime}}
            {
                const std::ptrdiff_t T_read_max = E_buffer.get_ndarray().extent(0) / 4;
                if ({{{name}}}_lifetime_in_samples <= 0
                    || {{{name}}}_lifetime_in_samples % T_read_max != 0)
                    FATAL_ERROR("{{{lifetime_config}}} {:d} must be a positive multiple of the "
                                "processing cadence of {:d} time samples",
                                {{{name}}}_lifetime_in_samples, T_read_max);
            }
        {{/haslifetime}}
    {{/kernel_arguments}}

    set_command_type(gpuCommandType::KERNEL);

    // Build the PTX once per device: the kernels live in this device's `runtime_kernels`, shared
    // by the `buffer_depth` instances of this command (building twice is fatal), while a stage on
    // another GPU has its own device. (A static flag would be shared by the stages of all GPUs.)
    if (!device.runtime_kernels.count("{{{kernel_name}}}_" + std::string(kernel_symbol))) {
        const std::vector<std::string> opts = {
            "--gpu-name={{{cuda_arch}}}",
            "--verbose",
        };
        const char * const kernel_code =
        #include "{{{kernel_name}}}.ptx"
        ;
        device.build_ptx(kernel_code, "lib/cuda/generated/{{{kernel_name}}}.ptx", {kernel_symbol}, opts, "{{{kernel_name}}}_");
    }
}

cuda{{{kernel_name}}}::~cuda{{{kernel_name}}}() {}

int cuda{{{kernel_name}}}::wait_on_precondition() {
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
            const std::ptrdiff_t T_read = round_down(min(T_available, T_read_max), cuda_granularity_number_of_timesamples);
                return read_descriptor_t{.claimed = T_read, .read = T_read};
        });
        if (errcode < 0)
            return errcode;
    }

    // Slowly varying inputs: locate the element covering the voltage samples we just claimed,
    // then read it. We read the same element on every invocation within its lifetime, and claim
    // it only on the last one, so that the producer can recycle it afterwards.
    {{#kernel_arguments}}
        {{#haslifetime}}
            {
                const std::ptrdiff_t T_begin = E_buffer.get_read_valid().begin();
                const std::ptrdiff_t T_end = E_buffer.get_read_valid().end();
                const std::ptrdiff_t element = kotekan::div(T_begin, {{{name}}}_lifetime_in_samples);
                const std::ptrdiff_t lifetime_end = (element + 1) * {{{name}}}_lifetime_in_samples;
                // The constructor checks the cadences against each other; a short read (a starved
                // voltage ring buffer) can still push a window across a boundary.
                if (T_end > lifetime_end)
                    FATAL_ERROR("voltage samples [{:d},{:d}) straddle the end {:d} of {{{name}}} "
                                "element {:d}; {{{lifetime_config}}} {:d} and the voltage stream "
                                "are not aligned",
                                T_begin, T_end, lifetime_end, element,
                                {{{name}}}_lifetime_in_samples);
                const bool last_use = T_end == lifetime_end;
                DEBUG("Waiting for {{{name}}} input ringbuffer data for frame {:d}...", gpu_frame_id);
                const int errcode = {{{name}}}_buffer.wait_and_claim_readable(
                    [&](const std::ptrdiff_t available_elements) {
                        if (available_elements < 1)
                            return read_descriptor_t{.claimed = 0, .read = 0};
                        return read_descriptor_t{.claimed = last_use ? 1 : 0, .read = 1};
                    });
                if (errcode < 0)
                    return errcode;
                DEBUG("Done waiting for {{{name}}} input ringbuffer data for frame {:d}; "
                      "using element {:d}{:s}",
                      gpu_frame_id, element, last_use ? " (last use)" : "");
                assert({{{name}}}_buffer.get_read_valid().begin() == element);
            }
        {{/haslifetime}}
    {{/kernel_arguments}}

    return 0;
}

cudaEvent_t cuda{{{kernel_name}}}::execute(cudaPipelineState& /*pipestate*/, const std::vector<cudaEvent_t>& /*pre_events*/) {
    pre_execute();
    record_start_event();

    {{#kernel_arguments}}
        {{^isscalar}}
            void* const {{{name}}}_memory = {{{name}}}_buffer.get_ndarray().data();
        {{/isscalar}}
    {{/kernel_arguments}}

    {{#kernel_arguments}}
        {{#hasbuffer}}
            {{^isoutput}}
                {{{name}}}_buffer.check_metadata();
            {{/isoutput}}
            {{#isoutput}}
                {{{name}}}_buffer.set_metadata(E_buffer.get_metadata());
            {{/isoutput}}
        {{/hasbuffer}}
    {{/kernel_arguments}}

    const char* exc_arg = "exception";
    {{#kernel_arguments}}
        {{^isscalar}}
            array_desc {{{name}}}_arg({{{name}}}_memory, {{{name}}}_length_in_bytes);
        {{/isscalar}}
        {{#isscalar}}
            std::{{{type}}}_t {{{name}}}_arg;
        {{/isscalar}}
    {{/kernel_arguments}}
    void* args[] = {
        &exc_arg,
        {{#kernel_arguments}}
            &{{{name}}}_arg,
        {{/kernel_arguments}}
    };

    // Set E_memory to beginning of input ring buffer
    E_arg = array_desc(E_memory, E_length_in_bytes);

    // Slowly varying inputs: the kernel wants a single element, not the whole ring buffer.
    {{#kernel_arguments}}
        {{#haslifetime}}
            {
                const std::ptrdiff_t ring_length = {{{name}}}_buffer.get_ndarray().extent(0);
                const std::ptrdiff_t element = {{{name}}}_buffer.get_read_valid().begin();
                {{{name}}}_arg = array_desc({{{name}}}_buffer.get_ndarray().data()
                                                + {{{name}}}_buffer.get_ndarray().stride(0)
                                                      * (element % ring_length),
                                            {{{name}}}_length_in_bytes / ring_length);
            }
        {{/haslifetime}}
    {{/kernel_arguments}}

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
            FATAL_ERROR("Input buffer E has time_downsampling_fpga={:d}, but the dim scalings "
                        "generated for kernel {{{kernel_name}}} assume an input sampled at the "
                        "FPGA rate",
                        E_meta->get_time_downsampling_fpga());
        // `J` splits the time direction into a slow `Thi` (dimension 0, extent 1) and a fast
        // `T`. `time_downsampling_fpga` describes dimension 0, i.e. the whole frame, so it is
        // that dimension's scaling, not the input's value that `set_metadata` copied over.
        J_meta->set_time_downsampling_fpga(static_cast<int>(J_buffer.get_ndarray().dimscaling(0)));

        // Element `k` of a slowly varying input covers the samples `k * lifetime` onwards,
        // counted from the voltage ring buffer's logical beginning -- so the two streams have
        // to start at the same sequence number.
        {{#kernel_arguments}}
            {{#haslifetime}}
                // A misaligned slowly varying input would be applied to the wrong samples,
                // silently corrupting the output, so check this on every frame.
                if ({{{name}}}_buffer.get_metadata()->get_fpga_seq_num() != E_meta->get_fpga_seq_num())
                    FATAL_ERROR("Buffer {{{name}}} begins at FPGA sequence number {:d}, but the "
                                "voltage buffer E begins at {:d}; kernel {{{kernel_name}}} requires "
                                "them to be aligned",
                                {{{name}}}_buffer.get_metadata()->get_fpga_seq_num(),
                                E_meta->get_fpga_seq_num());
            {{/haslifetime}}
        {{/kernel_arguments}}
    }

    // Copy inputs to device memory
    {{#kernel_arguments}}
        {{^isscalar}}
            {{^hasbuffer}}
                {{^isoutput}}
                    CHECK_CUDA_ERROR(cudaMemcpyAsync({{{name}}}_memory,
                                                     host_{{{name}}}_buffer.data(),
                                                     {{{name}}}_length_in_bytes,
                                                     cudaMemcpyHostToDevice,
                                                     device.getStream(cuda_stream_id)));
                {{/isoutput}}
            {{/hasbuffer}}
        {{/isscalar}}
    {{/kernel_arguments}}

    if (poison_buffers) {
        J_buffer.set_to_poison({{{J_poison}}});
        info_buffer.set_to_poison(0xff);
        log_buffer.set_to_poison(0xff);

        // Initialize host-side buffer arrays
        {{#kernel_arguments}}
            {{^isscalar}}
                {{^hasbuffer}}
                    {{#isoutput}}
                        CHECK_CUDA_ERROR(cudaMemsetAsync({{{name}}}_memory,
                                                         0xff,
                                                         {{{name}}}_length_in_bytes,
                                                         device.getStream(cuda_stream_id)));
                    {{/isoutput}}
                {{/hasbuffer}}
            {{/isscalar}}
        {{/kernel_arguments}}
    } // if (poison_buffers)

    const std::string symname = "{{{kernel_name}}}_" + std::string(kernel_symbol);
    CHECK_CU_ERROR(cuFuncSetAttribute(device.runtime_kernels[symname],
                                      CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                      shmem_bytes));

    const CUresult err =
        cuLaunchKernel(device.runtime_kernels[symname],
                       blocks, 1, 1, threads_x, threads_y, 1,
                       shmem_bytes,
                       device.getStream(cuda_stream_id),
                       args, NULL);

    if (err != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(err, &errStr);
        ERROR("cuLaunchKernel: Error number: {}: {}", (int)err, errStr);
    }

    if (poison_buffers) {
        // Copy results back to host memory
        {{#kernel_arguments}}
            {{^isscalar}}
                {{^hasbuffer}}
                    {{#isoutput}}
                        CHECK_CUDA_ERROR(cudaMemcpyAsync(host_{{{name}}}_buffer.data(),
                                                         {{{name}}}_memory,
                                                         {{{name}}}_length_in_bytes,
                                                         cudaMemcpyDeviceToHost,
                                                         device.getStream(cuda_stream_id)));
                    {{/isoutput}}
                {{/hasbuffer}}
            {{/isscalar}}
        {{/kernel_arguments}}

        CHECK_CUDA_ERROR(cudaStreamSynchronize(device.getStream(cuda_stream_id)));

        // Check error codes
        // TODO: Introduce a new "unbuffered" buffer; do this there
        const std::int32_t error_code = *std::max_element((const std::int32_t*)&*host_info_buffer.begin(),
                                                          (const std::int32_t*)&*host_info_buffer.end());
        if (error_code != 0)
            ERROR("CUDA kernel returned error code: {}", error_code);

        // TODO: Introduce a new "unbuffered" buffer; do this there
        for (int block = 0; block < info_lengths[info_index_block]; ++block) {
            for (int warp = 0; warp < info_lengths[info_index_warp]; ++warp) {
                for (int thread = 0; thread < info_lengths[info_index_thread]; ++thread) {
                    const std::ptrdiff_t i =
                        info_strides[info_index_thread] * thread +
                        info_strides[info_index_warp] * warp +
                        info_strides[info_index_block] * block;
                    const std::uint32_t val = host_info_buffer.data()[i];
                    if (val != 0)
                        ERROR("CUDA kernel {{{kernel_name}}} returned 'info' value {:d} "
                              "for thread {:d} warp {:d} block {:d} at index {:d} (zero indicates no error)",
                              val, thread, warp, block, i);
                }
            }
        }

        // Check log codes
        const std::uint32_t log_code = *std::max_element((const std::uint32_t*)&*host_log_buffer.begin(),
                                                         (const std::uint32_t*)&*host_log_buffer.end());
        if (log_code != 0)
            WARN("CUDA kernel {{{kernel_name}}} returned log code cuLaunchKernel: {}", log_code);

        // TODO: Introduce a new "unbuffered" buffer; do this there
        for (std::size_t i = 0; i < host_log_buffer.size(); ++i) {
            const std::uint32_t val = host_log_buffer.data()[i];
            if (val != 0)
                WARN("CUDA kernel {{{kernel_name}}} returned 'log' value {:d} at index {:d} (zero "
                     "indicates success)",
                     val, i);
        }

        J_buffer.check_for_poison({{{J_poison}}});
    } // if (poison_buffers)

    return record_end_event();
}

void cuda{{{kernel_name}}}::finalize_frame() {
    // Advance the input ring buffers
    E_buffer.finish_read();
    {{#kernel_arguments}}
        {{#haslifetime}}
            {{{name}}}_buffer.finish_read();
        {{/haslifetime}}
    {{/kernel_arguments}}

    cudaCommand::finalize_frame();
}
