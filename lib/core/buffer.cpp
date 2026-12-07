#include "buffer.hpp"

#include <algorithm>  // for min
#include <assert.h>   // for assert
#include <chrono>     // for duration, operator+, nanoseconds, seconds, system_clock
#include <errno.h>    // for errno
#include <exception>  // for exception_ptr, current_exception, rethrow_exception
#include <json.hpp>   // for basic_json, json
#include <limits>     // for numeric_limits
#include <pthread.h>  // for pthread_create, pthread_detach, pthread_exit, pthread_seta...
#include <sched.h>    // for CPU_SET, CPU_ZERO, cpu_set_t
#include <sstream>    // for ostringstream
#include <stdexcept>  // for runtime_error
#include <stdlib.h>   // for free, malloc
#include <string.h>   // for strerror, memset, memcpy
#include <sys/mman.h> // for mlock, mmap, munmap, MAP_FAILED
#include <utility>    // for pair

// IWYU pragma: no_include <asm/mman-common.h>
// IWYU pragma: no_include <asm/mman.h>
#include "PipelineGraph.hpp"  // for human_bytes, array_layout_line
#include "errors.h"           // for CHECK_ERROR_F, ERROR_F, CHECK_MEM_F, DEBUG2_F
#include "kotekanLogging.hpp" // for DEBUG2, DEBUG, ERROR, WARN, FATAL_ERROR, logLevel, INFO
#include "metadata.hpp"       // for metadataObject, metadataPool
#include "nt_memset.h"        // for nt_memset
#include "numaPolicy.hpp"     // for ScopedNumaPolicy
#include "util.h"             // for e_time

#include "fmt.hpp" // for compile_string_to_view, format, fmt
#ifndef MAC_OSX
#include <fcntl.h>          // for open, O_RDWR, O_CLOEXEC
#include <linux/dma-heap.h> // for dma_heap_allocation_data, DMA_HEAP_IOCTL_ALLOC
#include <linux/mman.h>     // for MAP_HUGE_2MB, MAP_PRIVATE
#include <sys/ioctl.h>      // for ioctl
#include <unistd.h>         // for close
#endif
#include <time.h> // for timespec
#ifdef WITH_NUMA
#include <numa.h>   // for bitmask, numa_allocate_nodemask, numa_bitmask_free, numa_b...
#include <numaif.h> // for mbind, MPOL_BIND, MPOL_MF_STRICT
#endif

// It is assumed this is a power of two in the code.
#define HUGE_PAGE_SIZE 2097152

struct zero_frames_thread_args {
    Buffer* buf;
    int ID;
};

GenericBuffer::GenericBuffer(const std::string& _buffer_name, const std::string& _buffer_type,
                             std::shared_ptr<metadataPool> pool, int _num_frames) :
    num_frames(_num_frames), shutdown_signal(false), buffer_name(_buffer_name),
    buffer_type(_buffer_type), metadata_pool(pool), metadata(num_frames, nullptr) {
    set_log_prefix(_buffer_type + "Buffer \"" + _buffer_name + "\"");
}

GenericBuffer::~GenericBuffer() {}

void GenericBuffer::set_metadata(int ID, std::shared_ptr<metadataObject> meta) {
    assert(ID >= 0);
    assert(ID < num_frames);
    buffer_lock lock(mutex);
    metadata[ID] = meta;
}

void GenericBuffer::register_consumer(const std::string& name) {
    buffer_lock lock(mutex);

    DEBUG("Registering consumer {:s} for buffer {:s}", name, buffer_name);

    auto const& ins = consumers.try_emplace(name, name, num_frames);
    if (!ins.second) {
        ERROR("You cannot register two consumers with the same name (\"{:s}\")!", name);
        assert(0); // Optional
        return;
    }
}

void GenericBuffer::unregister_consumer(const std::string& name, bool leave_last) {
    {
        buffer_lock lock(mutex);

        // Optional: do not unregister if this is the last consumer.
        if (leave_last && consumers.size() == 1) {
            DEBUG("Not unregistering consumer {:s} for buffer {:s}, it is the last consumer.", name,
                  buffer_name);
            return;
        }

        DEBUG("Unregistering consumer {:s} for buffer {:s}", name, buffer_name);
        size_t nrem = consumers.erase(name);
        if (nrem == 0) {
            ERROR("The consumer {:s} hasn't been registered, cannot unregister!", name);
            return;
        }
        consumers_epoch++;
    }
    // Signal producers in case removing this consumer causes a buffer to become writable
    empty_cond.notify_all();
    // Wake any wait_for_full_frame() this consumer is blocked in, so that it
    // observes its own removal instead of waiting on an erased map entry.
    full_cond.notify_all();
}

void GenericBuffer::register_producer(const std::string& name) {
    buffer_lock lock(mutex);
    DEBUG("Buffer: {:s} Registering producer: {:s}", buffer_name, name);

    auto const& ins = producers.try_emplace(name, name, num_frames);
    if (!ins.second) {
        ERROR("You cannot register two producers with the same name (\"{:s}\")!", name);
        assert(0); // Optional
        return;
    }
}

int GenericBuffer::get_num_consumers() {
    buffer_lock lock(mutex);
    return consumers.size();
}

int GenericBuffer::get_num_producers() {
    buffer_lock lock(mutex);
    return producers.size();
}

std::vector<std::string> GenericBuffer::get_consumer_names() {
    buffer_lock lock(mutex);
    std::vector<std::string> names;
    names.reserve(consumers.size());
    for (auto& consumer : consumers)
        names.push_back(consumer.second.name);
    return names;
}

std::vector<std::string> GenericBuffer::get_producer_names() {
    buffer_lock lock(mutex);
    std::vector<std::string> names;
    names.reserve(producers.size());
    for (auto& producer : producers)
        names.push_back(producer.second.name);
    return names;
}

void GenericBuffer::pass_metadata(int from_ID, GenericBuffer* to_buf, int to_ID) {
    buffer_lock lock(mutex);
    if (metadata[from_ID] == nullptr) {
        WARN("No metadata in source buffer {:s}[{:d}], was this intended?", buffer_name, from_ID);
        return;
    }
    std::shared_ptr<metadataObject> metadata_container = metadata[from_ID];
    to_buf->set_metadata(to_ID, metadata_container);
}

void GenericBuffer::copy_metadata(int from_ID, GenericBuffer* to_buf, int to_ID) {
    buffer_lock lock(mutex);
    if (!metadata[from_ID]) {
        WARN("No metadata in source buffer {:s}[{:d}], was this intended?", buffer_name, from_ID);
        return;
    }
    if (!to_buf->metadata[to_ID]) {
        WARN("No metadata in dest buffer {:s}[{:d}], was this intended?", to_buf->buffer_name,
             to_ID);
        return;
    }
    to_buf->private_copy_metadata(to_ID, this, from_ID);
}

void GenericBuffer::private_copy_metadata(int dest_frame_id, GenericBuffer* src, int src_frame_id) {
    std::shared_ptr<metadataObject> from_metadata_container = src->metadata[src_frame_id];
    std::shared_ptr<metadataObject> to_metadata_container = metadata[dest_frame_id];
    if (from_metadata_container->get_object_size() != to_metadata_container->get_object_size()) {
        WARN("Metadata sizes don't match, cannot copy metadata!!");
        return;
    }
    to_metadata_container->deepCopy(from_metadata_container);
}

void GenericBuffer::allocate_new_metadata_object(int ID) {
    assert(ID >= 0);
    assert(ID < num_frames);

    buffer_lock lock(mutex);
    if (metadata_pool == nullptr) {
        FATAL_ERROR("No metadata pool on %s but metadata was needed by a producer",
                    buffer_name.c_str());
    }
    DEBUG2_F("Called allocate_new_metadata_object, buf %p, %d", this, ID);

    if (!metadata[ID])
        metadata[ID] = metadata_pool->request_metadata_object();
}

// Might return empty (null)
std::shared_ptr<metadataObject> GenericBuffer::get_metadata(int ID) {
    assert(ID >= 0);
    assert(ID < num_frames);
    return metadata[ID];
}

void GenericBuffer::send_shutdown_signal() {
    DEBUG("Setting shutdown signal");
    {
        buffer_lock lock(mutex);
        shutdown_signal = true;
    }
    empty_cond.notify_all();
    full_cond.notify_all();
}

void GenericBuffer::json_description(nlohmann::json& buf_json) {
    // Copy the stage info out under the lock and build the JSON (which
    // allocates) after releasing it, to keep REST queries off the frame path.
    struct StageSnapshot {
        std::string name;
        int last_frame_acquired;
        int last_frame_released;
        std::vector<bool> is_done;
    };
    std::vector<StageSnapshot> consumer_snapshots;
    std::vector<StageSnapshot> producer_snapshots;
    {
        buffer_lock lock(mutex);
        consumer_snapshots.reserve(consumers.size());
        for (const auto& c : consumers)
            consumer_snapshots.push_back({c.second.name, c.second.last_frame_acquired,
                                          c.second.last_frame_released, c.second.is_done});
        producer_snapshots.reserve(producers.size());
        for (const auto& p : producers)
            producer_snapshots.push_back({p.second.name, p.second.last_frame_acquired,
                                          p.second.last_frame_released, p.second.is_done});
    }
    buf_json["consumers"];
    for (const auto& c : consumer_snapshots) {
        buf_json["consumers"][c.name] = {};
        buf_json["consumers"][c.name]["last_frame_acquired"] = c.last_frame_acquired;
        buf_json["consumers"][c.name]["last_frame_released"] = c.last_frame_released;
        for (int f = 0; f < num_frames; ++f)
            buf_json["consumers"][c.name]["marked_frame_empty"].push_back(c.is_done[f] ? 1 : 0);
    }
    buf_json["producers"];
    for (const auto& p : producer_snapshots) {
        buf_json["producers"][p.name] = {};
        buf_json["producers"][p.name]["last_frame_acquired"] = p.last_frame_acquired;
        buf_json["producers"][p.name]["last_frame_released"] = p.last_frame_released;
        for (int f = 0; f < num_frames; ++f)
            buf_json["producers"][p.name]["marked_frame_empty"].push_back(p.is_done[f] ? 1 : 0);
    }
    buf_json["num_frames"] = num_frames;
    buf_json["type"] = buffer_type;
}

kotekan::BufferState GenericBuffer::dot_buffer_state() {
    return kotekan::BufferState::Unknown;
}

double GenericBuffer::dot_occupancy() {
    return std::numeric_limits<double>::quiet_NaN();
}

std::vector<std::string> GenericBuffer::dot_label_lines(const kotekan::GraphOptions&) {
    // Which kind of buffer this is, and the metadata that travels with its
    // frames -- the two things that decide what a consumer can do with it.
    std::string type_line = buffer_type;
    if (metadata_pool)
        type_line += fmt::format(fmt(" · {:s}"), metadata_pool->type_name);
    std::vector<std::string> lines = {buffer_name, type_line};

    // The array layout, when the buffer has one. This is the shape the data
    // actually has at run time, so nothing here has to be inferred from the
    // config or from the kernel sources.
    auto array = get_frame_desc<kotekan::GenericNDArray>();
    if (array) {
        std::vector<std::string> dimnames;
        for (const kotekan::Symbol& dimname : array->get_dimnames())
            dimnames.push_back(dimname ? dimname.get_string() : std::string());
        lines.push_back(kotekan::array_layout_line(type_to_string(array->get_value_datatype()),
                                                   array->get_extents(), dimnames));
    }
    return lines;
}

Buffer::Buffer(int num_frames, size_t len, std::shared_ptr<metadataPool> pool,
               const std::string& _buffer_name, const std::string& _buffer_type, int _numa_node,
               bool _use_hugepages, bool _mlock_frames, const std::vector<int>& cpu_affinity,
               bool zero_new_frames, uint8_t zero_value, const std::string& _dma_heap) :
    GenericBuffer(_buffer_name, _buffer_type, pool, num_frames), frame_size(len),
    // By default don't zero buffers at the end of their use.
    _zero_frames(false), frames(num_frames, nullptr), is_full(num_frames, false),
    peek_in_progress(num_frames, 0), peek_deferred_empty(num_frames, false), last_arrival_time(0),
    use_hugepages(_use_hugepages), mlock_frames(_mlock_frames), numa_node(_numa_node),
    dma_heap(_dma_heap) {
    assert(num_frames > 0);
    if (!dma_heap.empty() && use_hugepages)
        throw std::invalid_argument(fmt::format(
            fmt("Buffer {:s}: dma_heap and use_hugepages are exclusive"), _buffer_name));

    // Get the CPU affinity for the zeroing threads from the config
    CPU_ZERO(&_cpu_set_zero);
    for (auto cpu : cpu_affinity)
        CPU_SET(cpu, &_cpu_set_zero);

    // Allocate everything the constructor creates on the NUMA node the frames
    // are on. bufferFactory wraps the whole construction in the same policy so
    // that the object itself is placed too; this covers a Buffer built directly.
    kotekan::ScopedNumaPolicy bind_memory(numa_node);

    if (use_hugepages) {
        // Round up to the nearest huge page size multiple.
        aligned_frame_size =
            (int)(((size_t)len + (size_t)HUGE_PAGE_SIZE - 1) & -(size_t)HUGE_PAGE_SIZE);
    } else {
        aligned_frame_size = len;
    }

    // Create the frames.
    if (!dma_heap.empty() && len) {
#ifndef MAC_OSX
        const std::string heap_path = "/dev/dma_heap/" + dma_heap;
        int heap_fd = open(heap_path.c_str(), O_RDWR | O_CLOEXEC);
        if (heap_fd < 0)
            throw std::runtime_error(fmt::format(fmt("Buffer {:s}: cannot open {:s}: {:s}"),
                                                 _buffer_name, heap_path, strerror(errno)));
        dmabuf_fds.assign(num_frames, -1);
        for (int i = 0; i < num_frames; ++i) {
            dma_heap_allocation_data d;
            memset(&d, 0, sizeof d);
            d.len = aligned_frame_size;
            d.fd_flags = O_RDWR | O_CLOEXEC;
            if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &d) < 0) {
                int e = errno;
                close(heap_fd);
                throw std::runtime_error(
                    fmt::format(fmt("Buffer {:s}: DMA_HEAP_IOCTL_ALLOC of {:d} B from {:s} failed: "
                                    "{:s}"),
                                _buffer_name, aligned_frame_size, heap_path, strerror(e)));
            }
            dmabuf_fds[i] = (int)d.fd;
            void* p = mmap(nullptr, aligned_frame_size, PROT_READ | PROT_WRITE, MAP_SHARED, d.fd, 0);
            if (p == MAP_FAILED) {
                int e = errno;
                close(heap_fd);
                throw std::runtime_error(fmt::format(fmt("Buffer {:s}: mmap of dma-buf failed: {:s}"),
                                                     _buffer_name, strerror(e)));
            }
            frames[i] = (uint8_t*)p;
            if (zero_new_frames)
                memset(frames[i], zero_value, aligned_frame_size);
        }
        close(heap_fd);
        return;
#else
        throw std::runtime_error("Buffer: dma_heap is only supported on Linux");
#endif
    }
    for (int i = 0; i < num_frames; ++i) {
        if (len) {
            frames[i] = buffer_malloc(aligned_frame_size, numa_node, use_hugepages, mlock_frames,
                                      zero_new_frames, zero_value);
            if (frames[i] == nullptr) {
                throw std::runtime_error(
                    fmt::format(fmt("Failed to allocate Buffer memory: {} bytes: {} ({})"),
                                aligned_frame_size, strerror(errno), errno));
            }
        } else {
            // Put in a pattern != NULL, because NULL is used for signalling, eg in
            // wait_for_empty_frame.
            frames[i] = (uint8_t*)0xffffffff;
        }
    }
}

Buffer::~Buffer() {
    if (!dmabuf_fds.empty()) {
#ifndef MAC_OSX
        for (int i = 0; i < num_frames; ++i) {
            if (frames[i])
                munmap(frames[i], aligned_frame_size);
            if (dmabuf_fds[i] >= 0)
                close(dmabuf_fds[i]);
        }
#endif
        return;
    }
    for (int i = 0; i < num_frames; ++i)
        buffer_free(frames[i], aligned_frame_size, use_hugepages);
}

double Buffer::get_last_arrival_time() {
    return last_arrival_time;
}

double Buffer::get_arrival_rate() {
    buffer_lock lock(mutex);
    if (mean_arrival_period <= 0.0)
        return 0.0;
    // A buffer that has stopped receiving frames should read as stopped, not as
    // whatever it was doing when it last delivered one.
    const double since_last = e_time() - last_arrival_time;
    return 1.0 / std::max(mean_arrival_period, since_last);
}

uint64_t Buffer::get_frames_arrived() {
    buffer_lock lock(mutex);
    return frames_arrived;
}

void Buffer::private_reset_producers(const int ID) {
    for (auto& x : producers)
        x.second.is_done[ID] = false;
}

void Buffer::private_reset_consumers(const int ID) {
    for (auto& x : consumers)
        x.second.is_done[ID] = false;
}

/*
void Buffer::private_mark_consumer_done(const std::string& name, const int ID) {
    auto& con = consumers.at(name);
    assert(con.is_done[ID] == false);
    con.last_frame_released = ID;
    con.is_done[ID] = true;
}
*/

void Buffer::private_mark_producer_done(const std::string& name, const int ID) {
    auto& pro = producers.at(name);
    assert(pro.is_done[ID] == false);
    pro.last_frame_released = ID;
    pro.is_done[ID] = true;
}

bool Buffer::private_consumers_done(const int ID) {
    for (auto& c : consumers)
        if (!c.second.is_done[ID])
            return false;
    return true;
}

bool Buffer::private_producers_done(const int ID) {
    for (auto& x : producers)
        if (!x.second.is_done[ID])
            return false;
    return true;
}

bool Buffer::is_frame_empty(const int ID) {
    assert(ID >= 0);
    assert(ID < num_frames);
    bool empty = true;
    buffer_lock lock(mutex);
    if (is_full[ID])
        empty = false;
    return empty;
}

uint8_t* Buffer::wait_for_full_frame(const std::string& consumer_name, const int ID) {
    std::unique_lock<std::recursive_mutex> lock(mutex);
    // The wait below releases the mutex, and unregister_consumer() may erase
    // this consumer's map entry meanwhile. Hold a pointer to the entry and
    // re-look it up only when consumers_epoch says an entry was erased, so
    // the common wake stays two array reads.
    auto it = consumers.find(consumer_name);
    if (it == consumers.end()) {
        // Not necessarily a bug: a stage that unregistered itself (e.g. with
        // leave_last) may keep consuming until it observes its own removal.
        INFO("wait_for_full_frame({:s}[{:d}]): consumer is not registered, returning no frame.",
             consumer_name, ID);
        return nullptr;
    }
    StageInfo* con = &it->second;
    uint64_t epoch = consumers_epoch;
    DEBUG2("wait_for_full_frame({:s}[{:d}]): waiting...", consumer_name, ID);
    print_full_status();
    // This wait exits when is_full == 1 (i.e. a full buffer) AND
    // when this consumer hasn't already marked this buffer as done, or when
    // this consumer is unregistered while we are waiting.
    full_cond.wait(lock, [&]() {
        if (epoch != consumers_epoch) {
            // Some consumer was unregistered; find out if it was this one.
            auto find = consumers.find(consumer_name);
            if (find == consumers.end()) {
                con = nullptr;
                return true;
            }
            con = &find->second;
            epoch = consumers_epoch;
        }
        return shutdown_signal || (is_full[ID] && !con->is_done[ID]);
    });
    DEBUG2("wait_for_full_frame({:s}[{:d}]): waiting done.", consumer_name, ID);

    if (shutdown_signal)
        return nullptr;
    if (con == nullptr) {
        DEBUG("wait_for_full_frame({:s}[{:d}]): consumer was unregistered while waiting.",
              consumer_name, ID);
        return nullptr;
    }
    assert(is_full[ID] && !con->is_done[ID]);
    con->last_frame_acquired = ID;
    return frames[ID];
}

int Buffer::wait_for_full_frame_timeout(const std::string& name, const int ID,
                                        const struct timespec timeout_time) {
    std::chrono::duration dur =
        std::chrono::seconds{timeout_time.tv_sec} + std::chrono::nanoseconds{timeout_time.tv_nsec};
    std::chrono::time_point<std::chrono::system_clock, decltype(dur)> deadline(dur);
    std::unique_lock<std::recursive_mutex> lock(mutex);
    // See wait_for_full_frame() for the pointer-plus-epoch scheme.
    auto it = consumers.find(name);
    if (it == consumers.end()) {
        INFO("wait_for_full_frame_timeout({:s}[{:d}]): consumer is not registered, returning.",
             name, ID);
        return -1;
    }
    StageInfo* con = &it->second;
    uint64_t epoch = consumers_epoch;

    DEBUG2("wait_for_full_frame_timeout({:s}[{:d}]): waiting...", name, ID);
    bool st = full_cond.wait_until(lock, deadline, [&]() {
        if (epoch != consumers_epoch) {
            auto find = consumers.find(name);
            if (find == consumers.end()) {
                con = nullptr;
                return true;
            }
            con = &find->second;
            epoch = consumers_epoch;
        }
        return shutdown_signal || (is_full[ID] && !con->is_done[ID]);
    });
    DEBUG2("wait_for_full_frame_timeout({:s}[{:d}]): waiting done.", name, ID);

    if (shutdown_signal)
        return -1;

    if (!st)
        return 1;

    if (con == nullptr) {
        DEBUG("wait_for_full_frame_timeout({:s}[{:d}]): consumer was unregistered while waiting.",
              name, ID);
        return -1;
    }
    assert(is_full[ID] && !con->is_done[ID]);
    con->last_frame_acquired = ID;
    return 0;
}

int Buffer::get_num_full_frames() {
    buffer_lock lock(mutex);
    int numFull = 0;
    for (int i = 0; i < num_frames; ++i)
        if (is_full[i])
            numFull++;
    return numFull;
}

int Buffer::peek_newest_full_frame(std::vector<uint8_t>& data_out, size_t max_len,
                                   std::shared_ptr<metadataObject>& metadata_out) {
    const size_t copy_len = std::min(max_len, frame_size);
    int ID = -1;
    uint8_t* frame = nullptr;
    {
        buffer_lock lock(mutex);

        if (last_frame_filled < 0) {
            data_out.clear();
            return -1;
        }

        // Frames fill in ring order, so the first full frame found scanning
        // backwards from the last filled position is the newest one.
        for (int i = 0; i < num_frames; ++i) {
            const int candidate = (last_frame_filled - i + num_frames) % num_frames;
            if (is_full[candidate]) {
                ID = candidate;
                break;
            }
        }
        if (ID == -1) {
            data_out.clear();
            return -1;
        }

        // Defer this frame's empty transition until the copy below finishes.
        // The frame stays full, which is what stops a producer acquiring it in
        // wait_for_empty_frame(), and keeps its metadata out of the pool.
        peek_in_progress[ID]++;
        frame = frames[ID];
        metadata_out = metadata[ID];
    }

    // The pin keeps the frame in place, so the allocation (and its page
    // faults) as well as the copy run here with the buffer unlocked; a peek
    // that found nothing paid for neither. assign() sizes and fills in one
    // pass, and at `len=0` -- the metadata-only request -- copies nothing.
    // If the allocation throws, the unpin below still has to run -- the REST
    // server catches the exception and carries on, and a leaked pin would
    // keep the frame full for good -- so the error is held until after it.
    std::exception_ptr copy_error;
    try {
        data_out.assign(frame, frame + copy_len);
    } catch (...) {
        copy_error = std::current_exception();
    }

    bool broadcast = false;
    {
        buffer_lock lock(mutex);

        peek_in_progress[ID]--;
        if (peek_in_progress[ID] == 0 && peek_deferred_empty[ID]) {
            peek_deferred_empty[ID] = false;
            broadcast = private_finish_frame_empty(ID);
        }
    }

    // Signal the producer that was waiting on the frame this copy was holding.
    if (broadcast)
        empty_cond.notify_all();

    if (copy_error)
        std::rethrow_exception(copy_error);
    return ID;
}

void Buffer::enable_peek_hold() {
    buffer_lock lock(mutex);
    // A pipeline configured this way cannot run, so take kotekan down the way
    // every other unusable-config check does, rather than leaving the exit code
    // to whoever catches the exception.
    if (num_frames < 2)
        FATAL_ERROR("peek_hold on buffer {:s} requires num_frames >= 2: with a single frame the "
                    "producer would deadlock waiting for the held frame",
                    buffer_name);
    // The hold costs one frame slot for as long as the pipeline runs, which on a
    // shallow buffer is a large share of the depth it has to absorb jitter with.
    if (num_frames < peek_hold_shallow_frames)
        WARN("peek_hold on buffer {:s} leaves {:d} of {:d} frames for the pipeline: on a buffer "
             "this shallow the held frame is a large part of its depth, so expect the producer "
             "to block sooner",
             buffer_name, num_frames - 1, num_frames);
    peek_hold_enabled = true;
}

void Buffer::json_description(nlohmann::json& buf_json) {
    GenericBuffer::json_description(buf_json);
    // As above: snapshot under the lock, serialize after releasing it.
    std::vector<bool> local_is_full;
    double arrival_time;
    bool hold_enabled;
    {
        buffer_lock lock(mutex);
        local_is_full = is_full;
        arrival_time = last_arrival_time;
        hold_enabled = peek_hold_enabled;
    }
    buf_json["frames"];
    int num_full = 0;
    for (int i = 0; i < num_frames; ++i) {
        buf_json["frames"].push_back(local_is_full[i] ? 1 : 0);
        if (local_is_full[i])
            num_full++;
    }
    buf_json["num_full_frame"] = num_full;
    buf_json["frame_size"] = frame_size;
    buf_json["last_frame_arrival_time"] = arrival_time;
    // Lets /buffers consumers see which buffers keep their newest frame
    // peekable (and that one "full" frame at idle is the hold, not backlog).
    buf_json["peek_hold"] = hold_enabled;
}

std::vector<std::string> Buffer::dot_label_lines(const kotekan::GraphOptions& options) {
    std::vector<std::string> lines = GenericBuffer::dot_label_lines(options);

    lines.push_back(fmt::format(fmt("{:s} ×{:d} frames = {:s}"), kotekan::human_bytes(frame_size),
                                num_frames, kotekan::human_bytes(frame_size * (size_t)num_frames)));

    // What the data is actually doing, rather than what the config asked for.
    if (options.runtime) {
        const int full = get_num_full_frames();
        lines.push_back(fmt::format(fmt("{:d}/{:d} full ({:.1f}%)"), full, num_frames,
                                    (float)full / num_frames * 100));

        const double rate = get_arrival_rate();
        if (rate > 0.0)
            lines.push_back(fmt::format(fmt("{:.4g} frame/s · {:s}"), rate,
                                        kotekan::human_rate(rate * frame_size)));
        else
            lines.push_back(fmt::format(fmt("{:d} frames arrived"), get_frames_arrived()));
    }

    // Placement and pinning: cheap to get wrong in a config, expensive to work
    // out later from a throughput plot, so say it where the buffer is drawn.
    std::string flags = fmt::format(fmt("numa {:d}"), numa_node);
    if (use_hugepages)
        flags += " · hugepages";
    if (mlock_frames)
        flags += " · mlock";
    if (peek_hold_enabled)
        flags += " · peek hold";
    lines.push_back(flags);

    return lines;
}

kotekan::BufferState Buffer::dot_buffer_state() {
    buffer_lock lock(mutex);
    if (frames_arrived == 0)
        return kotekan::BufferState::Idle;
    // No empty frame left means the next producer to come round has to wait. A
    // one-frame buffer is excluded: sitting full is its resting state, not a
    // backlog (a mask produced once and read from then on looks like this).
    if (num_frames > 1 && get_num_full_frames() == num_frames)
        return kotekan::BufferState::Full;
    return kotekan::BufferState::Flowing;
}

void Buffer::print_buffer_status() {
    std::vector<bool> local_is_full;
    struct StageSnapshot {
        int last_frame_acquired;
        std::vector<bool> is_done;
    };
    std::vector<StageSnapshot> producer_snapshots;
    std::vector<StageSnapshot> consumer_snapshots;
    {
        buffer_lock lock(mutex);
        local_is_full = is_full;
        producer_snapshots.reserve(producers.size());
        for (const auto& p : producers)
            producer_snapshots.push_back({p.second.last_frame_acquired, p.second.is_done});
        consumer_snapshots.reserve(consumers.size());
        for (const auto& c : consumers)
            consumer_snapshots.push_back({c.second.last_frame_acquired, c.second.is_done});
    }
    // const std::string emptying_symbol = "▼";
    // const std::string full_symbol = "█";
    // const std::string filling_symbol = "▲";
    // const std::string empty_symbol = "·";
    const char emptying_symbol = 'v';
    const char full_symbol = 'X';
    const char filling_symbol = '^';
    const char empty_symbol = '.';
    std::ostringstream buf;
    buf << "[";
    for (int i = 0; i < num_frames; ++i) {
        if (local_is_full[i]) {
            bool emptying = false;
            for (const auto& c : consumer_snapshots) {
                if (c.last_frame_acquired == i && !c.is_done[i]) {
                    emptying = true;
                    break;
                }
            }
            buf << (emptying ? emptying_symbol : full_symbol);
        } else {
            bool filling = false;
            for (const auto& p : producer_snapshots) {
                if (p.last_frame_acquired == i && !p.is_done[i]) {
                    filling = true;
                    break;
                }
            }
            buf << (filling ? filling_symbol : empty_symbol);
        }
    }
    buf << "]";
    INFO_NON_OO("Buffer {:40s}, status: {:s}", buffer_name, buf.str());
}

void Buffer::print_full_status() {

    // Don't compute a lot of strings if we aren't going to output the result
    if (get_log_level() < kotekan::logLevel::DEBUG2)
        return;

    buffer_lock lock(mutex);

    [[maybe_unused]] char status_string[num_frames + 1];
    status_string[num_frames] = '\0';

    DEBUG2("--------------------- {:} ---------------------", buffer_name);

    for (int i = 0; i < num_frames; ++i) {
        if (is_full[i])
            status_string[i] = 'X';
        else
            status_string[i] = '_';
    }

    DEBUG2("{:<40} : {:}", "Full Frames (X)", std::string(status_string));

    DEBUG2("---- Producers ({:d}) ----", producers.size());
    for (auto& xit : producers) {
        auto& x = xit.second;
        for (int i = 0; i < num_frames; ++i) {
            if (is_full[i] || x.is_done[i])
                status_string[i] = '+';
            else
                status_string[i] = '_';
        }
        DEBUG2("{:<40} : {:} ({:d}, {:d})", x.name, std::string(status_string),
               x.last_frame_acquired, x.last_frame_released);
    }

    DEBUG2("---- Consumers ({:d}) ----", consumers.size());
    for (auto& xit : consumers) {
        auto& x = xit.second;
        for (int i = 0; i < num_frames; ++i) {
            if (!is_full[i] || x.is_done[i])
                status_string[i] = '=';
            else
                status_string[i] = '_';
        }
        DEBUG2("{:<40} : {:} ({:d}, {:d})", x.name, std::string(status_string),
               x.last_frame_acquired, x.last_frame_released);
    }
}

void Buffer::mark_frame_full(const std::string& producer_name, const int ID) {
    assert(ID >= 0);
    assert(ID < num_frames);

    DEBUG2("mark_frame_full({:s}[{:d}])", producer_name, ID);

    bool set_full = false;
    bool set_empty = false;
    bool release_empty = false;
    {
        buffer_lock lock(mutex);

        private_mark_producer_done(producer_name, ID);
        if (private_producers_done(ID)) {
            private_reset_producers(ID);
            is_full[ID] = true;
            last_frame_filled = ID;
            const double now = e_time();
            if (frames_arrived > 0 && now > last_arrival_time) {
                // Weighted towards recent arrivals, so the reported rate follows
                // a pipeline that speeds up or stalls instead of averaging over
                // however long kotekan has been running.
                const double period = now - last_arrival_time;
                mean_arrival_period =
                    mean_arrival_period == 0.0 ? period : 0.9 * mean_arrival_period + 0.1 * period;
            }
            frames_arrived++;
            last_arrival_time = now;
            set_full = true;

            // peek_hold: a newer frame is now full, so run the previously
            // held frame's deferred empty transition. last_frame_filled
            // has moved on, so private_mark_frame_empty() won't re-defer.
            if (hold_deferred_id >= 0 && hold_deferred_id != ID) {
                const int held = hold_deferred_id;
                hold_deferred_id = -1;
                release_empty = private_mark_frame_empty(held);
            }

            // If there are no consumers registered then we can just mark the buffer empty
            if (private_consumers_done(ID)) {
                if (peek_hold_enabled) {
                    // peek_hold: keep the frame full until the next fill
                    // instead of dropping it on the floor.
                    hold_deferred_id = ID;
                } else {
                    DEBUG("No consumers are registered on {:s} dropping data in frame {:d}...",
                          buffer_name, ID);
                    set_empty = private_finish_frame_empty(ID);
                }
            }
        }
    }

    // Signal consumer
    if (set_full)
        full_cond.notify_all();

    // Signal any producer waiting to refill the frame just released from
    // its peek_hold (with multiple producers, one can already be asleep in
    // wait_for_empty_frame on it).
    if (release_empty)
        empty_cond.notify_all();

    // Signal a producer sleeping on the dropped frame from a previous lap
    // (reachable with more than one producer and no consumers).
    if (set_empty)
        empty_cond.notify_all();
}

// function passed to pthreads
void* private_zero_frames(void* args) {
    int ID = ((struct zero_frames_thread_args*)(args))->ID;
    Buffer* buf = ((struct zero_frames_thread_args*)(args))->buf;
    free(args);
    buf->_impl_zero_frame(ID);
    return nullptr;
}

void Buffer::_impl_zero_frame(const int ID) {
    assert(ID >= 0);
    assert(ID < num_frames);

    // This zeros everything, but for VDIF we just need to header zeroed.
    int div_256 = 256 * (frame_size / 256);
    nt_memset((void*)frames[ID], 0x00, div_256);
    memset((void*)&frames[ID][div_256], 0x00, frame_size - div_256);

    // HACK: Just zero the first two words of the VDIF header
    // for (int i = 0; i < frame_size/1056; ++i) {
    //    *((uint64_t*)&frames[ID][i*1056]) = 0;
    //}
    bool emptied;
    {
        buffer_lock lock(mutex);
        emptied = private_finish_frame_empty(ID);
    }
    if (emptied)
        empty_cond.notify_all();

    int ret = 0;
    pthread_exit(&ret);
}

void Buffer::zero_frames() {
    buffer_lock lock(mutex);
    _zero_frames = true;
}

void Buffer::mark_frame_empty(const std::string& consumer_name, const int ID) {
    assert(ID >= 0);
    assert(ID < num_frames);
    bool broadcast = false;

    DEBUG2("mark_frame_empty({:s}[{:d}])", consumer_name, ID);

    // If we've been asked to zero the buffer do it here.
    // This needs to happen out side of the critical section
    // so that we don't block for a long time here.
    {
        buffer_lock lock(mutex);
        consumers.at(consumer_name).is_done[ID] = true;
        consumers.at(consumer_name).last_frame_released = ID;
        if (private_consumers_done(ID)) {
            broadcast = private_mark_frame_empty(ID);
        }
    }

    // Signal producer
    if (broadcast)
        empty_cond.notify_all();
}

bool Buffer::private_mark_frame_empty(const int ID) {
    // peek_hold: never empty the newest full frame -- defer its transition
    // until a newer frame is marked full, so it stays available (data and
    // metadata) to peek_newest_full_frame(). Covers every route here: the
    // last-consumer path and consumer unregistration.
    if (peek_hold_enabled && ID == last_frame_filled) {
        hold_deferred_id = ID;
        return false;
    }

    if (_zero_frames) {
        // The zeroing thread finishes the transition when it is done. A peek
        // reading the frame meanwhile sees the memset in progress, which is
        // the documented best-effort behaviour.
        pthread_t zero_t;
        struct zero_frames_thread_args* zero_args =
            (struct zero_frames_thread_args*)malloc(sizeof(struct zero_frames_thread_args));
        zero_args->ID = ID;
        zero_args->buf = this;

        // TODO This should be changed to use a thread poll instead of making new threads each time
        CHECK_ERROR_F(pthread_create(&zero_t, nullptr, &private_zero_frames, (void*)zero_args));
        CHECK_ERROR_F(pthread_setaffinity_np(zero_t, sizeof(cpu_set_t), &_cpu_set_zero));
        CHECK_ERROR_F(pthread_detach(zero_t));
        return false;
    }

    return private_finish_frame_empty(ID);
}

bool Buffer::private_finish_frame_empty(const int ID) {
    // A peek is copying this frame with the buffer unlocked. Leaving it full
    // is what keeps a producer out of it, so run the transition when the last
    // peek on it finishes instead: the unpin calls back in here.
    if (peek_in_progress[ID] > 0) {
        peek_deferred_empty[ID] = true;
        return false;
    }

    assert(!peek_deferred_empty[ID]);
    is_full[ID] = false;
    private_reset_consumers(ID);
    if (metadata[ID]) {
        metadata[ID].reset();
    }
    return true;
}

uint8_t* Buffer::wait_for_empty_frame(const std::string& producer_name, const int ID) {
    assert(ID >= 0);
    assert(ID < num_frames);

    StageInfo* pro;

    std::unique_lock<std::recursive_mutex> lock(mutex);

    if (!producers.count(producer_name)) {
        ERROR("wait_for_empty_frame: Producer \"{:s}\" not found", producer_name);
    }
    pro = &producers.at(producer_name);
    // If the buffer isn't full, i.e. is_full[ID] == 0, then we never sleep on the cond var.
    // The second condition stops us from using a buffer we've already filled,
    // and forces a wait until that buffer has been marked as empty.
    DEBUG2("wait_for_empty_frame({:s}[{:d}]): waiting...", producer_name, ID);
    print_full_status();
    empty_cond.wait(lock, [&]() { return (!is_full[ID] && !pro->is_done[ID]) || shutdown_signal; });
    DEBUG2("wait_for_empty_frame({:s}[{:d}]): waiting done.", producer_name, ID);
    assert((!is_full[ID] && !pro->is_done[ID]) || shutdown_signal);
    assert(!((is_full[ID] || pro->is_done[ID]) && !shutdown_signal));

    if (shutdown_signal)
        return nullptr;
    pro->last_frame_acquired = ID;
    return frames[ID];
}

void Buffer::unregister_consumer(const std::string& name, bool leave_last) {
    int broadcast = 0;
    {
        buffer_lock lock(mutex);

        // Optional: do not unregister if this is the last consumer.
        if (leave_last && consumers.size() == 1) {
            DEBUG("Not unregistering consumer {:s} for buffer {:s}, it is the last consumer.", name,
                  buffer_name);
            return;
        }

        DEBUG("Unregistering consumer {:s} for buffer {:s}", name, buffer_name);
        size_t nrem = consumers.erase(name);
        if (nrem == 0) {
            ERROR("The consumer {:s} hasn't been registered, cannot unregister!", name);
            return;
        }
        consumers_epoch++;
        // Check if removing this consumer would cause any of the frames
        // which are currently full to become empty.
        for (int id = 0; id < num_frames; ++id)
            if (private_consumers_done(id))
                broadcast |= private_mark_frame_empty(id);
    }
    // Signal producers if we found something could be empty after
    // removal of this consumer.
    if (broadcast)
        empty_cond.notify_all();
    // Wake any wait_for_full_frame() this consumer is blocked in, so that it
    // observes its own removal instead of waiting on an erased map entry.
    full_cond.notify_all();
}

uint8_t* Buffer::swap_external_frame(int frame_id, uint8_t* external_frame) {

    // A dma-heap frame is tied to its file descriptor (devices address it by the fd), so its
    // memory cannot change hands.
    if (!dmabuf_fds.empty())
        FATAL_ERROR("Buffer {:s}: frames allocated from dma_heap {:s} cannot be swapped",
                    buffer_name, dma_heap);

    buffer_lock lock(mutex);

    // Check that we don't have more than one producer.
    assert(producers.size() == 1);

    // The frame handed back here is freed by whoever takes it, so it must not
    // be one a peek is reading. Callers reach this with a frame they hold as a
    // producer, and wait_for_empty_frame() cannot hand one over while a peek
    // keeps it full, so no peek can be on it.
    assert(peek_in_progress[frame_id] == 0);

    uint8_t* temp_frame = frames[frame_id];
    frames[frame_id] = external_frame;

    return temp_frame;
}

void Buffer::swap_frames(int from_frame_id, Buffer* to_buf, int to_frame_id) {
    if (!dmabuf_fds.empty())
        FATAL_ERROR("Buffer {:s}: frames allocated from dma_heap {:s} cannot be swapped",
                    buffer_name, dma_heap);

    assert(this != to_buf);
    assert(to_buf != nullptr);
    assert(from_frame_id >= 0);
    assert(from_frame_id < num_frames);
    assert(to_frame_id >= 0);
    assert(to_frame_id < to_buf->num_frames);
    assert(aligned_frame_size == to_buf->aligned_frame_size);

    buffer_lock lock(mutex);

    int num_consumers = get_num_consumers();
    assert(num_consumers == 1);
    (void)num_consumers;
    int num_producers = to_buf->get_num_producers();
    assert(num_producers == 1);
    (void)num_producers;

    // Swap the frame in -- the "to_buf" will lock its own mutex
    uint8_t* temp_frame = to_buf->swap_external_frame(to_frame_id, frames[from_frame_id]);
    frames[from_frame_id] = temp_frame;
}

void Buffer::safe_swap_frame(int src_frame_id, Buffer* dest_buf, int dest_frame_id) {
    assert(this != dest_buf);
    assert(dest_buf != nullptr);
    assert(src_frame_id >= 0);
    assert(src_frame_id < num_frames);
    assert(dest_frame_id >= 0);
    assert(dest_frame_id < dest_buf->num_frames);

    // Buffer sizes must match exactly
    if (frame_size != dest_buf->frame_size) {
        FATAL_ERROR("Buffer sizes must match for direct copy ({:s}.frame_size != {:s}.frame_size)",
                    buffer_name, dest_buf->buffer_name);
    }
    if (dest_buf->get_num_producers() > 1) {
        FATAL_ERROR("Cannot swap/copy frames into dest buffer {:s} with more than one producer",
                    dest_buf->buffer_name);
    }

    // Read under the buffer lock, but not held across the transfer below: both
    // frames are reserved by this stage (see private_copy_frame), and the
    // consumer list only shrinks while the pipeline runs, so a count that goes
    // stale here costs a copy rather than a swap.
    int num_consumers = get_num_consumers();

    // Copy or transfer the data part.
    if (num_consumers == 1) {
        // Swap the frames
        swap_frames(src_frame_id, dest_buf, dest_frame_id);
    } else if (num_consumers > 1) {
        // Copy the frame data over, leaving the source intact.
        // the dest will lock its mutex in this call
        dest_buf->private_copy_frame(dest_frame_id, this, src_frame_id);
    }
}

void Buffer::private_copy_frame(int dest_frame_id, Buffer* src, int src_frame_id) {
    uint8_t* dest_frame;
    uint8_t* src_frame;
    {
        buffer_lock lock(mutex);
        dest_frame = frames[dest_frame_id];
    }
    {
        buffer_lock lock(src->mutex);
        src_frame = src->frames[src_frame_id];
    }

    // The copy runs with both buffers unlocked: this stage is the destination's
    // only producer (checked in safe_swap_frame) and holds the source frame as a
    // consumer, so neither frame can move until it marks them. Holding the locks
    // would stall both buffers for the largest copy in the pipeline.
    memcpy(dest_frame, src_frame, src->frame_size);
}

bool is_frame_buffer(GenericBuffer* buf) {
    // See also bufferFactory::new_buffer()
    return (buf->buffer_type == "standard") || (buf->buffer_type == "vis")
           || (buf->buffer_type == "hfb") || (buf->buffer_type == "N2")
           || (buf->buffer_type == "ndarray");
}

uint8_t* buffer_malloc(size_t len, int numa_node, bool use_hugepages, bool mlock_frames,
                       bool zero_new_frames, uint8_t zero_value) {

    uint8_t* frame = nullptr;

    if (use_hugepages) {
#ifndef MAC_OSX
        void* mapped_frame = mmap(nullptr, len, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
        if (mapped_frame == MAP_FAILED) {
            ERROR_F("Error mapping huge pages, check available huge pages: %s (%d)",
                    strerror(errno), errno);
            return nullptr;
        }
        // Strictly bind the memory to the required NUMA domain
#ifdef WITH_NUMA
        struct bitmask* node_mask = numa_allocate_nodemask();
        numa_bitmask_setbit(node_mask, numa_node);
        if (mbind(mapped_frame, len, MPOL_BIND, node_mask ? node_mask->maskp : NULL,
                  node_mask ? node_mask->size + 1 : 0, MPOL_MF_STRICT)
            < 0) {
            ERROR_F("Failed to bind huge page frames to requested NUMA node: %s (%d)",
                    strerror(errno), errno);
            return nullptr;
        }
        numa_bitmask_free(node_mask);
#endif
        frame = (uint8_t*)mapped_frame;
#else
        ERROR_F("Huge pages not supported in Mac OSX.");
        return nullptr;
#endif
    } else {
#ifdef WITH_NUMA
        frame = (uint8_t*)numa_alloc_onnode(len, numa_node);
        CHECK_MEM_F(frame);
#else
        (void)numa_node;
        // Create a page aligned block of memory for the buffer
        int err = posix_memalign((void**)&(frame), PAGESIZE_MEM, len);
        if (err != 0) {
            ERROR_F("Error creating aligned memory: %d", err);
            return nullptr;
        }
        CHECK_MEM_F(frame);
#endif
    }

#ifndef WITH_NO_MEMLOCK
    if (mlock_frames) {
        // Ask that all pages be kept in memory
        if (mlock((void*)frame, len) != 0) {
            ERROR_F("Error locking memory: %d - check ulimit -a to check memlock limits", errno);
            buffer_free(frame, len, use_hugepages);
            return nullptr;
        }
    }
#else
    (void)mlock_frames;
#endif
    // Zero the new frame
    if (zero_new_frames)
        memset(frame, zero_value, len);

    return frame;
}

void buffer_free(uint8_t* frame_pointer, size_t size, bool use_hugepages) {
    if (use_hugepages) {
        munmap(frame_pointer, size);
    } else {
#ifdef WITH_NUMA
        numa_free(frame_pointer, size);
#else
        (void)size;
        free(frame_pointer);
#endif
    }
}
