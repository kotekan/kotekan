#include "bufferRecv.hpp"

#include "Config.hpp"            // for Config
#include "NDArray.hpp"           // for GenericNDArray, Config
#include "PipelineGraph.hpp"     // for PipelineGraph, GraphNode
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "Symbol.hpp"            // for Symbol
#include "buffer.hpp"            // for Buffer, buffer_free, buffer_malloc
#include "bufferContainer.hpp"   // for bufferContainer
#include "chordMetadata.hpp"     // for chordMetadata
#include "configTracker.hpp"     // for ConfigTracker
#include "metadata.hpp"          // for metadataObject, metadataPool
#include "prometheusMetrics.hpp" // for Gauge, Metrics, Counter, MetricFamily
#include "restServer.hpp"        // for restServer, PORT_REST_SERVER, connectionInstance
#include "util.h"                // for string_tail
#include "visUtil.hpp"           // for current_time, regex_split

#include "fmt.hpp" // for compile_string_to_view, format, format_string, fmt

#include <algorithm>       // for find
#include <arpa/inet.h>     // for htons, inet_ntop, ntohs
#include <assert.h>        // for assert
#include <cstring>         // for strerror
#include <errno.h>         // for errno
#include <event2/thread.h> // for evthread_use_pthreads
#include <functional>      // for bind, ref, function, placeholders
#include <memory>          // for shared_ptr, __shared_ptr_access, dynamic_pointer_cast
#include <netinet/in.h>    // for sockaddr_in, in_addr, IPPROTO_TCP
#include <netinet/tcp.h>   // for TCP_KEEPCNT, TCP_KEEPIDLE, TCP_KEEPINTVL
#include <pthread.h>       // for pthread_setaffinity_np, pthread_setname_np
#include <queue>           // for queue
#include <sched.h>         // for cpu_set_t, CPU_SET, CPU_ZERO
#include <stddef.h>        // for ptrdiff_t
#include <stdexcept>       // for runtime_error
#include <stdlib.h>        // for free, malloc
#include <string>          // for basic_string, allocator, string, operator<, char_traits
#include <sys/socket.h>    // for setsockopt, AF_INET, SOL_SOCKET, accept, bind, listen
#include <utility>         // for pair

using namespace std::placeholders;
using std::mutex;
using std::queue;
using std::thread;
using std::vector;

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::ConfigTracker;
using kotekan::connectionInstance;
using kotekan::restServer;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(bufferRecv);

bufferRecv::bufferRecv(Config& config, const std::string& unique_name,
                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&bufferRecv::main_thread, this)),
    dropped_frame_counter(
        Metrics::instance().add_counter("kotekan_buffer_recv_dropped_frame_total", unique_name)),
    transfer_time_seconds(Metrics::instance().add_gauge("kotekan_buffer_recv_transfer_time_seconds",
                                                        unique_name, {"source"})) {

    // Default to the tracker's enabled state (set at startup, before stages).
    // A stage may opt out, but cannot opt in when the tracker is off, so the
    // configured value is ANDed with the tracker state.
    const bool ct_enabled = ConfigTracker::instance().is_enabled();
    use_config_tracker =
        config.get_default<bool>(unique_name, "use_config_tracker", ct_enabled) && ct_enabled;
    use_frame_desc = config.get_default<bool>(unique_name, "use_frame_desc", false);
    // Off by default: a frame size that disagrees with the buffer is a misconfigured sender, and
    // closing the connection makes that visible. Producers whose payload records its own length
    // can opt in, so senders of different sizes share one listener sized for the largest.
    allow_short_frames = config.get_default<bool>(unique_name, "allow_short_frames", false);

    listen_port = config.get_default<uint32_t>(unique_name, "listen_port", 11024);
    num_threads = config.get_default<uint32_t>(unique_name, "num_threads", 1);
    connection_timeout = config.get_default<int>(unique_name, "connection_timeout", 60);
    drop_frames = config.get_default<bool>(unique_name, "drop_frames", true);

    // Which REST port to reach a sender on for config-tracker fetches. The
    // local configTracker does not have this information, so we need to know the
    // port the instances were launched with (--bind-address). The REST server
    // reports 0 before it is started, so fall back to the compile-time port
    // rather than failing.
    const uint16_t local_rest_port = restServer::instance().port();
    const int upstream_rest_port_int =
        config.get_default<int>(unique_name, "upstream_rest_port",
                                local_rest_port != 0 ? local_rest_port : PORT_REST_SERVER);
    if (upstream_rest_port_int <= 0 || upstream_rest_port_int > 65535) {
        FATAL_ERROR("Invalid upstream_rest_port: {:d}", upstream_rest_port_int);
    }
    default_upstream_rest_port = static_cast<uint16_t>(upstream_rest_port_int);

    // Optional per-connection upstream REST port overrides for a given host (list of "host:port"
    // strings)
    if (config.exists(unique_name, "upstream_rest_endpoints")) {
        auto entries = config.get<std::vector<std::string>>(unique_name, "upstream_rest_endpoints");
        for (const auto& ep : entries) {
            auto parts = regex_split(ep, ":");
            if (parts.size() != 2) {
                FATAL_ERROR("Invalid upstream_rest_endpoints entry: {:s} (expected host:port)", ep);
            }
            uint16_t port = 0;
            int p = std::stoi(parts[1]);
            if (p < 0 || p > 65535) {
                FATAL_ERROR("Invalid port in upstream_rest_endpoints entry: {:s}", ep);
            }
            port = static_cast<uint16_t>(p);
            upstream_rest_port_overrides[parts[0]] = port;
        }
    }

    use_slots = config.exists(unique_name, "bufs");
    const bool has_buf = config.get_default<std::string>(unique_name, "buf", "") != "";
    if (use_slots == has_buf)
        FATAL_ERROR("Exactly one of buf and bufs must be given");
    out_bufs = use_slots ? get_buffer_array("bufs") : std::vector<Buffer*>{get_buffer("buf")};
    if (out_bufs.empty())
        FATAL_ERROR("bufs must list at least one buffer");
    slot_in_use.assign(out_bufs.size(), false);
    current_frame_id.assign(out_bufs.size(), 0);

    for (Buffer* buf : out_bufs) {
        buf->register_producer(unique_name);

        // A frame descriptor, declared in config or received with use_frame_desc, and the shape
        // in chordMetadata all describe a full frame, so they would mislabel or refuse a short
        // one.
        if (allow_short_frames
            && (use_frame_desc || buf->get_frame_desc() || metadata_is_chord(buf, 0)))
            FATAL_ERROR("allow_short_frames cannot be used with use_frame_desc, chordMetadata, or "
                        "a buffer with a frame descriptor");
    }
}

bufferRecv::~bufferRecv() {}

void bufferRecv::read_callback(evutil_socket_t fd, short what, void* arg) {

    // Unused parameters required by libevent, suppress warnings.
    (void)fd;
    (void)what;

    // Add job to work queue.
    connInstance* instance = (connInstance*)arg;
    std::lock_guard<mutex> lock(instance->buffer_recv->work_queue_lock);
    std::deque<connInstance*>::iterator it =
        std::find(instance->buffer_recv->work_queue.begin(),
                  instance->buffer_recv->work_queue.end(), instance);
    if (it == instance->buffer_recv->work_queue.end()) {
        instance->increment_ref_count();
        instance->buffer_recv->work_queue.push_back(instance);
        instance->buffer_recv->work_cv.notify_all();
    }
}

void bufferRecv::worker_thread() {
    connInstance* instance;
    DEBUG2("Starting worker thread");
    // Two stop flags, and both matter: `stop_thread` is the pipeline shutting
    // down, `worker_stop_thread` is this pool being torn down on its own (a
    // failed main_thread setup), which happens while the stage is still
    // nominally running.
    while (!stop_thread && !worker_stop_thread) {
        {
            std::unique_lock<mutex> lock(work_queue_lock);
            work_cv.wait(
                lock, [&] { return (!work_queue.empty() || stop_thread || worker_stop_thread); });
            if (stop_thread || worker_stop_thread)
                return;
            instance = work_queue.front();
            work_queue.pop_front();
        }
        DEBUG2("Starting worker thread job, queue depth: {:d}", work_queue.size());
        try {
            instance->internal_read_callback();
        } catch (const FatalError& e) {
            // FATAL_ERROR already called exit_kotekan; end this worker and let
            // the shutdown it started proceed (same handling as Stage::start).
            ERROR("bufferRecv worker thread caught FatalError: {:s}; shutting down.", e.what());
            return;
        }
    }
}

bool bufferRecv::get_worker_stop_thread() {
    return worker_stop_thread;
}

void bufferRecv::accept_connection(int listener, short event, void* arg) {
    struct acceptArgs* accept_args = (struct acceptArgs*)arg;
    accept_args->buffer_recv->internal_accept_connection(listener, event, arg);
}

void bufferRecv::increment_droped_frame_count() {
    std::lock_guard<mutex> lock(dropped_frame_count_mutex);
    dropped_frame_counter.inc();
}

void bufferRecv::set_transfer_time_seconds(const std::string& source_label, const double elapsed) {
    std::lock_guard<mutex> lock(transfer_time_seconds_mutex);
    transfer_time_seconds.labels({source_label}).set(elapsed);
}

int bufferRecv::acquire_slot(const std::string& client_ip, int port) {
    std::lock_guard<mutex> lock(slot_lock);
    for (size_t k = 0; k < slot_in_use.size(); k++) {
        if (!slot_in_use[k]) {
            slot_in_use[k] = true;
            INFO("slot {:d} <- {:s}:{:d}", k, client_ip, port);
            return (int)k;
        }
    }
    return -1;
}

void bufferRecv::release_slot(size_t slot, const std::string& client_ip, int port) {
    std::lock_guard<mutex> lock(slot_lock);
    slot_in_use[slot] = false;
    INFO("slot {:d} released by {:s}:{:d}", slot, client_ip, port);
}

void bufferRecv::internal_accept_connection(evutil_socket_t listener, short event, void* arg) {

    // Unused parameters required by libevent, suppress warnings.
    (void)listener;
    (void)event;

    DEBUG("Accept connection");
    struct acceptArgs* accept_args = (struct acceptArgs*)arg;
    struct event_base* base = accept_args->base;
    struct sockaddr_storage ss;
    socklen_t slen = sizeof(ss);
    int fd = accept(listener, (struct sockaddr*)&ss, &slen);
    if (fd < 0) {
        ERROR("Failed to accept connection, error {:d} ({:s}).", errno, std::strerror(errno));
        return;
    }

    struct timeval read_timeout = {connection_timeout, 0};

    if (evutil_make_socket_nonblocking(fd) < 0) {
        ERROR("Could not make socket nonblocking");
        close(fd);
        return;
    }

    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (char*)&read_timeout, sizeof(read_timeout)) < 0) {
        ERROR("Could not set socket read timeout");
        close(fd);
        return;
    }

    // Get the client IP and port
    struct sockaddr_in* s = (struct sockaddr_in*)&ss;
    int port = ntohs(s->sin_port);
    char ip_str[256];
    inet_ntop(AF_INET, &s->sin_addr, ip_str, sizeof(ip_str));

    INFO("New connection from client: {:s}:{:d}", ip_str, port);

    size_t buf_index = 0;
    if (use_slots) {
        // Without keepalive, a sender that vanishes without closing its connection (a host
        // crash or a cut link) would hold its slot for good, since this side never writes.
        int keepalive = 1;
        int keepidle = connection_timeout;
        int keepintvl = 5;
        int keepcnt = 3;
        if (setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &keepalive, sizeof(keepalive)) < 0
            || setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &keepidle, sizeof(keepidle)) < 0
            || setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &keepintvl, sizeof(keepintvl)) < 0
            || setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &keepcnt, sizeof(keepcnt)) < 0) {
            ERROR("Could not set TCP keepalive on the connection from {:s}:{:d}", ip_str, port);
            close(fd);
            return;
        }

        const int slot = acquire_slot(ip_str, port);
        if (slot < 0) {
            // A refused sender reconnects at once, so log at most one refusal a minute.
            refused_unlogged++;
            const double now = current_time();
            if (now - refused_logged_at >= 60.0) {
                ERROR("Refusing connection from {:s}:{:d}: all {:d} slots are in use ({:d} "
                      "refused since the last report)",
                      ip_str, port, out_bufs.size(), refused_unlogged);
                refused_logged_at = now;
                refused_unlogged = 0;
            }
            close(fd);
            return;
        }
        buf_index = (size_t)slot;
    }

    // New connection instance
    // Resolve per-connection upstream REST port (override by client IP if configured)
    uint16_t conn_upstream_rest_port = default_upstream_rest_port;
    auto it_override = upstream_rest_port_overrides.find(std::string(ip_str));
    if (it_override != upstream_rest_port_overrides.end()) {
        conn_upstream_rest_port = it_override->second;
        DEBUG("Using per-connection upstream REST port {} for client {}", conn_upstream_rest_port,
              ip_str);
    }

    connInstance* instance =
        new connInstance(accept_args->unique_name, out_bufs[buf_index], buf_index,
                         accept_args->buffer_recv, ip_str, port, read_timeout, use_config_tracker,
                         use_frame_desc, allow_short_frames, conn_upstream_rest_port);

    // Setup logging for the instance object.
    instance->set_log_prefix(accept_args->unique_name + "/instance");
    instance->set_log_level(accept_args->log_level);

    struct event* event_read =
        event_new(base, fd, EV_READ | EV_TIMEOUT, &bufferRecv::read_callback, (void*)instance);

    instance->event_read = event_read;
    instance->fd = fd;

    {
        std::lock_guard<mutex> lock(instance_list_lock);
        instance_list.push_back(instance);
    }

    event_add(instance->event_read, &read_timeout);
}

void bufferRecv::timer(evutil_socket_t fd, short event, void* arg) {

    // Unused parameters required by libevent, suppress warnings.
    (void)fd;
    (void)event;

    bufferRecv* buff_recv = (bufferRecv*)arg;
    if (buff_recv->stop_thread) {
        event_base_loopbreak(buff_recv->base);
    }
}

void bufferRecv::main_thread() {

    evutil_socket_t listener;
    struct sockaddr_in server_addr;
    struct event* listener_event;

    DEBUG("libevent version: {:s}", event_get_version());

    if (evthread_use_pthreads()) {
        ERROR("Cannot use pthreads with libevent!");
        return;
    }

    // Create the base event, and exclude using `select` as a backend API
    event_config* ev_config = event_config_new();
    if (!ev_config) {
        FATAL_ERROR("Failed to create config for libevent");
        return;
    }
    int err = event_config_avoid_method(ev_config, "select");
    if (err) {
        FATAL_ERROR("Failed to exclude select from the libevent options");
        return;
    }
    base = event_base_new_with_config(ev_config);
    event_config_free(ev_config);
    if (!base) {
        FATAL_ERROR("Failed to create libevent base");
        return;
    }

    server_addr.sin_family = AF_INET;
    // Bind to every address (might want to change this later)
    server_addr.sin_addr.s_addr = 0;
    server_addr.sin_port = htons(listen_port);

    listener = socket(AF_INET, SOCK_STREAM, 0);
    evutil_make_socket_nonblocking(listener);

    // Bind even when connections from a previous run are still in TIME_WAIT;
    // otherwise a restart within that window fails with EADDRINUSE on a port
    // nothing is listening on. SO_REUSEADDR on a listener only permits rebinding
    // over TIME_WAIT -- two live listeners sharing a port would need SO_REUSEPORT.
    {
        int reuse = 1;
        if (setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(int)) < 0) {
            ERROR("Could not set SO_REUSEADDR on socket");
            close(listener);
            return;
        }
    }

    if (bind(listener, (struct sockaddr*)&server_addr, sizeof(server_addr)) < 0) {
        const int bind_errno = errno;
        close(listener);
        FATAL_ERROR("Failed to bind to socket 0.0.0.0:{:d}, error: {:d} ({:s})", listen_port,
                    bind_errno, strerror(bind_errno));
        return;
    }

    if (listen(listener, 256) < 0) {
        const int listen_errno = errno;
        close(listener);
        FATAL_ERROR("Failed to open listener {:d} ({:s})", listen_errno, strerror(listen_errno));
        return;
    }

    struct acceptArgs args;
    args.base = base;
    args.buffer_recv = this;
    args.unique_name = unique_name;
    args.log_level = config.get_default<std::string>(
        unique_name, "instance_log_level", config.get<std::string>(unique_name, "log_level"));

    // Note that if the performance still isn't good enough, we could have more than
    // one base object and base loop threads.  In theory there shouldn't be much happening
    // in the base loop thread, but this needs to be tested more.
    listener_event = event_new(base, listener, EV_READ | EV_PERSIST, bufferRecv::accept_connection,
                               (void*)&args);
    event_add(listener_event, nullptr);

    // Create a timer to check for the exit condition
    struct event* timer_event;
    timer_event = event_new(base, -1, EV_PERSIST, &bufferRecv::timer, this);
    struct timeval interval;
    interval.tv_sec = 0;
    interval.tv_usec = 100000;
    event_add(timer_event, &interval);

    // Create the worker threads last, once nothing between here and the loop
    // can throw, leaving the workers stuck waiting. Nothing reaches the workers
    // until the loop runs anyway.
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (auto& i : config.get<std::vector<int>>(unique_name, "cpu_affinity"))
        CPU_SET(i, &cpuset);

    for (uint32_t i = 0; i < num_threads; ++i) {
        thread_pool.push_back(thread(&bufferRecv::worker_thread, std::ref(*this)));
        pthread_setaffinity_np(thread_pool.back().native_handle(), sizeof(cpu_set_t), &cpuset);
#ifndef MAC_OSX
        std::string short_name =
            string_tail(fmt::format(fmt("{:s}/worker_thread/{:d}"), unique_name, i), 15);
        pthread_setname_np(thread_pool.back().native_handle(), short_name.c_str());
#endif
    }

    // The libevent main loop.
    event_base_dispatch(base);

    // Join all the worker threads before touching the connection instances they
    // read from. Setting the flag under the queue lock keeps a worker on its
    // way into work_cv.wait() from missing the notify.
    {
        std::lock_guard<mutex> lock(work_queue_lock);
        worker_stop_thread = true;
    }
    work_cv.notify_all();
    for (thread& t : thread_pool) {
        if (t.joinable()) {
            t.join();
        }
    }

    // Delete connection instances still open; they are otherwise only
    // deleted on connection close or errors.
    while (true) {
        connInstance* instance;
        {
            std::lock_guard<mutex> lock(instance_list_lock);
            if (instance_list.empty())
                break;
            instance = instance_list.front();
        }
        // The destructor removes the instance from instance_list.
        delete instance;
    }

    event_free(listener_event);
    event_free(timer_event);
    event_base_free(base);
    close(listener);
}

int bufferRecv::get_next_frame(size_t buf_index) {
    std::lock_guard<std::mutex> lock(next_frame_lock);
    Buffer* buf = out_bufs[buf_index];
    int& frame_id = current_frame_id[buf_index];

    // If the frame is full for some reason (items not being consumed fast enough)
    // Then return -1;
    if (drop_frames && buf->is_frame_empty(frame_id) == 0) {
        return -1;
    }

    int last_frame_id = frame_id;
    frame_id = (frame_id + 1) % buf->num_frames;

    return last_frame_id;
}

void bufferRecv::add_graph_details(kotekan::PipelineGraph& graph) const {
    // Node id is derived from the stage, not from the port, so that two stages
    // listening on the same port number stay distinct nodes.
    const std::string source_id = fmt::format("{:s}/source", get_unique_name());
    graph.add_node(source_id)
        .add_line(fmt::format(fmt("port {:d}"), listen_port))
        .set_category(kotekan::GraphCategory::Endpoint);
    graph.add_edge(source_id, get_unique_name());
}

connInstance::connInstance(const std::string& producer_name, Buffer* buf, size_t buf_index,
                           bufferRecv* buffer_recv, const std::string& client_ip, int port,
                           struct timeval read_timeout, bool use_config_tracker,
                           bool use_frame_desc, bool allow_short_frames,
                           uint16_t upstream_rest_port) :
    producer_name(producer_name), buf(buf), buf_index(buf_index), buffer_recv(buffer_recv),
    client_ip(client_ip), port(port), read_timeout(read_timeout),
    use_config_tracker(use_config_tracker), use_frame_desc(use_frame_desc),
    allow_short_frames(allow_short_frames), upstream_rest_port(upstream_rest_port) {

    frame_space = buffer_malloc(buf->aligned_frame_size, buf->numa_node, buf->use_hugepages,
                                buf->mlock_frames, false);
    CHECK_MEM(frame_space);

    auto meta = buf->metadata_pool->request_metadata_object();
    expected_metadata_size = meta->get_serialized_size();
    metadata_space = (uint8_t*)malloc(expected_metadata_size);
    CHECK_MEM(metadata_space);
}

connInstance::~connInstance() {
    DEBUG("Closing FD");
    {
        std::lock_guard<std::mutex> lock(buffer_recv->instance_list_lock);
        auto it =
            std::find(buffer_recv->instance_list.begin(), buffer_recv->instance_list.end(), this);
        if (it != buffer_recv->instance_list.end()) {
            buffer_recv->instance_list.erase(it);
        }
    }
    close(fd);
    event_free(event_read);
    buffer_free(frame_space, buf->aligned_frame_size, buf->use_hugepages);
    free(metadata_space);
    if (buffer_recv->use_slots)
        buffer_recv->release_slot(buf_index, client_ip, port);
}

void connInstance::increment_ref_count() {
    std::lock_guard<std::mutex> lock(reference_count_lock);
    reference_count++;
}

void connInstance::decrement_ref_count() {
    std::lock_guard<std::mutex> lock(reference_count_lock);
    reference_count--;
    DEBUG2("decrement reference_count {:d}, {:d}", reference_count, close_flag);
    if (reference_count == 0 && close_flag) {
        event_del(event_read);
        delete this;
    }
}

void connInstance::close_instance() {
    std::lock_guard<std::mutex> lock(reference_count_lock);
    event_del(event_read);
    close_flag = true;
    DEBUG2("close reference_count {:d}", reference_count);
    if (reference_count == 0) {
        delete this;
    }
}

void connInstance::internal_read_callback() {
    DEBUG2("Read Callback");

    // Locking the instance should be equivalent to locking the bufferevent
    // since the callback which includes a given bev has a unique instance
    // attached to it.
    std::lock_guard<std::mutex> lock(instance_lock);

    // Don't process anything if the instance (and the connection attached to it) has been closed.
    if (close_flag) {
        decrement_ref_count();
        return;
    }

    ssize_t n = 0;

    DEBUG2("Read Callback");
    while (!buffer_recv->get_worker_stop_thread()) {
        switch (state) {
            case connState::header: {
                start_time = current_time();

                if (use_config_tracker)
                    DEBUG2("Using config tracker header");
                else
                    DEBUG2("Using no config tracker header");

                size_t bytes_to_read = use_config_tracker
                                           ? sizeof(bufferFrameHeader)
                                           : sizeof(bufferFrameHeaderNoConfigTracker);

                n = read(fd, (void*)(((int8_t*)&buf_frame_header) + bytes_read),
                         bytes_to_read - bytes_read);
                if (n <= 0) {
                    handle_error("reading header", errno, n);
                    return;
                }
                bytes_read += n;
                DEBUG2("Header read bytes: {:d}, bytes_read {:d}, expected: {:d}", n, bytes_read,
                       bytes_to_read);

                if (bytes_read >= bytes_to_read) {
                    assert(bytes_read == bytes_to_read);

                    DEBUG2("Got header: metadata_size: {:d}, frame_size: {:d}, "
                           "config_tracker_update: {:d}",
                           buf_frame_header.metadata_size, buf_frame_header.frame_size,
                           buf_frame_header.config_tracker_update);

                    const uint32_t size = buf_frame_header.frame_size;
                    bool size_ok = true;
                    if (!allow_short_frames && size != (unsigned int)buf->frame_size) {
                        ERROR("Frame size does not match between server: {:d} and client: {:d}",
                              buf->frame_size, size);
                        size_ok = false;
                    } else if (allow_short_frames && size > (unsigned int)buf->frame_size) {
                        ERROR("Frame of {:d} bytes is larger than the buffer's frame size, {:d}",
                              size, buf->frame_size);
                        size_ok = false;
                    } else if (allow_short_frames && size == 0) {
                        // Refused rather than read: a read of 0 bytes returns 0, which reads as
                        // the peer closing the connection.
                        ERROR("Empty frame (0 bytes): allow_short_frames accepts 1 to {:d} bytes",
                              buf->frame_size);
                        size_ok = false;
                    }
                    if (!size_ok) {
                        decrement_ref_count();
                        close_instance();
                        return;
                    }
                    if (buf_frame_header.metadata_size != expected_metadata_size) {
                        ERROR("Metadata size does not match between server: {:d} and client: {:d}",
                              expected_metadata_size, buf_frame_header.metadata_size);
                        decrement_ref_count();
                        close_instance();
                        return;
                    }
                    // header field is uint32_t on the wire
                    if (use_config_tracker && buf_frame_header.config_tracker_update) {
                        DEBUG(
                            "Config tracker data update requested, updating config tracker data.");
                        // Need to fetch configs from the sender's REST server
                        ConfigTracker::instance().getUpstreamConfigs(client_ip, upstream_rest_port);
                    }

                    state = (use_frame_desc && !frame_desc_read) ? connState::frame_desc_size
                                                                 : connState::metadata;
                    bytes_read = 0;
                }

            } break;
            case connState::frame_desc_size: {
                // Sent once per connection (independent of the config tracker),
                // only when use_frame_desc is set on both ends: a 4-byte JSON
                // length (0 if the sender had no descriptor) then the payload.
                n = read(fd, ((int8_t*)&frame_desc_size) + bytes_read,
                         sizeof(frame_desc_size) - bytes_read);
                if (n <= 0) {
                    handle_error("reading frame_desc size", errno, n);
                    return;
                }
                bytes_read += n;
                if (bytes_read >= sizeof(frame_desc_size)) {
                    assert(bytes_read == sizeof(frame_desc_size));
                    // Reject an implausibly large size before allocating/reading it.
                    // The largest legitimate descriptor is an N2 subset product_list
                    // for the biggest array we support: num_elements up to 2048 is a
                    // full upper triangle of ~2.1M products at ~12 JSON bytes each,
                    // i.e. ~24 MiB. 64 MiB leaves headroom; a size past it means a
                    // mismatched/hostile peer sending contaminated control data, so
                    // shut down (as the malformed-descriptor case below).
                    constexpr uint32_t MAX_FRAME_DESC_SIZE = 64u << 20; // 64 MiB
                    if (frame_desc_size > MAX_FRAME_DESC_SIZE) {
                        FATAL_ERROR("Received frame_desc size ({:d}) exceeds maximum ({:d}) from "
                                    "{:s} (sender/receiver use_frame_desc mismatch or corrupt "
                                    "stream?)",
                                    frame_desc_size, MAX_FRAME_DESC_SIZE, client_ip);
                    }
                    bytes_read = 0;
                    if (frame_desc_size == 0) {
                        frame_desc_read = true;
                        state = connState::metadata;
                    } else {
                        frame_desc_space.resize(frame_desc_size);
                        state = connState::frame_desc;
                    }
                }
            } break;
            case connState::frame_desc: {
                n = read(fd, frame_desc_space.data() + bytes_read, frame_desc_size - bytes_read);
                if (n <= 0) {
                    handle_error("reading frame_desc", errno, n);
                    return;
                }
                bytes_read += n;
                if (bytes_read >= frame_desc_size) {
                    assert(bytes_read == frame_desc_size);
                    // Parse and reconcile before the frame/drop decision. A
                    // malformed descriptor is contaminated control data, so we
                    // shut down (FATAL) rather than swallow it; a real
                    // config-vs-received mismatch is fatal in ensure_frame_desc.
                    // Catch parse/deserialize errors and raise FATAL_ERROR so the
                    // failure gets a controlled shutdown, not a bare exception.
                    std::shared_ptr<const kotekan::FrameDesc> recv_desc;
                    try {
                        const auto j =
                            nlohmann::json::parse(frame_desc_space.begin(), frame_desc_space.end());
                        recv_desc = kotekan::FrameDesc::from_json(j);
                    } catch (const std::exception& e) {
                        FATAL_ERROR("Failed to deserialize frame descriptor from {:s}: {:s}",
                                    client_ip, e.what());
                    }
                    buf->ensure_frame_desc(recv_desc);
                    frame_desc_read = true;
                    state = connState::metadata;
                    bytes_read = 0;
                }
            } break;
            case connState::metadata:
                n = read(fd, (void*)(metadata_space + bytes_read),
                         buf_frame_header.metadata_size - bytes_read);
                if (n <= 0) {
                    handle_error("reading metadata", errno, n);
                    return;
                }
                DEBUG2("Metadata read bytes: {:d}", n);
                bytes_read += n;
                if (bytes_read >= buf_frame_header.metadata_size) {
                    assert(bytes_read == buf_frame_header.metadata_size);
                    state = connState::frame;
                    bytes_read = 0;
                }
                break;
            case connState::frame:
                n = read(fd, (void*)(frame_space + bytes_read),
                         buf_frame_header.frame_size - bytes_read);
                if (n <= 0) {
                    handle_error("reading frame", errno, n);
                    return;
                }
                bytes_read += n;
                DEBUG2("Frame read bytes: {:d}, total read: {:d}", n, bytes_read);
                if (bytes_read >= buf_frame_header.frame_size) {
                    assert(bytes_read == buf_frame_header.frame_size);
                    state = connState::finished;
                    bytes_read = 0;
                }
                break;
            case connState::finished:
                throw std::runtime_error("State set to something unexpected!");
                break;
        }

        if (state == connState::finished) {
            // Get empty frame if one exists.
            DEBUG2("Finished state");
            int frame_id = buffer_recv->get_next_frame(buf_index);
            if (frame_id == -1) {
                DEBUG("No free buffer frames, dropping data from {:s}", client_ip);

                // Update dropped frame count in prometheus
                buffer_recv->increment_droped_frame_count();
            } else {
                // This call cannot be blocking because we checked that
                // the frame is empty in get_next_frame()
                uint8_t* frame = buf->wait_for_empty_frame(producer_name, frame_id);
                if (frame == nullptr)
                    return;

                // frame_space is recycled, so a short frame's tail would hold an earlier frame's
                // bytes. Zero it.
                if (allow_short_frames
                    && buf_frame_header.frame_size < (unsigned int)buf->frame_size)
                    memset(frame_space + buf_frame_header.frame_size, 0,
                           (size_t)buf->frame_size - buf_frame_header.frame_size);

                buf->allocate_new_metadata_object(frame_id);

                // Swap the frame pointers
                frame_space = buf->swap_external_frame(frame_id, frame_space);

                // We could also swap the metadata,
                // but this is more complex, and mucher lower overhead to just memcpy here.
                std::shared_ptr<metadataObject> metadata = buf->get_metadata(frame_id);
                if (metadata)
                    metadata->set_from_bytes((char*)metadata_space, buf_frame_header.metadata_size);

                // Reconstruct a descriptor from the received chordMetadata on every
                // frame, complementing the once-per-connection wire descriptor read
                // when use_frame_desc is set (which also covers metadata types, like
                // N2, that carry no structural fields).
                auto chord = std::dynamic_pointer_cast<chordMetadata>(metadata);
                if (chord) {
                    /* new style array description */
                    std::vector<std::ptrdiff_t> dimensions(chord->dim, chord->dim + chord->dims);
                    std::vector<kotekan::Symbol> dimnames(chord->dims);
                    for (size_t d = 0; d < dimnames.size(); ++d) {
                        dimnames.at(d) = chord->get_dimension_name(d);
                    }
                    std::vector<std::ptrdiff_t> dimscalings(chord->dim_scaling,
                                                            chord->dim_scaling + chord->dims);

                    // The frame descriptor is discovered from the received frame,
                    // so ensure_frame_desc: attach it when the receive buffer is
                    // undeclared (e.g. `standard`), or validate the received shape
                    // against the buffer's declared descriptor when it has one.
                    buf->ensure_frame_desc(kotekan::GenericNDArray::describe(
                        chord->type, chord->get_name(), dimensions, dimnames, dimscalings));
                    /* test that things are consistent */
                    chord->check_frame_desc(buf->get_frame_desc<kotekan::GenericNDArray>());
                }

                buf->mark_frame_full(producer_name, frame_id);

                // Save a prometheus metric of the elapsed time
                double elapsed = current_time() - start_time;
                // TODO: having IP:port as the "source" label is a **bad**
                // Prometheus practice and of dubious usefulness
                std::string source_label = fmt::format(fmt("{:s}:{:d}"), client_ip, port);
                buffer_recv->set_transfer_time_seconds(source_label, elapsed);

                DEBUG("Received data from client: {:s}:{:d} into frame: {:s}[{:d}]", client_ip,
                      port, buf->buffer_name, frame_id);
            }
            state = connState::header;

            // After getting a frame we "yeld" so that we don't
            // starve other connections with data ready to go.
            decrement_ref_count();
            event_add(event_read, &read_timeout);
            return;
        }
    }
    decrement_ref_count();
}
