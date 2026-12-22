#include "bufferSend.hpp"

#include "Config.hpp"            // for Config
#include "PipelineGraph.hpp"     // for PipelineGraph, GraphNode
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "configTracker.hpp"     // for ConfigTracker
#include "kotekanLogging.hpp"    // for DEBUG2, ERROR, FATAL_ERROR, INFO, DEBUG, WARN
#include "metadata.hpp"          // for metadataObject
#include "prometheusMetrics.hpp" // for Counter, Metrics

#include "fmt.hpp" // for compile_string_to_view, format, format_string, fmt

#include <arpa/inet.h> // for htons, inet_addr
#include <cerrno>      // for errno, EINPROGRESS, EINTR, ETIMEDOUT
#include <chrono>      // for seconds, steady_clock
#include <cstring>     // for strerror, size_t
#include <fcntl.h>     // for fcntl, F_GETFL, F_SETFL, O_NONBLOCK
#include <functional>  // for bind, ref, function
#include <memory>      // for __shared_ptr_access, shared_ptr
#include <poll.h>      // for poll, pollfd, POLLOUT
#include <strings.h>   // for bzero
#include <sys/socket.h> // for send, recv, MSG_NOSIGNAL, AF_INET, connect, getsockopt, setsockopt, socket
#include <sys/time.h> // for timeval
#include <thread>     // for thread
#include <unistd.h>   // for close

// Some systems don't support MSG_NOSIGNAL and don't include it in socket.h
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::ConfigTracker;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(bufferSend);

bufferSend::bufferSend(Config& config, const std::string& unique_name,
                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&bufferSend::main_thread, this)),
    dropped_frame_counter(
        Metrics::instance().add_counter("kotekan_buffer_send_dropped_frame_count", unique_name)) {

    buf = get_buffer("buf");
    // Every frame is sent with its metadata object; bufferRecv cannot accept a frame without one.
    if (!buf->metadata_pool) {
        FATAL_ERROR("Buffer {:s} has no metadata_pool: every frame sent needs a metadata object",
                    buf->buffer_name);
    }
    buf->register_consumer(unique_name);

    connected = false;
    server_ip = config.get<std::string>(unique_name, "server_ip");
    server_port = config.get_default<uint32_t>(unique_name, "server_port", 11024);

    send_timeout = config.get_default<uint32_t>(unique_name, "send_timeout", 20);
    connect_timeout = config.get_default<uint32_t>(unique_name, "connect_timeout", 5);
    if (connect_timeout == 0)
        FATAL_ERROR("connect_timeout must be at least 1 second");
    reconnect_time = config.get_default<uint32_t>(unique_name, "reconnect_time", 5);
    drop_frames = config.get_default<bool>(unique_name, "drop_frames", true);
    drop_threshold = config.get_default<float>(unique_name, "drop_threshold", 0.6);

    // SO_MAX_PACING_RATE is set as a uint32_t (bytes/s), the size every kernel with the option
    // accepts. UINT32_MAX there means unlimited, so the largest cap is one less.
    const double max_pacing_rate_mbps =
        config.get_default<double>(unique_name, "max_pacing_rate_mbps", 0);
    const double max_pacing_rate_bytes = max_pacing_rate_mbps * 1e6 / 8;
    if (!(max_pacing_rate_bytes == 0
          || (max_pacing_rate_bytes >= 1 && max_pacing_rate_bytes < UINT32_MAX)))
        FATAL_ERROR("max_pacing_rate_mbps is {:g}, but must be 0 (off) or from {:g} to {:.3f} "
                    "(1 to UINT32_MAX - 1 bytes/s)",
                    max_pacing_rate_mbps, 8e-6, (UINT32_MAX - 1) * 8e-6);
    max_pacing_rate = (uint32_t)max_pacing_rate_bytes;
    if (max_pacing_rate > 0) {
#ifdef SO_MAX_PACING_RATE
        // Set the option once on a spare socket, so that a platform that refuses it stops
        // kotekan at startup.
        const int probe_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (probe_fd < 0)
            FATAL_ERROR("Could not create a socket to check SO_MAX_PACING_RATE: {:s}",
                        strerror(errno));
        const int rc = setsockopt(probe_fd, SOL_SOCKET, SO_MAX_PACING_RATE, (void*)&max_pacing_rate,
                                  sizeof(max_pacing_rate));
        const int err = errno;
        close(probe_fd);
        if (rc < 0)
            FATAL_ERROR("max_pacing_rate_mbps is set, but setsockopt() SO_MAX_PACING_RATE "
                        "failed: {:s}",
                        strerror(err));
#else
        FATAL_ERROR("max_pacing_rate_mbps is set, but this platform has no SO_MAX_PACING_RATE");
#endif
    }

    // Publish current dropped frame count.

    bzero(&server_addr, sizeof(server_addr));
    server_addr.sin_family = AF_INET;
    server_addr.sin_addr.s_addr = inet_addr(server_ip.c_str());
    server_addr.sin_port = htons(server_port);

    socket_fd = -1;

    // Default to the tracker's enabled state (set at startup, before stages).
    // A stage may opt out, but cannot opt in when the tracker is off, so the
    // configured value is ANDed with the tracker state.
    const bool ct_enabled = ConfigTracker::instance().is_enabled();
    use_config_tracker =
        config.get_default<bool>(unique_name, "use_config_tracker", ct_enabled) && ct_enabled;
    config_tracker_combined_hash = "";

    use_frame_desc = config.get_default<bool>(unique_name, "use_frame_desc", false);
    desc_sent = false;
}

bufferSend::~bufferSend() {}

void bufferSend::main_thread() {

    int frame_id = 0;

    std::thread connect_thread = std::thread(&bufferSend::connect_to_server, std::ref(*this));

    while (!stop_thread) {

        uint8_t* frame = buf->wait_for_full_frame(unique_name, frame_id);
        if (frame == nullptr)
            break;

        uint32_t num_full_frames = buf->get_num_full_frames();

        if (drop_frames && (float)num_full_frames / (float)buf->num_frames > drop_threshold) {
            // If the number of full frames is high, then we drop some frames,
            // because we likely aren't sending fast enough to up with the data rate.
            INFO("Number of full frames in buffer {:s} is {:d} (total frames: {:d}), dropping "
                 "frame_id {:d}",
                 buf->buffer_name, num_full_frames, buf->num_frames, frame_id);
            dropped_frame_counter.inc();
        } else if (drop_frames && !connected) {
            INFO("Dropping frame {:s}[{:d}], because connection to {:s}:{:d} is down.",
                 buf->buffer_name, frame_id, server_ip, server_port);
            dropped_frame_counter.inc();
        } else if (connected) {
            // send() succeeds on a connection that the server has closed until the reset comes
            // back, and those frames are lost. A server that restarts while there is nothing to
            // send is only noticed here.
            if (server_closed_connection()) {
                INFO("Server {:s}:{:d} closed the connection, reconnecting.", server_ip,
                     server_port);
                close_connection();
                continue;
            }

            int32_t n = 0;
            int32_t n_sent = 0;

            auto meta = buf->get_metadata(frame_id);
            if (!meta) {
                // FATAL_ERROR throws out of this function, so end the connect thread first.
                stop();
                end_connect_thread(connect_thread);
                FATAL_ERROR("Frame {:s}[{:d}] has no metadata object: its producer did not "
                            "allocate one",
                            buf->buffer_name, frame_id);
            }
            auto metadata_size = meta->get_serialized_size();
            const size_t frame_size = frame_send_bytes(frame_id);
            bufferFrameHeader header;
            header.metadata_size = static_cast<uint32_t>(meta->get_serialized_size());
            header.frame_size = static_cast<uint32_t>(frame_size);
            // Flag a tracker update on the first frame of every connection, not
            // only when this side's tracker hash changes: a receiver that
            // (re)started after us holds no upstream configs and has no way to
            // ask for them, so the first frame it sees must carry the flag.
            header.config_tracker_update =
                !first_transmission_sent
                || config_tracker_combined_hash != ConfigTracker::instance().getTrackerHash();
            // for legacy CHIME, do not send last field (config_tracker_update)
            size_t header_len = use_config_tracker ? sizeof(bufferFrameHeader)
                                                   : sizeof(bufferFrameHeaderNoConfigTracker);

            if (header.config_tracker_update)
                DEBUG("Config tracker data has been updated, sending new config tracker data.");
            DEBUG2("frame_size: {:d}, metadata_size: {:d}, config_tracker_update: {:d}",
                   header.frame_size, header.metadata_size, header.config_tracker_update);

            // Recover from partial sends
            DEBUG2("Sending header");
            while ((n = send(socket_fd, &((uint8_t*)&header)[n_sent], header_len - n_sent,
                             MSG_NOSIGNAL))
                   > 0) {
                n_sent += n;
            }

            // Handle errors
            if (n < 0) {
                ERROR("Error {:s}, failed to send header to {:s}:{:d}", strerror(errno), server_ip,
                      server_port);
                close_connection();
                continue;
            }


            // Record the tracker state we just signaled to the receiver.
            config_tracker_combined_hash = ConfigTracker::instance().getTrackerHash();
            DEBUG2("Sent header: {:d}", n_sent);

            // Send the frame descriptor once per connection (independent of the
            // config tracker), right after the first frame's header: a 4-byte
            // JSON length followed by that many bytes. Later frames send neither.
            if (use_frame_desc && !desc_sent) {
                auto desc = buf->get_frame_desc();
                const std::string desc_json = desc ? desc->to_json().dump() : std::string();
                uint32_t frame_desc_size = static_cast<uint32_t>(desc_json.size());
                n_sent = 0;
                while ((n = send(socket_fd, &((uint8_t*)&frame_desc_size)[n_sent],
                                 sizeof(frame_desc_size) - n_sent, MSG_NOSIGNAL))
                       > 0)
                    n_sent += n;
                if (n < 0) {
                    ERROR("Error {:s}, failed to send frame_desc size to {:s}:{:d}",
                          strerror(errno), server_ip, server_port);
                    close_connection();
                    continue;
                }
                if (frame_desc_size > 0) {
                    n_sent = 0;
                    while ((n = send(socket_fd, desc_json.data() + n_sent, frame_desc_size - n_sent,
                                     MSG_NOSIGNAL))
                           > 0)
                        n_sent += n;
                    if (n < 0) {
                        ERROR("Error {:s}, failed to send frame_desc to {:s}:{:d}", strerror(errno),
                              server_ip, server_port);
                        close_connection();
                        continue;
                    }
                }
                desc_sent = true;
            }

            // Send metadata
            DEBUG2("Sending metadata");
            n_sent = 0;
            {
                char metabuf[metadata_size];
                meta->serialize(metabuf);
                while ((n = send(socket_fd, metabuf + n_sent, metadata_size - n_sent, MSG_NOSIGNAL))
                       > 0) {
                    n_sent += n;
                }
            }
            if (n < 0) {
                ERROR("Error {:s}, failed to metadata to {:s}:{:d}", strerror(errno), server_ip,
                      server_port);
                close_connection();
                continue;
            }
            DEBUG2("Sent metadata: {:d}", n_sent);

            // Send buffer frame.
            DEBUG2("Sending frame with {:d} bytes", frame_size);
            n_sent = 0;
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(send_timeout);
            while ((n = send(socket_fd, &frame[n_sent], (int32_t)frame_size - n_sent, MSG_NOSIGNAL))
                   > 0) {
                n_sent += n;
                // DEBUG("Total sent: {:d}", n_sent);
                if (distrust_server && send_timeout > 0 && n_sent < (int32_t)frame_size
                    && std::chrono::steady_clock::now() > deadline) {
                    errno = ETIMEDOUT;
                    n = -1;
                    break;
                }
            }
            if (n < 0) {
                ERROR("Error {:s}, failed to frame data to {:s}:{:d}", strerror(errno), server_ip,
                      server_port);
                close_connection();
                continue;
            }
            DEBUG2("Sent frame: {:d}", n_sent);
            DEBUG("Sent frame: {:s}[{:d}] to {:s}:{:d}", buf->buffer_name, frame_id, server_ip,
                  server_port);

            // Set to true since we've sent a transmission.
            first_transmission_sent = true;

        } else {
            // Wait for connection and block
            INFO("Waiting for connection to {:s}:{:d}...", server_ip, server_port);
            std::unique_lock<std::mutex> connection_lock(connection_state_mutex);
            connection_state_cv.wait_for(connection_lock, std::chrono::seconds(1),
                                         [&]() { return (stop_thread || connected); });
            continue;
        }

        buf->mark_frame_empty(unique_name, frame_id);
        frame_id = (frame_id + 1) % buf->num_frames;
    }

    end_connect_thread(connect_thread);
}

void bufferSend::end_connect_thread(std::thread& connect_thread) {
    // Taking the lock first means a wait that has just seen stop_thread unset is asleep when
    // notified.
    { std::lock_guard<std::mutex> connection_lock(connection_state_mutex); }
    connection_state_cv.notify_all();
    connect_thread.join();
    close_connection();
}

size_t bufferSend::frame_send_bytes(int) {
    return buf->frame_size;
}

bool bufferSend::server_closed_connection() const {
    // The server sends nothing, so there is only the end of the stream or an error to read
    char byte;
    const ssize_t n = recv(socket_fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

void bufferSend::close_connection() {
    if (socket_fd >= 0)
        close(socket_fd);

    socket_fd = -1;
    {
        std::unique_lock<std::mutex> connection_lock(connection_state_mutex);
        connected = false;
    }
    connection_state_cv.notify_all();
}

void bufferSend::connect_to_server() {

    std::chrono::steady_clock::time_point next_warning; // the epoch: the first one is logged

    while (!stop_thread) {

        DEBUG("Trying to connecting to server: {:s}:{:d}", server_ip, server_port);

        socket_fd = socket(AF_INET, SOCK_STREAM, 0);
        // No socket (no free file descriptor) is a failed attempt like any other: an exception
        // would end kotekan.
        if (socket_fd == -1 || !connect_socket()) {
            const auto now = std::chrono::steady_clock::now();
            if (!stop_thread && (!distrust_server || now >= next_warning)) {
                WARN("Could not connect to server {:s}:{:d}, error: {:s}({:d}), waiting {:d} "
                     "seconds to retry...",
                     server_ip, server_port, strerror(errno), errno, reconnect_time);
                next_warning = now + std::chrono::seconds(WARN_SECONDS);
            }
            if (socket_fd != -1)
                close(socket_fd);
            socket_fd = -1;
            // A stop ends this wait early: main_thread() notifies before it joins this thread.
            {
                std::unique_lock<std::mutex> connection_lock(connection_state_mutex);
                connection_state_cv.wait_for(connection_lock, std::chrono::seconds(reconnect_time),
                                             [&]() { return (bool)stop_thread; });
            }
            continue;
        }

        // Prevent SIGPIPE on send failure.
        // This is used for MacOS, since linux doesn't have SO_NOSIGPIPE
#ifdef SO_NOSIGPIPE
        int set = 1;
        if (setsockopt(socket_fd, SOL_SOCKET, SO_NOSIGPIPE, (void*)&set, sizeof(int)) < 0) {
            ERROR("bufferSend: setsockopt() NOSIGPIPE ");
        }
#endif

        // Set send timeout.
        struct timeval tv_timeout;
        tv_timeout.tv_sec = send_timeout;
        tv_timeout.tv_usec = 0;

        if (setsockopt(socket_fd, SOL_SOCKET, SO_SNDTIMEO, (void*)&tv_timeout, sizeof(tv_timeout))
            < 0) {
            ERROR("bufferSend: setsockopt() timeout failed.");
        }

#ifdef SO_MAX_PACING_RATE
        if (max_pacing_rate > 0
            && setsockopt(socket_fd, SOL_SOCKET, SO_MAX_PACING_RATE, (void*)&max_pacing_rate,
                          sizeof(max_pacing_rate))
                   < 0) {
            // FATAL_ERROR throws, which would end this thread with std::terminate.
            const std::string msg = fmt::format(
                fmt("bufferSend: setsockopt() SO_MAX_PACING_RATE failed: {:s}"), strerror(errno));
            ERROR("{:s}", msg);
            close(socket_fd);
            socket_fd = -1;
            set_error_message(fmt("{:s}"), msg);
            exit_kotekan(ReturnCode::FATAL_ERROR);
            return;
        }
#endif

        INFO("Connected to server {:s}:{:d} for sending buffer {:s}", server_ip, server_port,
             buf->buffer_name);
        const auto connected_at = std::chrono::steady_clock::now();
        next_warning = {};
        {
            std::unique_lock<std::mutex> connection_lock(connection_state_mutex);
            connected = true;
            first_transmission_sent = false; // Reset first transmission flag
            desc_sent = false;               // re-send the frame descriptor on the new connection
        }

        // Notify that connection is established
        connection_state_cv.notify_one();

        // wait for connection to get closed
        std::unique_lock<std::mutex> connection_lock(connection_state_mutex);
        connection_state_cv.wait(connection_lock, [&]() { return !connected || stop_thread; });
        if (distrust_server)
            connection_state_cv.wait_until(connection_lock,
                                           connected_at + std::chrono::seconds(reconnect_time),
                                           [&]() { return (bool)stop_thread; });
    }
}

bool bufferSend::connect_socket() {
    // Non-blocking, so that a server that drops packets holds this thread for at most
    // connect_timeout instead of the kernel's SYN retries, and a stop ends the wait within a poll.
    const int flags = fcntl(socket_fd, F_GETFL, 0);
    if (flags == -1 || fcntl(socket_fd, F_SETFL, flags | O_NONBLOCK) == -1)
        return false;
    if (connect(socket_fd, (struct sockaddr*)&server_addr, sizeof(server_addr)) == -1) {
        if (errno != EINPROGRESS)
            return false;
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(connect_timeout);
        int err = ETIMEDOUT;
        while (!stop_thread && std::chrono::steady_clock::now() < deadline) {
            struct pollfd pfd = {socket_fd, POLLOUT, 0};
            const int rc = poll(&pfd, 1, 200);
            if (rc == -1 && errno != EINTR) {
                err = errno;
                break;
            }
            if (rc > 0) {
                socklen_t len = sizeof(err);
                if (getsockopt(socket_fd, SOL_SOCKET, SO_ERROR, &err, &len) == -1)
                    err = errno;
                break;
            }
        }
        if (err != 0) {
            errno = err;
            return false;
        }
    }
    // Blocking again, so that send() waits up to send_timeout.
    return fcntl(socket_fd, F_SETFL, flags) != -1;
}

void bufferSend::add_graph_details(kotekan::PipelineGraph& graph) const {
    // Node id is derived from the stage, not from the address, so that two stages
    // sending to the same host:port stay distinct nodes.
    const std::string dest_id = fmt::format("{:s}/destination", get_unique_name());
    graph.add_node(dest_id)
        .add_line(fmt::format(fmt("{:s}:{:d}"), server_ip, server_port))
        .set_category(kotekan::GraphCategory::Endpoint);
    graph.add_edge(get_unique_name(), dest_id);
}
