/**
 * @file
 * @brief Object for sending buffer frames to another kotekan instance
 * - bufferSend : public kotekan::Stage
 */
#ifndef BUFFER_SEND_H
#define BUFFER_SEND_H

#include "Config.hpp"            // for Config
#include "Stage.hpp"             // for Stage
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "prometheusMetrics.hpp" // for Counter

#include <atomic>             // for atomic
#include <condition_variable> // for condition_variable
#include <mutex>              // for mutex
#include <netinet/in.h>       // for sockaddr_in
#include <stddef.h>           // for size_t
#include <stdint.h>           // for uint32_t
#include <string>             // for string, basic_string
#include <thread>             // for thread

/**
 * @struct bufferFrameHeaderNoConfigTracker
 * @brief Wire header without the config tracker flag.
 */
struct bufferFrameHeaderNoConfigTracker {
    uint32_t metadata_size;
    uint32_t frame_size;
};
static_assert(sizeof(bufferFrameHeaderNoConfigTracker) == 8,
              "bufferFrameHeaderNoConfigTracker should be 8 bytes");

/**
 * @struct bufferFrameHeader
 * @brief Stable wire header for transfer details.
 *
 * Uses fixed-width types and explicit padding to (hopefully) make the layout
 * consistent across compilers/ABIs without relying on packing pragmas.
 */
struct bufferFrameHeader : public bufferFrameHeaderNoConfigTracker {
    /// 0 = no update, 1 = update
    uint32_t config_tracker_update;
    // TODO: use other bits for versioning info, other features?
};
static_assert(sizeof(bufferFrameHeader) == 12, "bufferFrameHeader should be 12 bytes");

/**
 * @brief Sends a buffer, metadata, and flag for whether config data was updated over TCP.
 *
 * Will attempt to connect to a remote server (likely another kotekan instance)
 * and send frames, metadata, and config status as it arrives.
 *
 * If the remote server is down, or the connection breaks, this stage will
 * drop incoming frames, and try to reconnect to the server after @c reconnect_time
 * seconds.
 *
 *
 * @par buffers
 * @buffer buf The buffer to send to the remote server.
 *        @buffer_format any
 *        @buffer_metadata any. Every frame must carry a metadata object (a frame
 *                         without one is a FATAL_ERROR), and a buffer without a
 *                         metadata_pool is refused at start.
 *
 * @conf server_ip       String, the IP address of the server to send data too.
 * @conf server_port     Int, default 11024. The port number on the remote server.
 * @conf send_timeout    Int, default 20. The number of seconds
 *                         before @c send() times out and closes the connection.
 * @conf connect_timeout Int, default 5. The number of seconds a connection attempt
 *                         may take before it counts as failed. Must be at least 1.
 * @conf reconnect_time  Int, default 5.  The number of seconds between
 *                         connection attempts to the remote server.
 * @conf drop_frames     Bool, default true.  Whether to drop frames when buffer fills.
 * @conf drop_threshold  Float, default 0.6  Drop incoming frames if the fraction of full frames
 *                         to empty frames exceeds this value.  A value of 1.0 means only drop
 *                         frames if the connection is down, otherwise generate back-pressure
 *                         This setting has no effect if drop_frames is false
 * @conf max_pacing_rate_mbps  Float, default 0 (off). Cap the send rate, in Mbit/s, with the
 *                         SO_MAX_PACING_RATE socket option, so that a frame leaves spread over
 *                         time instead of in one burst at line rate.
 *                         The rate must be less than 34,359 Mbit/s.
 *
 * @par Metrics
 * @metric kotekan_buffer_send_dropped_frame_count
 *         The number of frames dropped because @c send() is running too slow.
 *
 * @todo Add the rest of the comments here.
 * @todo we might also add counters for dropped frames because the connection
 *       is down, and frames that are lost because of connection errors.
 *
 * @author Andre Renard
 */
class bufferSend : public kotekan::Stage {
public:
    /// Standard constructor
    bufferSend(kotekan::Config& config, const std::string& unique_name,
               kotekan::bufferContainer& buffer_container);

    /// Destructor
    ~bufferSend();

    /// Main loop for sending data
    void main_thread() override;

    /// Adds the target server to the pipeline graph
    void add_graph_details(kotekan::PipelineGraph& graph) const override;

protected:
    /// The leading bytes of frame @p frame_id that are sent, buf->frame_size by default. A
    /// subclass whose frames carry their own length may send less, never more.
    virtual size_t frame_send_bytes(int frame_id);

    /**
     * For a subclass whose server may be away for days, or misbehave, to set in its constructor:
     * - send_timeout holds for a whole frame, not only for each send() call. So a server that
     *   reads slowly keeps neither the stage nor its stop for more than about twice that.
     * - Connections begin at least reconnect_time apart, also when the server accepts them and
     *   then closes them.
     * - While the server stays away, a failed attempt is logged once per WARN_SECONDS only.
     */
    bool distrust_server = false;
    static constexpr int WARN_SECONDS = 600;

private:
    /// The input buffer to send frames from.
    Buffer* buf;

    /// The server port to connect to.
    uint32_t server_port;

    /// The server IP address to connect to.
    std::string server_ip;

    /// The number of seconds before send() times outs and returns and error.
    uint32_t send_timeout;

    /// The number of seconds a connection attempt may take
    uint32_t connect_timeout;

    /// The number of seconds between connection attempts
    uint32_t reconnect_time;

    /// Whether to drop frames or block if buffer is full
    bool drop_frames;

    /// Threshold to drop frames
    float drop_threshold;

    /// SO_MAX_PACING_RATE in bytes/s, or 0 to leave the socket unpaced
    uint32_t max_pacing_rate;

    /// Flag to indicate if config tracker header data should be sent
    bool use_config_tracker;

    /// Flag to indicate the buffer's frame descriptor should be transmitted
    /// (once per connection). Must match use_frame_desc on the receiver.
    bool use_frame_desc;

    /// Tracker hash as last signalled to the receiver. A differing current
    /// hash, or the first frame of a connection, sets config_tracker_update.
    std::string config_tracker_combined_hash;

    /**
     * @brief Number of frame dropped because the send is too slow.
     * Only counts dropped data from caused by the send being too slow,
     * it does not include the number of frames dropped because the server is down.
     */
    kotekan::prometheus::Counter& dropped_frame_counter;

    /// Set to true if there is an active connection
    std::atomic<bool> connected;

    /// Set to true if this is the first transmission
    std::atomic<bool> first_transmission_sent;

    /// Set once the frame descriptor has been sent on the current connection.
    /// Read and set by the send thread, and reset by the connect thread when a
    /// new connection is established, so it is atomic (like first_transmission_sent).
    std::atomic<bool> desc_sent;

    /// Internal server address struct
    struct sockaddr_in server_addr;

    /// The connection file handle
    int socket_fd;

    /// Prevent the sending thread and connection thread from contension
    std::mutex connection_state_mutex;

    /// Used to wakeup the connect thread after a change to the connection state
    std::condition_variable connection_state_cv;

    /// Whether the server has closed the open connection, or it has failed
    bool server_closed_connection() const;

    /// Closes the open connection and starts the process of trying to reconnect
    void close_connection();

    /// On a stop, wakes and joins @p connect_thread, then closes its socket: until the thread
    /// exits it may still write socket_fd.
    void end_connect_thread(std::thread& connect_thread);

    /// Thread for connecting to the remote server
    void connect_to_server();

    /// Connects socket_fd to the server within connect_timeout, or sooner on a stop. Returns
    /// false with errno set on a failure.
    bool connect_socket();
};

#endif
