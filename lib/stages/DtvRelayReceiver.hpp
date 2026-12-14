/**
 * @file
 * @brief The receiver of the DTV sister-channel bit relay, and the stage that runs it.
 *  - dtv_relay::Receiver
 *  - DtvRelayReceiver : public kotekan::Stage
 */
#ifndef DTV_RELAY_RECEIVER_HPP
#define DTV_RELAY_RECEIVER_HPP

#include "Config.hpp"
#include "DtvRelayMessages.hpp"
#include "N2Util.hpp"
#include "Stage.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "chordMetadata.hpp"
#include "prometheusMetrics.hpp"

#include "json.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace dtv_relay {

/// Receiver parameters, the same on every node.
struct Params {
    int c = 4;            ///< C, slots of the queue between the correlator and N2Accumulate
    int spare = 1;        ///< slots the correlator needs free for its next write
    double timeout = 2.0; ///< frame periods after a write before a poll may mask a frame
    int k = 3;            ///< K, writes with no packet of a channel before link-down
    int ahead = 2;        ///< F, frames past the newest written frame a packet may name
    double alarm = 1.0;   ///< seconds of link-down before the alarm
};

/// Throws std::invalid_argument naming every constraint the parameters break.
void check_params(const Params& p);

enum class Mode { wait, pass };

/// An array of an .npy file: the numpy descr, the shape and the raw bytes.
struct NpyArray {
    std::string name, descr;
    std::vector<size_t> shape;
    std::string data;
};
/// Writes an uncompressed .npz, as numpy.savez does, never over an existing file. Returns false,
/// writing nothing, when path exists. Throws std::runtime_error when the write fails.
bool write_npz(const std::string& path, const std::vector<NpyArray>& arrays);

/**
 * @brief The receiver queue and its release rules, on a caller's clock.
 *
 * Frames are written in order and leave in order, each once every local relayed channel is
 * resolved for it. A channel is kept only when its keep bit arrived; otherwise it is masked
 * with the reason as the code. Every call takes the monotonic time in seconds, and a lock
 * serialises the calls of the network and frame threads. Errors of the caller (a write off the
 * frame grid or that does not advance, bad parameters or roles) throw std::invalid_argument.
 *
 * The timeout is the time from which a poll may mask a frame, not a deadline: a frame is due
 * timeout x period after its write, equality included, and the first poll at or after that
 * time masks every channel still waiting. Until that poll, a decision that arrives is used, and
 * if the frame was already due it is counted in overdue().
 *
 * Frames are numbered within an epoch; a write may skip frames, which are never released, and a
 * frame waiting at the skip still leaves by its own decision or rule. A new receiver, as after
 * a restart, starts with an empty queue: packets for frames before its first write decide
 * nothing.
 */
class Receiver {
public:
    /// A frame as it leaves the queue.
    struct Release {
        int64_t f;                    ///< frame number, s / N_f
        int64_t epoch;                ///< the epoch the frame was written in
        std::map<int, uint8_t> codes; ///< per local channel
        /// when the frame was written and released, and when its timeout fell due (infinity
        /// with no timeout)
        double t_write, t_release, t_deadline;
        /// per local channel, the first packet that carried a decision for the frame
        std::map<int, double> arrival;
        /// per local channel whose code came from the pilot's decision (KEPT, DTV or
        /// UNDECIDED), when that decision set it: at its packet, or at the write for a decision
        /// that came before the frame
        std::map<int, double> decision;
    };
    struct Alarm {
        int channel;
        double seconds; ///< time in link-down when raised
    };

    Receiver(int instrument, int64_t epoch, std::vector<int> coarse_freq, Roles roles,
             uint64_t bundle_hash, std::set<int> permanent = {}, Params params = {},
             Mode mode = Mode::wait, double period = FRAME_SECONDS,
             const std::vector<int>* detector_list = nullptr,
             const std::vector<int>* sister_freq_ids = nullptr);

    /// The mode of the frames written from now on. wait: the release rules. pass: every
    /// relayed bin passed through, code OFF with no reject bit. A frame already written keeps
    /// its own mode and waits for its decision or a rule.
    void set_mode(Mode mode);
    /// An F-engine resync: the queued frames leave, waiting channels masked EPOCH, and the
    /// state clears.
    void set_epoch(int64_t epoch, double now);
    /// The correlator writes frame s, a multiple of N_f.
    void write(uint64_t s, double now);
    /// The correlator needs a slot: the oldest frame leaves, waiting channels masked QUEUE_END,
    /// or LINK_DOWN while the channel is in link-down. Returns false, freeing nothing, while
    /// released frames wait for take_released(): the caller publishes them and decides again.
    bool queue_end(double now);
    /// Per-frame timeout, and the link-down alarm.
    void poll(double now);
    /// A datagram. Returns an empty string when accepted, else the reason it was refused.
    std::string packet(const uint8_t* raw, size_t size, double now);
    /// A decoded packet, as the local feed hands it over.
    std::string accept(const Packet& p, double now);

    /// The code of each local bin for a frame's channel codes. A bin left out of sister_freq_ids
    /// is NOT_RELAYED.
    std::vector<uint8_t> decision_frame(const std::map<int, uint8_t>& codes) const;

    std::vector<Release> take_released();
    std::vector<Alarm> take_alarms();

    // state, read under the lock
    size_t queue_size();
    std::set<int> link_down();
    std::map<uint8_t, uint64_t> counts();                     ///< by code, reject bit cleared
    std::map<std::pair<int, uint8_t>, uint64_t> by_channel(); ///< by (channel, code)
    std::map<std::string, uint64_t> refused();                ///< by reason
    /// Decisions for frames a rule masked, counted while the masked frame is among the 8 newest
    /// written and only once it has been released: a decision for a frame masked while still
    /// queued is not counted. A diagnostic of late packets, not a count of every one.
    uint64_t late();
    uint64_t overdue(); ///< decisions used for frames already due at their timeout
    size_t early_size();
    Mode mode();

    const std::vector<int>& local() const {
        return local_;
    }
    int64_t n_f() const {
        return n_f_;
    }
    const Params& params() const {
        return params_;
    }

private:
    static constexpr int PENDING = -1;
    struct Frame {
        int64_t f;
        double t, deadline;
        std::map<int, int> state;      ///< channel -> code, or PENDING
        std::map<int, double> decided; ///< channel -> when the pilot's decision set its code
        bool pending() const;
    };

    void reset();
    void initial(Frame& fr, int c);
    void check_alarms(double now);
    std::string accept_locked(const Packet& p, double now);
    void decide(int c, int64_t f, uint8_t decision, double now);
    void release(double now);
    void emit(const Frame& fr, double now);

    const int instrument_;
    int64_t epoch_;
    const uint64_t bundle_hash_;
    const int64_t n_f_;
    const double period_;
    const std::vector<int> coarse_freq_;
    const Roles roles_;
    const std::set<int> permanent_;
    const Params params_;
    std::vector<std::vector<int>> bins_;
    std::vector<bool> relayed_; ///< per local bin: waits for the relay
    std::vector<int> local_;
    Mode mode_;
    std::mutex lock_;

    std::map<uint8_t, uint64_t> counts_;
    std::map<std::pair<int, uint8_t>, uint64_t> by_channel_;
    std::map<std::string, uint64_t> refused_;
    uint64_t late_ = 0, overdue_ = 0;
    std::vector<Release> released_;
    std::vector<Alarm> alarms_;

    std::deque<Frame> queue_;
    std::map<std::pair<int, int64_t>, uint8_t> early_;  ///< decisions for frames not yet written
    std::map<std::pair<int, int64_t>, double> arrival_; ///< (channel, frame) not yet released
    std::map<int, std::optional<int64_t>> latest_;      ///< newest frame a packet named
    std::set<int> heard_;                               ///< channels with a packet since the write
    std::map<int, int> silent_;                         ///< consecutive writes with no packet
    std::map<int, std::optional<double>> down_;         ///< when link-down began
    std::set<int> alarmed_;
    std::optional<int64_t> newest_;            ///< the newest written frame
    std::set<std::pair<int, int64_t>> masked_; ///< (channel, frame) masked by a rule, 8 frames
};

} // namespace dtv_relay

/**
 * @class DtvRelayReceiver
 * @brief Writes the DTV gate of N2Accumulate with the keep bits relayed from the pilot nodes.
 *
 * The stage sits between DtvRfiMask, which writes the local gate, and N2Accumulate. Each local
 * gate frame is a write of the receiver's queue. Every bin of a relayed channel is kept only
 * when the channel's keep bit arrived for that frame; every other bin keeps the local byte. A
 * channel whose pilot bin is on this node takes its decision from the detector's statistic of
 * that bin, decided as DtvRelaySender decides the packet, so its bins here follow the decision
 * the packet carries. The other relayed channels take theirs from the packets of the relay, one
 * UDP multicast group per channel, at most 20 groups per socket.
 *
 * The rules are those of dtv_relay::Receiver. The end of the queue is the correlation buffer:
 * when num_frames - spare_frames - 1 of its full frames wait on a gate this stage has not written,
 * the oldest waiting frame leaves masked QUEUE_END. The one slot more is for the frame
 * N2Accumulate holds for its pair, so the correlator never waits on this stage. With 4 frames, a
 * frame waits one frame period.
 *
 * /dtv_mask_enabled sets the mode of each frame from the frame's start time, as in DtvRfiMask.
 * A frame that starts while it is off (the pass mode) gets the local gate unchanged. A frame
 * that starts while it is on keeps waiting after the switch goes off, and gets its decision or
 * a rule's mask; no frame is kept because of the switch. In the shadow mode (relay_mode: shadow)
 * the rules run and are counted and recorded, but every frame gets the local gate unchanged.
 * The shadow mode changes no gate, so it does not follow the switch: its rules run while
 * /dtv_mask_enabled is off.
 *
 * With record_dir, the stage records each released frame for the dtv-relay analysis
 * (analysis/records.py): an .npz of at most record_frames frames of one epoch, named
 * `<record_name>_<seq of the first frame>.npz`, with name, coarse_freq [F], seq [T], codes uint8
 * [T, F] (the decision_frame row), channels [C] (the local relayed channels), t_write [T],
 * t_release [T], t_deadline [T] (when the timeout fell due, infinity with none), t_arrival [T, C]
 * (monotonic seconds of the first packet carrying a decision for the frame, NaN without one),
 * t_decision [T, C] (monotonic seconds at which the pilot's decision set the channel's code, NaN
 * when a rule or the switch set it), epoch (the packets' epoch, ns) and run (UNIX ns at which the
 * stage opened the relay). A new epoch starts a new file. A separate thread writes the files, never
 * over an existing one: a taken name is logged and the file is written as `<record_name>_<seq of
 * the first frame>_<run>.npz`. At most 4 files wait for the thread; a further one is dropped and
 * counted, so the gate never waits for the disk. At shutdown every waiting file is written.
 *
 * @buffer in_dtv_gate_buf  The local gate from DtvRfiMask.
 *         @buffer_format   NDArray uint8 [Tc, F], named dtv_gate, covering one frame of N_f
 *         @buffer_metadata chordMetadata
 * @buffer out_dtv_gate_buf The gate for N2Accumulate (its in_dtv_gate_buf), the same format.
 *         @buffer_format   NDArray uint8 [Tc, F], named dtv_gate
 *         @buffer_metadata chordMetadata
 * @buffer stat_buf  The detector's statistic, as DtvRfiMask reads it, one frame per gate frame.
 *         The stage only consumes it.
 *         @buffer_format   NDArray uint64 [1, F, 2] or [F, 2], rows [n_peak, d_rho]
 *         @buffer_metadata chordMetadata
 * @buffer corr_buf  N2Accumulate's correlation buffer. Only its full-frame count is read; the
 *         stage is neither producer nor consumer.
 *
 * @conf relay_instrument        String. "pathfinder" or "chime_upgrade".
 * @conf pilot_profiles_path     String. pilot_profiles.json of the runtime bundle.
 * @conf relay_bundle_hash       String. The expected bundle hash, hex (e.g. "0x1234..."). The
 *       stage stops unless pilot_profiles.json and the weights.bin beside it hash to this value
 *       (dtv_relay::bundle_hash).
 * @conf relay_permanent_freq_ids List of int. P, the cluster-wide permanent list (default []).
 * @conf relay_mask_control      Bool. Relay and gate the control, channel 37, like a calibrated
 *       channel (default false). Set it with DtvRfiMask's mask_control, on every node.
 * @conf detector_permanent_freq_ids List of int. Optional: the detector's list on this node,
 *       which must be P restricted to the node's bins. Unset, nothing is checked; no site
 *       template sets it.
 * @conf relay_sister_freq_ids   List of int. Optional: the only bins that wait for the relay.
 *       Every other bin keeps the local gate byte, as without the relay, and only the groups of
 *       channels with a listed bin are joined. Unset, every bin of a relayed channel waits.
 * @conf relay_port              Int. UDP port of the packets.
 * @conf relay_multicast         Bool. Join one group per channel (default true); false binds
 *       relay_interface:relay_port for a unicast fan-out list, when a channel waits on packets.
 *       Only one receiver may bind a unicast port; a second one stops.
 * @conf relay_group_base        String. Group of channel c is this address plus c
 *       (default 239.77.0.0).
 * @conf relay_interface         String. Local address of the relay interface; 0.0.0.0
 *       (the default) lets the kernel choose.
 * @conf spare_frames            Int. Slots the correlator needs free (default 1, at most the
 *       corr_buf frames less 3).
 * @conf timeout_frames          Float. Frame periods after a frame's write from which a poll may
 *       mask it (default 2; 0 is off). The frame is due at that time, equality included; the
 *       first poll at or after it masks the channels still waiting, and a decision processed
 *       before that poll is used and counted as overdue. The stage polls about every 1 ms.
 * @conf link_down_frames        Int. K, writes with no packet before link-down (default 3).
 * @conf ahead_frames            Int. F, frames past the newest write a packet may name
 *       (default 2).
 * @conf alarm_s                 Float. Seconds of link-down before the alarm (default 1).
 * @conf enabled_updatable_config Optional path to the /dtv_mask_enabled block. On: the rules;
 *       off: pass. A POST applies from the first frame starting at or after valid_at_time_ns,
 *       and every POST is kept until it applies, as in DtvRfiMask. Without it the rules always
 *       apply. Not followed in the shadow mode.
 * @conf relay_mode              String. apply (the default) or shadow.
 * @conf record_dir              String. Directory of the records; empty (the default) is off.
 * @conf record_name             String. Name of the records (default: the stage name, with
 *       '/' as '_').
 * @conf record_frames           Int. Frames per record file (default 8192, about 6 minutes), at
 *       least 1 and at most what keeps a file under 1 GiB.
 *
 * @par Metrics
 * @metric kotekan_dtvrelayreceiver_released_total{channel, code}
 *         Channel-frames released, by code: kept, dtv, no_decision, gap, timeout,
 *         queue_end, link_down, epoch, off.
 * @metric kotekan_dtvrelayreceiver_refused_packets_total{reason}
 *         format, epoch, hash, channel, ahead, or recv_error for a failed receive.
 * @metric kotekan_dtvrelayreceiver_late_decisions_total
 *         Decisions that arrived for frames masked by a rule, as Receiver::late() counts them.
 * @metric kotekan_dtvrelayreceiver_overdue_decisions_total
 *         Decisions used for frames already due at their timeout, before the poll masked them.
 * @metric kotekan_dtvrelayreceiver_record_errors_total{reason}
 *         Record files dropped (the writer had 4 waiting), write_failed, or name_taken (written
 *         under the run's name instead).
 * @metric kotekan_dtvrelayreceiver_link_down{channel}  1 while the channel is in link-down.
 * @metric kotekan_dtvrelayreceiver_link_down_alarms_total{channel}
 * @metric kotekan_dtvrelayreceiver_waiting_frames  Frames in the queue.
 */
class DtvRelayReceiver : public kotekan::Stage {
public:
    DtvRelayReceiver(kotekan::Config& config, const std::string& unique_name,
                     kotekan::bufferContainer& buffer_container);
    ~DtvRelayReceiver() override;
    void main_thread() override;

private:
    /// A local gate frame waiting in the queue.
    struct Local {
        int64_t f;
        bool pass;
        std::vector<uint8_t> bytes;
        std::shared_ptr<chordMetadata> meta;
    };

    void take_frame(int frame_id, int stat_id, double now);
    void open_relay(const std::vector<int>& freq);
    bool emit(int& out_id);
    void record(const dtv_relay::Receiver::Release& r, const std::vector<uint8_t>& row);
    void flush_record(bool last);
    void writer_loop();
    void stop_writer();
    bool room_needed();
    void network_loop();
    bool receive_enabled(nlohmann::json& json);

    Buffer *in_buf, *out_buf, *corr_buf, *stat_buf;
    std::shared_ptr<const kotekan::GenericNDArray> gate_desc;
    int instrument;
    dtv_relay::Roles roles;
    std::set<int> permanent;
    std::optional<std::vector<int>> detector_list, sister_freq_ids;
    uint64_t bundle_hash;
    dtv_relay::Params params;
    int port;
    bool multicast;
    std::string group_base, interface;

    // set at the first frame
    std::unique_ptr<dtv_relay::Receiver> receiver;
    std::vector<int> coarse_freq;
    std::map<int, int> bound; ///< local pilots: channel -> local index
    int64_t epoch = 0;
    std::deque<Local> waiting;
    std::vector<int> sockets;
    std::thread network;
    std::atomic<bool> network_stop{false};

    bool shadow;

    /// Frames of the record file being filled, all of one epoch.
    struct Record {
        int64_t epoch = 0;
        std::vector<int64_t> seq;
        std::vector<uint8_t> codes;
        std::vector<double> t_write, t_release, t_deadline, t_arrival, t_decision;
    };
    /// A record file waiting for the writer: its name, the name to use if that one is taken,
    /// and its arrays.
    struct Batch {
        std::string path, path_if_taken;
        std::vector<dtv_relay::NpyArray> arrays;
    };
    /// Record files that may wait for the writer; a further one is dropped.
    static constexpr size_t max_batches = 4;
    std::string record_dir, record_name;
    size_t record_frames;
    /// UNIX time in ns when the stage opened the relay, which identifies the run in the records
    int64_t run = 0;
    Record rec;
    std::thread writer;
    std::mutex batches_mutex;
    std::condition_variable batches_cond;
    std::deque<Batch> batches;
    bool writer_stop = false;

    std::string enabled_config_path;
    /// Whether the rules apply, by frame start time
    N2::SwitchSchedule enabled_switch{true};
    bool enabled_config_read = false;

    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& released_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& refused_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& alarm_metric;
    kotekan::prometheus::Counter& late_metric;
    kotekan::prometheus::Counter& overdue_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& record_error_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& link_down_metric;
    kotekan::prometheus::Gauge& waiting_metric;
    uint64_t late_reported = 0, overdue_reported = 0;
};

#endif
