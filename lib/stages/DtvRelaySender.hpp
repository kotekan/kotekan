/**
 * @file
 * @brief The sender of the DTV sister-channel bit relay.
 *  - DtvRelaySender : public kotekan::Stage
 */
#ifndef DTV_RELAY_SENDER_HPP
#define DTV_RELAY_SENDER_HPP

#include "Config.hpp"
#include "DtvRelayMessages.hpp"
#include "Stage.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "prometheusMetrics.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <netinet/in.h>
#include <set>
#include <string>
#include <utility>
#include <vector>

/**
 * @class DtvRelaySender
 * @brief Sends the keep bit of each local relayed pilot to the nodes that hold its sister bins.
 *
 * For each detector frame, the stage decides the dtv_stat row [n_peak, d_rho] of every relayed
 * pilot bound on this node at the channel's fixed word with pilotproxy_v3_keep, as DtvRfiMask
 * does: keep, flag, or no decision for an untested row or d_rho = 0. It sends one 32-byte packet
 * per pilot channel (dtv_relay::encode), carrying the decision of the frame and of the frame
 * before, to the channel's UDP multicast group or, without multicast, to a fan-out list. The
 * frame is released as soon as its rows are copied. The send never blocks: a packet the socket
 * cannot take at once is dropped and counted, and the receivers' gap rule handles it. A node
 * with no relayed pilot sends nothing.
 *
 * The decisions do not depend on /dtv_mask_enabled; the receivers apply the switch.
 *
 * @buffer stat_buf  The detector's statistic, as DtvRfiMask reads it. The stage only consumes it.
 *         @buffer_format   NDArray uint64 [1, F, 2] or [F, 2], rows [n_peak, d_rho], one frame
 *                          of N_f samples
 *         @buffer_metadata chordMetadata
 *
 * @conf relay_instrument        String. "pathfinder" or "chime_upgrade".
 * @conf pilot_profiles_path     String. pilot_profiles.json of the runtime bundle.
 * @conf relay_bundle_hash       String. The bundle hash carried by every packet, hex. The stage
 *       stops unless pilot_profiles.json and the weights.bin beside it hash to this value
 *       (dtv_relay::bundle_hash).
 * @conf relay_permanent_freq_ids List of int. P, the cluster-wide permanent list (default []).
 * @conf relay_mask_control      Bool. Relay the control, channel 37, like a calibrated channel
 *       (default false). Set it with DtvRfiMask's mask_control, on every node.
 *       A channel whose pilot is in P is masked outright and not sent.
 * @conf relay_port              Int. UDP port of the packets.
 * @conf relay_multicast         Bool. Send to one group per channel (default true).
 * @conf relay_group_base        String. Group of channel c is this address plus c
 *       (default 239.77.0.0).
 * @conf relay_fanout            Object. Without multicast, the destinations of each channel:
 *       {"<channel>": ["host" or "host:port", ...]}; the port defaults to relay_port.
 * @conf relay_interface         String. Local address of the relay interface; 0.0.0.0
 *       (the default) lets the kernel choose.
 * @conf relay_ttl               Int. Multicast TTL (default 1). Multicast also loops back to
 *       this host, for a receiver on the other half of the node.
 *
 * @par Metrics
 * @metric kotekan_dtvrelaysender_decisions_total{channel, decision}
 *         Frames decided, by decision: keep, flag, no_decision.
 * @metric kotekan_dtvrelaysender_sent_packets_total{channel}
 *         Packets the socket took, one per destination.
 * @metric kotekan_dtvrelaysender_send_errors_total{channel, reason}
 *         Packets dropped at the send: would_block, no_buffers, unreachable or other.
 */
class DtvRelaySender : public kotekan::Stage {
public:
    DtvRelaySender(kotekan::Config& config, const std::string& unique_name,
                   kotekan::bufferContainer& buffer_container);
    ~DtvRelaySender() override;
    void main_thread() override;

private:
    void open_relay(const std::vector<int>& freq);
    void send(int c, const std::array<uint8_t, dtv_relay::PACKET_SIZE>& raw);

    Buffer* stat_buf;
    int instrument;
    dtv_relay::Roles roles;
    uint64_t bundle_hash;
    int port, ttl;
    bool multicast;
    std::string group_base, interface;
    std::map<int, std::vector<std::string>> fanout;

    // set at the first frame
    std::vector<int> coarse_freq;
    std::map<int, int> bound; ///< local pilots: channel -> local index
    std::map<int, std::vector<sockaddr_in>> dest;
    int64_t epoch = 0;
    std::map<int, std::pair<int64_t, uint8_t>> prev; ///< (frame, decision) last sent
    int sock = -1;
    std::set<std::pair<int, std::string>> warned;

    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& decision_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& sent_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& error_metric;
};

#endif
