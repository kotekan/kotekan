/**
 * @file
 * @brief The packet of the DTV sister-channel bit relay, and the channel roles of a bundle,
 * shared by the sender and the receiver. relay/messages.py of dtv-relay is the reference.
 */
#ifndef DTV_RELAY_MESSAGES_HPP
#define DTV_RELAY_MESSAGES_HPP

#include "json.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace dtv_relay {

constexpr uint16_t MAGIC = 0x4D52;
constexpr uint8_t VERSION = 3;
constexpr int CHIME_UPGRADE = 1, PATHFINDER = 2;
constexpr int FIRST_CHANNEL = 14, CONTROL_CHANNEL = 37;
constexpr size_t PACKET_SIZE = 32;
/// Linux net.ipv4.igmp_max_memberships defaults to 20 groups per socket
constexpr size_t GROUPS_PER_SOCKET = 20;
/// Linux IP_MULTICAST_ALL: 0 delivers only the groups a socket joined
constexpr int MULTICAST_ALL = 49;
/// T_f, the frame period on both instruments, in seconds
constexpr double FRAME_SECONDS = 0.04194304;

/// The detector's statistic [n_peak, d_rho] of a frame it did not test.
constexpr uint64_t UNTESTED_N_PEAK = 0, UNTESTED_D_RHO = std::numeric_limits<uint64_t>::max();

/// pilotproxy_v3_keep (pilotproxy_decision.h): 1 keeps, 0 flags, -1 when d_rho = 0.
int keep(uint64_t n_peak, uint64_t d_rho, uint64_t word);
/// The pilot node's decision of one dtv_stat row at its channel's fixed word: KEEP, FLAG, or
/// NO_DECISION when the row is untested or d_rho = 0.
uint8_t decide(uint64_t n_peak, uint64_t d_rho, uint64_t word);

/// A decision, two bits per frame in the packet. NONE claims nothing; NO_DECISION: the
/// detector did not test the frame.
enum Decision : uint8_t { NONE = 0, NO_DECISION = 1, FLAG = 2, KEEP = 3 };

/// Release codes per (frame, channel) and per (frame, bin): bits 0 to 3 the code, bit 7 the
/// reject bit.
enum Code : uint8_t {
    NOT_RELAYED = 1,
    KEPT,
    DTV,
    UNDECIDED,
    GAP,
    TIMEOUT,
    QUEUE_END,
    LINK_DOWN,
    EPOCH,
    OFF,
    MASKED
};
constexpr uint8_t REJECT_BIT = 0x80;

/// The metric label of a code (the reject bit is ignored).
std::string code_name(uint8_t code);

/// N_f, samples per frame: 8192 on the Pathfinder, 16384 on the CHIME upgrade.
int64_t frame_length(int instrument);

/// The version 3 packet: 32 bytes, big-endian.
struct Packet {
    int instrument = 0;
    int channel = 0;
    int64_t epoch = 0;
    uint64_t s = 0; ///< FPGA sequence of the first sample of the frame
    uint64_t bundle_hash = 0;
    uint8_t this_frame = NONE; ///< decision of frame s
    uint8_t prev_frame = NONE; ///< decision of frame s - N_f
    bool operator==(const Packet& o) const;
};

std::array<uint8_t, PACKET_SIZE> encode(const Packet& p);
/// The packet, or nothing when the format check fails.
std::optional<Packet> decode(const uint8_t* data, size_t size);

/// What a bundle and the permanent list P make of each channel, the same on every node.
struct Roles {
    std::map<int, uint64_t> words; ///< relayed channels and the fixed word of each
    std::set<int> masked;          ///< channels masked outright: their pilot bin is in P
    std::map<int, int> pilots;     ///< receiver_channel_id of each pilot the detector binds
};

/// Roles of a fine_decision_v3 bundle (pilot_profiles.json) under P. The control, channel 37,
/// is treated like a calibrated channel with mask_control; otherwise it is bound but neither
/// relayed nor masked. Throws std::invalid_argument on a bundle the detector refuses, and on a
/// physical_channel or receiver_channel_id that is not a JSON integer.
Roles bundle_roles(const nlohmann::json& pilot_profiles, const std::set<int>& permanent,
                   bool mask_control = false);

/// Every channel 14 to 37 whose 6 MHz interval overlaps the bin, in exact arithmetic.
std::vector<int> bin_channels(int instrument, int coarse_freq);
/// Relayed channels with bins on a node, in order.
std::vector<int> local_channels(int instrument, const Roles& roles,
                                const std::vector<int>& coarse_freq);
/// Local index of each relayed pilot bound on a node, by channel. Throws std::invalid_argument
/// when coarse_freq lists a freq more than once.
std::map<int, int> bound_pilots(const Roles& roles, const std::vector<int>& coarse_freq);
/// relay_bundle_hash of an installed bundle: the first 8 bytes, big-endian, of SHA-256 over
/// pilot_profiles.json then weights.bin. Throws std::runtime_error when a file cannot be read.
uint64_t bundle_hash(const std::string& profiles_path, const std::string& weights_path);
/// relay_bundle_hash as the config gives it, hex. Throws std::invalid_argument.
uint64_t parse_bundle_hash(const std::string& text);

/// The multicast group of channel c: the base address plus c.
std::string group(int c, const std::string& base = "239.77.0.0");
} // namespace dtv_relay

#endif
