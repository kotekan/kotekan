#include "DtvRelayMessages.hpp"

#include "pilotproxy_decision.h" // for pilotproxy_v3_keep

#include <algorithm>
#include <arpa/inet.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <netinet/in.h>
#ifdef WITH_SSL
#include <openssl/evp.h> // for EVP_Digest, EVP_sha256
#endif
#include <stdexcept>

namespace dtv_relay {

namespace {

void put_be(uint8_t* out, uint64_t value, int bytes) {
    for (int i = bytes - 1; i >= 0; --i, value >>= 8)
        out[i] = value & 0xFF;
}

uint64_t get_be(const uint8_t* in, int bytes) {
    uint64_t value = 0;
    for (int i = 0; i < bytes; ++i)
        value = value << 8 | in[i];
    return value;
}


} // namespace

std::string code_name(uint8_t code) {
    static const char* names[] = {"",    "not_relayed", "kept",      "dtv",       "no_decision",
                                  "gap", "timeout",     "queue_end", "link_down", "epoch",
                                  "off", "masked"};
    code &= 0x0F;
    return code <= MASKED ? names[code] : std::to_string(code);
}

int64_t frame_length(int instrument) {
    if (instrument == PATHFINDER)
        return 8192;
    if (instrument == CHIME_UPGRADE)
        return 16384;
    throw std::invalid_argument("unknown instrument " + std::to_string(instrument));
}

int keep(uint64_t n_peak, uint64_t d_rho, uint64_t word) {
    return pilotproxy_v3_keep(n_peak, d_rho, word);
}

uint8_t decide(uint64_t n_peak, uint64_t d_rho, uint64_t word) {
    if (n_peak == UNTESTED_N_PEAK && d_rho == UNTESTED_D_RHO)
        return NO_DECISION;
    const int k = keep(n_peak, d_rho, word);
    return k < 0 ? NO_DECISION : k ? KEEP : FLAG;
}

bool Packet::operator==(const Packet& o) const {
    return instrument == o.instrument && channel == o.channel && epoch == o.epoch && s == o.s
           && bundle_hash == o.bundle_hash && this_frame == o.this_frame
           && prev_frame == o.prev_frame;
}

std::array<uint8_t, PACKET_SIZE> encode(const Packet& p) {
    std::array<uint8_t, PACKET_SIZE> raw{};
    put_be(&raw[0], MAGIC, 2);
    raw[2] = VERSION;
    raw[3] = p.instrument;
    raw[4] = p.channel;
    raw[5] = p.this_frame | p.prev_frame << 2;
    put_be(&raw[8], static_cast<uint64_t>(p.epoch), 8);
    put_be(&raw[16], p.s, 8);
    put_be(&raw[24], p.bundle_hash, 8);
    return raw;
}

std::optional<Packet> decode(const uint8_t* data, size_t size) {
    if (size != PACKET_SIZE)
        return std::nullopt;
    Packet p;
    p.instrument = data[3];
    p.channel = data[4];
    const uint8_t bits = data[5];
    p.epoch = static_cast<int64_t>(get_be(&data[8], 8));
    p.s = get_be(&data[16], 8);
    p.bundle_hash = get_be(&data[24], 8);
    if (get_be(&data[0], 2) != MAGIC || data[2] != VERSION
        || (p.instrument != PATHFINDER && p.instrument != CHIME_UPGRADE) || bits >> 4
        || get_be(&data[6], 2) || p.channel < FIRST_CHANNEL || p.channel > CONTROL_CHANNEL
        || p.s % frame_length(p.instrument))
        return std::nullopt;
    p.this_frame = bits & 3;
    p.prev_frame = bits >> 2 & 3;
    return p;
}

namespace {

/// A bundle field that must be a JSON integer: a fraction or a string is refused, not rounded.
int integer(const nlohmann::json& value, const std::string& name) {
    if (!value.is_number_integer() || value.get<int64_t>() < std::numeric_limits<int>::min()
        || value.get<int64_t>() > std::numeric_limits<int>::max())
        throw std::invalid_argument(name + " must be an integer, not " + value.dump());
    return value.get<int>();
}

} // namespace

Roles bundle_roles(const nlohmann::json& pilot_profiles, const std::set<int>& permanent,
                   bool mask_control) {
    Roles roles;
    std::set<int> channels, receivers;
    if (!pilot_profiles.contains("profiles"))
        return roles;
    for (const auto& row : pilot_profiles.at("profiles")) {
        const int c = integer(row.at("physical_channel"), "physical_channel");
        const nlohmann::json cal = row.value("fine_calibration", nlohmann::json::object());
        const std::string name = "channel " + std::to_string(c);
        if (c < FIRST_CHANNEL || c > CONTROL_CHANNEL)
            throw std::invalid_argument(name + " is outside 14 to 37");
        const std::string status = cal.value("status", "");
        const bool has_rid =
            row.contains("receiver_channel_id") && !row.at("receiver_channel_id").is_null();
        const int rid =
            has_rid ? integer(row.at("receiver_channel_id"), name + " receiver_channel_id") : -1;
        if (channels.count(c) || (has_rid && receivers.count(rid)))
            throw std::invalid_argument(
                name + ": a physical_channel or receiver_channel_id is in the bundle twice");
        if ((c == CONTROL_CHANNEL) != (status == "control"))
            throw std::invalid_argument(name + " is " + status
                                        + ": channel 37, and only 37, is the control");
        channels.insert(c);
        if (has_rid)
            receivers.insert(rid);
        const bool relayed = c != CONTROL_CHANNEL || mask_control;
        if (has_rid && permanent.count(rid)) {
            if (relayed)
                roles.masked.insert(c);
            continue;
        }
        if (status != "calibrated" && status != "control")
            throw std::invalid_argument(name + " is " + status
                                        + ": remove it from the bundle or put its pilot in P");
        if (!has_rid)
            throw std::invalid_argument(
                name + " has no receiver_channel_id, so no detector can bind it");
        roles.pilots[c] = rid;
        if (!relayed)
            continue;
        if (cal.value("decision_version", "") != "fine_decision_v3")
            throw std::invalid_argument(name + " is not fine_decision_v3, which the relay needs");
        const auto& word = cal.contains("power_limit_multiplier_q16")
                               ? cal.at("power_limit_multiplier_q16")
                               : cal.at("cfar_multiplier_q16");
        if (!word.is_number_integer() || (!word.is_number_unsigned() && word.get<int64_t>() <= 0)
            || word.get<uint64_t>() == 0)
            throw std::invalid_argument(name + " word must be in [1, 2**64 - 1]");
        roles.words[c] = word.get<uint64_t>();
    }
    return roles;
}

std::vector<int> bin_channels(int instrument, int coarse_freq) {
    // in units of 1/512 MHz: Pathfinder bins are 100 wide at 100 k, CHIME bins 200 wide at
    // 800 MHz - 200 f; channel c spans [470 + 6 (c - 14), 470 + 6 (c - 13)) MHz
    int64_t lo, hi;
    if (instrument == PATHFINDER) {
        lo = 100 * int64_t(coarse_freq) - 50;
        hi = lo + 100;
    } else if (instrument == CHIME_UPGRADE) {
        lo = 800 * 512 - 200 * int64_t(coarse_freq) - 100;
        hi = lo + 200;
    } else {
        throw std::invalid_argument("unknown instrument " + std::to_string(instrument));
    }
    std::vector<int> out;
    for (int c = FIRST_CHANNEL; c <= CONTROL_CHANNEL; ++c)
        if ((470 + 6 * (c - 14)) * 512 < hi && lo < (470 + 6 * (c - 13)) * 512)
            out.push_back(c);
    return out;
}

std::vector<int> local_channels(int instrument, const Roles& roles,
                                const std::vector<int>& coarse_freq) {
    std::set<int> out;
    for (const int k : coarse_freq)
        for (const int c : bin_channels(instrument, k))
            if (roles.words.count(c))
                out.insert(c);
    return {out.begin(), out.end()};
}

std::map<int, int> bound_pilots(const Roles& roles, const std::vector<int>& coarse_freq) {
    // a pilot's dtv_stat row would depend on which copy of its freq is taken
    for (auto it = coarse_freq.begin(); it != coarse_freq.end(); ++it)
        if (std::find(it + 1, coarse_freq.end(), *it) != coarse_freq.end())
            throw std::invalid_argument("coarse_freq lists freq " + std::to_string(*it)
                                        + " more than once");
    std::map<int, int> out;
    for (const auto& [c, rid] : roles.pilots) {
        const auto it = std::find(coarse_freq.begin(), coarse_freq.end(), rid);
        if (it != coarse_freq.end() && roles.words.count(c))
            out[c] = it - coarse_freq.begin();
    }
    return out;
}

uint64_t bundle_hash(const std::string& profiles_path, const std::string& weights_path) {
    std::string bytes;
    for (const auto& path : {profiles_path, weights_path}) {
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot read " + path);
        bytes.append(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    }
#ifdef WITH_SSL
    unsigned char digest[EVP_MAX_MD_SIZE];
    if (!EVP_Digest(bytes.data(), bytes.size(), digest, nullptr, EVP_sha256(), nullptr))
        throw std::runtime_error("SHA-256 failed");
    return get_be(digest, 8);
#else
    throw std::runtime_error("Kotekan was built without OpenSSL, so the bundle cannot be hashed");
#endif
}

uint64_t parse_bundle_hash(const std::string& text) {
    size_t used = 0;
    uint64_t hash = 0;
    try {
        hash = std::stoull(text, &used, 16);
    } catch (const std::exception&) {
        used = std::string::npos;
    }
    if (used != text.size())
        throw std::invalid_argument("relay_bundle_hash \"" + text + "\" is not a hex number");
    return hash;
}

std::string group(int c, const std::string& base) {
    in_addr addr{};
    if (inet_pton(AF_INET, base.c_str(), &addr) != 1)
        throw std::invalid_argument("bad group base " + base);
    addr.s_addr = htonl(ntohl(addr.s_addr) + c);
    char out[INET_ADDRSTRLEN];
    inet_ntop(AF_INET, &addr, out, sizeof(out));
    return out;
}
} // namespace dtv_relay
