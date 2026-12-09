#include "DtvRelayReceiver.hpp"

#include "N2Util.hpp"
#include "NDArray.hpp"
#include "StageFactory.hpp"
#include "Telescope.hpp"
#include "configUpdater.hpp"
#include "kotekanLogging.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <netinet/in.h>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace dtv_relay {

namespace {

const std::set<uint8_t> RULES = {GAP, TIMEOUT, QUEUE_END, LINK_DOWN}; // masks without a decision

uint8_t code_of(uint8_t decision) {
    switch (decision) {
        case KEEP:
            return KEPT;
        case FLAG:
            return DTV | REJECT_BIT;
        case NO_DECISION:
            return UNDECIDED | REJECT_BIT;
        default:
            return GAP | REJECT_BIT;
    }
}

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

void check_params(const Params& p) {
    std::string broken;
    const std::pair<const char*, bool> rules[] = {{"1 <= spare < C", 1 <= p.spare && p.spare < p.c},
                                                  {"timeout >= 0", p.timeout >= 0},
                                                  {"K >= 2", p.k >= 2},
                                                  {"F >= 0", p.ahead >= 0},
                                                  {"alarm > 0", p.alarm > 0}};
    for (const auto& [rule, ok] : rules)
        if (!ok)
            broken += (broken.empty() ? "" : "; ") + std::string(rule);
    if (!broken.empty())
        throw std::invalid_argument("relay parameters break " + broken);
}

Roles bundle_roles(const nlohmann::json& pilot_profiles, const std::set<int>& permanent) {
    Roles roles;
    std::set<int> channels, receivers;
    if (!pilot_profiles.contains("profiles"))
        return roles;
    for (const auto& row : pilot_profiles.at("profiles")) {
        const int c = row.at("physical_channel").get<int>();
        const nlohmann::json cal = row.value("fine_calibration", nlohmann::json::object());
        const std::string name = "channel " + std::to_string(c);
        if (c < FIRST_CHANNEL || c > CONTROL_CHANNEL)
            throw std::invalid_argument(name + " is outside 14 to 37");
        const std::string status = cal.value("status", "");
        const bool has_rid =
            row.contains("receiver_channel_id") && !row.at("receiver_channel_id").is_null();
        const int rid = has_rid ? row.at("receiver_channel_id").get<int>() : -1;
        if (channels.count(c) || (has_rid && receivers.count(rid)))
            throw std::invalid_argument(
                name + ": a physical_channel or receiver_channel_id is in the bundle twice");
        if ((c == CONTROL_CHANNEL) != (status == "control"))
            throw std::invalid_argument(name + " is " + status
                                        + ": channel 37, and only 37, is the control");
        channels.insert(c);
        if (has_rid)
            receivers.insert(rid);
        if (has_rid && permanent.count(rid)) {
            if (c != CONTROL_CHANNEL)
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
        if (c == CONTROL_CHANNEL)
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
    std::map<int, int> out;
    for (const auto& [c, rid] : roles.pilots) {
        const auto it = std::find(coarse_freq.begin(), coarse_freq.end(), rid);
        if (it != coarse_freq.end() && roles.words.count(c))
            out[c] = it - coarse_freq.begin();
    }
    return out;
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

bool Receiver::Frame::pending() const {
    for (const auto& [c, code] : state)
        if (code == PENDING)
            return true;
    return false;
}

Receiver::Receiver(int instrument, int64_t epoch, std::vector<int> coarse_freq, Roles roles,
                   uint64_t bundle_hash, std::set<int> permanent, Params params, Mode mode,
                   double period, const std::vector<int>* detector_list) :
    instrument_(instrument), epoch_(epoch), bundle_hash_(bundle_hash),
    n_f_(frame_length(instrument)), period_(period), coarse_freq_(std::move(coarse_freq)),
    roles_(std::move(roles)), permanent_(std::move(permanent)), params_(params), mode_(mode) {
    check_params(params_);
    if (detector_list) {
        // the detector refuses bins it does not hold, so its list is P on this node's bins
        std::set<int> want, got(detector_list->begin(), detector_list->end());
        for (const int k : coarse_freq_)
            if (permanent_.count(k))
                want.insert(k);
        if (want != got)
            throw std::invalid_argument("detector permanent_mask_freq_ids differ from P on this "
                                        "node's bins");
    }
    for (const int k : coarse_freq_)
        bins_.push_back(bin_channels(instrument_, k));
    local_ = local_channels(instrument_, roles_, coarse_freq_);
    reset();
}

void Receiver::reset() {
    queue_.clear();
    early_.clear();
    heard_.clear();
    alarmed_.clear();
    masked_.clear();
    newest_.reset();
    for (const int c : local_) {
        latest_[c].reset();
        silent_[c] = 0;
        down_[c].reset();
    }
}

uint8_t Receiver::off() const {
    return OFF | (mode_ == Mode::mask ? REJECT_BIT : 0);
}

void Receiver::set_mode(Mode mode, double now) {
    std::lock_guard<std::mutex> lock(lock_);
    mode_ = mode;
    if (mode != Mode::wait) {
        for (auto& fr : queue_)
            for (auto& [c, code] : fr.state)
                if (code == PENDING)
                    code = off();
        release(now);
    }
}

void Receiver::set_epoch(int64_t epoch, double now) {
    std::lock_guard<std::mutex> lock(lock_);
    for (auto& fr : queue_)
        for (auto& [c, code] : fr.state)
            if (code == PENDING)
                code = EPOCH | REJECT_BIT;
    for (const auto& fr : queue_)
        emit(fr, now);
    epoch_ = epoch;
    reset();
}

void Receiver::write(uint64_t s, double now) {
    std::lock_guard<std::mutex> lock(lock_);
    const int64_t f = s / n_f_;
    if (newest_ && f <= *newest_)
        throw std::invalid_argument("frame " + std::to_string(f) + " written after "
                                    + std::to_string(*newest_));
    for (const int c : local_) {
        silent_[c] = heard_.count(c) ? 0 : silent_[c] + 1;
        // link-down: frames still wait out their timeout, then count as link-down
        if (silent_[c] >= params_.k && !down_[c])
            down_[c] = now;
    }
    heard_.clear();
    check_alarms(now);
    Frame fr{f,
             now,
             params_.timeout > 0 ? now + params_.timeout * period_
                                 : std::numeric_limits<double>::infinity(),
             {}};
    for (const int c : local_)
        fr.state[c] = initial(c, f);
    for (auto it = early_.begin(); it != early_.end();)
        it = it->first.second <= f ? early_.erase(it) : std::next(it);
    for (auto it = masked_.begin(); it != masked_.end();)
        it = it->second <= f - 8 ? masked_.erase(it) : std::next(it);
    queue_.push_back(fr);
    newest_ = f;
    release(now);
}

int Receiver::initial(int c, int64_t f) {
    if (mode_ != Mode::wait)
        return off();
    const auto it = early_.find({c, f});
    if (it != early_.end())
        return code_of(it->second);
    if (latest_[c] && *latest_[c] >= f + 2)
        return GAP | REJECT_BIT; // the packets that carry f have passed
    return PENDING;
}

void Receiver::queue_end(double now) {
    std::lock_guard<std::mutex> lock(lock_);
    if (queue_.empty())
        return;
    Frame old = queue_.front();
    queue_.pop_front();
    for (auto& [c, code] : old.state)
        if (code == PENDING)
            code = QUEUE_END | REJECT_BIT;
    emit(old, now);
    release(now);
}

void Receiver::poll(double now) {
    std::lock_guard<std::mutex> lock(lock_);
    for (auto& fr : queue_)
        if (fr.deadline <= now)
            for (auto& [c, code] : fr.state)
                if (code == PENDING)
                    code = (down_[c] ? LINK_DOWN : TIMEOUT) | REJECT_BIT;
    check_alarms(now);
    release(now);
}

void Receiver::check_alarms(double now) {
    for (const auto& [c, since] : down_)
        if (since && !alarmed_.count(c) && now - *since >= params_.alarm) {
            alarmed_.insert(c);
            alarms_.push_back({c, now - *since});
        }
}

std::string Receiver::packet(const uint8_t* raw, size_t size, double now) {
    const auto p = decode(raw, size);
    std::lock_guard<std::mutex> lock(lock_);
    if (!p) {
        refused_["format"]++;
        return "format";
    }
    return accept_locked(*p, now);
}

std::string Receiver::accept(const Packet& p, double now) {
    std::lock_guard<std::mutex> lock(lock_);
    return accept_locked(p, now);
}

std::string Receiver::accept_locked(const Packet& p, double now) {
    std::string reason;
    if (p.instrument != instrument_ || p.epoch != epoch_)
        reason = "epoch";
    else if (p.bundle_hash != bundle_hash_)
        reason = "hash";
    else if (!std::count(local_.begin(), local_.end(), p.channel))
        reason = "channel";
    else if (!newest_ || int64_t(p.s / n_f_) > *newest_ + params_.ahead)
        reason = "ahead"; // names a frame too far past this node's clock
    if (!reason.empty()) {
        refused_[reason]++;
        return reason;
    }
    const int c = p.channel;
    const int64_t f = p.s / n_f_;
    heard_.insert(c);
    silent_[c] = 0;
    if (down_[c]) {
        down_[c].reset(); // any packet ends link-down
        alarmed_.erase(c);
    }
    if (mode_ != Mode::wait)
        return "";
    latest_[c] = latest_[c] ? std::max(*latest_[c], f) : f;
    decide(c, f, p.this_frame);
    decide(c, f - 1, p.prev_frame);
    for (auto& fr : queue_) // gap rule: no later packet can carry these frames
        if (fr.f <= f - 2 && fr.state[c] == PENDING)
            fr.state[c] = GAP | REJECT_BIT;
    release(now);
    return "";
}

void Receiver::decide(int c, int64_t f, uint8_t decision) {
    if (f > *newest_) {
        early_.emplace(std::make_pair(c, f), decision); // the first decision for a frame is used
        return;
    }
    for (auto& fr : queue_) {
        if (fr.f == f) {
            if (fr.state[c] == PENDING) {
                fr.state[c] = code_of(decision); // NONE masks: nothing else carries f
                return;
            }
            break;
        }
    }
    if (decision != NONE && masked_.erase({c, f}))
        late_++; // the frame stays masked
}

void Receiver::release(double now) {
    while (!queue_.empty() && !queue_.front().pending()) {
        emit(queue_.front(), now);
        queue_.pop_front();
    }
}

void Receiver::emit(const Frame& fr, double now) {
    Release out{fr.f, {}, fr.t, now};
    for (const auto& [c, code] : fr.state) {
        const uint8_t base = code & 0x0F;
        if (RULES.count(base))
            masked_.insert({c, fr.f});
        counts_[base]++;
        by_channel_[{c, base}]++;
        out.codes[c] = code;
    }
    released_.push_back(out);
}

std::vector<uint8_t> Receiver::decision_frame(const std::map<int, uint8_t>& codes) const {
    std::vector<uint8_t> row;
    for (size_t i = 0; i < coarse_freq_.size(); ++i) {
        const auto& channels = bins_[i];
        bool masked = permanent_.count(coarse_freq_[i]);
        for (const int c : channels)
            masked = masked || roles_.masked.count(c);
        if (masked) {
            row.push_back(MASKED | REJECT_BIT);
            continue;
        }
        std::optional<uint8_t> first, reject;
        for (const int c : channels) {
            const auto it = codes.find(c);
            if (it == codes.end())
                continue;
            if (!first)
                first = it->second;
            if (!reject && it->second & REJECT_BIT)
                reject = it->second;
        }
        row.push_back(reject ? *reject : first ? *first : uint8_t(NOT_RELAYED));
    }
    return row;
}

std::vector<Receiver::Release> Receiver::take_released() {
    std::lock_guard<std::mutex> lock(lock_);
    return std::exchange(released_, {});
}

std::vector<Receiver::Alarm> Receiver::take_alarms() {
    std::lock_guard<std::mutex> lock(lock_);
    return std::exchange(alarms_, {});
}

size_t Receiver::queue_size() {
    std::lock_guard<std::mutex> lock(lock_);
    return queue_.size();
}

std::set<int> Receiver::link_down() {
    std::lock_guard<std::mutex> lock(lock_);
    std::set<int> out;
    for (const auto& [c, since] : down_)
        if (since)
            out.insert(c);
    return out;
}

std::map<uint8_t, uint64_t> Receiver::counts() {
    std::lock_guard<std::mutex> lock(lock_);
    return counts_;
}

std::map<std::pair<int, uint8_t>, uint64_t> Receiver::by_channel() {
    std::lock_guard<std::mutex> lock(lock_);
    return by_channel_;
}

std::map<std::string, uint64_t> Receiver::refused() {
    std::lock_guard<std::mutex> lock(lock_);
    return refused_;
}

uint64_t Receiver::late() {
    std::lock_guard<std::mutex> lock(lock_);
    return late_;
}

size_t Receiver::early_size() {
    std::lock_guard<std::mutex> lock(lock_);
    return early_.size();
}

Mode Receiver::mode() {
    std::lock_guard<std::mutex> lock(lock_);
    return mode_;
}

} // namespace dtv_relay

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(DtvRelayReceiver);

namespace {

double monotonic_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

} // namespace

DtvRelayReceiver::DtvRelayReceiver(Config& config, const std::string& unique_name,
                                   bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&DtvRelayReceiver::main_thread, this)),
    in_buf(get_buffer("in_dtv_gate_buf")), out_buf(get_buffer("out_dtv_gate_buf")),
    corr_buf(get_buffer("corr_buf")),
    released_metric(Metrics::instance().add_counter("kotekan_dtvrelayreceiver_released_total",
                                                    unique_name, {"channel", "code"})),
    refused_metric(Metrics::instance().add_counter("kotekan_dtvrelayreceiver_refused_packets_total",
                                                   unique_name, {"reason"})),
    alarm_metric(Metrics::instance().add_counter("kotekan_dtvrelayreceiver_link_down_alarms_total",
                                                 unique_name, {"channel"})),
    late_metric(Metrics::instance().add_counter("kotekan_dtvrelayreceiver_late_decisions_total",
                                                unique_name)),
    link_down_metric(Metrics::instance().add_gauge("kotekan_dtvrelayreceiver_link_down",
                                                   unique_name, {"channel"})),
    waiting_metric(
        Metrics::instance().add_gauge("kotekan_dtvrelayreceiver_waiting_frames", unique_name)) {
    in_buf->register_consumer(unique_name);
    out_buf->register_producer(unique_name);

    gate_desc = in_buf->require_frame_desc<kotekan::GenericNDArray>();
    if (gate_desc->get_value_datatype() != kotekan::uint8 || gate_desc->get_rank() != 2
        || gate_desc->get_quantity_name() != kotekan::Symbol("dtv_gate")
        || gate_desc->get_extent(0) <= 0 || gate_desc->get_extent(1) <= 0)
        FATAL_ERROR("DtvRelayReceiver in_dtv_gate_buf {:s} must be uint8 dtv_gate [T, F]",
                    in_buf->buffer_name);
    out_buf->ensure_frame_desc(gate_desc);

    const auto name = config.get<std::string>(unique_name, "relay_instrument");
    if (name == "pathfinder")
        instrument = dtv_relay::PATHFINDER;
    else if (name == "chime_upgrade")
        instrument = dtv_relay::CHIME_UPGRADE;
    else
        FATAL_ERROR("DtvRelayReceiver relay_instrument must be pathfinder or chime_upgrade, not "
                    "{:s}",
                    name);
    if (gate_desc->get_extent(0) * gate_desc->get_dimscaling(0)
        != dtv_relay::frame_length(instrument))
        FATAL_ERROR("DtvRelayReceiver gate rows of {:d} ticks do not cover a frame of {:d}",
                    gate_desc->get_dimscaling(0), dtv_relay::frame_length(instrument));

    const auto p = config.get_default<std::vector<int>>(unique_name, "relay_permanent_freq_ids",
                                                        std::vector<int>{});
    permanent = std::set<int>(p.begin(), p.end());
    if (config.exists(unique_name, "detector_permanent_freq_ids"))
        detector_list = config.get<std::vector<int>>(unique_name, "detector_permanent_freq_ids");
    const auto path = config.get<std::string>(unique_name, "pilot_profiles_path");
    std::ifstream stream(path);
    if (!stream)
        FATAL_ERROR("DtvRelayReceiver cannot open {:s}", path);
    try {
        roles = dtv_relay::bundle_roles(nlohmann::json::parse(stream), permanent);
        bundle_hash =
            std::stoull(config.get<std::string>(unique_name, "relay_bundle_hash"), nullptr, 16);
    } catch (const std::exception& e) {
        FATAL_ERROR("DtvRelayReceiver: {:s}", e.what());
    }

    params.c = corr_buf->num_frames;
    params.spare = config.get_default<int>(unique_name, "spare_frames", 1);
    params.timeout = config.get_default<double>(unique_name, "timeout_frames", 2.0);
    params.k = config.get_default<int>(unique_name, "link_down_frames", 3);
    params.ahead = config.get_default<int>(unique_name, "ahead_frames", 2);
    params.alarm = config.get_default<double>(unique_name, "alarm_s", 1.0);
    try {
        dtv_relay::check_params(params);
    } catch (const std::exception& e) {
        FATAL_ERROR("DtvRelayReceiver: {:s} (C is the {:d} frames of {:s})", e.what(),
                    corr_buf->num_frames, corr_buf->buffer_name);
    }

    port = config.get<int>(unique_name, "relay_port");
    multicast = config.get_default<bool>(unique_name, "relay_multicast", true);
    group_base = config.get_default<std::string>(unique_name, "relay_group_base", "239.77.0.0");
    interface = config.get_default<std::string>(unique_name, "relay_interface", "0.0.0.0");

    enabled_config_path =
        config.get_default<std::string>(unique_name, "enabled_updatable_config", "");
    if (!enabled_config_path.empty())
        kotekan::configUpdater::instance().subscribe(
            enabled_config_path,
            std::bind(&DtvRelayReceiver::receive_enabled, this, std::placeholders::_1));
}

DtvRelayReceiver::~DtvRelayReceiver() {
    network_stop = true;
    if (network.joinable())
        network.join();
    for (const int s : sockets)
        close(s);
}

bool DtvRelayReceiver::receive_enabled(nlohmann::json& json) {
    // configUpdater passes the config value first, then each POST
    const bool posted = enabled_config_read;
    enabled_config_read = true;
    bool new_enabled;
    int64_t time_ns;
    try {
        new_enabled = json.at("enabled").get<bool>();
        time_ns = json.at("valid_at_time_ns").get<int64_t>();
    } catch (const std::exception& e) {
        WARN("Failed to read update to {:s}: {:s}", enabled_config_path, e.what());
        return false;
    }
    std::lock_guard<std::mutex> lock(enabled_mutex);
    if (!posted) {
        enabled = next_enabled = new_enabled;
        return true;
    }
    time_ns = N2::switch_time_ns(time_ns, N2::current_system_time_ns());
    json["valid_at_time_ns"] = time_ns;
    const auto& tel = Telescope::instance();
    next_enabled = new_enabled;
    next_enabled_valid_at_seq = time_ns < tel.to_time_ns(0) ? 0 : tel.to_seq(time_ns);
    return true;
}

void DtvRelayReceiver::open_relay(const std::vector<int>& freq) {
    coarse_freq = freq;
    epoch = Telescope::instance().to_time_ns(0);
    try {
        receiver = std::make_unique<dtv_relay::Receiver>(
            instrument, epoch, coarse_freq, roles, bundle_hash, permanent, params,
            dtv_relay::Mode::wait, dtv_relay::FRAME_SECONDS,
            detector_list ? &*detector_list : nullptr);
    } catch (const std::exception& e) {
        FATAL_ERROR("DtvRelayReceiver: {:s}", e.what());
    }
    bound = dtv_relay::bound_pilots(roles, coarse_freq);
    for (const int c : receiver->local())
        link_down_metric.labels({std::to_string(c)}).set(0);

    // the channels whose pilot is elsewhere come by the network
    std::vector<std::string> groups;
    for (const int c : receiver->local())
        if (!bound.count(c))
            groups.push_back(dtv_relay::group(c, group_base));
    in_addr local{};
    if (inet_pton(AF_INET, interface.c_str(), &local) != 1)
        FATAL_ERROR("DtvRelayReceiver relay_interface {:s} is not an IPv4 address", interface);
    const size_t n_sockets = multicast ? (groups.size() + dtv_relay::GROUPS_PER_SOCKET - 1)
                                             / dtv_relay::GROUPS_PER_SOCKET
                                       : 1;
    for (size_t i = 0; i < n_sockets; ++i) {
        const int s = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK, 0);
        const int one = 1, zero = 0, rcvbuf = 1 << 20;
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = multicast ? htonl(INADDR_ANY) : local.s_addr;
        if (s < 0 || setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one))
            || setsockopt(s, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf))
            || (multicast
                && setsockopt(s, IPPROTO_IP, dtv_relay::MULTICAST_ALL, &zero, sizeof(zero)))
            || bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)))
            FATAL_ERROR("DtvRelayReceiver cannot open the relay socket on port {:d}: {:s}", port,
                        strerror(errno));
        sockets.push_back(s);
        for (size_t g = i * dtv_relay::GROUPS_PER_SOCKET;
             multicast && g < std::min(groups.size(), (i + 1) * dtv_relay::GROUPS_PER_SOCKET);
             ++g) {
            ip_mreq mreq{};
            inet_pton(AF_INET, groups[g].c_str(), &mreq.imr_multiaddr);
            mreq.imr_interface = local;
            if (setsockopt(s, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mreq, sizeof(mreq)))
                FATAL_ERROR("DtvRelayReceiver cannot join {:s}: {:s}", groups[g], strerror(errno));
        }
    }
    INFO("DTV relay: {:d} local channels, {:d} with a local pilot, {:d} groups on {:d} sockets",
         receiver->local().size(), bound.size(), multicast ? groups.size() : 0, sockets.size());
    network = std::thread(&DtvRelayReceiver::network_loop, this);
}

void DtvRelayReceiver::network_loop() {
    std::vector<pollfd> fds;
    for (const int s : sockets)
        fds.push_back({s, POLLIN, 0});
    uint8_t raw[256];
    while (!network_stop) {
        if (poll(fds.data(), fds.size(), 200) <= 0)
            continue;
        for (const auto& fd : fds) {
            ssize_t n;
            while ((n = recv(fd.fd, raw, sizeof(raw), 0)) >= 0) {
                const auto reason = receiver->packet(raw, n, monotonic_seconds());
                if (!reason.empty())
                    refused_metric.labels({reason}).inc();
            }
        }
    }
}

void DtvRelayReceiver::take_frame(int frame_id, double now) {
    const auto meta = get_chord_metadata(in_buf, frame_id);
    meta->check_frame_desc(gate_desc);
    if (!meta->has_coarse_freq()
        || meta->get_coarse_freq().size() != size_t(gate_desc->get_extent(1)))
        FATAL_ERROR("DtvRelayReceiver frequency identity mismatch");
    const int64_t seq = meta->get_fpga_seq_num();
    if (!receiver) {
        open_relay(meta->get_coarse_freq());
    } else {
        if (meta->get_coarse_freq() != coarse_freq)
            FATAL_ERROR("DtvRelayReceiver coarse_freq changed");
        const int64_t e = Telescope::instance().to_time_ns(0);
        if (e != epoch) {
            receiver->set_epoch(e, now);
            epoch = e;
        }
    }
    {
        std::lock_guard<std::mutex> lock(enabled_mutex);
        if (seq >= next_enabled_valid_at_seq) {
            enabled = next_enabled;
            next_enabled_valid_at_seq = std::numeric_limits<int64_t>::max();
        }
        if (enabled != (receiver->mode() == dtv_relay::Mode::wait)) {
            INFO("DTV relay {:s} from seq {:d}", enabled ? "on" : "off", seq);
            receiver->set_mode(enabled ? dtv_relay::Mode::wait : dtv_relay::Mode::pass, now);
        }
    }
    const uint8_t* data = in_buf->frames[frame_id];
    Local local{seq / receiver->n_f(), receiver->mode() != dtv_relay::Mode::wait,
                std::vector<uint8_t>(data, data + in_buf->frame_size),
                std::make_shared<chordMetadata>()};
    local.meta->deepCopy(meta);
    waiting.push_back(std::move(local));
    try {
        receiver->write(seq, now);
    } catch (const std::exception& e) {
        FATAL_ERROR("DtvRelayReceiver: {:s}", e.what());
    }
    // the local feed: a pilot bin's gate byte decides its channel
    const int rows = gate_desc->get_extent(0), F = gate_desc->get_extent(1);
    for (const auto& [c, i] : bound) {
        bool keep = true;
        for (int t = 0; t < rows; ++t)
            keep = keep && data[t * F + i];
        dtv_relay::Packet p{instrument,     c,           epoch,
                            uint64_t(seq),  bundle_hash, keep ? dtv_relay::KEEP : dtv_relay::FLAG,
                            dtv_relay::NONE};
        receiver->accept(p, now);
    }
}

bool DtvRelayReceiver::emit(int& out_id) {
    const int rows = gate_desc->get_extent(0), F = gate_desc->get_extent(1);
    for (const auto& r : receiver->take_released()) {
        if (waiting.empty() || waiting.front().f != r.f)
            FATAL_ERROR("DtvRelayReceiver released frame {:d} out of order", r.f);
        const Local local = std::move(waiting.front());
        waiting.pop_front();
        for (const auto& [c, code] : r.codes)
            released_metric.labels({std::to_string(c), dtv_relay::code_name(code)}).inc();
        uint8_t* out = out_buf->wait_for_empty_frame(unique_name, out_id);
        if (!out)
            return false;
        std::memcpy(out, local.bytes.data(), local.bytes.size());
        if (!local.pass) {
            const auto row = receiver->decision_frame(r.codes);
            for (int t = 0; t < rows; ++t)
                for (int f = 0; f < F; ++f)
                    if (row[f] & dtv_relay::REJECT_BIT)
                        out[t * F + f] = 0;
        }
        out_buf->allocate_new_metadata_object(out_id);
        get_chord_metadata(out_buf, out_id)->deepCopy(local.meta);
        out_buf->mark_frame_full(unique_name, out_id);
        out_id = (out_id + 1) % out_buf->num_frames;
    }
    return true;
}

bool DtvRelayReceiver::room_needed() {
    // the correlator needs a slot, and a frame in the correlation buffer waits on this stage
    const int full = corr_buf->get_num_full_frames();
    return receiver->queue_size() > 0 && full >= corr_buf->num_frames - params.spare
           && full > out_buf->get_num_full_frames();
}

void DtvRelayReceiver::main_thread() {
    int in_id = 0, out_id = 0;
    while (!stop_thread) {
        const auto wake = std::chrono::system_clock::now() + std::chrono::milliseconds(1);
        const auto ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(wake.time_since_epoch()).count();
        const timespec deadline{static_cast<time_t>(ns / 1'000'000'000),
                                static_cast<long>(ns % 1'000'000'000)};
        const int status = in_buf->wait_for_full_frame_timeout(unique_name, in_id, deadline);
        if (status == -1)
            break;
        const double now = monotonic_seconds();
        if (status == 0) {
            take_frame(in_id, now);
            in_buf->mark_frame_empty(unique_name, in_id);
            in_id = (in_id + 1) % in_buf->num_frames;
        }
        if (!receiver)
            continue;
        receiver->poll(now);
        if (!emit(out_id))
            break;
        if (room_needed()) {
            receiver->queue_end(now);
            if (!emit(out_id))
                break;
        }
        for (const auto& a : receiver->take_alarms()) {
            ERROR("DTV relay: channel {:d} in link-down for {:.2f} s", a.channel, a.seconds);
            alarm_metric.labels({std::to_string(a.channel)}).inc();
        }
        const auto down = receiver->link_down();
        for (const int c : receiver->local())
            link_down_metric.labels({std::to_string(c)}).set(down.count(c));
        const uint64_t late = receiver->late();
        if (late > late_reported)
            late_metric.inc(late - late_reported);
        late_reported = late;
        waiting_metric.set(receiver->queue_size());
    }
    network_stop = true;
    if (network.joinable())
        network.join();
}
