#include "DtvRelayReceiver.hpp"

#include "N2Util.hpp"
#include "NDArray.hpp"
#include "StageFactory.hpp"
#include "Telescope.hpp"
#include "configUpdater.hpp"
#include "kotekanLogging.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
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

} // namespace

void check_params(const Params& p) {
    std::string broken;
    // C - spare - 1 >= 2, so a frame can wait past its own write
    const std::pair<const char*, bool> rules[] = {
        {"1 <= spare <= C - 3", 1 <= p.spare && p.spare <= p.c - 3},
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

bool Receiver::Frame::pending() const {
    for (const auto& [c, code] : state)
        if (code == PENDING)
            return true;
    return false;
}

Receiver::Receiver(int instrument, int64_t epoch, std::vector<int> coarse_freq, Roles roles,
                   uint64_t bundle_hash, std::set<int> permanent, Params params, Mode mode,
                   double period, const std::vector<int>* detector_list,
                   const std::vector<int>* sister_freq_ids) :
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
    std::vector<int> relayed_freq;
    for (const int k : coarse_freq_) {
        bins_.push_back(bin_channels(instrument_, k));
        relayed_.push_back(!sister_freq_ids
                           || std::count(sister_freq_ids->begin(), sister_freq_ids->end(), k));
        if (relayed_.back())
            relayed_freq.push_back(k);
    }
    local_ = local_channels(instrument_, roles_, relayed_freq);
    reset();
}

void Receiver::reset() {
    queue_.clear();
    early_.clear();
    arrival_.clear();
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

void Receiver::set_mode(Mode mode) {
    std::lock_guard<std::mutex> lock(lock_);
    mode_ = mode;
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
    if (s % n_f_ || s > uint64_t(std::numeric_limits<int64_t>::max()))
        throw std::invalid_argument("seq " + std::to_string(s) + " is not on the grid of "
                                    + std::to_string(n_f_) + " samples");
    const int64_t f = s / n_f_;
    if (newest_ && f <= *newest_)
        throw std::invalid_argument("frame " + std::to_string(f) + " written after "
                                    + std::to_string(*newest_));
    for (const int c : local_) {
        silent_[c] = heard_.count(c) ? 0 : silent_[c] + 1;
        // link-down: frames still wait, then count as link-down
        if (silent_[c] >= params_.k && !down_[c])
            down_[c] = now;
    }
    heard_.clear();
    check_alarms(now);
    Frame fr{f,
             now,
             params_.timeout > 0 ? now + params_.timeout * period_
                                 : std::numeric_limits<double>::infinity(),
             {},
             {}};
    for (const int c : local_)
        initial(fr, c);
    for (auto it = early_.begin(); it != early_.end();)
        it = it->first.second <= f ? early_.erase(it) : std::next(it);
    for (auto it = arrival_.begin(); it != arrival_.end();) // frames never written
        it = it->first.second < f && (!newest_ || it->first.second > *newest_) ? arrival_.erase(it)
                                                                               : std::next(it);
    for (auto it = masked_.begin(); it != masked_.end();)
        it = it->second <= f - 8 ? masked_.erase(it) : std::next(it);
    queue_.push_back(fr);
    newest_ = f;
    release(now);
}

void Receiver::initial(Frame& fr, int c) {
    if (mode_ != Mode::wait) {
        fr.state[c] = OFF;
        return;
    }
    const auto it = early_.find({c, fr.f});
    if (it != early_.end()) {
        fr.state[c] = code_of(it->second);
        if (it->second != NONE)
            fr.decided[c] = fr.t;
    } else if (latest_[c] && *latest_[c] >= fr.f + 2) {
        fr.state[c] = GAP | REJECT_BIT; // the packets that carry f have passed
    } else {
        fr.state[c] = PENDING;
    }
}

bool Receiver::queue_end(double now) {
    std::lock_guard<std::mutex> lock(lock_);
    if (queue_.empty() || !released_.empty())
        return false;
    Frame old = queue_.front();
    queue_.pop_front();
    for (auto& [c, code] : old.state)
        if (code == PENDING)
            code = (down_[c] ? LINK_DOWN : QUEUE_END) | REJECT_BIT;
    emit(old, now);
    release(now);
    return true;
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
    // the first arrival of a decision for each frame not yet released
    const int64_t oldest = queue_.empty() ? *newest_ + 1 : queue_.front().f;
    for (const auto& [g, d] :
         {std::make_pair(f, p.this_frame), std::make_pair(f - 1, p.prev_frame)})
        if (d != NONE && g >= oldest)
            arrival_.emplace(std::make_pair(c, g), now);
    heard_.insert(c);
    silent_[c] = 0;
    if (down_[c]) {
        check_alarms(now); // an alarm already due is raised before the link-down ends
        down_[c].reset();  // any packet ends link-down
        alarmed_.erase(c);
    }
    latest_[c] = latest_[c] ? std::max(*latest_[c], f) : f;
    decide(c, f, p.this_frame, now);
    decide(c, f - 1, p.prev_frame, now);
    for (auto& fr : queue_) // gap rule: no later packet can carry these frames
        if (fr.f <= f - 2 && fr.state[c] == PENDING)
            fr.state[c] = GAP | REJECT_BIT;
    release(now);
    return "";
}

void Receiver::decide(int c, int64_t f, uint8_t decision, double now) {
    if (f > *newest_) {
        early_.emplace(std::make_pair(c, f), decision); // the first decision for a frame is used
        return;
    }
    for (auto& fr : queue_) {
        if (fr.f == f) {
            if (fr.state[c] == PENDING) {
                fr.state[c] = code_of(decision); // NONE masks: nothing else carries f
                if (decision != NONE) {
                    fr.decided[c] = now;
                    if (fr.deadline <= now)
                        overdue_++;
                }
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
    Release out{fr.f, epoch_, {}, fr.t, now, fr.deadline, {}, fr.decided};
    for (const auto& [c, code] : fr.state) {
        const uint8_t base = code & 0x0F;
        if (RULES.count(base))
            masked_.insert({c, fr.f});
        counts_[base]++;
        by_channel_[{c, base}]++;
        out.codes[c] = code;
        const auto it = arrival_.find({c, fr.f});
        if (it != arrival_.end()) {
            out.arrival[c] = it->second;
            arrival_.erase(it);
        }
    }
    released_.push_back(out);
}

std::vector<uint8_t> Receiver::decision_frame(const std::map<int, uint8_t>& codes) const {
    std::vector<uint8_t> row;
    for (size_t i = 0; i < coarse_freq_.size(); ++i) {
        if (!relayed_[i]) {
            row.push_back(NOT_RELAYED);
            continue;
        }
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

uint64_t Receiver::overdue() {
    std::lock_guard<std::mutex> lock(lock_);
    return overdue_;
}

size_t Receiver::early_size() {
    std::lock_guard<std::mutex> lock(lock_);
    return early_.size();
}

Mode Receiver::mode() {
    std::lock_guard<std::mutex> lock(lock_);
    return mode_;
}

namespace {

uint32_t crc32(const std::string& data) {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = c & 1 ? 0xEDB88320 ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = 0xFFFFFFFF;
    for (const unsigned char b : data)
        c = table[(c ^ b) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFF;
}

void put_le(std::string& out, uint64_t value, int bytes) {
    for (int i = 0; i < bytes; ++i, value >>= 8)
        out.push_back(char(value & 0xFF));
}

std::string npy(const NpyArray& a) {
    std::string shape = "(";
    for (size_t i = 0; i < a.shape.size(); ++i)
        shape += (i ? ", " : "") + std::to_string(a.shape[i]);
    shape += a.shape.size() == 1 ? ",)" : ")";
    std::string header =
        "{'descr': '" + a.descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
    header.append(63 - (10 + header.size()) % 64, ' ');
    header += '\n';
    std::string out = "\x93NUMPY\x01";
    out.push_back(0);
    put_le(out, header.size(), 2);
    return out + header + a.data;
}

} // namespace

bool write_npz(const std::string& path, const std::vector<NpyArray>& arrays) {
    // an uncompressed zip of one .npy per array, as numpy.savez writes
    std::string body, directory;
    for (const auto& a : arrays) {
        const std::string data = npy(a), name = a.name + ".npy";
        if (body.size() + data.size() > 0xFFFFFFFFu)
            throw std::runtime_error("record larger than 4 GiB");
        std::string common;
        put_le(common, 20, 2);   // version needed
        put_le(common, 0, 2);    // flags
        put_le(common, 0, 2);    // stored
        put_le(common, 0, 2);    // time
        put_le(common, 0x21, 2); // date, 1980-01-01
        put_le(common, crc32(data), 4);
        put_le(common, data.size(), 4);
        put_le(common, data.size(), 4);
        put_le(common, name.size(), 2);
        put_le(common, 0, 2); // extra
        put_le(directory, 0x02014b50, 4);
        put_le(directory, 20, 2); // version made by
        directory += common;
        put_le(directory, 0, 2 + 2 + 2 + 4); // comment, disk, internal and external attributes
        put_le(directory, body.size(), 4);
        directory += name;
        put_le(body, 0x04034b50, 4);
        body += common + name + data;
    }
    std::string end;
    put_le(end, 0x06054b50, 4);
    put_le(end, 0, 4);
    put_le(end, arrays.size(), 2);
    put_le(end, arrays.size(), 2);
    put_le(end, directory.size(), 4);
    put_le(end, body.size(), 4);
    put_le(end, 0, 2);
    // written beside, then linked to its name, so a reader never sees part of a file and an
    // existing file is never replaced
    const std::string tmp = path + ".tmp";
    {
        std::ofstream file(tmp, std::ios::binary);
        file << body << directory << end;
        if (!file.flush())
            throw std::runtime_error("cannot write " + tmp);
    }
    const int linked = link(tmp.c_str(), path.c_str());
    const int link_errno = errno;
    std::remove(tmp.c_str());
    if (linked && link_errno == EEXIST)
        return false;
    if (linked)
        throw std::runtime_error("cannot link " + tmp + " to " + path + ": "
                                 + strerror(link_errno));
    return true;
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
    corr_buf(get_buffer("corr_buf")), stat_buf(get_buffer("stat_buf")),
    released_metric(Metrics::instance().add_counter("kotekan_dtvrelayreceiver_released_total",
                                                    unique_name, {"channel", "code"})),
    refused_metric(Metrics::instance().add_counter("kotekan_dtvrelayreceiver_refused_packets_total",
                                                   unique_name, {"reason"})),
    alarm_metric(Metrics::instance().add_counter("kotekan_dtvrelayreceiver_link_down_alarms_total",
                                                 unique_name, {"channel"})),
    late_metric(Metrics::instance().add_counter("kotekan_dtvrelayreceiver_late_decisions_total",
                                                unique_name)),
    overdue_metric(Metrics::instance().add_counter(
        "kotekan_dtvrelayreceiver_overdue_decisions_total", unique_name)),
    record_error_metric(Metrics::instance().add_counter(
        "kotekan_dtvrelayreceiver_record_errors_total", unique_name, {"reason"})),
    link_down_metric(Metrics::instance().add_gauge("kotekan_dtvrelayreceiver_link_down",
                                                   unique_name, {"channel"})),
    waiting_metric(
        Metrics::instance().add_gauge("kotekan_dtvrelayreceiver_waiting_frames", unique_name)) {
    in_buf->register_consumer(unique_name);
    out_buf->register_producer(unique_name);
    stat_buf->register_consumer(unique_name);

    gate_desc = in_buf->require_frame_desc<kotekan::GenericNDArray>();
    if (gate_desc->get_value_datatype() != kotekan::uint8 || gate_desc->get_rank() != 2
        || gate_desc->get_quantity_name() != kotekan::Symbol("dtv_gate")
        || gate_desc->get_extent(0) <= 0 || gate_desc->get_extent(1) <= 0)
        FATAL_ERROR("DtvRelayReceiver in_dtv_gate_buf {:s} must be uint8 dtv_gate [T, F]",
                    in_buf->buffer_name);
    out_buf->ensure_frame_desc(gate_desc);
    if (stat_buf->frame_size != gate_desc->get_extent(1) * 2 * sizeof(uint64_t))
        FATAL_ERROR("DtvRelayReceiver stat_buf {:s} must hold a uint64 [n_peak, d_rho] row per "
                    "frequency of the gate",
                    stat_buf->buffer_name);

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
    if (config.exists(unique_name, "relay_sister_freq_ids"))
        sister_freq_ids = config.get<std::vector<int>>(unique_name, "relay_sister_freq_ids");
    const auto path = config.get<std::string>(unique_name, "pilot_profiles_path");
    std::ifstream stream(path);
    if (!stream)
        FATAL_ERROR("DtvRelayReceiver cannot open {:s}", path);
    uint64_t installed = 0;
    try {
        roles = dtv_relay::bundle_roles(
            nlohmann::json::parse(stream), permanent,
            config.get_default<bool>(unique_name, "relay_mask_control", false));
        bundle_hash =
            dtv_relay::parse_bundle_hash(config.get<std::string>(unique_name, "relay_bundle_hash"));
        installed = dtv_relay::bundle_hash(
            path, std::filesystem::path(path).replace_filename("weights.bin").string());
    } catch (const std::exception& e) {
        FATAL_ERROR("DtvRelayReceiver: {:s}", e.what());
    }
    if (installed != bundle_hash)
        FATAL_ERROR("DtvRelayReceiver: the bundle of {:s} hashes to {:016x}, not relay_bundle_hash "
                    "{:016x}",
                    path, installed, bundle_hash);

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
    if (port < 1 || port > 65535)
        FATAL_ERROR("DtvRelayReceiver: relay_port {:d} is not in 1 to 65535", port);
    multicast = config.get_default<bool>(unique_name, "relay_multicast", true);
    group_base = config.get_default<std::string>(unique_name, "relay_group_base", "239.77.0.0");
    interface = config.get_default<std::string>(unique_name, "relay_interface", "0.0.0.0");
    try { // open_relay builds the groups on the frame thread
        dtv_relay::group(dtv_relay::FIRST_CHANNEL, group_base);
    } catch (const std::exception& e) {
        FATAL_ERROR("DtvRelayReceiver: {:s}", e.what());
    }

    const auto mode = config.get_default<std::string>(unique_name, "relay_mode", "apply");
    if (mode != "apply" && mode != "shadow")
        FATAL_ERROR("DtvRelayReceiver relay_mode must be apply or shadow, not {:s}", mode);
    shadow = mode == "shadow";
    record_dir = config.get_default<std::string>(unique_name, "record_dir", "");
    record_name = unique_name.substr(1);
    std::replace(record_name.begin(), record_name.end(), '/', '_');
    record_name = config.get_default<std::string>(unique_name, "record_name", record_name);
    // the bytes of a recorded frame: seq, t_write, t_release, t_deadline, its code row, and
    // t_arrival and t_decision for at most every channel
    const int64_t frame_bytes = 32 + gate_desc->get_extent(1)
                                + 16 * (dtv_relay::CONTROL_CHANNEL - dtv_relay::FIRST_CHANNEL + 1);
    const int64_t frames = config.get_default<int64_t>(unique_name, "record_frames", 8192);
    if (frames < 1 || frames > (int64_t(1) << 30) / frame_bytes)
        FATAL_ERROR("DtvRelayReceiver record_frames {:d} must be in 1 to {:d}, 1 GiB of records",
                    frames, (int64_t(1) << 30) / frame_bytes);
    record_frames = frames;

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
    stop_writer();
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
    if (!posted) {
        enabled_switch.reset(new_enabled);
        return true;
    }
    time_ns = N2::switch_time_ns(time_ns, N2::current_system_time_ns());
    json["valid_at_time_ns"] = time_ns;
    if (!enabled_switch.post(new_enabled, time_ns)) {
        ERROR("DtvRelayReceiver: {:d} DTV mask switches already wait; refusing another",
              N2::SwitchSchedule::max_pending);
        return false;
    }
    return true;
}

void DtvRelayReceiver::open_relay(const std::vector<int>& freq) {
    coarse_freq = freq;
    epoch = Telescope::instance().to_time_ns(0);
    run = N2::current_system_time_ns();
    if (!record_dir.empty())
        writer = std::thread(&DtvRelayReceiver::writer_loop, this);
    std::map<int, int> pilots;
    try {
        receiver = std::make_unique<dtv_relay::Receiver>(
            instrument, epoch, coarse_freq, roles, bundle_hash, permanent, params,
            dtv_relay::Mode::wait, dtv_relay::FRAME_SECONDS,
            detector_list ? &*detector_list : nullptr,
            sister_freq_ids ? &*sister_freq_ids : nullptr);
        pilots = dtv_relay::bound_pilots(roles, coarse_freq);
    } catch (const std::exception& e) {
        FATAL_ERROR("DtvRelayReceiver: {:s}", e.what());
    }
    // the local pilots of channels that wait here
    for (const auto& [c, i] : pilots)
        if (std::count(receiver->local().begin(), receiver->local().end(), c))
            bound[c] = i;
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
                                       : size_t(!groups.empty());
    for (size_t i = 0; i < n_sockets; ++i) {
        const int s = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK, 0);
        const int one = 1, zero = 0, rcvbuf = 1 << 20;
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = multicast ? htonl(INADDR_ANY) : local.s_addr;
        // a unicast port is bound once: a second receiver on it would take part of the packets
        if (s < 0 || (multicast && setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)))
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
    bool warned = false;
    while (!network_stop) {
        if (poll(fds.data(), fds.size(), 200) <= 0)
            continue;
        for (const auto& fd : fds) {
            ssize_t n = 0;
            while (!network_stop && (n = recv(fd.fd, raw, sizeof(raw), 0)) >= 0) {
                const auto reason = receiver->packet(raw, n, monotonic_seconds());
                if (!reason.empty())
                    refused_metric.labels({reason}).inc();
            }
            if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                if (!warned)
                    WARN("DtvRelayReceiver: recv failed: {:s}", strerror(errno));
                warned = true;
                refused_metric.labels({"recv_error"}).inc();
            }
        }
    }
}

void DtvRelayReceiver::take_frame(int frame_id, int stat_id, double now) {
    const auto meta = get_chord_metadata(in_buf, frame_id);
    meta->check_frame_desc(gate_desc);
    if (!meta->has_coarse_freq()
        || meta->get_coarse_freq().size() != size_t(gate_desc->get_extent(1)))
        FATAL_ERROR("DtvRelayReceiver frequency identity mismatch");
    const int64_t seq = meta->get_fpga_seq_num();
    if (seq < 0 || seq % dtv_relay::frame_length(instrument))
        FATAL_ERROR("DtvRelayReceiver gate frame at seq {:d} is not on the grid of {:d} samples",
                    seq, dtv_relay::frame_length(instrument));
    const auto stat_meta = get_chord_metadata(stat_buf, stat_id);
    if (stat_meta->get_fpga_seq_num() != seq || !stat_meta->has_coarse_freq()
        || stat_meta->get_coarse_freq() != meta->get_coarse_freq())
        FATAL_ERROR("DtvRelayReceiver stat_buf frame does not match the gate frame at seq {:d}",
                    seq);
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
    // the switch at the frame's start sets the frame's mode; the shadow mode never changes the
    // gate, so its rules run whatever the switch says
    const bool on = enabled_switch.at(Telescope::instance().to_time_ns(seq)) || shadow;
    if (on != (receiver->mode() == dtv_relay::Mode::wait)) {
        INFO("DTV relay {:s} from seq {:d}", on ? "on" : "off", seq);
        receiver->set_mode(on ? dtv_relay::Mode::wait : dtv_relay::Mode::pass);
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
    // the local feed: each local pilot's decision, as DtvRelaySender sends it
    const uint64_t* pair = reinterpret_cast<const uint64_t*>(stat_buf->frames[stat_id]);
    for (const auto& [c, i] : bound) {
        const uint8_t d = dtv_relay::decide(pair[2 * i], pair[2 * i + 1], roles.words.at(c));
        receiver->accept({instrument, c, epoch, uint64_t(seq), bundle_hash, d, dtv_relay::NONE},
                         now);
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
        const auto row = receiver->decision_frame(r.codes);
        if (!record_dir.empty())
            record(r, row);
        if (!local.pass && !shadow) {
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

void DtvRelayReceiver::record(const dtv_relay::Receiver::Release& r,
                              const std::vector<uint8_t>& row) {
    if (!rec.seq.empty() && r.epoch != rec.epoch)
        flush_record(false); // a file holds one epoch
    rec.epoch = r.epoch;
    rec.seq.push_back(r.f * receiver->n_f());
    rec.codes.insert(rec.codes.end(), row.begin(), row.end());
    rec.t_write.push_back(r.t_write);
    rec.t_release.push_back(r.t_release);
    rec.t_deadline.push_back(r.t_deadline);
    for (const int c : receiver->local()) {
        const auto arrival = r.arrival.find(c);
        rec.t_arrival.push_back(arrival == r.arrival.end() ? NAN : arrival->second);
        const auto decision = r.decision.find(c);
        rec.t_decision.push_back(decision == r.decision.end() ? NAN : decision->second);
    }
    if (rec.seq.size() >= record_frames)
        flush_record(false);
}

namespace {

template<typename T>
std::string raw_bytes(const std::vector<T>& v) {
    return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}

} // namespace

void DtvRelayReceiver::flush_record(bool last) {
    if (rec.seq.empty())
        return;
    const size_t T = rec.seq.size(), F = coarse_freq.size(), C = receiver->local().size();
    // numpy reads the name as a 0-d unicode array, 4 bytes per character
    std::vector<uint32_t> name(record_name.begin(), record_name.end());
    const std::vector<int64_t> freq(coarse_freq.begin(), coarse_freq.end()),
        channels(receiver->local().begin(), receiver->local().end()), run_id{run},
        epoch_id{rec.epoch};
    const std::string stem = record_dir + "/" + record_name + "_" + std::to_string(rec.seq.front());
    Batch batch{stem + ".npz",
                stem + "_" + std::to_string(run) + ".npz",
                {{"name", "<U" + std::to_string(name.size()), {}, raw_bytes(name)},
                 {"coarse_freq", "<i8", {F}, raw_bytes(freq)},
                 {"seq", "<i8", {T}, raw_bytes(rec.seq)},
                 {"codes", "|u1", {T, F}, raw_bytes(rec.codes)},
                 {"channels", "<i8", {C}, raw_bytes(channels)},
                 {"t_write", "<f8", {T}, raw_bytes(rec.t_write)},
                 {"t_release", "<f8", {T}, raw_bytes(rec.t_release)},
                 {"t_deadline", "<f8", {T}, raw_bytes(rec.t_deadline)},
                 {"t_arrival", "<f8", {T, C}, raw_bytes(rec.t_arrival)},
                 {"t_decision", "<f8", {T, C}, raw_bytes(rec.t_decision)},
                 {"epoch", "<i8", {}, raw_bytes(epoch_id)},
                 {"run", "<i8", {}, raw_bytes(run_id)}}};
    rec = Record();
    {
        std::lock_guard<std::mutex> lock(batches_mutex);
        // the gate never waits for the writer; the last file at shutdown is always kept
        if (batches.size() >= max_batches && !last) {
            ERROR("DtvRelayReceiver: {:d} record files wait for the writer; dropping {:s}",
                  batches.size(), batch.path);
            record_error_metric.labels({"dropped"}).inc();
            return;
        }
        batches.push_back(std::move(batch));
    }
    batches_cond.notify_one();
}

void DtvRelayReceiver::writer_loop() {
    while (true) {
        Batch batch;
        {
            std::unique_lock<std::mutex> lock(batches_mutex);
            while (!writer_stop && batches.empty())
                batches_cond.wait(lock);
            if (batches.empty())
                return;
            batch = std::move(batches.front());
            batches.pop_front();
        }
        try {
            if (!dtv_relay::write_npz(batch.path, batch.arrays)) {
                WARN("DtvRelayReceiver: record {:s} exists; writing {:s}", batch.path,
                     batch.path_if_taken);
                record_error_metric.labels({"name_taken"}).inc();
                if (!dtv_relay::write_npz(batch.path_if_taken, batch.arrays))
                    throw std::runtime_error(batch.path_if_taken + " exists too");
            }
        } catch (const std::exception& e) {
            ERROR("DtvRelayReceiver: record not written: {:s}", e.what());
            record_error_metric.labels({"write_failed"}).inc();
        }
    }
}

void DtvRelayReceiver::stop_writer() {
    {
        std::lock_guard<std::mutex> lock(batches_mutex);
        writer_stop = true;
    }
    batches_cond.notify_one();
    if (writer.joinable())
        writer.join();
}

bool DtvRelayReceiver::room_needed() {
    // Correlation frames whose gate this stage has not written. N2Accumulate may hold one more
    // frame for its pair, and the correlator needs spare_frames free, which leaves C - spare - 1.
    // Count the gates first: N2Accumulate frees a data frame before its gate, so a frame freed
    // between the two counts is never taken for a waiting one.
    const int written = out_buf->get_num_full_frames();
    const int waiting = corr_buf->get_num_full_frames() - written;
    return receiver->queue_size() > 0 && waiting >= corr_buf->num_frames - params.spare - 1;
}

void DtvRelayReceiver::main_thread() {
    int in_id = 0, stat_id = 0, out_id = 0;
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
            // DtvRfiMask writes the gate frame from the statistic of the same frame
            if (!stat_buf->wait_for_full_frame(unique_name, stat_id))
                break;
            take_frame(in_id, stat_id, now);
            in_buf->mark_frame_empty(unique_name, in_id);
            stat_buf->mark_frame_empty(unique_name, stat_id);
            in_id = (in_id + 1) % in_buf->num_frames;
            stat_id = (stat_id + 1) % stat_buf->num_frames;
        }
        if (!receiver)
            continue;
        receiver->poll(now);
        if (!emit(out_id))
            break;
        if (room_needed() && !receiver->queue_end(now)) {
            // a gate released by the network thread since the emit waits: publish it, then
            // recompute the pressure
            if (!emit(out_id))
                break;
            if (room_needed())
                receiver->queue_end(now);
        }
        if (!emit(out_id))
            break;
        for (const auto& a : receiver->take_alarms()) {
            ERROR("DTV relay: channel {:d} in link-down for {:.2f} s", a.channel, a.seconds);
            alarm_metric.labels({std::to_string(a.channel)}).inc();
        }
        const auto down = receiver->link_down();
        for (const int c : receiver->local())
            link_down_metric.labels({std::to_string(c)}).set(down.count(c));
        const uint64_t late = receiver->late(), overdue = receiver->overdue();
        if (late > late_reported)
            late_metric.inc(late - late_reported);
        late_reported = late;
        if (overdue > overdue_reported)
            overdue_metric.inc(overdue - overdue_reported);
        overdue_reported = overdue;
        waiting_metric.set(receiver->queue_size());
    }
    network_stop = true;
    if (network.joinable())
        network.join();
    if (receiver)
        flush_record(true);
    stop_writer(); // writes every record file still waiting
}
