#include "DtvRelaySender.hpp"

#include "StageFactory.hpp"
#include "Telescope.hpp"
#include "chordMetadata.hpp"
#include "kotekanLogging.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(DtvRelaySender);

namespace {

const char* decision_name(uint8_t d) {
    return d == dtv_relay::KEEP ? "keep" : d == dtv_relay::FLAG ? "flag" : "no_decision";
}

/// The whole of text as an integer. Throws std::invalid_argument naming what.
int whole_int(const std::string& text, const std::string& what) {
    size_t used = 0;
    int value = 0;
    try {
        value = std::stoi(text, &used);
    } catch (const std::exception&) {
        used = std::string::npos;
    }
    if (used != text.size())
        throw std::invalid_argument(what + " " + text + " is not an integer");
    return value;
}

/// host or host:port; the port defaults to port. Throws std::invalid_argument.
sockaddr_in destination(const std::string& host, int port) {
    const auto colon = host.find(':');
    if (colon != std::string::npos)
        port = whole_int(host.substr(colon + 1), "relay_fanout port");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (port < 1 || port > 65535
        || inet_pton(AF_INET, host.substr(0, colon).c_str(), &addr.sin_addr) != 1)
        throw std::invalid_argument(host + " is not an IPv4 address with a port in 1 to 65535");
    return addr;
}

const char* error_reason(int err) {
    if (err == EAGAIN || err == EWOULDBLOCK)
        return "would_block";
    if (err == ENOBUFS)
        return "no_buffers";
    if (err == ENETUNREACH || err == EHOSTUNREACH || err == ECONNREFUSED)
        return "unreachable";
    return "other";
}

} // namespace

DtvRelaySender::DtvRelaySender(Config& config, const std::string& unique_name,
                               bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&DtvRelaySender::main_thread, this)),
    stat_buf(get_buffer("stat_buf")),
    decision_metric(Metrics::instance().add_counter("kotekan_dtvrelaysender_decisions_total",
                                                    unique_name, {"channel", "decision"})),
    sent_metric(Metrics::instance().add_counter("kotekan_dtvrelaysender_sent_packets_total",
                                                unique_name, {"channel"})),
    error_metric(Metrics::instance().add_counter("kotekan_dtvrelaysender_send_errors_total",
                                                 unique_name, {"channel", "reason"})) {
    stat_buf->register_consumer(unique_name);
    if (stat_buf->frame_size == 0 || stat_buf->frame_size % (2 * sizeof(uint64_t)))
        FATAL_ERROR("DtvRelaySender stat_buf {:s} must hold uint64 [n_peak, d_rho] rows",
                    stat_buf->buffer_name);

    const auto name = config.get<std::string>(unique_name, "relay_instrument");
    if (name == "pathfinder")
        instrument = dtv_relay::PATHFINDER;
    else if (name == "chime_upgrade")
        instrument = dtv_relay::CHIME_UPGRADE;
    else
        FATAL_ERROR("DtvRelaySender relay_instrument must be pathfinder or chime_upgrade, not "
                    "{:s}",
                    name);

    const auto p = config.get_default<std::vector<int>>(unique_name, "relay_permanent_freq_ids",
                                                        std::vector<int>{});
    const auto path = config.get<std::string>(unique_name, "pilot_profiles_path");
    std::ifstream stream(path);
    if (!stream)
        FATAL_ERROR("DtvRelaySender cannot open {:s}", path);
    port = config.get<int>(unique_name, "relay_port");
    ttl = config.get_default<int>(unique_name, "relay_ttl", 1);
    multicast = config.get_default<bool>(unique_name, "relay_multicast", true);
    group_base = config.get_default<std::string>(unique_name, "relay_group_base", "239.77.0.0");
    interface = config.get_default<std::string>(unique_name, "relay_interface", "0.0.0.0");
    uint64_t installed = 0;
    try {
        roles = dtv_relay::bundle_roles(
            nlohmann::json::parse(stream), std::set<int>(p.begin(), p.end()),
            config.get_default<bool>(unique_name, "relay_mask_control", false));
        bundle_hash =
            dtv_relay::parse_bundle_hash(config.get<std::string>(unique_name, "relay_bundle_hash"));
        installed = dtv_relay::bundle_hash(
            path, std::filesystem::path(path).replace_filename("weights.bin").string());
        if (multicast) // checks relay_port and relay_group_base before open_relay uses them
            destination(dtv_relay::group(dtv_relay::FIRST_CHANNEL, group_base), port);
        const auto lists = config.get_default<nlohmann::json>(unique_name, "relay_fanout",
                                                              nlohmann::json::object());
        for (const auto& [key, hosts] : lists.items()) {
            const int c = whole_int(key, "relay_fanout channel");
            if (c < dtv_relay::FIRST_CHANNEL || c > dtv_relay::CONTROL_CHANNEL)
                throw std::invalid_argument("relay_fanout channel " + key + " is not in 14 to 37");
            for (const auto& host : hosts.get<std::vector<std::string>>())
                fanout[c].push_back(destination(host, port));
        }
    } catch (const std::exception& e) {
        FATAL_ERROR("DtvRelaySender: {:s}", e.what());
    }
    if (installed != bundle_hash)
        FATAL_ERROR("DtvRelaySender: the bundle of {:s} hashes to {:016x}, not relay_bundle_hash "
                    "{:016x}",
                    path, installed, bundle_hash);
}

DtvRelaySender::~DtvRelaySender() {
    if (sock >= 0)
        close(sock);
}

void DtvRelaySender::open_relay(const std::vector<int>& freq) {
    coarse_freq = freq;
    try {
        bound = dtv_relay::bound_pilots(roles, coarse_freq);
    } catch (const std::invalid_argument& e) {
        FATAL_ERROR("DtvRelaySender: {:s}", e.what());
    }
    in_addr local{};
    if (inet_pton(AF_INET, interface.c_str(), &local) != 1)
        FATAL_ERROR("DtvRelaySender relay_interface {:s} is not an IPv4 address", interface);
    for (const auto& [c, i] : bound) {
        if (multicast)
            dest[c] = {destination(dtv_relay::group(c, group_base), port)};
        else if (fanout.count(c))
            dest[c] = fanout.at(c);
        else
            WARN("DtvRelaySender: channel {:d} has no relay_fanout entry and is not sent", c);
    }
    if (!bound.empty()) {
        sock = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK, 0);
        const unsigned char loop = 1, hops = ttl;
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr = local;
        if (sock < 0 || setsockopt(sock, IPPROTO_IP, IP_MULTICAST_IF, &local, sizeof(local))
            || setsockopt(sock, IPPROTO_IP, IP_MULTICAST_LOOP, &loop, sizeof(loop))
            || setsockopt(sock, IPPROTO_IP, IP_MULTICAST_TTL, &hops, sizeof(hops))
            || bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)))
            FATAL_ERROR("DtvRelaySender cannot open the relay socket on {:s}: {:s}", interface,
                        strerror(errno));
    }
    INFO("DTV relay sender: {:d} local pilots", bound.size());
}

void DtvRelaySender::send(int c, const std::array<uint8_t, dtv_relay::PACKET_SIZE>& raw) {
    const std::string channel = std::to_string(c);
    for (const auto& addr : dest[c]) {
        if (sendto(sock, raw.data(), raw.size(), MSG_DONTWAIT,
                   reinterpret_cast<const sockaddr*>(&addr), sizeof(addr))
            == ssize_t(raw.size())) {
            sent_metric.labels({channel}).inc();
            continue;
        }
        const std::string reason = error_reason(errno);
        if (warned.insert({c, reason}).second)
            WARN("DtvRelaySender: channel {:d} send failed: {:s}", c, strerror(errno));
        error_metric.labels({channel, reason}).inc();
    }
}

void DtvRelaySender::main_thread() {
    const size_t rows = stat_buf->frame_size / (2 * sizeof(uint64_t));
    int frame_id = 0;
    while (!stop_thread) {
        const uint8_t* frame = stat_buf->wait_for_full_frame(unique_name, frame_id);
        if (frame == nullptr)
            break;
        const auto meta = get_chord_metadata(stat_buf, frame_id);
        if (!meta->has_coarse_freq() || meta->get_coarse_freq().size() != rows)
            FATAL_ERROR("DtvRelaySender frequency identity mismatch");
        if (coarse_freq.empty())
            open_relay(meta->get_coarse_freq());
        else if (meta->get_coarse_freq() != coarse_freq)
            FATAL_ERROR("DtvRelaySender coarse_freq changed");
        const int64_t seq = meta->get_fpga_seq_num();
        const int64_t n_f = dtv_relay::frame_length(instrument);
        if (seq < 0 || seq % n_f)
            FATAL_ERROR("DtvRelaySender frame at seq {:d} is not on the grid of {:d}", seq, n_f);
        // copy the pilot rows and release the frame before any send
        const uint64_t* pair = reinterpret_cast<const uint64_t*>(frame);
        std::map<int, std::pair<uint64_t, uint64_t>> rows_of;
        for (const auto& [c, i] : bound)
            rows_of[c] = {pair[2 * i], pair[2 * i + 1]};
        stat_buf->mark_frame_empty(unique_name, frame_id);
        frame_id = (frame_id + 1) % stat_buf->num_frames;

        const int64_t e = Telescope::instance().to_time_ns(0);
        if (e != epoch) {
            epoch = e;
            prev.clear();
        }
        const int64_t f = seq / n_f;
        for (const auto& [c, row] : rows_of) {
            const uint8_t d = dtv_relay::decide(row.first, row.second, roles.words.at(c));
            const auto last = prev.find(c);
            const uint8_t before = last != prev.end() && last->second.first == f - 1
                                       ? last->second.second
                                       : uint8_t(dtv_relay::NONE);
            prev[c] = {f, d};
            decision_metric.labels({std::to_string(c), decision_name(d)}).inc();
            send(c,
                 dtv_relay::encode({instrument, c, epoch, uint64_t(seq), bundle_hash, d, before}));
        }
    }
}
