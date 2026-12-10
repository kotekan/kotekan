#include "GnssPwDespread.hpp"

#include "GnssChanMetadata.hpp" // for get_gnss_chan_metadata, metadata_is_gnss_chan
#include "StageFactory.hpp"     // for REGISTER_KOTEKAN_STAGE
#include "gnssMirrorRecord.hpp" // for wbit_record, wbit_stamp
#include "gnssTcpClient.hpp"    // for tcp_connect, tcp_send_all
#include "kotekanLogging.hpp"   // for FATAL_ERROR, INFO, WARN
#include "visUtil.hpp"          // for current_time

#include <algorithm>    // for min_element
#include <arpa/inet.h>  // for inet_pton
#include <chrono>       // for duration
#include <cstring>      // for strerror
#include <exception>    // for exception
#include <functional>   // for bind
#include <netinet/in.h> // for in_addr
#include <thread>       // for thread
#include <unistd.h>     // for close

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(GnssPwDespread);

namespace {
// Host UTC (Unix s) to GPS s: the GPS epoch, and GPS - UTC since 2017.
constexpr double GPS_EPOCH_UNIX_S = 315964800.0;
constexpr double GPS_UTC_S = 18.0;
} // namespace

GnssPwDespread::GnssPwDespread(Config& config, const std::string& unique_name,
                               bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssPwDespread::main_thread, this)) {
    _in_buf = get_buffer("in_buf");
    _in_buf->register_consumer(unique_name);
    if (!metadata_is_gnss_chan(_in_buf)) {
        FATAL_ERROR("GnssPwDespread[{:s}]: in_buf needs a GnssChanMetadata pool", unique_name);
        return;
    }
    _sample_rate = config.get<double>(unique_name, "sample_rate");
    _frame0_s = (double)config.get<uint64_t>("/gps_time", "frame0_nano") * 1e-9;
    const double lo_hz = config.get<double>(unique_name, "freq") * 1e6;
    const double carrier_hz = config.get_default<double>(unique_name, "carrier_hz", 1227.6e6);

    gnss::PwParams& p = _params;
    p.dump_chips = config.get_default<int>(unique_name, "dump_chips", p.dump_chips);
    p.record_dumps = config.get_default<int>(unique_name, "record_dumps", p.record_dumps);
    p.search_chips = config.get_default<double>(unique_name, "search_chips", p.search_chips);
    p.search_step = config.get_default<double>(unique_name, "search_step", p.search_step);
    p.ref_chips = config.get_default<double>(unique_name, "ref_chips", p.ref_chips);
    p.search_s = config.get_default<double>(unique_name, "search_s", p.search_s);
    p.detect_sigma = config.get_default<double>(unique_name, "detect_sigma", p.detect_sigma);
    p.dll_spacing = config.get_default<double>(unique_name, "dll_spacing", p.dll_spacing);
    p.dll_s = config.get_default<double>(unique_name, "dll_s", p.dll_s);
    p.dll_gain = config.get_default<double>(unique_name, "dll_gain", p.dll_gain);
    p.tap_stride = config.get_default<int>(unique_name, "tap_stride", p.tap_stride);
    p.lose_sigma = config.get_default<double>(unique_name, "lose_sigma", p.lose_sigma);
    p.lose_windows = config.get_default<int>(unique_name, "lose_windows", p.lose_windows);
    p.axis_s = config.get_default<double>(unique_name, "axis_s", p.axis_s);
    p.max_searching = config.get_default<int>(unique_name, "max_searching", p.max_searching);
    p.retry_s = config.get_default<double>(unique_name, "retry_s", p.retry_s);
    p.model_max_age_s =
        config.get_default<double>(unique_name, "model_max_age_s", p.model_max_age_s);
    if (p.dump_chips > 65535 || (size_t)_in_buf->frame_size % 2 != 0) {
        FATAL_ERROR("GnssPwDespread[{:s}]: dump_chips must fit 16 bits and in_buf hold whole "
                    "complex int8 samples",
                    unique_name);
        return;
    }
    const int threads = config.get_default<int>(unique_name, "threads", 1);
    if (threads < 1 || threads > 16) {
        FATAL_ERROR("GnssPwDespread[{:s}]: threads must be 1 to 16", unique_name);
        return;
    }
    try {
        for (int k = 0; k < threads; ++k)
            _despread.push_back(
                std::make_unique<gnss::PwDespread>(_sample_rate, lo_hz, carrier_hz, p, _tables));
    } catch (const std::exception& e) {
        FATAL_ERROR("GnssPwDespread[{:s}]: {:s}", unique_name, e.what());
        return;
    }

    _server_ip = config.get_default<std::string>(unique_name, "server_ip", "127.0.0.1");
    in_addr a;
    if (inet_pton(AF_INET, _server_ip.c_str(), &a) != 1) {
        FATAL_ERROR("GnssPwDespread[{:s}]: server_ip '{:s}' is not an IPv4 address", unique_name,
                    _server_ip);
        return;
    }
    _server_port = config.get_default<int>(unique_name, "server_port", 12094);
    _reconnect_s = config.get_default<double>(unique_name, "reconnect_time", 5.0);
    _send_timeout_s = config.get_default<double>(unique_name, "send_timeout_s", 0.25);
    _queue_max = (size_t)config.get_default<int>(unique_name, "queue_max", 512);

    kotekan::restServer::instance().register_post_callback(
        unique_name + "/set_models", std::bind(&GnssPwDespread::set_models_callback, this,
                                               std::placeholders::_1, std::placeholders::_2));
    kotekan::restServer::instance().register_get_callback(
        unique_name + "/get_status",
        std::bind(&GnssPwDespread::get_status_callback, this, std::placeholders::_1));
}

GnssPwDespread::~GnssPwDespread() {
    kotekan::restServer::instance().remove_json_callback(unique_name + "/set_models");
    kotekan::restServer::instance().remove_get_callback(unique_name + "/get_status");
    if (_fd >= 0)
        close(_fd);
}

void GnssPwDespread::split_models(const std::vector<gnss::PwModel>& models) {
    std::map<int, size_t> part;
    std::vector<size_t> load(_despread.size(), 0);
    for (const gnss::PwModel& m : models) {
        auto it = _part.find(m.prn);
        if (it != _part.end()) {
            part[m.prn] = it->second;
            ++load[it->second];
        }
    }
    for (const gnss::PwModel& m : models) {
        if (part.count(m.prn))
            continue;
        const size_t k = (size_t)(std::min_element(load.begin(), load.end()) - load.begin());
        part[m.prn] = k;
        ++load[k];
    }
    _part.swap(part);
    std::vector<std::vector<gnss::PwModel>> each(_despread.size());
    for (const gnss::PwModel& m : models)
        each[_part[m.prn]].push_back(m);
    for (size_t k = 0; k < _despread.size(); ++k)
        _despread[k]->set_models(each[k]);
}

void GnssPwDespread::work(size_t k) {
    long long seen = 0;
    while (true) {
        const int8_t* iq;
        size_t n;
        int64_t s0;
        {
            std::unique_lock<std::mutex> lk(_wm);
            _wcv.wait(lk, [&] { return _w_stop || _w_gen != seen; });
            if (_w_stop)
                return;
            seen = _w_gen;
            iq = _w_iq;
            n = _w_n;
            s0 = _w_seq;
        }
        _w_out[k].clear();
        _despread[k]->process(iq, n, s0, _w_out[k]);
        {
            std::lock_guard<std::mutex> lk(_wm);
            ++_w_done;
        }
        _wdone.notify_one();
    }
}

void GnssPwDespread::read_input() {
    const size_t n = _in_buf->frame_size / 2;
    std::map<int, uint32_t> seq;
    std::vector<gnss::PwRecord> out;
    _w_out.assign(_despread.size(), {});
    std::vector<std::thread> workers;
    for (size_t k = 1; k < _despread.size(); ++k)
        workers.emplace_back(&GnssPwDespread::work, this, k);
    int64_t next = -1;
    int id = 0;
    while (!stop_thread) {
        const auto* iq = (const int8_t*)_in_buf->wait_for_full_frame(unique_name, id);
        if (iq == nullptr)
            break;
        const int64_t s0 = get_gnss_chan_metadata(_in_buf, id)->sample_seq;
        {
            std::lock_guard<std::mutex> lk(_m);
            if (_models_new) {
                split_models(_models);
                _models_new = false;
            }
            ++_n_frames;
            _n_gaps += next >= 0 && s0 != next;
        }
        next = s0 + (int64_t)n;
        {
            std::lock_guard<std::mutex> lk(_wm);
            _w_iq = iq;
            _w_n = n;
            _w_seq = s0;
            _w_done = 0;
            ++_w_gen;
        }
        _wcv.notify_all();
        _w_out[0].clear();
        _despread[0]->process(iq, n, s0, _w_out[0]);
        {
            std::unique_lock<std::mutex> lk(_wm);
            _wdone.wait(lk, [&] { return _w_done + 1 == _despread.size(); });
        }
        out.clear();
        for (const auto& v : _w_out)
            out.insert(out.end(), v.begin(), v.end());
        _in_buf->mark_frame_empty(unique_name, id);
        id = (id + 1) % _in_buf->num_frames;

        std::vector<Pending> made;
        for (const gnss::PwRecord& r : out) {
            const double t_last =
                _frame0_s + (double)r.end_sample / _sample_rate - GPS_EPOCH_UNIX_S + GPS_UTC_S;
            made.push_back(Pending{
                gnss::wbit_record(seq[r.prn]++, (uint16_t)r.prn, (uint16_t)r.week,
                                  (uint16_t)_params.dump_chips, r.j0, (uint32_t)r.dumps.size(),
                                  r.code_offset_chips, r.axis_cycles, r.dumps.data()),
                t_last});
        }
        {
            std::lock_guard<std::mutex> lk(_m);
            _status.clear();
            for (const auto& dsp : _despread)
                for (const gnss::PwStatus& st : dsp->status())
                    _status.push_back(st);
            for (Pending& p : made) {
                if (_queue.size() >= _queue_max) {
                    _queue.pop_front();
                    ++_n_dropped_queue;
                }
                _queue.push_back(std::move(p));
            }
        }
        _cv.notify_one();
    }
    {
        std::lock_guard<std::mutex> lk(_wm);
        _w_stop = true;
    }
    _wcv.notify_all();
    for (std::thread& w : workers)
        w.join();
}

void GnssPwDespread::main_thread() {
    std::thread reader(&GnssPwDespread::read_input, this);

    double t_retry = 0.0;
    long long n_fail = 0;
    while (!stop_thread) {
        if (_fd < 0 && current_time() >= t_retry) {
            const int fd = gnss::tcp_connect(_server_ip, _server_port, _send_timeout_s);
            if (fd >= 0) {
                INFO("GnssPwDespread[{:s}]: connected to {:s}:{:d}", unique_name, _server_ip,
                     _server_port);
                std::lock_guard<std::mutex> lk(_m);
                _fd = fd;
                ++_n_connects;
                n_fail = 0;
            } else {
                if (n_fail++ % 60 == 0)
                    WARN("GnssPwDespread[{:s}]: {:s}:{:d} unreachable ({:s}); dropping records "
                         "until it answers",
                         unique_name, _server_ip, _server_port, std::strerror(errno));
                t_retry = current_time() + _reconnect_s;
            }
        }
        std::deque<Pending> batch;
        {
            std::unique_lock<std::mutex> lk(_m);
            _cv.wait_for(lk, std::chrono::duration<double>(0.1),
                         [this] { return !_queue.empty() || stop_thread; });
            batch.swap(_queue);
        }
        bool ok = true;
        for (Pending& p : batch) {
            if (_fd < 0 || !ok) {
                std::lock_guard<std::mutex> lk(_m);
                ++_n_dropped_down;
                continue;
            }
            const double t_out = current_time() - GPS_EPOCH_UNIX_S + GPS_UTC_S;
            gnss::wbit_stamp(p.record, t_out);
            ok = gnss::tcp_send_all(_fd, p.record.data(), p.record.size());
            if (ok) {
                std::lock_guard<std::mutex> lk(_m);
                ++_n_records;
                _n_bytes += (long long)p.record.size();
                _lag_s = t_out - p.t_last_gps;
            }
        }
        if (_fd >= 0 && !ok) {
            WARN("GnssPwDespread[{:s}]: send to {:s}:{:d} failed ({:s}); reconnecting", unique_name,
                 _server_ip, _server_port, std::strerror(errno));
            std::lock_guard<std::mutex> lk(_m);
            close(_fd);
            _fd = -1;
            t_retry = current_time() + _reconnect_s;
        }
    }
    reader.join();
}

void GnssPwDespread::set_models_callback(kotekan::connectionInstance& conn, nlohmann::json& body) {
    std::vector<gnss::PwModel> models;
    try {
        for (const auto& j : body.at("models")) {
            gnss::PwModel m;
            m.prn = j.at("prn").get<int>();
            m.sample = j.at("sample").get<int64_t>();
            m.week = j.at("week").get<int>();
            m.chip_int = j.at("chip_int").get<int64_t>();
            m.chip_frac = j.at("chip_frac").get<double>();
            m.carrier_cycles = j.at("carrier_cycles").get<double>();
            m.doppler_hz = j.at("doppler_hz").get<double>();
            m.doppler_hz_per_s = j.value("doppler_hz_per_s", 0.0);
            m.arc = j.value("arc", (int64_t)0);
            if (m.prn < 1 || m.prn > 37 || m.week < 0 || m.week > 65535 || m.chip_int < 0
                || m.chip_int >= gps_p::WEEK_CHIPS)
                throw std::invalid_argument("prn 1..37, week 0..65535 and chip_int within the "
                                            "week");
            models.push_back(m);
        }
    } catch (const std::exception& e) {
        conn.send_error(std::string("bad models: ") + e.what(),
                        kotekan::HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(_m);
        _models = std::move(models);
        _models_new = true;
    }
    conn.send_empty_reply(kotekan::HTTP_RESPONSE::OK);
}

void GnssPwDespread::get_status_callback(kotekan::connectionInstance& conn) {
    nlohmann::json out;
    {
        std::lock_guard<std::mutex> lk(_m);
        nlohmann::json sats = nlohmann::json::array();
        for (const gnss::PwStatus& s : _status)
            sats.push_back({{"prn", s.prn},
                            {"state", s.state},
                            {"offset_chips", s.offset_chips},
                            {"excess", s.excess},
                            {"cn0_dbhz", s.cn0_dbhz},
                            {"axis_cycles", s.axis_cycles},
                            {"carrier_corr_hz", s.carrier_corr_hz},
                            {"holding", s.holding},
                            {"records", s.records},
                            {"searches", s.searches},
                            {"losses", s.losses},
                            {"broken", s.broken}});
        out["satellites"] = sats;
        out["server"] = _server_ip + ":" + std::to_string(_server_port);
        out["connected"] = _fd >= 0;
        out["connects"] = _n_connects;
        out["frames"] = _n_frames;
        out["gaps"] = _n_gaps;
        out["records"] = _n_records;
        out["bytes"] = _n_bytes;
        out["dropped_queue"] = _n_dropped_queue;
        out["dropped_down"] = _n_dropped_down;
        out["lag_s"] = _lag_s;
    }
    conn.send_json_reply(out);
}
