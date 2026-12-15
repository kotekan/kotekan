#include "GnssSqLine.hpp"

#include "GnssChanMetadata.hpp" // for get_gnss_chan_metadata, metadata_is_gnss_chan
#include "StageFactory.hpp"     // for REGISTER_KOTEKAN_STAGE
#include "kotekanLogging.hpp"   // for FATAL_ERROR

#include <algorithm>  // for max
#include <cmath>      // for llround
#include <exception>  // for exception
#include <functional> // for bind

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(GnssSqLine);

GnssSqLine::GnssSqLine(Config& config, const std::string& unique_name,
                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssSqLine::main_thread, this)) {
    _in_buf = get_buffer("in_buf");
    _in_buf->register_consumer(unique_name);
    if (!metadata_is_gnss_chan(_in_buf)) {
        FATAL_ERROR("GnssSqLine[{:s}]: in_buf needs a GnssChanMetadata pool", unique_name);
        return;
    }
    const double fs = config.get<double>(unique_name, "sample_rate");
    const double lo_hz = config.get<double>(unique_name, "freq") * 1e6;
    const double carrier_hz = config.get_default<double>(unique_name, "carrier_hz", 1227.6e6);
    const int box = config.get_default<int>(unique_name, "box_quads", 3);
    const double dump_s = config.get_default<double>(unique_name, "dump_s", 0.002);
    const double max_age = config.get_default<double>(unique_name, "model_max_age_s", 60.0);
    const int dump_quads = (int)std::llround(dump_s * fs / 4.0);
    _dump_samples = 4 * dump_quads;
    _centre_samples = 2 * (dump_quads + box);
    _keep = (size_t)std::llround(config.get_default<double>(unique_name, "keep_s", 60.0) / dump_s);
    _max_reply = (size_t)config.get_default<int>(unique_name, "max_reply", 20000);
    if ((size_t)_in_buf->frame_size % 8 != 0) {
        FATAL_ERROR("GnssSqLine[{:s}]: in_buf must hold whole quads of complex int8 samples",
                    unique_name);
        return;
    }
    try {
        _sq = std::make_unique<gnss::SqLine>(fs, lo_hz, carrier_hz, box, dump_quads, max_age);
    } catch (const std::exception& e) {
        FATAL_ERROR("GnssSqLine[{:s}]: {:s}", unique_name, e.what());
        return;
    }

    kotekan::restServer::instance().register_post_callback(
        unique_name + "/set_models", std::bind(&GnssSqLine::set_models_callback, this,
                                               std::placeholders::_1, std::placeholders::_2));
    kotekan::restServer::instance().register_post_callback(
        unique_name + "/get_dumps", std::bind(&GnssSqLine::get_dumps_callback, this,
                                              std::placeholders::_1, std::placeholders::_2));
    kotekan::restServer::instance().register_get_callback(
        unique_name + "/get_status",
        std::bind(&GnssSqLine::get_status_callback, this, std::placeholders::_1));
}

GnssSqLine::~GnssSqLine() {
    kotekan::restServer::instance().remove_json_callback(unique_name + "/set_models");
    kotekan::restServer::instance().remove_json_callback(unique_name + "/get_dumps");
    kotekan::restServer::instance().remove_get_callback(unique_name + "/get_status");
}

void GnssSqLine::main_thread() {
    const size_t n = _in_buf->frame_size / 2;
    std::vector<gnss::SqDump> out;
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
                _sq->set_models(_models);
                _models_new = false;
            }
            ++_n_frames;
            _n_gaps += next >= 0 && s0 != next;
        }
        next = s0 + (int64_t)n;
        out.clear();
        _sq->process(iq, n, s0, out);
        _in_buf->mark_frame_empty(unique_name, id);
        id = (id + 1) % _in_buf->num_frames;

        std::lock_guard<std::mutex> lk(_m);
        _active = _sq->models();
        for (const gnss::SqDump& d : out) {
            _dumps.push_back(d);
            ++_n_dumps;
        }
        while (_dumps.size() > _keep)
            _dumps.pop_front();
    }
}

void GnssSqLine::set_models_callback(kotekan::connectionInstance& conn, nlohmann::json& body) {
    std::vector<gnss::SqModel> models;
    try {
        for (const auto& j : body.at("models")) {
            gnss::SqModel m;
            m.id = j.at("id").get<int>();
            m.sample = j.at("sample").get<int64_t>();
            m.carrier_cycles = j.at("carrier_cycles").get<double>();
            m.doppler_hz = j.at("doppler_hz").get<double>();
            m.doppler_hz_per_s = j.value("doppler_hz_per_s", 0.0);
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

void GnssSqLine::get_dumps_callback(kotekan::connectionInstance& conn, nlohmann::json& body) {
    long long after = 0;
    try {
        after = body.value("after", (long long)0);
    } catch (const std::exception& e) {
        conn.send_error(std::string("bad request: ") + e.what(),
                        kotekan::HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    std::vector<long long> num;
    std::vector<int> ids;
    std::vector<int64_t> s0;
    std::vector<double> re, im, wipe, sigma, power;
    {
        std::lock_guard<std::mutex> lk(_m);
        // Dump number k (from 1) is at _dumps[k - first].
        const long long first = _n_dumps - (long long)_dumps.size() + 1;
        for (long long k = std::max(after + 1, first);
             k <= _n_dumps && num.size() < _max_reply; ++k) {
            const gnss::SqDump& d = _dumps[(size_t)(k - first)];
            num.push_back(k);
            ids.push_back(d.id);
            s0.push_back(d.sample0);
            re.push_back(d.z.real());
            im.push_back(d.z.imag());
            wipe.push_back(d.wipe_cycles);
            sigma.push_back(d.sigma);
            power.push_back(d.power);
        }
    }
    nlohmann::json out;
    out["n"] = num;
    out["id"] = ids;
    out["sample0"] = s0;
    out["re"] = re;
    out["im"] = im;
    out["wipe_cycles"] = wipe;
    out["sigma"] = sigma;
    out["power"] = power;
    conn.send_json_reply(out);
}

void GnssSqLine::get_status_callback(kotekan::connectionInstance& conn) {
    nlohmann::json out;
    std::lock_guard<std::mutex> lk(_m);
    nlohmann::json models = nlohmann::json::array();
    for (const gnss::SqModel& m : _active)
        models.push_back({{"id", m.id},
                          {"sample", m.sample},
                          {"carrier_cycles", m.carrier_cycles},
                          {"doppler_hz", m.doppler_hz},
                          {"doppler_hz_per_s", m.doppler_hz_per_s}});
    out["models"] = models;
    out["frames"] = _n_frames;
    out["gaps"] = _n_gaps;
    out["dumps"] = _n_dumps;
    out["dump_samples"] = _dump_samples;
    out["centre_samples"] = _centre_samples;
    conn.send_json_reply(out);
}
