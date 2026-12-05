#include "GnssMirrorCheck.hpp"

#include "GnssChanMetadata.hpp" // for get_gnss_chan_metadata, metadata_is_gnss_chan
#include "StageFactory.hpp"     // for REGISTER_KOTEKAN_STAGE
#include "gnssMirrorRecord.hpp" // for mirr_quantize, mirr_dequantize
#include "kotekanLogging.hpp"   // for FATAL_ERROR

#include <cmath>      // for fabs, floor, llround, M_PI
#include <exception>  // for exception
#include <functional> // for bind

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using cf = std::complex<float>;

REGISTER_KOTEKAN_STAGE(GnssMirrorCheck);

GnssMirrorCheck::GnssMirrorCheck(Config& config, const std::string& unique_name,
                                 bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssMirrorCheck::main_thread, this)) {
    _mirror_buf = get_buffer("mirror_buf");
    _mirror_buf->register_consumer(unique_name);
    _direct_buf = get_buffer("direct_buf");
    _direct_buf->register_consumer(unique_name);
    if (!metadata_is_gnss_chan(_mirror_buf) || !metadata_is_gnss_chan(_direct_buf)) {
        FATAL_ERROR("GnssMirrorCheck[{:s}]: mirror_buf and direct_buf need a GnssChanMetadata "
                    "pool",
                    unique_name);
        return;
    }

    _min_freq_id = config.get<int>(unique_name, "min_freq_id");
    const int max_freq_id = config.get<int>(unique_name, "max_freq_id");
    const double channel_hz = config.get<double>(unique_name, "channel_hz");
    _period_ns = std::llround(1e9 / channel_hz);
    if (max_freq_id < _min_freq_id || std::fabs(1e9 / channel_hz - (double)_period_ns) > 1e-6) {
        FATAL_ERROR("GnssMirrorCheck[{:s}]: max_freq_id is below min_freq_id, or 1 / channel_hz "
                    "is not whole ns",
                    unique_name);
        return;
    }
    _n_chan = (size_t)(max_freq_id - _min_freq_id + 1);
    _samples = _mirror_buf->frame_size / (_n_chan * sizeof(cf));
    if (_samples == 0 || (size_t)_mirror_buf->frame_size != _n_chan * _samples * sizeof(cf)
        || _direct_buf->frame_size != _mirror_buf->frame_size) {
        FATAL_ERROR("GnssMirrorCheck[{:s}]: mirror_buf and direct_buf frames must be the same, "
                    "whole samples of {:d} channels",
                    unique_name, _n_chan);
        return;
    }

    _integration_frames = config.get_default<int>(unique_name, "integration_frames", 62);
    _max_age_s = config.get_default<double>(unique_name, "max_model_age_s", 2.0);
    _quantize = config.get_default<bool>(unique_name, "quantize", true);
    _mq.resize(_n_chan * _samples);
    _bits.resize((_samples + 1) / 2);
    _prod.resize(_n_chan * _samples);
    _rot.resize(_samples);
    _pow.resize(_n_chan);

    kotekan::restServer::instance().register_post_callback(
        unique_name + "/set_phase", std::bind(&GnssMirrorCheck::set_phase_callback, this,
                                              std::placeholders::_1, std::placeholders::_2));
    kotekan::restServer::instance().register_get_callback(
        unique_name + "/get_status",
        std::bind(&GnssMirrorCheck::get_status_callback, this, std::placeholders::_1));
}

GnssMirrorCheck::~GnssMirrorCheck() {
    kotekan::restServer::instance().remove_json_callback(unique_name + "/set_phase");
    kotekan::restServer::instance().remove_get_callback(unique_name + "/get_status");
}

void GnssMirrorCheck::main_thread() {
    int id = 0;
    while (!stop_thread) {
        const cf* mirror = (const cf*)_mirror_buf->wait_for_full_frame(unique_name, id);
        if (mirror == nullptr)
            break;
        const cf* direct = (const cf*)_direct_buf->wait_for_full_frame(unique_name, id);
        if (direct == nullptr)
            break;
        const int64_t gpst = get_gnss_chan_metadata(_mirror_buf, id)->sample_seq;
        if (get_gnss_chan_metadata(_direct_buf, id)->sample_seq != gpst) {
            FATAL_ERROR("GnssMirrorCheck[{:s}]: mirror_buf and direct_buf frames {:d} are not "
                        "the same samples",
                        unique_name, id);
            break;
        }
        if (gpst >= 0)
            add_frame(gpst, mirror, direct);
        _mirror_buf->mark_frame_empty(unique_name, id);
        _direct_buf->mark_frame_empty(unique_name, id);
        id = (id + 1) % _mirror_buf->num_frames;
    }
}

void GnssMirrorCheck::add_frame(int64_t gpst_ns, const cf* mirror, const cf* direct) {
    if (_frames == 0)
        _t_start = gpst_ns;
    if (_quantize)
        for (size_t c = 0; c < _n_chan; ++c) {
            const float scale = gnss::mirr_quantize(mirror + c * _samples, _samples, _bits.data());
            gnss::mirr_dequantize(_bits.data(), _samples, scale, _mq.data() + c * _samples);
        }
    const cf* mir = _quantize ? _mq.data() : mirror;
    for (size_t c = 0; c < _n_chan; ++c) {
        double p = 0;
        for (size_t k = 0; k < _samples; ++k) {
            const cf d = direct[c * _samples + k];
            _prod[c * _samples + k] = d * std::conj(mir[c * _samples + k]);
            p += std::norm(d);
        }
        _pow[c] = p;
    }

    std::map<int, Model> models;
    {
        std::lock_guard<std::mutex> lk(_m);
        models = _models;
    }
    const double period_s = (double)_period_ns * 1e-9;
    for (const auto& [prn, mod] : models) {
        // Times relative to the model's, in whole ns, then in s: an absolute GPS time in s
        // resolves only ~0.2 us.
        const double dt0 = (double)(gpst_ns - mod.gpst_ns) * 1e-9;
        if (std::fabs(dt0) > _max_age_s)
            continue;
        for (size_t k = 0; k < _samples; ++k) {
            const double dt = dt0 + (double)k * period_s;
            const double rot = mod.cycles + mod.hz * dt + 0.5 * mod.hz_per_s * dt * dt;
            _rot[k] = std::polar(1.0f, (float)(-2 * M_PI * (rot - std::floor(rot))));
        }
        Sum& s = _sums[prn];
        if (s.corr.empty()) {
            s.corr.assign(_n_chan, 0.0);
            s.pow.assign(_n_chan, 0.0);
        }
        s.arc_id = mod.arc_id;
        for (size_t c = 0; c < _n_chan; ++c) {
            cf acc = 0;
            for (size_t k = 0; k < _samples; ++k)
                acc += _prod[c * _samples + k] * _rot[k];
            s.corr[c] += std::complex<double>(acc);
            s.pow[c] += _pow[c];
        }
        ++s.frames;
    }
    if (++_frames >= _integration_frames)
        publish(_t_start);
}

void GnssMirrorCheck::publish(int64_t gpst_ns) {
    nlohmann::json prns = nlohmann::json::array();
    for (const auto& [prn, s] : _sums) {
        nlohmann::json rho = nlohmann::json::array();
        for (size_t c = 0; c < _n_chan; ++c) {
            const std::complex<double> r = s.pow[c] > 0 ? s.corr[c] / s.pow[c] : 0.0;
            rho.push_back({r.real(), r.imag()});
        }
        prns.push_back({{"prn", prn}, {"arc_id", s.arc_id}, {"frames", s.frames}, {"rho", rho}});
    }
    nlohmann::json status = {{"gpst_ns", gpst_ns},
                             {"frames", _frames},
                             {"min_freq_id", _min_freq_id},
                             {"samples_per_frame", _samples},
                             {"prns", prns}};
    {
        std::lock_guard<std::mutex> lk(_m);
        _status = std::move(status);
    }
    _sums.clear();
    _frames = 0;
}

void GnssMirrorCheck::set_phase_callback(kotekan::connectionInstance& conn,
                                         nlohmann::json& request) {
    try {
        std::lock_guard<std::mutex> lk(_m);
        for (const auto& a : request) {
            const int64_t gpst_ns = a.at("gpst_s").get<int64_t>() * 1'000'000'000
                                    + a.at("sample0").get<int64_t>() * _period_ns
                                    + a.value("offset_ns", (int64_t)0);
            // The whole cycles only count turns.
            _models[a.at("prn").get<int>()] =
                Model{gpst_ns, a.at("cycles_frac").get<double>(), a.at("hz").get<double>(),
                      a.value("hz_per_s", 0.0), a.value("arc_id", (int64_t)0)};
        }
    } catch (const std::exception& e) {
        conn.send_error(std::string("bad phase models: ") + e.what(),
                        kotekan::HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    conn.send_empty_reply(kotekan::HTTP_RESPONSE::OK);
}

void GnssMirrorCheck::get_status_callback(kotekan::connectionInstance& conn) {
    std::lock_guard<std::mutex> lk(_m);
    conn.send_json_reply(_status);
}
