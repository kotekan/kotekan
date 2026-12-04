#include "GnssMirrorCheck.hpp"

#include "GnssChanMetadata.hpp" // for get_gnss_chan_metadata, metadata_is_gnss_chan
#include "StageFactory.hpp"     // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"        // for Telescope
#include "kotekanLogging.hpp"   // for FATAL_ERROR

#include <cmath>      // for fabs, M_PI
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

    _sample_rate = config.get<double>(unique_name, "sample_rate");
    _min_freq_id = config.get<int>(unique_name, "min_freq_id");
    try {
        _band = std::make_unique<gnss::MirrorBand>(
            _sample_rate, config.get<double>(unique_name, "freq") * 1e6,
            config.get<double>(unique_name, "carrier_hz"),
            config.get<double>(unique_name, "channel_hz"), _min_freq_id,
            config.get<int>(unique_name, "max_freq_id"), "");
    } catch (const std::exception& e) {
        FATAL_ERROR("GnssMirrorCheck[{:s}]: {:s}", unique_name, e.what());
        return;
    }
    _n_chan = _band->num_channels();
    _samples = _mirror_buf->frame_size / (_n_chan * sizeof(cf));
    _blocks = _samples / _band->out_per_block();
    if (_blocks == 0 || _samples != _blocks * _band->out_per_block()
        || (size_t)_mirror_buf->frame_size != _n_chan * _samples * sizeof(cf)
        || _direct_buf->frame_size != _mirror_buf->frame_size) {
        FATAL_ERROR("GnssMirrorCheck[{:s}]: mirror_buf and direct_buf frames must be the same, "
                    "{:d} channels of whole blocks of {:d} samples",
                    unique_name, _n_chan, _band->out_per_block());
        return;
    }

    // As the GNSS stages take it: the config's value, else the telescope's time of sample 0.
    _frame0_utc = config.get_default<double>(unique_name, "frame0_utc", 0.0);
    if (_frame0_utc <= 0 && Telescope::instance().gps_time_enabled())
        _frame0_utc = Telescope::instance().to_time_ns(0) * 1e-9;
    if (_frame0_utc <= 0) {
        FATAL_ERROR("GnssMirrorCheck[{:s}]: no frame0_utc and no /gps_time", unique_name);
        return;
    }
    _integration_frames = config.get_default<int>(unique_name, "integration_frames", 62);
    _max_age_s = config.get_default<double>(unique_name, "max_model_age_s", 2.0);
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
        const int64_t seq = get_gnss_chan_metadata(_mirror_buf, id)->sample_seq;
        if (get_gnss_chan_metadata(_direct_buf, id)->sample_seq != seq) {
            FATAL_ERROR("GnssMirrorCheck[{:s}]: mirror_buf and direct_buf frames {:d} are not "
                        "the same samples",
                        unique_name, id);
            break;
        }
        add_frame(seq, mirror, direct);
        _mirror_buf->mark_frame_empty(unique_name, id);
        _direct_buf->mark_frame_empty(unique_name, id);
        id = (id + 1) % _mirror_buf->num_frames;
    }
}

void GnssMirrorCheck::add_frame(int64_t seq, const cf* mirror, const cf* direct) {
    const double t_frame = _frame0_utc + (double)seq / _sample_rate;
    if (_frames == 0)
        _utc_start = t_frame;
    for (size_t c = 0; c < _n_chan; ++c) {
        double p = 0;
        for (size_t k = 0; k < _samples; ++k) {
            const cf d = direct[c * _samples + k];
            _prod[c * _samples + k] = d * std::conj(mirror[c * _samples + k]);
            p += std::norm(d);
        }
        _pow[c] = p;
    }

    std::map<int, Model> models;
    {
        std::lock_guard<std::mutex> lk(_m);
        models = _models;
    }
    const size_t n = _band->block_samples(), m = _band->out_per_block();
    for (const auto& [prn, mod] : models) {
        if (std::fabs(t_frame - mod.utc) > _max_age_s)
            continue;
        for (size_t b = 0; b < _blocks; ++b)
            for (size_t j = 0; j < m; ++j) {
                const double dt =
                    (t_frame - mod.utc) + ((double)(b * n) + (double)(j * n) / m) / _sample_rate;
                const double phase = mod.cycles + mod.hz * dt + 0.5 * mod.hz_per_s * dt * dt;
                const double rot = _band->rotation_cycles(seq + (int64_t)(b * n), j, phase);
                _rot[b * m + j] = std::polar(1.0f, (float)(-2 * M_PI * rot));
            }
        Sum& s = _sums[prn];
        if (s.corr.empty()) {
            s.corr.assign(_n_chan, 0.0);
            s.pow.assign(_n_chan, 0.0);
        }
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
        publish(_utc_start);
}

void GnssMirrorCheck::publish(double utc) {
    nlohmann::json prns = nlohmann::json::array();
    for (const auto& [prn, s] : _sums) {
        nlohmann::json rho = nlohmann::json::array();
        for (size_t c = 0; c < _n_chan; ++c) {
            const std::complex<double> r = s.pow[c] > 0 ? s.corr[c] / s.pow[c] : 0.0;
            rho.push_back({r.real(), r.imag()});
        }
        prns.push_back({{"prn", prn}, {"frames", s.frames}, {"rho", rho}});
    }
    nlohmann::json status = {{"utc", utc},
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
        for (const auto& a : request)
            _models[a.at("prn").get<int>()] =
                Model{a.at("utc").get<double>(), a.at("cycles").get<double>(),
                      a.at("hz").get<double>(), a.value("hz_per_s", 0.0)};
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
