#include "GnssMirrorBand.hpp"

#include "GnssChanMetadata.hpp" // for get_gnss_chan_metadata, metadata_is_gnss_chan
#include "StageFactory.hpp"     // for REGISTER_KOTEKAN_STAGE
#include "gnssLoSynth.hpp"      // for lo_err_hz
#include "kotekanLogging.hpp"   // for FATAL_ERROR, INFO

#include <cmath>      // for llround, fabs
#include <complex>    // for complex
#include <exception>  // for exception
#include <functional> // for bind
#include <stdexcept>  // for runtime_error

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(GnssMirrorBand);

GnssMirrorBand::GnssMirrorBand(Config& config, const std::string& unique_name,
                               bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssMirrorBand::main_thread, this)) {
    _in_buf = get_buffer("in_buf");
    _in_buf->register_consumer(unique_name);
    _out_buf = get_buffer("out_buf");
    _out_buf->register_producer(unique_name);
    if (config.exists(unique_name, "direct_buf")) {
        _direct_buf = get_buffer("direct_buf");
        _direct_buf->register_producer(unique_name);
    }
    if (!metadata_is_gnss_chan(_in_buf) || !metadata_is_gnss_chan(_out_buf)
        || (_direct_buf && !metadata_is_gnss_chan(_direct_buf))) {
        FATAL_ERROR("GnssMirrorBand[{:s}]: every buffer needs a GnssChanMetadata pool",
                    unique_name);
        return;
    }

    _sample_rate = config.get<double>(unique_name, "sample_rate");
    _lo_hz = config.get<double>(unique_name, "freq") * 1e6;
    _lo_err_hz = gnss::lo_err_hz(config, unique_name);
    _carrier_hz = config.get<double>(unique_name, "carrier_hz");
    _channel_hz = config.get<double>(unique_name, "channel_hz");
    try {
        _band = std::make_unique<gnss::MirrorBand>(
            _sample_rate, _lo_hz, _carrier_hz, _channel_hz,
            config.get<int>(unique_name, "min_freq_id"),
            config.get<int>(unique_name, "max_freq_id"),
            config.get_default<std::string>(unique_name, "fftw_wisdom", ""));
    } catch (const std::exception& e) {
        FATAL_ERROR("GnssMirrorBand[{:s}]: {:s}", unique_name, e.what());
        return;
    }
    _period_ns = std::llround(1e9 / _channel_hz);
    if (std::fabs(1e9 / _channel_hz - (double)_period_ns) > 1e-6) {
        FATAL_ERROR("GnssMirrorBand[{:s}]: 1 / channel_hz must be a whole number of ns",
                    unique_name);
        return;
    }
    _grid_offset_ns = config.get_default<int64_t>(unique_name, "grid_offset_ns", 0);

    const size_t block_bytes = 2 * _band->block_samples();
    _blocks = _in_buf->frame_size / block_bytes;
    const size_t out_bytes =
        _band->num_channels() * _blocks * _band->out_per_block() * sizeof(std::complex<float>);
    if (_blocks == 0 || _in_buf->frame_size % block_bytes != 0
        || (size_t)_out_buf->frame_size != out_bytes
        || (_direct_buf && (size_t)_direct_buf->frame_size != out_bytes)) {
        FATAL_ERROR("GnssMirrorBand[{:s}]: in_buf frames ({:d} B) must hold whole blocks of {:d} "
                    "samples, and out_buf and direct_buf frames must be {:d} B",
                    unique_name, _in_buf->frame_size, _band->block_samples(), out_bytes);
        return;
    }
    INFO("GnssMirrorBand[{:s}]: {:d} channels, blocks of {:d} samples giving {:d} per channel",
         unique_name, _band->num_channels(), _band->block_samples(), _band->out_per_block());

    kotekan::restServer::instance().register_post_callback(
        unique_name + "/set_clock", std::bind(&GnssMirrorBand::set_clock_callback, this,
                                              std::placeholders::_1, std::placeholders::_2));
    kotekan::restServer::instance().register_get_callback(
        unique_name + "/get_clock",
        std::bind(&GnssMirrorBand::get_clock_callback, this, std::placeholders::_1));
}

GnssMirrorBand::~GnssMirrorBand() {
    kotekan::restServer::instance().remove_json_callback(unique_name + "/set_clock");
    kotekan::restServer::instance().remove_get_callback(unique_name + "/get_clock");
}

void GnssMirrorBand::main_thread() {
    const size_t n = _band->block_samples(), m = _band->out_per_block(), stride = _blocks * m;
    int in_id = 0, out_id = 0, direct_id = 0;
    while (!stop_thread) {
        const int8_t* iq = (const int8_t*)_in_buf->wait_for_full_frame(unique_name, in_id);
        if (iq == nullptr)
            break;
        auto* mirror = (std::complex<float>*)_out_buf->wait_for_empty_frame(unique_name, out_id);
        if (mirror == nullptr)
            break;
        std::complex<float>* direct = nullptr;
        if (_direct_buf) {
            direct =
                (std::complex<float>*)_direct_buf->wait_for_empty_frame(unique_name, direct_id);
            if (direct == nullptr)
                break;
        }

        const int64_t seq = get_gnss_chan_metadata(_in_buf, in_id)->sample_seq;
        if (seq % (int64_t)n != 0) {
            FATAL_ERROR("GnssMirrorBand[{:s}]: a frame starts at sample {:d}, not a multiple of "
                        "the block length {:d}",
                        unique_name, seq, n);
            break;
        }
        int64_t gpst = -1;
        {
            std::lock_guard<std::mutex> lk(_m);
            if (_gpst0_ns >= 0) {
                // A block lasts m channel samples exactly, so every block start is gpst0_ns
                // modulo the channel sample; the shift puts it on the grid.
                const int64_t t0 = _gpst0_ns + seq / (int64_t)n * (int64_t)m * _period_ns;
                const int64_t d = ((_grid_offset_ns - t0) % _period_ns + _period_ns) % _period_ns;
                gpst = t0 + d;
                _shift = (double)d * 1e-9 * _sample_rate;
            }
        }
        if (_shift != _band->shift())
            _band->set_shift(_shift);
        for (size_t b = 0; b < _blocks; ++b)
            _band->process(iq + 2 * b * n, mirror + b * m, direct ? direct + b * m : nullptr,
                           stride);

        _out_buf->allocate_new_metadata_object(out_id);
        get_gnss_chan_metadata(_out_buf, out_id)->sample_seq = gpst;
        _out_buf->mark_frame_full(unique_name, out_id);
        out_id = (out_id + 1) % _out_buf->num_frames;
        if (_direct_buf) {
            _direct_buf->allocate_new_metadata_object(direct_id);
            get_gnss_chan_metadata(_direct_buf, direct_id)->sample_seq = gpst;
            _direct_buf->mark_frame_full(unique_name, direct_id);
            direct_id = (direct_id + 1) % _direct_buf->num_frames;
        }
        _in_buf->mark_frame_empty(unique_name, in_id);
        in_id = (in_id + 1) % _in_buf->num_frames;
    }
}

void GnssMirrorBand::set_clock_callback(kotekan::connectionInstance& conn,
                                        nlohmann::json& request) {
    try {
        const int64_t g = request.at("gpst0_ns").get<int64_t>();
        if (g < 0)
            throw std::runtime_error("gpst0_ns must be >= 0");
        std::lock_guard<std::mutex> lk(_m);
        _gpst0_ns = g;
        if (request.contains("grid_offset_ns"))
            _grid_offset_ns = request.at("grid_offset_ns").get<int64_t>();
    } catch (const std::exception& e) {
        conn.send_error(std::string("bad clock: ") + e.what(), kotekan::HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    conn.send_empty_reply(kotekan::HTTP_RESPONSE::OK);
}

void GnssMirrorBand::get_clock_callback(kotekan::connectionInstance& conn) {
    std::lock_guard<std::mutex> lk(_m);
    nlohmann::json j = {{"gpst0_ns", nullptr},       {"grid_offset_ns", _grid_offset_ns},
                        {"shift_samples", _shift},   {"sample_rate", _sample_rate},
                        {"lo_hz", _lo_hz},           {"lo_err_hz", _lo_err_hz},
                        {"carrier_hz", _carrier_hz},
                        {"channel_hz", _channel_hz}};
    if (_gpst0_ns >= 0)
        j["gpst0_ns"] = _gpst0_ns;
    conn.send_json_reply(j);
}
