#include "GnssMirrorBand.hpp"

#include "GnssChanMetadata.hpp" // for get_gnss_chan_metadata, metadata_is_gnss_chan
#include "StageFactory.hpp"     // for REGISTER_KOTEKAN_STAGE
#include "kotekanLogging.hpp"   // for FATAL_ERROR, INFO

#include <complex>    // for complex
#include <exception>  // for exception
#include <functional> // for bind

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

    try {
        _band = std::make_unique<gnss::MirrorBand>(
            config.get<double>(unique_name, "sample_rate"),
            config.get<double>(unique_name, "freq") * 1e6,
            config.get<double>(unique_name, "carrier_hz"),
            config.get<double>(unique_name, "channel_hz"),
            config.get<int>(unique_name, "min_freq_id"),
            config.get<int>(unique_name, "max_freq_id"),
            config.get_default<std::string>(unique_name, "fftw_wisdom", ""));
    } catch (const std::exception& e) {
        FATAL_ERROR("GnssMirrorBand[{:s}]: {:s}", unique_name, e.what());
        return;
    }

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
        for (size_t b = 0; b < _blocks; ++b)
            _band->process(iq + 2 * b * n, mirror + b * m, direct ? direct + b * m : nullptr,
                           stride);

        _out_buf->allocate_new_metadata_object(out_id);
        get_gnss_chan_metadata(_out_buf, out_id)->sample_seq = seq;
        _out_buf->mark_frame_full(unique_name, out_id);
        out_id = (out_id + 1) % _out_buf->num_frames;
        if (_direct_buf) {
            _direct_buf->allocate_new_metadata_object(direct_id);
            get_gnss_chan_metadata(_direct_buf, direct_id)->sample_seq = seq;
            _direct_buf->mark_frame_full(unique_name, direct_id);
            direct_id = (direct_id + 1) % _direct_buf->num_frames;
        }
        _in_buf->mark_frame_empty(unique_name, in_id);
        in_id = (in_id + 1) % _in_buf->num_frames;
    }
}
