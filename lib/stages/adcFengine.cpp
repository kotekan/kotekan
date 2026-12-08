#include "adcFengine.hpp"

#include "Config.hpp"            // for Config
#include "NDArray.hpp"           // for GenericNDArray
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "chordMetadata.hpp"     // for chordMetadata, get_chord_metadata, metadata_is_chord
#include "kotekanLogging.hpp"    // for WARN, FATAL_ERROR
#include "pfbPrototype.hpp"      // for pfb_prototype, pfb_window_from_string
#include "prometheusMetrics.hpp" // for Metrics

#include <algorithm>  // for min, max, transform
#include <cctype>     // for tolower
#include <chrono>     // for steady_clock
#include <exception>  // for exception
#include <functional> // for bind
#include <memory>     // for shared_ptr

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

adcFengine::adcFengine(Config& config, const std::string& unique_name,
                       bufferContainer& buffer_container, const std::string& backend) :
    Stage(config, unique_name, buffer_container, std::bind(&adcFengine::main_thread, this)),
    _backend(backend) {

    const char* bk = _backend.c_str();
    in_buf = get_buffer("in_buf");
    in_buf->register_consumer(unique_name);
    out_buf = get_buffer("out_buf");
    out_buf->register_producer(unique_name);
    // out_buf's layout [T, F, P, D] and quantity name are declared in the config (kotekan_buffer: ndarray).
    out_buf->require_frame_desc();
    {
        auto desc = out_buf->get_frame_desc<kotekan::GenericNDArray>();
        if (!desc || !desc->get_quantity_name().valid()) {
            FATAL_ERROR("{:s}: out_buf {:s} must be an ndarray buffer with a quantity_name "
                        "(e.g. \"E\"): it names the array in the output metadata.",
                        bk, out_buf->buffer_name);
            return;
        }
    }

    _L = config.get_default<int>(unique_name, "spectrum_length", 8192);
    _N = 2 * _L;
    if (_N < 256 || _N > 16384 || (_N & (_N - 1))) {
        FATAL_ERROR("{:s}: spectrum_length must be a power of two from 128 to 8192 (FFT "
                    "length 256..16384, the range the kernels were verified over); got {:d}.",
                    bk, _L);
        return;
    }
    _P = config.get_default<int>(unique_name, "num_taps", 4);
    _zone = config.get_default<int>(unique_name, "nyquist_zone", 1);
    if (_P < 1 || _zone < 1) {
        FATAL_ERROR("{:s}: num_taps ({:d}) and nyquist_zone ({:d}) must be at least 1.", bk, _P,
                    _zone);
        return;
    }
    if (_P > 1) {
        const std::string window =
            config.get_default<std::string>(unique_name, "pfb_window", "hamming");
        try {
            _proto = pfb_prototype(_N, _P, pfb_window_from_string(window));
        } catch (const std::exception& e) {
            FATAL_ERROR("{:s}: {:s}", bk, e.what());
            return;
        }
    } else {
        _proto.assign(_N, 1.0f); // plain FFT
    }

    // One gain per channel, the same for both polarizations.
    const float g = config.get_default<float>(unique_name, "quant_gain", 1.0f);
    std::vector<float> cg(_L, 1.0f);
    if (config.exists(unique_name, "channel_gains")) {
        cg = config.get<std::vector<float>>(unique_name, "channel_gains");
        if ((int)cg.size() != _L) {
            FATAL_ERROR("{:s}: channel_gains has {:d} entries, need spectrum_length = {:d}.", bk,
                        (int)cg.size(), _L);
            return;
        }
    }
    _gain.resize(2 * (size_t)_L);
    for (int j = 0; j < _L; j++)
        _gain[2 * j] = _gain[2 * j + 1] = g * cg[j];

    // Input layout.
    _line_payload = config.get_default<int>(unique_name, "line_payload", 0);
    if (_line_payload) {
        _line_stride = config.get_default<int>(unique_name, "line_stride", _line_payload + 8);
        if (_line_payload < 8 || (_line_payload & (_line_payload - 1))
            || _line_stride < _line_payload + 8 || _line_stride % 8
            || in_buf->frame_size % _line_stride) {
            FATAL_ERROR("{:s}: need line_payload a power of two >= 8, line_stride >= "
                        "line_payload + 8 and a multiple of 8, and in_buf frames ({:d} B) a whole "
                        "number of lines; got line_payload {:d}, line_stride {:d}.",
                        bk, in_buf->frame_size, _line_payload, _line_stride);
            return;
        }
        _samples_per_frame = int64_t(in_buf->frame_size / _line_stride) * _line_payload / 2;
    } else {
        _line_stride = 0;
        _samples_per_frame = in_buf->frame_size / 2;
    }
    if (_samples_per_frame % _N || _samples_per_frame / _N < std::max(1, _P - 1)) {
        FATAL_ERROR("{:s}: an in_buf frame holds {:d} time samples: it must hold a whole "
                    "number (>= num_taps - 1) of FFT lengths N = {:d}.",
                    bk, _samples_per_frame, _N);
        return;
    }
    _B = int(_samples_per_frame / _N);
    if (out_buf->frame_size != (size_t)_B * _L * 2) {
        FATAL_ERROR("{:s}: out_buf frames must be {:d} spectra x {:d} channels x 2 pols = "
                    "{:d} B; got {:d} B.",
                    bk, _B, _L, (size_t)_B * _L * 2, out_buf->frame_size);
        return;
    }
    _zero_copy = config.get_default<bool>(unique_name, "zero_copy", true);

    // CHORD frequency ids: freq = floor(z/2) fs + id * (+-fs/N), counting down in even zones.
    _coarse_freq.resize(_L);
    for (int j = 0; j < _L; j++)
        _coarse_freq[j] = (_zone % 2) ? j + 1 : _L - j;
    _upchan_factor.assign(_L, 1);
    _upchan_index.assign(_L, 0);

    std::string prefix = "kotekan_" + _backend;
    std::transform(prefix.begin(), prefix.end(), prefix.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    _m_gpu_seconds = &Metrics::instance().add_gauge(prefix + "_gpu_seconds", unique_name);
    _m_restarts = &Metrics::instance().add_counter(prefix + "_history_restarts_total", unique_name);
    _config_ok = true;
}

void adcFengine::main_thread() {
    if (!_config_ok)
        return; // the constructor reported the problem
    try {
        gpu_setup();
    } catch (const std::exception& e) {
        FATAL_ERROR("{:s}", e.what());
        return;
    }

    int frame_in = 0, frame_out = 0;
    bool have_prev = false, warned_align = false;
    int64_t prev_seq = 0;

    while (!stop_thread) {
        uint8_t* in = in_buf->wait_for_full_frame(unique_name, frame_in);
        if (in == nullptr)
            break;
        uint8_t* out = out_buf->wait_for_empty_frame(unique_name, frame_out);
        if (out == nullptr)
            break;
        if (!metadata_is_chord(in_buf, frame_in)) {
            FATAL_ERROR("{:s}: {:s} frame {:d} has no chordMetadata", _backend, in_buf->buffer_name,
                        frame_in);
            break;
        }
        const std::shared_ptr<chordMetadata> mi = get_chord_metadata(in_buf, frame_in);
        const int64_t seq = mi->has_fpga_seq_num() ? mi->get_fpga_seq_num()
                                                   : (have_prev ? prev_seq + _samples_per_frame : 0);
        if (seq % _N && !warned_align) {
            WARN("{:s}: fpga_seq_num {:d} is not a multiple of N = {:d}: output "
                 "fpga_seq_num is rounded down",
                 _backend, seq, _N);
            warned_align = true;
        }
        const bool hist_ok = _P > 1 && have_prev && seq == prev_seq + _samples_per_frame;

        const auto t0 = std::chrono::steady_clock::now();
        try {
            gpu_run(frame_in, in, frame_out, out, hist_ok);
        } catch (const std::exception& e) {
            FATAL_ERROR("{:s}", e.what());
            break;
        }
        _m_gpu_seconds->set(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (_P > 1 && !hist_ok)
            _m_restarts->inc();

        out_buf->allocate_new_metadata_object(frame_out);
        const std::shared_ptr<chordMetadata> mo = get_chord_metadata(out_buf, frame_out);
        mo->deepCopy(mi);
        mo->set_from_frame_desc(out_buf->get_frame_desc<kotekan::GenericNDArray>());
        mo->set_fpga_seq_num(seq / _N); // spectrum b's newest block is ADC samples [(s+b)N, (s+b+1)N)
        mo->set_time_downsampling_fpga(1);
        mo->set_coarse_freq(_coarse_freq);
        mo->set_freq_upchan_factor(_upchan_factor);
        mo->set_freq_upchan_index(_upchan_index);
        // Lost spectra: those reading lost input samples (an upper bound: each lost block spoils
        // P spectra), and the first P-1 without history.
        const int64_t lost_in = mi->has_lost_timesamples() ? mi->get_lost_timesamples() : 0;
        int64_t lost = lost_in > 0 ? (lost_in + _N - 1) / _N + _P - 1 : 0;
        if (_P > 1 && !hist_ok)
            lost += _P - 1;
        mo->set_lost_timesamples(int32_t(std::min<int64_t>(lost, _B)));

        prev_seq = seq;
        have_prev = true;
        in_buf->mark_frame_empty(unique_name, frame_in);
        out_buf->mark_frame_full(unique_name, frame_out);
        frame_in = (frame_in + 1) % in_buf->num_frames;
        frame_out = (frame_out + 1) % out_buf->num_frames;
    }
}
