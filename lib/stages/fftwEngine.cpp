#include "fftwEngine.hpp"

#include "Config.hpp"          // for Config
#include "NDArray.hpp"         // for GenericNDArray
#include "StageFactory.hpp"    // for REGISTER_KOTEKAN_STAGE
#include "airspyFrameDesc.hpp" // for make_fengine_desc
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "fftwPlannerLock.hpp" // for fftw_planner_mutex
#include "kotekanLogging.hpp"  // for DEBUG, FATAL_ERROR
#include "pfbPrototype.hpp"    // for pfb_prototype, pfb_push, pfb_fold, pfb_window_from_string
#include "DataType.hpp"        // for int4x2_swapped_withoffset_t
#include "prometheusMetrics.hpp" // for Metrics, Counter

#include "fmt.hpp" // for compile_string_to_view

#include <cmath>      // for nearbyintf
#include <complex>    // for complex
#include <exception>  // for exception
#include <functional> // for bind, function
#include <memory>     // for shared_ptr
#include <mutex>      // for mutex, lock_guard
#include <stdint.h>   // for int16_t
#include <string.h>   // for memcpy

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::int4x2_swapped_withoffset_t;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(fftwEngine);

fftwEngine::fftwEngine(Config& config, const std::string& unique_name,
                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&fftwEngine::main_thread, this)),
    real_samples(nullptr), complex_samples(nullptr), spectrum(nullptr), fft_plan(nullptr) {

    in_buf = get_buffer("in_buf");
    in_buf->register_consumer(unique_name);
    out_buf = get_buffer("out_buf");
    out_buf->register_producer(unique_name);

    // Output is cfloat32 1-D regardless of input_type (we accept either int16
    // reals or cint16 IQ pairs upstream, so in_buf's descriptor is intentionally
    // left for the upstream producer to assert). out_buf's descriptor is declared
    // in config (kotekan_buffer: ndarray); require_frame_desc confirms it.
    out_buf->require_frame_desc();

    _spectrum_length = config.get_default<int>(unique_name, "spectrum_length", 128);

    std::string input_type = config.get_default<std::string>(unique_name, "input_type", "complex");
    if (input_type == "real") {
        _real_input = true;
    } else if (input_type == "complex") {
        _real_input = false;
    } else {
        FATAL_ERROR("fftwEngine: unknown input_type '{:s}'; expected 'complex' or 'real'.",
                    input_type);
        return;
    }

    // The complex path swaps the two halves of each spectrum, so it needs an even length.
    if (_spectrum_length < 1 || (!_real_input && _spectrum_length % 2 != 0)) {
        FATAL_ERROR("fftwEngine: spectrum_length must be at least 1, and even for complex "
                    "input; got {:d}.",
                    _spectrum_length);
        return;
    }
    const std::string input_format = config.get_default<std::string>(unique_name, "input_format", "int16");
    if (input_format == "int16") {
        _in_format = InFormat::Int16;
        _in_bytes = 2;
    } else if (input_format == "int8") {
        _in_format = InFormat::Int8;
        _in_bytes = 1;
    } else if (input_format == "uint8") {
        _in_format = InFormat::Uint8;
        _in_bytes = 1;
    } else {
        FATAL_ERROR("fftwEngine: unknown input_format '{:s}'; expected int16, int8 or uint8.",
                    input_format);
        return;
    }
    const std::string output_format =
        config.get_default<std::string>(unique_name, "output_format", "cfloat32");
    if (output_format == "cfloat32") {
        _out_int4 = false;
    } else if (output_format == "int4x2_swapped_withoffset") {
        _out_int4 = true;
    } else {
        FATAL_ERROR("fftwEngine: unknown output_format '{:s}'; expected cfloat32 or "
                    "int4x2_swapped_withoffset.",
                    output_format);
        return;
    }
    if (_out_int4) {
        // One gain per output bin: the spectrum is multiplied by it, rounded and clipped to [-7, 7].
        const float g = config.get_default<float>(unique_name, "quant_gain", 1.0f);
        _gains.assign(_spectrum_length, g);
        if (config.exists(unique_name, "channel_gains")) {
            auto cg = config.get<std::vector<float>>(unique_name, "channel_gains");
            if ((int)cg.size() != _spectrum_length) {
                FATAL_ERROR("fftwEngine: channel_gains has {:d} entries, need spectrum_length = "
                            "{:d}.",
                            (int)cg.size(), _spectrum_length);
                return;
            }
            for (int i = 0; i < _spectrum_length; i++)
                _gains[i] *= cg[i];
        }
    }

    // A transform reads (2 or 1) * spectrum_length * bytes-per-sample (real) or one complex sample
    // per bin (complex) and writes spectrum_length bins of 8 bytes (cfloat32) or 1 byte (int4+4).
    const size_t transform_bytes =
        (_real_input ? 2 : 2) * (size_t)_spectrum_length * (size_t)_in_bytes;
    const size_t out_bin_bytes = _out_int4 ? 1 : sizeof(fftwf_complex);
    const size_t transforms = in_buf->frame_size / transform_bytes;
    if (in_buf->frame_size % transform_bytes != 0
        || out_buf->frame_size != transforms * _spectrum_length * out_bin_bytes) {
        FATAL_ERROR("fftwEngine: in_buf frames ({:d} B) must hold whole transforms of {:d} B, "
                    "and out_buf frames must be {:d} B per transform (got {:d} B total).",
                    in_buf->frame_size, transform_bytes, _spectrum_length * out_bin_bytes,
                    out_buf->frame_size);
        return;
    }

    const int fft_len = _real_input ? _spectrum_length * 2 : _spectrum_length;
    _num_taps = config.get_default<int>(unique_name, "num_taps", 1);
    if (_num_taps < 1) {
        FATAL_ERROR("fftwEngine: num_taps must be at least 1, got {:d}.", _num_taps);
        return;
    }
    if (_num_taps > 1) {
        const std::string window =
            config.get_default<std::string>(unique_name, "pfb_window", "hamming");
        try {
            _proto = pfb_prototype(fft_len, _num_taps, pfb_window_from_string(window));
        } catch (const std::exception& e) {
            FATAL_ERROR("fftwEngine: {:s}", e.what());
            return;
        }
        if (_real_input) {
            _hist_real.assign(fft_len * _num_taps, 0.0f);
            _block_real.resize(fft_len);
        } else {
            _hist_complex.assign(fft_len * _num_taps, 0.0f);
            _block_complex.resize(fft_len);
        }
    }

    // fftwf_malloc is thread-safe; only the planner call needs the lock.
    std::lock_guard<std::mutex> planner_lock(fftw_planner_mutex());
    if (_real_input) {
        real_samples = (float*)fftwf_malloc(sizeof(float) * fft_len);
        spectrum = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * (fft_len / 2 + 1));
        fft_plan = fftwf_plan_dft_r2c_1d(fft_len, real_samples, spectrum, FFTW_ESTIMATE);
    } else {
        complex_samples = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * _spectrum_length);
        spectrum = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * _spectrum_length);
        fft_plan =
            fftwf_plan_dft_1d(_spectrum_length, complex_samples, spectrum, -1, FFTW_ESTIMATE);
    }
}

fftwEngine::~fftwEngine() {
    if (fft_plan) {
        std::lock_guard<std::mutex> planner_lock(fftw_planner_mutex());
        fftwf_destroy_plan(fft_plan);
    }
    if (real_samples)
        fftwf_free(real_samples);
    if (complex_samples)
        fftwf_free(complex_samples);
    if (spectrum)
        fftwf_free(spectrum);
}

void fftwEngine::main_thread() {
    frame_in = 0;
    frame_out = 0;

    auto& clipped = Metrics::instance().add_counter("kotekan_fftw_requant_clipped_total", unique_name);
    auto& quantized = Metrics::instance().add_counter("kotekan_fftw_requant_values_total", unique_name);
    uint64_t n_clipped = 0, n_values = 0;
    std::vector<fftwf_complex> shifted(_spectrum_length);

    // Sample j of the input frame as float.
    auto sample = [this](const void* base, size_t j) -> float {
        switch (_in_format) {
            case InFormat::Int16:
                return (float)((const int16_t*)base)[j];
            case InFormat::Int8:
                return (float)((const int8_t*)base)[j];
            default:
                return (float)((const uint8_t*)base)[j] - 128.0f;
        }
    };
    auto q4 = [&](float v, float g) -> int8_t {
        float r = nearbyintf(v * g);
        n_values++;
        if (r > 7.0f) {
            n_clipped++;
            return 7;
        }
        if (r < -7.0f) {
            n_clipped++;
            return -7;
        }
        return (int8_t)r;
    };
    // Write bins [0, n) of the (already ordered) spectrum `bins` to the output frame.
    auto emit = [&](uint8_t*& out, const fftwf_complex* bins) {
        if (!_out_int4) {
            memcpy(out, bins, sizeof(fftwf_complex) * _spectrum_length);
            out += sizeof(fftwf_complex) * _spectrum_length;
            return;
        }
        for (int i = 0; i < _spectrum_length; i++) {
            // CHIME convention: imaginary in the low nibble, real in the high nibble.
            int4x2_swapped_withoffset_t v(q4(bins[i][1], _gains[i]), q4(bins[i][0], _gains[i]));
            out[i] = v.val;
        }
        out += _spectrum_length;
    };

    while (!stop_thread) {
        const void* in_local = in_buf->wait_for_full_frame(unique_name, frame_in);
        if (in_local == nullptr)
            break;
        uint8_t* out_local = out_buf->wait_for_empty_frame(unique_name, frame_out);
        if (out_local == nullptr)
            break;

        const int samples_per_input_frame = in_buf->frame_size / _in_bytes;

        if (_real_input) {
            const int fft_len = _spectrum_length * 2;
            for (int j = 0; j < samples_per_input_frame; j += fft_len) {
                DEBUG("Running real FFT, {:f}", sample(in_local, j));
                if (_num_taps > 1) {
                    for (int i = 0; i < fft_len; i++) {
                        _block_real[i] = sample(in_local, i + j) / _spectrum_length;
                    }
                    pfb_push(_hist_real.data(), _block_real.data(), fft_len, _num_taps);
                    pfb_fold(_hist_real.data(), _proto.data(), fft_len, _num_taps, real_samples);
                } else {
                    for (int i = 0; i < fft_len; i++) {
                        real_samples[i] = sample(in_local, i + j) / _spectrum_length;
                    }
                }
                fftwf_execute(fft_plan);
                // r2c gives fft_len/2+1 = _spectrum_length+1 bins; we drop Nyquist.
                emit(out_local, spectrum);
            }
        } else {
            // Complex IQ: each input sample is an int16 pair, so step by 2*_spectrum_length ints.
            for (int j = 0; j < samples_per_input_frame / 2; j += _spectrum_length) {
                DEBUG("Running complex FFT, {:f}", sample(in_local, 2 * j));
                if (_num_taps > 1) {
                    for (int i = 0; i < _spectrum_length; i++) {
                        _block_complex[i] =
                            std::complex<float>(sample(in_local, 2 * (i + j)), sample(in_local, 2 * (i + j) + 1));
                    }
                    pfb_push(_hist_complex.data(), _block_complex.data(), _spectrum_length,
                             _num_taps);
                    // fftwf_complex has the layout of std::complex<float> (FFTW manual, 4.1.1).
                    pfb_fold(_hist_complex.data(), _proto.data(), _spectrum_length, _num_taps,
                             reinterpret_cast<std::complex<float>*>(complex_samples));
                } else {
                    for (int i = 0; i < _spectrum_length; i++) {
                        complex_samples[i][0] = sample(in_local, 2 * (i + j));
                        complex_samples[i][1] = sample(in_local, 2 * (i + j) + 1);
                    }
                }
                fftwf_execute(fft_plan);
                // Shift DC into the centre.
                memcpy(shifted.data(), spectrum + _spectrum_length / 2,
                       sizeof(fftwf_complex) * _spectrum_length / 2);
                memcpy(shifted.data() + _spectrum_length / 2, spectrum,
                       sizeof(fftwf_complex) * _spectrum_length / 2);
                emit(out_local, shifted.data());
            }
        }

        in_buf->mark_frame_empty(unique_name, frame_in);
        out_buf->mark_frame_full(unique_name, frame_out);
        if (_out_int4) {
            clipped.inc(n_clipped);
            quantized.inc(n_values);
            n_clipped = n_values = 0;
        }
        frame_in = (frame_in + 1) % in_buf->num_frames;
        frame_out = (frame_out + 1) % out_buf->num_frames;
    }
}
