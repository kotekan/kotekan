#include "fftwEngine.hpp"

#include "Config.hpp"           // for Config
#include "GnssChanMetadata.hpp" // for get_gnss_chan_metadata, metadata_is_gnss_chan
#include "NDArray.hpp"          // for GenericNDArray
#include "StageFactory.hpp"     // for REGISTER_KOTEKAN_STAGE
#include "airspyFrameDesc.hpp"  // for make_fengine_desc
#include "buffer.hpp"           // for Buffer
#include "bufferContainer.hpp"  // for bufferContainer
#include "fftwPlannerLock.hpp"  // for fftw_planner_mutex
#include "kotekanLogging.hpp"   // for DEBUG, FATAL_ERROR
#include "pfbPrototype.hpp"     // for pfb_prototype, pfb_push, pfb_fold, pfb_window_from_string

#include "fmt.hpp" // for compile_string_to_view

#include <complex>    // for complex
#include <exception>  // for exception
#include <functional> // for bind, function
#include <memory>     // for shared_ptr
#include <mutex>      // for mutex, lock_guard
#include <stdint.h>   // for int16_t, int8_t
#include <string.h>   // for memcpy

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(fftwEngine);

fftwEngine::fftwEngine(Config& config, const std::string& unique_name,
                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&fftwEngine::main_thread, this)),
    real_samples(nullptr), complex_samples(nullptr), spectrum(nullptr), fft_plan(nullptr) {

    in_buf = get_buffer("in_buf");
    in_buf->register_consumer(unique_name);
    out_buf = get_buffer("out_buf");
    out_buf->register_producer(unique_name);

    // Output is cfloat32 1-D regardless of input_type (we accept int16 reals or
    // cint16 or cint8 IQ pairs upstream, so in_buf's descriptor is intentionally
    // left for the upstream producer to assert). out_buf's descriptor is declared
    // in config (kotekan_buffer: ndarray); require_frame_desc confirms it.
    out_buf->require_frame_desc();

    _spectrum_length = config.get_default<int>(unique_name, "spectrum_length", 128);

    std::string input_type = config.get_default<std::string>(unique_name, "input_type", "complex");
    if (input_type == "real") {
        _real_input = true;
    } else if (input_type == "complex") {
        _real_input = false;
    } else if (input_type == "complex_int8") {
        _real_input = false;
        _int8_input = true;
    } else {
        FATAL_ERROR("fftwEngine: unknown input_type '{:s}'; expected 'complex', 'complex_int8' "
                    "or 'real'.",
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
    // A transform reads 4 * spectrum_length bytes of int16 in either mode (half that of
    // int8 pairs) and writes spectrum_length fftwf_complex bins, so an output frame is
    // twice the input frame (four times for int8).
    const size_t transform_bytes = (_int8_input ? 2 : 4) * (size_t)_spectrum_length;
    const size_t out_per_in = (sizeof(fftwf_complex) * _spectrum_length) / transform_bytes;
    if (in_buf->frame_size % transform_bytes != 0
        || out_buf->frame_size != out_per_in * in_buf->frame_size) {
        FATAL_ERROR("fftwEngine: in_buf frames ({:d} B) must hold whole transforms of {:d} B, "
                    "and out_buf frames ({:d} B) must be {:d} times their size.",
                    in_buf->frame_size, transform_bytes, out_buf->frame_size, out_per_in);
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

    while (!stop_thread) {
        int16_t* in_local = (int16_t*)in_buf->wait_for_full_frame(unique_name, frame_in);
        if (in_local == nullptr)
            break;
        fftwf_complex* out_local =
            (fftwf_complex*)out_buf->wait_for_empty_frame(unique_name, frame_out);
        if (out_local == nullptr)
            break;

        // Complex samples: 2 bytes each for int8 I/Q, 4 for int16.
        const int complex_samples = in_buf->frame_size / (_int8_input ? 2 : 4);

        if (_int8_input) {
            complex_transforms((const int8_t*)in_local, complex_samples, out_local);
        } else if (_real_input) {
            const int fft_len = _spectrum_length * 2;
            const int real_samples_in = in_buf->frame_size / sizeof(int16_t);
            for (int j = 0; j < real_samples_in; j += fft_len) {
                DEBUG("Running real FFT, {:d}", in_local[j]);
                if (_num_taps > 1) {
                    for (int i = 0; i < fft_len; i++) {
                        _block_real[i] = (float)in_local[i + j] / _spectrum_length;
                    }
                    pfb_push(_hist_real.data(), _block_real.data(), fft_len, _num_taps);
                    pfb_fold(_hist_real.data(), _proto.data(), fft_len, _num_taps, real_samples);
                } else {
                    for (int i = 0; i < fft_len; i++) {
                        real_samples[i] = (float)in_local[i + j] / _spectrum_length;
                    }
                }
                fftwf_execute(fft_plan);
                // r2c gives fft_len/2+1 = _spectrum_length+1 bins; we drop Nyquist.
                memcpy(out_local, spectrum, sizeof(fftwf_complex) * _spectrum_length);
                out_local += _spectrum_length;
            }
        } else {
            complex_transforms(in_local, complex_samples, out_local);
        }

        // The spectra start at the frame's first sample.
        if (metadata_is_gnss_chan(in_buf) && metadata_is_gnss_chan(out_buf)) {
            out_buf->allocate_new_metadata_object(frame_out);
            get_gnss_chan_metadata(out_buf, frame_out)->sample_seq =
                get_gnss_chan_metadata(in_buf, frame_in)->sample_seq;
        }

        in_buf->mark_frame_empty(unique_name, frame_in);
        out_buf->mark_frame_full(unique_name, frame_out);
        frame_in = (frame_in + 1) % in_buf->num_frames;
        frame_out = (frame_out + 1) % out_buf->num_frames;
    }
}

template<typename T>
void fftwEngine::complex_transforms(const T* in_local, int num_samples, fftwf_complex* out_local) {
    // Complex IQ: each input sample is a pair of T, so step by 2*_spectrum_length values.
    for (int j = 0; j < num_samples; j += _spectrum_length) {
        DEBUG("Running complex FFT, {:d}", in_local[2 * j]);
        if (_num_taps > 1) {
            for (int i = 0; i < _spectrum_length; i++) {
                _block_complex[i] =
                    std::complex<float>(in_local[2 * (i + j)], in_local[2 * (i + j) + 1]);
            }
            pfb_push(_hist_complex.data(), _block_complex.data(), _spectrum_length, _num_taps);
            // fftwf_complex has the layout of std::complex<float> (FFTW manual, 4.1.1).
            pfb_fold(_hist_complex.data(), _proto.data(), _spectrum_length, _num_taps,
                     reinterpret_cast<std::complex<float>*>(complex_samples));
        } else {
            for (int i = 0; i < _spectrum_length; i++) {
                complex_samples[i][0] = in_local[2 * (i + j)];
                complex_samples[i][1] = in_local[2 * (i + j) + 1];
            }
        }
        fftwf_execute(fft_plan);
        // Shift DC into the centre.
        memcpy(out_local, spectrum + _spectrum_length / 2,
               sizeof(fftwf_complex) * _spectrum_length / 2);
        memcpy(out_local + _spectrum_length / 2, spectrum,
               sizeof(fftwf_complex) * _spectrum_length / 2);
        out_local += _spectrum_length;
    }
}
