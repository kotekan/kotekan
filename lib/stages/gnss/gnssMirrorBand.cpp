#include "gnssMirrorBand.hpp"

#include "fftwPlannerLock.hpp" // for fftw_planner_mutex

#include <cmath>     // for llround, fabs, floor, sqrt, M_PI
#include <cstring>   // for memcpy
#include <mutex>     // for lock_guard
#include <numeric>   // for gcd
#include <stdexcept> // for invalid_argument, runtime_error

namespace gnss {

namespace {

/// @p x / @p unit as a whole number; throws if it is not one.
int64_t whole(double x, double unit, const char* what) {
    const double r = x / unit;
    const int64_t k = std::llround(r);
    if (std::fabs(r - (double)k) > 1e-6)
        throw std::invalid_argument(std::string("MirrorBand: ") + what + " is not a whole number"
                                    + " of transform bins");
    return k;
}

} // namespace

MirrorBand::MirrorBand(double sample_rate, double lo_hz, double carrier_hz, double channel_hz,
                       int min_freq_id, int max_freq_id, const std::string& wisdom_file) {
    // sample_rate / channel_hz in lowest terms is _n / _m: a block of _n samples has bins of
    // channel_hz / _m. Doubled so that half-hertz rates are whole.
    const int64_t fs2 = std::llround(2 * sample_rate);
    const int64_t ch2 = std::llround(2 * channel_hz);
    if (fs2 <= 0 || ch2 <= 0 || std::fabs(fs2 - 2 * sample_rate) > 1e-3
        || std::fabs(ch2 - 2 * channel_hz) > 1e-3 || ch2 >= fs2)
        throw std::invalid_argument("MirrorBand: sample_rate and channel_hz must be positive "
                                    "multiples of 0.5 Hz, the channels narrower than the band");
    if (max_freq_id < min_freq_id)
        throw std::invalid_argument("MirrorBand: max_freq_id is below min_freq_id");
    const int64_t g = std::gcd(fs2, ch2);
    _n = (size_t)(fs2 / g);
    _m = (size_t)(ch2 / g);
    _n_chan = (size_t)(max_freq_id - min_freq_id + 1);
    const double bin_hz = sample_rate / (double)_n;
    _refl = whole(2 * (carrier_hz - lo_hz), bin_hz, "2 (carrier_hz - lo_hz)");

    // Channel bins -mh ... m - 1 - mh about the centre, in transform order.
    const int64_t n = (int64_t)_n, m = (int64_t)_m, mh = m / 2;
    _direct_src.resize(_n_chan * _m);
    _mirror_src.resize(_n_chan * _m);
    for (size_t i = 0; i < _n_chan; ++i) {
        const int64_t centre =
            whole((min_freq_id + (double)i) * channel_hz - lo_hz, bin_hz, "a channel centre");
        for (int64_t j = -mh; j < m - mh; ++j) {
            const int64_t k = centre + j, km = _refl - k;
            if (2 * k <= -n || 2 * k >= n || 2 * km <= -n || 2 * km >= n)
                throw std::invalid_argument("MirrorBand: a channel or its mirror is outside the "
                                            "sampled band");
            const size_t p = i * _m + (size_t)((j + m) % m);
            _direct_src[p] = (int)((k + n) % n);
            _mirror_src[p] = (int)((km + n) % n);
        }
    }
    _scale = 1.0f / std::sqrt((float)_n * (float)_m);

    std::lock_guard<std::mutex> lock(fftw_planner_mutex());
    _in = fftwf_alloc_complex(_n);
    _spec = fftwf_alloc_complex(_n);
    _bins = fftwf_alloc_complex(_n_chan * _m);
    _out = fftwf_alloc_complex(_n_chan * _m);
    if (!wisdom_file.empty()) {
        if (fftwf_import_wisdom_from_filename(wisdom_file.c_str()))
            _fwd = fftwf_plan_dft_1d((int)_n, _in, _spec, FFTW_FORWARD,
                                     FFTW_MEASURE | FFTW_WISDOM_ONLY);
        if (_fwd == nullptr) {
            release();
            throw std::runtime_error("MirrorBand: " + wisdom_file + " has no plan for a "
                                     + std::to_string(_n) + "-point transform (fftwf-wisdom -m "
                                     + "-o FILE cof" + std::to_string(_n) + ")");
        }
    } else {
        _fwd = fftwf_plan_dft_1d((int)_n, _in, _spec, FFTW_FORWARD, FFTW_ESTIMATE);
    }
    const int len = (int)_m;
    _inv = fftwf_plan_many_dft(1, &len, (int)_n_chan, _bins, nullptr, 1, len, _out, nullptr, 1, len,
                               FFTW_BACKWARD, FFTW_ESTIMATE);
}

MirrorBand::~MirrorBand() {
    std::lock_guard<std::mutex> lock(fftw_planner_mutex());
    release();
}

void MirrorBand::release() {
    if (_fwd)
        fftwf_destroy_plan(_fwd);
    if (_inv)
        fftwf_destroy_plan(_inv);
    fftwf_free(_in);
    fftwf_free(_spec);
    fftwf_free(_bins);
    fftwf_free(_out);
}

void MirrorBand::process(const int8_t* iq, std::complex<float>* mirror, std::complex<float>* direct,
                         size_t stride) {
    for (size_t i = 0; i < _n; ++i) {
        _in[i][0] = iq[2 * i];
        _in[i][1] = iq[2 * i + 1];
    }
    fftwf_execute(_fwd);
    transform(_mirror_src, true, mirror, stride);
    if (direct != nullptr)
        transform(_direct_src, false, direct, stride);
}

void MirrorBand::set_shift(double samples) {
    if (!(samples >= 0) || samples >= (double)_n / (double)_m)
        throw std::invalid_argument("MirrorBand: the shift must be in [0, one channel sample)");
    _shift = samples;
    _ramp.clear();
    if (samples == 0)
        return;
    // Bin j from a channel's centre turns by j * samples / _n cycles; position q of a channel's
    // bins holds j = q, or q - _m past the middle (as the constructor lays them out).
    _ramp.resize(_m);
    const int64_t m = (int64_t)_m, mh = m / 2;
    for (int64_t q = 0; q < m; ++q) {
        const int64_t j = q < m - mh ? q : q - m;
        _ramp[q] = std::polar(1.0f, (float)(2 * M_PI * (double)j * samples / (double)_n));
    }
}

void MirrorBand::transform(const std::vector<int>& src, bool conj, std::complex<float>* dst,
                           size_t stride) {
    const float im = conj ? -_scale : _scale;
    for (size_t b = 0; b < src.size(); ++b) {
        _bins[b][0] = _scale * _spec[src[b]][0];
        _bins[b][1] = im * _spec[src[b]][1];
    }
    if (!_ramp.empty()) {
        auto* bins = reinterpret_cast<std::complex<float>*>(_bins);
        for (size_t b = 0; b < src.size(); ++b)
            bins[b] *= _ramp[b % _m];
    }
    fftwf_execute(_inv);
    // fftwf_complex has the layout of std::complex<float> (FFTW manual, 4.1.1).
    for (size_t i = 0; i < _n_chan; ++i)
        std::memcpy(static_cast<void*>(dst + i * stride), _out + i * _m,
                    _m * sizeof(fftwf_complex));
}

double MirrorBand::rotation_cycles(int64_t block_start, size_t m, double phase_cycles) const {
    // The reflection mixes by _refl bins per input sample: _refl * s / _n cycles at input sample
    // s, here s = block_start + shift + m * _n / _m, the whole samples kept exact in integers.
    const int64_t n = (int64_t)_n, mm = (int64_t)_m;
    const double advance = (double)((_refl * (block_start % n)) % n) / (double)n
                           + (double)((_refl * (int64_t)m) % mm) / (double)mm
                           + (double)_refl * _shift / (double)n;
    const double r = 2.0 * phase_cycles - advance;
    return r - std::floor(r);
}

} // namespace gnss
