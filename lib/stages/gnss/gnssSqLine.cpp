#include "gnssSqLine.hpp"

#include <algorithm> // for min
#include <cmath>     // for cos, sin, floor, fabs, llround, sqrt, norm
#include <iterator>  // for next
#include <numeric>   // for gcd
#include <stdexcept> // for invalid_argument

namespace gnss {

namespace {
constexpr double TWO_PI = 6.283185307179586;
constexpr double MIX_SCALE = 2048.0;
// Quads per block of rotation, over which the wipe's rate is held.
constexpr size_t BLOCK = 1024;
} // namespace

SqLine::SqLine(double sample_rate, double lo_hz, double carrier_hz, int box_quads,
               int dump_quads, double model_max_age_s) :
    _fs(sample_rate), _box(box_quads), _dump(dump_quads), _max_age(model_max_age_s) {
    if (_box < 1 || _dump < 2 * _box)
        throw std::invalid_argument("SqLine: box_quads >= 1 and dump_quads >= 2 box_quads");
    const int64_t fs = std::llround(sample_rate), off = std::llround(carrier_hz - lo_hz);
    if (std::fabs(sample_rate - (double)fs) > 1e-3
        || std::fabs(carrier_hz - lo_hz - (double)off) > 1e-3)
        throw std::invalid_argument("SqLine: the sample rate and the carrier's offset from the "
                                    "LO must be whole Hz");
    const int64_t g = std::gcd(fs, off < 0 ? -off : off);
    _mix_den = fs / g;
    if (_mix_den > 65536)
        throw std::invalid_argument("SqLine: the carrier's offset over the sample rate needs a "
                                    "denominator of at most 65536");
    const int64_t num = off / g;
    _mix.resize(2 * (size_t)_mix_den);
    for (int64_t m = 0; m < _mix_den; ++m) {
        const int64_t r = ((num * m) % _mix_den + _mix_den) % _mix_den;
        const double th = -TWO_PI * (double)r / (double)_mix_den;
        _mix[2 * m] = (int16_t)std::llround(MIX_SCALE * std::cos(th));
        _mix[2 * m + 1] = (int16_t)std::llround(MIX_SCALE * std::sin(th));
    }
    _y2.resize(BLOCK);
    _rot.resize(BLOCK);
}

void SqLine::set_models(const std::vector<SqModel>& models) {
    _pending = models;
    _have_pending = true;
}

std::vector<SqModel> SqLine::models() const {
    std::vector<SqModel> v;
    for (const auto& kv : _lines)
        v.push_back(kv.second.model);
    return v;
}

double SqLine::carrier_at(const SqModel& m, double sample) const {
    const double dt = (sample - (double)m.sample) / _fs;
    return m.carrier_cycles + dt * (m.doppler_hz + 0.5 * m.doppler_hz_per_s * dt);
}

void SqLine::start_dump(int64_t q) {
    _dump_q = q;
    _n_in_dump = 0;
    _sum_y2 = _sum_y4 = 0.0;
    if (_have_pending) {
        _lines.clear();
        for (const SqModel& m : _pending)
            _lines[m.id].model = m;
        _have_pending = false;
    }
    const double stale = 4.0 * (double)q - _max_age * _fs;
    for (auto it = _lines.begin(); it != _lines.end();)
        it = (double)it->second.model.sample < stale ? _lines.erase(it) : std::next(it);
    for (auto& kv : _lines)
        kv.second.z = 0.0;
}

void SqLine::end_dump(std::vector<SqDump>& out) {
    // The dump's middle, in input samples, with y's centre a box after its first quad.
    const double mid = 4.0 * (double)_dump_q + 2.0 * (double)(_dump + _box);
    for (const auto& kv : _lines) {
        SqDump d;
        d.id = kv.first;
        d.sample0 = 4 * _dump_q;
        d.z = kv.second.z;
        const double w = 2.0 * carrier_at(kv.second.model, mid);
        d.wipe_cycles = w - std::floor(w);
        d.sigma = std::sqrt(_sum_y4);
        d.power = _sum_y2 / (double)_dump;
        out.push_back(d);
    }
}

void SqLine::run(int64_t q, size_t n) {
    // y at quad q: the sum of quads q .. q + box - 1, its centre at 4 q + 2 box samples.
    const std::complex<float>* x = _quads.data() + (q - _q0);
    std::complex<float> y = 0.0f;
    for (int b = 0; b < _box; ++b)
        y += x[b];
    for (size_t k = 0; k < n; ++k) {
        if (k > 0)
            y += x[k + _box - 1] - x[k - 1];
        const std::complex<double> yd(y.real(), y.imag());
        const std::complex<double> y2 = yd * yd;
        const double p = std::norm(yd);
        _sum_y2 += p;
        _sum_y4 += p * p;
        _y2[k] = y2;
    }
    const double centre = 4.0 * (double)q + 2.0 * (double)_box;
    for (auto& kv : _lines) {
        const SqModel& m = kv.second.model;
        const double w = 2.0 * carrier_at(m, centre);
        const double dt = (centre - (double)m.sample) / _fs;
        const double step = 2.0 * (m.doppler_hz + m.doppler_hz_per_s * dt) * 4.0 / _fs;
        std::complex<double> r = std::polar(1.0, -TWO_PI * (w - std::floor(w)));
        const std::complex<double> rs = std::polar(1.0, -TWO_PI * step);
        std::complex<double> z = 0.0;
        for (size_t k = 0; k < n; ++k) {
            z += _y2[k] * r;
            r *= rs;
        }
        kv.second.z += z;
    }
    _n_in_dump += (int)n;
}

void SqLine::process(const int8_t* iq, size_t n, int64_t seq, std::vector<SqDump>& out) {
    if (seq != _end || seq % 4 != 0 || n % 4 != 0) {
        // The first frame, or a gap: start again at the next whole dump.
        _quads.clear();
        _dump_q = -1;
        _end = -1;
        if (seq % 4 != 0 || n % 4 != 0)
            return;
        _q0 = seq / 4;
        _next_q = _q0;
    }
    _end = seq + (int64_t)n;

    // Mix and sum quads.
    const size_t nq = n / 4, have = _quads.size();
    _quads.resize(have + nq);
    int64_t mi = seq % _mix_den;
    for (size_t k = 0; k < nq; ++k) {
        int32_t re = 0, im = 0;
        for (int u = 0; u < 4; ++u) {
            const int32_t xr = iq[8 * k + 2 * u], xi = iq[8 * k + 2 * u + 1];
            const int32_t cr = _mix[2 * mi], ci = _mix[2 * mi + 1];
            re += xr * cr - xi * ci;
            im += xr * ci + xi * cr;
            if (++mi == _mix_den)
                mi = 0;
        }
        _quads[have + k] = std::complex<float>((float)re / (float)MIX_SCALE,
                                               (float)im / (float)MIX_SCALE);
    }

    // Box, square and dump every quad whose box is in hand.
    const int64_t last = _q0 + (int64_t)_quads.size() - _box; // the last quad that can be boxed
    while (_next_q <= last) {
        if (_dump_q < 0) {
            const int64_t d = ((_next_q + _dump - 1) / _dump) * _dump;
            if (d > last)
                break;
            _next_q = d;
            start_dump(d);
        }
        const int64_t end = std::min(_dump_q + _dump, last + 1);
        const size_t m = (size_t)std::min<int64_t>(end - _next_q, (int64_t)BLOCK);
        run(_next_q, m);
        _next_q += (int64_t)m;
        if (_next_q == _dump_q + _dump) {
            end_dump(out);
            start_dump(_next_q);
        }
    }

    // Keep the quads from the next to box on.
    _quads.erase(_quads.begin(), _quads.begin() + (_next_q - _q0));
    _q0 = _next_q;
}

} // namespace gnss
