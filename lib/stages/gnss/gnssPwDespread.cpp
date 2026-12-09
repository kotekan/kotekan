#include "gnssPwDespread.hpp"

#include <algorithm> // for max, min, sort, fill, copy
#include <cmath>     // for ceil, floor, llround, round, sqrt, log10, atan2, cos, sin, fabs
#include <iterator>  // for next
#include <numeric>   // for gcd
#include <stdexcept> // for invalid_argument

namespace gnss {

namespace {

constexpr double TWO_PI = 6.283185307179586;
// The mix table's amplitude: its products with int8 input stay far inside int32.
constexpr double MIX_SCALE = 2048.0;
// Samples per block of running sum, sized to stay in cache.
constexpr size_t BLOCK = 65536;
// The loop's largest step, chips.
constexpr double MAX_STEP = 0.25;
// 32.32 fixed point.
constexpr double FIX = 4294967296.0;
// Taps a search may have, and chips a dump may have.
constexpr size_t MAX_TAPS = 64;
constexpr int MAX_DUMP_CHIPS = 63;

int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0)))
        --q;
    return q;
}

} // namespace

PwDespread::PwDespread(double sample_rate, double lo_hz, double carrier_hz, const PwParams& params,
                       const gps_p::Tables& tables) :
    _fs(sample_rate), _chip_per_sample(gps_p::CHIP_RATE_HZ / sample_rate),
    _chip_per_cycle(gps_p::CHIP_RATE_HZ / carrier_hz), _p(params), _tables(tables) {
    if (_p.dump_chips <= 0 || _p.dump_chips > MAX_DUMP_CHIPS || _p.record_dumps <= 0
        || gps_p::X1_CHIPS % _p.dump_chips != 0
        || (gps_p::X1_CHIPS / _p.dump_chips) % _p.record_dumps != 0)
        throw std::invalid_argument("PwDespread: an X1 epoch must be whole records of whole "
                                    "dumps");
    if (_p.search_step <= 0.0 || _p.search_chips < 0.0 || _p.dll_spacing <= 0.0
        || _p.dll_spacing >= 1.0 || _p.search_s <= 0.0 || _p.dll_s <= 0.0 || _p.axis_s <= 0.0
        || _p.max_searching < 1 || 2 * (size_t)(_p.search_chips / _p.search_step) + 2 > MAX_TAPS)
        throw std::invalid_argument("PwDespread: bad search, loop or axis settings");
    _week_dumps = gps_p::WEEK_CHIPS / _p.dump_chips;

    const int64_t fs = std::llround(sample_rate), off = std::llround(carrier_hz - lo_hz);
    if (std::fabs(sample_rate - (double)fs) > 1e-3
        || std::fabs(carrier_hz - lo_hz - (double)off) > 1e-3)
        throw std::invalid_argument("PwDespread: the sample rate and the carrier's offset from "
                                    "the LO must be whole Hz");
    const int64_t g = std::gcd(fs, off < 0 ? -off : off);
    _mix_den = fs / g;
    if (_mix_den > 65536)
        throw std::invalid_argument("PwDespread: the carrier's offset over the sample rate needs "
                                    "a denominator of at most 65536");
    const int64_t num = off / g;
    _mix.resize(2 * (size_t)_mix_den);
    for (int64_t m = 0; m < _mix_den; ++m) {
        const int64_t r = ((num * m) % _mix_den + _mix_den) % _mix_den;
        const double th = -TWO_PI * (double)r / (double)_mix_den;
        _mix[2 * m] = (int16_t)std::llround(MIX_SCALE * std::cos(th));
        _mix[2 * m + 1] = (int16_t)std::llround(MIX_SCALE * std::sin(th));
    }

    // A dump's sums span its chips, from its latest tap (search_chips or dll_spacing after)
    // to its earliest (ref_chips or search_chips before), and a search or loop step moves the
    // next dump back by up to search_chips + dll_spacing.
    const double back = _p.dump_chips + std::max(_p.search_chips, _p.dll_spacing)
                        + std::max(_p.ref_chips, _p.search_chips) + _p.search_chips + _p.dll_spacing
                        + 1.0;
    _lookbehind = (size_t)std::ceil(back / _chip_per_sample / 0.99) + 8;
    _sum.assign(2 * (_lookbehind + BLOCK + 1), 0);
}

double PwDespread::doppler_at(const Sat& s, double dt) const {
    return s.model.doppler_hz + s.model.doppler_hz_per_s * dt;
}

double PwDespread::carrier_at(const Sat& s, double dt) const {
    return s.model.carrier_cycles + dt * (s.model.doppler_hz + 0.5 * s.model.doppler_hz_per_s * dt);
}

void PwDespread::seed(Sat& s, int64_t x) {
    const PwModel& m = s.model;
    const double dn = (double)(x - m.sample), dt = dn / _fs;
    // The model's code phase at x: the chip rate, plus the code Doppler from the carrier's.
    const double c = m.chip_frac + _chip_per_sample * dn
                     + _chip_per_cycle * dt * (m.doppler_hz + 0.5 * m.doppler_hz_per_s * dt);
    const double cf = std::floor(c);
    const int64_t total = m.chip_int + (int64_t)cf;
    int64_t j = floor_div(total, _p.dump_chips);
    const double into = (double)(total - j * _p.dump_chips) + (c - cf);
    double ahead = 0.0;
    if (into > 0.0) {
        ++j;
        ahead = (double)_p.dump_chips - into;
    }
    const double adv = ahead / (_chip_per_sample + _chip_per_cycle * doppler_at(s, dt) / _fs);
    const double ai = std::floor(adv);
    s.pos_int = x + (int64_t)ai;
    s.pos_frac = adv - ai;
    const int64_t w = floor_div(j, _week_dumps);
    s.week = m.week + (int)w;
    s.j = j - w * _week_dumps;
    s.offset = 0.0;
}

void PwDespread::start_search(Sat& s, int64_t x) {
    s.state = State::SEARCH;
    seed(s, x);
    s.taps.clear();
    const int n = (int)std::floor(_p.search_chips / _p.search_step + 1e-9);
    for (int i = -n; i <= n; ++i)
        s.taps.push_back(i * _p.search_step);
    s.taps.push_back(_p.ref_chips);
    s.power.assign(s.taps.size(), 0.0);
    s.count.assign(s.taps.size(), 0);
    s.stride = 1;
    s.n_dumps = 0;
    s.window_dumps = std::llround(_p.search_s * gps_p::CHIP_RATE_HZ / _p.dump_chips);
    s.rec_ok = false;
    ++s.searches;
}

void PwDespread::set_models(const std::vector<PwModel>& models) {
    std::map<int, Sat> next;
    for (const PwModel& m : models) {
        auto it = _sats.find(m.prn);
        Sat s = it == _sats.end() ? Sat() : std::move(it->second);
        s.model = m;
        next[m.prn] = std::move(s);
    }
    _sats.swap(next);
}

void PwDespread::shift(Sat& s, double chips) {
    const double dn = (double)(s.pos_int - s.model.sample) + s.pos_frac;
    const double rate = _chip_per_sample + _chip_per_cycle * doppler_at(s, dn / _fs) / _fs;
    const double f = s.pos_frac - chips / rate, fi = std::floor(f);
    s.pos_int += (int64_t)fi;
    s.pos_frac = f - fi;
}

void PwDespread::end_window(Sat& s) {
    const size_t nt = s.taps.size();
    std::vector<double> mean(nt);
    for (size_t t = 0; t < nt; ++t)
        mean[t] = s.count[t] ? s.power[t] / (double)s.count[t] : 0.0;
    const double ref = mean[nt - 1];
    if (s.state == State::SEARCH) {
        const double sigma = 1.0 / std::sqrt((double)s.n_dumps);
        size_t best = 0;
        for (size_t i = 1; i + 1 < nt; ++i)
            if (mean[i] > mean[best])
                best = i;
        const double ex = ref > 0.0 ? mean[best] / ref - 1.0 : 0.0;
        s.excess = ex;
        if (ex <= _p.detect_sigma * sigma) {
            s.state = State::WAIT;
            return;
        }
        double o = s.taps[best];
        if (best > 0 && best + 2 < nt) {
            const double a = mean[best - 1], b = mean[best], c = mean[best + 1];
            const double d = a - 2.0 * b + c;
            if (d < 0.0)
                o += std::max(-0.5, std::min(0.5, 0.5 * (a - c) / d)) * _p.search_step;
        }
        s.offset += o;
        shift(s, o);
        s.state = State::TRACK;
        s.taps = {0.0, -_p.dll_spacing, _p.dll_spacing, _p.ref_chips};
        s.stride = _p.tap_stride;
        s.window_dumps = std::llround(_p.dll_s * gps_p::CHIP_RATE_HZ / _p.dump_chips);
        s.n_low = 0;
    } else {
        // The prompt's noise from the noise tap's dumps, the excess against it from all.
        const double sigma = 1.0 / std::sqrt((double)s.count[nt - 1]);
        const double p = mean[0] - ref, e = mean[1] - ref, l = mean[2] - ref;
        s.excess = ref > 0.0 ? p / ref : 0.0;
        if (s.excess < _p.lose_sigma * sigma) {
            if (++s.n_low >= _p.lose_windows) {
                ++s.losses;
                s.state = State::WAIT;
                return;
            }
        } else {
            s.n_low = 0;
            // For an ideal triangle (l - e) / p is 4 (1 - dll_spacing) tau, tau the code
            // phase error in chips; a front end's wider one gives less, and a slower loop.
            const double tau = (l - e) / (4.0 * (1.0 - _p.dll_spacing) * p);
            shift(s, std::max(-MAX_STEP, std::min(MAX_STEP, _p.dll_gain * tau)));
        }
        // The tracked code phase against the model's, which a newer model may have moved.
        const PwModel& m = s.model;
        const double dn = (double)(s.pos_int - m.sample) + s.pos_frac, dt = dn / _fs;
        const double cm = m.chip_frac + _chip_per_sample * dn
                          + _chip_per_cycle * dt * (m.doppler_hz + 0.5 * m.doppler_hz_per_s * dt);
        const int64_t whole =
            (int64_t)(s.week - m.week) * gps_p::WEEK_CHIPS + s.j * _p.dump_chips - m.chip_int;
        s.offset = (double)whole - cm;
        if (std::fabs(s.offset) > _p.search_chips + 2.0) {
            ++s.losses;
            s.state = State::WAIT;
            return;
        }
    }
    s.power.assign(s.taps.size(), 0.0);
    s.count.assign(s.taps.size(), 0);
    s.n_dumps = 0;
}

void PwDespread::finish_dump(Sat& s, const std::complex<float>& z, int64_t end_sample,
                             std::vector<PwRecord>& out) {
    if (s.j % _p.record_dumps == 0) {
        s.rec_ok = true;
        s.rec.prn = s.model.prn;
        s.rec.week = s.week;
        s.rec.j0 = s.j;
        s.rec.dumps.clear();
        s.rec_q = 0.0;
    }
    if (!s.rec_ok)
        return;
    s.rec.dumps.push_back(z);
    const std::complex<double> zd(z.real(), z.imag());
    s.rec_q += zd * zd;
    if (s.rec.dumps.size() < (size_t)_p.record_dumps)
        return;
    s.rec_ok = false;
    if (s.model.arc != s.axis_arc) {
        s.axis_q.clear();
        s.axis_arc = s.model.arc;
    }
    s.axis_q.push_back(s.rec_q);
    const size_t keep = (size_t)std::max(
        1.0, std::round(_p.axis_s * gps_p::CHIP_RATE_HZ / _p.dump_chips / _p.record_dumps));
    while (s.axis_q.size() > keep)
        s.axis_q.pop_front();
    std::complex<double> q = 0.0;
    for (const auto& v : s.axis_q)
        q += v;
    // Half the angle of sum(z^2), in cycles: within a quarter cycle of the last (the W bits
    // leave it a half cycle ambiguous), then folded into [-0.5, 0.5).
    double a = std::atan2(q.imag(), q.real()) / (2.0 * TWO_PI);
    a += 0.5 * std::round((s.axis - a) / 0.5);
    a -= std::floor(a + 0.5);
    s.axis = a;
    s.rec.axis_cycles = (float)a;
    s.rec.code_offset_chips = (float)s.offset;
    s.rec.end_sample = end_sample;
    ++s.records;
    out.push_back(s.rec);
}

bool PwDespread::run_window(Sat& s, std::vector<PwRecord>& out) {
    const int N = _p.dump_chips;
    const size_t nt = s.taps.size();
    double o_max = s.taps[0], o_min = s.taps[0];
    for (double o : s.taps) {
        o_max = std::max(o_max, o);
        o_min = std::min(o_min, o);
    }
    const int prompt = s.state == State::TRACK ? 0 : -1;
    const int64_t lo_ok = std::max(_base, _valid_from);
    uint32_t mask[MAX_DUMP_CHIPS];
    int64_t idx[MAX_DUMP_CHIPS + 1];
    while (s.n_dumps < s.window_dumps) {
        const double dn = (double)(s.pos_int - s.model.sample) + s.pos_frac;
        const double step =
            1.0 / (_chip_per_sample + _chip_per_cycle * doppler_at(s, dn / _fs) / _fs);
        const int64_t lo = s.pos_int + (int64_t)std::ceil(s.pos_frac - o_max * step);
        const int64_t hi = s.pos_int + (int64_t)std::ceil(s.pos_frac + (N - o_min) * step);
        if (hi > _end)
            return false;
        int64_t skip = 1;
        if (lo < lo_ok) {
            // Behind the data in hand (a gap): skip to it.
            s.rec_ok = false;
            ++s.broken;
            skip = std::max<int64_t>(1, (int64_t)((double)(lo_ok - lo) / (N * step)));
        } else {
            // This dump's P chips as sign masks. X2's index is negative only in the week's
            // first PRN chips, where X2 holds its last chip.
            const int64_t k0 = s.j * N;
            int64_t i1 = k0 % gps_p::X1_CHIPS;
            int64_t i2 = k0 - s.model.prn;
            if (i2 >= 0)
                i2 %= gps_p::X2_CHIPS;
            for (int c = 0; c < N; ++c) {
                const uint8_t x2 = i2 < 0 ? _tables.x2.back() : _tables.x2[(size_t)i2];
                mask[c] = (_tables.x1[(size_t)i1] ^ x2) ? 0xFFFFFFFFu : 0u;
                if (++i1 == gps_p::X1_CHIPS)
                    i1 = 0;
                if (++i2 == gps_p::X2_CHIPS)
                    i2 = 0;
            }
            // Chip c of tap t starts at the first sample at or after pos + (c - tap) * step:
            // in 32.32 fixed point from the dump's start.
            const int64_t at = s.pos_int - _base;
            const int64_t dfix = std::llround(step * FIX);
            const bool all = s.n_dumps % s.stride == 0;
            for (size_t t = 0; t < nt; ++t) {
                if (t > 0 && !all)
                    break;
                int64_t x =
                    std::llround((s.pos_frac - s.taps[t] * step) * FIX) + ((int64_t)1 << 32) - 1;
                for (int c = 0; c <= N; ++c, x += dfix)
                    idx[c] = at + (x >> 32);
                uint32_t re = 0, im = 0;
                uint32_t pr = _sum[2 * idx[0]], pi = _sum[2 * idx[0] + 1];
                for (int c = 0; c < N; ++c) {
                    const uint32_t nr = _sum[2 * idx[c + 1]], ni = _sum[2 * idx[c + 1] + 1];
                    re += ((nr - pr) ^ mask[c]) - mask[c];
                    im += ((ni - pi) ^ mask[c]) - mask[c];
                    pr = nr;
                    pi = ni;
                }
                const double zr = (double)(int32_t)re, zi = (double)(int32_t)im;
                s.power[t] += zr * zr + zi * zi;
                ++s.count[t];
                if ((int)t == prompt) {
                    const double ph = -TWO_PI * carrier_at(s, (dn + 0.5 * N * step) / _fs);
                    const double cs = std::cos(ph), sn = std::sin(ph);
                    finish_dump(
                        s,
                        std::complex<float>((float)(zr * cs - zi * sn), (float)(zr * sn + zi * cs)),
                        hi, out);
                }
            }
            ++s.n_dumps;
        }
        const double f = s.pos_frac + (double)(skip * N) * step, fi = std::floor(f);
        s.pos_int += (int64_t)fi;
        s.pos_frac = f - fi;
        s.j += skip;
        if (s.j >= _week_dumps) {
            s.j -= _week_dumps;
            ++s.week;
        }
    }
    return true;
}

void PwDespread::process(const int8_t* iq, size_t n, int64_t seq, std::vector<PwRecord>& out) {
    if (!_have || seq != _end) {
        // The first block, or a gap: nothing before seq.
        std::fill(_sum.begin(), _sum.begin() + 2 * (_lookbehind + 1), 0u);
        _base = seq - (int64_t)_lookbehind;
        _valid_from = seq;
        _have = true;
    }
    for (size_t off = 0; off < n; off += BLOCK) {
        const size_t m = std::min(BLOCK, n - off);
        const int8_t* x = iq + 2 * off;
        int64_t mi = (seq + (int64_t)off) % _mix_den;
        uint32_t* s = _sum.data() + 2 * _lookbehind;
        for (size_t t = 0; t < m; ++t) {
            const int32_t xr = x[2 * t], xi = x[2 * t + 1];
            const int32_t cr = _mix[2 * mi], ci = _mix[2 * mi + 1];
            s[2 * t + 2] = s[2 * t] + (uint32_t)(xr * cr - xi * ci);
            s[2 * t + 3] = s[2 * t + 1] + (uint32_t)(xr * ci + xi * cr);
            if (++mi == _mix_den)
                mi = 0;
        }
        _end = seq + (int64_t)(off + m);

        const int64_t stale = _end - (int64_t)(_p.model_max_age_s * _fs);
        for (auto it = _sats.begin(); it != _sats.end();)
            it = it->second.model.sample < stale ? _sats.erase(it) : std::next(it);

        // Free search slots go to the waiting satellites searched least.
        std::vector<Sat*> waiting;
        int searching = 0;
        for (auto& kv : _sats) {
            searching += kv.second.state == State::SEARCH;
            if (kv.second.state == State::WAIT)
                waiting.push_back(&kv.second);
        }
        std::sort(waiting.begin(), waiting.end(),
                  [](const Sat* a, const Sat* b) { return a->searches < b->searches; });
        for (Sat* w : waiting)
            if (searching < _p.max_searching) {
                start_search(*w, _end + (int64_t)_lookbehind);
                ++searching;
            }
        for (auto& kv : _sats) {
            Sat& sat = kv.second;
            while (sat.state != State::WAIT && run_window(sat, out))
                end_window(sat);
        }

        // Keep the last _lookbehind + 1 sums for the next block.
        std::copy(_sum.begin() + 2 * m, _sum.begin() + 2 * (m + _lookbehind + 1), _sum.begin());
        _base += (int64_t)m;
    }
}

std::vector<PwStatus> PwDespread::status() const {
    std::vector<PwStatus> v;
    for (const auto& kv : _sats) {
        const Sat& s = kv.second;
        PwStatus st;
        st.prn = kv.first;
        st.state = s.state == State::WAIT ? "wait" : s.state == State::SEARCH ? "search" : "track";
        st.offset_chips = s.offset;
        st.excess = s.excess;
        st.cn0_dbhz = s.excess > 0.0
                          ? 10.0 * std::log10(s.excess * gps_p::CHIP_RATE_HZ / _p.dump_chips)
                          : 0.0;
        st.axis_cycles = s.axis;
        st.records = s.records;
        st.searches = s.searches;
        st.losses = s.losses;
        st.broken = s.broken;
        v.push_back(st);
    }
    return v;
}

} // namespace gnss
