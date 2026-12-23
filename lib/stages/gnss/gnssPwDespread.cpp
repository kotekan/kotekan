#include "gnssPwDespread.hpp"

#include <algorithm> // for max, min, sort, fill, copy
#include <cmath>     // for ceil, floor, llround, round, sqrt, log10, atan2, cos, sin, fabs
#include <iterator>  // for next
#include <numeric>   // for gcd
#include <stdexcept> // for invalid_argument

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h> // for _mm512_i64gather_epi64 and the rest of chip_sums_wide
#endif

namespace gnss {

namespace {

constexpr double TWO_PI = 6.283185307179586;
// The mix table's amplitude: its products with int8 input stay far inside int32.
constexpr double MIX_SCALE = 2048.0;
// Samples per block of running sum, sized to stay in cache.
constexpr size_t BLOCK = 16384;
// The carrier loop's gain per pair of axis windows.
constexpr double FLL_GAIN = 0.5;
// The loop's largest step, chips.
constexpr double MAX_STEP = 0.25;
// 32.32 fixed point.
constexpr double FIX = 4294967296.0;
// Taps a search may have, and chips a dump may have.
constexpr size_t MAX_TAPS = 64;
constexpr int MAX_DUMP_CHIPS = 63;

// Dumps between exact refreshes of a satellite's carrier wipe and code rate.
constexpr int REFRESH = 256;

// A code's chips packed 64 a word, continued past the period by one word.
std::vector<uint64_t> pack(const std::vector<uint8_t>& chips) {
    const size_t n = chips.size(), words = n / 64 + 2;
    std::vector<uint64_t> w(words, 0);
    for (size_t k = 0; k < 64 * words; ++k)
        if (chips[k % n])
            w[k / 64] |= (uint64_t)1 << (k % 64);
    return w;
}

// The 64 chips of packed code @p w from chip @p i on.
inline uint64_t window(const std::vector<uint64_t>& w, int64_t i) {
    const size_t q = (size_t)(i >> 6);
    const int r = (int)(i & 63);
    return r ? (w[q] >> r) | (w[q + 1] << (64 - r)) : w[q];
}

// yp = xp * cp over a run of complex samples, int8 by int16. Integer, so every clone gives the
// same numbers; the loader picks the widest one the CPU has.
#if defined(__x86_64__) && defined(__GNUC__) && defined(__gnu_linux__)
__attribute__((target_clones("avx512f", "avx2", "default")))
#endif
void mix_run(const int8_t* xp, const int16_t* cp, int32_t* yp, size_t run) {
    for (size_t u = 0; u < run; ++u) {
        const int32_t xr = xp[2 * u], xi = xp[2 * u + 1];
        const int32_t cr = cp[2 * u], ci = cp[2 * u + 1];
        yp[2 * u] = xr * cr - xi * ci;
        yp[2 * u + 1] = xr * ci + xi * cr;
    }
}

#if defined(__x86_64__) && defined(__GNUC__)
#define PW_WIDE 1
// The running sums (re, im) at a dump's chip boundaries c0 .. c0 + 7, those up to boundary N:
// boundary c is at sum + 2 * ((x + c * dfix) >> 32).
__attribute__((target("avx512f"))) inline void
chip_bounds(const uint32_t* sum, int64_t x, int64_t dfix, int c0, int N, __m512i& s8) {
    const int n = N + 1 - c0;
    const __mmask8 k = n >= 8 ? (__mmask8)0xFF : (__mmask8)((1u << (n > 0 ? n : 0)) - 1);
    const __m512i c =
        _mm512_add_epi64(_mm512_set1_epi64(c0), _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7));
    const __m512i pos =
        _mm512_add_epi64(_mm512_set1_epi64(x), _mm512_mullox_epi64(c, _mm512_set1_epi64(dfix)));
    s8 = _mm512_mask_i64gather_epi64(_mm512_setzero_si512(), k, _mm512_srai_epi64(pos, 32),
                                     (const void*)sum, 8);
}

// One dump's sum over its N chips of sign * (S[c + 1] - S[c]), S[c] the running sum at boundary
// c and the sign negative where bit c of bits is set: run_window's scalar loop, eight chips at a
// time. Integer, so the same numbers. Reads no boundary past N.
__attribute__((target("avx512f"))) inline void chip_sums_wide(const uint32_t* sum, int64_t x,
                                                              int64_t dfix, uint64_t bits, int N,
                                                              uint32_t& re, uint32_t& im) {
    const __m512i ones = _mm512_set1_epi64(-1);
    __m512i acc = _mm512_setzero_si512();
    __m512i cur, next;
    chip_bounds(sum, x, dfix, 0, N, cur);
    for (int c0 = 0; c0 < N; c0 += 8) {
        chip_bounds(sum, x, dfix, c0 + 8, N, next);
        // chips c0 .. c0 + 7: S[c + 1] - S[c]
        const __m512i d = _mm512_sub_epi32(_mm512_alignr_epi64(next, cur, 1), cur);
        const int n = N - c0;
        const __mmask8 valid = n >= 8 ? (__mmask8)0xFF : (__mmask8)((1u << n) - 1);
        const __m512i m = _mm512_maskz_mov_epi64((__mmask8)(bits >> c0), ones);
        const __m512i v = _mm512_sub_epi32(_mm512_xor_si512(d, m), m);
        acc = _mm512_add_epi32(acc, _mm512_maskz_mov_epi64(valid, v));
        cur = next;
    }
    __m256i a = _mm256_add_epi32(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64(acc, 1));
    __m128i b = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    b = _mm_add_epi32(b, _mm_unpackhi_epi64(b, b));
    re = (uint32_t)_mm_cvtsi128_si32(b);
    im = (uint32_t)_mm_extract_epi32(b, 1);
}
#endif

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
    _x1 = pack(_tables.x1);
    _x2 = pack(_tables.x2);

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
#ifdef PW_WIDE
    _wide = __builtin_cpu_supports("avx512f");
#endif
    _sum.assign(2 * (_lookbehind + BLOCK + 1), 0);
    _mixed.assign(2 * BLOCK, 0);
}

double PwDespread::doppler_at(const Sat& s, double dt) const {
    return s.model.doppler_hz + s.model.doppler_hz_per_s * dt;
}

double PwDespread::correction_at(const Sat& s, double sample) const {
    return s.corr_cycles + s.corr_hz * (sample - (double)s.corr_sample) / _fs;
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
    s.refresh = 0;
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
        if (it != _sats.end() && s.state == State::TRACK) {
            // The wipe stays continuous across the new model: its step (a refit's) goes into
            // the correction, since the axis comes from the dumps and only the model's rate
            // matters.
            const int64_t x = s.pos_int;
            const double was =
                carrier_at(s, (double)(x - s.model.sample) / _fs) + correction_at(s, (double)x);
            s.model = m;
            const double c = was - carrier_at(s, (double)(x - m.sample) / _fs);
            s.corr_cycles = c - std::floor(c);
            s.corr_sample = x;
        }
        s.model = m;
        s.refresh = 0;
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
    s.refresh = 0;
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
            // Not found: search again after retry_s, longer with each miss.
            ++s.misses;
            s.retry_at = _end + std::llround(std::min(s.misses, 6) * _p.retry_s * _fs);
            s.state = State::WAIT;
            return;
        }
        s.misses = 0;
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
        s.recent.clear();
        s.holding = false;
    } else {
        // The prompt's noise from the noise tap's dumps, the excess against it from all.
        const double sigma = 1.0 / std::sqrt((double)s.count[nt - 1]);
        const double p = mean[0] - ref, e = mean[1] - ref, l = mean[2] - ref;
        s.excess = ref > 0.0 ? p / ref : 0.0;
        // Below lose_sigma this window the loop holds (the code follows the carrier-aided
        // rate); tracking ends when the last lose_windows windows together fall below it.
        s.recent.emplace_back(s.excess, sigma);
        if ((int)s.recent.size() > _p.lose_windows)
            s.recent.pop_front();
        if ((int)s.recent.size() == _p.lose_windows) {
            double ex = 0.0, var = 0.0;
            for (const auto& r : s.recent) {
                ex += r.first;
                var += r.second * r.second;
            }
            if (ex < _p.lose_sigma * std::sqrt(var)) {
                ++s.losses;
                s.state = State::WAIT;
                return;
            }
        }
        s.holding = s.excess < _p.lose_sigma * sigma;
        if (!s.holding) {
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
    // The carrier left in the dumps turns sum(z^2) at twice it: its sums over two axis windows
    // in a row give the turn, and the wipe moves by half of it, so the dumps stop turning and
    // the axis holds. Each move starts a new pair, as do a gap and a held code loop.
    if (s.prev_j0 != s.rec.j0 - _p.record_dumps || s.holding)
        s.fll_n = 0;
    s.prev_j0 = s.rec.j0;
    if (s.fll_n == 0)
        s.prev_q = s.fll = 0.0;
    if (s.fll_n < (int)keep)
        s.prev_q += s.rec_q;
    else
        s.fll += s.rec_q;
    if (++s.fll_n == 2 * (int)keep) {
        const double t_win = (double)(keep * _p.record_dumps * _p.dump_chips) / gps_p::CHIP_RATE_HZ;
        const double hz = std::arg(s.fll * std::conj(s.prev_q)) / (2.0 * TWO_PI * t_win);
        s.corr_cycles = correction_at(s, (double)end_sample);
        s.corr_sample = end_sample;
        s.corr_hz += FLL_GAIN * hz;
        s.refresh = 0;
        s.fll_n = 0;
    }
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
    while (s.n_dumps < s.window_dumps) {
        if (s.refresh <= 0) {
            // The wipe at this dump's middle and its turn per dump, and the code rate: exact
            // here and held for REFRESH dumps, over which the Doppler moves by microhertz.
            const double dn = (double)(s.pos_int - s.model.sample) + s.pos_frac;
            s.step = 1.0 / (_chip_per_sample + _chip_per_cycle * doppler_at(s, dn / _fs) / _fs);
            const double mid = (dn + 0.5 * N * s.step) / _fs;
            const double c = carrier_at(s, mid) + correction_at(s, mid * _fs + s.model.sample);
            s.rot = std::polar(1.0, -TWO_PI * (c - std::floor(c)));
            s.rot_step =
                std::polar(1.0, -TWO_PI * N * s.step / _fs * (doppler_at(s, mid) + s.corr_hz));
            s.refresh = REFRESH;
        }
        const double step = s.step;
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
            if (s.code_j != s.j) {
                s.i1 = k0 % gps_p::X1_CHIPS;
                s.i2 = k0 - s.model.prn;
                if (s.i2 >= 0)
                    s.i2 %= gps_p::X2_CHIPS;
            }
            uint64_t bits = 0;
            if (s.i2 >= 0) {
                bits = window(_x1, s.i1) ^ window(_x2, s.i2);
            } else {
                for (int c = 0; c < N; ++c)
                    bits |= (uint64_t)(_tables.chip(s.model.prn, k0 + c) ? 1 : 0) << c;
            }
            if (!_wide)
                for (int c = 0; c < N; ++c)
                    mask[c] = 0u - (uint32_t)(bits >> c & 1);
            // The next dump's code indices.
            s.code_j = s.j + 1;
            if ((s.i1 += N) >= gps_p::X1_CHIPS)
                s.i1 -= gps_p::X1_CHIPS;
            if ((s.i2 += N) >= gps_p::X2_CHIPS)
                s.i2 -= gps_p::X2_CHIPS;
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
                const uint32_t* sum = _sum.data() + 2 * at;
                uint32_t re = 0, im = 0;
#ifdef PW_WIDE
                if (_wide) {
                    chip_sums_wide(sum, x, dfix, bits, N, re, im);
                } else
#endif
                {
                    uint32_t pr = sum[2 * (x >> 32)], pi = sum[2 * (x >> 32) + 1];
                    for (int c = 0; c < N; ++c) {
                        x += dfix;
                        const uint32_t nr = sum[2 * (x >> 32)], ni = sum[2 * (x >> 32) + 1];
                        re += ((nr - pr) ^ mask[c]) - mask[c];
                        im += ((ni - pi) ^ mask[c]) - mask[c];
                        pr = nr;
                        pi = ni;
                    }
                }
                const double zr = (double)(int32_t)re, zi = (double)(int32_t)im;
                s.power[t] += zr * zr + zi * zi;
                ++s.count[t];
                if ((int)t == prompt) {
                    const std::complex<double> z = std::complex<double>(zr, zi) * s.rot;
                    finish_dump(s, std::complex<float>((float)z.real(), (float)z.imag()), hi, out);
                }
            }
            ++s.n_dumps;
        }
        s.rot *= s.rot_step;
        if (skip > 1)
            s.refresh = 0;
        --s.refresh;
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
        // The mix, in runs over which the table is contiguous (so that it vectorizes), then
        // the running sum.
        int32_t* y = _mixed.data();
        int64_t mi = (seq + (int64_t)off) % _mix_den;
        for (size_t t = 0; t < m;) {
            const size_t run = std::min(m - t, (size_t)(_mix_den - mi));
            mix_run(x + 2 * t, _mix.data() + 2 * mi, y + 2 * t, run);
            t += run;
            mi = 0;
        }
        uint32_t* s = _sum.data() + 2 * _lookbehind;
        uint32_t ar = s[0], ai = s[1];
        for (size_t t = 0; t < m; ++t) {
            ar += (uint32_t)y[2 * t];
            ai += (uint32_t)y[2 * t + 1];
            s[2 * t + 2] = ar;
            s[2 * t + 3] = ai;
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
            if (kv.second.state == State::WAIT && kv.second.retry_at <= _end)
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
        st.carrier_corr_hz = s.corr_hz;
        st.holding = s.state == State::TRACK && s.holding;
        st.records = s.records;
        st.searches = s.searches;
        st.losses = s.losses;
        st.broken = s.broken;
        v.push_back(st);
    }
    return v;
}

} // namespace gnss
