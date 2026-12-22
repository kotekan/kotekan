#ifndef GNSS_FLEET_COHERENT_HPP
#define GNSS_FLEET_COHERENT_HPP
/**
 * @file gnssFleetCoherent.hpp
 * @brief The fleet's cross-instance coherent combine of the telemetry prompts: a ring of recent
 *        windows, the estimator, and the JSON it is served as. No kotekan dependencies.
 *
 * C++ twin of python/scripts/gnss/gnss_broker: the ring is telem.py's TelemClient, the source its
 * coherent_source, and the estimator fleet.py's fleet_coherent with _coherent_sum and
 * _fit_record_rate. fleet_coherent's docstring gives the reasons for the estimator; the comments
 * here give what the port must keep. It is a header so that scripts/gnss/fleetdll.cpp can run the
 * shipped arithmetic on a fixture and scripts/gnss/fleetdll_gate.py can compare it with the
 * Python on the same bytes, to 1e-9 on sums and exactly on every decision.
 *
 * The collation is the client's and not gnss::FleetDll's: a frame is stored whenever its window
 * is still held, however late it arrives, because the combine needs every sender it can get.
 *
 * Order is part of the answer. The null shuffles every (sender, PRN) series with one generator,
 * so another order of senders, PRNs or records draws other numbers and moves the floor. A sender
 * enters at its first frame and a PRN at its first record with energy, walking windows, then
 * senders by arrival, then records, then PRNs ascending.
 *
 * @author Keith Vanderlinde
 */

#include "gnssRecord.hpp" // for REC_PRN, REC_P_RE, REC_P_IM, REC_P_ENERGY
#include "gnssTelem.hpp"  // for TelemHeader, telem_rows, telem_row_offset, TELEM_NAME

#include "json.hpp" // for json

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gnss {

// ---- the ring ----------------------------------------------------------------------------------

/// The prompts of one sender's frame, as the wire floats. Not changed once it is in the ring, so
/// a reader may keep it after releasing the ring's lock.
struct CohRows {
    std::string inst; ///< "<node>.<gpu>"
    int n_rec = 0;
    uint32_t present = 0; ///< bit r: record slot r was filled
    int64_t hop0 = 0;     ///< hop of record slot 0
    int64_t hops_per_record = 0;
    std::vector<int> prns;  ///< ascending
    std::vector<float> pre; ///< [r * prns.size() + k]: prompt, real
    std::vector<float> pim; ///< prompt, imaginary
    std::vector<float> pe;  ///< prompt replica energy

    bool has_record(int r) const {
        return present & (1u << r);
    }
    int64_t hop(int r) const {
        return hop0 + r * hops_per_record;
    }
};

/// One window's frames, in order of each sender's first arrival.
struct CohWindow {
    uint64_t win = 0;
    std::vector<std::shared_ptr<const CohRows>> frames;
};

/// The windows one request reads, oldest first.
using CohSnapshot = std::vector<CohWindow>;

/// The newest `depth` windows of every chain. Not thread safe: the caller holds its lock over
/// fold(), snapshot() and chains(), and may read a snapshot without it.
class FleetCoherentRing {
public:
    /// The least depth that still holds a window EPOCH_MARGIN behind the newest, which is a
    /// laggard's and not a re-base.
    static constexpr int MIN_DEPTH = 65;

    struct Chain {
        std::map<uint64_t, CohWindow> ring;
        uint64_t n_frames = 0;
        std::map<std::string, uint64_t> frames_by_inst; ///< idle frames included
        int n_backwards = 0;        ///< consecutive windows opened far behind the newest
        uint64_t n_epoch_reset = 0; ///< times the ring was cleared for a new time axis
    };

    explicit FleetCoherentRing(int depth = 128) : _depth(depth) {
        if (depth < MIN_DEPTH)
            throw std::invalid_argument("the coherent ring needs a depth of at least "
                                        + std::to_string(MIN_DEPTH) + " windows");
    }

    /// Store one wire frame. The caller has checked its header: FleetDll::fold() did not return
    /// BAD_HEADER.
    void fold(const void* frame) {
        const auto* h = (const TelemHeader*)frame;
        const std::string inst(h->inst, strnlen(h->inst, TELEM_NAME));
        Chain& c = _chain[std::string(h->chain, strnlen(h->chain, TELEM_NAME))];
        c.n_frames++;
        c.frames_by_inst[inst]++;
        // An idle chain's frame opens no window, and its sender is no instance of the chain.
        if (h->present == 0)
            return;
        if (!c.ring.count(h->win)) {
            // An F-engine re-base puts the whole stream far behind the newest window and keeps
            // it there; a laggard is a few windows behind. Only frames that open a window count,
            // and `win` is unsigned, so the distance is formed only for one that is behind.
            const uint64_t newest = c.ring.empty() ? 0 : c.ring.rbegin()->first;
            if (h->win < newest && newest - h->win > EPOCH_MARGIN) {
                if (++c.n_backwards >= EPOCH_STRIKES) {
                    c.n_backwards = 0;
                    c.n_epoch_reset++;
                    c.ring.clear();
                }
            } else {
                c.n_backwards = 0;
            }
            c.ring[h->win].win = h->win;
            // The oldest window goes, which may be the one just opened.
            while ((int)c.ring.size() > _depth)
                c.ring.erase(c.ring.begin());
        }
        const auto w = c.ring.find(h->win);
        if (w == c.ring.end())
            return;
        // A sender's second frame for a window replaces its first in place.
        auto& frames = w->second.frames;
        const auto old = std::find_if(frames.begin(), frames.end(),
                                      [&](const auto& f) { return f->inst == inst; });
        if (old != frames.end())
            *old = prompts(h, telem_rows(frame), inst);
        else
            frames.push_back(prompts(h, telem_rows(frame), inst));
    }

    /// The last `n_win` windows of `chain` after dropping the `lag` newest or, with `win_hi`, of
    /// those up to `win_hi`. Frames from the nodes in `exclude` count for nothing here: a window
    /// only they reached is not a window, so what is left is the ring that never took them, up to
    /// the windows they evicted and the epoch strikes they made.
    CohSnapshot snapshot(const std::string& chain, int n_win, int lag,
                         const std::set<std::string>& exclude = {},
                         std::optional<uint64_t> win_hi = std::nullopt) const {
        CohSnapshot out;
        const auto c = _chain.find(chain);
        if (c == _chain.end())
            return out;
        int skip = win_hi ? 0 : lag;
        for (auto w = c->second.ring.rbegin(); w != c->second.ring.rend(); ++w) {
            if ((int)out.size() >= n_win)
                break;
            if (win_hi && w->first > *win_hi)
                continue;
            CohWindow kept;
            kept.win = w->first;
            for (const auto& f : w->second.frames)
                if (!exclude.count(f->inst.substr(0, f->inst.find('.'))))
                    kept.frames.push_back(f);
            if (kept.frames.empty())
                continue;
            if (skip > 0)
                skip--;
            else
                out.push_back(std::move(kept));
        }
        std::reverse(out.begin(), out.end());
        return out;
    }

    const std::map<std::string, Chain>& chains() const {
        return _chain;
    }
    int depth() const {
        return _depth;
    }

private:
    /// TelemClient's epoch_margin and epoch_strikes.
    static constexpr uint64_t EPOCH_MARGIN = 64;
    static constexpr int EPOCH_STRIKES = 8;

    static std::shared_ptr<const CohRows> prompts(const TelemHeader* h, const float* rows,
                                                  const std::string& inst) {
        auto f = std::make_shared<CohRows>();
        f->inst = inst;
        f->n_rec = h->n_rec;
        f->present = h->present;
        f->hop0 = h->wstart0 / (int64_t)h->fft_len;
        f->hops_per_record = h->hops_per_record;
        // The PRN map is the first filled slot's (see FleetDll::fold). The last row wins a PRN
        // that two rows name.
        int r0 = 0;
        while (r0 < f->n_rec && !f->has_record(r0))
            ++r0;
        std::map<int, int> row_of;
        for (int p = 0; r0 < f->n_rec && p < h->n_prn; ++p) {
            const double v = rows[telem_row_offset(r0, p, h->n_prn, h->n_row_total) + REC_PRN];
            if (v >= 0.5 && v < std::numeric_limits<int>::max())
                row_of[(int)(v + 0.5)] = p;
        }
        for (const auto& pr : row_of)
            f->prns.push_back(pr.first);
        const size_t n = f->n_rec * f->prns.size();
        f->pre.assign(n, 0.0f);
        f->pim.assign(n, 0.0f);
        f->pe.assign(n, 0.0f);
        for (int r = 0; r < f->n_rec; ++r) {
            size_t at = r * f->prns.size();
            for (const auto& pr : row_of) {
                const float* row = rows + telem_row_offset(r, pr.second, h->n_prn, h->n_row_total);
                if (f->has_record(r)) {
                    f->pre[at] = row[REC_P_RE];
                    f->pim[at] = row[REC_P_IM];
                    f->pe[at] = row[REC_P_ENERGY];
                }
                ++at;
            }
        }
        return f;
    }

    int _depth;
    std::map<std::string, Chain> _chain;
};

// ---- the source: telem.py coherent_source ------------------------------------------------------

/// One record's prompt for one PRN: A = P / P_energy, and P_energy.
struct CohRecord {
    int64_t hop;
    double re, im, energy;
};

/// One sender's records of one PRN, one per hop, in order of first arrival.
struct CohSeries {
    int prn;
    std::vector<CohRecord> rec;
    int64_t newest = std::numeric_limits<int64_t>::min(); ///< newest hop in rec
};

/// One sender's series, in order of each PRN's first record with energy; none if it had none.
struct CohInst {
    std::string inst;
    std::vector<CohSeries> series;
};

struct CohSource {
    std::vector<CohInst> got; ///< in order of first arrival
    int64_t fleet_now = 0;    ///< newest hop of any filled record, whatever its PRNs
};

/// The records of the PRNs in `want`, or of every PRN without it.
inline CohSource coherent_source(const CohSnapshot& snap,
                                 const std::optional<std::set<int>>& want) {
    CohSource src;
    std::map<std::string, size_t> at;
    for (const auto& w : snap)
        for (const auto& f : w.frames) {
            const auto ins = at.emplace(f->inst, src.got.size());
            if (ins.second)
                src.got.push_back({f->inst, {}});
            std::vector<CohSeries>& series = src.got[ins.first->second].series;
            const size_t n_prn = f->prns.size();
            std::vector<int> slot(n_prn, -1); // this frame's PRNs -> series, once looked up
            for (int r = 0; r < f->n_rec; ++r) {
                if (!f->has_record(r))
                    continue;
                const int64_t hop = f->hop(r);
                src.fleet_now = std::max(src.fleet_now, hop);
                for (size_t k = 0; k < n_prn; ++k) {
                    const int prn = f->prns[k];
                    if (want && !want->count(prn))
                        continue;
                    const double e = f->pe[r * n_prn + k];
                    if (e <= 0.0)
                        continue; // the PRN did not run
                    if (slot[k] < 0) {
                        size_t s = 0;
                        while (s < series.size() && series[s].prn != prn)
                            ++s;
                        if (s == series.size())
                            series.push_back({prn, {}});
                        slot[k] = (int)s;
                    }
                    CohSeries& ser = series[slot[k]];
                    // A repeated hop takes the later value and keeps its place.
                    size_t at_rec = ser.rec.size();
                    if (hop <= ser.newest)
                        for (at_rec = 0; at_rec < ser.rec.size(); ++at_rec)
                            if (ser.rec[at_rec].hop == hop)
                                break;
                    if (at_rec == ser.rec.size())
                        ser.rec.emplace_back();
                    ser.rec[at_rec] = {hop, f->pre[r * n_prn + k] / e, f->pim[r * n_prn + k] / e,
                                       e};
                    ser.newest = std::max(ser.newest, hop);
                }
            }
        }
    return src;
}

// ---- the null's generator ----------------------------------------------------------------------

/// CPython's random.Random(seed): MT19937 seeded by init_by_array with the seed's 32-bit words,
/// and shuffle() as Random.shuffle draws it. The same seed gives the broker's floor.
class PyRandom {
public:
    explicit PyRandom(uint64_t seed) {
        std::vector<uint32_t> key{(uint32_t)seed};
        if (seed >> 32)
            key.push_back((uint32_t)(seed >> 32));
        _mt[0] = 19650218u;
        for (uint32_t k = 1; k < N; ++k)
            _mt[k] = 1812433253u * (_mt[k - 1] ^ (_mt[k - 1] >> 30)) + k;
        uint32_t i = 1, j = 0;
        for (int k = N; k > 0; --k) {
            _mt[i] = (_mt[i] ^ ((_mt[i - 1] ^ (_mt[i - 1] >> 30)) * 1664525u)) + key[j] + j;
            next(i);
            j = (j + 1) % (uint32_t)key.size();
        }
        for (int k = N - 1; k > 0; --k) {
            _mt[i] = (_mt[i] ^ ((_mt[i - 1] ^ (_mt[i - 1] >> 30)) * 1566083941u)) - i;
            next(i);
        }
        _mt[0] = 0x80000000u;
    }

    template<typename T>
    void shuffle(std::vector<T>& x) {
        for (size_t n = x.size(); n > 1; --n)
            std::swap(x[n - 1], x[below((uint32_t)n)]);
    }

private:
    static constexpr int N = 624, M = 397;

    void next(uint32_t& i) {
        if (++i >= (uint32_t)N) {
            _mt[0] = _mt[N - 1];
            i = 1;
        }
    }

    uint32_t draw() {
        if (_at >= N) {
            for (int k = 0; k < N; ++k) {
                const uint32_t y = (_mt[k] & 0x80000000u) | (_mt[(k + 1) % N] & 0x7fffffffu);
                _mt[k] = _mt[(k + M) % N] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
            }
            _at = 0;
        }
        uint32_t y = _mt[_at++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        return y ^ (y >> 18);
    }

    /// Random._randbelow(n), n > 0: draws of n's bit length until one is below n.
    uint32_t below(uint32_t n) {
        int bits = 0;
        for (uint32_t v = n; v; v >>= 1)
            ++bits;
        uint32_t r = draw() >> (32 - bits);
        while (r >= n)
            r = draw() >> (32 - bits);
        return r;
    }

    uint32_t _mt[N];
    int _at = N;
};

// ---- the estimator: fleet.py -------------------------------------------------------------------

/// A complex series as separate real and imaginary arrays, whose loops the compiler vectorizes.
/// Without -fcx-limited-range, std::complex products would cost the FFT a factor of five.
struct CohVec {
    std::vector<double> re, im;
    explicit CohVec(size_t n = 0) : re(n, 0.0), im(n, 0.0) {}
    size_t size() const {
        return re.size();
    }
};

/// |re + i*im|. Every operand here is a ratio or product of a few wire floats, whose squares
/// neither overflow nor vanish in double, so it needs no hypot.
inline double coh_abs(double re, double im) {
    return std::sqrt(re * re + im * im);
}

/// numpy's argmax: the first of equal maxima, and the first NaN if there is one.
inline size_t coh_argmax(const std::vector<double>& v) {
    size_t best = 0;
    for (size_t i = 1; i < v.size() && !std::isnan(v[best]); ++i)
        if (v[i] > v[best] || std::isnan(v[i]))
            best = i;
    return best;
}

struct CohSum {
    double snr = 0.0, amplitude = 0.0, coh_frac = 0.0;
};

/// fleet.py _coherent_sum: rotate the sum onto the real axis and take the orthogonal component as
/// the noise. Same statistic and guard as gnss::coherent_sum (gnssChannelizedDespread.cpp).
inline CohSum coherent_series_sum(const CohVec& a) {
    CohSum out;
    const size_t n = a.size();
    if (n < 2)
        return out;
    double sr = 0.0, si = 0.0, tot_abs = 0.0, quad = 0.0;
    for (size_t t = 0; t < n; ++t) {
        sr += a.re[t];
        si += a.im[t];
        tot_abs += coh_abs(a.re[t], a.im[t]);
    }
    const double mag = coh_abs(sr, si);
    if (mag <= 0.0)
        return out;
    const double cr = sr / mag, ci = -si / mag;
    for (size_t t = 0; t < n; ++t) {
        const double q = a.re[t] * ci + a.im[t] * cr;
        quad += q * q;
    }
    const double denom = std::sqrt(quad);
    // A series aligned to within double precision has no orthogonal component to measure.
    const double degen = mag * std::sqrt((double)n) * 1e-12;
    out.snr = denom > degen ? mag / denom : 0.0;
    out.amplitude = mag / (double)n;
    out.coh_frac = tot_abs > 0.0 ? mag / tot_abs : 0.0;
    return out;
}

/// Forward DFT of a power-of-two length, radix 2.
class CohFft {
public:
    explicit CohFft(size_t n) : _n(n), _rev(n, 0), _c(n), _s(n) {
        for (size_t i = 1; i < n; ++i)
            _rev[i] = (_rev[i >> 1] >> 1) | ((i & 1) ? n >> 1 : 0);
        // The twiddles of the pass with half-length h are [h, 2h), so each pass reads its own
        // in sequence.
        for (size_t h = 1; h < n; h <<= 1)
            for (size_t k = 0; k < h; ++k) {
                const double a = -M_PI * (double)k / (double)h;
                _c[h + k] = std::cos(a);
                _s[h + k] = std::sin(a);
            }
    }
    void run(CohVec& z) const {
        for (size_t i = 0; i < _n; ++i)
            if (i < _rev[i]) {
                std::swap(z.re[i], z.re[_rev[i]]);
                std::swap(z.im[i], z.im[_rev[i]]);
            }
        for (size_t h = 1; h < _n; h <<= 1) {
            const double* c = &_c[h];
            const double* s = &_s[h];
            for (size_t i = 0; i < _n; i += 2 * h) {
                double *ar = &z.re[i], *ai = &z.im[i], *br = ar + h, *bi = ai + h;
                for (size_t k = 0; k < h; ++k) {
                    const double vr = br[k] * c[k] - bi[k] * s[k];
                    const double vi = br[k] * s[k] + bi[k] * c[k];
                    br[k] = ar[k] - vr;
                    bi[k] = ai[k] - vi;
                    ar[k] += vr;
                    ai[k] += vi;
                }
            }
        }
    }

private:
    size_t _n;
    std::vector<size_t> _rev;
    std::vector<double> _c, _s;
};

struct CohRate {
    double hz, sigma_hz;
};

/// The transform length for a lattice of up to 1024 records; a longer one takes the first power of
/// two that is at least four times its length.
constexpr int64_t COH_NFFT = 4096;

/// The frequency of bin `k` of an n-point transform with sample spacing `dt`, for k in
/// [-n/2, n/2), as numpy.fft.fftfreq forms it.
inline double coh_grid_hz(int64_t k, int64_t n, double dt) {
    return (double)k * (1.0 / ((double)n * dt));
}

/// |DFT|^2 at bins [k_lo, k_hi] of the nfft-point transform of records [lo, hi) of `tot`, which
/// stand at places `idx` of a lattice and are zero between. |DFT| does not depend on the time
/// origin, so the slice starts at its own first record.
inline std::vector<double> coh_periodogram(const std::vector<int64_t>& idx, const CohVec& tot,
                                           size_t lo, size_t hi, int64_t nfft, int64_t k_lo,
                                           int64_t k_hi) {
    std::vector<double> p2((size_t)(k_hi - k_lo + 1));
    if (nfft == COH_NFFT) {
        static const CohFft fft(COH_NFFT);
        CohVec z(COH_NFFT);
        for (size_t i = lo; i < hi; ++i) {
            z.re[idx[i] - idx[lo]] = tot.re[i];
            z.im[idx[i] - idx[lo]] = tot.im[i];
        }
        fft.run(z);
        for (size_t j = 0; j < p2.size(); ++j) {
            const size_t b = (size_t)((k_lo + (int64_t)j + nfft) % nfft);
            p2[j] = z.re[b] * z.re[b] + z.im[b] * z.im[b];
        }
        return p2;
    }
    // A longer lattice has a gap in it, and the gap sets its length: after a day's outage a
    // transform would take hundreds of MB. The band shrinks as the gap grows, to at most eight
    // bins per record, so sum those bins directly.
    CohVec z(p2.size());
    const double turn = -2.0 * M_PI / (double)nfft;
    for (size_t i = lo; i < hi; ++i) {
        const int64_t at = idx[i] - idx[lo];
        const double cs = std::cos(turn * (double)at), ss = std::sin(turn * (double)at);
        const double a0 = turn * (double)(at * k_lo % nfft);
        const double c0 = std::cos(a0), s0 = std::sin(a0);
        double re = tot.re[i] * c0 - tot.im[i] * s0, im = tot.re[i] * s0 + tot.im[i] * c0;
        for (size_t j = 0; j < p2.size(); ++j) {
            z.re[j] += re;
            z.im[j] += im;
            const double next = re * cs - im * ss;
            im = re * ss + im * cs;
            re = next;
        }
    }
    for (size_t j = 0; j < p2.size(); ++j)
        p2[j] = z.re[j] * z.re[j] + z.im[j] * z.im[j];
    return p2;
}

/// fleet.py _fit_record_rate: the rate of the fleet-summed series `tot` over the ascending `hops`,
/// from the peak of its zero-filled periodogram, and a quarter of the two halves' disagreement as
/// its sigma. None when the series is too short or not on one lattice.
inline std::optional<CohRate> fit_record_rate(const std::vector<int64_t>& hops, const CohVec& tot,
                                              double hop_rate_hz) {
    const size_t n = hops.size();
    if (n < 2 || !(hop_rate_hz > 0.0))
        return std::nullopt;
    const double span_s = (double)(hops[n - 1] - hops[0]) / hop_rate_hz;
    if (span_s <= 0.0)
        return std::nullopt;
    int64_t step = hops[1] - hops[0];
    for (size_t i = 1; i < n; ++i)
        step = std::min(step, hops[i] - hops[i - 1]);
    if (step <= 0)
        return std::nullopt;
    std::vector<int64_t> idx(n);
    for (size_t i = 0; i < n; ++i) {
        if ((hops[i] - hops[0]) % step)
            return std::nullopt;
        idx[i] = (hops[i] - hops[0]) / step;
    }
    const double dt = (double)step / hop_rate_hz;
    int64_t nfft = COH_NFFT;
    while (nfft < 4 * (idx[n - 1] + 1))
        nfft <<= 1;
    // The search band: +-Nyquist of the mean record spacing, as the bins [-k_band, k_top].
    const double fmax = 0.5 / (span_s / (double)(n - 1)) * (1.0 + 1e-12);
    int64_t k_band = std::min(nfft / 2, (int64_t)(fmax * (double)nfft * dt) + 1);
    while (coh_grid_hz(k_band, nfft, dt) > fmax)
        --k_band;
    const int64_t k_top = std::min(k_band, nfft / 2 - 1);

    const size_t m = n / 2;
    const std::vector<double> full = coh_periodogram(idx, tot, 0, n, nfft, -k_band, k_top);
    const size_t j = coh_argmax(full);
    const int64_t k = -k_band + (int64_t)j;
    double hz = coh_grid_hz(k, nfft, dt);
    if (k > -nfft / 2 && k < nfft / 2 - 1) {
        // A parabola through the peak's neighbours, which count as 0 outside the band.
        const double a = j > 0 ? std::sqrt(full[j - 1]) : 0.0, b = std::sqrt(full[j]);
        const double c = j + 1 < full.size() ? std::sqrt(full[j + 1]) : 0.0;
        const double d = a - 2.0 * b + c;
        if (d != 0.0)
            hz += 0.5 * (a - c) / d * coh_grid_hz(1, nfft, dt);
    }
    const size_t j1 = coh_argmax(coh_periodogram(idx, tot, 0, m, nfft, -k_band, k_top));
    const size_t j2 = coh_argmax(coh_periodogram(idx, tot, m, n, nfft, -k_band, k_top));
    const double halves =
        coh_grid_hz(-k_band + (int64_t)j1, nfft, dt) - coh_grid_hz(-k_band + (int64_t)j2, nfft, dt);
    return CohRate{hz, std::abs(halves) / 4.0};
}

struct CohParams {
    int min_instances = 3;
    int min_records = 32;
    std::optional<std::set<int>> prns; ///< unset: every PRN
    double floor_margin = 3.0;
    uint64_t seed = 0;
    double hop_rate_hz = 0.0; ///< hops per second; 0: no rate fit
    int64_t max_age_hops = 1 << 20;
    int null_trials = 1;
};

/// One PRN's row of fleet.py fleet_coherent.
struct CohResult {
    double deep_snr = 0.0, deep_amplitude = 0.0, coh_frac = 0.0;
    int n_src = 0, n_rec = 0;
    double align = 0.0;
    std::map<std::string, double> per_inst;
    double best_inst_snr = 0.0;
    std::optional<CohRate> rate;
    std::vector<std::pair<std::string, int>> dropped; ///< sender, hops it shared with the anchor
    double floor = 0.0;
    bool present = false;
};

/// The senders and hops one PRN is combined over.
struct CohCohort {
    struct Member {
        size_t inst, series;   ///< into CohSource::got, and that sender's series
        std::vector<int> recs; ///< into the series' records, one per hop
    };
    std::vector<Member> members; ///< in source order
    std::vector<int64_t> hops;   ///< ascending
    std::vector<std::pair<std::string, int>> dropped;
};

/// The first half of fleet.py's _solve for one PRN: the staleness test and the anchor's cohort. It
/// reads hops alone, so the null, which moves values between a series' own hops, has the same.
inline std::optional<CohCohort> coh_cohort(const CohSource& source, int prn, int64_t fleet_now,
                                           const CohParams& p) {
    struct Src {
        size_t inst, series;
        int64_t newest;
        std::vector<std::pair<int64_t, int>> by_hop; ///< hop, record; ascending
    };
    std::vector<Src> src;
    for (size_t i = 0; i < source.got.size(); ++i)
        for (size_t s = 0; s < source.got[i].series.size(); ++s) {
            if (source.got[i].series[s].prn != prn)
                continue;
            const auto& recs = source.got[i].series[s].rec;
            Src u{i, s, source.got[i].series[s].newest, {}};
            for (size_t k = 0; k < recs.size(); ++k)
                u.by_hop.emplace_back(recs[k].hop, (int)k);
            std::sort(u.by_hop.begin(), u.by_hop.end());
            src.push_back(std::move(u));
        }
    if ((int)src.size() < p.min_instances)
        return std::nullopt;
    int64_t newest = src[0].newest;
    for (const auto& u : src)
        newest = std::max(newest, u.newest);
    if (p.max_age_hops && fleet_now && fleet_now - newest > p.max_age_hops)
        return std::nullopt;

    // Anchors from the freshest down; equal ones stay in source order.
    std::vector<size_t> anchors(src.size());
    std::iota(anchors.begin(), anchors.end(), 0);
    std::stable_sort(anchors.begin(), anchors.end(),
                     [&](size_t a, size_t b) { return src[a].newest > src[b].newest; });
    for (size_t anchor : anchors) {
        const auto& ahops = src[anchor].by_hop;
        const int64_t span = ahops.back().first - ahops.front().first;
        if (src[anchor].newest < newest - span)
            break; // stale, and the later ones are no fresher
        // at[u][k]: u's record at the anchor's k-th hop, or -1; shared[u] counts them.
        std::vector<std::vector<int>> at(src.size(), std::vector<int>(ahops.size(), -1));
        std::vector<int> shared(src.size(), 0);
        std::vector<size_t> cohort;
        for (size_t u = 0; u < src.size(); ++u) {
            auto it = src[u].by_hop.begin();
            for (size_t k = 0; k < ahops.size(); ++k) {
                while (it != src[u].by_hop.end() && it->first < ahops[k].first)
                    ++it;
                if (it != src[u].by_hop.end() && it->first == ahops[k].first) {
                    at[u][k] = it->second;
                    shared[u]++;
                }
            }
            if (shared[u] >= p.min_records)
                cohort.push_back(u);
        }
        if ((int)cohort.size() < p.min_instances)
            continue;
        const auto common = [&]() {
            std::vector<size_t> ks;
            for (size_t k = 0; k < ahops.size(); ++k)
                if (std::all_of(cohort.begin(), cohort.end(),
                                [&](size_t u) { return at[u][k] >= 0; }))
                    ks.push_back(k);
            return ks;
        };
        std::vector<size_t> ks = common();
        while ((int)ks.size() < p.min_records && (int)cohort.size() > p.min_instances) {
            // Shed the sender sharing the fewest hops with the anchor; the first of equals.
            cohort.erase(std::min_element(cohort.begin(), cohort.end(), [&](size_t a, size_t b) {
                return shared[a] < shared[b];
            }));
            ks = common();
        }
        if ((int)ks.size() < p.min_records)
            continue;
        CohCohort out;
        for (size_t u = 0; u < src.size(); ++u) {
            if (std::find(cohort.begin(), cohort.end(), u) == cohort.end()) {
                out.dropped.emplace_back(source.got[src[u].inst].inst, shared[u]);
                continue;
            }
            CohCohort::Member m{src[u].inst, src[u].series, {}};
            for (size_t k : ks)
                m.recs.push_back(at[u][k]);
            out.members.push_back(std::move(m));
        }
        for (size_t k : ks)
            out.hops.push_back(ahops[k].first);
        return out;
    }
    return std::nullopt;
}

/// [sender][series][record]: the record whose value a null trial puts at each record's hop.
using CohShuffle = std::vector<std::vector<std::vector<int>>>;

/// x[t] * conj(y[t]) / |y[t]| into out, where |y[t]| > 0; elsewhere x[t] or, with `zero`, 0.
inline void coh_derotate(const CohVec& x, const CohVec& y, bool zero, CohVec& out) {
    for (size_t t = 0; t < x.size(); ++t) {
        const double m = coh_abs(y.re[t], y.im[t]);
        if (m > 0.0) {
            out.re[t] = (x.re[t] * y.re[t] + x.im[t] * y.im[t]) / m;
            out.im[t] = (x.im[t] * y.re[t] - x.re[t] * y.im[t]) / m;
        } else {
            out.re[t] = zero ? 0.0 : x.re[t];
            out.im[t] = zero ? 0.0 : x.im[t];
        }
    }
}

/// The second half of fleet.py's _solve for one PRN: align the cohort on its most energetic
/// member, then the leave-one-out sum of each member and the one-way split of the fleet. With
/// `shuffle`, a null trial, which fits no rate.
inline std::optional<CohResult> coh_combine(const CohSource& source, const CohCohort& cohort,
                                            const CohShuffle* shuffle, const CohParams& p) {
    const size_t n = cohort.hops.size();
    const size_t n_mem = cohort.members.size();
    std::vector<CohVec> a(n_mem, CohVec(n));
    std::vector<double> esum(n_mem, 0.0);
    for (size_t i = 0; i < n_mem; ++i) {
        const auto& m = cohort.members[i];
        const auto& recs = source.got[m.inst].series[m.series].rec;
        for (size_t t = 0; t < n; ++t) {
            const int k = m.recs[t];
            const CohRecord& r = recs[shuffle ? (*shuffle)[m.inst][m.series][k] : k];
            a[i].re[t] = r.re;
            a[i].im[t] = r.im;
            esum[i] += r.energy;
        }
    }
    const size_t ref = coh_argmax(esum);

    // <A_i conj(A_ref)>: its phase aligns member i, and its size over sum |A_i||A_ref| is the
    // alignment coherence. A zero cross-product cannot be aligned.
    std::vector<double> xr(n_mem), xi(n_mem), xabs(n_mem);
    std::vector<size_t> order;
    double align = 0.0;
    int n_align = 0;
    for (size_t i = 0; i < n_mem; ++i) {
        double re = 0.0, im = 0.0, den = 0.0;
        for (size_t t = 0; t < n; ++t) {
            re += a[i].re[t] * a[ref].re[t] + a[i].im[t] * a[ref].im[t];
            im += a[i].im[t] * a[ref].re[t] - a[i].re[t] * a[ref].im[t];
            den += coh_abs(a[i].re[t], a[i].im[t]) * coh_abs(a[ref].re[t], a[ref].im[t]);
        }
        xr[i] = re;
        xi[i] = im;
        xabs[i] = coh_abs(re, im);
        if (!(xabs[i] > 0.0))
            continue;
        order.push_back(i);
        if (den > 0.0 && i != ref) {
            align += xabs[i] / den;
            n_align++;
        }
    }
    if ((int)order.size() < p.min_instances)
        return std::nullopt;
    // The sums below and the split run in the order of the sender tags.
    const auto tag = [&](size_t i) -> const std::string& {
        return source.got[cohort.members[i].inst].inst;
    };
    std::sort(order.begin(), order.end(), [&](size_t i, size_t j) { return tag(i) < tag(j); });

    // Each member on the reference's phase, weighted by its mean energy.
    std::vector<CohVec> al(order.size(), CohVec(n));
    for (size_t j = 0; j < order.size(); ++j) {
        const size_t i = order[j];
        const double w = esum[i] / (double)n;
        const double wr = xr[i] / xabs[i] * w, wi = -xi[i] / xabs[i] * w;
        for (size_t t = 0; t < n; ++t) {
            al[j].re[t] = a[i].re[t] * wr - a[i].im[t] * wi;
            al[j].im[t] = a[i].re[t] * wi + a[i].im[t] * wr;
        }
    }
    CohVec tot(n), half[2] = {CohVec(n), CohVec(n)};
    for (size_t j = 0; j < order.size(); ++j)
        for (size_t t = 0; t < n; ++t) {
            tot.re[t] += al[j].re[t];
            tot.im[t] += al[j].im[t];
            half[j % 2].re[t] += al[j].re[t];
            half[j % 2].im[t] += al[j].im[t];
        }

    CohResult out;
    if (!shuffle && n >= 16)
        out.rate = fit_record_rate(cohort.hops, tot, p.hop_rate_hz);
    CohVec rest(n), rotated(n);
    for (size_t j = 0; j < order.size(); ++j) {
        for (size_t t = 0; t < n; ++t) {
            rest.re[t] = tot.re[t] - al[j].re[t];
            rest.im[t] = tot.im[t] - al[j].im[t];
        }
        coh_derotate(al[j], rest, false, rotated);
        const double snr = coherent_series_sum(rotated).snr;
        out.per_inst[tag(order[j])] = snr;
        out.best_inst_snr = std::max(out.best_inst_snr, snr);
    }
    // The even half is integrated and the odd half is only its phase reference.
    coh_derotate(half[0], half[1], true, rotated);
    const CohSum fleet = coherent_series_sum(rotated);
    out.deep_snr = fleet.snr;
    out.deep_amplitude = fleet.amplitude;
    out.coh_frac = fleet.coh_frac;
    out.n_src = (int)order.size();
    out.n_rec = (int)n;
    out.align = n_align ? align / n_align : 0.0;
    out.dropped = cohort.dropped;
    return out;
}

/// fleet.py fleet_coherent on the records of `source`. `floor` is the largest statistic of any
/// null trial, and `present` says the PRN cleared floor_margin times it. A PRN whose answer is not
/// finite, which takes a non-finite record, is left out: JSON has no number for it.
inline std::map<int, CohResult> fleet_coherent(const CohSource& source, const CohParams& p) {
    std::set<int> prns;
    int64_t fleet_now = source.fleet_now;
    for (const auto& u : source.got)
        for (const auto& s : u.series) {
            prns.insert(s.prn);
            fleet_now = std::max(fleet_now, s.newest);
        }
    std::map<int, CohCohort> cohorts;
    std::map<int, CohResult> out;
    for (int prn : prns) {
        auto cohort = coh_cohort(source, prn, fleet_now, p);
        if (!cohort)
            continue;
        if (auto row = coh_combine(source, *cohort, nullptr, p))
            out.emplace(prn, std::move(*row));
        cohorts.emplace(prn, std::move(*cohort));
    }
    if (out.empty())
        return out;

    // The null: every series' values shuffled over its own hops, which keeps the amplitudes and
    // energies and destroys the phase the senders share. Every series draws, solved or not.
    PyRandom rng(p.seed);
    double floor = 0.0;
    for (int trial = 0; trial < std::max(1, p.null_trials); ++trial) {
        CohShuffle shuffle;
        for (const auto& u : source.got) {
            shuffle.emplace_back();
            for (const auto& s : u.series) {
                std::vector<int> from(s.rec.size());
                std::iota(from.begin(), from.end(), 0);
                rng.shuffle(from);
                shuffle.back().push_back(std::move(from));
            }
        }
        for (const auto& c : cohorts)
            if (const auto row = coh_combine(source, c.second, &shuffle, p))
                floor = std::max({floor, row->deep_snr, row->best_inst_snr});
    }
    for (auto it = out.begin(); it != out.end();) {
        CohResult& v = it->second;
        v.floor = floor;
        v.present = v.deep_snr >= p.floor_margin * floor;
        if (std::isfinite(v.deep_amplitude) && std::isfinite(v.align)
            && (!v.rate || (std::isfinite(v.rate->hz) && std::isfinite(v.rate->sigma_hz))))
            ++it;
        else
            it = out.erase(it);
    }
    return out;
}

// ---- the request and its reply -----------------------------------------------------------------

/// One get_coherent request.
struct CohRequest {
    std::string chain;
    int n_win = 0;
    int lag = 0; ///< newest windows to drop; not used with win_hi
    std::optional<uint64_t> win_hi;
    std::set<std::string> exclude; ///< nodes
    CohParams params;
};

/// Is `s` safe to repeat in a JSON reply, whose text must be UTF-8?
inline bool coh_printable(const std::string& s) {
    return !s.empty()
           && std::all_of(s.begin(), s.end(), [](char c) { return c > ' ' && c <= '~'; });
}

/// A comma list's entries, of which none may be empty.
inline std::vector<std::string> coh_list(const std::string& name, const std::string& v) {
    std::vector<std::string> out;
    std::stringstream ss(v + ",");
    for (std::string tok; std::getline(ss, tok, ',');) {
        if (tok.empty())
            throw std::invalid_argument(name + " has an empty entry");
        out.push_back(tok);
    }
    return out;
}

/// The whole of `v` as an integer in [lo, hi].
template<typename T>
T coh_integer(const std::string& name, const std::string& v, T lo, T hi) {
    T x{};
    const auto r = std::from_chars(v.data(), v.data() + v.size(), x);
    if (r.ec != std::errc() || r.ptr != v.data() + v.size() || x < lo || x > hi)
        throw std::invalid_argument(name + " must be an integer from " + std::to_string(lo) + " to "
                                    + std::to_string(hi));
    return x;
}

/// The whole of `v` as a finite number that is not negative.
inline double coh_number(const std::string& name, const std::string& v) {
    char* end = nullptr;
    const double x = std::strtod(v.c_str(), &end);
    if (v.empty() || *end != '\0' || !std::isfinite(x) || x < 0.0)
        throw std::invalid_argument(name + " must be a finite number >= 0");
    return x;
}

/// A get_coherent query against a ring of `depth` windows. Throws std::invalid_argument, whose
/// text says what is wrong, on a parameter that is missing, malformed or unknown: a misspelt
/// `exclude` that was passed over would serve the senders it fences.
inline CohRequest parse_coh_request(const std::map<std::string, std::string>& query, int depth) {
    static const std::set<std::string> known{"chain",        "n_win",   "lag",    "win_hi",
                                             "min_inst",     "min_rec", "seed",   "hop_rate_hz",
                                             "floor_margin", "prns",    "exclude"};
    for (const auto& kv : query)
        if (!known.count(kv.first))
            throw std::invalid_argument(
                (coh_printable(kv.first) ? kv.first : std::string("a parameter"))
                + " is not a parameter of get_coherent");
    const auto need = [&](const std::string& name) -> const std::string& {
        const auto it = query.find(name);
        if (it == query.end())
            throw std::invalid_argument(name + " is missing");
        return it->second;
    };
    constexpr int INT_TOP = std::numeric_limits<int>::max();
    CohRequest q;
    q.chain = need("chain");
    if (!coh_printable(q.chain) || q.chain.size() > (size_t)TELEM_NAME)
        throw std::invalid_argument("chain must be a chain's name");
    q.n_win = coh_integer("n_win", need("n_win"), 1, depth);
    if (query.count("win_hi"))
        q.win_hi = coh_integer<uint64_t>("win_hi", need("win_hi"), 0, UINT64_MAX);
    if (!q.win_hi || query.count("lag"))
        q.lag = coh_integer("lag", need("lag"), 0, depth);
    if (!q.win_hi && q.n_win + q.lag > depth)
        throw std::invalid_argument("n_win + lag is more than the " + std::to_string(depth)
                                    + " windows held");
    q.params.min_instances = coh_integer("min_inst", need("min_inst"), 1, INT_TOP);
    q.params.min_records = coh_integer("min_rec", need("min_rec"), 1, INT_TOP);
    q.params.floor_margin = coh_number("floor_margin", need("floor_margin"));
    q.params.seed = coh_integer<uint64_t>("seed", need("seed"), 0, UINT64_MAX);
    if (query.count("hop_rate_hz"))
        q.params.hop_rate_hz = coh_number("hop_rate_hz", need("hop_rate_hz"));
    if (query.count("prns")) {
        q.params.prns.emplace();
        for (const auto& t : coh_list("prns", need("prns")))
            q.params.prns->insert(coh_integer("prns", t, 1, INT_TOP));
    }
    if (query.count("exclude") && !need("exclude").empty())
        for (const auto& t : coh_list("exclude", need("exclude")))
            q.exclude.insert(t);
    return q;
}

/// Answer `q` from its snapshot: the one serializer of the endpoint and of the offline driver.
inline nlohmann::json coh_reply(const CohRequest& q, const CohSnapshot& snap) {
    const auto t0 = std::chrono::steady_clock::now();
    const CohSource source = coherent_source(snap, q.params.prns);
    const std::map<int, CohResult> rows = fleet_coherent(source, q.params);
    nlohmann::json insts = nlohmann::json::array();
    for (const auto& u : source.got)
        insts.push_back(u.inst);
    nlohmann::json prns = nlohmann::json::object();
    for (const auto& kv : rows) {
        const CohResult& v = kv.second;
        nlohmann::json dropped = nlohmann::json::array();
        for (const auto& d : v.dropped)
            dropped.push_back({d.first, d.second});
        prns[std::to_string(kv.first)] = {
            {"deep_snr", v.deep_snr},
            {"deep_amplitude", v.deep_amplitude},
            {"coh_frac", v.coh_frac},
            {"n_src", v.n_src},
            {"n_rec", v.n_rec},
            {"align", v.align},
            {"per_inst", v.per_inst},
            {"best_inst_snr", v.best_inst_snr},
            {"rate_hz", v.rate ? nlohmann::json(v.rate->hz) : nlohmann::json()},
            {"rate_sigma_hz", v.rate ? nlohmann::json(v.rate->sigma_hz) : nlohmann::json()},
            {"dropped", dropped},
            {"floor", v.floor},
            {"present", v.present}};
    }
    const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - t0;
    return {{"chain", q.chain},
            {"n_win", q.n_win},
            {"lag", q.lag},
            {"win_lo", snap.empty() ? nlohmann::json() : nlohmann::json(snap.front().win)},
            {"win_hi", snap.empty() ? nlohmann::json() : nlohmann::json(snap.back().win)},
            {"fleet_now", source.fleet_now},
            {"insts", insts},
            {"compute_ms", ms.count()},
            {"prns", prns}};
}

} // namespace gnss

#endif // GNSS_FLEET_COHERENT_HPP
