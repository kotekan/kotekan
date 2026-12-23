// The one-instance fleet ADR fold (min_inst 1) of fleetadr.py in C++: records_of_frame, _wipe,
// _solo_smooth, SignLoop and fold_record, with the same bits as under CPython 3.14. The names and
// the reasons are fleetadr.py's; a change there is a change here (test_fadr_native.py compares
// them).
//
// What the bits need: no fused multiply-add and no fast-math (native/__init__.py's flags),
// CPython's compensated sum(), and pow() called for a square Python writes as ** 2.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <set>
#include <vector>

namespace {

struct C {
    double r = 0.0, i = 0.0;
};
inline C operator+(C a, C b) {
    return {a.r + b.r, a.i + b.i};
}
inline C operator-(C a, C b) {
    return {a.r - b.r, a.i - b.i};
}
inline C operator-(C a) {
    return {-a.r, -a.i};
}
inline C operator*(C a, C b) {
    return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r};
}
inline C operator*(double a, C b) {
    return {a * b.r, a * b.i};
}
inline C operator/(C a, double b) {
    return {a.r / b, a.i / b};
}
inline C conj(C a) {
    return {a.r, -a.i};
}
inline bool nz(C a) {
    return a.r != 0.0 || a.i != 0.0;
}
inline double mag(C a) {
    return std::hypot(a.r, a.i);
}
inline double phase(C a) {
    return std::atan2(a.i, a.r);
}

volatile double TWO = 2.0; // volatile: the compiler would make pow(x, 2.0) x * x
inline double square(double x) {
    return std::pow(x, TWO);
}

/// CPython's sum() of floats, and of each part of complex numbers: compensated after the first
/// item.
struct Sum {
    double hi = 0.0, lo = 0.0;
    bool first = true;
    void add(double x) {
        if (first) {
            hi = x;
            first = false;
            return;
        }
        const double t = hi + x;
        if (std::fabs(hi) >= std::fabs(x))
            lo += (hi - t) + x;
        else
            lo += (x - t) + hi;
        hi = t;
    }
    double value() const {
        return lo != 0.0 && std::isfinite(lo) ? hi + lo : hi;
    }
};

const double TWO_PI = 2.0 * M_PI, FOUR_PI = 4.0 * M_PI;
const double LOOP_ZETA = 0.707, LOOP_WN = 10.0 / 0.53, LOOP_W_AMP = 0.01, LOOP_W_POW = 0.005;
const double LOOP_LOCK_MIN = 0.2, LOOP_RATE_SIG2 = 25.0, LOOP_RATE_MIN_HZ = 3.0;
const double LOOP_MAX_GAP_S = 0.050;
const int LOOP_RATE_RECORDS = 128;

struct SignLoop {
    double th = 0.0, om = 0.0, amp = 0.0, pow_i = 0.0, pow_q = 0.0, rpow = 0.0;
    C rsum, p1, p2;
    int64_t n = 0;

    C wipe(C h, C t, double dt) {
        th += om * dt;
        const C a = h + t;
        if (!nz(a))
            return {};
        if (n == 0)
            th = phase(a);
        n++;
        const C rot{std::cos(-th), std::sin(-th)};
        h = h * rot;
        t = t * rot;
        const C z = (h.r < 0.0 ? -h : h) + (t.r < 0.0 ? -t : t);
        const C v = z * conj(rot);
        amp += std::max(LOOP_W_AMP, 1.0 / (double)n) * (z.r - amp);
        const double w = std::max(LOOP_W_POW, 1.0 / (double)n);
        pow_i += w * (z.r * z.r - pow_i);
        pow_q += w * (z.i * z.i - pow_q);
        if (amp > 0.0) {
            const double e = std::min(std::max(z.i / amp, -1.0), 1.0);
            th += 2.0 * LOOP_ZETA * LOOP_WN * dt * e;
            om += LOOP_WN * LOOP_WN * dt * e;
        }
        if (n > 2) {
            C d = v * conj(p2);
            d = d * d;
            rsum = rsum + d;
            rpow += d.r * d.r + d.i * d.i;
        }
        p2 = p1;
        p1 = v;
        if (dt > 0.0 && n % LOOP_RATE_RECORDS == 0) {
            const double rate = phase(rsum) / (4.0 * dt);
            const double p = pow_i + pow_q;
            const bool unlocked = (p > 0.0 ? (pow_i - pow_q) / p : 0.0) < LOOP_LOCK_MIN;
            const bool move = unlocked && square(mag(rsum)) > LOOP_RATE_SIG2 * rpow
                              && std::fabs(rate - om) > TWO_PI * LOOP_RATE_MIN_HZ;
            if (move) {
                om = rate;
                pow_i = pow_q = 0.0;
            }
            if (move || !unlocked || n % (8 * LOOP_RATE_RECORDS) == 0) {
                rsum = {};
                rpow = 0.0;
            }
        }
        return v;
    }
};

} // namespace

extern "C" {

/// fleetadr.py's constants and one chain's settings (_Conf).
struct SoloConf {
    int32_t slots[10]; // _ROW_SLOTS
    int32_t hdr_bytes, full_cycle, wipe_signs, max_gap_rec;
    int32_t win_rec, pool_blk, run_blk, lvl_ema_rec, lvl_warm_rec, grid_keep;
    double hps, dark_db, r_min, r_lock, lvl_decay_db_h;
};

/// One frame (_Frame): TelemFrame's header fields, and the fold's record length and grid.
struct SoloFrame {
    int64_t wstart0;
    uint64_t present;
    int64_t len, hpr, grid_hops;
    int32_t n_rec, n_prn, row_total, fft_len;
};

/// What publish() and the break log read of one satellite (_Sat).
struct SoloSat {
    int64_t hop, hop0, arc, n;
    double adr, trim, res, t, proj_sum;
    int64_t proj_n, proj_k, proj_src;
    int32_t prn, n_inst, n_silent, silent, n_grid, has_break;
    int64_t grid_hop[4], grid_arc[4], grid_n[4];
    double grid_adr[4];
    int64_t brk_hop, brk_n_rec, brk_dark, brk_silent, brk_noenergy, brk_usable, brk_vouch;
    double brk_gap, brk_lag;
    int32_t brk_flip, pad;
};
}

namespace {

/// One record of records_of_frame.
struct Rec {
    double dop, trim;
    C s;
    double cost;
    int64_t k, src;
    double e;
    C he, te; // wipe_signs: head and tail times e
};

struct Item {
    C ws;
    double w, p;
};

struct Sat {
    SoloSat o{};
    bool has_hop = false; // a record has been folded (SatAdr.hop is not None)
    // the instance: its last record seen, own phase, level, smoothing window and blocks
    bool has_prev = false, has_x = false, has_win = false, has_loop = false, has_b2 = false;
    int64_t prev_hop = 0;
    double prev_dop = 0.0, x = 0.0, lvl = 0.0;
    int64_t lvl_n = 0;
    C prev_s, b0, b2;
    int b1 = 0;
    std::deque<Item> win;
    std::deque<C> zb;
    int64_t nb = 0, nb_seen = 0, run = 0, dark = 0, dark_silent = 0, noenergy = 0;
    bool silent = false;
    SignLoop loop;
    struct Grid {
        int64_t hop, arc, n;
        double adr;
    };
    std::deque<Grid> grid;
};

class Solo {
public:
    explicit Solo(const SoloConf& c) : _c(c), _full(c.full_cycle || c.wipe_signs) {}

    /// Folds the frames, one per window, in order. Returns the satellites held, or -1 for a frame
    /// that does not fit its header.
    int fold(double now, int clear, const char* const* bufs, const SoloFrame* fr, int n_fr,
             const int32_t* want, int n_want) {
        if (clear)
            _sats.clear();
        for (Sat& st : _sats) {
            st.o.proj_sum = 0.0;
            st.o.proj_n = st.o.proj_k = st.o.proj_src = 0;
        }
        const std::set<int> w(want, want + n_want);
        for (int i = 0; i < n_fr; i++)
            if (!frame(now, bufs[i], fr[i], w))
                return -1;
        _sats.erase(std::remove_if(_sats.begin(), _sats.end(),
                                   [now](const Sat& s) { return now - s.o.t > 30.0; }),
                    _sats.end());
        return (int)_sats.size();
    }

    void state(SoloSat* out) {
        for (Sat& st : _sats) {
            SoloSat& o = st.o;
            o.silent = st.silent;
            o.n_grid = (int)st.grid.size();
            for (int g = 0; g < o.n_grid; g++) {
                o.grid_hop[g] = st.grid[g].hop;
                o.grid_arc[g] = st.grid[g].arc;
                o.grid_n[g] = st.grid[g].n;
                o.grid_adr[g] = st.grid[g].adr;
            }
            *out++ = o;
            o.has_break = 0;
        }
    }

    bool probe(int prn, double* out) const {
        for (const Sat& s : _sats)
            if (s.o.prn == prn) {
                const double v[] = {
                    s.lvl,          (double)s.lvl_n,    s.x,          (double)s.run,
                    (double)s.dark, (double)s.noenergy, (double)s.nb, s.b0.r,
                    s.b0.i,         s.prev_s.r,         s.prev_s.i,   s.loop.th,
                    s.loop.om,      s.loop.amp,         s.loop.pow_i, s.loop.pow_q,
                    s.loop.rsum.r,  s.loop.rsum.i,      s.loop.rpow,  (double)s.loop.n};
                std::copy(std::begin(v), std::end(v), out);
                return true;
            }
        return false;
    }

private:
    bool frame(double now, const char* buf, const SoloFrame& f, const std::set<int>& want) {
        const int64_t row = (int64_t)f.row_total * 4;
        if (f.fft_len <= 0 || f.grid_hops <= 0
            || _c.hdr_bytes + (int64_t)f.n_rec * f.n_prn * row > f.len)
            return false;
        // the wanted rows, in the order of TelemFrame._index()
        std::vector<std::pair<int, int>> rows;
        int r0 = 0;
        while (r0 < f.n_rec && !(f.present >> r0 & 1))
            r0++;
        for (int p = 0; r0 < f.n_rec && p < f.n_prn; p++) {
            const int prn = (int)(f32(buf, _c.hdr_bytes + ((int64_t)r0 * f.n_prn + p) * row) + 0.5);
            if (prn <= 0)
                continue;
            auto it = std::find_if(rows.begin(), rows.end(),
                                   [prn](const std::pair<int, int>& x) { return x.first == prn; });
            if (it == rows.end())
                rows.emplace_back(prn, p);
            else
                it->second = p;
        }
        rows.erase(
            std::remove_if(rows.begin(), rows.end(),
                           [&](const std::pair<int, int>& x) { return !want.count(x.first); }),
            rows.end());
        // [record][row], and the rows in the order their first record arrived
        std::vector<std::vector<Rec>> recs(f.n_rec, std::vector<Rec>(rows.size()));
        std::vector<std::vector<char>> have(f.n_rec, std::vector<char>(rows.size(), 0));
        std::vector<size_t> order;
        std::vector<char> seen(rows.size(), 0);
        for (int r = 0; r < f.n_rec; r++) {
            if (!(f.present >> r & 1))
                continue;
            for (size_t j = 0; j < rows.size(); j++) {
                const int64_t at = _c.hdr_bytes + ((int64_t)r * f.n_prn + rows[j].second) * row;
                if (!decode(buf, at, recs[r][j]))
                    continue;
                have[r][j] = 1;
                if (!seen[j]) {
                    seen[j] = 1;
                    order.push_back(j);
                }
            }
        }
        for (int r = 0; r < f.n_rec; r++) {
            if (!(f.present >> r & 1))
                continue;
            const int64_t num = f.wstart0 + (int64_t)r * f.hpr * f.fft_len;
            const int64_t hop = num / f.fft_len - (num % f.fft_len < 0);
            for (Sat& st : _sats) {
                if (!st.has_hop || !want.count(st.o.prn))
                    continue;
                bool here = false;
                for (size_t j = 0; j < rows.size() && !here; j++)
                    here = have[r][j] && rows[j].first == st.o.prn;
                if (!here)
                    st.noenergy++;
            }
            for (size_t j : order) {
                if (!have[r][j])
                    continue;
                Sat& st = sat(rows[j].first);
                const Rec& v = recs[r][j];
                if (v.cost >= 0.0) {
                    st.o.proj_sum += v.cost;
                    st.o.proj_n++;
                }
                st.o.proj_k = std::max(st.o.proj_k, v.k);
                st.o.proj_src |= v.src;
                record(st, hop, v, f.hpr, f.grid_hops);
                st.o.t = now;
            }
        }
        return true;
    }

    static double f32(const char* buf, int64_t at) {
        float x;
        std::memcpy(&x, buf + at, 4);
        return x;
    }

    Sat& sat(int prn) {
        for (Sat& s : _sats)
            if (s.o.prn == prn)
                return s;
        _sats.emplace_back();
        _sats.back().o.prn = prn;
        return _sats.back();
    }

    bool decode(const char* buf, int64_t at, Rec& v) const {
        double q[10];
        for (int i = 0; i < 10; i++)
            q[i] = f32(buf, at + 4 * (int64_t)_c.slots[i]);
        const double e = q[3];
        if (e <= 0.0 || !std::isfinite(q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + q[6]))
            return false;
        if (!std::isfinite(q[7] + q[8] + q[9]))
            q[7] = q[8] = q[9] = 0.0;
        const C a{q[1] / e, q[2] / e};
        C h{q[4] / e, q[5] / e};
        if (!nz(h))
            h = a;
        const C t = a - h;
        v.dop = q[0];
        v.trim = q[6];
        v.s = _c.full_cycle ? a : h * h + t * t;
        v.cost = q[7];
        v.k = (int64_t)q[8];
        v.src = (int64_t)q[9];
        v.e = e;
        if (_c.wipe_signs) {
            v.he = e * h;
            v.te = e * t;
        }
        return true;
    }

    void learn(Sat& st, double p_db) const {
        st.lvl += (p_db - st.lvl) / (double)std::min<int64_t>(st.lvl_n + 1, _c.lvl_ema_rec);
        st.lvl_n++;
    }

    /// _solo_smooth: the window's phasor and power.
    void smooth(Sat& st, int64_t hop, int64_t hpr, C s, const C* sq, double w, C& z,
                double& p) const {
        const C ws = w * s;
        if (!st.has_win || !st.has_prev || st.prev_hop != hop - hpr) {
            st.has_win = true;
            st.win.clear();
            st.b0 = {};
            st.b1 = 0;
            st.has_b2 = false;
        }
        const double m = mag(s);
        st.win.push_back({ws, w, w * (_full ? square(m) : m)});
        if ((int)st.win.size() > _c.win_rec)
            st.win.pop_front();
        Sum zr, zi, wt, pw;
        for (const Item& x : st.win) {
            zr.add(x.ws.r);
            zi.add(x.ws.i);
            wt.add(x.w);
            pw.add(x.p);
        }
        st.b0 = st.b0 + (sq ? w * *sq : ws);
        if (++st.b1 == _c.win_rec) {
            if (st.has_b2) {
                C d = st.b0 * conj(st.b2);
                if (_full && !sq)
                    d = d * d;
                st.zb.push_back(nz(d) ? d / mag(d) : C{});
                if ((int)st.zb.size() > _c.pool_blk)
                    st.zb.pop_front();
                st.nb++;
            }
            st.b2 = st.b0;
            st.has_b2 = true;
            st.b0 = {};
            st.b1 = 0;
        }
        const double t = wt.value();
        z = {};
        p = 0.0;
        if (t > 0.0) {
            z = C{zr.value() + 0.0, zi.value()} / t;
            p = pw.value() / t;
        }
    }

    /// fold_record for one instance: every median over instances is its one value.
    void record(Sat& st, int64_t hop, const Rec& v, int64_t hpr, int64_t grid_hops) const {
        SoloSat& o = st.o;
        const double decay_db = _c.lvl_decay_db_h * ((double)hpr / _c.hps) / 3600.0;
        const double turn = _full ? TWO_PI : FOUR_PI;
        C s = v.s;
        if (_c.wipe_signs) {
            double dt = st.has_prev ? (double)(hop - st.prev_hop) / _c.hps : 0.0;
            if (!st.has_loop || !(0.0 < dt && dt < LOOP_MAX_GAP_S)) {
                st.loop = SignLoop();
                st.has_loop = true;
                dt = 0.0;
            }
            s = st.loop.wipe(v.he, v.te, dt) / v.e;
        }
        double p;
        smooth(st, hop, hpr, s, _c.wipe_signs ? &v.s : nullptr, v.e, s, p);

        const bool contiguous =
            st.has_hop && 0 < hop - o.hop && hop - o.hop <= _c.max_gap_rec * hpr;
        const double dt = contiguous ? (double)(hop - o.hop) / _c.hps : 0.0;
        const bool live = nz(s);
        bool vouch = false, down = false, dip = false;
        double res = 0.0, p_db = 0.0;
        const double dcmd = st.prev_dop * dt;
        if (live) {
            if (contiguous && st.has_prev && nz(st.prev_s) && st.prev_hop == o.hop) {
                vouch = true;
                res = (st.has_x ? st.x : o.res) + phase(s * conj(st.prev_s)) / turn;
            }
            p_db = 10.0 * std::log10(p);
            if (st.lvl_n == 0) {
                st.lvl = p_db;
                st.lvl_n = 1;
            } else if (st.lvl_n < _c.lvl_warm_rec) {
                learn(st, p_db);
            } else {
                down = p_db - st.lvl < -_c.dark_db;
                dip = !(p_db >= st.lvl - _c.dark_db);
                if (!dip)
                    learn(st, p_db);
            }
        }
        const int n_b = (int)st.zb.size();
        if (st.nb != st.nb_seen) {
            st.nb_seen = st.nb;
            if (n_b >= _c.pool_blk / 2) {
                Sum zr, zi;
                for (C u : st.zb) {
                    zr.add(u.r);
                    zi.add(u.i);
                }
                const double r = mag({zr.value() + 0.0, zi.value()}) / n_b;
                const bool turned = st.silent ? r >= _c.r_lock : r < _c.r_min;
                st.run = turned ? st.run + 1 : 0;
                if (st.run >= _c.run_blk) {
                    st.silent = !st.silent;
                    st.run = 0;
                }
            }
        }
        const bool lost = st.silent || down || n_b < _c.pool_blk / 2;
        if (dip) {
            if (!lost)
                learn(st, p_db);
            else
                st.lvl -= decay_db;
        }
        o.n_silent = lost && live ? 1 : 0;
        const int64_t before = st.has_prev ? st.prev_hop : 0;
        if (lost || !live) {
            st.dark++;
            if (lost)
                st.dark_silent++;
            seen(st, hop, v.dop, s);
            return;
        }
        const bool flip = vouch && _full && std::fabs(res - o.res) > 0.25;
        if (vouch && !flip) {
            st.x = res;
            st.has_x = true;
            const double dres = res - o.res;
            o.adr += dcmd - dres;
            o.res += dres;
            o.trim += v.trim;
            o.n++;
        } else {
            if (st.has_hop) {
                o.has_break = 1;
                o.brk_hop = hop;
                o.brk_n_rec = o.n;
                o.brk_gap = (double)(hop - o.hop) / (double)hpr;
                o.brk_dark = st.dark;
                o.brk_silent = st.dark_silent;
                o.brk_noenergy = st.noenergy;
                o.brk_usable = 1;
                o.brk_vouch = vouch;
                o.brk_lag = (double)(hop - before) / (double)hpr;
                o.brk_flip = flip;
            }
            o.arc++;
            o.hop0 = hop;
            o.adr = o.trim = o.res = 0.0;
            st.x = 0.0;
            st.has_x = true;
            o.n = 1;
        }
        st.dark = st.dark_silent = st.noenergy = 0;
        o.hop = hop;
        st.has_hop = true;
        o.n_inst = 1;
        seen(st, hop, v.dop, s);
        if (hop % grid_hops == 0) {
            st.grid.push_back({hop, o.arc, o.n, o.adr});
            if ((int)st.grid.size() > _c.grid_keep)
                st.grid.pop_front();
        }
    }

    static void seen(Sat& st, int64_t hop, double dop, C s) {
        st.has_prev = true;
        st.prev_hop = hop;
        st.prev_dop = dop;
        st.prev_s = s;
    }

    const SoloConf _c;
    const bool _full;
    std::vector<Sat> _sats; // in the order they were first seen, as FleetAdr.sats
};

} // namespace

extern "C" {

void solo_sizes(int32_t* out) {
    out[0] = sizeof(SoloConf);
    out[1] = sizeof(SoloFrame);
    out[2] = sizeof(SoloSat);
}
void* solo_new(const SoloConf* c) {
    return new Solo(*c);
}
void solo_free(void* h) {
    delete static_cast<Solo*>(h);
}
int solo_fold(void* h, double now, int clear, const char* const* bufs, const SoloFrame* fr,
              int n_fr, const int32_t* want, int n_want) {
    return static_cast<Solo*>(h)->fold(now, clear, bufs, fr, n_fr, want, n_want);
}
void solo_state(void* h, SoloSat* out) {
    static_cast<Solo*>(h)->state(out);
}
int solo_probe(void* h, int prn, double* out) {
    return static_cast<Solo*>(h)->probe(prn, out);
}
}
