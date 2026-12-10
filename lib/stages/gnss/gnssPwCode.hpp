#ifndef GNSS_PW_CODE_HPP
#define GNSS_PW_CODE_HPP

#include "gpsPCode.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <stdint.h>
#include <vector>

/**
 * @file
 * @brief The semi-codeless GPS P(Y) replica's chips: P from gpsPCode.hpp times the W bits an
 *        independent receiver measured.
 *
 * Y = P xor W, and W is not public, but its bits are 22 P chips long with edges at week chip
 * indices that are multiples of 22 (measured on PRN 5, 2026-11-28; 15 345 000 = 22 x 697 500,
 * so every X1 epoch starts a bit). A receiver that tracks the satellite wipes its carrier and P
 * and sums each bit's 22 chips: dump j covers week chips [22 j, 22 j + 22), a complex number
 * whose sign along the P(Y) carrier phase is the W bit, in noise. This node multiplies its own
 * P by those dumps, which gives a replica that separates satellites by code and Doppler as any
 * code replica does.
 *
 * Everything is indexed in the satellite's own code time (week chip k of its P code), so
 * neither receiver's clock nor the satellite's enters: the node places chip k where its own
 * tracking of that satellite puts it.
 *
 * Chips here are signed: P logic 0 -> +1, 1 -> -1 (as the other codes), times the dump's I or Q
 * level. A dump that never arrived gives 0, which leaves its 22 chips out of the replica.
 */
namespace gnss {
namespace pw {

constexpr int W_CHIPS = 22;                                 ///< P chips per W bit
constexpr int64_t W_PER_X1 = gps_p::X1_CHIPS / W_CHIPS;     ///< 697 500 dumps per X1 epoch
constexpr int64_t W_PER_WEEK = gps_p::WEEK_CHIPS / W_CHIPS; ///< dumps per week

/// One satellite's recent dumps by index in the week: a ring of @p cap (a power of two) dumps.
class WRing {
public:
    explicit WRing(size_t cap = size_t(1) << 20) :
        _mask(cap - 1), _tag(cap, -1), _i(cap, 0), _q(cap, 0) {
        if (cap == 0 || (cap & (cap - 1)))
            throw std::invalid_argument("gnss::pw::WRing: capacity must be a power of two");
    }

    /// Dumps @p j0 ... @p j0 + n - 1 of the week: @p i and @p q their levels.
    void push(int64_t j0, const int8_t* i, const int8_t* q, size_t n) {
        for (size_t k = 0; k < n; ++k) {
            const int64_t j = j0 + (int64_t)k;
            const size_t s = (size_t)j & _mask;
            _tag[s] = j;
            _i[s] = i[k];
            _q[s] = q[k];
        }
        if (n > 0 && j0 + (int64_t)n - 1 > _newest)
            _newest = j0 + (int64_t)n - 1;
    }

    /// Dump @p j into @p i and @p q; false (and zeros) when the ring does not hold it.
    bool get(int64_t j, int8_t& i, int8_t& q) const {
        const size_t s = (size_t)j & _mask;
        if (j < 0 || _tag[s] != j) {
            i = q = 0;
            return false;
        }
        i = _i[s];
        q = _q[s];
        return true;
    }

    int64_t newest() const {
        return _newest;
    }

    /// Forget everything (a new week, or the sender restarted its count).
    void clear() {
        std::fill(_tag.begin(), _tag.end(), int64_t(-1));
        _newest = -1;
    }

private:
    size_t _mask;
    std::vector<int64_t> _tag;
    std::vector<int8_t> _i, _q;
    int64_t _newest = -1;
};

/**
 * The replica's chips @p k0 ... @p k0 + n - 1 of the week for @p prn: P times the dump each chip
 * lies in, the dump's I level into @p out_i and its Q level into @p out_q. Returns the number of
 * chips left at zero (their dump is missing, or the chip is outside the week).
 */
inline int fill(const gps_p::Tables& t, int prn, int64_t k0, int n, const WRing& w, int8_t* out_i,
                int8_t* out_q) {
    int missing = 0;
    int64_t j = -1;
    int8_t wi = 0, wq = 0;
    bool have = false;
    for (int c = 0; c < n; ++c) {
        const int64_t k = k0 + c;
        if (k < 0 || k >= gps_p::WEEK_CHIPS) {
            out_i[c] = out_q[c] = 0;
            ++missing;
            continue;
        }
        const int64_t jk = k / W_CHIPS;
        if (jk != j) {
            j = jk;
            have = w.get(j, wi, wq);
        }
        if (!have) {
            out_i[c] = out_q[c] = 0;
            ++missing;
            continue;
        }
        const int8_t p = t.chip(prn, k) ? int8_t(-1) : int8_t(1);
        out_i[c] = (int8_t)(p * wi);
        out_q[c] = (int8_t)(p * wq);
    }
    return missing;
}

/// The level of the projection of a dump on the P(Y) axis at @p axis_cycles in its I/Q plane:
/// 2 (I cos + Q sin), rounded, so 2-bit dumps (+-1, +-3) give at most +-8.
inline int8_t on_axis(int8_t i, int8_t q, float c, float s) {
    return (int8_t)std::lrintf(2.0f * ((float)i * c + (float)q * s));
}

/**
 * As fill(), one real chip per week chip: P times the dump's level along the axis
 * (@p axis_cycles, the sender's estimate of the P(Y) carrier's angle in the dump's I/Q plane,
 * good mod half a cycle: the other half flips every chip, a constant sign on the replica).
 * Returns the number of chips left at zero for want of a dump.
 */
inline int fill_axis(const gps_p::Tables& t, int prn, int64_t k0, int n, const WRing& w,
                     float axis_cycles, int8_t* out) {
    const float c = std::cos(2.0f * (float)M_PI * axis_cycles);
    const float s = std::sin(2.0f * (float)M_PI * axis_cycles);
    int missing = 0;
    int64_t j = -1;
    int8_t lvl = 0;
    bool have = false;
    for (int x = 0; x < n; ++x) {
        const int64_t k = k0 + x;
        if (k < 0 || k >= gps_p::WEEK_CHIPS) {
            out[x] = 0;
            ++missing;
            continue;
        }
        const int64_t jk = k / W_CHIPS;
        if (jk != j) {
            int8_t wi, wq;
            j = jk;
            have = w.get(j, wi, wq);
            lvl = have ? on_axis(wi, wq, c, s) : int8_t(0);
        }
        if (!have) {
            out[x] = 0;
            ++missing;
            continue;
        }
        out[x] = t.chip(prn, k) ? (int8_t)-lvl : lvl;
    }
    return missing;
}

/**
 * Stand-in levels for dumps @p j0 ... @p j0 + n - 1 of @p prn that never arrived: +-4 from a hash
 * of (prn, dump index), the same on every node and frame. A slot whose satellite has no dumps
 * (below the horizon, or not tracked by the sender) then despreads P times this sequence instead of
 * nothing: a replica with a real code's energy that matches nothing in the sky, which is what the
 * broker's noise probes and presence floor need, and whose lane stays incoherent instead of holding
 * an old direction.
 */
inline void probe_levels(int prn, int64_t j0, int n, int8_t* out) {
    for (int k = 0; k < n; ++k) {
        uint64_t x =
            (uint64_t)(j0 + k) * 0x9E3779B97F4A7C15ull ^ (uint64_t)prn * 0xC2B2AE3D27D4EB4Full;
        x ^= x >> 31;
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 29;
        out[k] = (x >> 40) & 1 ? int8_t(4) : int8_t(-4);
    }
}

/**
 * The week chip index of the X1 epoch start that a tracked code phase belongs to.
 *
 * A chain that tracks P as a 1.5 s code knows the phase @p c_x1 (chips, [0, X1_CHIPS)) at some
 * instant but not which of the week's 403 200 epochs it is in. @p t_tx_week_s is the transmit
 * time of that instant as seconds of the GPS week (receive time less the light time, good to
 * well under the 0.75 s half period; the satellite clock's offset is under a millisecond). The
 * result is the epoch's first chip, a multiple of X1_CHIPS in [0, WEEK_CHIPS), so the chip at
 * the instant is the result plus floor(c_x1).
 */
inline int64_t x1_epoch_chip(double t_tx_week_s, double c_x1) {
    const double epochs = (t_tx_week_s * gps_p::CHIP_RATE_HZ - c_x1) / (double)gps_p::X1_CHIPS;
    int64_t e = (int64_t)std::llround(epochs);
    const int64_t n = gps_p::WEEK_CHIPS / gps_p::X1_CHIPS;
    e = ((e % n) + n) % n;
    return e * gps_p::X1_CHIPS;
}

} // namespace pw
} // namespace gnss

#endif
