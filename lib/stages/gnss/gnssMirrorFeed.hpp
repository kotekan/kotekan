/**
 * @file
 * @brief The CHORD end of the mirror stream: MIRR and MPHS records parsed, their GPS times put
 *        on the F-engine's channel-sample grid, each satellite's rotation evaluated per frame,
 *        and a node's mirror channels kept by sample index. Header-only, no CUDA.
 *
 * The stream (gnssMirrorRecord.hpp, python/scripts/gnss/mirror_phase.py on kv/bladerf-mirror)
 * carries a band's mirror channels at 2 bits (MIRR) and per satellite the rotation that turns
 * them into its template (MPHS): template(t) = mirror(t) exp(+i 2 pi rot(t)), rot(t) =
 * cycles_frac + hz dt + hz_per_s dt^2 / 2, dt = t - the model's time. Every time on the stream
 * is GPS time in integer ns at the SENDER's antenna (its PVT clock, front end included).
 *
 * The grid. Channel sample (hop) n of the F-engine is the wavefront that reached the array at
 * GPST frame0 + n x 5120 ns + tau: frame0 the F-engine start (frame0_nano, a UTC Unix time in
 * integer ns, so GPST = it - 315964800 s + the leap seconds) and tau the receiver clock the
 * broker's PVT measures for the array (14.82 us on 2026-12-04; it held 14.81-14.86 us for a
 * month). The sender puts its samples on the same grid (its grid_offset_ns = (frame0 + tau) mod
 * 5120 ns past the even GPS seconds; 2 s is a whole number of hops), so a mirror sample maps
 * onto one hop with a residual of a few ns. A whole-hop error cannot be seen in a lane's phase
 * slope across channels (one hop is exactly one cycle per channel), only in the correlation.
 */
#ifndef GNSS_MIRROR_FEED_HPP
#define GNSS_MIRROR_FEED_HPP

#include <algorithm> // for max
#include <climits>   // for INT64_MIN
#include <cmath>     // for floor
#include <cstdint>   // for int64_t, uint8_t, uint16_t, uint32_t, int32_t
#include <cstring>   // for memcpy
#include <map>       // for map
#include <mutex>     // for mutex, lock_guard
#include <string>    // for string
#include <vector>    // for vector

namespace gnss {
namespace mirror {

constexpr int64_t HOP_NS = 5120;                ///< channel-sample spacing, ns
constexpr int64_t GPS_EPOCH_UNIX_S = 315964800; ///< 1980-01-06 in Unix seconds
constexpr uint32_t MIRR_MAGIC = 0x5252494D;     ///< "MIRR"
constexpr uint32_t MPHS_MAGIC = 0x5348504D;     ///< "MPHS"
constexpr size_t MIRR_HEAD = 52;                ///< MIRR header with its length prefix
constexpr size_t MPHS_BYTES = 92;               ///< MPHS record with its length prefix
constexpr uint8_t MISSING = 0xFF;               ///< a hop with no mirror sample

template<typename T>
inline T rd(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T)); // the hosts are little-endian (x86-64, aarch64)
    return v;
}

/// A MIRR v1 header. Byte offsets count from the record's start, its u32 length prefix.
struct MirrHead {
    uint32_t len = 0; ///< bytes after the prefix
    uint16_t version = 0, flags = 0;
    uint32_t seq = 0;
    int64_t gpst_s = 0, sample0 = 0;
    int32_t offset_ns = 0;
    uint16_t first_fid = 0, n_chan = 0;
    uint32_t n_samp = 0;
    double t_out = 0;
    /// The first sample's GPS time, ns.
    int64_t gpst_ns() const {
        return gpst_s * 1'000'000'000 + sample0 * HOP_NS + offset_ns;
    }
    size_t chan_bytes() const {
        return ((size_t)n_samp + 1) / 2;
    }
    size_t scales_at() const {
        return MIRR_HEAD;
    }
    size_t payload_at() const {
        return MIRR_HEAD + 4 * (size_t)n_chan;
    }
    size_t total() const {
        return 4 + (size_t)len;
    }
};

/**
 * Parse a MIRR v1 record at @p p (its length prefix first) with @p n bytes available. Returns
 * "" or why it is refused: a short buffer, the magic, the version, a length that does not match
 * the channels and samples, an odd gpst_s, offset_ns outside [0, 5120).
 */
inline std::string parse_mirr(const uint8_t* p, size_t n, MirrHead& h) {
    if (n < MIRR_HEAD)
        return "short header";
    h.len = rd<uint32_t>(p);
    if (rd<uint32_t>(p + 4) != MIRR_MAGIC)
        return "magic";
    h.version = rd<uint16_t>(p + 8);
    h.flags = rd<uint16_t>(p + 10);
    h.seq = rd<uint32_t>(p + 12);
    h.gpst_s = rd<int64_t>(p + 16);
    h.sample0 = rd<int64_t>(p + 24);
    h.offset_ns = rd<int32_t>(p + 32);
    h.first_fid = rd<uint16_t>(p + 36);
    h.n_chan = rd<uint16_t>(p + 38);
    h.n_samp = rd<uint32_t>(p + 40);
    h.t_out = rd<double>(p + 44);
    if (h.version != 1)
        return "version " + std::to_string(h.version);
    if ((size_t)h.len + 4 != h.payload_at() + (size_t)h.n_chan * h.chan_bytes())
        return "length " + std::to_string(h.len) + " for " + std::to_string(h.n_chan) + " x "
               + std::to_string(h.n_samp);
    if (n < h.total())
        return "short record";
    if (h.gpst_s % 2 != 0)
        return "odd gpst_s";
    if (h.offset_ns < 0 || h.offset_ns >= HOP_NS || h.sample0 < 0)
        return "offset";
    return "";
}

/// The 4-bit code (I in bits 0-1, Q in bits 2-3) of channel @p c's sample @p k in a record.
inline uint8_t mirr_code(const uint8_t* rec, const MirrHead& h, size_t c, size_t k) {
    const uint8_t b = rec[h.payload_at() + c * h.chan_bytes() + k / 2];
    return (uint8_t)((b >> (4 * (k % 2))) & 0xF);
}

/// A code's levels: -3, -1, +1, +3 (times the record's scale).
inline int code_i(uint8_t code) {
    return 2 * (code & 3) - 3;
}
inline int code_q(uint8_t code) {
    return 2 * ((code >> 2) & 3) - 3;
}

/// An MPHS v1 phase model (92 B packed; mirror_phase.py's docstring has the offsets).
struct Model {
    uint32_t seq = 0;
    uint8_t sys = 0, sig = 0;
    uint16_t prn = 0;
    uint32_t arc_id = 0;
    int64_t gpst_s = 0, sample0 = 0;
    int32_t offset_ns = 0;
    int64_t cycles_int = 0;
    double cycles_frac = 0, hz = 0, hz_per_s = 0, t_out = 0;
    float fit_rms_cycles = 0, fit_span_s = 0;
    /// The model's time T, GPS ns.
    int64_t t_ns() const {
        return gpst_s * 1'000'000'000 + sample0 * HOP_NS + offset_ns;
    }
    /// rot(t) less whole cycles (the whole cycles only count turns).
    double rot_frac(int64_t t_gps_ns) const {
        const double dt = (double)(t_gps_ns - t_ns()) * 1e-9;
        const double r = cycles_frac + hz * dt + 0.5 * hz_per_s * dt * dt;
        return r - std::floor(r);
    }
};

/// Parse an MPHS v1 record at @p p with @p n bytes available. prn 0 is a heartbeat.
inline std::string parse_mphs(const uint8_t* p, size_t n, Model& m) {
    if (n < MPHS_BYTES)
        return "short record";
    if (rd<uint32_t>(p) != MPHS_BYTES - 4)
        return "length " + std::to_string(rd<uint32_t>(p));
    if (rd<uint32_t>(p + 4) != MPHS_MAGIC)
        return "magic";
    if (rd<uint16_t>(p + 8) != 1)
        return "version " + std::to_string(rd<uint16_t>(p + 8));
    m.seq = rd<uint32_t>(p + 12);
    m.sys = p[16];
    m.sig = p[17];
    m.prn = rd<uint16_t>(p + 18);
    m.arc_id = rd<uint32_t>(p + 20);
    m.gpst_s = rd<int64_t>(p + 24);
    m.sample0 = rd<int64_t>(p + 32);
    m.offset_ns = rd<int32_t>(p + 40);
    m.cycles_int = rd<int64_t>(p + 44);
    m.cycles_frac = rd<double>(p + 52);
    m.hz = rd<double>(p + 60);
    m.hz_per_s = rd<double>(p + 68);
    m.t_out = rd<double>(p + 76);
    m.fit_rms_cycles = rd<float>(p + 84);
    m.fit_span_s = rd<float>(p + 88);
    if (m.offset_ns < 0 || m.offset_ns >= HOP_NS)
        return "offset";
    return "";
}

/**
 * @class Grid
 * @brief The F-engine's channel-sample grid in GPS time at the array: hop n at
 *        frame0_gpst + n x 5120 ns + tau.
 */
struct Grid {
    int64_t frame0_gpst_ns = 0; ///< hop 0's F-engine time, GPS ns
    int64_t tau_ns = 0;         ///< the array's receiver clock (PVT), ns

    /// From the F-engine's frame0_nano (UTC Unix ns), GPST - UTC in s, and tau.
    static Grid from_unix(int64_t frame0_unix_ns, int leap_s, int64_t tau_ns) {
        Grid g;
        g.frame0_gpst_ns =
            frame0_unix_ns - GPS_EPOCH_UNIX_S * 1'000'000'000LL + (int64_t)leap_s * 1'000'000'000LL;
        g.tau_ns = tau_ns;
        return g;
    }
    /// The GPS time at the array of hop @p hop's wavefront.
    int64_t gpst_of_hop(int64_t hop) const {
        return frame0_gpst_ns + hop * HOP_NS + tau_ns;
    }
    /// The hop nearest GPS time @p t, with @p resid = t - its time (|resid| <= 2560).
    int64_t hop_of(int64_t t, int64_t* resid = nullptr) const {
        const int64_t d = t - frame0_gpst_ns - tau_ns;
        int64_t q = d / HOP_NS, r = d % HOP_NS;
        if (r < 0) {
            r += HOP_NS;
            --q;
        }
        if (r >= HOP_NS / 2) {
            r -= HOP_NS;
            ++q;
        }
        if (resid)
            *resid = r;
        return q;
    }
    /// The grid's place past the even GPS seconds (what the sender's grid_offset_ns must be).
    int64_t offset_ns() const {
        const int64_t r = (frame0_gpst_ns + tau_ns) % HOP_NS;
        return r < 0 ? r + HOP_NS : r;
    }
};

/**
 * Satellite @p m's rotation over the hops hop0 + k, k = 0..n-1, as rot = a + b k + c k^2
 * cycles: a = rot at hop0 less whole cycles, b and c from hz and hz_per_s at the hop spacing.
 * Exact in real arithmetic; a single float per term keeps |b k| <~ 1e3 cycles to ~1e-4.
 */
struct FrameRot {
    double a = 0, b = 0, c = 0;
};
inline FrameRot frame_rot(const Model& m, const Grid& g, int64_t hop0) {
    const int64_t t0 = g.gpst_of_hop(hop0);
    const double dt0 = (double)(t0 - m.t_ns()) * 1e-9, step = (double)HOP_NS * 1e-9;
    FrameRot f;
    f.a = m.rot_frac(t0);
    f.b = (m.hz + m.hz_per_s * dt0) * step;
    f.c = 0.5 * m.hz_per_s * step * step;
    return f;
}

/**
 * @class Store
 * @brief A node's mirror channels by hop: the 4-bit codes of the records that reach it, in a
 *        ring of @c capacity hops (a power of two), for the frames the GPU asks for.
 *
 * A hop is kept with its number, so a stale slot (overwritten or never written) reads MISSING.
 * A record is placed whole: refused if its first sample is off the grid by more than @p tol_ns
 * (the sender is on another grid: a new F-engine start, a wrong tau) or older than the ring.
 * Channels the record does not carry stay MISSING; the record's channels we do not keep are
 * skipped.
 */
class Store {
public:
    Store() = default;
    Store(std::vector<int> fids, int capacity_log2) :
        _fids(std::move(fids)), _cap((int64_t)1 << capacity_log2), _tag((size_t)_cap, INT64_MIN),
        _codes(_fids.size() * (size_t)_cap, MISSING) {}

    size_t n_chan() const {
        return _fids.size();
    }
    const std::vector<int>& fids() const {
        return _fids;
    }
    int64_t capacity() const {
        return _cap;
    }
    int64_t newest_hop() const {
        return _newest;
    }

    /// Place record @p rec (parsed into @p h). Returns the samples placed, or -1 with @p why.
    int64_t insert(const uint8_t* rec, const MirrHead& h, const Grid& g, int64_t tol_ns,
                   std::string* why = nullptr, int64_t* resid_out = nullptr) {
        int64_t resid = 0;
        const int64_t hop0 = g.hop_of(h.gpst_ns(), &resid);
        if (resid_out)
            *resid_out = resid;
        if (resid > tol_ns || resid < -tol_ns) {
            if (why)
                *why = "off grid by " + std::to_string(resid) + " ns";
            return -1;
        }
        const int64_t last = hop0 + (int64_t)h.n_samp - 1;
        const int64_t newest = _newest == INT64_MIN || last > _newest ? last : _newest;
        // hops before the ring's window would overwrite newer ones
        const int64_t first = std::max(hop0, newest - _cap + 1);
        if (first > last) {
            if (why)
                *why = "older than the ring";
            return -1;
        }
        std::vector<int> col(_fids.size(), -1);
        for (size_t i = 0; i < _fids.size(); ++i) {
            const int c = _fids[i] - (int)h.first_fid;
            if (c >= 0 && c < (int)h.n_chan)
                col[i] = c;
        }
        for (int64_t hop = first; hop <= last; ++hop) {
            const size_t s = (size_t)(hop & (_cap - 1)), k = (size_t)(hop - hop0);
            _tag[s] = hop;
            for (size_t i = 0; i < _fids.size(); ++i)
                _codes[i * (size_t)_cap + s] =
                    col[i] < 0 ? MISSING : mirr_code(rec, h, (size_t)col[i], k);
        }
        _newest = newest;
        return (last - first + 1) * (int64_t)_fids.size();
    }

    /// Codes of hops [hop0, hop0 + n) of channels @p fids into @p out [fid][n]; MISSING where
    /// there is none and for a channel not kept. Returns the hops a record covered.
    int64_t fill(const std::vector<int>& fids, int64_t hop0, int n, uint8_t* out) const {
        std::vector<int> idx(fids.size(), -1);
        for (size_t j = 0; j < fids.size(); ++j)
            for (size_t i = 0; i < _fids.size(); ++i)
                if (_fids[i] == fids[j])
                    idx[j] = (int)i;
        int64_t present = 0;
        for (int k = 0; k < n; ++k) {
            const int64_t hop = hop0 + k;
            const size_t s = (size_t)(hop & (_cap - 1));
            const bool ok = _cap > 0 && _tag[s] == hop;
            present += ok;
            for (size_t j = 0; j < fids.size(); ++j)
                out[j * (size_t)n + k] =
                    ok && idx[j] >= 0 ? _codes[(size_t)idx[j] * (size_t)_cap + s] : MISSING;
        }
        return present;
    }

private:
    std::vector<int> _fids;
    int64_t _cap = 0;
    std::vector<int64_t> _tag;
    std::vector<uint8_t> _codes;
    int64_t _newest = INT64_MIN;
};

/**
 * @class Board
 * @brief The process-wide mirror state: GnssMirrorRecv writes the grid, the channels and the
 *        phase models; each GPU half's injector reads its channels and the models per frame.
 *        One mutex.
 */
class Board {
public:
    static Board& instance() {
        static Board b;
        return b;
    }
    /// The receiver's grid and channels; until then fill() reads MISSING.
    void configure(const Grid& g, std::vector<int> fids, int capacity_log2) {
        std::lock_guard<std::mutex> lk(_m);
        _grid = g;
        _store = Store(std::move(fids), capacity_log2);
        _models.clear();
    }
    Grid grid() const {
        std::lock_guard<std::mutex> lk(_m);
        return _grid;
    }
    int64_t insert(const uint8_t* rec, const MirrHead& h, int64_t tol_ns, std::string* why,
                   int64_t* resid) {
        std::lock_guard<std::mutex> lk(_m);
        return _store.insert(rec, h, _grid, tol_ns, why, resid);
    }
    int64_t newest_hop() const {
        std::lock_guard<std::mutex> lk(_m);
        return _store.newest_hop();
    }
    int64_t fill(const std::vector<int>& fids, int64_t hop0, int n, uint8_t* out) const {
        std::lock_guard<std::mutex> lk(_m);
        return _store.fill(fids, hop0, n, out);
    }
    /// A satellite's newest model; a heartbeat (prn 0) is not kept.
    void set_model(const Model& m) {
        if (m.prn == 0)
            return;
        std::lock_guard<std::mutex> lk(_m);
        _models[m.prn] = m;
    }
    /// The models within @p max_age_s of GPS time @p t_ns.
    std::vector<Model> models_at(int64_t t_ns, double max_age_s) const {
        std::lock_guard<std::mutex> lk(_m);
        std::vector<Model> out;
        for (const auto& kv : _models) {
            const double age = (double)(t_ns - kv.second.t_ns()) * 1e-9;
            if (age <= max_age_s && age >= -max_age_s)
                out.push_back(kv.second);
        }
        return out;
    }

private:
    mutable std::mutex _m;
    Grid _grid;
    Store _store;
    std::map<int, Model> _models;
};

} // namespace mirror
} // namespace gnss

#endif // GNSS_MIRROR_FEED_HPP
