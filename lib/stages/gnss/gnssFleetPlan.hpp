/**
 * @file
 * @brief The fleet lane plan (docs/CHORD_FLEET_LANE_PLAN.md): the report a GPU sends of the
 *        lanes it measured, the plan it gets back, and the choice of each lane's sources.
 *        Header-only, no CUDA.
 */
#ifndef GNSS_FLEET_PLAN_HPP
#define GNSS_FLEET_PLAN_HPP

#include "gnssElemSteer.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace gnss {

/// One lane a chain measured on one channel: the board's entry, named by chain and PRN.
struct PlanEntry {
    std::string chain; ///< the chain's name without its GPU ("gal_e5b")
    int prn = 0;
    int freq_id = 0;
    bool held = false; ///< published from the hold, not live
    double coh = 0.0;
    double power = 0.0;
    double held_s = 0.0;
    double t_utc = 0.0;                   ///< the instant los describes
    double los[3] = {0.0, 0.0, 1.0};      ///< ENU unit vector
    double los_rate[3] = {0.0, 0.0, 0.0}; ///< per second
    std::vector<std::complex<float>> q;   ///< [n_elem], raw frame (gnssFleetLane.hpp)
    /// q with its own channel's geometric phase put in (fleet_plan::desteer): two channels'
    /// then compare by a plain product. Not on the wire.
    std::vector<std::complex<float>> d;
};

/// A (chain, channel) a GPU needs lanes on.
struct PlanWant {
    std::string chain;
    int freq_id = 0;
};

/// What one GPU sends: every lane it measured, and what it needs.
struct PlanReport {
    std::string node;
    int gpu = 0;
    int n_elem = 0;
    int64_t seq = 0; ///< F-engine sequence number of the frame it was built on
    double t_utc = 0.0;
    std::vector<PlanEntry> entries;
    std::vector<PlanWant> wants;
};

/// One source of a planned lane. remote >= 0 indexes LanePlan::remote; -1 is the receiving
/// GPU's own board entry on freq_id.
struct PlanSource {
    std::string node;
    int gpu = 0;
    int freq_id = 0;
    int remote = -1;
};

/// A satellite's lane on one target channel: one source, or the nearest below and above.
struct PlanLane {
    std::string chain;
    int prn = 0;
    int freq_id = 0;
    int n_src = 0;
    PlanSource src[2];
};

/// What one GPU gets back.
struct LanePlan {
    int n_elem = 0;
    int64_t seq = 0;
    double t_utc = 0.0;
    std::vector<PlanLane> lanes;
    std::vector<PlanEntry> remote; ///< the sources measured on other GPUs
};

namespace fleet_plan {

constexpr uint32_t REPORT_MAGIC = 0x50524e4c; // "LNRP"
constexpr uint32_t PLAN_MAGIC = 0x4c504e4c;   // "LNPL"
constexpr uint32_t VERSION = 1;
constexpr size_t REPORT_HEADER = 48, PLAN_HEADER = 40, ENTRY_FIXED = 120, WANT_BYTES = 32,
                 LANE_BYTES = 88;
constexpr size_t CHAIN_CHARS = 24, NODE_CHARS = 8;

inline size_t entry_bytes(int n_elem) {
    return ENTRY_FIXED + 8 * (size_t)n_elem;
}
inline size_t report_bytes(int n_elem, size_t n_entry, size_t n_want) {
    return REPORT_HEADER + n_entry * entry_bytes(n_elem) + n_want * WANT_BYTES;
}
inline size_t plan_bytes(int n_elem, size_t n_lane, size_t n_remote) {
    return PLAN_HEADER + n_lane * LANE_BYTES + n_remote * entry_bytes(n_elem);
}

template<class T>
inline void put(uint8_t*& p, const T& v) {
    std::memcpy(p, &v, sizeof(T));
    p += sizeof(T);
}
template<class T>
inline void get(const uint8_t*& p, T& v) {
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
}
inline void put_str(uint8_t*& p, const std::string& s, size_t n) {
    std::memset(p, 0, n);
    std::memcpy(p, s.data(), std::min(s.size(), n - 1));
    p += n;
}
inline std::string get_str(const uint8_t*& p, size_t n) {
    const std::string s((const char*)p, strnlen((const char*)p, n));
    p += n;
    return s;
}

inline void put_entry(uint8_t*& p, const PlanEntry& e, int n_elem) {
    put_str(p, e.chain, CHAIN_CHARS);
    put(p, (int32_t)e.prn);
    put(p, (int32_t)e.freq_id);
    put(p, (uint32_t)(e.held ? 1 : 0));
    put(p, (uint32_t)0);
    put(p, e.coh);
    put(p, e.power);
    put(p, e.held_s);
    put(p, e.t_utc);
    for (int i = 0; i < 3; ++i)
        put(p, e.los[i]);
    for (int i = 0; i < 3; ++i)
        put(p, e.los_rate[i]);
    std::memcpy(p, e.q.data(), 8 * (size_t)n_elem);
    p += 8 * (size_t)n_elem;
}
inline void get_entry(const uint8_t*& p, PlanEntry& e, int n_elem) {
    e.chain = get_str(p, CHAIN_CHARS);
    int32_t prn, fid;
    uint32_t flags, pad;
    get(p, prn);
    get(p, fid);
    get(p, flags);
    get(p, pad);
    e.prn = prn;
    e.freq_id = fid;
    e.held = flags & 1u;
    get(p, e.coh);
    get(p, e.power);
    get(p, e.held_s);
    get(p, e.t_utc);
    for (int i = 0; i < 3; ++i)
        get(p, e.los[i]);
    for (int i = 0; i < 3; ++i)
        get(p, e.los_rate[i]);
    e.q.resize((size_t)n_elem);
    std::memcpy(e.q.data(), p, 8 * (size_t)n_elem);
    p += 8 * (size_t)n_elem;
}

/// The entries in the order they are kept when a frame cannot hold them all: by coherence.
inline std::vector<size_t> by_coherence(const std::vector<PlanEntry>& e) {
    std::vector<size_t> o(e.size());
    for (size_t i = 0; i < o.size(); ++i)
        o[i] = i;
    std::stable_sort(o.begin(), o.end(), [&](size_t a, size_t b) { return e[a].coh > e[b].coh; });
    return o;
}

/// Write @p r into @p out (@p cap bytes). The wants always go; the entries that do not fit
/// are left out, lowest coherence first, and counted in @p dropped. Returns the bytes written,
/// 0 if not even the header and the wants fit or an entry's q is not n_elem long.
inline size_t pack_report(const PlanReport& r, uint8_t* out, size_t cap, size_t& dropped) {
    dropped = 0;
    const size_t fixed = REPORT_HEADER + r.wants.size() * WANT_BYTES;
    if (cap < fixed)
        return 0;
    for (const PlanEntry& e : r.entries)
        if (e.q.size() != (size_t)r.n_elem)
            return 0;
    const size_t fit = std::min(r.entries.size(), (cap - fixed) / entry_bytes(r.n_elem));
    dropped = r.entries.size() - fit;
    const std::vector<size_t> order = by_coherence(r.entries);
    uint8_t* p = out;
    put(p, REPORT_MAGIC);
    put(p, VERSION);
    put_str(p, r.node, NODE_CHARS);
    put(p, (int32_t)r.gpu);
    put(p, (int32_t)r.n_elem);
    put(p, (int32_t)fit);
    put(p, (int32_t)r.wants.size());
    put(p, r.seq);
    put(p, r.t_utc);
    for (size_t i = 0; i < fit; ++i)
        put_entry(p, r.entries[order[i]], r.n_elem);
    for (const PlanWant& w : r.wants) {
        put_str(p, w.chain, CHAIN_CHARS);
        put(p, (int32_t)w.freq_id);
        put(p, (int32_t)0);
    }
    return (size_t)(p - out);
}

/// Read a report frame. False if it is not one or is cut short.
inline bool unpack_report(const uint8_t* in, size_t len, PlanReport& r) {
    if (len < REPORT_HEADER)
        return false;
    const uint8_t* p = in;
    uint32_t magic, version;
    int32_t gpu, n_elem, n_entry, n_want;
    get(p, magic);
    get(p, version);
    if (magic != REPORT_MAGIC || version != VERSION)
        return false;
    r.node = get_str(p, NODE_CHARS);
    get(p, gpu);
    get(p, n_elem);
    get(p, n_entry);
    get(p, n_want);
    get(p, r.seq);
    get(p, r.t_utc);
    if (n_elem <= 0 || n_entry < 0 || n_want < 0
        || len < report_bytes(n_elem, (size_t)n_entry, (size_t)n_want))
        return false;
    r.gpu = gpu;
    r.n_elem = n_elem;
    r.entries.resize((size_t)n_entry);
    for (PlanEntry& e : r.entries)
        get_entry(p, e, n_elem);
    r.wants.resize((size_t)n_want);
    for (PlanWant& w : r.wants) {
        int32_t fid, pad;
        w.chain = get_str(p, CHAIN_CHARS);
        get(p, fid);
        get(p, pad);
        w.freq_id = fid;
    }
    return true;
}

/// Write @p pl into @p out (@p cap bytes). A lane whose remote source does not fit is left
/// out and counted in @p dropped; the remote sources are kept by coherence. Returns the bytes
/// written, 0 if not even the header fits.
inline size_t pack_plan(const LanePlan& pl, uint8_t* out, size_t cap, size_t max_lanes,
                        size_t max_remote, size_t& dropped) {
    dropped = 0;
    if (cap < PLAN_HEADER)
        return 0;
    // The remote sources kept, and their new indices.
    const std::vector<size_t> order = by_coherence(pl.remote);
    const size_t n_remote = std::min(order.size(), max_remote);
    std::vector<int> index(pl.remote.size(), -1);
    for (size_t i = 0; i < n_remote; ++i)
        index[order[i]] = (int)i;
    std::vector<const PlanLane*> lanes;
    for (const PlanLane& l : pl.lanes) {
        bool ok = lanes.size() < max_lanes;
        for (int s = 0; s < l.n_src && ok; ++s)
            ok = l.src[s].remote < 0 || index[(size_t)l.src[s].remote] >= 0;
        if (ok)
            lanes.push_back(&l);
        else
            ++dropped;
    }
    if (cap < plan_bytes(pl.n_elem, lanes.size(), n_remote))
        return 0;
    uint8_t* p = out;
    put(p, PLAN_MAGIC);
    put(p, VERSION);
    put(p, (int32_t)pl.n_elem);
    put(p, (int32_t)lanes.size());
    put(p, (int32_t)n_remote);
    put(p, (int32_t)0);
    put(p, pl.seq);
    put(p, pl.t_utc);
    for (const PlanLane* l : lanes) {
        put_str(p, l->chain, CHAIN_CHARS);
        put(p, (int32_t)l->prn);
        put(p, (int32_t)l->freq_id);
        put(p, (int32_t)l->n_src);
        put(p, (int32_t)0);
        for (int s = 0; s < 2; ++s) {
            const PlanSource& src = l->src[s];
            put_str(p, src.node, NODE_CHARS);
            put(p, (int32_t)src.gpu);
            put(p, (int32_t)src.freq_id);
            put(p, (int32_t)(src.remote < 0 || s >= l->n_src ? -1 : index[(size_t)src.remote]));
            put(p, (int32_t)0);
        }
    }
    for (size_t i = 0; i < n_remote; ++i)
        put_entry(p, pl.remote[order[i]], pl.n_elem);
    return (size_t)(p - out);
}

/// Read a plan frame. False if it is not one, is cut short or names a remote source it does
/// not carry.
inline bool unpack_plan(const uint8_t* in, size_t len, LanePlan& pl) {
    if (len < PLAN_HEADER)
        return false;
    const uint8_t* p = in;
    uint32_t magic, version;
    int32_t n_elem, n_lane, n_remote, pad;
    get(p, magic);
    get(p, version);
    if (magic != PLAN_MAGIC || version != VERSION)
        return false;
    get(p, n_elem);
    get(p, n_lane);
    get(p, n_remote);
    get(p, pad);
    get(p, pl.seq);
    get(p, pl.t_utc);
    if (n_elem <= 0 || n_lane < 0 || n_remote < 0
        || len < plan_bytes(n_elem, (size_t)n_lane, (size_t)n_remote))
        return false;
    pl.n_elem = n_elem;
    pl.lanes.resize((size_t)n_lane);
    for (PlanLane& l : pl.lanes) {
        int32_t prn, fid, n_src;
        l.chain = get_str(p, CHAIN_CHARS);
        get(p, prn);
        get(p, fid);
        get(p, n_src);
        get(p, pad);
        if (n_src < 1 || n_src > 2)
            return false;
        l.prn = prn;
        l.freq_id = fid;
        l.n_src = n_src;
        for (int s = 0; s < 2; ++s) {
            int32_t gpu, sfid, remote;
            l.src[s].node = get_str(p, NODE_CHARS);
            get(p, gpu);
            get(p, sfid);
            get(p, remote);
            get(p, pad);
            l.src[s].gpu = gpu;
            l.src[s].freq_id = sfid;
            l.src[s].remote = remote;
            if (s < n_src && remote >= n_remote)
                return false;
        }
    }
    pl.remote.resize((size_t)n_remote);
    for (PlanEntry& e : pl.remote)
        get_entry(p, e, n_elem);
    return true;
}

/// The bytes a packed report or plan frame uses, read from its header; `cap` if `in` is
/// neither.
inline size_t frame_bytes(const uint8_t* in, size_t cap) {
    if (cap < PLAN_HEADER)
        return cap;
    const uint8_t* p = in;
    uint32_t magic, version;
    int32_t n_elem = 0, n_a = 0, n_b = 0;
    get(p, magic);
    get(p, version);
    if (version != VERSION || (magic != REPORT_MAGIC && magic != PLAN_MAGIC))
        return cap;
    if (magic == REPORT_MAGIC)
        p += NODE_CHARS + sizeof(int32_t); // node, gpu
    get(p, n_elem);
    get(p, n_a);
    get(p, n_b);
    if (n_elem <= 0 || n_a < 0 || n_b < 0)
        return cap;
    return std::min(cap, magic == REPORT_MAGIC ? report_bytes(n_elem, (size_t)n_a, (size_t)n_b)
                                               : plan_bytes(n_elem, (size_t)n_a, (size_t)n_b));
}

/// The thresholds of choose().
struct Params {
    double coh_min = 0.08;          ///< a source's coherence, at least
    double neighbour_min = 0.5;     ///< overlap^2 with a neighbouring channel's lane, at least
    double neighbour_mhz = 4.0;     ///< how far a neighbour may be
    double reach_mhz = 12.0;        ///< how far a source may be from its target
    double source_max_age_s = 10.0; ///< a report older than this gives no source
    /// The share of its satellite a measured lane misses, by its coherence: {coherence at
    /// least, share}, highest coherence first, the last row for anything lower.
    std::vector<std::pair<double, double>> coh_loss = {
        {0.6, 0.015}, {0.3, 0.045}, {0.15, 0.12}, {0.0, 0.25}};
    double carry_loss_per_mhz = 0.02; ///< the share a carried lane loses per MHz carried
    /// A chain's own reach, where it is not reach_mhz (L1 C/A's lanes carried to L2).
    std::map<std::string, double> chain_reach_mhz;
    /// chain -> the chains it gives way to: it gets no lane for a PRN on a channel where one
    /// of them has a lane of that PRN. The PRNs of both must name the same satellites.
    std::map<std::string, std::vector<std::string>> gives_way;
    /// chain -> the chains whose measured lanes may also be its sources: the same satellites
    /// under the same PRNs on a neighbouring lobe (gal_e5b: gal_e5a), so a channel between the
    /// two lobes has a source on each side.
    std::map<std::string, std::vector<std::string>> siblings;
    /// A chain's wanted channels lo..hi that only the PRNs listed get a lane on.
    struct PrnOnly {
        std::string chain;
        int lo = 0, hi = 0;
        std::set<int> prns;
    };
    std::vector<PrnOnly> prn_only;
};

constexpr double CHANNEL_HZ = 195312.5;

/// The share of its satellite a source of coherence @p coh is expected to miss.
inline double coherence_loss(const Params& par, double coh) {
    for (const auto& row : par.coh_loss)
        if (coh >= row.first)
            return row.second;
    return par.coh_loss.empty() ? 0.0 : par.coh_loss.back().second;
}

/// The share a lane carried over @p df channels is expected to lose to the carry.
inline double carry_loss(const Params& par, double df) {
    return par.carry_loss_per_mhz * std::abs(df) * CHANNEL_HZ * 1e-6;
}

/// What one choose() saw, for the gauges.
struct Stats {
    int candidates = 0; ///< fresh, coherent measured lanes on any GPU
    int rejected = 0;   ///< ... that matched no neighbouring channel
    int wanted = 0;     ///< (satellite, wanted channel) pairs with a candidate of the chain
    int unfilled = 0;   ///< ... that got no source within reach
};

/// Fill @p e.d, so that neighbour_overlap() needs no shift per pair. @p sh is scratch.
inline void desteer(PlanEntry& e, const ElemSteer& geo, std::vector<ElemSteer::cf>& sh) {
    const size_t n = e.q.size();
    sh.resize(n);
    geo.shift(e.los, e.freq_id * CHANNEL_HZ, sh.data());
    e.d.resize(n);
    for (size_t i = 0; i < n; ++i)
        e.d[i] = e.q[i] * sh[i];
}

/// overlap^2 of lane @p a, turned from its channel to @p b's by the geometric delay along
/// a's line of sight, with lane @p b. Lanes that both hold d (desteer) are compared by it:
/// the same number, each along its own line of sight. @p sh is scratch.
inline double neighbour_overlap(const PlanEntry& a, const PlanEntry& b, const ElemSteer& geo,
                                std::vector<ElemSteer::cf>& sh) {
    const size_t n = a.q.size();
    std::complex<double> dot(0.0, 0.0);
    double na = 0.0, nb = 0.0;
    if (a.d.size() == n && b.d.size() == n) {
        for (size_t i = 0; i < n; ++i) {
            const std::complex<double> va(a.d[i]), vb(b.d[i]);
            dot += std::conj(va) * vb;
            na += std::norm(va);
            nb += std::norm(vb);
        }
        return na > 0.0 && nb > 0.0 ? std::norm(dot) / (na * nb) : 0.0;
    }
    sh.resize(n);
    // conj(D(f_b, e)) D(f_a, e) = conj of the shift over f_b - f_a
    geo.shift(a.los, (b.freq_id - a.freq_id) * CHANNEL_HZ, sh.data());
    for (size_t i = 0; i < n; ++i) {
        const std::complex<double> va =
            std::complex<double>(a.q[i]) * std::conj(std::complex<double>(sh[i]));
        const std::complex<double> vb(b.q[i]);
        dot += std::conj(va) * vb;
        na += std::norm(va);
        nb += std::norm(vb);
    }
    return na > 0.0 && nb > 0.0 ? std::norm(dot) / (na * nb) : 0.0;
}

/// The plan for the GPU that sent @p want, from every GPU's newest report (@p want among them
/// or not). Per (chain, PRN, wanted channel): the satellite's measured lanes of that chain and
/// of its siblings on any GPU that are fresh and coherent and agree with a neighbouring
/// channel's live lane. Of those within reach, below the channel and above it, a live one
/// before a held one, and the one expected to miss least of the satellite there: what its
/// coherence costs plus what the carry loses with distance. Both are named when the lane between
/// them is expected to miss less than the better one alone. No lane where the GPU measures the
/// satellite on the wanted channel itself (its board has that one), where no source is in reach, or
/// where a chain it gives way to has the satellite's lane.
inline LanePlan choose(const std::vector<PlanReport>& reports, const PlanReport& want,
                       const ElemSteer& geo, const Params& par, double now_utc,
                       Stats* stats = nullptr) {
    struct Cand {
        const PlanReport* r;
        const PlanEntry* e;
        bool ok;
    };
    // (chain, prn) -> candidates by channel
    std::map<std::pair<std::string, int>, std::vector<Cand>> sats;
    for (const PlanReport& r : reports) {
        if (now_utc - r.t_utc > par.source_max_age_s || r.n_elem != want.n_elem)
            continue;
        for (const PlanEntry& e : r.entries)
            if (e.coh >= par.coh_min && e.q.size() == (size_t)r.n_elem)
                sats[{e.chain, e.prn}].push_back(Cand{&r, &e, true});
    }
    std::vector<ElemSteer::cf> sh;
    const int near = (int)std::floor(par.neighbour_mhz * 1e6 / CHANNEL_HZ);
    for (auto& kv : sats) {
        std::vector<Cand>& c = kv.second;
        std::sort(c.begin(), c.end(),
                  [](const Cand& a, const Cand& b) { return a.e->freq_id < b.e->freq_id; });
        // The neighbour test: a lane that matches neither the nearest live channel below nor the
        // nearest live channel above (within neighbour_mhz) is not a source. A held lane is
        // no witness: a pass's leakage held on two adjacent channels would vouch for itself.
        // A live lane with no live neighbour stays; a held one needs a live neighbour.
        std::vector<char> ok(c.size(), 1);
        for (size_t i = 0; i < c.size(); ++i) {
            int n_seen = 0, n_agree = 0;
            for (int dir = -1; dir <= 1; dir += 2) {
                for (long j = (long)i + dir; j >= 0 && j < (long)c.size(); j += dir) {
                    const int df = std::abs(c[(size_t)j].e->freq_id - c[i].e->freq_id);
                    if (df > near)
                        break;
                    if (df == 0 || c[(size_t)j].e->held)
                        continue;
                    ++n_seen;
                    if (neighbour_overlap(*c[i].e, *c[(size_t)j].e, geo, sh) >= par.neighbour_min)
                        ++n_agree;
                    break;
                }
            }
            if ((n_seen > 0 || c[i].e->held) && n_agree == 0)
                ok[i] = 0;
        }
        for (size_t i = 0; i < c.size(); ++i) {
            c[i].ok = ok[i];
            if (stats) {
                ++stats->candidates;
                stats->rejected += !ok[i];
            }
        }
    }
    LanePlan pl;
    pl.n_elem = want.n_elem;
    pl.seq = want.seq;
    pl.t_utc = now_utc;
    std::map<const PlanEntry*, int> remote;
    const int reach = (int)std::floor(par.reach_mhz * 1e6 / CHANNEL_HZ);
    // A source on the receiving GPU is named only if it is the lane's own chain's: that GPU
    // looks its board up by the lane's chain. A sibling's travels like any other GPU's.
    auto source = [&](const Cand& c, const std::string& chain) {
        PlanSource s;
        s.node = c.r->node;
        s.gpu = c.r->gpu;
        s.freq_id = c.e->freq_id;
        if (c.r->node == want.node && c.r->gpu == want.gpu && c.e->chain == chain)
            return s;
        const auto it = remote.find(c.e);
        if (it != remote.end()) {
            s.remote = it->second;
        } else {
            s.remote = (int)pl.remote.size();
            remote[c.e] = s.remote;
            pl.remote.push_back(*c.e);
        }
        return s;
    };
    struct Pick {
        const PlanWant* w;
        int prn;
        const Cand *lo, *hi;
    };
    std::vector<Pick> picks;
    std::set<std::tuple<std::string, int, int>> have; // (chain, prn, wanted channel)
    for (const PlanWant& w : want.wants) {
        const auto far = par.chain_reach_mhz.find(w.chain);
        const int reach_w = far == par.chain_reach_mhz.end()
                                ? reach
                                : (int)std::floor(far->second * 1e6 / CHANNEL_HZ);
        const std::set<int>* only = nullptr;
        for (const Params::PrnOnly& p : par.prn_only)
            if (p.chain == w.chain && p.lo <= w.freq_id && w.freq_id <= p.hi)
                only = &p.prns;
        std::vector<std::string> chains = {w.chain};
        const auto sib = par.siblings.find(w.chain);
        if (sib != par.siblings.end())
            chains.insert(chains.end(), sib->second.begin(), sib->second.end());
        std::set<int> prns;
        for (const auto& kv : sats)
            if (std::find(chains.begin(), chains.end(), kv.first.first) != chains.end()
                && (!only || only->count(kv.first.second)))
                prns.insert(kv.first.second);
        for (const int prn : prns) {
            const Cand *lo = nullptr, *hi = nullptr;
            double miss_lo = 0.0, miss_hi = 0.0;
            bool on = false;
            for (const std::string& chain : chains) {
                const auto it = sats.find({chain, prn});
                if (it == sats.end())
                    continue;
                for (const Cand& c : it->second) {
                    if (!c.ok)
                        continue;
                    const int df = c.e->freq_id - w.freq_id;
                    if (df == 0) {
                        on = on || chain == w.chain;
                        continue;
                    }
                    if (std::abs(df) > reach_w)
                        continue;
                    // A held lane's coherence is the one it had when kept: a live source in
                    // reach goes first whatever its expected loss.
                    const double miss = coherence_loss(par, c.e->coh) + carry_loss(par, df);
                    const Cand*& side = df < 0 ? lo : hi;
                    double& side_miss = df < 0 ? miss_lo : miss_hi;
                    if (!side || (side->e->held && !c.e->held)
                        || (side->e->held == c.e->held && miss < side_miss))
                        side = &c, side_miss = miss;
                }
            }
            if (stats) {
                ++stats->wanted;
                stats->unfilled += !on && !lo && !hi;
            }
            if (!on && !lo && !hi)
                continue;
            have.insert(std::make_tuple(w.chain, prn, w.freq_id));
            if (on)
                continue;
            if (lo && hi) {
                // The receiver mixes two sources linearly in frequency (mix_sources). Between
                // them the carry loses as over the two distances in parallel, and each
                // source's own loss counts by its weight squared.
                const double a = w.freq_id - lo->e->freq_id, b = hi->e->freq_id - w.freq_id;
                const double wa = b / (a + b), wb = a / (a + b);
                const double both = wa * wa * coherence_loss(par, lo->e->coh)
                                    + wb * wb * coherence_loss(par, hi->e->coh)
                                    + carry_loss(par, a * b / (a + b));
                if (both >= std::min(miss_lo, miss_hi))
                    (miss_lo <= miss_hi ? hi : lo) = nullptr;
            }
            picks.push_back(Pick{&w, prn, lo, hi});
        }
    }
    for (const Pick& k : picks) {
        const auto gw = par.gives_way.find(k.w->chain);
        bool yields = false;
        if (gw != par.gives_way.end())
            for (const std::string& other : gw->second)
                yields = yields || have.count(std::make_tuple(other, k.prn, k.w->freq_id));
        if (yields)
            continue;
        PlanLane l;
        l.chain = k.w->chain;
        l.prn = k.prn;
        l.freq_id = k.w->freq_id;
        if (k.lo)
            l.src[l.n_src++] = source(*k.lo, l.chain);
        if (k.hi)
            l.src[l.n_src++] = source(*k.hi, l.chain);
        pl.lanes.push_back(l);
    }
    return pl;
}

/// The chain and PRN of a lane's board owner, "/<gpu tag>_<chain>_n2assemble/lane/<prn>" (the
/// generator's stage names: "/gnss0_gal_e5b_n2assemble/lane/10" is gal_e5b, 10). False for any
/// other owner.
inline bool owner_chain_prn(const std::string& owner, std::string& chain, int& prn) {
    static const std::string tail = "_n2assemble/lane/";
    const size_t t = owner.find(tail);
    const size_t u = owner.find('_');
    if (owner.empty() || owner[0] != '/' || t == std::string::npos || u == std::string::npos
        || u + 1 >= t || t + tail.size() >= owner.size())
        return false;
    for (size_t i = t + tail.size(); i < owner.size(); ++i)
        if (owner[i] < '0' || owner[i] > '9')
            return false;
    chain = owner.substr(u + 1, t - u - 1);
    prn = std::stoi(owner.substr(t + tail.size()));
    return true;
}

/// A measured lane (its channel @p fid_src, track and @p q, n = geo.n_elem() elements) on the
/// channel @p fid at time @p t, raw frame: turned by the geometric delay from its channel and
/// along its track, as gnssFleetLane.hpp fleet_lane_direction; on its own channel the track
/// alone moves it. @p los_t gets the line of sight at @p t. False if the track is degenerate.
inline bool source_on_channel(int fid_src, double t_utc, const double* los, const double* los_rate,
                              const std::complex<float>* q, const ElemSteer& geo, int fid, double t,
                              std::vector<ElemSteer::cf>& sh, std::complex<double>* out,
                              double* los_t) {
    const double dt = t_utc > 0.0 ? t - t_utc : 0.0;
    double n2 = 0.0;
    for (int i = 0; i < 3; ++i) {
        los_t[i] = los[i] + los_rate[i] * dt;
        n2 += los_t[i] * los_t[i];
    }
    if (!(n2 > 0.0))
        return false;
    for (int i = 0; i < 3; ++i)
        los_t[i] /= std::sqrt(n2);
    const int n = geo.n_elem();
    sh.resize((size_t)n * 2);
    geo.shift(los, fid_src * CHANNEL_HZ, sh.data());   // D(f_src, e): undoes the source's steering
    geo.shift(los_t, fid * CHANNEL_HZ, sh.data() + n); // D(f, e(t))
    for (int i = 0; i < n; ++i)
        out[i] = std::complex<double>(q[i]) * std::complex<double>(sh[(size_t)i])
                 * std::conj(std::complex<double>(sh[(size_t)n + i]));
    return true;
}

/// A lane on a channel between its two sources: @p a from the source @p da channels away and
/// @p b from the one @p db away, each already on the channel; the nearer one counts for more
/// (linear in frequency) and @p b's common phase is put on @p a's first. @p out may be @p a.
inline void mix_sources(int n, const std::complex<double>* a, const std::complex<double>* b, int da,
                        int db, std::complex<double>* out) {
    std::complex<double> g(0.0, 0.0);
    for (int i = 0; i < n; ++i)
        g += std::conj(a[i]) * b[i];
    const double mag = std::abs(g);
    const std::complex<double> turn = mag > 0.0 ? std::conj(g) / mag : std::complex<double>(1.0);
    const double wa = (double)db / (double)(da + db), wb = (double)da / (double)(da + db);
    for (int i = 0; i < n; ++i)
        out[i] = wa * a[i] + wb * turn * b[i];
}

} // namespace fleet_plan
} // namespace gnss

#endif // GNSS_FLEET_PLAN_HPP
