/**
 * @file
 * @brief Which streamed data symbols a record's replica wipes, and which it masks.
 *  - gnss::nav_conf_code
 *  - gnss::nav_symbol_edges
 *  - gnss::nav_symbol_hops
 *  - gnss::NavMask
 *  - gnss::nav_mask_decide
 *  - gnss::nav_mask_signs
 *  - gnss::nav_mask_csk
 *
 * A record despread with streamed symbols (TrackChain's set_nav_symbols) takes one table entry
 * per data symbol of its span. A symbol the ring does not hold, or holds at a confidence under
 * the chain's floor, is masked: its entry is 0, and the despread kernels then synthesise a zero
 * replica over its hops, so those hops add nothing to any trial's correlation or to the replica
 * energy. A record is wiped while its masked symbols cover no more than a set share of its
 * hops; past that it is despread as if no symbol were held. The policy is here, header-only and
 * free of CUDA, so that it can be tested on its own.
 */
#ifndef GNSS_NAV_MASK_HPP
#define GNSS_NAV_MASK_HPP

#include <algorithm> // for max, min
#include <cmath>     // for ceil, floor, isfinite, round
#include <cstdint>   // for int8_t, int16_t, uint8_t
#include <string>    // for string

namespace gnss {

/// A symbol's confidence, |projection| / sigma at the sender, as NavSymbolRing holds it:
/// round(@p conf * 16) clamped to [0, 255]. 255 (15.94 sigma and over) is full confidence.
inline uint8_t nav_conf_code(double conf) {
    const double c = std::round(conf * 16.0);
    if (!(c > 0.0))
        return 0;
    return c >= 255.0 ? (uint8_t)255 : (uint8_t)c;
}

/**
 * @brief The hops at which a record's data symbols change, as the waveform despread's job carries
 *        them (gnss_cuda::DespreadJob::nav_edge).
 *
 * Symbol k + 1 starts at hop @p edge[k], the first hop whose prompt code phase
 * @p C0 + m * @p adv reaches the next multiple of the symbol length @p P. @p C0 is the code
 * phase at hop 0's reference sample (DespreadJob::cp_ref), @p adv the advance per hop, all in
 * combined chips. With @p P the code length these are the hops at which the Psi kernel's
 * code-period count steps. At most @p max_sym symbols, so @p edge holds max_sym - 1.
 *
 * @return the symbols the record's @p n_hops hops reach: the edges written plus one.
 */
inline int nav_symbol_edges(double C0, double P, double adv, int n_hops, int max_sym, int* edge) {
    double e = (std::floor(C0 / P) + 1.0) * P;
    int n = 0;
    for (; n < max_sym - 1; ++n, e += P) {
        const int m = (int)std::ceil((e - C0) / adv);
        if (m >= n_hops)
            break;
        edge[n] = std::max(m, 0);
    }
    return n + 1;
}

/// The hops each of the @p n_tab entries of a record's symbol table covers, from the @p n_sym
/// symbols and @p edge of nav_symbol_edges: entry k takes symbol k's hops, and the last entry
/// also those of every symbol past it, since the kernels read a table that repeats its last
/// entry. The @p hops sum to @p n_hops.
inline void nav_symbol_hops(const int* edge, int n_sym, int n_hops, int n_tab, int* hops) {
    for (int k = 0; k < n_tab; ++k)
        hops[k] = 0;
    for (int k = 0; k < n_sym; ++k) {
        const int a = k == 0 ? 0 : edge[k - 1];
        const int b = k == n_sym - 1 ? n_hops : edge[k];
        hops[std::min(k, n_tab - 1)] += std::max(b - a, 0);
    }
}

/// A chain's masking of streamed symbols (TrackChain's nav_conf_min and nav_mask_max_frac). The
/// defaults mask nothing that is held and wipe a record only when every symbol of its span is
/// held, the rule without masking.
struct NavMask {
    /// A held symbol whose confidence is under this many sigma is masked, as one not held is.
    double conf_min = 0.0;
    /// The share of a record's hops its masked symbols may cover with the record still wiped.
    /// 0 masks nothing: every symbol of the span must be held at conf_min or over, or the
    /// record is not wiped.
    double max_frac = 0.0;
};

/// Why @p m is refused, or "": conf_min a finite number of sigma >= 0, max_frac in [0, 1].
inline std::string nav_mask_error(const NavMask& m) {
    if (!std::isfinite(m.conf_min) || m.conf_min < 0.0)
        return "conf_min must be a finite number of sigma >= 0";
    if (!std::isfinite(m.max_frac) || m.max_frac < 0.0 || m.max_frac > 1.0)
        return "mask_max_frac must be in [0, 1]";
    return "";
}

/// One record's masking, as nav_mask_decide finds it.
struct NavMaskResult {
    bool wipe = false;     ///< the record takes its symbols: masked ones 0, the others theirs
    int n_masked = 0;      ///< symbols of the span masked
    int n_masked_live = 0; ///< of them, those that cover a hop of the record
    int masked_hops = 0;   ///< hops the masked symbols cover
    int hops = 0;          ///< hops of the record
};

/**
 * @brief Mask the @p n_span symbols of a record's span under @p pol, and decide its wipe.
 *
 * Symbol k (the k-th from the record's first) covers @p hops[k] hops of the record
 * (nav_symbol_hops); @p held[k] says the ring holds it, at confidence code @p conf[k]
 * (nav_conf_code). It is masked, @p masked[k] = 1, if it is not held or its code is under
 * pol.conf_min * 16. The record is wiped if no symbol is masked, or, with pol.max_frac > 0, if
 * the masked symbols cover at most pol.max_frac of its hops and not all of them.
 */
inline NavMaskResult nav_mask_decide(int n_span, const int* hops, const uint8_t* held,
                                     const uint8_t* conf, const NavMask& pol, uint8_t* masked) {
    NavMaskResult r;
    const double floor_code = pol.conf_min * 16.0;
    for (int k = 0; k < n_span; ++k) {
        masked[k] = (!held[k] || (double)conf[k] < floor_code) ? 1 : 0;
        r.hops += hops[k];
        if (masked[k]) {
            ++r.n_masked;
            r.masked_hops += hops[k];
            r.n_masked_live += hops[k] > 0 ? 1 : 0;
        }
    }
    r.wipe = r.n_masked == 0
             || (pol.max_frac > 0.0 && r.masked_hops < r.hops
                 && (double)r.masked_hops <= pol.max_frac * (double)r.hops);
    return r;
}

/// A wiped record's sign table: entry k symbol k's sign @p value[k], or 0 where @p masked[k],
/// for k < @p n_span, and the @p n_tab - n_span entries after them repeating entry n_span - 1.
inline void nav_mask_signs(int n_span, const int8_t* value, const uint8_t* masked, int n_tab,
                           int8_t* nav) {
    for (int k = 0; k < n_tab; ++k) {
        const int j = std::min(k, n_span - 1);
        nav[k] = masked[j] ? (int8_t)0 : value[j];
    }
}

/// A wiped code shift keyed record's table: entry k 1 with symbol k's shift @p value[k] in
/// combined chips (@p comb_mult per chip) in @p csk[k], or 0 with shift 0 where @p masked[k],
/// repeated past @p n_span as nav_mask_signs does.
inline void nav_mask_csk(int n_span, const uint8_t* value, const uint8_t* masked, int comb_mult,
                         int n_tab, int8_t* nav, int16_t* csk) {
    for (int k = 0; k < n_tab; ++k) {
        const int j = std::min(k, n_span - 1);
        nav[k] = masked[j] ? (int8_t)0 : (int8_t)1;
        csk[k] = masked[j] ? (int16_t)0 : (int16_t)(comb_mult * value[j]);
    }
}

} // namespace gnss

#endif // GNSS_NAV_MASK_HPP
