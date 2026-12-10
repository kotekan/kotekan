#ifndef GNSS_LANE_SAT_HPP
#define GNSS_LANE_SAT_HPP

#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

/**
 * @file
 * @brief Which satellite a projection lane belongs to, and the one-lane-per-satellite rule.
 *
 * A lane's owner names its chain and PRN: "/gnss0_gps_l2pw_n2assemble/lane/3" (this node's
 * record assembler), "cx44//gnss1_gps_l2c_n2assemble/lane/14" (relayed from another node),
 * "plan/gps_l2c/lane/1" (the fleet lane plan). The satellite is the constellation (the chain's
 * prefix: gps, gal, bds, glo, qzss, sbas, gw, cs) and the PRN; QZSS L6E numbers its satellites
 * ten above L6D's, and is brought back to them, as the broker keys them.
 */
namespace gnss {

/// (constellation, PRN) of a lane owner, or ("", -1) when the owner names none.
inline std::pair<std::string, int> lane_sat(const std::string& owner) {
    const size_t k = owner.rfind("/lane/");
    if (k == std::string::npos || k + 6 >= owner.size())
        return {"", -1};
    char* end = nullptr;
    const long prn = std::strtol(owner.c_str() + k + 6, &end, 10);
    if (end == owner.c_str() + k + 6 || *end != '\0')
        return {"", -1};
    std::string comp = owner.substr(0, k);
    const size_t s = comp.rfind('/');
    if (s != std::string::npos)
        comp = comp.substr(s + 1);
    if (comp.rfind("gnss", 0) == 0) {
        const size_t u = comp.find('_');
        if (u != std::string::npos)
            comp = comp.substr(u + 1);
    }
    const std::string suf = "_n2assemble";
    if (comp.size() > suf.size() && comp.compare(comp.size() - suf.size(), suf.size(), suf) == 0)
        comp.erase(comp.size() - suf.size());
    const size_t u = comp.find('_');
    if (u == std::string::npos || u == 0)
        return {"", -1};
    return {comp.substr(0, u), comp == "qzss_l6e" ? (int)prn - 10 : (int)prn};
}

/// One candidate lane, as the rule reads it.
struct LaneSatCand {
    std::string owner;
    double coh = 0.0;
    bool native =
        false; ///< measured on this node, in this channel (not carried, relayed or planned)
};

/**
 * The one-lane-per-satellite rule: for each satellite whose most coherent native lane reaches
 * @p coh_min, that lane is kept and every other lane of the satellite (its other native lanes,
 * e.g. L2C beside L2 P(Y) on one channel, and every carried, relayed or planned lane) is marked
 * in the result. A satellite without such a native lane keeps all its lanes, and a lane whose
 * owner names no satellite is never marked. Returns one flag per candidate, 1 = drop.
 */
inline std::vector<char> one_lane_per_sat(const std::vector<LaneSatCand>& c, double coh_min) {
    std::vector<char> drop(c.size(), 0);
    std::map<std::pair<std::string, int>, std::vector<size_t>> by;
    for (size_t i = 0; i < c.size(); ++i) {
        const auto s = lane_sat(c[i].owner);
        if (s.second >= 0)
            by[s].push_back(i);
    }
    for (const auto& kv : by) {
        size_t best = c.size();
        for (size_t i : kv.second)
            if (c[i].native && c[i].coh >= coh_min && (best == c.size() || c[i].coh > c[best].coh))
                best = i;
        if (best == c.size())
            continue;
        for (size_t i : kv.second)
            if (i != best)
                drop[i] = 1;
    }
    return drop;
}

} // namespace gnss

#endif
