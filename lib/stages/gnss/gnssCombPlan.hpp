/**
 * @file
 * @brief Which of a chain's channels a GPU's frames carry, learned from the frames.
 *  - gnss::comb_max_chan
 *  - gnss::ChainComb
 *  - gnss::plan_chain_comb
 *  - gnss::plan_real_comb
 *  - gnss::CombWatch
 *
 * A node's GPU sees one comb of the F-engine's channels (freq_id mod @c n_comb, 16 on CHORD).
 * The configs name each chain's whole band (@c band_freq_ids), the same on every node; a stage
 * sizes for comb_max_chan() and, from the first frame's chord metadata (coarse_freq, one entry
 * per local channel), keeps the channels its comb carries. A chain whose band misses the comb
 * has none and does nothing.
 */

#ifndef GNSS_COMB_PLAN_HPP
#define GNSS_COMB_PLAN_HPP

#include "fmt.hpp"  // for format
#include "json.hpp" // for json

#include <algorithm> // for max, sort, unique, find
#include <cstddef>   // for size_t
#include <cstdint>   // for int64_t
#include <map>       // for map
#include <string>    // for string
#include <vector>    // for vector

namespace gnss {

/// The most channels of @p band any one comb carries: what a stage allocates for.
inline int comb_max_chan(const std::vector<int>& band, int n_comb = 16) {
    std::map<int, int> per;
    std::vector<int> b(band);
    std::sort(b.begin(), b.end());
    b.erase(std::unique(b.begin(), b.end()), b.end());
    int m = 0;
    for (int f : b)
        m = std::max(m, ++per[((f % n_comb) + n_comb) % n_comb]);
    return m;
}

/// A chain's channels on this GPU: @c freq_ids ascending, and @c local, the index of each in
/// the frame's coarse_freq (its local channel).
struct ChainComb {
    std::vector<int> freq_ids;
    std::vector<int> local;
    int max_chan = 0;
    int n() const {
        return (int)freq_ids.size();
    }
    bool empty() const {
        return freq_ids.empty();
    }
};

/// The channels of @p band in @p coarse_freq. Unnamed entries (negative) never match. Fails,
/// with the reason in @p err, if the comb carries more of the band than @p max_chan (0: the
/// band's comb_max_chan), which would overrun the stage's allocation.
inline ChainComb plan_chain_comb(const std::vector<int>& band, const std::vector<int>& coarse_freq,
                                 std::string& err, int max_chan = 0, int n_comb = 16) {
    ChainComb c;
    err.clear();
    c.max_chan = max_chan > 0 ? max_chan : comb_max_chan(band, n_comb);
    std::vector<int> b(band);
    std::sort(b.begin(), b.end());
    b.erase(std::unique(b.begin(), b.end()), b.end());
    std::vector<std::pair<int, int>> hit; // (freq_id, local)
    for (size_t i = 0; i < coarse_freq.size(); ++i) {
        const int f = coarse_freq[i];
        if (f >= 0 && std::binary_search(b.begin(), b.end(), f))
            hit.emplace_back(f, (int)i);
    }
    std::sort(hit.begin(), hit.end());
    for (size_t i = 1; i < hit.size(); ++i)
        if (hit[i].first == hit[i - 1].first) {
            err = fmt::format("freq_id {:d} is local channel {:d} and {:d}", hit[i].first,
                              hit[i - 1].second, hit[i].second);
            return ChainComb();
        }
    if ((int)hit.size() > c.max_chan) {
        err = fmt::format("the comb carries {:d} of the band's channels, more than max_chan {:d}",
                          (int)hit.size(), c.max_chan);
        return ChainComb();
    }
    for (const auto& h : hit) {
        c.freq_ids.push_back(h.first);
        c.local.push_back(h.second);
    }
    return c;
}

/// plan_chain_comb for a real input sampled at @p fft_len: a band id above fft_len / 2 (second
/// Nyquist zone) is carried by frame channel fft_len - id. The comb names the band's ids, in the
/// order of their frame channels.
inline ChainComb plan_real_comb(const std::vector<int>& band, const std::vector<int>& coarse_freq,
                                std::string& err, int max_chan, int64_t fft_len, int n_comb = 16) {
    std::vector<int> frame_ids;
    for (int f : band)
        frame_ids.push_back(f > fft_len / 2 ? (int)(fft_len - f) : f);
    ChainComb c = plan_chain_comb(frame_ids, coarse_freq, err, max_chan, n_comb);
    for (int& f : c.freq_ids)
        if (std::find(band.begin(), band.end(), f) == band.end())
            f = (int)(fft_len - f);
    return c;
}

inline nlohmann::json to_json(const ChainComb& c) {
    return {{"freq_ids", c.freq_ids},
            {"local_channels", c.local},
            {"n", c.n()},
            {"max_chan", c.max_chan}};
}

/// The coarse_freq a stage planned from, and whether a later frame's differs (a rewire).
/// A stage does not re-plan: on a change it calls FATAL_ERROR(change_message(...)), and the
/// restarted kotekan plans from the new comb.
class CombWatch {
public:
    bool planned() const {
        return _planned;
    }
    /// Records @p coarse_freq as the comb planned for.
    void plan(const std::vector<int>& coarse_freq) {
        _cf = coarse_freq;
        _planned = true;
    }
    const std::vector<int>& coarse_freq() const {
        return _cf;
    }
    /// True if @p coarse_freq is not the one planned for. Call only once planned.
    bool changed(const std::vector<int>& coarse_freq) const {
        return coarse_freq != _cf;
    }
    /// The combs (freq_id mod @p n_comb) the local channels carry, ascending; -1 for unnamed ones.
    static std::vector<int> combs(const std::vector<int>& coarse_freq, int n_comb = 16) {
        std::vector<int> r;
        for (int f : coarse_freq)
            r.push_back(f < 0 ? -1 : f % n_comb);
        std::sort(r.begin(), r.end());
        r.erase(std::unique(r.begin(), r.end()), r.end());
        return r;
    }
    /// The FATAL_ERROR message for a rewire, naming the stage and both combs.
    std::string change_message(const std::string& stage,
                               const std::vector<int>& coarse_freq) const {
        return fmt::format("{:s}: the frames' channels changed (comb {} -> {}): this stage does "
                           "not re-plan; kotekan restarts on the new comb",
                           stage, list(combs(_cf)), list(combs(coarse_freq)));
    }

private:
    static std::string list(const std::vector<int>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i)
            s += (i ? ", " : "") + std::to_string(v[i]);
        return s + "]";
    }

    std::vector<int> _cf;
    bool _planned = false;
};

/// The reply to a stage's GET <unique_name>/comb: the combs its frames carry ("residue",
/// empty until planned) and each of its chains' channels on them; only @p chain's when it is
/// not empty (the request's ?chain= query).
inline nlohmann::json comb_reply(const CombWatch& w, const std::map<std::string, ChainComb>& chains,
                                 const std::string& chain = "") {
    nlohmann::json j = {
        {"planned", w.planned()},
        {"residue", w.planned() ? CombWatch::combs(w.coarse_freq()) : std::vector<int>()},
        {"chains", nlohmann::json::object()}};
    for (const auto& c : chains)
        if (chain.empty() || c.first == chain)
            j["chains"][c.first] = to_json(c.second);
    return j;
}

} // namespace gnss

#endif // GNSS_COMB_PLAN_HPP
