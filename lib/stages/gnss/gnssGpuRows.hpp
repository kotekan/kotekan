/**
 * @file
 * @brief The gnss_rows list of a GPU half: each chain's place in the half's shared tiles and
 *        control-block arrays.
 */

#ifndef GNSS_GPU_ROWS_HPP
#define GNSS_GPU_ROWS_HPP

#include "Config.hpp"         // for Config
#include "gnssCombPlan.hpp"   // for plan_chain_comb
#include "gnssGpuChain.hpp"   // for ctl_bytes
#include "kotekanLogging.hpp" // for FATAL_ERROR_NON_OO

#include "json.hpp" // for json

#include <algorithm> // for find_first_of
#include <cstddef>   // for size_t
#include <cstdint>   // for int32_t, int64_t
#include <set>       // for set
#include <string>    // for string
#include <vector>    // for vector

namespace gnss_gpu {

/// The row tag cudaGnssInject writes into FrameHdr::_pad1 of its block in a GPU half's shared
/// control array: a magic, then the row's chain id, its index in gnss_rows and its fg_offset,
/// 16 bits each. A reader compares it with its own row before it reads the block.
constexpr int64_t ROW_TAG_MAGIC = 0x5257;
constexpr int64_t row_tag(int chain_id, int row, int fg_offset) {
    return (ROW_TAG_MAGIC << 48) | ((int64_t)(chain_id & 0xFFFF) << 32)
           | ((int64_t)(row & 0xFFFF) << 16) | (int64_t)(fg_offset & 0xFFFF);
}

/**
 * One row of a GPU half: a chain's channels and lanes, and where its tiles and control block sit
 * in the half's arrays. The tiles are [Tc][Fg_total][Tile][16][16][2] int32, a row's channels at
 * [fg_offset, fg_offset + channels); its control block is ctl_bytes at ctl_offset. A row given
 * by its band (an entry with @c max_chan) holds max_chan places on the channel axis and in its
 * control block whatever its comb carries, and learns its channels from the frames (plan_row).
 */
struct GpuRow {
    std::string name; ///< the chain's stage prefix, e.g. gnss0_gps_l5
    std::string chain;
    int chain_id = 0;
    int row = 0;                    ///< position in gnss_rows
    std::vector<int32_t> channels;  ///< local channels, in the chain's order
    bool band = false;              ///< given by its band: channels come from plan_row
    std::vector<int> band_freq_ids; ///< the band, as coarse_freq names it
    int max_chan = 0;               ///< places on the channel axis
    int lane_base = 0, lanes = 0;   ///< synth lanes [lane_base, lane_base + lanes)
    int fg_offset = 0;              ///< first channel's position on the tiles' channel axis
    size_t ctl_offset = 0, ctl_bytes = 0;
    int n_prn = 0;

    int64_t tag() const {
        return row_tag(chain_id, row, fg_offset);
    }
};

/// A row from its gnss_rows entry; every key but @c max_chan is required. With @c max_chan the
/// row is given by its band: @c channels lists the band's freq_ids, as the frames' coarse_freq
/// names them, on every comb, and the row holds max_chan places. Without it @c channels lists
/// the local channels.
inline GpuRow gpu_row(const nlohmann::json& j) {
    GpuRow r;
    r.name = j.at("name").get<std::string>();
    r.chain = j.at("chain").get<std::string>();
    r.chain_id = j.at("chain_id").get<int>();
    r.row = j.at("row").get<int>();
    r.band = j.contains("max_chan");
    if (r.band) {
        r.band_freq_ids = j.at("channels").get<std::vector<int>>();
        r.max_chan = j.at("max_chan").get<int>();
    } else {
        r.channels = j.at("channels").get<std::vector<int32_t>>();
        r.max_chan = (int)r.channels.size();
    }
    r.lane_base = j.at("lane_base").get<int>();
    r.lanes = j.at("lanes").get<int>();
    r.fg_offset = j.at("fg_offset").get<int>();
    r.ctl_offset = j.at("ctl_offset").get<size_t>();
    r.ctl_bytes = j.at("ctl_bytes").get<size_t>();
    r.n_prn = j.at("n_prn").get<int>();
    return r;
}

/// True when rows @p a and @p b write a common synth lane on a common channel; for rows given
/// by their bands, on a channel common to both bands.
inline bool rows_overlap(const GpuRow& a, const GpuRow& b) {
    if (a.lane_base >= b.lane_base + b.lanes || b.lane_base >= a.lane_base + a.lanes)
        return false;
    if (a.band)
        return std::find_first_of(a.band_freq_ids.begin(), a.band_freq_ids.end(),
                                  b.band_freq_ids.begin(), b.band_freq_ids.end())
               != a.band_freq_ids.end();
    return std::find_first_of(a.channels.begin(), a.channels.end(), b.channels.begin(),
                              b.channels.end())
           != a.channels.end();
}

/// Sets the channels of a row given by its band to those the frames' @p coarse_freq carries, in
/// ascending freq_id (gnss::plan_chain_comb): place k on the channel axis is the comb's k-th
/// channel of the band, and places [channels, max_chan) are padding; a comb without the band
/// leaves the row idle. Returns the plan. FATAL if the comb carries more than max_chan of the
/// band or names a freq_id twice.
inline gnss::ChainComb plan_row(GpuRow& r, const std::vector<int>& coarse_freq) {
    std::string err;
    const gnss::ChainComb c = gnss::plan_chain_comb(r.band_freq_ids, coarse_freq, err, r.max_chan);
    if (!err.empty())
        FATAL_ERROR_NON_OO("gnss_rows {:s}: {:s}", r.name, err);
    r.channels.assign(c.local.begin(), c.local.end());
    return c;
}

/**
 * The gnss_rows list at @p path. FATAL unless the rows are the arrays' concatenation in list
 * order: row i has row i, its fg_offset and ctl_offset follow the rows before it, its ctl_bytes
 * is that of its n_prn and max_chan, names, chain ids and tag fields are unique and fit the
 * tag, and no two rows write the same synth lanes on a shared channel. The rows are given all
 * by their bands or all by their channels.
 */
inline std::vector<GpuRow> gpu_rows(kotekan::Config& config, const std::string& path) {
    const std::vector<nlohmann::json> list =
        config.get<std::vector<nlohmann::json>>(path, "gnss_rows");
    if (list.empty())
        FATAL_ERROR_NON_OO("{:s}: gnss_rows is empty", path);
    std::vector<GpuRow> rows;
    std::set<std::string> names;
    std::set<int> ids;
    int fg = 0;
    size_t ctl = 0;
    for (const nlohmann::json& j : list) {
        const GpuRow r = gpu_row(j);
        const int n_chan = r.max_chan;
        if (!rows.empty() && rows[0].band != r.band)
            FATAL_ERROR_NON_OO("{:s}: gnss_rows {:s} and {:s}: one is given by its band and the "
                               "other by its channels",
                               path, rows[0].name, r.name);
        if (r.row != (int)rows.size() || r.fg_offset != fg || r.ctl_offset != ctl)
            FATAL_ERROR_NON_OO("{:s}: gnss_rows entry {:d} ({:s}) has row {:d}, fg_offset {:d} and "
                               "ctl_offset {:d}; the rows before it put it at row {:d}, fg_offset "
                               "{:d} and ctl_offset {:d}",
                               path, rows.size(), r.name, r.row, r.fg_offset, r.ctl_offset,
                               rows.size(), fg, ctl);
        if (n_chan < 1 || r.n_prn < 1 || r.ctl_bytes != ctl_bytes(r.n_prn, n_chan))
            FATAL_ERROR_NON_OO("{:s}: gnss_rows {:s}: ctl_bytes {:d} for {:d} PRN x {:d} channels, "
                               "need {:d}",
                               path, r.name, r.ctl_bytes, r.n_prn, n_chan,
                               ctl_bytes(r.n_prn, n_chan));
        if (!names.insert(r.name).second || !ids.insert(r.chain_id).second)
            FATAL_ERROR_NON_OO("{:s}: gnss_rows {:s}: its name or chain_id {:d} is not unique",
                               path, r.name, r.chain_id);
        if (r.chain_id < 0 || r.chain_id > 0xFFFF || fg + n_chan > 0xFFFF)
            FATAL_ERROR_NON_OO("{:s}: gnss_rows {:s}: chain_id {:d} or fg_offset {:d} does not fit "
                               "the row tag's 16 bits",
                               path, r.name, r.chain_id, r.fg_offset);
        for (const GpuRow& q : rows)
            if (rows_overlap(q, r))
                FATAL_ERROR_NON_OO("{:s}: gnss_rows {:s} and {:s} share a channel and write "
                                   "overlapping lanes [{:d}, {:d}) and [{:d}, {:d})",
                                   path, q.name, r.name, q.lane_base, q.lane_base + q.lanes,
                                   r.lane_base, r.lane_base + r.lanes);
        fg += n_chan;
        ctl += r.ctl_bytes;
        rows.push_back(r);
    }
    return rows;
}

} // namespace gnss_gpu

#endif // GNSS_GPU_ROWS_HPP
