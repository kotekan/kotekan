#define BOOST_TEST_MODULE "test_gnss_tile_selection"

// cudaCorrelatorDual's per-chain tile-selection lists against the list one gather over a per-half
// row table would use: rows in gnss_gathers order, fg_offset the running sum of their channel
// counts, each row's list placed at fg_offset * tiles_per_chan of a [Fg_total][Tile] list. The
// gather kernel writes out[t][k] for selection entry k (cudaGnssN2Gather.cu), so with Tc outermost
// a row's slice of the list is its slice of every sub-integration. Every row's slice must equal
// the list its own gather builds today, every entry must belong to a row, and a table with one
// row's fg_offset off by one channel or its lane_base off by one tile (16 lanes) must fail.
//
// The per-chain gathers are read through Config with cudaCorrelatorDual's keys and defaults.
// GNSS_ROWS_CONFIG=<json> (scripts/gnss/gpu_rows_equiv.py extract) takes them from a node
// config's gnss<g>_n2dual block; without it that case is skipped.

#include "Config.hpp"            // for Config
#include "gnssCombPlan.hpp"      // for plan_chain_comb
#include "gnssGpuChain.hpp"      // for ctl_bytes
#include "gnssGpuRows.hpp"       // for GpuRow, gpu_rows, plan_row
#include "gnssTileSelection.hpp" // for build_tile_selection, build_rows_selection

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

/// int2's layout without the CUDA headers.
struct Sel {
    std::int32_t x, y;
};

bool operator==(const Sel& a, const Sel& b) {
    return a.x == b.x && a.y == b.y;
}

/// One gather (today) or one row (the table): its channels, lanes and blocks.
struct Row {
    std::string name;
    std::vector<std::int32_t> chans;
    int lane_base = 0, lanes = 0;
    bool aa = false, bb = false;
    int fg_offset = 0;
};

/// The correlator geometry the lists depend on.
struct Geometry {
    std::vector<std::int32_t> comb;
    int num_elements = 0;
    std::vector<int> live_cols;
};

std::vector<Sel> selection(const Geometry& g, const Row& r) {
    return build_tile_selection<Sel>(g.comb, r.chans, g.num_elements, g.live_cols, r.lane_base,
                                     r.lanes, r.aa, r.bb);
}

/// The cudaCorrelatorDual command in @p cfg and its path ("/<half>_n2dual/commands/<i>").
std::string correlator_path(const json& cfg) {
    for (const auto& [key, block] : cfg.items()) {
        if (!block.is_object() || !block.contains("commands"))
            continue;
        const json& cmds = block.at("commands");
        for (size_t i = 0; i < cmds.size(); ++i)
            if (cmds[i].value("name", "") == "cudaCorrelatorDual")
                return "/" + key + "/commands/" + std::to_string(i);
    }
    throw std::runtime_error("no cudaCorrelatorDual command in the config");
}

/// Today's gathers, read as the cudaCorrelatorDual constructor reads them, with fg_offset the
/// running sum of the channel counts in gnss_gathers order.
std::vector<Row> gathers(const kotekan::Config& config, const std::string& path, Geometry& g) {
    g.comb = config.get<std::vector<std::int32_t>>(path, "gnss_local_channels");
    g.num_elements = config.get<int>(path, "num_elements");
    g.live_cols = config.get<std::vector<int>>(path, "live_element_tiles");
    const int num_synth = config.get_default<int>(path, "num_synth", 128);
    std::vector<Row> rows;
    int fg = 0;
    for (const std::string& name : config.get<std::vector<std::string>>(path, "gnss_gathers")) {
        const std::string pre = "gather_" + name + "_";
        Row r;
        r.name = name;
        r.chans = config.get_default<std::vector<std::int32_t>>(path, pre + "channels", g.comb);
        r.lane_base = config.get_default<int>(path, pre + "lane_base", 0);
        r.lanes = config.get_default<int>(path, pre + "lanes", num_synth);
        r.aa = config.get_default<bool>(path, pre + "aa", false);
        r.bb = config.get_default<bool>(path, pre + "bb", false);
        r.fg_offset = fg;
        fg += (int)r.chans.size();
        rows.push_back(r);
    }
    return rows;
}

/// The failures of a row table against today's per-chain lists (empty: it matches). The table's
/// rows are scattered in order into a [Fg_total][Tile] list, Fg_total the sum of their channel
/// counts and Tile today's uniform tiles per channel, as one gather would write them.
std::vector<std::string> compare(const Geometry& g, const std::vector<Row>& today,
                                 const std::vector<Row>& table) {
    std::vector<std::string> fail;
    if (table.size() != today.size())
        return {"the table has " + std::to_string(table.size()) + " rows, today "
                + std::to_string(today.size()) + " gathers"};
    std::vector<std::vector<Sel>> want;
    int tiles = -1, fg_total = 0;
    for (const Row& r : today) {
        want.push_back(selection(g, r));
        const int t = (int)(want.back().size() / r.chans.size());
        if (tiles >= 0 && t != tiles)
            return {"gather " + r.name + " has " + std::to_string(t)
                    + " tiles per channel, not the uniform " + std::to_string(tiles)};
        tiles = t;
        fg_total += (int)r.chans.size();
    }
    const Sel unset{-1, -1};
    std::vector<Sel> all((size_t)fg_total * tiles, unset);
    for (const Row& r : table) {
        const std::vector<Sel> sel = selection(g, r);
        const long lo = (long)r.fg_offset * tiles;
        if (lo < 0 || lo + (long)sel.size() > (long)all.size()) {
            fail.push_back("row " + r.name + ": Fg [" + std::to_string(r.fg_offset) + ", "
                           + std::to_string(r.fg_offset + (int)r.chans.size()) + ") is outside [0, "
                           + std::to_string(fg_total) + ")");
            continue;
        }
        for (size_t k = 0; k < sel.size(); ++k)
            all[(size_t)lo + k] = sel[k];
    }
    for (size_t i = 0; i < table.size(); ++i) {
        const Row& r = table[i];
        const long lo = (long)r.fg_offset * tiles;
        if (lo < 0 || lo + (long)want[i].size() > (long)all.size())
            continue;
        for (size_t k = 0; k < want[i].size(); ++k)
            if (!(all[(size_t)lo + k] == want[i][k])) {
                fail.push_back("row " + r.name + ": tile " + std::to_string(k)
                               + " of its slice is (" + std::to_string(all[(size_t)lo + k].x) + ", "
                               + std::to_string(all[(size_t)lo + k].y) + "), gather "
                               + today[i].name + " has (" + std::to_string(want[i][k].x) + ", "
                               + std::to_string(want[i][k].y) + ")");
                break;
            }
    }
    for (size_t k = 0; k < all.size(); ++k)
        if (all[k] == unset) {
            fail.push_back("entry " + std::to_string(k) + " (Fg " + std::to_string(k / tiles)
                           + ") belongs to no row");
            break;
        }
    return fail;
}

boost::test_tools::assertion_result rows_config_set(boost::unit_test::test_unit_id) {
    boost::test_tools::assertion_result r(std::getenv("GNSS_ROWS_CONFIG") != nullptr);
    r.message() << "GNSS_ROWS_CONFIG not set";
    return r;
}

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& x : v)
        s += (s.empty() ? "" : "; ") + x;
    return s;
}

/// The table matches; shifting one row's fg_offset by one channel or its lane_base by one tile
/// fails.
void check_rows(const json& cfg) {
    kotekan::Config config;
    config.update_config(cfg);
    Geometry g;
    const std::vector<Row> today = gathers(config, correlator_path(cfg), g);
    BOOST_REQUIRE(!today.empty());

    const std::vector<std::string> ok = compare(g, today, today);
    BOOST_CHECK_MESSAGE(ok.empty(), join(ok));
    const Row& last = today.back();
    const size_t n_tiles = selection(g, today.front()).size() / today.front().chans.size();
    BOOST_TEST_MESSAGE(today.size() << " rows, Fg_total " << last.fg_offset + last.chans.size()
                                    << ", " << n_tiles << " tiles per channel");

    for (size_t i = 0; i < today.size(); ++i)
        for (const char* field : {"fg_offset", "lane_base"})
            for (int step : {1, -1}) {
                std::vector<Row> table = today;
                if (std::string(field) == "fg_offset")
                    table[i].fg_offset += step;
                else
                    table[i].lane_base += 16 * step;
                const std::vector<std::string> f = compare(g, today, table);
                const std::string what = "row " + today[i].name + " " + field + " "
                                         + (step > 0 ? "+" : "-")
                                         + (std::string(field) == "fg_offset" ? "1" : "16");
                BOOST_CHECK_MESSAGE(!f.empty(), what << " passed the comparison");
                if (i == 1)
                    BOOST_TEST_MESSAGE(what << ": " << join(f));
            }
}

} // namespace

// Three gathers in the shape of a node's: two chains on the same channels at lanes 0 and 64, and
// one on other channels reusing lanes 0-63.
BOOST_AUTO_TEST_CASE(builtin_rows) {
    const json cfg = json::parse(R"({
        "num_elements": 128,
        "gnss0_n2dual": {"commands": [
            {"name": "cudaGnssInject"},
            {"name": "cudaCorrelatorDual",
             "num_synth": 384,
             "num_live_elements": 128,
             "live_element_tiles": [0, 1, 2, 3, 4, 5, 6, 7],
             "gnss_local_channels": [10, 11, 12, 13, 20, 21],
             "gnss_gathers": ["a", "b", "c"],
             "gather_a_channels": [10, 11, 12, 13], "gather_a_lane_base": 0, "gather_a_lanes": 64,
             "gather_b_channels": [10, 11, 12, 13], "gather_b_lane_base": 64, "gather_b_lanes": 64,
             "gather_c_channels": [20, 21], "gather_c_lane_base": 0, "gather_c_lanes": 64}]}})");
    check_rows(cfg);
}

BOOST_AUTO_TEST_CASE(production_rows, *boost::unit_test::precondition(rows_config_set)) {
    const char* path = std::getenv("GNSS_ROWS_CONFIG");
    std::ifstream in(path);
    BOOST_REQUIRE_MESSAGE(in, "cannot read " << path);
    check_rows(json::parse(in));
}

namespace {

/// Every 16th freq_id from @p lo on comb @p r, @p n local channels, the first two swapped so that
/// local order is not freq_id order.
std::vector<int> comb_cf(int r, int lo, int n) {
    std::vector<int> cf;
    for (int f = lo; (int)cf.size() < n; ++f)
        if (f % 16 == r)
            cf.push_back(f);
    std::swap(cf[0], cf[1]);
    return cf;
}

/// A half's rows given by their bands (channels are freq_ids, with max_chan): two chains on band
/// [100, 140) (3 channels on any comb) at lanes 0 and 64, and one on freq_id 205 alone (comb 13),
/// which every other comb leaves idle.
json band_rows() {
    std::vector<int> wide;
    for (int f = 100; f < 140; ++f)
        wide.push_back(f);
    json rows = json::array();
    int fg = 0;
    size_t ctl = 0;
    const std::vector<std::vector<int>> bands{wide, wide, {205}};
    const int lane_base[] = {0, 64, 0};
    for (int i = 0; i < 3; ++i) {
        const int max_chan = gnss::comb_max_chan(bands[i]);
        const size_t bytes = gnss_gpu::ctl_bytes(4, max_chan);
        rows.push_back({{"name", "gnss0_c" + std::to_string(i)},
                        {"chain", "c" + std::to_string(i)},
                        {"chain_id", i + 1},
                        {"row", i},
                        {"channels", bands[i]},
                        {"max_chan", max_chan},
                        {"lane_base", lane_base[i]},
                        {"lanes", 64},
                        {"fg_offset", fg},
                        {"ctl_offset", ctl},
                        {"ctl_bytes", bytes},
                        {"n_prn", 4}});
        fg += max_chan;
        ctl += bytes;
    }
    return rows;
}

/// The rows planned on @p cf, and their gather: every present channel's tiles at its row's
/// places, the rest of the [Fg_total][Tile] slice untouched. Returns the places written.
std::vector<int> check_band_plan(const std::vector<int>& cf, std::vector<int> n_want) {
    kotekan::Config config;
    config.update_config({{"gnss0_n2dual", {{"gnss_rows", band_rows()}}}});
    std::vector<gnss_gpu::GpuRow> rows = gnss_gpu::gpu_rows(config, "/gnss0_n2dual");
    std::vector<int> all_bands;
    for (const gnss_gpu::GpuRow& r : rows) {
        BOOST_CHECK(r.channels.empty());
        all_bands.insert(all_bands.end(), r.band_freq_ids.begin(), r.band_freq_ids.end());
    }
    BOOST_CHECK_EQUAL(rows[0].max_chan, 3);
    BOOST_CHECK_EQUAL(rows[2].max_chan, 1);
    std::string err;
    const gnss::ChainComb c = gnss::plan_chain_comb(all_bands, cf, err, 4);
    BOOST_REQUIRE(err.empty());
    const std::vector<std::int32_t> comb(c.local.begin(), c.local.end());
    for (size_t i = 0; i < rows.size(); ++i) {
        gnss_gpu::plan_row(rows[i], cf);
        BOOST_CHECK_EQUAL((int)rows[i].channels.size(), n_want[i]);
        for (size_t k = 1; k < rows[i].channels.size(); ++k)
            BOOST_CHECK_LT(cf[rows[i].channels[k - 1]], cf[rows[i].channels[k]]);
    }
    const std::vector<int> live_cols{0, 1, 2, 3, 4, 5, 6, 7};
    const int tiles = 8 * 64 / 16;
    std::vector<std::int32_t> out;
    const std::vector<Sel> sel = build_rows_selection<Sel>(comb, rows, 128, live_cols, out);
    BOOST_REQUIRE_EQUAL(sel.size(), out.size());
    // Each row's tiles are those of its own gather, at its first places.
    size_t k = 0;
    for (const gnss_gpu::GpuRow& r : rows) {
        const std::vector<Sel> own = build_tile_selection<Sel>(comb, r.channels, 128, live_cols,
                                                               r.lane_base, r.lanes, false, false);
        for (size_t j = 0; j < own.size(); ++j, ++k) {
            BOOST_CHECK(sel[k] == own[j]);
            BOOST_CHECK_EQUAL(out[k], r.fg_offset * tiles + (int)j);
        }
    }
    return std::vector<int>(out.begin(), out.end());
}

} // namespace

// Comb 4 carries three of the wide band's channels and not freq_id 205: the third row gathers
// nothing and its place stays unwritten.
BOOST_AUTO_TEST_CASE(band_rows_on_a_comb) {
    const std::vector<int> out = check_band_plan(comb_cf(4, 0, 32), {3, 3, 0});
    BOOST_CHECK_EQUAL(out.size(), 6u * 32);
    for (int o : out)
        BOOST_CHECK_LT(o, 6 * 32);
}

// Comb 13 carries two of the wide band's channels and freq_id 205: the wide rows leave their
// third place unwritten.
BOOST_AUTO_TEST_CASE(band_rows_on_another_comb) {
    const std::vector<int> out = check_band_plan(comb_cf(13, 0, 32), {2, 2, 1});
    BOOST_CHECK_EQUAL(out.size(), 5u * 32);
    for (int o : out)
        BOOST_CHECK(!(o >= 2 * 32 && o < 3 * 32) && !(o >= 5 * 32 && o < 6 * 32));
}

// Rows given by their channels fill every place in order, as one gather over the rows did.
BOOST_AUTO_TEST_CASE(channel_rows_fill_in_order) {
    gnss_gpu::GpuRow a, b;
    a.channels = {10, 11, 12};
    a.lanes = b.lanes = 64;
    b.channels = {20};
    b.lane_base = 64;
    b.fg_offset = 3;
    std::vector<std::int32_t> out;
    const std::vector<Sel> sel = build_rows_selection<Sel>(
        {10, 11, 12, 20}, std::vector<gnss_gpu::GpuRow>{a, b}, 128, {0, 4}, out);
    BOOST_REQUIRE_EQUAL(out.size(), 4u * 8);
    for (size_t k = 0; k < out.size(); ++k)
        BOOST_CHECK_EQUAL(out[k], (int)k);
    BOOST_CHECK_EQUAL(sel.size(), out.size());
}
