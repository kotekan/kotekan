#define BOOST_TEST_MODULE "test_gnss_nav_mask"

#include "gnssNavMask.hpp"       // for nav_mask_decide, nav_symbol_edges, nav_symbol_hops
#include "gnssNavSymbolPost.hpp" // for parse_nav_symbols, parse_nav_mask

#include "json.hpp" // for json

#include <algorithm> // for min
#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for floor, nan
#include <cstdint> // for int8_t, int16_t, uint8_t
#include <string>  // for string
#include <vector>  // for vector

using gnss::NavMask;
using gnss::NavMaskResult;
using nlohmann::json;

namespace {

// The symbol of hop m from the record's first, counted directly from the hop's code phase.
int symbol_of_hop(double C0, double P, double adv, int m) {
    return (int)(std::floor((C0 + m * adv) / P) - std::floor(C0 / P));
}

// The edges' symbol of hop m, as the waveform kernel finds it.
int kernel_symbol(const int* edge, int n_sym, int m) {
    int k = 0;
    while (k < n_sym - 1 && m >= edge[k])
        ++k;
    return k;
}

} // namespace

BOOST_AUTO_TEST_CASE(conf_code) {
    BOOST_TEST(gnss::nav_conf_code(0.0) == 0);
    BOOST_TEST(gnss::nav_conf_code(0.6) == 10); // 9.6
    BOOST_TEST(gnss::nav_conf_code(0.5) == 8);
    BOOST_TEST(gnss::nav_conf_code(8.5) == 136);
    BOOST_TEST(gnss::nav_conf_code(15.9) == 254); // 254.4
    BOOST_TEST(gnss::nav_conf_code(15.94) == 255);
    BOOST_TEST(gnss::nav_conf_code(40.0) == 255);
    BOOST_TEST(gnss::nav_conf_code(-1.0) == 0);
    // A code the relay sends back as code / 16 is the same code.
    for (int c = 0; c < 256; ++c)
        BOOST_TEST(gnss::nav_conf_code(c / 16.0) == c);
}

BOOST_AUTO_TEST_CASE(edges_match_the_hop_phase) {
    struct Case {
        double C0, P, adv;
        int n_hops;
    };
    // A symbol over many hops from a mid-symbol start, a start just before an edge, a start on
    // an edge, and a symbol shorter than a hop.
    for (const Case& c : {Case{812.3, 1000.0, 37.5, 100}, Case{999.99, 1000.0, 37.5, 100},
                          Case{2000.0, 1000.0, 37.5, 100}, Case{5.0, 20.0, 31.0, 30}}) {
        int edge[15];
        const int n_sym = gnss::nav_symbol_edges(c.C0, c.P, c.adv, c.n_hops, 16, edge);
        const int last = symbol_of_hop(c.C0, c.P, c.adv, c.n_hops - 1);
        BOOST_TEST(n_sym == std::min(last + 1, 16));
        for (int m = 0; m < c.n_hops; ++m)
            BOOST_TEST(kernel_symbol(edge, n_sym, m)
                       == std::min(symbol_of_hop(c.C0, c.P, c.adv, m), 15));
        // Each entry's hops are the hops the kernel gives it, the last taking any past it.
        for (int n_tab : {n_sym, 2}) {
            int hops[16];
            gnss::nav_symbol_hops(edge, n_sym, c.n_hops, n_tab, hops);
            std::vector<int> want(n_tab, 0);
            for (int m = 0; m < c.n_hops; ++m)
                ++want[std::min(kernel_symbol(edge, n_sym, m), n_tab - 1)];
            int sum = 0;
            for (int k = 0; k < n_tab; ++k) {
                BOOST_TEST(hops[k] == want[k]);
                sum += hops[k];
            }
            BOOST_TEST(sum == c.n_hops);
        }
    }
    // A span longer than the table: at most 16 symbols, the last taking the rest of the hops.
    int edge[15];
    BOOST_TEST(gnss::nav_symbol_edges(0.5, 10.0, 1.0, 400, 16, edge) == 16);
    BOOST_TEST(edge[14] == 150);
}

BOOST_AUTO_TEST_CASE(defaults_are_all_or_nothing) {
    // Every held pattern of four symbols, at any confidence: wiped exactly when all are held,
    // with nothing masked.
    const NavMask pol;
    const int hops[4] = {10, 25, 25, 15};
    const uint8_t confs[3] = {0, 9, 255};
    for (int pat = 0; pat < 16; ++pat)
        for (uint8_t cf : confs) {
            uint8_t held[4], conf[4], masked[4];
            for (int k = 0; k < 4; ++k) {
                held[k] = (pat >> k) & 1;
                conf[k] = held[k] ? cf : 0;
            }
            const NavMaskResult r = gnss::nav_mask_decide(4, hops, held, conf, pol, masked);
            BOOST_TEST(r.wipe == (pat == 15));
            for (int k = 0; k < 4; ++k)
                BOOST_TEST(masked[k] == (held[k] ? 0 : 1));
        }
    // The sign table of a wiped record is its signs, repeating the last.
    const int8_t v[4] = {1, -1, -1, 1};
    const uint8_t none[4] = {0, 0, 0, 0};
    int8_t nav[16];
    gnss::nav_mask_signs(4, v, none, 16, nav);
    for (int k = 0; k < 16; ++k)
        BOOST_TEST(nav[k] == v[std::min(k, 3)]);
}

BOOST_AUTO_TEST_CASE(one_weak_symbol_masked) {
    // Four symbols of 25 hops; the second held at 0.6 sigma, under a 1 sigma floor.
    const NavMask pol{1.0, 0.25};
    const int hops[4] = {25, 25, 25, 25};
    const uint8_t held[4] = {1, 1, 1, 1};
    const uint8_t conf[4] = {255, gnss::nav_conf_code(0.6), 255, 200};
    uint8_t masked[4];
    const NavMaskResult r = gnss::nav_mask_decide(4, hops, held, conf, pol, masked);
    BOOST_TEST(r.wipe);
    BOOST_TEST(r.n_masked == 1);
    BOOST_TEST(r.n_masked_live == 1);
    BOOST_TEST(r.masked_hops == 25);
    BOOST_TEST(r.hops == 100);
    BOOST_TEST(masked[1] == 1);
    BOOST_TEST(masked[0] + masked[2] + masked[3] == 0);
    const int8_t v[4] = {1, -1, -1, 1};
    int8_t nav[16];
    gnss::nav_mask_signs(4, v, masked, 16, nav);
    BOOST_TEST(nav[0] == 1);
    BOOST_TEST(nav[1] == 0);
    BOOST_TEST(nav[2] == -1);
    for (int k = 3; k < 16; ++k)
        BOOST_TEST(nav[k] == 1);
    // The floor is on the code: conf_min 0.5 is code 8, which is kept, and 7 is masked.
    const uint8_t c8[4] = {8, 7, 255, 255};
    const NavMask half{0.5, 0.5};
    gnss::nav_mask_decide(4, hops, held, c8, half, masked);
    BOOST_TEST(masked[0] == 0);
    BOOST_TEST(masked[1] == 1);
}

BOOST_AUTO_TEST_CASE(masked_share_over_the_limit_falls_back) {
    const NavMask pol{1.0, 0.25};
    const int hops[4] = {25, 25, 25, 25};
    const uint8_t held[4] = {1, 1, 1, 1};
    const uint8_t conf[4] = {255, 3, 3, 255};
    uint8_t masked[4];
    NavMaskResult r = gnss::nav_mask_decide(4, hops, held, conf, pol, masked);
    BOOST_TEST(!r.wipe);
    BOOST_TEST(r.masked_hops == 50);
    // At the limit it is wiped.
    r = gnss::nav_mask_decide(4, hops, held, conf, NavMask{1.0, 0.5}, masked);
    BOOST_TEST(r.wipe);
    // Every symbol masked is never wiped, whatever the limit.
    const uint8_t low[4] = {3, 3, 3, 3};
    r = gnss::nav_mask_decide(4, hops, held, low, NavMask{1.0, 1.0}, masked);
    BOOST_TEST(!r.wipe);
}

BOOST_AUTO_TEST_CASE(missing_symbol_is_masked) {
    const int hops[3] = {40, 50, 10};
    const uint8_t held[3] = {1, 1, 0};
    const uint8_t conf[3] = {255, 255, 0};
    uint8_t masked[3];
    // Without masking: no wipe, as a span not all held.
    NavMaskResult r = gnss::nav_mask_decide(3, hops, held, conf, NavMask{}, masked);
    BOOST_TEST(!r.wipe);
    // With it: the missing symbol's 10 hops are masked, and the record is wiped.
    r = gnss::nav_mask_decide(3, hops, held, conf, NavMask{0.0, 0.1}, masked);
    BOOST_TEST(r.wipe);
    BOOST_TEST(masked[2] == 1);
    BOOST_TEST(r.masked_hops == 10);
    // A masked symbol that covers no hop of the record costs it nothing once masking is on.
    const int edge_hops[3] = {60, 40, 0};
    r = gnss::nav_mask_decide(3, edge_hops, held, conf, NavMask{0.0, 0.01}, masked);
    BOOST_TEST(r.wipe);
    BOOST_TEST(r.n_masked == 1);
    BOOST_TEST(r.n_masked_live == 0);
    r = gnss::nav_mask_decide(3, edge_hops, held, conf, NavMask{}, masked);
    BOOST_TEST(!r.wipe);
}

BOOST_AUTO_TEST_CASE(code_shift_keyed) {
    // QZSS L6: shifts in combined chips, a masked symbol 0 with no shift; the table repeats.
    const int hops[3] = {30, 30, 30};
    const uint8_t held[3] = {1, 0, 1};
    const uint8_t conf[3] = {255, 0, 255};
    const uint8_t v[3] = {26, 0, 252};
    uint8_t masked[3];
    const NavMaskResult r = gnss::nav_mask_decide(3, hops, held, conf, NavMask{0.0, 0.34}, masked);
    BOOST_TEST(r.wipe);
    int8_t nav[16];
    int16_t csk[16];
    gnss::nav_mask_csk(3, v, masked, 2, 16, nav, csk);
    BOOST_TEST(nav[0] == 1);
    BOOST_TEST(csk[0] == 52);
    BOOST_TEST(nav[1] == 0);
    BOOST_TEST(csk[1] == 0);
    for (int k = 2; k < 16; ++k) {
        BOOST_TEST(nav[k] == 1);
        BOOST_TEST(csk[k] == 504);
    }
}

BOOST_AUTO_TEST_CASE(nav_mask_settings) {
    BOOST_TEST(gnss::nav_mask_error(NavMask{}).empty());
    BOOST_TEST(!gnss::nav_mask_error(NavMask{-0.1, 0.0}).empty());
    BOOST_TEST(!gnss::nav_mask_error(NavMask{0.0, 1.5}).empty());
    BOOST_TEST(!gnss::nav_mask_error(NavMask{std::nan(""), 0.0}).empty());

    NavMask m;
    BOOST_TEST(gnss::parse_nav_mask(json{{"conf_min", 1.5}, {"mask_max_frac", 0.2}}, m).empty());
    BOOST_TEST(m.conf_min == 1.5);
    BOOST_TEST(m.max_frac == 0.2);
    // One key keeps the other.
    BOOST_TEST(gnss::parse_nav_mask(json{{"mask_max_frac", 0}}, m).empty());
    BOOST_TEST(m.conf_min == 1.5);
    BOOST_TEST(m.max_frac == 0.0);
    // Refused, and nothing changes.
    for (const json& bad :
         {json::object(), json::array(), json{{"conf_min", "1"}}, json{{"mask_max_frac", 2.0}},
          json{{"conf_min", -1}}, json{{"conf_min", 2.0}, {"mask_max_frac", -0.5}}}) {
        BOOST_TEST(!gnss::parse_nav_mask(bad, m).empty());
        BOOST_TEST(m.conf_min == 1.5);
        BOOST_TEST(m.max_frac == 0.0);
    }
}

BOOST_AUTO_TEST_CASE(nav_symbols_payload) {
    std::vector<gnss::NavSymbolRow> rows;
    // Without conf: full confidence (no codes); conf null is the same.
    json req = json::parse(R"([{"prn": 19, "sym0": 46000000000000, "signs": "+-+", "stream_id": 7},
                               {"prn": 20, "sym0": 5, "signs": "--", "conf": null}])");
    BOOST_TEST(gnss::parse_nav_symbols(req, false, 4096, rows).empty());
    BOOST_TEST(rows.size() == 2);
    BOOST_TEST(rows[0].prn == 19);
    BOOST_TEST(rows[0].sym0 == 46000000000000LL);
    BOOST_TEST(rows[0].stream_id == 7);
    BOOST_TEST((rows[0].signs == std::vector<int8_t>{1, -1, 1}));
    BOOST_TEST(rows[0].conf.empty());
    BOOST_TEST(rows[1].stream_id == 0);
    BOOST_TEST(rows[1].conf.empty());

    // With conf, in sigma: coded per symbol.
    req = json::parse(R"([{"prn": 3, "sym0": 100, "signs": "+-+-",
                           "conf": [0.6, 15.9, 0, 20]}])");
    BOOST_TEST(gnss::parse_nav_symbols(req, false, 4096, rows).empty());
    BOOST_TEST((rows[0].conf == std::vector<uint8_t>{10, 254, 0, 255}));

    // Code shift keyed values take conf alike.
    req = json::parse(R"([{"prn": 193, "sym0": 9, "values": [26, 207], "conf": [3.0, 1]}])");
    BOOST_TEST(gnss::parse_nav_symbols(req, true, 4096, rows).empty());
    BOOST_TEST((rows[0].values == std::vector<uint8_t>{26, 207}));
    BOOST_TEST((rows[0].conf == std::vector<uint8_t>{48, 16}));

    // Refused: conf of the wrong length, not numbers, negative, or not an array; and the
    // payload errors without conf.
    for (const char* bad :
         {R"([{"prn": 3, "sym0": 1, "signs": "+-", "conf": [1.0]}])",
          R"([{"prn": 3, "sym0": 1, "signs": "+-", "conf": [1.0, 1.0, 1.0]}])",
          R"([{"prn": 3, "sym0": 1, "signs": "+-", "conf": [1.0, "2"]}])",
          R"([{"prn": 3, "sym0": 1, "signs": "+-", "conf": [1.0, true]}])",
          R"([{"prn": 3, "sym0": 1, "signs": "+-", "conf": [1.0, null]}])",
          R"([{"prn": 3, "sym0": 1, "signs": "+-", "conf": [1.0, -0.5]}])",
          R"([{"prn": 3, "sym0": 1, "signs": "+-", "conf": 1.0}])",
          R"([{"prn": 3, "sym0": 1, "signs": "+x"}])", R"([{"prn": 3, "signs": "+"}])",
          R"({"prn": 3, "sym0": 1, "signs": "+"})"}) {
        const std::string err = gnss::parse_nav_symbols(json::parse(bad), false, 4096, rows);
        BOOST_TEST(err.rfind("bad nav symbols payload: ", 0) == 0, bad);
        BOOST_TEST(rows.empty());
    }
    BOOST_TEST(!gnss::parse_nav_symbols(
                    json::parse(R"([{"prn": 1, "sym0": 1, "values": [1, 256]}])"), true, 4096, rows)
                    .empty());
    BOOST_TEST(!gnss::parse_nav_symbols(json::parse(R"([{"prn": 1, "sym0": 1, "signs": "+++"}])"),
                                        false, 2, rows)
                    .empty());
}
