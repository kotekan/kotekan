#define BOOST_TEST_MODULE "test_gnss_nav_symbol_ring"

#include "gnssNavSymbolRing.hpp" // for NavSymbolRing

#include <boost/test/included/unit_test.hpp>
#include <cstdint> // for int64_t, int8_t, uint8_t
#include <vector>  // for vector

using gnss::NavSymbolRing;

BOOST_AUTO_TEST_CASE(span_held_only_when_complete) {
    NavSymbolRing<int8_t> r;
    const int64_t base = 46'000'000'000'000LL; // ~46e9 s of 1 ms symbols since the GPS epoch
    std::vector<int8_t> s = {1, -1, -1, 1, 1, -1, 1, 1, -1, -1, 1, -1};
    r.put(base, (int)s.size(), s.data(), 7);
    int8_t out[12];
    BOOST_TEST(r.get(base, 12, out));
    for (int k = 0; k < 12; ++k)
        BOOST_TEST(out[k] == s[k]);
    BOOST_TEST(r.get(base + 3, 4, out));
    BOOST_TEST(out[0] == s[3]);
    // One period past the held span, or before it: no wipe.
    BOOST_TEST(!r.get(base + 1, 12, out));
    BOOST_TEST(!r.get(base - 1, 2, out));
}

BOOST_AUTO_TEST_CASE(out_of_order_and_overwrite) {
    NavSymbolRing<int8_t> r;
    const int8_t a[2] = {1, 1}, b[2] = {-1, -1};
    r.put(102, 2, b, 1);
    r.put(100, 2, a, 1);
    int8_t out[4];
    BOOST_TEST(r.get(100, 4, out));
    BOOST_TEST(out[0] == 1);
    BOOST_TEST(out[3] == -1);
    // N symbols later the slot holds the new index, not the old one.
    r.put(100 + NavSymbolRing<int8_t>::N, 2, b, 1);
    BOOST_TEST(!r.get(100, 1, out));
    BOOST_TEST(r.get(100 + NavSymbolRing<int8_t>::N, 1, out));
    BOOST_TEST(out[0] == -1);
}

BOOST_AUTO_TEST_CASE(new_stream_drops_held) {
    NavSymbolRing<int8_t> r;
    const int8_t a[3] = {1, -1, 1};
    r.put(5, 3, a, 1);
    r.put(8, 3, a, 2);
    int8_t out[6];
    BOOST_TEST(!r.get(5, 6, out));
    BOOST_TEST(r.get(8, 3, out));
}

BOOST_AUTO_TEST_CASE(code_shifts) {
    // QZSS L6: a code shift 0..255 per 4 ms symbol, the second's preamble 26, 207, 252, 29.
    NavSymbolRing<uint8_t> r;
    const uint8_t v[5] = {26, 207, 252, 29, 255};
    r.put(1000, 5, v, 3);
    uint8_t out[5];
    BOOST_TEST(r.get(1000, 5, out));
    for (int k = 0; k < 5; ++k)
        BOOST_TEST(out[k] == v[k]);
    BOOST_TEST(!r.get(999, 2, out));
}

BOOST_AUTO_TEST_CASE(confidence_held_per_symbol) {
    NavSymbolRing<int8_t> r;
    const int8_t a[4] = {1, -1, -1, 1};
    const uint8_t c[4] = {0, 9, 200, 255};
    // Put without a confidence: full.
    r.put(10, 4, a, 1);
    uint8_t held[6], conf[6];
    int8_t out[6];
    BOOST_TEST(r.get_held(10, 4, held, out, conf) == 4);
    for (int k = 0; k < 4; ++k) {
        BOOST_TEST(held[k] == 1);
        BOOST_TEST(out[k] == a[k]);
        BOOST_TEST(conf[k] == NavSymbolRing<int8_t>::CONF_FULL);
    }
    // With one, overwriting the same symbols.
    r.put(10, 4, a, 1, c);
    BOOST_TEST(r.get_held(10, 4, held, out, conf) == 4);
    for (int k = 0; k < 4; ++k)
        BOOST_TEST(conf[k] == c[k]);
    // A span past the held symbols reports each one: 8 and 9 are not held, 10..13 are.
    BOOST_TEST(r.get_held(8, 6, held, out, conf) == 4);
    BOOST_TEST(held[0] == 0);
    BOOST_TEST(held[1] == 0);
    BOOST_TEST(out[0] == 0);
    BOOST_TEST(conf[0] == 0);
    BOOST_TEST(held[2] == 1);
    BOOST_TEST(out[3] == -1);
    BOOST_TEST(conf[3] == 9);
    // get() is unchanged by the confidence: all held, or false.
    BOOST_TEST(r.get(10, 4, out));
    BOOST_TEST(!r.get(9, 2, out));
}

BOOST_AUTO_TEST_CASE(new_stream_drops_confidence) {
    NavSymbolRing<uint8_t> r;
    const uint8_t v[3] = {26, 207, 252};
    const uint8_t c[3] = {3, 4, 5};
    r.put(100, 3, v, 1, c);
    // A new stream drops the old symbols with their confidences; a symbol put without one is
    // full again even at an index that held a low one.
    r.put(102, 2, v, 2);
    uint8_t held[4], out[4], conf[4];
    BOOST_TEST(r.get_held(100, 4, held, out, conf) == 2);
    BOOST_TEST(held[0] == 0);
    BOOST_TEST(held[1] == 0);
    BOOST_TEST(held[2] == 1);
    BOOST_TEST(out[2] == 26);
    BOOST_TEST(conf[2] == NavSymbolRing<uint8_t>::CONF_FULL);
    BOOST_TEST(conf[3] == NavSymbolRing<uint8_t>::CONF_FULL);
}

BOOST_AUTO_TEST_CASE(negative_index) {
    NavSymbolRing<int8_t> r;
    const int8_t a[2] = {-1, 1};
    r.put(-1, 2, a, 0);
    int8_t out[2];
    BOOST_TEST(r.get(-1, 2, out));
    BOOST_TEST(out[0] == -1);
    BOOST_TEST(out[1] == 1);
}

BOOST_AUTO_TEST_CASE(symbol_index_one_per_code_period) {
    // B2b-I: one frame and one symbol per code period. The index is the seed's frame plus the
    // whole periods since, whatever the phase within the period.
    const double L = 20460.0;
    const int64_t f = 72'000'000'000LL;
    BOOST_TEST(gnss::nav_symbol_index(f, L, L, 1234.5) == f);
    BOOST_TEST(gnss::nav_symbol_index(f, L, L, L - 0.01) == f);
    BOOST_TEST(gnss::nav_symbol_index(f, L, L, L + 0.01) == f + 1);
    BOOST_TEST(gnss::nav_symbol_index(f, L, L, 5.5 * L) == f + 5);
    BOOST_TEST(gnss::nav_symbol_index(-1, L, L, 0.0) == -1);
}

BOOST_AUTO_TEST_CASE(symbol_index_glonass_p) {
    // GLO_L2P: the seed counts 1 ms primary periods (5110 chips) of the 1 s code, the stream 4 ms
    // symbols (20440 chips), and the code starts on the GLONASS second, a whole GPST second. The
    // broker ships the frame of phase 0, the second's frame 0, whatever the phase at ref_hop.
    const double F = 5110.0, S = 20440.0;
    const int64_t sec = 1'480'000'000LL; // GPST seconds
    const int64_t frame0 = sec * 1000;
    // A hop 7.3 ms into the second is in symbol 1 of it (4..8 ms), 0.8 ms later in symbol 2; at
    // 999.9 ms in symbol 249, at 1000.1 ms in the next second's symbol 0.
    BOOST_TEST(gnss::nav_symbol_index(frame0, F, S, 7.3 * F) == sec * 250 + 1);
    BOOST_TEST(gnss::nav_symbol_index(frame0, F, S, 8.1 * F) == sec * 250 + 2);
    BOOST_TEST(gnss::nav_symbol_index(frame0, F, S, 999.9 * F) == sec * 250 + 249);
    BOOST_TEST(gnss::nav_symbol_index(frame0, F, S, 1000.1 * F) == (sec + 1) * 250);
    // A phase-0 frame that is not on a symbol edge (the code starting 2 ms into a symbol).
    BOOST_TEST(gnss::nav_symbol_index(frame0 + 2, F, S, 1.9 * F) == sec * 250);
    BOOST_TEST(gnss::nav_symbol_index(frame0 + 2, F, S, 2.1 * F) == sec * 250 + 1);
}

BOOST_AUTO_TEST_CASE(symbol_index_b3i) {
    // BDS_B3I_NH: the broker counts 1 ms primary periods (10230 chips) from the NH20 code's
    // phase 0, a 20 ms boundary of BDT, and the stream sends one D1 symbol per 20 ms.
    const double F = 10230.0, S = 204600.0;
    const int64_t n20 = 75'000'000'000LL; // 20 ms periods of BDT
    BOOST_TEST(gnss::nav_symbol_index(n20 * 20, F, S, 13.0 * F) == n20);
    BOOST_TEST(gnss::nav_symbol_index(n20 * 20, F, S, 20.5 * F) == n20 + 1);
}

// A CSK slot's missing values darken its record only once a stream has existed for its PRN in the
// slot (by slot generation); a probe never streamed despreads the bare code. A dropped or stale
// ring stays seen: only a swap (a new generation) clears it.
BOOST_AUTO_TEST_CASE(csk_stream_seen_by_slot_generation) {
    gnss::CskStreamSeen s;
    s.init(3);
    BOOST_TEST(!s.seen(0, 0));
    BOOST_TEST(!s.seen(2, 0));
    s.note(0, 0);
    BOOST_TEST(s.seen(0, 0));
    BOOST_TEST(s.seen(0, 0)); // no new note (the ring went stale): still seen, still dark
    BOOST_TEST(!s.seen(1, 0));
    BOOST_TEST(!s.seen(0, 1)); // the slot swapped PRN: a new generation, never streamed
    s.note(0, 1);
    BOOST_TEST(s.seen(0, 1));
}
