#define BOOST_TEST_MODULE "test_gnss_nav_sym"

#include "gnssNavSym.hpp" // for nsym_record, nav_out_gate, NSYM_HEADER_BYTES, NSYM_MAGIC

#include <boost/test/included/unit_test.hpp>
#include <cstdint> // for int64_t, uint8_t, uint16_t, uint32_t
#include <cstring> // for memcpy
#include <utility> // for pair
#include <vector>  // for vector

namespace {

template<typename T>
T at(const std::vector<uint8_t>& b, size_t off) {
    T v;
    std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

} // namespace

// The layout CHORD's relay parses (NSYM v1): a u32 length, then the header fields in order,
// then the signs, bit 1 for -1, least significant bit first.
BOOST_AUTO_TEST_CASE(record_layout) {
    const std::vector<int8_t> signs = {1, -1, -1, 1, 1, 1, 1, 1, -1, 1};
    const auto r =
        gnss::nsym_record(7, 'C', 2, 45, 0xDEADBEEF, true, 1234567890123LL, signs, 1.5, 2.5, 3.5);
    BOOST_CHECK_EQUAL(gnss::NSYM_HEADER_BYTES, 54u);
    BOOST_REQUIRE_EQUAL(r.size(), 4 + 54 + 2);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 0), 54u + 2u);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 4), gnss::NSYM_MAGIC);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 8), 1);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 10), 7u);
    BOOST_CHECK_EQUAL(at<uint8_t>(r, 14), 'C');
    BOOST_CHECK_EQUAL(at<uint8_t>(r, 15), 2);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 16), 45);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 18), 0xDEADBEEFu);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 1); // resolved
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 24), 10);
    BOOST_CHECK_EQUAL(at<int64_t>(r, 26), 1234567890123LL);
    BOOST_CHECK_EQUAL(at<double>(r, 34), 1.5);
    BOOST_CHECK_EQUAL(at<double>(r, 42), 2.5);
    BOOST_CHECK_EQUAL(at<double>(r, 50), 3.5);
    BOOST_CHECK_EQUAL(r[58], 0x06); // symbols 1 and 2 are -1
    BOOST_CHECK_EQUAL(r[59], 0x01); // symbol 8 is -1
}

BOOST_AUTO_TEST_CASE(heartbeat) {
    const auto r = gnss::nsym_record(3, 0, 0, 0, 0, false, 0, {}, 0.0, 9.0, 0.0);
    BOOST_REQUIRE_EQUAL(r.size(), 4 + 54);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 0), 54u);
    BOOST_CHECK_EQUAL(at<uint8_t>(r, 14), 0);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 0);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 24), 0);
}

// A stream whose sign is open (GLONASS P: anchored in time, no decoder) goes out unflagged.
BOOST_AUTO_TEST_CASE(open_sign_unflagged) {
    const std::vector<int8_t> signs{1, -1, -1, 1};
    const auto r = gnss::nsym_record(8, 'R', 10, 12, 77, false, 456LL, signs, 1.0, 2.0, 3.0);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 0); // flags: not resolved
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 24), 4); // n
}

// A code shift keyed stream (QZSS L6D, sig 11): flag bit 2, zero sign bytes, then n u8 values.
BOOST_AUTO_TEST_CASE(values_after_zero_signs) {
    const std::vector<uint8_t> values{26, 207, 252, 29, 0, 3, 255, 9, 100};
    const auto r =
        gnss::nsym_record(9, 'J', 11, 201, 5, true, 448000000000LL, {}, 1.0, 2.0, 3.0, values);
    BOOST_REQUIRE_EQUAL(r.size(), 4 + 54 + 2 + 9);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 0), 54u + 2u + 9u);
    BOOST_CHECK_EQUAL(at<uint8_t>(r, 14), 'J');
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 1 | 4); // resolved, values
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 24), 9);
    BOOST_CHECK_EQUAL(r[58], 0);
    BOOST_CHECK_EQUAL(r[59], 0);
    for (size_t i = 0; i < values.size(); ++i)
        BOOST_CHECK_EQUAL(r[60 + i], values[i]);
}

// The producers' output gate (GnssL6CskDespread min_out_db, min_out_hyst_db): on at 10 dB, held
// down to 9.5 dB, off below it, and on again only at 10 dB.
BOOST_AUTO_TEST_CASE(out_gate_hysteresis) {
    const double on_db = 10.0, hyst_db = 0.5;
    const std::vector<std::pair<double, bool>> steps = {
        {9.8, false},  {9.99, false}, {10.0, true},  {9.8, true},  {9.6, true},  {9.5, true},
        {9.49, false}, {9.8, false},  {9.99, false}, {10.2, true}, {8.3, false}, {10.0, true}};
    bool on = false;
    for (const auto& [db, want] : steps) {
        on = gnss::nav_out_gate(on, db, on_db, hyst_db);
        BOOST_CHECK_MESSAGE(on == want, "at " << db << " dB the gate is " << on);
    }
    // No hysteresis is the plain threshold.
    BOOST_CHECK(!gnss::nav_out_gate(true, 9.99, on_db, 0.0));
    BOOST_CHECK(gnss::nav_out_gate(false, 10.0, on_db, 0.0));
}
