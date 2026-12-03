#define BOOST_TEST_MODULE "test_glonass_p_code"

#include "glonassPCode.hpp" // for p_code, P_CODE_LENGTH

#include <boost/test/included/unit_test.hpp>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

using glonass::p_code;
using glonass::P_CODE_LENGTH;

// The pins come from an independent generator (a plain C byte-array LFSR) whose sequence, read from
// chip 15, correlated with GLONASS L2 P on five satellites (bladeRF, 2026-12-03).

namespace {

// Chips [a, b) packed MSB-first at the logic level: -1 -> 1, +1 -> 0.
uint64_t bits(const std::vector<int8_t>& code, size_t a, size_t b) {
    uint64_t v = 0;
    for (size_t i = a; i < b; ++i)
        v = (v << 1) | ((code[i] == -1) ? 1u : 0u);
    return v;
}

// FNV-1a over the +-1 chips as bytes (+1 -> 0x01, -1 -> 0xFF).
uint64_t fnv64(const std::vector<int8_t>& code) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int8_t c : code) {
        h ^= (uint8_t)c;
        h *= 0x100000001b3ull;
    }
    return h;
}

} // namespace

BOOST_AUTO_TEST_CASE(length_ends_and_whole_code) {
    const auto& c = p_code();
    BOOST_REQUIRE_EQUAL((long)c.size(), P_CODE_LENGTH);
    BOOST_CHECK_EQUAL(bits(c, 0, 64), 0xFFC71C71D89D89D6ull);
    BOOST_CHECK_EQUAL(bits(c, c.size() - 64, c.size()), 0xD193E1D29AA465F3ull);
    BOOST_CHECK_EQUAL(std::accumulate(c.begin(), c.end(), 0L), 846L);
    BOOST_CHECK_EQUAL(fnv64(c), 0xA6611CB0B873C10Bull);
}

// Chip 0 is s[15]: the last ten chips of the all-ones seed, then the first fed-back chip
// s[25] = s[22] ^ s[0] = 0.
BOOST_AUTO_TEST_CASE(starts_in_the_seed) {
    const auto& c = p_code();
    for (size_t i = 0; i < 10; ++i)
        BOOST_CHECK_EQUAL(c[i], -1);
    BOOST_CHECK_EQUAL(c[10], +1);
}

// Inside the second every chip obeys s[n+25] = s[n+22] ^ s[n] (a product of +-1 chips). Across
// the 1 s boundary it does not, because the register is reset instead of running on.
BOOST_AUTO_TEST_CASE(recurrence_and_reset) {
    const auto& c = p_code();
    const size_t n = c.size();
    size_t bad = 0;
    for (size_t i = 0; i + 25 < n; ++i)
        bad += (c[i + 25] != c[i + 22] * c[i]);
    BOOST_CHECK_EQUAL(bad, 0u);
    size_t wrap_bad = 0;
    for (size_t i = n - 25; i < n; ++i)
        wrap_bad += (c[(i + 25) % n] != c[(i + 22) % n] * c[i]);
    BOOST_CHECK_GT(wrap_bad, 0u);
}

// The feedback is maximal-length: from all ones the register first returns to all ones after
// 2^25 - 1 steps, so the 5,110,000-chip second is a segment of one m-sequence.
BOOST_AUTO_TEST_CASE(register_period) {
    const uint32_t seed = 0x1FFFFFFu;
    uint32_t r = seed;
    uint64_t steps = 0;
    do {
        const uint32_t fb = (r ^ (r >> 22)) & 1u;
        r = (fb << 24) | (r >> 1);
        ++steps;
    } while (r != seed && steps <= (1ull << 25));
    BOOST_CHECK_EQUAL(steps, (1ull << 25) - 1);
}
