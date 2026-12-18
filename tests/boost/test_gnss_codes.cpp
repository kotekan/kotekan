#define BOOST_TEST_MODULE "test_gnss_codes"

#include "beidouB1CCode.hpp"  // for generate_b1cp_code, generate_b1cd_code, generate_b1cp_secondary
#include "beidouB1ICode.hpp"  // for generate_b1i_code, B1I_NH20
#include "beidouB2aCode.hpp"  // for generate_b2ap_code, generate_b2ad_code, b2ap_secondary
#include "beidouB2bCode.hpp"  // for generate_b2bi_code
#include "beidouB3ICode.hpp"  // for generate_b3i_code
#include "galileoE5aCode.hpp" // for generate_e5ai_code, generate_e5aq_code, e5aq_secondary
#include "galileoE5bCode.hpp" // for generate_e5bi_code, generate_e5bq_code, e5bq_secondary
#include "galileoE6Code.hpp"  // for generate_e6b_code, generate_e6c_code, generate_e6c_secondary
#include "glonassCACode.hpp"  // for ca_code, l2of_carrier_hz
#include "glonassL2OCCode.hpp" // for generate_l2ocp_code, L2OC_OC2
#include "glonassL3OCCode.hpp" // for generate_l3ocd_code, generate_l3ocp_code, L3OC_BC5, L3OC_NH10
#include "gnssSignal.hpp"      // for code_bds_b3i
#include "gpsL1CCode.hpp"      // for generate_l1cd_code

#include <algorithm>
#include <array>
#include <boost/test/included/unit_test.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// Most pins below are (CRC-32 of the code as a text string, count of +1 chips), the form the
// reference implementations were compared in: PocketSDR sdr_code.py (T. Takasu) for B2b, E5b,
// L1C-D, GLONASS C/A and L3OC/L2OC, and Peter Monta's GNSS-DSP-tools plus PocketSDR for B3I.
// The independent constructions here re-derive each LFSR or Weil code from the ICD constants
// and must equal the generator chip for chip.

namespace {

using chips = std::vector<int8_t>;

template<class C>
chips vec(const C& code) {
    return chips(code.begin(), code.end());
}

// zlib CRC-32 (reflected polynomial 0xEDB88320).
uint32_t crc32(const std::string& s) {
    uint32_t c = 0xFFFFFFFFu;
    for (unsigned char b : s) {
        c ^= b;
        for (int k = 0; k < 8; ++k)
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

// The code as text: +1 -> plus, -1 -> minus, 0 -> '0'.
template<class C>
std::string text(const C& code, char plus = '1', char minus = '0') {
    std::string s;
    s.reserve(code.size());
    for (int8_t c : code)
        s.push_back(c > 0 ? plus : (c < 0 ? minus : '0'));
    return s;
}

template<class C>
int count_plus(const C& code) {
    return (int)std::count(code.begin(), code.end(), (int8_t)1);
}

template<class C>
int balance(const C& code) {
    return std::accumulate(code.begin(), code.end(), 0);
}

// Chips [a, b) packed MSB-first at the ICD logic level: -1 -> 1, +1 -> 0.
template<class C>
uint32_t bits(const C& code, int a, int b) {
    uint32_t v = 0;
    for (int i = a; i < b; ++i)
        v = (v << 1) | ((code[(size_t)i] == -1) ? 1u : 0u);
    return v;
}

// FNV-1a over the +-1 chips as bytes (+1 -> 0x01, -1 -> 0xFF), as in test_beidou_b3i_code.
template<class C>
uint64_t fnv64(const C& code) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int8_t c : code) {
        h ^= (uint8_t)c;
        h *= 0x100000001b3ull;
    }
    return h;
}

struct Pin {
    int prn;
    uint32_t crc;
    int pop;
};

// A stored (crc32, popcount) pin of the "01" text with +1 -> '1'.
template<class C>
void check_pin(const C& code, const Pin& p) {
    BOOST_TEST_CONTEXT("PRN " << p.prn) {
        BOOST_CHECK_EQUAL(crc32(text(code)), p.crc);
        BOOST_CHECK_EQUAL(count_plus(code), p.pop);
    }
}

// Fibonacci LFSR: emit the low bit (0 -> +1, 1 -> -1), shift right, load parity(reg & tap)
// into bit n-1.
chips lfsr(int count, uint32_t reg, uint32_t tap, int n) {
    chips out((size_t)count);
    for (int i = 0; i < count; ++i) {
        out[(size_t)i] = (reg & 1u) ? -1 : 1;
        const uint32_t fb = (uint32_t)__builtin_popcount(reg & tap) & 1u;
        reg = (fb << (n - 1)) | (reg >> 1);
    }
    return out;
}

chips product(const chips& a, const chips& b) {
    chips out(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        out[i] = (int8_t)(a[i] * b[i]);
    return out;
}

template<class Gen>
std::set<chips> distinct(Gen gen, int lo, int hi) {
    std::set<chips> s;
    for (int prn = lo; prn <= hi; ++prn)
        s.insert(vec(gen(prn)));
    return s;
}

} // namespace

// ---- BeiDou B1I (BDS-SIS-ICD-B1I v3.0, 5.2) ---------------------------------------------------

namespace {

// G2 output taps per PRN (ICD Table 5-2); the third tap (PRN 38..63, BDS-3) is 0 when absent.
constexpr int B1I_P1[63] = {1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3, 3, 3,  4, 4, 4, 4, 4,
                            4, 5, 5, 5, 5, 5, 6, 6, 6, 6, 8, 8, 8, 9, 9, 10, 2, 3, 3, 3, 3,
                            3, 4, 4, 5, 5, 5, 5, 6, 8, 9, 9, 3, 5, 7, 4, 4,  5, 5, 5, 5, 6};
constexpr int B1I_P2[63] = {3,  4,  5,  6,  8,  9,  10, 11, 7, 4,  5,  6, 8,  9,  10, 11,
                            5,  6,  8,  9,  10, 11, 6,  8,  9, 10, 11, 8, 9,  10, 11, 9,
                            10, 11, 10, 11, 11, 7,  4,  6,  8, 10, 11, 5, 9,  6,  8,  10,
                            11, 9,  9,  10, 11, 7,  7,  9,  5, 9,  6,  8, 10, 11, 9};

int b1i_p3(int prn) {
    return prn <= 37 ? 0 : prn <= 53 ? 1 : prn <= 56 ? 2 : 3;
}

// Both registers start at 01010101010; stage s is index 11 - s, index 0 the output end.
chips b1i_reference(int prn) {
    int g1[11], g2[11];
    for (int j = 0; j < 11; ++j)
        g1[j] = g2[j] = j % 2;
    const int i = prn - 1, p3 = b1i_p3(prn);
    chips out;
    for (int k = 0; k < beidou::B1I_CODE_LENGTH; ++k) {
        int go = g2[11 - B1I_P1[i]] ^ g2[11 - B1I_P2[i]];
        if (p3)
            go ^= g2[11 - p3];
        out.push_back((g1[0] ^ go) ? -1 : 1);
        const int f1 = g1[0] ^ g1[1] ^ g1[2] ^ g1[3] ^ g1[4] ^ g1[10];
        const int f2 = g2[0] ^ g2[2] ^ g2[3] ^ g2[6] ^ g2[7] ^ g2[8] ^ g2[9] ^ g2[10];
        for (int j = 0; j < 10; ++j) {
            g1[j] = g1[j + 1];
            g2[j] = g2[j + 1];
        }
        g1[10] = f1;
        g2[10] = f2;
    }
    return out;
}

} // namespace

BOOST_AUTO_TEST_CASE(b1i_matches_icd_lfsr) {
    for (int prn = 1; prn <= 63; ++prn)
        BOOST_TEST_CONTEXT("PRN " << prn) {
            BOOST_CHECK(vec(beidou::generate_b1i_code(prn)) == b1i_reference(prn));
        }
}

// A dropped third tap leaves PRN 38..63 duplicated or unbalanced.
BOOST_AUTO_TEST_CASE(b1i_distinct_and_balanced) {
    BOOST_CHECK_EQUAL(distinct(beidou::generate_b1i_code, 1, 63).size(), 63u);
    BOOST_CHECK_EQUAL(distinct(beidou::generate_b1i_code, 38, 63).size(), 26u);
    for (int prn = 1; prn <= 63; ++prn)
        BOOST_TEST_CONTEXT("PRN " << prn) {
            BOOST_CHECK_LE(std::abs(balance(beidou::generate_b1i_code(prn))), 4);
        }
}

BOOST_AUTO_TEST_CASE(b1i_fingerprints) {
    for (const Pin& p :
         {Pin{1, 2885436505u, 1023}, Pin{7, 1143448711u, 1022}, Pin{19, 3041313231u, 1023},
          Pin{38, 4062613400u, 1023}, Pin{63, 1363507217u, 1023}})
        check_pin(beidou::generate_b1i_code(p.prn), p);
}

// D1 NH secondary 00000100110101001110 (ICD 5.2.2).
BOOST_AUTO_TEST_CASE(b1i_nh20) {
    BOOST_CHECK_EQUAL(bits(beidou::B1I_NH20, 0, 20), 0x04D4Eu);
}

BOOST_AUTO_TEST_CASE(b1i_invalid_prn_throws) {
    BOOST_CHECK_THROW(beidou::generate_b1i_code(0), std::out_of_range);
    BOOST_CHECK_THROW(beidou::generate_b1i_code(64), std::out_of_range);
}

// ---- BeiDou B3I (BDS-SIS-ICD-B3I v1.0, 4.3) ---------------------------------------------------

namespace {

// G2 initial states (ICD Table 4-2), leftmost character = stage 13 (index 12).
constexpr const char* B3I_G2_INIT[63] = {
    "1010111111111", "1111000101011", "1011110001010", "1111111111011", "1100100011111",
    "1001001100100", "1111111010010", "1110111111101", "1010000000010", "0010000011011",
    "1110101110000", "0010110011110", "0110010010101", "0111000100110", "1000110001001",
    "1110001111100", "0010011000101", "0000011101100", "1000101010111", "0001011011110",
    "0010000101101", "0010110001010", "0001011001111", "0011001100010", "0011101001000",
    "0100100101001", "1011011010011", "1010111100010", "0001011110101", "0111111111111",
    "0110110001111", "1010110001001", "1001010101011", "1100110100101", "1101001011101",
    "1111101110100", "0010101100111", "1110100010000", "1101110010000", "1101011001110",
    "1000000110100", "0101111011001", "0110110111100", "1101001110001", "0011100100010",
    "0101011000101", "1001111100110", "1111101001000", "0000101001001", "1000010101100",
    "1111001001100", "0100110001111", "0000000011000", "1000000000100", "0011010100110",
    "1011001000110", "0111001111000", "0010111001010", "1100111110110", "1001001000101",
    "0111000100000", "0011001000010", "0010001001110",
};

// G1 resets to all-ones in place of the shift out of phase 1111111111100: an 8190-chip cycle.
chips b3i_reference(int prn) {
    int g1[13], g2[13];
    for (int k = 0; k < 13; ++k) {
        g1[k] = 1;
        g2[12 - k] = B3I_G2_INIT[prn - 1][k] == '1';
    }
    chips out;
    for (int n = 0; n < beidou::B3I_CODE_LENGTH; ++n) {
        out.push_back((g1[0] ^ g2[0]) ? -1 : 1);
        bool reset = g1[0] == 0 && g1[1] == 0;
        for (int k = 2; k < 13; ++k)
            reset = reset && g1[k] == 1;
        if (reset) {
            for (int k = 0; k < 13; ++k)
                g1[k] = 1;
        } else {
            const int f1 = g1[0] ^ g1[9] ^ g1[10] ^ g1[12];
            for (int k = 0; k < 12; ++k)
                g1[k] = g1[k + 1];
            g1[12] = f1;
        }
        const int f2 = g2[0] ^ g2[1] ^ g2[3] ^ g2[4] ^ g2[6] ^ g2[7] ^ g2[8] ^ g2[12];
        for (int k = 0; k < 12; ++k)
            g2[k] = g2[k + 1];
        g2[12] = f2;
    }
    return out;
}

} // namespace

BOOST_AUTO_TEST_CASE(b3i_matches_icd_lfsr) {
    for (int prn = 1; prn <= 63; ++prn)
        BOOST_TEST_CONTEXT("PRN " << prn) {
            BOOST_CHECK(vec(beidou::generate_b3i_code(prn)) == b3i_reference(prn));
        }
}

BOOST_AUTO_TEST_CASE(b3i_distinct_and_balanced) {
    BOOST_CHECK_EQUAL(distinct(gnss::code_bds_b3i, 1, 63).size(), 63u);
    for (int prn = 1; prn <= 63; ++prn)
        BOOST_TEST_CONTEXT("PRN " << prn) {
            BOOST_CHECK_LE(std::abs(balance(beidou::generate_b3i_code(prn))), 400);
        }
}

// All 10230 chips, so neither a missing G1 reset nor an 8189-chip cycle can pass.
BOOST_AUTO_TEST_CASE(b3i_fingerprints) {
    for (const Pin& p :
         {Pin{1, 835331407u, 5123}, Pin{7, 761862224u, 5113}, Pin{19, 2659619996u, 5109},
          Pin{38, 1533591382u, 5115}, Pin{63, 4125291006u, 5115}})
        check_pin(beidou::generate_b3i_code(p.prn), p);
}

// ---- BeiDou B2b-I (BDS-SIS-ICD-B2b-1.0, 3.2) --------------------------------------------------

namespace {

// G2 start values per PRN (ICD Table 3-2).
constexpr uint32_t B2B_G2_START[63] = {
    0b1000000100101, 0b1000000110100, 0b1000010101101, 0b1000101001111, 0b1000101010101,
    0b1000110101110, 0b1000111101110, 0b1000111111011, 0b1001100101001, 0b1001111011010,
    0b1010000110101, 0b1010001000100, 0b1010001010101, 0b1010001011011, 0b1010001011100,
    0b1010010100011, 0b1010011110111, 0b1010100000001, 0b1010100111110, 0b1010110101011,
    0b1010110110001, 0b1011001010011, 0b1011001100010, 0b1011010011000, 0b1011010110110,
    0b1011011110010, 0b1011011111111, 0b1011100010010, 0b1011100111100, 0b1011110100001,
    0b1011111001000, 0b1011111010100, 0b1011111101011, 0b1011111110011, 0b1100001010001,
    0b1100010010100, 0b1100010110111, 0b1100100010001, 0b1100100011001, 0b1100110101011,
    0b1100110110001, 0b1100111010010, 0b1101001010101, 0b1101001110100, 0b1101011001011,
    0b1101101010111, 0b1110000110100, 0b1110010000011, 0b1110010001011, 0b1110010100011,
    0b1110010101000, 0b1110100111011, 0b1110110010111, 0b1111001001000, 0b1111010010100,
    0b1111010011001, 0b1111011011010, 0b1111011111000, 0b1111011111111, 0b1111110110101,
    0b1111110111101, 0b0101110000101, 0b0101100111011,
};

// G1 from all-ones, truncated at 8190 chips and restarted; G2 from the per-PRN start.
chips b2b_reference(int prn) {
    const int n = beidou::B2B_CODE_LENGTH;
    chips g1 = lfsr(8190, 0x1FFFu, 0b1000000011001u, 13);
    g1.insert(g1.end(), g1.begin(), g1.begin() + (n - 8190));
    return product(g1, lfsr(n, B2B_G2_START[prn - 1], 0b0011010010011u, 13));
}

} // namespace

BOOST_AUTO_TEST_CASE(b2b_matches_icd_lfsr) {
    for (int prn = 1; prn <= 63; ++prn)
        BOOST_TEST_CONTEXT("PRN " << prn) {
            BOOST_CHECK(vec(beidou::generate_b2bi_code(prn)) == b2b_reference(prn));
        }
}

BOOST_AUTO_TEST_CASE(b2b_fingerprints) {
    for (const Pin& p :
         {Pin{1, 0x141E0447u, 5161}, Pin{19, 0x2B36A621u, 5212}, Pin{20, 0x7470642Cu, 5101},
          Pin{30, 0x1E423FBDu, 5092}, Pin{45, 0x64B214FCu, 5054}, Pin{63, 0xFC033B9Du, 5026}})
        check_pin(beidou::generate_b2bi_code(p.prn), p);
}

BOOST_AUTO_TEST_CASE(b2b_invalid_prn_throws) {
    BOOST_CHECK_THROW(beidou::generate_b2bi_code(0), std::out_of_range);
    BOOST_CHECK_THROW(beidou::generate_b2bi_code(64), std::out_of_range);
}

// ---- Galileo E5b (Galileo OS SIS ICD 2.1, 3.4 and Annex C) ------------------------------------

namespace {

// X2 start values (Annex C), bit-reversed into the lfsr() convention.
constexpr uint32_t E5BI_X2_START[50] = {
    0x025C, 0x390D, 0x1540, 0x1B9E, 0x2386, 0x01A8, 0x3EB0, 0x320D, 0x2AF0, 0x3E61,
    0x0BC8, 0x26FD, 0x0163, 0x0F87, 0x0B2C, 0x1F7C, 0x264B, 0x35C2, 0x2DE0, 0x3F0D,
    0x0972, 0x3EB2, 0x2C97, 0x1521, 0x2967, 0x0B75, 0x3031, 0x354B, 0x3EC8, 0x3FE3,
    0x129D, 0x3FC9, 0x2F8F, 0x2F1B, 0x259B, 0x0E9A, 0x363C, 0x1C42, 0x1B37, 0x36A8,
    0x25D4, 0x2283, 0x0406, 0x1FAB, 0x1AC3, 0x363F, 0x120D, 0x07F7, 0x076C, 0x3C0A,
};
constexpr uint32_t E5BQ_X2_START[50] = {
    0x26D8, 0x318C, 0x12D5, 0x27D9, 0x3420, 0x2E4F, 0x05FE, 0x29E4, 0x281A, 0x019F,
    0x2D83, 0x3E41, 0x2338, 0x1373, 0x199D, 0x39B4, 0x1D28, 0x3403, 0x12C0, 0x23E2,
    0x3BED, 0x080F, 0x34E3, 0x137C, 0x0471, 0x0E81, 0x1352, 0x18E2, 0x3187, 0x2512,
    0x0335, 0x2B7E, 0x0DCB, 0x0651, 0x1981, 0x13D2, 0x195F, 0x09CE, 0x0E16, 0x2735,
    0x1975, 0x3D89, 0x1EC4, 0x1DCE, 0x2F04, 0x1A68, 0x18F2, 0x241F, 0x211D, 0x0A13,
};

// X1 polynomial 0o64021; X2 0o51445 (E5b-I) or 0o43143 (E5b-Q), as bit-reversed taps.
chips e5b_reference(int prn, bool pilot) {
    const int n = galileo::E5B_CODE_LENGTH;
    return product(lfsr(n, 0x3FFFu, 0x040Bu, 14),
                   pilot ? lfsr(n, E5BQ_X2_START[prn - 1], 0x2331u, 14)
                         : lfsr(n, E5BI_X2_START[prn - 1], 0x1265u, 14));
}

// A secondary as the ICD's hex (MSB-first, chip -1 -> bit 1, upper case).
template<class C>
std::string hex(const C& sec) {
    std::string s;
    for (size_t i = 0; i < sec.size(); i += 4)
        s.push_back("0123456789ABCDEF"[bits(sec, (int)i, (int)i + 4)]);
    return s;
}

} // namespace

BOOST_AUTO_TEST_CASE(e5b_matches_icd_lfsr) {
    for (int prn = 1; prn <= 50; ++prn)
        BOOST_TEST_CONTEXT("PRN " << prn) {
            BOOST_CHECK(vec(galileo::generate_e5bi_code(prn)) == e5b_reference(prn, false));
            BOOST_CHECK(vec(galileo::generate_e5bq_code(prn)) == e5b_reference(prn, true));
        }
}

BOOST_AUTO_TEST_CASE(e5b_fingerprints) {
    for (const Pin& p : {Pin{1, 858306990u, 5157}, Pin{19, 3597122107u, 5143},
                         Pin{25, 1377709193u, 5093}, Pin{50, 2948600139u, 5155}})
        check_pin(galileo::generate_e5bi_code(p.prn), p);
    for (const Pin& p : {Pin{1, 3178291707u, 5141}, Pin{19, 19817131u, 5131},
                         Pin{25, 194131014u, 5129}, Pin{50, 4058147432u, 5089}})
        check_pin(galileo::generate_e5bq_code(p.prn), p);
}

// E5b-Q CS100 secondaries are CS100 codes 51..100 (Annex C): distinct, balanced, mutually
// near-orthogonal, and disjoint from E5a-Q's codes 1..50. For +-1 length-100 sequences the
// cross-correlation sd is 10, so 50 separates a near-duplicate from the ~3.5 sd extreme.
BOOST_AUTO_TEST_CASE(e5bq_cs100_structure) {
    std::vector<chips> b, a;
    for (int prn = 1; prn <= 50; ++prn) {
        b.push_back(vec(galileo::e5bq_secondary(prn)));
        a.push_back(vec(galileo::e5aq_secondary(prn)));
    }
    BOOST_CHECK_EQUAL(std::set<chips>(b.begin(), b.end()).size(), 50u);
    for (const chips& x : b)
        for (const chips& y : a)
            BOOST_CHECK(x != y);
    int worst = 0;
    for (int i = 0; i < 50; ++i) {
        const int ones = (int)std::count(b[i].begin(), b[i].end(), (int8_t)-1);
        BOOST_TEST_CONTEXT("PRN " << i + 1) {
            BOOST_CHECK_GE(ones, 45);
            BOOST_CHECK_LE(ones, 55);
        }
        for (int j = i + 1; j < 50; ++j)
            worst = std::max(worst, std::abs(balance(product(b[i], b[j]))));
    }
    BOOST_CHECK_LE(worst, 50);
}

// Regression pins of the E5b-Q CS100 table: CRC-32 of all 50 hex strings, and per PRN the
// CRC-32 of the 100-bit string (bit 1 = chip -1) with its count of ones.
BOOST_AUTO_TEST_CASE(e5bq_cs100_fingerprints) {
    std::string all;
    for (int prn = 1; prn <= 50; ++prn)
        all += hex(galileo::e5bq_secondary(prn));
    BOOST_CHECK_EQUAL(crc32(all), 0xC19C50ABu);
    for (const Pin& p :
         {Pin{1, 0x88582830u, 54}, Pin{7, 0x6976BBA6u, 54}, Pin{13, 0x9C50C1B6u, 53},
          Pin{19, 0xBF89A421u, 53}, Pin{25, 0xCDC2E950u, 54}, Pin{29, 0xB65E472Du, 54},
          Pin{33, 0xF83BFB17u, 54}, Pin{50, 0x1DD70A1Bu, 48}}) {
        const auto sec = galileo::e5bq_secondary(p.prn);
        BOOST_TEST_CONTEXT("PRN " << p.prn) {
            BOOST_CHECK_EQUAL(crc32(text(sec, '0', '1')), p.crc);
            BOOST_CHECK_EQUAL((int)std::count(sec.begin(), sec.end(), (int8_t)-1), p.pop);
        }
    }
}

BOOST_AUTO_TEST_CASE(e5b_invalid_prn_throws) {
    BOOST_CHECK_THROW(galileo::generate_e5bi_code(0), std::out_of_range);
    BOOST_CHECK_THROW(galileo::generate_e5bi_code(51), std::out_of_range);
    BOOST_CHECK_THROW(galileo::generate_e5bq_code(0), std::out_of_range);
    BOOST_CHECK_THROW(galileo::generate_e5bq_code(51), std::out_of_range);
    BOOST_CHECK_THROW(galileo::e5bq_secondary(0), std::out_of_range);
    BOOST_CHECK_THROW(galileo::e5bq_secondary(51), std::out_of_range);
}

// ---- Galileo E6 (Galileo E6-B/C Codes Technical Note, Issue 1) --------------------------------

// Each 1279-char hex entry holds 5116 bits for 5115 chips; with the padding bit dropped every
// primary has 2558 chips +1 and 2557 -1. Taking 5116 bits makes every sum +2.
BOOST_AUTO_TEST_CASE(e6_padding_balance_and_distinct) {
    for (int prn = 1; prn <= 50; ++prn)
        BOOST_TEST_CONTEXT("PRN " << prn) {
            BOOST_CHECK_EQUAL(balance(galileo::generate_e6b_code(prn)), 1);
            BOOST_CHECK_EQUAL(balance(galileo::generate_e6c_code(prn)), 1);
        }
    BOOST_CHECK_EQUAL(distinct(galileo::generate_e6b_code, 1, 50).size(), 50u);
    BOOST_CHECK_EQUAL(distinct(galileo::generate_e6c_code, 1, 50).size(), 50u);
    BOOST_CHECK_EQUAL(distinct(galileo::generate_e6c_secondary, 1, 50).size(), 50u);
}

BOOST_AUTO_TEST_CASE(e6_fingerprints) {
    for (const Pin& p : {Pin{1, 205759734u, 2558}, Pin{7, 2199043268u, 2558},
                         Pin{19, 3558976337u, 2558}, Pin{36, 2264841301u, 2558}})
        check_pin(galileo::generate_e6b_code(p.prn), p);
    for (const Pin& p : {Pin{1, 578628357u, 2558}, Pin{7, 1079021178u, 2558},
                         Pin{19, 4085486462u, 2558}, Pin{36, 1506237582u, 2558}})
        check_pin(galileo::generate_e6c_code(p.prn), p);
    for (const Pin& p : {Pin{1, 4688809u, 46}, Pin{7, 2603738921u, 48}, Pin{19, 429929171u, 54},
                         Pin{36, 2647661557u, 53}})
        check_pin(galileo::generate_e6c_secondary(p.prn), p);
}

// ---- GLONASS C/A (GLONASS ICD Edition 5.1, 3.3.2.2) -------------------------------------------

namespace {

// 9-stage register from all-ones: output stage 7 (bit 2), feedback stages 5 and 9 (bits 4, 0).
chips glonass_ca_reference() {
    uint32_t r = 0x1FFu;
    chips out;
    for (int i = 0; i < glonass::CA_CODE_LENGTH; ++i) {
        out.push_back(((r >> 2) & 1u) ? -1 : 1);
        const uint32_t fb = (r ^ (r >> 4)) & 1u;
        r = (fb << 8) | (r >> 1);
    }
    return out;
}

} // namespace

BOOST_AUTO_TEST_CASE(glonass_ca_matches_icd_lfsr) {
    BOOST_CHECK(vec(glonass::ca_code()) == glonass_ca_reference());
}

// An m-sequence: 256 logic ones (balance -1), periodic autocorrelation exactly -1 at all 510
// non-zero shifts, and one circular run of 9.
BOOST_AUTO_TEST_CASE(glonass_ca_m_sequence) {
    const auto& c = glonass::ca_code();
    const int n = glonass::CA_CODE_LENGTH;
    BOOST_CHECK_EQUAL(balance(c), -1);
    for (int s = 1; s < n; ++s) {
        int acc = 0;
        for (int i = 0; i < n; ++i)
            acc += c[(size_t)i] * c[(size_t)((i + s) % n)];
        BOOST_TEST_CONTEXT("shift " << s) {
            BOOST_CHECK_EQUAL(acc, -1);
        }
    }
    int longest = 0, run = 1;
    for (int i = 1; i < 2 * n; ++i) {
        run = (c[(size_t)(i % n)] == c[(size_t)((i - 1) % n)]) ? run + 1 : 1;
        longest = std::max(longest, run);
    }
    BOOST_CHECK_EQUAL(longest, 9);
}

BOOST_AUTO_TEST_CASE(glonass_ca_fingerprint) {
    check_pin(glonass::ca_code(), Pin{0, 0x36C5959Fu, 255});
}

// L2 FDMA carriers 1246 MHz + k * 437.5 kHz (ICD 3.3.1.1): k = -7 and +6.
BOOST_AUTO_TEST_CASE(glonass_l2of_frequency_plan) {
    BOOST_CHECK_EQUAL(glonass::l2of_carrier_hz(-7), 1242.9375e6);
    BOOST_CHECK_EQUAL(glonass::l2of_carrier_hz(6), 1248.625e6);
}

// ---- GPS L1C-D (IS-GPS-800, 3.2.2.1) ----------------------------------------------------------

namespace {

// Weil index w and insertion index p per PRN (IS-GPS-800 Table 3.2-2).
constexpr int L1CD_WEIL[32] = {5097, 5110, 5079, 4403, 4121, 5043, 5042, 5104, 4940, 5035, 4372,
                               5064, 5084, 5048, 4950, 5019, 5076, 3736, 4993, 5060, 5061, 5096,
                               4983, 4783, 4991, 4815, 4443, 4769, 4879, 4894, 4985, 5056};
constexpr int L1CD_INS[32] = {181,  359, 72,  1110, 1480, 5034, 4622, 1,    4547, 826, 6284,
                              4195, 368, 1,   4796, 523,  151,  713,  9850, 5734, 34,  6142,
                              190,  644, 467, 5384, 801,  594,  4450, 9437, 4307, 5906};

// Legendre sequence of length 10223, Weil code L(t) L(t+w), "0110100" inserted at p.
chips l1cd_reference(int prn) {
    const int nl = 10223, n = gps::L1C_CODE_LENGTH;
    chips L((size_t)nl, 1);
    for (int i = 1; i < nl; ++i)
        L[(size_t)((int64_t)i * i % nl)] = -1;
    const int w = L1CD_WEIL[prn - 1], p = L1CD_INS[prn - 1];
    const int8_t ins[7] = {1, -1, -1, 1, -1, 1, 1};
    chips out((size_t)n);
    for (int t = 0; t < n; ++t) {
        if (t >= p - 1 && t < p + 6) {
            out[(size_t)t] = ins[t - p + 1];
        } else {
            const int u = t < p - 1 ? t : t - 7;
            out[(size_t)t] = (int8_t)(L[(size_t)u] * L[(size_t)((u + w) % nl)]);
        }
    }
    return out;
}

} // namespace

BOOST_AUTO_TEST_CASE(l1cd_matches_weil_construction) {
    for (int prn = 1; prn <= 32; ++prn)
        BOOST_TEST_CONTEXT("PRN " << prn) {
            BOOST_CHECK(vec(gps::generate_l1cd_code(prn)) == l1cd_reference(prn));
        }
}

BOOST_AUTO_TEST_CASE(l1cd_fingerprints) {
    for (const Pin& p : {Pin{1, 29149742u, 5115}, Pin{7, 1054620445u, 5115},
                         Pin{19, 4184466511u, 5115}, Pin{32, 3058363443u, 5115}})
        check_pin(gps::generate_l1cd_code(p.prn), p);
}

BOOST_AUTO_TEST_CASE(l1cd_invalid_prn_throws) {
    BOOST_CHECK_THROW(gps::generate_l1cd_code(0), std::out_of_range);
    BOOST_CHECK_THROW(gps::generate_l1cd_code(33), std::out_of_range);
}

// ---- GLONASS L3OC (GLONASS CDMA ICD L3, Edition 1.0, 5.2) -------------------------------------

namespace {

// DC1: 14 stages from 00110100111000; DC2/DC3: 7 stages from index (data) or index + 64 (pilot).
chips l3oc_dc1() {
    return lfsr(glonass::L3OC_CODE_LENGTH, 0b00110100111000u, 0b00010001000011u, 14);
}

chips l3oc_reference(int prn, bool pilot) {
    return product(l3oc_dc1(), lfsr(glonass::L3OC_CODE_LENGTH, (uint32_t)prn + (pilot ? 64u : 0u),
                                    0b0000011u, 7));
}

} // namespace

BOOST_AUTO_TEST_CASE(l3oc_matches_icd_lfsr) {
    for (int prn = 1; prn <= 63; ++prn)
        BOOST_TEST_CONTEXT("index " << prn) {
            BOOST_CHECK(vec(glonass::generate_l3ocd_code(prn)) == l3oc_reference(prn, false));
            BOOST_CHECK(vec(glonass::generate_l3ocp_code(prn)) == l3oc_reference(prn, true));
        }
}

// Index 0 seeds the short register with zeros, so the code would be DC1 itself: the range
// check is load-bearing.
BOOST_AUTO_TEST_CASE(l3oc_index0_is_dc1_and_throws) {
    BOOST_CHECK(l3oc_reference(0, false) == l3oc_dc1());
    BOOST_CHECK_THROW(glonass::generate_l3ocd_code(0), std::out_of_range);
    BOOST_CHECK_THROW(glonass::generate_l3ocd_code(64), std::out_of_range);
    BOOST_CHECK_THROW(glonass::generate_l3ocp_code(0), std::out_of_range);
    BOOST_CHECK_THROW(glonass::generate_l3ocp_code(64), std::out_of_range);
}

BOOST_AUTO_TEST_CASE(l3oc_distinct_and_balanced) {
    std::set<chips> all = distinct(glonass::generate_l3ocd_code, 1, 63);
    const std::set<chips> p = distinct(glonass::generate_l3ocp_code, 1, 63);
    all.insert(p.begin(), p.end());
    BOOST_CHECK_EQUAL(all.size(), 126u);
    for (const chips& c : all)
        BOOST_CHECK_LE(std::abs(balance(c)), 600);
}

// Worst circular autocorrelation sidelobe of L3OCd index 1 below -20 dB (|r| < 1023 of 10230).
BOOST_AUTO_TEST_CASE(l3oc_autocorrelation_sidelobes) {
    const auto c = glonass::generate_l3ocd_code(1);
    const int n = glonass::L3OC_CODE_LENGTH;
    int worst = 0;
    for (int s = 1; s < n; ++s) {
        int acc = 0;
        for (int i = 0, j = s; i < n; ++i, j = (j + 1 == n) ? 0 : j + 1)
            acc += c[(size_t)i] * c[(size_t)j];
        worst = std::max(worst, std::abs(acc));
    }
    BOOST_CHECK_LT(worst, n / 10);
}

BOOST_AUTO_TEST_CASE(l3oc_fingerprints) {
    for (const Pin& p : {Pin{1, 0x05D98A18u, 5094}, Pin{7, 0x901857C4u, 5200},
                         Pin{19, 0xC8AD7D00u, 5074}, Pin{63, 0x5BFF8816u, 5034}})
        check_pin(glonass::generate_l3ocd_code(p.prn), p);
    for (const Pin& p : {Pin{1, 0x78F17598u, 5095}, Pin{7, 0xED30A844u, 5103},
                         Pin{19, 0xB5858280u, 5177}, Pin{63, 0x26D77796u, 5129}})
        check_pin(glonass::generate_l3ocp_code(p.prn), p);
}

// Data: Barker-5 00010; pilot: NH10 0000110101.
BOOST_AUTO_TEST_CASE(l3oc_secondaries) {
    BOOST_CHECK_EQUAL(bits(glonass::L3OC_BC5, 0, 5), 0x02u);
    BOOST_CHECK_EQUAL(bits(glonass::L3OC_NH10, 0, 10), 0x035u);
}

// ---- GLONASS L2OC-p (GLONASS CDMA ICD L2, Edition 1.0) ----------------------------------------

// Each L3OC-p base chip c becomes [0, 0, +c, -c] (BOC(1,1) plus data/pilot TDM).
BOOST_AUTO_TEST_CASE(l2ocp_expands_l3ocp) {
    for (int prn = 1; prn <= 63; ++prn) {
        const chips c = glonass::generate_l2ocp_code(prn);
        const chips base = l3oc_reference(prn, true);
        chips want;
        for (int8_t b : base)
            want.insert(want.end(), {0, 0, b, (int8_t)-b});
        BOOST_TEST_CONTEXT("index " << prn) {
            BOOST_CHECK_EQUAL(c.size(), (size_t)glonass::L2OC_CODE_LENGTH);
            BOOST_CHECK(c == want);
        }
    }
    BOOST_CHECK_EQUAL(distinct(glonass::generate_l2ocp_code, 1, 63).size(), 63u);
}

BOOST_AUTO_TEST_CASE(l2ocp_oc2_secondary) {
    const std::array<int8_t, 50> ref = {
        1, 1, -1, 1,  -1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1,  1,  1, -1, -1, 1,  1, 1, 1, -1, 1,
        1, 1, -1, -1, 1,  -1, 1, 1,  1, 1,  1,  1,  -1, 1,  -1, -1, 1, 1,  1,  -1, 1, 1, 1, -1, 1};
    BOOST_CHECK(glonass::L2OC_OC2 == ref);
}

// CRC-32 of the "+-0" text; a quarter of the 40920 chips are +1.
BOOST_AUTO_TEST_CASE(l2ocp_fingerprints) {
    for (const Pin& p : {Pin{1, 0x802F373Eu, 10230}, Pin{7, 0xE848631Eu, 10230},
                         Pin{19, 0x52943633u, 10230}, Pin{63, 0xC5622044u, 10230}}) {
        const chips c = glonass::generate_l2ocp_code(p.prn);
        BOOST_TEST_CONTEXT("index " << p.prn) {
            BOOST_CHECK_EQUAL(crc32(text(c, '+', '-')), p.crc);
            BOOST_CHECK_EQUAL(count_plus(c), p.pop);
        }
    }
}

BOOST_AUTO_TEST_CASE(l2ocp_invalid_prn_throws) {
    BOOST_CHECK_THROW(glonass::generate_l2ocp_code(0), std::out_of_range);
    BOOST_CHECK_THROW(glonass::generate_l2ocp_code(64), std::out_of_range);
}

// ---- Whole-code regression pins: B1C, B2a, E5a ------------------------------------------------

// BDS-SIS-ICD-B1C-1.0, 5.2: Weil primaries (pilot, data) and the pilot's 1800-chip secondary.
BOOST_AUTO_TEST_CASE(b1c_whole_code_fingerprints) {
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b1cp_code(1)), 0x799669812816FD95ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b1cp_code(19)), 0xCD64A0C11B77C325ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b1cp_code(63)), 0x383B5E84A2E4FBD1ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b1cd_code(1)), 0x0292A161430FCB19ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b1cd_code(19)), 0xC318012A767B20F9ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b1cd_code(63)), 0xF281A246AD5DE855ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b1cp_secondary(1)), 0x34D008BE13F2E4A5ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b1cp_secondary(19)), 0x8E921F67C7EEA2BBull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b1cp_secondary(63)), 0x84E313B1BFFB45D1ull);
}

// BDS-SIS-ICD-B2a-1.0, 3.2: LFSR primaries (pilot, data) and the pilot's 100-chip secondary.
BOOST_AUTO_TEST_CASE(b2a_whole_code_fingerprints) {
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b2ap_code(1)), 0xAD3F65878B7A5875ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b2ap_code(19)), 0x48A22B7BCB5277E5ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b2ap_code(63)), 0x42623C4F1A96E0CBull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b2ad_code(1)), 0xB7947B10554D2083ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b2ad_code(19)), 0x9C97326D56F3AE8Bull);
    BOOST_CHECK_EQUAL(fnv64(beidou::generate_b2ad_code(63)), 0xF1E8715C03CA2733ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::b2ap_secondary(1)), 0xD6DA57CACDE50205ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::b2ap_secondary(19)), 0x8745C6F1CBDD41A5ull);
    BOOST_CHECK_EQUAL(fnv64(beidou::b2ap_secondary(63)), 0x3B2DC0B4F32836E3ull);
}

// Galileo OS SIS ICD 2.1, 3.4 and Annex C: E5a-I, E5a-Q and the E5a-Q CS100 secondary.
BOOST_AUTO_TEST_CASE(e5a_whole_code_fingerprints) {
    BOOST_CHECK_EQUAL(fnv64(galileo::generate_e5ai_code(1)), 0xAEFBDABAC7EF46FFull);
    BOOST_CHECK_EQUAL(fnv64(galileo::generate_e5ai_code(19)), 0x0831B1247856F9D5ull);
    BOOST_CHECK_EQUAL(fnv64(galileo::generate_e5ai_code(50)), 0x9FA865FB7658B8D5ull);
    BOOST_CHECK_EQUAL(fnv64(galileo::generate_e5aq_code(1)), 0x350070918665D383ull);
    BOOST_CHECK_EQUAL(fnv64(galileo::generate_e5aq_code(19)), 0xBFE55998FC0C1AF9ull);
    BOOST_CHECK_EQUAL(fnv64(galileo::generate_e5aq_code(50)), 0x87711D5B0C1DAEB5ull);
    BOOST_CHECK_EQUAL(fnv64(galileo::e5aq_secondary(1)), 0x1AE24013D72F86B1ull);
    BOOST_CHECK_EQUAL(fnv64(galileo::e5aq_secondary(19)), 0xAE6590576A14FF1Dull);
    BOOST_CHECK_EQUAL(fnv64(galileo::e5aq_secondary(50)), 0xB1F44446CFD909CBull);
}

BOOST_AUTO_TEST_CASE(b1c_b2a_e5a_invalid_prn_throws) {
    BOOST_CHECK_THROW(beidou::generate_b1cp_code(0), std::out_of_range);
    BOOST_CHECK_THROW(beidou::generate_b1cd_code(64), std::out_of_range);
    BOOST_CHECK_THROW(beidou::generate_b2ap_code(0), std::out_of_range);
    BOOST_CHECK_THROW(beidou::generate_b2ad_code(64), std::out_of_range);
    BOOST_CHECK_THROW(beidou::b2ap_secondary(64), std::out_of_range);
    BOOST_CHECK_THROW(galileo::generate_e5ai_code(0), std::out_of_range);
    BOOST_CHECK_THROW(galileo::generate_e5aq_code(51), std::out_of_range);
    BOOST_CHECK_THROW(galileo::e5aq_secondary(51), std::out_of_range);
}
