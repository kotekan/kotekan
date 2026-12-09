#include "qzssL6Code.hpp"

#include <stdexcept> // for out_of_range

namespace qzss {

namespace {
// IS-QZSS-L6 Table 3.2.2-1: the 20-stage register's initial state per PRN 193..212, octal, bit k
// in stage k + 1 (shifting toward stage 20, which is the output).
constexpr uint32_t INIT[20] = {0255021,  0327455,  0531421,  0615350,  0635477,  01547457, 01715254,
                               01741247, 02322713, 02534561, 01142153, 01723711, 03672765, 0030404,
                               0000546,  01306224, 03642512, 0255043,  02020075, 03571777};

uint32_t init_state(int prn) {
    if (prn < L6_PRN_MIN || prn > L6_PRN_MAX)
        throw std::out_of_range("QZSS L6 PRN must be 193..212");
    return INIT[prn - L6_PRN_MIN];
}

// One shift of a Fibonacci register held as bits (bit k = stage k + 1): the stages move toward
// the last, and the feedback, the XOR of the tapped stages, enters stage 1.
uint32_t shift(uint32_t s, uint32_t taps, int n_stages) {
    const uint32_t fb = __builtin_parity(s & taps);
    return ((s << 1) | fb) & ((1u << n_stages) - 1);
}

constexpr uint32_t TAPS20 = (1u << 19) | (1u << 18) | (1u << 15) | (1u << 13); // 20, 19, 16, 14
constexpr uint32_t TAPS10 = (1u << 9) | (1u << 8) | (1u << 5) | (1u << 4) | (1u << 3) | (1u << 2);
} // namespace

std::vector<int8_t> generate_l6_code(int prn) {
    uint32_t a = init_state(prn);
    uint32_t b = (1u << 10) - 1;
    std::vector<int8_t> out(L6_CODE_LENGTH);
    for (int n = 0; n < L6_CODE_LENGTH; ++n) {
        const uint32_t bit = ((a >> 19) ^ (b >> 9)) & 1u;
        out[n] = bit ? -1 : 1;
        a = shift(a, TAPS20, 20);
        b = shift(b, TAPS10, 10);
    }
    return out;
}

uint32_t l6_end_state(int prn) {
    uint32_t a = init_state(prn);
    for (int n = 0; n < L6_CODE_LENGTH - 1; ++n)
        a = shift(a, TAPS20, 20);
    return a;
}

} // namespace qzss
