#include "gpsPCode.hpp"

#include <initializer_list>
#include <stddef.h> // for size_t

namespace gps_p {

namespace {

// One short-cycled 12-stage register: @p init is the ICD's initial vector read as the first 12
// chips out (stage 12 first), @p taps the polynomial's exponents (the stages fed back into
// stage 1), @p cycle its length. Returns @p cycles of it, then its last chip @p hold times.
std::vector<uint8_t> reg_chips(const char* init, std::initializer_list<int> taps, int cycle,
                               int cycles, int64_t hold) {
    std::vector<uint8_t> one((size_t)cycle);
    uint8_t st[12]; // st[k] is stage k + 1
    for (int k = 0; k < 12; ++k)
        st[k] = (uint8_t)(init[11 - k] - '0');
    for (int n = 0; n < cycle; ++n) {
        one[(size_t)n] = st[11];
        uint8_t fb = 0;
        for (int t : taps)
            fb ^= st[t - 1];
        for (int k = 11; k > 0; --k)
            st[k] = st[k - 1];
        st[0] = fb;
    }
    std::vector<uint8_t> out;
    out.reserve((size_t)cycle * (size_t)cycles + (size_t)hold);
    for (int c = 0; c < cycles; ++c)
        out.insert(out.end(), one.begin(), one.end());
    out.insert(out.end(), (size_t)hold, one.back());
    return out;
}

std::vector<uint8_t> xor_of(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    std::vector<uint8_t> out(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        out[i] = a[i] ^ b[i];
    return out;
}

} // namespace

std::vector<uint8_t> x1_chips() {
    return xor_of(reg_chips("001001001000", {6, 8, 11, 12}, 4092, 3750, 0),
                  reg_chips("010101010100", {1, 2, 5, 8, 9, 10, 11, 12}, 4093, 3749, 343));
}

std::vector<uint8_t> x2_chips() {
    return xor_of(reg_chips("100100100101", {1, 3, 4, 5, 7, 8, 9, 10, 11, 12}, 4092, 3750, 37),
                  reg_chips("010101010100", {2, 3, 4, 8, 9, 12}, 4093, 3749, 343 + 37));
}

} // namespace gps_p
