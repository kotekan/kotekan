#include "glonassPCode.hpp"

namespace glonass {

const std::vector<int8_t>& p_code() {
    static const std::vector<int8_t> cached = [] {
        std::vector<int8_t> c((size_t)P_CODE_LENGTH);
        // Bit j holds s[n + j]. Each step emits bit 15 (s[n + 15]), then shifts right and loads
        // s[n + 25] = s[n + 22] ^ s[n] into bit 24. The all-ones seed is the 1 s reset.
        uint32_t r = 0x1FFFFFFu;
        for (long i = 0; i < P_CODE_LENGTH; ++i) {
            c[(size_t)i] = ((r >> 15) & 1u) ? -1 : +1; // logic 0 -> +1
            const uint32_t fb = ((r & 1u) ^ ((r >> 22) & 1u));
            r = (fb << 24) | (r >> 1);
        }
        return c;
    }();
    return cached;
}

} // namespace glonass
