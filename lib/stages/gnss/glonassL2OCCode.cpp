#include "glonassL2OCCode.hpp"

#include "glonassL3OCCode.hpp" // the base ranging code is L3OC-p's, verbatim

#include <stdexcept>
#include <string>

namespace glonass {

std::vector<int8_t> generate_l2ocp_code(int prn) {
    if (prn < 1 || prn > 63)
        throw std::out_of_range("generate_l2ocp_code: code index must be 1..63, got "
                                + std::to_string(prn));
    const std::array<int8_t, L3OC_CODE_LENGTH> base = generate_l3ocp_code(prn);

    // Each base chip c becomes [0, 0, c, -c]: the data component's TDM slots, then the BOC(1,1)
    // half-cycles of the pilot.
    static constexpr int8_t SUB[L2OC_SUBCARRIER] = {0, 0, 1, -1};
    std::vector<int8_t> code;
    code.reserve(L2OC_CODE_LENGTH);
    for (int i = 0; i < L2OC_BASE_LENGTH; ++i)
        for (int s = 0; s < L2OC_SUBCARRIER; ++s)
            code.push_back(static_cast<int8_t>(base[(size_t)i] * SUB[s]));
    return code;
}

std::vector<int8_t> generate_l2csi_code(int prn) {
    if (prn < 1 || prn > 63)
        throw std::out_of_range("generate_l2csi_code: code index must be 1..63, got "
                                + std::to_string(prn));
    // Each register emits its low bit, shifts right and loads the parity of its tapped bits into
    // bit 9, as glonassL3OCCode's do; logic 0 -> +1.
    uint32_t r1 = 0x0C8, r2 = (uint32_t)prn;
    static constexpr int8_t SUB[L2OC_SUBCARRIER] = {1, 1, 0, 0};
    std::vector<int8_t> code;
    code.reserve(L2CSI_CODE_LENGTH);
    for (int i = 0; i < L2CSI_BASE_LENGTH; ++i) {
        const int8_t c = ((r1 ^ r2) & 1u) ? -1 : +1;
        r1 = ((uint32_t)__builtin_parity(r1 & 0x009u) << 9) | (r1 >> 1);
        r2 = ((uint32_t)__builtin_parity(r2 & 0x08Bu) << 9) | (r2 >> 1);
        for (int s = 0; s < L2OC_SUBCARRIER; ++s)
            code.push_back(static_cast<int8_t>(c * SUB[s]));
    }
    return code;
}

// PocketSDR G2OCP_OC2: one chip per 20 ms primary period, 1 s cycle.
const std::array<int8_t, L2OC_OC2_LENGTH> L2OC_OC2 = {
    1, 1, -1, 1,  -1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1,  1,  1, -1, -1, 1,  1, 1, 1, -1, 1,
    1, 1, -1, -1, 1,  -1, 1, 1,  1, 1,  1,  1,  -1, 1,  -1, -1, 1, 1,  1,  -1, 1, 1, 1, -1, 1,
};

} // namespace glonass
