#include "gnssNavSym.hpp"

#include <algorithm> // for max
#include <cmath>     // for exp, log, log1p, sqrt, erfc, cyl_bessel_i
#include <cstring>   // for memcpy

namespace gnss {

namespace {

template<typename T>
void put(std::vector<uint8_t>& out, T v) {
    uint8_t b[sizeof(T)];
    std::memcpy(b, &v, sizeof(T)); // the hosts are little-endian (x86-64, aarch64)
    out.insert(out.end(), b, b + sizeof(T));
}

} // namespace

double csk_log_odds(double x, double s, int n_rival) {
    if (!(x > 0.0))
        return 0.0;
    s = std::max(s, 0.0);
    // ln I0(2 sqrt(s x)), by its asymptotic form where I0 would overflow
    const double z = 2.0 * std::sqrt(s * x);
    const double ln_i0 = z < 50.0 ? std::log(std::cyl_bessel_i(0.0, z))
                                  : z - 0.5 * std::log(2.0 * M_PI * z) + std::log1p(0.125 / z);
    const double f_s = 0.5 * std::erfc(-(x - s - 1.0) / std::sqrt(2.0 * (1.0 + 2.0 * s)));
    const double ln_odds_wrong = std::log((double)n_rival) + s - ln_i0
                                 + std::log(std::max(f_s, 1e-300)) - std::log1p(-std::exp(-x));
    return -ln_odds_wrong;
}

std::vector<uint8_t> nsym_record(uint32_t seq, char sys, uint8_t sig, uint16_t prn,
                                 uint32_t stream_id, bool resolved, int64_t sym0,
                                 const std::vector<int8_t>& signs, double t_dec, double t_out,
                                 double rx_utc_sym0, const std::vector<uint8_t>& values,
                                 const std::vector<uint8_t>& conf) {
    const size_t n = values.empty() ? signs.size() : values.size();
    const size_t n_val = values.size();
    const size_t n_conf = n > 0 && conf.size() == n ? n : 0;
    const uint32_t len = (uint32_t)(NSYM_HEADER_BYTES + (n + 7) / 8 + n_conf + n_val);
    std::vector<uint8_t> out;
    out.reserve(4 + len);
    put<uint32_t>(out, len);
    put<uint32_t>(out, NSYM_MAGIC);
    put<uint16_t>(out, 1);
    put<uint32_t>(out, seq);
    put<uint8_t>(out, (uint8_t)sys);
    put<uint8_t>(out, sig);
    put<uint16_t>(out, prn);
    put<uint32_t>(out, stream_id);
    put<uint16_t>(out, (uint16_t)((resolved ? 1 : 0) | (n_conf ? 2 : 0) | (n_val ? 4 : 0)));
    put<uint16_t>(out, (uint16_t)n);
    put<int64_t>(out, sym0);
    put<double>(out, t_dec);
    put<double>(out, t_out);
    put<double>(out, rx_utc_sym0);
    out.resize(4 + NSYM_HEADER_BYTES + (n + 7) / 8, 0);
    if (!n_val)
        for (size_t i = 0; i < n; ++i)
            if (signs[i] < 0)
                out[4 + NSYM_HEADER_BYTES + i / 8] |= (uint8_t)(1u << (i % 8));
    if (n_conf)
        out.insert(out.end(), conf.begin(), conf.end());
    if (n_val)
        out.insert(out.end(), values.begin(), values.end());
    return out;
}

} // namespace gnss
