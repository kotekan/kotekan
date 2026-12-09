#include "gnssMirrorRecord.hpp"

#include <cmath>   // for sqrt
#include <cstring> // for memcpy

namespace gnss {

namespace {

template<typename T>
void put(std::vector<uint8_t>& out, T v) {
    uint8_t b[sizeof(T)];
    std::memcpy(b, &v, sizeof(T)); // the hosts are little-endian (x86-64, aarch64)
    out.insert(out.end(), b, b + sizeof(T));
}

uint8_t code(float v, float threshold) {
    if (v < 0)
        return v < -threshold ? 0 : 1;
    return v < threshold ? 2 : 3;
}

// Byte offsets from the record's start, its length prefix.
constexpr size_t SEQ_AT = 4 + 4 + 2 + 2;
constexpr size_t T_OUT_AT = 4 + MIRR_HEADER_BYTES - 8;

} // namespace

float mirr_quantize(const std::complex<float>* x, size_t n, uint8_t* out) {
    double p = 0;
    for (size_t k = 0; k < n; ++k)
        p += std::norm(x[k]);
    const float rms = n ? (float)std::sqrt(p / (2.0 * (double)n)) : 0.0f;
    for (size_t k = 0; k < n; k += 2) {
        uint8_t b = (uint8_t)(code(x[k].real(), rms) | code(x[k].imag(), rms) << 2);
        if (k + 1 < n)
            b |= (uint8_t)((code(x[k + 1].real(), rms) | code(x[k + 1].imag(), rms) << 2) << 4);
        out[k / 2] = b;
    }
    return rms / 2;
}

void mirr_dequantize(const uint8_t* in, size_t n, float scale, std::complex<float>* x) {
    for (size_t k = 0; k < n; ++k) {
        const uint8_t nib = (uint8_t)(in[k / 2] >> (4 * (k % 2)));
        x[k] = {(float)(2 * (nib & 3) - 3) * scale, (float)(2 * (nib >> 2 & 3) - 3) * scale};
    }
}

std::vector<uint8_t> mirr_record(int64_t gpst_ns, int64_t period_ns, uint16_t first_freq_id,
                                 uint16_t n_chan, uint32_t n_samp,
                                 const std::complex<float>* data) {
    const int64_t gpst_s = gpst_ns / 2'000'000'000 * 2;
    const int64_t rem = gpst_ns - gpst_s * 1'000'000'000;
    const size_t chan_bytes = (n_samp + 1) / 2;
    const uint32_t len = (uint32_t)(MIRR_HEADER_BYTES + 4 * (size_t)n_chan + n_chan * chan_bytes);
    std::vector<uint8_t> out;
    out.reserve(4 + len);
    put<uint32_t>(out, len);
    put<uint32_t>(out, MIRR_MAGIC);
    put<uint16_t>(out, 1);
    put<uint16_t>(out, 0);
    put<uint32_t>(out, 0);
    put<int64_t>(out, gpst_s);
    put<int64_t>(out, rem / period_ns);
    put<int32_t>(out, (int32_t)(rem % period_ns));
    put<uint16_t>(out, first_freq_id);
    put<uint16_t>(out, n_chan);
    put<uint32_t>(out, n_samp);
    put<double>(out, 0.0);
    const size_t scales_at = out.size();
    out.resize(4 + len, 0);
    uint8_t* payload = out.data() + scales_at + 4 * (size_t)n_chan;
    for (size_t c = 0; c < n_chan; ++c) {
        const float s = mirr_quantize(data + c * (size_t)n_samp, n_samp, payload + c * chan_bytes);
        std::memcpy(out.data() + scales_at + 4 * c, &s, sizeof(float));
    }
    return out;
}

void mirr_stamp(std::vector<uint8_t>& record, uint32_t seq, double t_out) {
    std::memcpy(record.data() + SEQ_AT, &seq, sizeof(seq));
    std::memcpy(record.data() + T_OUT_AT, &t_out, sizeof(t_out));
}


std::vector<uint8_t> wbit_record(uint32_t seq, uint16_t prn, uint16_t week, uint16_t n_chips,
                                 int64_t j0, uint32_t n_samp, float code_offset_chips,
                                 float axis_cycles, const std::complex<float>* dumps) {
    double p = 0;
    for (size_t k = 0; k < n_samp; ++k)
        p += std::norm(dumps[k]);
    const float rms = n_samp ? (float)std::sqrt(p / (2.0 * (double)n_samp)) : 0.0f;
    const uint32_t len = (uint32_t)(WBIT_HEADER_BYTES + n_samp);
    std::vector<uint8_t> out;
    out.reserve(4 + len);
    put<uint32_t>(out, len);
    put<uint32_t>(out, WBIT_MAGIC);
    put<uint16_t>(out, 1);
    put<uint16_t>(out, 0);
    put<uint32_t>(out, seq);
    put<uint8_t>(out, 'G');
    put<uint8_t>(out, 1);
    put<uint16_t>(out, prn);
    put<uint16_t>(out, week);
    put<uint16_t>(out, n_chips);
    put<int64_t>(out, j0);
    put<uint32_t>(out, n_samp);
    put<float>(out, rms / 2);
    put<float>(out, code_offset_chips);
    put<float>(out, axis_cycles);
    put<double>(out, 0.0);
    for (size_t k = 0; k < n_samp; ++k)
        out.push_back((uint8_t)(code(dumps[k].real(), rms) | code(dumps[k].imag(), rms) << 2));
    return out;
}

void wbit_stamp(std::vector<uint8_t>& record, double t_out_gps) {
    std::memcpy(record.data() + 4 + WBIT_HEADER_BYTES - 8, &t_out_gps, sizeof(double));
}

} // namespace gnss
