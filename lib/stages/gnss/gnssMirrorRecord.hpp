/**
 * @file
 * @brief The mirror stream's MIRR records: GnssMirrorBand's mirror channels at 2 bits.
 */

#ifndef GNSS_MIRROR_RECORD_HPP
#define GNSS_MIRROR_RECORD_HPP

#include <complex> // for complex
#include <cstddef> // for size_t
#include <cstdint> // for int64_t, uint8_t, uint16_t, uint32_t
#include <vector>  // for vector

namespace gnss {

/**
 * One channel's @p n samples to 2 bits per component, (n + 1) / 2 bytes at @p out: sample k
 * in the low (k even) or high (k odd) nibble, I in its bits 0-1 and Q in bits 2-3, and an odd
 * n's last high nibble 0. Code c stands for (2c - 3) * scale, scale half the rms of a
 * component, so the thresholds are 0 and +-rms. Returns the scale (0 for a channel of zeros).
 */
float mirr_quantize(const std::complex<float>* x, size_t n, uint8_t* out);

/// The samples mirr_quantize's bytes stand for.
void mirr_dequantize(const uint8_t* in, size_t n, float scale, std::complex<float>* x);

/**
 * One MIRR v1 record with its u32 length prefix, little-endian and packed: u32 magic "MIRR",
 * u16 version, u16 flags (0), u32 seq, i64 gpst_s, i64 sample0, i32 offset_ns, u16
 * first_freq_id, u16 n_chan, u32 n_samp, f64 t_out (at byte 44, counting the prefix), then f32
 * scale per channel, then each channel's mirr_quantize bytes in turn. The first sample's GPS
 * time is gpst_s s + sample0 channel samples (@p period_ns each) + offset_ns, with gpst_s even
 * and offset_ns < period_ns. @p data is [channel][time]; seq and t_out are set by mirr_stamp.
 */
std::vector<uint8_t> mirr_record(int64_t gpst_ns, int64_t period_ns, uint16_t first_freq_id,
                                 uint16_t n_chan, uint32_t n_samp,
                                 const std::complex<float>* data);

/// Write a record's seq and t_out (host UTC, s) as it goes out.
void mirr_stamp(std::vector<uint8_t>& record, uint32_t seq, double t_out);

/// The MIRR header's length, without the length prefix.
constexpr size_t MIRR_HEADER_BYTES = 4 + 2 + 2 + 4 + 8 + 8 + 4 + 2 + 2 + 4 + 8;

constexpr uint32_t MIRR_MAGIC = 0x5252494D;

} // namespace gnss

#endif // GNSS_MIRROR_RECORD_HPP
