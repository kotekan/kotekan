#ifndef GNSS_PW_RECORD_HPP
#define GNSS_PW_RECORD_HPP

#include <cstring>
#include <stdint.h>
#include <string>
#include <vector>

/**
 * @file
 * @brief The WBIT record: one GPS satellite's W dumps from the independent receiver.
 *
 * PROVISIONAL: the layout below is the one proposed to the sender (2026-12-09); the sender's
 * definition in gnssMirrorRecord replaces it when it exists, and this parser follows.
 *
 * On the wire a u32 length, then the record, little-endian and packed:
 *   u32 magic 'WBIT', u16 version 1, u16 flags, u32 seq (per PRN), u8 sys, u8 sig, u16 prn,
 *   u16 week, u16 N (P chips per dump: 22), i64 j0 (the first dump's index in the week: it
 *   covers week chips [N j0, N j0 + N)), u32 n_samp, f32 scale, f32 code_offset_chips (what the
 *   sender added to its L2C-derived code phase; information), f32 axis_cycles (the P(Y)
 *   carrier's angle in the dumps' I/Q plane, mod half a cycle), f64 t_out (GPS s at sending),
 *   then n_samp dumps, one byte each: I's 2-bit code in bits 0-1 and Q's in bits 2-3, code c
 *   the level 2 c - 3.
 * The dump index is in the satellite's own code time, so no receiver clock enters.
 */
namespace gnss {
namespace pw {

constexpr uint32_t WBIT_MAGIC = 0x54494257; // "WBIT"
constexpr size_t WBIT_HEAD = 52;            // bytes of the record before the dumps

struct WbitHead {
    uint16_t version = 0, flags = 0;
    uint32_t seq = 0;
    uint8_t sys = 0, sig = 0;
    uint16_t prn = 0, week = 0, n_chips = 0;
    int64_t j0 = 0;
    uint32_t n_samp = 0;
    float scale = 0, code_offset_chips = 0, axis_cycles = 0;
    double t_out = 0;
};

/// The header of the record at @p p (@p len bytes, without the length word). Returns "" or why
/// it is not a WBIT record this parser takes.
inline std::string parse_wbit(const uint8_t* p, size_t len, WbitHead& h) {
    auto rd = [&](size_t at, void* out, size_t n) { std::memcpy(out, p + at, n); };
    if (len < WBIT_HEAD)
        return "short";
    uint32_t magic;
    rd(0, &magic, 4);
    if (magic != WBIT_MAGIC)
        return "magic";
    rd(4, &h.version, 2);
    rd(6, &h.flags, 2);
    rd(8, &h.seq, 4);
    h.sys = p[12];
    h.sig = p[13];
    rd(14, &h.prn, 2);
    rd(16, &h.week, 2);
    rd(18, &h.n_chips, 2);
    rd(20, &h.j0, 8);
    rd(28, &h.n_samp, 4);
    rd(32, &h.scale, 4);
    rd(36, &h.code_offset_chips, 4);
    rd(40, &h.axis_cycles, 4);
    if (h.version != 1)
        return "version " + std::to_string(h.version);
    if (len != WBIT_HEAD + (size_t)h.n_samp)
        return "length " + std::to_string(len) + " for " + std::to_string(h.n_samp) + " dumps";
    rd(44, &h.t_out, 8);
    return "";
}

/// The dumps of a parsed record at @p p into @p i and @p q (levels -3, -1, +1, +3).
inline void wbit_dumps(const uint8_t* p, const WbitHead& h, std::vector<int8_t>& i,
                       std::vector<int8_t>& q) {
    const uint8_t* d = p + WBIT_HEAD;
    i.resize(h.n_samp);
    q.resize(h.n_samp);
    for (uint32_t k = 0; k < h.n_samp; ++k) {
        i[k] = (int8_t)(2 * (int)(d[k] & 3) - 3);
        q[k] = (int8_t)(2 * (int)((d[k] >> 2) & 3) - 3);
    }
}

} // namespace pw
} // namespace gnss

#endif
