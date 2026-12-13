/**
 * @file
 * @brief The nav-symbol feed's rows and records: GnssNavSymbols' out_buf frames and the NSYM
 *        stream GnssNavSymbolSend writes.
 */

#ifndef GNSS_NAV_SYM_HPP
#define GNSS_NAV_SYM_HPP

#include <cmath>   // for round, log
#include <cstddef> // for size_t
#include <cstdint> // for int8_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t
#include <vector>  // for vector

namespace gnss {

/// Decisions a slot can add in one frame: a 1 ms record ends at most one symbol.
constexpr int NAV_SYM_MAX = 8;

/// A decision's confidence, the same for every signal: round(16 log10((1 - p) / p)) clamped to
/// 0..255, p the probability that the decision is wrong given what its producer measured. 0 is
/// a coin flip (or worse), 16 is p ~ 0.09, 255 is p < 1e-16; a consumer reads
/// p = 1 / (1 + 10^(conf / 16)). @p log_odds is ln((1 - p) / p): |LLR| for a binary decision.
inline uint8_t nav_conf(double log_odds) {
    const double c = std::round(16.0 * log_odds / std::log(10.0));
    if (!(c > 0.0))
        return 0;
    return c >= 255.0 ? 255 : (uint8_t)c;
}

/// The log odds ln((1 - p) / p) that a code shift keyed symbol's strongest rotation is the sent
/// one, for a detector that takes the strongest of @p n_rival + 1 noncoherent correlations whose
/// power on noise alone is exponential: @p x is the peak's power over the mean noise power, and
/// @p s the stream's mean symbol power over the same. The odds of a rival bin rather than the
/// sent one making a peak of x are n_rival f_n(x) F_s(x) / (f_s(x) F_n(x)), with f_n(x) = e^-x
/// and F_n(x) = 1 - e^-x on noise, and f_s(x) = e^-(x + s) I0(2 sqrt(s x)) for the sent bin (its
/// CDF F_s taken as normal, mean s + 1, variance 1 + 2 s).
double csk_log_odds(double x, double s, int n_rival);

/// One slot's newest decisions in a GnssNavSymbols out_buf frame. A frame is an int32 row
/// count, four bytes of padding, and that many rows.
struct NavSymRow {
    int32_t prn;
    int32_t n;         ///< decisions in sign, at most NAV_SYM_MAX
    int64_t first;     ///< the stream index of sign[0]
    int64_t stream_id; ///< the stream's start (t0) in ms
    double t0;     ///< the stream's start, host-labelled UTC: symbol k starts at t0 + k * sym_dt
    double sym_dt; ///< the symbol period on the receive-time grid, s
    double t_dec;  ///< host UTC when the decisions were made
    int8_t sign[NAV_SYM_MAX]; ///< +-1, the stream's open sign
    /// A code shift keyed signal's symbols (QZSS L6), 0..255, in place of sign; first is then
    /// the satellite-time index.
    uint8_t value[NAV_SYM_MAX];
    uint8_t conf[NAV_SYM_MAX]; ///< each decision's confidence (nav_conf)
};
static_assert(sizeof(NavSymRow) == 72, "NavSymRow should be 72 bytes");

/// Bytes of an out_buf frame for @p n_prn slots.
inline size_t nav_sym_frame_bytes(int n_prn) {
    return 8 + (size_t)n_prn * sizeof(NavSymRow);
}

/// A producer's output gate on a signal level @p db: on at @p on_db or above and, once @p on,
/// held until the level falls below @p on_db - @p hyst_db. Returns the new state.
inline bool nav_out_gate(bool on, double db, double on_db, double hyst_db) {
    return db >= on_db || (on && db >= on_db - hyst_db);
}

/// A stream's anchor, from a decoded message: its symbol @c k has satellite-time index @c sv,
/// and the stream's symbols times @c sign are the transmitted ones (+1 for a 0 bit). Without
/// @c resolved the sign is open: the anchor places the stream in time only.
struct NavSymAnchor {
    int64_t k;
    int64_t sv;
    int sign;
    bool resolved = true;
};

/// One NSYM v1 record with its u32 length prefix, little-endian: u32 magic "NSYM", u16
/// version, u32 seq, u8 sys, u8 sig, u16 prn, u32 stream_id, u16 flags (bit0 resolved, bit1
/// conf, bit2 values), u16 n, i64 sym0, f64 t_dec, f64 t_out, f64 rx_utc_sym0, then ceil(n/8)
/// bytes of signs (bit 1 = -1, LSB first; zero with @p values), then, if @p conf holds one
/// nav_conf per symbol, n u8 conf, then with @p values n u8 values. No symbols and sys, sig and
/// prn 0 make a heartbeat.
std::vector<uint8_t> nsym_record(uint32_t seq, char sys, uint8_t sig, uint16_t prn,
                                 uint32_t stream_id, bool resolved, int64_t sym0,
                                 const std::vector<int8_t>& signs, double t_dec, double t_out,
                                 double rx_utc_sym0, const std::vector<uint8_t>& values = {},
                                 const std::vector<uint8_t>& conf = {});

/// The NSYM header's length, without the length prefix.
constexpr size_t NSYM_HEADER_BYTES = 4 + 2 + 4 + 1 + 1 + 2 + 4 + 2 + 2 + 8 + 8 + 8 + 8;

constexpr uint32_t NSYM_MAGIC = 0x4D59534E;

} // namespace gnss

#endif // GNSS_NAV_SYM_HPP
