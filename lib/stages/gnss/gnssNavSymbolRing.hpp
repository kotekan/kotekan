/**
 * @file
 * @brief Streamed data symbols of one satellite, keyed by absolute symbol index, for the
 *        replica's per-period data sign (PsiJob::nav) or code shift (QZSS L6).
 *  - NavSymbolRing
 */
#ifndef GNSS_NAV_SYMBOL_RING_HPP
#define GNSS_NAV_SYMBOL_RING_HPP

#include <algorithm> // for fill
#include <cmath>     // for floor, llround
#include <cstddef>   // for size_t
#include <cstdint>   // for int64_t, int8_t, uint8_t, uint32_t
#include <vector>    // for vector

namespace gnss {

/**
 * @class NavSymbolRing
 * @brief The last N symbols received for one PRN of one signal: signs (+-1, int8_t) or the code
 *        shifts of a code shift keyed signal (0..255, uint8_t).
 *
 * A symbol's index is its transmit time on the satellite's clock divided by the symbol period,
 * counted from the GPS epoch in GPS time (BeiDou: BDT + 14 s), so every receiver labels a
 * symbol alike. Symbols may arrive out of order or twice. A new stream_id drops what is held:
 * the sender restarts its demodulator there, and a restarted stream's sign need not match.
 *
 * Each symbol also holds the sender's confidence in it, |projection| / sigma coded as
 * round(conf * 16) in a byte (gnss::nav_conf_code), CONF_FULL for a symbol put without one.
 */
template<typename T>
class NavSymbolRing {
public:
    static constexpr int N = 4096;
    /// The confidence code of a symbol put without one: full confidence.
    static constexpr uint8_t CONF_FULL = 255;

    /// Hold the @p n symbols of @p syms, the first at index @p sym0, from @p stream_id, with
    /// their confidence codes @p conf (nullptr: CONF_FULL each).
    void put(int64_t sym0, int n, const T* syms, uint32_t stream_id,
             const uint8_t* conf = nullptr) {
        if (have_stream && stream_id != stream)
            clear();
        stream = stream_id;
        have_stream = true;
        for (int k = 0; k < n; ++k) {
            const size_t s = slot(sym0 + k);
            tag[s] = sym0 + k;
            sym[s] = syms[k];
            cnf[s] = conf ? conf[k] : CONF_FULL;
        }
    }

    /// The symbols of indices [first, first + n) into @p out. False if any is not held, and
    /// then @p out is undefined.
    bool get(int64_t first, int n, T* out) const {
        for (int k = 0; k < n; ++k) {
            const size_t s = slot(first + k);
            if (tag[s] != first + k)
                return false;
            out[k] = sym[s];
        }
        return true;
    }

    /// Each symbol of indices [first, first + n), held or not: @p held[k] 1 if symbol
    /// first + k is held, and then its value in @p out[k] and its confidence code in
    /// @p conf[k]; for one not held both are 0. Returns the count held.
    int get_held(int64_t first, int n, uint8_t* held, T* out, uint8_t* conf) const {
        int n_held = 0;
        for (int k = 0; k < n; ++k) {
            const size_t s = slot(first + k);
            const bool h = tag[s] == first + k;
            held[k] = h ? 1 : 0;
            out[k] = h ? sym[s] : T(0);
            conf[k] = h ? cnf[s] : 0;
            n_held += h ? 1 : 0;
        }
        return n_held;
    }

    void clear() {
        std::fill(tag.begin(), tag.end(), -1);
        std::fill(cnf.begin(), cnf.end(), CONF_FULL);
        have_stream = false;
    }

private:
    static size_t slot(int64_t i) {
        return (size_t)(((i % N) + N) % N);
    }
    std::vector<int64_t> tag = std::vector<int64_t>(N, -1);
    std::vector<T> sym = std::vector<T>(N, 0);
    std::vector<uint8_t> cnf = std::vector<uint8_t>(N, CONF_FULL);
    uint32_t stream = 0;
    bool have_stream = false;
};

/// The streamed data symbol at a hop, as NavSymbolRing keys it. @c frame0 counts @c frame_chips
/// units up to the seed's code phase 0 (a seed's nav_frame_at_ref: the broker ships the index of
/// phase 0's frame, also on a chain whose phase runs over several primary periods); @c phase_now
/// is the hop's phase from that point. All in combined chips. A symbol is @c symbol_chips, a
/// multiple of @c frame_chips, and a code period starts on a symbol. With one frame and one
/// symbol per code period (B2b-I) this is frame0 plus the whole periods since. -1 for a negative
/// index.
inline int64_t nav_symbol_index(int64_t frame0, double frame_chips, double symbol_chips,
                                double phase_now) {
    const int64_t per = std::llround(symbol_chips / frame_chips);
    if (frame0 < 0 || per < 1)
        return -1;
    const int64_t a = frame0 / per, r = frame0 - a * per;
    return a + (int64_t)std::floor(((double)r * frame_chips + phase_now) / symbol_chips);
}

/// Per tracker slot, whether a value stream (a ring) has existed for the slot's PRN since the slot
/// took it, by the slot's generation (TrackChain::slot_gen). A code shift keyed record without all
/// its values is dark only then; a PRN never streamed in the slot (a noise probe) despreads the
/// bare code. A stale or dropped ring stays seen: only a slot swap, a new generation, clears it.
class CskStreamSeen {
public:
    void init(int n_slots) {
        _gen.assign((size_t)n_slots, NEVER);
    }
    void note(int slot, uint64_t slot_gen) {
        _gen[(size_t)slot] = slot_gen;
    }
    bool seen(int slot, uint64_t slot_gen) const {
        return _gen[(size_t)slot] == slot_gen;
    }

private:
    static constexpr uint64_t NEVER = ~0ULL;
    std::vector<uint64_t> _gen;
};

} // namespace gnss

#endif
