/**
 * @file
 * @brief The frame of the 10 ms record stream (GnssRecStream), and how to read it.
 *  - gnss_rec::StreamHeader, StreamChain, StreamRow, StreamCell
 *  - gnss_rec::check_frame
 *  - gnss_rec::replica_scale
 *  - gnss_rec::cell_values
 *
 * One frame holds the prompt correlations of one GPU half and one GPU frame: n_rec records of
 * hops_per_record hops. A cell is one record of one satellite slot on one channel, for every
 * input. A frame holds the cells of every slot that runs, on the channels the satellite covers:
 *
 *   [StreamHeader]
 *   [StreamChain x n_chain]     every chain of the half, with rows or without
 *   [int32 freq_id x n_freq]    the chains' channels, chain by chain
 *   [StreamRow x n_row]         a running slot's records, ordered by chain, slot, record
 *   [StreamCell x n_cell]       each row's covered channels, ascending
 *   [int16 re, im x n_input x n_cell]
 *
 * at the byte offsets the header gives. Frames differ in length; the header states it. Both ends
 * are little-endian x86-64.
 *
 * The values are the correlator's own integers, neither rotated nor weighted; cell_values() turns
 * a cell into the amplitudes the record assembler forms. The replica of a row has taken out the
 * code, the pilot overlay, the carrier, and the data signs where the row's PrnCtl::run has
 * RUN_SIGNS. Its carrier phase at absolute sample n is
 *
 *   ang0 + 2 pi (fcar + ctrim_hz) (n - n0) / sample_rate,   n0 = window_start + fft_len - 1
 *
 * and the signal's phase is this phase MINUS arg A, A being the amplitude from cell_values().
 *
 * No kotekan dependencies: the sender, the receiver and the tests share this file.
 */

#ifndef GNSS_REC_STREAM_HPP
#define GNSS_REC_STREAM_HPP

#include "gnssGpuChain.hpp" // for PrnCtl

#include <cmath>   // for sqrt
#include <cstddef> // for size_t
#include <cstdint> // for int16_t, int32_t, int64_t, uint32_t, uint64_t, uint8_t
#include <cstring> // for memcmp, memcpy

namespace gnss_rec {

/// "GRS1" in little-endian byte order.
constexpr uint32_t STREAM_MAGIC = 0x31535247u;
/// Bump it with any change of a struct below, PrnCtl included: both ends then move together.
constexpr uint32_t STREAM_VERSION = 1;
/// Channels a chain may have: chan_mask and conj_mask hold one bit each.
constexpr int MAX_CHAN = 64;
/// The shift that brings any int32 into int16.
constexpr int MAX_SHIFT = 17;
/// Width of the NUL-padded name fields.
constexpr int STREAM_NAME = 16;
/// StreamHeader::lanes bit: the prompt over the whole record. The only lane sent.
constexpr uint32_t LANE_PROMPT = 1;

struct StreamHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t bytes; ///< of the whole frame
    /// sizeof of the four structs, for a reader in another language.
    uint32_t header_bytes, chain_bytes, row_bytes, cell_bytes;
    uint32_t n_chain, n_freq, n_row, n_cell;
    uint32_t off_chain, off_freq, off_row, off_cell, off_value; ///< from the frame's start
    uint32_t n_input;
    uint32_t n_rec;
    uint32_t hops_per_record;
    uint32_t fft_len; ///< samples per hop
    uint32_t lanes;   ///< LANE_PROMPT
    int32_t half;     ///< the node's GPU
    char node[STREAM_NAME];
    char code[STREAM_NAME]; ///< the sender's git commit, cut short
    double start_utc;       ///< when the sending kotekan started
    double sample_rate;
    double utc0;       ///< the node's UTC of sample 0; set when kotekan starts
    int64_t seq0;      ///< absolute sample of the frame's first hop
    uint64_t frame_no; ///< counts every GPU frame since start_utc, sent or not
    /// What became of the frame_no frames before this one. They add up to frame_no.
    uint64_t n_packed;   ///< given to the sender
    uint64_t n_off;      ///< the stream was off
    uint64_t n_late;     ///< released unread, or before the packing was done
    uint64_t n_full;     ///< no empty output frame
    uint64_t n_mismatch; ///< the frame was not what the config says
    uint64_t n_error;    ///< the packing failed
    /// Since start_utc, this frame included.
    uint64_t n_row_cut;      ///< rows left out because the frame had no room
    uint64_t n_cell_shifted; ///< cells with a shift
};

struct StreamChain {
    char name[STREAM_NAME];
    int32_t chain_id;
    int32_t n_prn; ///< slots
    int32_t sent;  ///< 0: the switch leaves this chain out
    int32_t n_chan;
    uint32_t first_freq; ///< its channels are freq_id[first_freq .. + n_chan)
    uint32_t first_row, n_row;
    uint32_t n_row_live; ///< rows that ran; more than n_row if some were cut
    /// Bit c: channel c holds the conjugate of the tracker's sum (a second-Nyquist-zone channel).
    /// cell_values() undoes it.
    uint64_t conj_mask;
};

struct StreamRow {
    gnss_gpu::PrnCtl ctl; ///< the control block the GPU ran, unchanged
    int64_t window_start; ///< absolute sample of the record's first hop
    uint16_t chain;       ///< index in the chain table
    uint16_t slot;
    uint16_t rec;
    uint16_t n_cell;
    uint32_t first_cell;
    uint32_t reserved;
};

struct StreamCell {
    double scale;  ///< s of the replica's quantiser: correlator = s x the tracker's sum
    double energy; ///< E of the record's prompt replica
    int32_t chan;  ///< channel, as an index into the chain's
    int32_t shift; ///< correlator integer = value x 2^shift; 0 unless the cell exceeds int16
};

static_assert(sizeof(StreamHeader) == 224, "the frame is a wire format");
static_assert(sizeof(StreamChain) == 56, "the frame is a wire format");
static_assert(sizeof(StreamRow) == 136, "the frame is a wire format");
static_assert(sizeof(StreamCell) == 24, "the frame is a wire format");

/// Bytes of one cell's values.
constexpr size_t value_bytes(size_t n_input) {
    return n_input * 2 * sizeof(int16_t);
}

/// Offset of the values, on a 64-byte boundary, and the whole length of a frame of this shape.
constexpr size_t value_offset(size_t n_chain, size_t n_freq, size_t n_row, size_t n_cell) {
    return (sizeof(StreamHeader) + n_chain * sizeof(StreamChain)
            + (n_freq + 1) / 2 * 2 * sizeof(int32_t) + n_row * sizeof(StreamRow)
            + n_cell * sizeof(StreamCell) + 63)
           / 64 * 64;
}
constexpr size_t frame_bytes(size_t n_chain, size_t n_freq, size_t n_row, size_t n_cell,
                             size_t n_input) {
    return value_offset(n_chain, n_freq, n_row, n_cell) + n_cell * value_bytes(n_input);
}

/// Fills the sizes and offsets of @p h from its counts and n_input.
inline void lay_out(StreamHeader& h) {
    h.magic = STREAM_MAGIC;
    h.version = STREAM_VERSION;
    h.header_bytes = sizeof(StreamHeader);
    h.chain_bytes = sizeof(StreamChain);
    h.row_bytes = sizeof(StreamRow);
    h.cell_bytes = sizeof(StreamCell);
    h.off_chain = sizeof(StreamHeader);
    h.off_freq = h.off_chain + h.n_chain * sizeof(StreamChain);
    h.off_row = h.off_freq + (h.n_freq + 1) / 2 * 2 * sizeof(int32_t);
    h.off_cell = h.off_row + h.n_row * sizeof(StreamRow);
    h.off_value = (uint32_t)value_offset(h.n_chain, h.n_freq, h.n_row, h.n_cell);
    h.bytes = (uint32_t)frame_bytes(h.n_chain, h.n_freq, h.n_row, h.n_cell, h.n_input);
}

inline const StreamChain* chains(const uint8_t* frame) {
    return (const StreamChain*)(frame + ((const StreamHeader*)frame)->off_chain);
}
inline const int32_t* freq_ids(const uint8_t* frame) {
    return (const int32_t*)(frame + ((const StreamHeader*)frame)->off_freq);
}
inline const StreamRow* rows(const uint8_t* frame) {
    return (const StreamRow*)(frame + ((const StreamHeader*)frame)->off_row);
}
inline const StreamCell* cells(const uint8_t* frame) {
    return (const StreamCell*)(frame + ((const StreamHeader*)frame)->off_cell);
}
/// The values of cell @p k, [n_input][re, im].
inline const int16_t* values(const uint8_t* frame, size_t k) {
    const auto* h = (const StreamHeader*)frame;
    return (const int16_t*)(frame + h->off_value + k * value_bytes(h->n_input));
}

/// The length the frame states, or 0 if it is not a stream frame that fits @p room bytes.
inline size_t frame_length(const uint8_t* frame, size_t room) {
    StreamHeader h;
    if (room < sizeof(h))
        return 0;
    std::memcpy(&h, frame, sizeof(h));
    return h.magic == STREAM_MAGIC && h.version == STREAM_VERSION && h.bytes <= room ? h.bytes : 0;
}

/// nullptr if every table of the frame in @p room bytes lies inside it and every index points
/// into its table, so that a reader can walk it; else what is wrong.
inline const char* check_frame(const uint8_t* frame, size_t room) {
    if (frame_length(frame, room) == 0)
        return "not a frame of this version, or longer than its buffer";
    StreamHeader h, w;
    std::memcpy(&h, frame, sizeof(h));
    w = h;
    if (h.n_chain > 0xFFFF || h.n_freq > 0xFFFFFF || h.n_row > 0xFFFFFF || h.n_cell > 0xFFFFFF
        || h.n_input > 0xFFFF
        || frame_bytes(h.n_chain, h.n_freq, h.n_row, h.n_cell, h.n_input) != h.bytes)
        return "the length does not follow from the counts";
    lay_out(w);
    if (std::memcmp(&w, &h, sizeof(h)) != 0)
        return "sizes or offsets of another layout";
    for (uint32_t i = 0; i < h.n_chain; ++i) {
        const StreamChain& c = chains(frame)[i];
        if (c.n_chan < 0 || c.n_chan > MAX_CHAN || (uint64_t)c.first_freq + c.n_chan > h.n_freq
            || (uint64_t)c.first_row + c.n_row > h.n_row)
            return "a chain outside the channel or row table";
    }
    for (uint32_t i = 0; i < h.n_row; ++i) {
        const StreamRow& r = rows(frame)[i];
        if (r.chain >= h.n_chain || r.rec >= h.n_rec
            || (uint64_t)r.first_cell + r.n_cell > h.n_cell)
            return "a row outside its tables";
        for (uint32_t k = r.first_cell; k < r.first_cell + r.n_cell; ++k) {
            const StreamCell& c = cells(frame)[k];
            if (c.chan < 0 || c.chan >= chains(frame)[r.chain].n_chan || c.shift < 0
                || c.shift > MAX_SHIFT)
                return "a cell of no channel of its chain";
        }
    }
    return nullptr;
}

/// The scale s of a replica quantised to 4+4 bits, from its energy @p e0 in the slot's first
/// running record of the frame: the pack holds that record's rms at 7/3 (gnss_gpu::assemble_epl).
inline double replica_scale(double e0, int hops_per_record) {
    const double rms = (e0 > 0.0) ? std::sqrt(e0 / (double)hops_per_record) : 0.0;
    return (rms > 0.0) ? 7.0 / (3.0 * rms) : 0.0;
}

/**
 * The amplitudes A = G / E of one cell, double re, im per input, to the last bit as the node
 * forms them for its beam cube before the rotation by its running phase: the integer, times 1/s
 * (conjugated on a channel of conj_mask; gnss_gpu::assemble_epl), then times 1/E (RecordChain).
 *
 * @param v    values() of the cell.
 * @param out  [n_input][2].
 * @return false, with @p out untouched, for a channel without replica energy, which the node
 *         leaves out.
 */
inline bool cell_values(const StreamChain& chain, const StreamCell& cell, const int16_t* v,
                        int n_input, double* out) {
    if (!(cell.energy > 0.0))
        return false;
    const bool conj = (chain.conj_mask >> cell.chan) & 1ULL;
    const double inv_s = (cell.scale > 0.0) ? 1.0 / cell.scale : 0.0;
    const double inv_e = 1.0 / cell.energy;
    const double unit = 1 << cell.shift;
    for (int e = 0; e < n_input; ++e) {
        const double re = ((double)v[2 * e] * unit) * inv_s;
        const double im = ((double)v[2 * e + 1] * unit) * (conj ? -inv_s : inv_s);
        out[2 * e] = re * inv_e;
        out[2 * e + 1] = im * inv_e;
    }
    return true;
}

} // namespace gnss_rec

#endif // GNSS_REC_STREAM_HPP
