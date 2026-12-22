/**
 * @file
 * @brief Packs one GPU frame of a half's tiles and control blocks into a record stream frame.
 *  - gnss_rec::PackChain
 *  - gnss_rec::Packer
 */

#ifndef GNSS_REC_PACK_HPP
#define GNSS_REC_PACK_HPP

#include "gnssCombPlan.hpp"    // for plan_real_comb, plan_chain_comb, CombWatch
#include "gnssEplAssemble.hpp" // for EplShape, TilesView
#include "gnssGpuChain.hpp"    // for FrameHdr, PrnCtl, off_prnctl, off_corr
#include "gnssRecStream.hpp"

#include "fmt.hpp" // for format

#include <algorithm> // for min, max
#include <cstddef>   // for size_t
#include <cstdint>   // for int16_t, int32_t, int64_t, uint32_t, uint64_t, uint8_t
#include <cstring>   // for memcpy
#include <string>    // for string
#include <utility>   // for move
#include <vector>    // for vector

namespace gnss_rec {

/// One chain of the half: where its tiles and control block are, and its channels.
struct PackChain {
    std::string name;
    int chain_id = 0;
    gnss_gpu::EplShape shape{}; ///< n_chan is what its control block holds
    int64_t tag = 0;            ///< gnss_gpu::GpuRow::tag
    size_t ctl_offset = 0;
    std::vector<int> band; ///< the freq_ids of its band, of which a comb carries some
    int max_chan = 0;
    int64_t fft_len = 0;
    bool real_input = true;
    std::vector<int> freq_ids; ///< set by Packer::plan
};

/**
 * Packs the prompt lane of every running slot. pack() reads the frame it is given through copies
 * whose indices it checks, so a frame that is overwritten meanwhile makes a wrong output frame,
 * which the caller throws away, and never a read outside the two input frames. Nothing here is
 * fatal: what does not fit the config comes back as a message.
 */
class Packer {
public:
    explicit Packer(std::vector<PackChain> chains) : _chains(std::move(chains)) {
        size_t n_row = 0, n_cell = 0;
        for (const PackChain& c : _chains) {
            const size_t r = (size_t)c.shape.n_prn * c.shape.n_rec;
            n_row += r;
            n_cell += r * c.max_chan;
            _max_freq += (size_t)c.max_chan;
        }
        _rows.reserve(n_row);
        _cells.reserve(n_cell);
        _lanes.reserve(n_cell);
        _freq.reserve(_max_freq);
        _table.resize(_chains.size());
        _cell.resize(2 * (size_t)n_input());
        _max_bytes = frame_bytes(_chains.size(), _max_freq, n_row, n_cell, n_input());
    }

    const std::vector<PackChain>& chains() const {
        return _chains;
    }
    int n_input() const {
        return _chains.empty() ? 0 : _chains[0].shape.n_live;
    }
    /// The frame with every slot running on every channel.
    size_t max_frame_bytes() const {
        return _max_bytes;
    }
    /// The frame without rows.
    size_t min_frame_bytes() const {
        return frame_bytes(_chains.size(), _max_freq, 0, 0, n_input());
    }

    /// Finds each chain's channels in @p coarse_freq on the first call. Returns why it cannot, or
    /// that the frames' channels are not those of the first call.
    std::string plan(const std::vector<int>& coarse_freq) {
        if (_watch.planned())
            return _watch.changed(coarse_freq) ? "the frames' channels changed" : "";
        for (PackChain& c : _chains) {
            if (c.max_chan > MAX_CHAN)
                return fmt::format("{:s}: {:d} channels, at most {:d}", c.name, c.max_chan,
                                   MAX_CHAN);
            std::string err;
            const gnss::ChainComb comb =
                c.real_input ? gnss::plan_real_comb(c.band, coarse_freq, err, c.max_chan, c.fft_len)
                             : gnss::plan_chain_comb(c.band, coarse_freq, err, c.max_chan);
            if (!err.empty())
                return c.name + ": " + err;
            c.freq_ids = comb.freq_ids;
            c.shape.n_chan = comb.n();
            c.shape.conj_mask = 0;
            for (int k = 0; k < comb.n(); ++k)
                if (c.real_input && c.freq_ids[(size_t)k] > c.fft_len / 2)
                    c.shape.conj_mask |= 1ULL << k;
        }
        _watch.plan(coarse_freq);
        return "";
    }

    /**
     * Packs one frame into @p out, of @p room bytes, min_frame_bytes() or more. A row for which
     * there is no room is left out and counted.
     *
     * @param ctl   the half's control array; @p tiles its tiles.
     * @param seq0  the first sample of the tiles frame.
     * @param on    bit i: chain i is sent.
     * @param h     node, half and the running totals of the sender; the rest is filled in here.
     * @return why the frame is not what the config says, or empty.
     */
    std::string pack(const uint8_t* ctl, const int32_t* tiles, int64_t seq0, uint64_t on,
                     StreamHeader& h, uint8_t* out, size_t room) {
        _rows.clear();
        _cells.clear();
        _lanes.clear();
        _freq.clear();
        h.n_chain = (uint32_t)_chains.size();
        h.n_freq = 0;
        for (const PackChain& c : _chains)
            h.n_freq += (uint32_t)c.freq_ids.size();
        h.n_input = (uint32_t)n_input();
        h.lanes = LANE_PROMPT;
        h.seq0 = seq0;
        for (size_t i = 0; i < _chains.size(); ++i) {
            const std::string err = list_chain(i, ctl, tiles, (on >> i) & 1ULL, h, room);
            if (!err.empty())
                return _chains[i].name + ": " + err;
        }
        h.n_row = (uint32_t)_rows.size();
        h.n_cell = (uint32_t)_cells.size();
        lay_out(h);
        auto* v = (int16_t*)(out + h.off_value);
        for (size_t k = 0; k < _cells.size(); ++k, v += 2 * h.n_input) {
            _cells[k].shift = pack_cell(_lanes[k], v);
            h.n_cell_shifted += _cells[k].shift != 0;
        }
        std::memcpy(out, &h, sizeof(h));
        std::memcpy(out + h.off_chain, _table.data(), h.n_chain * sizeof(StreamChain));
        std::memset(out + h.off_freq, 0, h.off_row - h.off_freq);
        std::memcpy(out + h.off_freq, _freq.data(), h.n_freq * sizeof(int32_t));
        std::memcpy(out + h.off_row, _rows.data(), h.n_row * sizeof(StreamRow));
        std::memcpy(out + h.off_cell, _cells.data(), h.n_cell * sizeof(StreamCell));
        return "";
    }

private:
    /// Lists chain @p i's rows and cells, as far as @p room allows.
    std::string list_chain(size_t i, const uint8_t* ctl, const int32_t* tiles, bool sent,
                           StreamHeader& h, size_t room) {
        const PackChain& c = _chains[i];
        const gnss_gpu::EplShape& sh = c.shape;
        const int n_chan = sh.n_chan;
        StreamChain& t = _table[i];
        t = StreamChain{};
        std::memcpy(t.name, c.name.data(), std::min(c.name.size(), (size_t)STREAM_NAME - 1));
        t.chain_id = c.chain_id;
        t.n_prn = sh.n_prn;
        t.sent = sent;
        t.n_chan = n_chan;
        t.first_freq = (uint32_t)_freq.size();
        t.first_row = (uint32_t)_rows.size();
        t.conj_mask = sh.conj_mask;
        _freq.insert(_freq.end(), c.freq_ids.begin(), c.freq_ids.end());
        // A chain without channels on this comb has no control block.
        if (n_chan == 0)
            return "";

        const uint8_t* block = ctl + c.ctl_offset;
        gnss_gpu::FrameHdr hdr;
        std::memcpy(&hdr, block, sizeof(hdr));
        if (hdr._pad1 != c.tag)
            return fmt::format("row tag {:#x}, expected {:#x}", (uint64_t)hdr._pad1,
                               (uint64_t)c.tag);
        if (hdr.seq0 != h.seq0)
            return fmt::format("the control block starts at sample {:d}, the tiles at {:d}",
                               hdr.seq0, h.seq0);
        if (hdr.n_prn != sh.n_prn || hdr.n_chan != n_chan || hdr.n_rec != sh.n_rec
            || gnss_gpu::lanes_per_slot_of(hdr.lanes_per_slot) != sh.lanes_per_slot)
            return fmt::format("the control block is {:d} PRN x {:d} chan x {:d} records with {:d} "
                               "lanes, expected {:d} x {:d} x {:d} with {:d}",
                               hdr.n_prn, hdr.n_chan, hdr.n_rec, hdr.lanes_per_slot, sh.n_prn,
                               n_chan, sh.n_rec, sh.lanes_per_slot);
        h.utc0 = hdr.utc0;
        h.n_rec = (uint32_t)sh.n_rec;
        h.hops_per_record = (uint32_t)sh.hops_per_record;
        h.fft_len = (uint32_t)c.fft_len;
        if (!sent)
            return "";

        const auto* wstart = (const int64_t*)(block + gnss_gpu::off_winstart());
        const auto* prn = (const gnss_gpu::PrnCtl*)(block + gnss_gpu::off_prnctl());
        const auto* energy = (const double*)(block + gnss_gpu::off_corr(sh.n_prn));
        const int n_tile = sh.n_tile();
        const int fg = sh.fg_total > 0 ? sh.fg_total : n_chan;
        const gnss_gpu::TilesView tv{tiles, (size_t)fg * n_tile * 512, sh.fg_offset, n_chan,
                                     n_tile};
        const int max_job = gnss_gpu::max_jobs(sh.n_prn, gnss_gpu::ROWS_PLAIN);
        for (int p = 0; p < sh.n_prn; ++p) {
            // The slot's prompt lane in a channel's tiles, as assemble_epl finds it.
            const int gi = sh.num_elements + sh.lanes_per_slot * p
                           + gnss_gpu::lane_of_row(sh.lanes_per_slot, gnss_gpu::ROW_P);
            const size_t lane =
                (size_t)((gi >> 4) - sh.num_elements / 16) * ((sh.n_live + 15) / 16) * 512
                + 32 * (gi & 15);
            // The pack scales a slot by its first running record of the frame.
            bool first = true;
            double scale[MAX_CHAN];
            for (int r = 0; r < sh.n_rec; ++r) {
                StreamRow row{};
                std::memcpy(&row.ctl, &prn[(size_t)r * sh.n_prn + p], sizeof(row.ctl));
                if (!row.ctl.run)
                    continue;
                const int job = row.ctl.job0;
                if (job < 0 || job > max_job - gnss_gpu::ROWS_PLAIN)
                    return fmt::format("job {:d} of {:d}", job, max_job);
                const double* e = &energy[(size_t)(job + gnss_gpu::ROW_P) * n_chan];
                if (first)
                    for (int k = 0; k < n_chan; ++k)
                        scale[k] = replica_scale(e[k], sh.hops_per_record);
                first = false;
                ++t.n_row_live;
                int n = 0;
                for (int k = 0; k < n_chan; ++k)
                    n += (row.ctl.chan_mask >> k) & 1ULL;
                if (frame_bytes(h.n_chain, h.n_freq, _rows.size() + 1, _cells.size() + n, h.n_input)
                    > room) {
                    ++h.n_row_cut;
                    continue;
                }
                row.window_start = wstart[r];
                row.chain = (uint16_t)i;
                row.slot = (uint16_t)p;
                row.rec = (uint16_t)r;
                row.n_cell = (uint16_t)n;
                row.first_cell = (uint32_t)_cells.size();
                _rows.push_back(row);
                ++t.n_row;
                for (int k = 0; k < n_chan; ++k)
                    if ((row.ctl.chan_mask >> k) & 1ULL) {
                        _cells.push_back({scale[k], e[k], k, 0});
                        _lanes.push_back(tv.slice(r, k) + lane);
                    }
            }
        }
        return "";
    }

    /// One cell's values from its lane into @p out, with the smallest shift that clips none;
    /// returns the shift. The lane is a row of 16 inputs in each of a row of tiles.
    int pack_cell(const int32_t* lane, int16_t* out) {
        const int n = (int)_cell.size();
        int32_t* in = _cell.data();
        for (int i = 0; i < n; i += 32)
            std::memcpy(in + i, lane + (size_t)(i / 32) * 512,
                        sizeof(int32_t) * (size_t)std::min(32, n - i));
        uint32_t peak = 0;
        for (int i = 0; i < n; ++i)
            peak = std::max(peak, magnitude(in[i]));
        if (peak <= 32767) {
            for (int i = 0; i < n; ++i)
                out[i] = (int16_t)in[i];
            return 0;
        }
        int shift = 1;
        while (rounded(peak, shift) > 32767)
            ++shift;
        for (int i = 0; i < n; ++i) {
            const int32_t m = (int32_t)rounded(magnitude(in[i]), shift);
            out[i] = (int16_t)(in[i] < 0 ? -m : m);
        }
        return shift;
    }
    static uint32_t magnitude(int32_t v) {
        return v < 0 ? 0u - (uint32_t)v : (uint32_t)v;
    }
    /// @p m / 2^shift, halves away from zero: the same for both signs, so no offset.
    static uint32_t rounded(uint32_t m, int shift) {
        return (uint32_t)(((uint64_t)m + (1u << (shift - 1))) >> shift);
    }

    std::vector<PackChain> _chains;
    gnss::CombWatch _watch;
    size_t _max_freq = 0, _max_bytes = 0;
    // One frame's tables, kept for their memory.
    std::vector<StreamChain> _table;
    std::vector<int32_t> _freq;
    std::vector<StreamRow> _rows;
    std::vector<StreamCell> _cells;
    std::vector<const int32_t*> _lanes; ///< each cell's lane in the tiles
    std::vector<int32_t> _cell;         ///< one cell's integers
};

} // namespace gnss_rec

#endif // GNSS_REC_PACK_HPP
