#ifndef GNSS_REC_FRAMES_HPP
#define GNSS_REC_FRAMES_HPP

/// @file gnss_rec_frames.hpp
/// @brief A GPU half's control array and tiles from made-up numbers, for the tests of the record
/// stream: a few small chains, or the 27 of a node.

#include "gnssEplAssemble.hpp" // for EplShape
#include "gnssGpuChain.hpp"    // for FrameHdr, PrnCtl, ctl_bytes, off_*
#include "gnssGpuRows.hpp"     // for row_tag

#include "json.hpp" // for json

#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace gnss_rec_test {

constexpr int N_ELEM = 128, LANES = 64, N_REC = 4, HOPS = 2048, FFT_LEN = 16384;
constexpr double SAMPLE_RATE = 3.2e9, UTC0 = 1797634786.25;
/// Mixed tiles per channel: four rows of synth lanes by eight columns of inputs.
constexpr int N_TILE = (LANES / 16) * (N_ELEM / 16);

struct ChainDef {
    const char* name;
    int n_prn, n_chan;
    bool second_zone = false;
};

/// The rows of a node (chord_gnss_cx19_multi.yaml).
inline std::vector<ChainDef> node_chains() {
    return {{"gps_l5", 32, 7},   {"gal_e5a", 32, 7},  {"bds_b2a", 32, 7},        {"gal_e5b", 32, 7},
            {"bds_b2b", 32, 7},  {"sbas_l5", 6, 7},   {"bds_b3i", 32, 7},        {"gal_e6", 32, 4},
            {"gps_l2c", 28, 1},  {"gps_l2pw", 28, 7}, {"glo_l3oc", 14, 7},       {"gw_1202", 24, 6},
            {"glo_l2oc", 14, 2}, {"glo_l2of", 25, 3}, {"glo_l1of", 19, 3, true}, {"bds_b1i", 31, 2},
            {"gps_l1ca", 32, 1}, {"gal_e1c", 32, 2},  {"sbas_l1", 6, 1},         {"qzss_l5", 7, 7},
            {"qzss_l2c", 6, 1},  {"glo_l2p", 25, 6},  {"bds_b1c", 31, 2},        {"gps_l1c", 10, 2},
            {"cs_1176", 16, 2},  {"qzss_l6d", 7, 4},  {"qzss_l6e", 7, 4}};
}
inline std::vector<ChainDef> small_chains() {
    return {{"aaa", 5, 3}, {"bbb", 32, 1}, {"ccc", 4, 4, true}, {"ddd", 3, 2}};
}

/// Whether chain, slot, record runs.
using Runs = std::function<bool(int, int, int)>;

class Half {
public:
    explicit Half(std::vector<ChainDef> defs) : chains(std::move(defs)) {
        for (const ChainDef& c : chains) {
            fg_offset.push_back(n_fg);
            ctl_offset.push_back(ctl_bytes);
            n_fg += c.n_chan;
            ctl_bytes += gnss_gpu::ctl_bytes(c.n_prn, c.n_chan);
        }
        // The comb of the half, each channel once.
        for (int f = 4; f < FFT_LEN / 2; f += 16)
            coarse_freq.push_back(f);
        n_tile_values = (size_t)N_REC * n_fg * N_TILE * 512;
    }

    /// The local channel of a chain's channel: every second chain shares those of the one before.
    int local(int chain, int chan) const {
        return 40 + 23 * (chain / 2) + chan;
    }
    /// Its freq_id, in its band's naming.
    int freq_id(int chain, int chan) const {
        const int f = coarse_freq[(size_t)local(chain, chan)];
        return chains[(size_t)chain].second_zone ? FFT_LEN - f : f;
    }
    int64_t tag(int chain) const {
        return gnss_gpu::row_tag(chain + 1, chain, fg_offset[(size_t)chain]);
    }
    /// The chain's transform, as the record assembler sets it up.
    gnss_gpu::EplShape shape(int chain) const {
        const ChainDef& c = chains[(size_t)chain];
        gnss_gpu::EplShape s{N_ELEM, LANES, N_ELEM, c.n_chan, c.n_prn, gnss_gpu::LANES_PROMPT,
                             HOPS,   N_REC};
        s.fg_total = n_fg;
        s.fg_offset = fg_offset[(size_t)chain];
        s.conj_mask = c.second_zone ? (1ULL << c.n_chan) - 1 : 0;
        return s;
    }

    /// The half's GnssGpuRecordAssemble block, as far as the record stream reads it.
    nlohmann::json records() const {
        nlohmann::json j = {{"num_elements", N_ELEM},    {"num_synth", LANES},
                            {"n_elements", N_ELEM},      {"lanes_per_slot", gnss_gpu::LANES_PROMPT},
                            {"hops_per_record", HOPS},   {"fft_len", FFT_LEN},
                            {"sample_rate", SAMPLE_RATE}};
        for (int i = 0; i < (int)chains.size(); ++i) {
            const ChainDef& c = chains[(size_t)i];
            // Each band has channels of other combs too.
            std::vector<int> band, folded;
            for (int k = 0; k < c.n_chan; ++k)
                for (int d : {0, 1}) {
                    band.push_back(freq_id(i, k) + d);
                    folded.push_back(coarse_freq[(size_t)local(i, k)] + d);
                }
            const std::string name = std::string("gnss0_") + c.name;
            j["chains"][name] = {{"band_freq_ids", band},
                                 {"fg_total", n_fg},
                                 {"gnss_row",
                                  {{"name", name},
                                   {"chain", c.name},
                                   {"chain_id", i + 1},
                                   {"row", i},
                                   {"channels", folded},
                                   {"max_chan", c.n_chan},
                                   {"lane_base", 0},
                                   {"lanes", LANES},
                                   {"fg_offset", fg_offset[(size_t)i]},
                                   {"ctl_offset", ctl_offset[(size_t)i]},
                                   {"ctl_bytes", gnss_gpu::ctl_bytes(c.n_prn, c.n_chan)},
                                   {"n_prn", c.n_prn}}}};
        }
        return j;
    }

    /// The control array of the frame from @p hop0 on, with made-up energies and control values.
    /// Every seventh slot covers every second channel only.
    void write_ctl(uint8_t* ctl, int64_t hop0, const Runs& runs, uint32_t seed) const {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> u(0.5, 1.5);
        std::memset(ctl, 0, ctl_bytes);
        for (int i = 0; i < (int)chains.size(); ++i) {
            const ChainDef& c = chains[(size_t)i];
            uint8_t* b = ctl + ctl_offset[(size_t)i];
            auto* h = (gnss_gpu::FrameHdr*)b;
            h->n_rec = N_REC;
            h->n_prn = c.n_prn;
            h->n_chan = c.n_chan;
            h->seq0 = hop0 * FFT_LEN;
            h->utc0 = UTC0;
            h->n_rows_spec = gnss_gpu::ROWS_PLAIN;
            h->lanes_per_slot = gnss_gpu::LANES_PROMPT;
            h->_pad1 = tag(i);
            auto* win = (int64_t*)(b + gnss_gpu::off_winstart());
            auto* pc = (gnss_gpu::PrnCtl*)(b + gnss_gpu::off_prnctl());
            auto* en = (double*)(b + gnss_gpu::off_corr(c.n_prn));
            int job = 0;
            for (int r = 0; r < N_REC; ++r) {
                win[r] = (hop0 + (int64_t)r * HOPS) * FFT_LEN;
                for (int p = 0; p < c.n_prn; ++p) {
                    gnss_gpu::PrnCtl& q = pc[r * c.n_prn + p];
                    q.prn = (uint16_t)(p + 1);
                    if (!runs(i, p, r))
                        continue;
                    q.run = gnss_gpu::RUN | (p % 3 == 0 ? gnss_gpu::RUN_SIGNS : 0);
                    q.reanchored = (uint8_t)(p % 5 == 4 ? 3 : 0);
                    q.job0 = job;
                    q.chan_mask = ((1ULL << c.n_chan) - 1) & (p % 7 == 6 ? 0x5555ULL : ~0ULL);
                    q.cp_seed = 1000 * u(rng);
                    q.f_nco = 100 * u(rng);
                    q.ctrim_hz = u(rng);
                    q.ang0 = u(rng);
                    q.phi_ddop = u(rng);
                    q.fcar = 1.2e9 * u(rng);
                    q.dcyc = u(rng);
                    for (float& a : q.rot)
                        a = (float)u(rng);
                    for (int t = 0; t < gnss_gpu::ROWS_PLAIN; ++t)
                        for (int k = 0; k < c.n_chan; ++k)
                            en[(job + t) * c.n_chan + k] = HOPS * u(rng);
                    job += gnss_gpu::ROWS_PLAIN;
                }
            }
            h->n_jobs = job;
        }
    }

    /// Tiles of noise of @p rms counts.
    void write_tiles(int32_t* tiles, double rms, uint32_t seed) const {
        std::mt19937 rng(seed);
        std::normal_distribution<double> n01(0.0, rms);
        std::vector<int32_t> noise(1 << 16);
        for (int32_t& v : noise)
            v = (int32_t)n01(rng);
        for (size_t i = 0; i < n_tile_values; ++i)
            tiles[i] = noise[(i * 40503u + (i >> 16)) & 0xFFFF];
    }

    /// Where the tiles hold the prompt of a cell's input: re, then im.
    int32_t* prompt(int32_t* tiles, int chain, int slot, int rec, int chan, int input) const {
        const int lane = gnss_gpu::LANES_PROMPT * slot;
        return tiles
               + (((size_t)rec * n_fg + fg_offset[(size_t)chain] + chan) * N_TILE
                  + (size_t)(lane / 16) * (N_ELEM / 16) + input / 16)
                     * 512
               + 32 * (lane % 16) + 2 * (input % 16);
    }

    std::vector<ChainDef> chains;
    std::vector<int> fg_offset, coarse_freq;
    std::vector<size_t> ctl_offset;
    int n_fg = 0;
    size_t ctl_bytes = 0, n_tile_values = 0;
};

} // namespace gnss_rec_test

#endif // GNSS_REC_FRAMES_HPP
