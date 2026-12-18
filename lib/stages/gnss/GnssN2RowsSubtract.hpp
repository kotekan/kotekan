/**
 * @file
 * @brief The correction that replica subtraction would make to the projected N^2, recorded
 *        beside it per bin, for an offline comparison.
 *  - GnssN2RowsSubtract : public kotekan::Stage
 */
#ifndef GNSS_N2_ROWS_SUBTRACT_HPP
#define GNSS_N2_ROWS_SUBTRACT_HPP

#include "Config.hpp"
#include "Stage.hpp"
#include "bufferContainer.hpp"
#include "gnssCombPlan.hpp"      // for CombWatch, ChainComb
#include "gnssGpuRows.hpp"       // for GpuRow
#include "gnssN2ProjectMath.hpp" // for Layout
#include "prometheusMetrics.hpp"

#include <complex>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

/**
 * @class GnssN2RowsSubtract
 * @brief Per bin and live channel of a GPU half in gpu projection mode, the sum of the projected
 *        blocks and the sum of the correction a replica subtraction would make to them.
 *
 * Subtracting each tracked replica from every input's voltage before correlating, with its
 * amplitude fitted per input and record, changes a block by -a a^H / E per slot and record (a the
 * conjugate of the slot's prompt row over the stations, E its replica energy;
 * gnssRowsSubtract.hpp), and under the applied projector P the projected block by
 * -(P a)(P a)^H / E. The science data are not changed: this stage records the sums so that the
 * projected N^2 with and without the subtraction can be compared over the same frames.
 *
 * Inputs, each read on its own thread, copied and released at once, so that nothing upstream
 * waits on this stage:
 *  - live_buf, cudaGnssN2Project's live-block frames: per frame its seq, the applied record's
 *    source seq, the applied k and the projected blocks (gnssN2ProjectMath.hpp live_*);
 *  - basis_buf, GnssN2Project's lane basis records (gpu mode): the applied record is the one whose
 *    source seq the live frame names;
 *  - rows_tiles_buf and rows_ctl_buf, the GPU half's shared tiles and control-block arrays
 *    (gnssGpuRows.hpp): the frame whose first record starts at the live frame's first sample.
 * A frame without all three is skipped (kotekan_gnss_rows_subtract_frames_total{result}).
 *
 * The output frame, one per bin of frames_per_bin frames on the absolute frame count, version 1:
 * a 64-byte header (int64 first and last seq added; int32 version, n, n_slots, frames_per_bin,
 * magic "RSUB"), int32 stations[n] padded to 8 bytes, then per slot: int32 freq_id, the frames
 * added, the vectors added and 0, then complex<float> sum of the projected blocks and
 * complex<float> sum of the corrections (P a)(P a)^H / E, each the lower triangle row by row
 * (a >= b) in the n2k entry convention (gnss_n2proj::extract). Subtracted, the corrected bin is
 * (proj - corr) / frames.
 *
 * @conf live_buf, basis_buf, rows_tiles_buf, rows_ctl_buf, out_buf  String. Buffers.
 * @conf rows_path       String. The config path of the half's gnss_rows (its n2dual block).
 * @conf row_freq_ids    List of int lists. Per row of gnss_rows, its channels' freq_ids. Not
 *                       read with rows given by their bands (gnssGpuRows.hpp): their channels
 *                       come from the first tiles frame's coarse_freq, a later frame with other
 *                       ones is FATAL, and GET <unique_name>/comb serves the plan.
 * @conf stations        Int list. GnssN2Project's stations (ascending).
 * @conf num_elements    Int. Correlator inputs (128).
 * @conf num_local_freq  Int. The most live slots per frame (GnssN2Project's, gpu mode); the
 *                       output frame holds this many, its header the slots written.
 * @conf n_live          Int. Live antennas the tiles cover (128).
 * @conf hops_per_record Int. Hops per tracker record (2048).
 * @conf samples_per_data_set Int. Hops per frame (8192).
 * @conf samples_per_hop Int. Samples per hop: the tiles' clock unit over the frames' (16384).
 * @conf frames_per_bin  Int. Frames per output bin (512, 21.5 s).
 * @conf every_frames    Int. Add one frame in this many, on the absolute frame count (1); the
 *                      others are released without arithmetic.
 */
class GnssN2RowsSubtract : public kotekan::Stage {
public:
    GnssN2RowsSubtract(kotekan::Config& config, const std::string& unique_name,
                       kotekan::bufferContainer& buffer_container);
    ~GnssN2RowsSubtract() override;
    void main_thread() override;

private:
    using cf = std::complex<float>;
    struct LiveEntry {
        int64_t seq = 0, src_seq = -1;
        std::vector<int32_t> fid, k;
        std::vector<cf> proj; ///< [slot][ntri]
    };
    struct BasisEntry {
        int64_t src_seq = -1;
        int k_slot = 0;
        std::vector<int32_t> fid, k;
        std::vector<cf> q; ///< [slot][k_slot][n]
    };
    struct RowsEntry {
        int64_t sample0 = 0;
        std::vector<int32_t> fid; ///< per vector
        std::vector<cf> u;        ///< [vector][n]
    };
    void live_reader();
    void basis_reader();
    void rows_reader();
    /// Rows given by their bands: their channels and freq_ids from the tiles' @p coarse_freq.
    void plan_rows(const std::vector<int>& coarse_freq);
    /// Add one matched frame to the bin.
    void add_frame(const LiveEntry& L, const BasisEntry& B, const RowsEntry& R);
    /// Write the bin's sums to out_buf and clear them.
    bool emit_bin();

    Buffer* live_buf;
    Buffer* basis_buf;
    Buffer* tiles_buf;
    Buffer* ctl_buf;
    Buffer* out_buf;
    std::vector<gnss_gpu::GpuRow> rows;
    std::vector<std::vector<int32_t>> row_fids;
    /// Rows given by their bands: planned from the first tiles frame (rows_reader); the plan for
    /// GET <unique_name>/comb under comb_mtx.
    bool band = false;
    std::mutex comb_mtx;
    gnss::CombWatch watch;
    std::map<std::string, gnss::ChainComb> combs;
    std::vector<int> stations;
    int n;
    size_t ntri;
    int num_elements, num_local_freq, n_live, hops_per_record, samples_per_data_set;
    int64_t samples_per_hop;
    int frames_per_bin, every_frames;
    size_t out_bytes;
    std::vector<uint32_t> xtab;

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<LiveEntry> live_q;
    std::deque<BasisEntry> basis_q;
    std::deque<RowsEntry> rows_q;

    // the bin being summed (main_thread's)
    int64_t bin = -1, bin_seq0 = -1, bin_seq1 = -1;
    std::vector<int32_t> bin_fid, bin_frames, bin_vec;
    std::vector<double> sum_proj, sum_corr;  ///< [slot][ntri][2]
    std::vector<float> fr_re, fr_im;         ///< one channel's correction for one frame
    std::vector<float> ur, ui, qr, qi, coef; ///< its vectors, its basis, project_off scratch
    int out_id = 0;

    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& frames_total;
    kotekan::prometheus::Gauge& vectors_gauge;
    kotekan::prometheus::Gauge& ms_gauge;
};

#endif // GNSS_N2_ROWS_SUBTRACT_HPP
