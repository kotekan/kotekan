#ifndef GNSS_REC_SUM_STAGE_HPP
#define GNSS_REC_SUM_STAGE_HPP

#include "Config.hpp"
#include "Stage.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "gnssRecSum.hpp"
#include "prometheusMetrics.hpp"
#include "restServer.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>

/**
 * @class GnssRecSum
 * @brief Sums the 10-ms record stream of all nodes and writes the sums to files: per satellite,
 *        channel and dish input the power, and for satellites with a known direction the steered
 *        sum with the carrier taken out (gnssRecSum.hpp says what is computed, gnssRecFile.hpp how
 *        it is written, gnss-broker's gnss_rec_read.py what it means).
 *
 * The stage's thread does the sums and writes the files. The buffer in front of it must hold the
 * frames of the longest write. Nothing is fatal once the stage runs: a frame that is damaged or
 * made for something else is refused and counted, a missing direction or reference leaves the
 * power, and with a full disk the rows are counted and dropped.
 *
 * @par buffers
 * @buffer in_buf  record stream frames (gnssRecStream.hpp), from a bufferRecv with
 *                 allow_short_frames.
 *
 * @conf base_dir         String. The files are <base_dir>/<YYYYMMDD>/rec_<YYYYMMDD>T<HHMMSS>Z.grd.
 * @conf dirs_file        String. The table of directions that gnss_rec_dirs.py keeps up to date.
 * @conf model_file       String. JSON with the reference phasors, bands/<model_key>: 128 [re, im].
 * @conf positions_file   String. JSON with the dish positions, positions_by_dish/<0..63>: east,
 *                        north, up in m. The stage does not start without them.
 * @conf chains           Table by chain name: @c model_key (string), @c on (bool, default true),
 *                        @c needs_signs (bool, default false: true for symbols shorter than a
 *                        record), @c n_win (int, default 1: windows of 96 records in a row) and
 *                        @c phase (bool, default true: keep the phase of every record). Chains of
 *                        a frame that are not named here are left out.
 * @conf left_out_inputs  Int list, default []. Inputs that the reference sum leaves out.
 * @conf close_after_s    Double, default 120. A half silent for so long has its rows written.
 * @conf file_s           Double, default 3600. A new file at every multiple of it.
 * @conf min_free_gb      Double, default 1000. With less room on the disk nothing is written.
 * @conf check_clock      Bool, default true. Frames that end more than 5 s after or 300 s before
 *                        this host's clock give power only. false for recorded data.
 *
 * @par REST
 * GET `/<unique_name>/state`: the halves, chains, direction table, open file and counters, as of
 * the last second.
 *
 * @par Metrics
 * @metric kotekan_gnss_rec_sum_frames_total       By result: used, repeated, refused.
 * @metric kotekan_gnss_rec_sum_records_total      By chain and kind: complex, doubtful,
 *         no_direction, no_reference, no_signs, skipped (the first that applies).
 * @metric kotekan_gnss_rec_sum_epochs_total       Restarts of a sender or its F-engine.
 * @metric kotekan_gnss_rec_sum_rows_total         Rows written, by chain.
 * @metric kotekan_gnss_rec_sum_rows_lost_total    Rows that could not be written.
 * @metric kotekan_gnss_rec_sum_bytes_total        Bytes written.
 * @metric kotekan_gnss_rec_sum_writing            1, or 0 while nothing can be written.
 * @metric kotekan_gnss_rec_sum_half_age_seconds   Since the last frame, by node and half.
 * @metric kotekan_gnss_rec_sum_table_age_seconds  Age of the direction table.
 * @metric kotekan_gnss_rec_sum_write_seconds      The longest write of the last minute or two.
 */
class GnssRecSum : public kotekan::Stage {
public:
    GnssRecSum(kotekan::Config& config, const std::string& unique_name,
               kotekan::bufferContainer& buffer_container);
    ~GnssRecSum() override;
    void main_thread() override;

private:
    /// A counter that follows a total.
    struct Total {
        kotekan::prometheus::Counter* metric = nullptr;
        uint64_t last = 0;
        void follow(uint64_t now) {
            metric->inc(now - last);
            last = now;
        }
    };
    struct ChainTotals {
        std::array<Total, gnss_rec::N_KIND> records;
        Total rows;
    };

    /// Brings the metrics and the state up to date.
    void publish(double now);

    Buffer* _in_buf;
    std::unique_ptr<gnss_rec::RecSum> _sum; ///< of the stage's thread alone

    std::mutex _mtx;
    std::string _state; ///< JSON, under _mtx

    Total _used, _repeated, _refused, _epochs, _rows_lost, _bytes;
    std::map<std::string, ChainTotals> _chains;
    kotekan::prometheus::Gauge &_writing, &_table_age, &_write_seconds;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& _half_age;
};

#endif // GNSS_REC_SUM_STAGE_HPP
