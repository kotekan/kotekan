/**
 * @file
 * @brief Semi-codeless GPS P(Y) on L2: each satellite's voltage despread with the public P code
 *        and dumped over its W bits (GnssPwDespread).
 */

#ifndef GNSS_PW_DESPREAD_HPP
#define GNSS_PW_DESPREAD_HPP

#include "gpsPCode.hpp" // for Tables

#include <complex> // for complex
#include <cstddef> // for size_t
#include <cstdint> // for int64_t, int8_t, int16_t, uint32_t
#include <deque>   // for deque
#include <map>     // for map
#include <utility> // for pair
#include <vector>  // for vector

namespace gnss {

/**
 * One satellite's model from its L2C track, at input sample @c sample: the P chip of GPS week
 * @c week there (@c chip_int + @c chip_frac, the code phase to start a search at), the carrier
 * phase left after the input's mix to the L2 carrier (@c carrier_cycles, mod 1), and its rate
 * and acceleration. @c arc is the tracker's phase arc: a new one restarts the axis estimate.
 */
struct PwModel {
    int prn = 0;
    int64_t sample = 0;
    int week = 0;
    int64_t chip_int = 0;
    double chip_frac = 0.0;
    double carrier_cycles = 0.0;
    double doppler_hz = 0.0;
    double doppler_hz_per_s = 0.0;
    int64_t arc = 0;
};

/**
 * One satellite's dumps j0 .. j0 + record_dumps - 1 of GPS week @c week: dump j sums the
 * despread voltage over P chips [N j, N j + N) of the week, carrier wiped by the model.
 * @c axis_cycles is half the phase of sum(dump^2) over the last axis_s, in cycles: the W bits'
 * axis in the dumps' I/Q plane, up to a sign. @c code_offset_chips is the tracked code phase
 * less the model's.
 */
struct PwRecord {
    int prn = 0;
    int week = 0;
    int64_t j0 = 0;
    float axis_cycles = 0.0f;
    float code_offset_chips = 0.0f;
    int64_t end_sample = 0; ///< the input sample after the last dump
    std::vector<std::complex<float>> dumps;
};

/// PwDespread's settings: see GnssPwDespread's config.
struct PwParams {
    int dump_chips = 22;
    int record_dumps = 6975;
    double search_chips = 2.0;
    double search_step = 0.5;
    double ref_chips = 12.0;
    double search_s = 6.0;
    double detect_sigma = 4.0;
    double dll_spacing = 0.5;
    double dll_s = 2.0;
    double dll_gain = 0.25;
    int tap_stride = 4;
    double lose_sigma = 3.0;
    int lose_windows = 30;
    double axis_s = 1.0;
    int max_searching = 2;
    double retry_s = 10.0;
    double model_max_age_s = 10.0;
};

/// One satellite's state for get_status.
struct PwStatus {
    int prn = 0;
    const char* state = "";
    double offset_chips = 0.0; ///< tracked code phase less the model's
    double excess = 0.0;       ///< prompt dump power over the noise tap's, less 1
    double cn0_dbhz = 0.0;     ///< from excess; 0 before the first window
    double axis_cycles = 0.0;
    double carrier_corr_hz = 0.0; ///< the carrier loop's correction to the model
    bool holding = false;         ///< tracking, with the loop holding: too weak to steer
    long long records = 0, searches = 0, losses = 0, broken = 0;
};

/**
 * Despreads complex int8 input at @p sample_rate about the LO @p lo_hz with each satellite's
 * P code at its tracked code phase, and dumps the result over the W bits.
 *
 * The input is mixed to the L2 carrier once (a table, since the offset from the LO is a
 * rational fraction of the sample rate with a small denominator) and kept as a running sum, so
 * that a chip's voltage is the difference of two sums: each satellite then costs a few
 * operations per chip and per code offset, and the carrier is wiped once per dump (under 0.02
 * cycles of Doppler turn across one). The running sums are 32-bit and wrap, which leaves every
 * difference exact.
 *
 * A satellite with a model starts by searching (at most max_searching at a time): the dump
 * power at code offsets within +-search_chips of the model, over search_s, against a noise tap
 * ref_chips off; a miss waits retry_s times the misses in a row (at most six) before the next
 * search. A peak over detect_sigma starts tracking there: an early/late loop on the dump
 * power at +-dll_spacing, run every dll_s with the code rate from the carrier model (so the
 * loop only follows the ionosphere's code-carrier divergence). Each record_dumps dumps that
 * start on a record boundary and see no gap make a record. A window under lose_sigma holds the
 * loop (the code keeps the carrier-aided rate), so a weak satellite still sends its dumps; the
 * last lose_windows windows together under lose_sigma, or a tracked phase more than
 * search_chips + 2 chips off the model, send it back to searching. A carrier loop measures the
 * carrier the model leaves in the dumps (sum(z^2) from one record to the next) and folds it into
 * the wipe, so that the axis, estimated over axis_s, holds still. Its correction stays within
 * half the range that measurement tells apart (+-8.3 Hz with 15 ms records): further out a
 * noise step could leave it a whole alias off, where the signal no longer pulls it back.
 *
 * Not safe for concurrent use.
 */
class PwDespread {
public:
    PwDespread(double sample_rate, double lo_hz, double carrier_hz, const PwParams& params,
               const gps_p::Tables& tables);

    /// Take the satellites' models: new PRNs wait to search, PRNs left out stop. A tracked
    /// satellite keeps its own code phase and its carrier wipe's phase, and takes the carrier's
    /// rate. A satellite stops when its
    /// model is model_max_age_s older than the input.
    void set_models(const std::vector<PwModel>& models);

    /// Despread @p n samples from input sample @p seq, appending finished records to @p out.
    void process(const int8_t* iq, size_t n, int64_t seq, std::vector<PwRecord>& out);

    std::vector<PwStatus> status() const;

    /// Samples of running sum kept before each block: the earliest tap's reach.
    size_t lookbehind() const {
        return _lookbehind;
    }

private:
    enum class State { WAIT, SEARCH, TRACK };

    struct Sat {
        PwModel model;
        State state = State::WAIT;
        // The next dump: dump j of the week, starting at input sample pos_int + pos_frac.
        int week = 0;
        int64_t j = 0;
        int64_t pos_int = 0;
        double pos_frac = 0.0;
        double offset = 0.0; ///< chips added to the model's code phase by search and loop
        std::vector<double> taps, power; ///< taps[0] is the prompt in tracking
        std::vector<int64_t> count;      ///< dumps in each tap's power
        int stride = 1;                  ///< taps past the first run every stride dumps
        // The carrier wipe and code rate, refreshed every REFRESH dumps: the next dump's wipe,
        // its turn per dump, and the samples per chip.
        std::complex<double> rot, rot_step;
        double step = 0.0;
        int refresh = 0;
        // The X1 and X2 indices of dump code_j's first chip (X2's negative in the week's first
        // PRN chips).
        int64_t code_j = -1, i1 = 0, i2 = 0;
        // The carrier loop: the wipe's correction, corr_cycles at input sample corr_sample and
        // turning at corr_hz, and the record-to-record product of sum(z^2) it measures with.
        double corr_cycles = 0.0, corr_hz = 0.0;
        int64_t corr_sample = 0;
        std::complex<double> fll, prev_q;
        int fll_n = 0;
        int64_t prev_j0 = -1;
        int64_t n_dumps = 0, window_dumps = 0;
        std::deque<std::pair<double, double>> recent; ///< (excess, sigma) of the last windows
        bool holding = false; ///< the last window was under lose_sigma: the loop held
        int misses = 0;       ///< searches in a row that found nothing
        int64_t retry_at = 0; ///< input sample before which it does not search again
        double excess = 0.0;
        // The record being filled.
        bool rec_ok = false;
        PwRecord rec;
        std::complex<double> rec_q;
        // The axis over the last axis_records records.
        std::deque<std::complex<double>> axis_q;
        double axis = 0.0;
        int64_t axis_arc = -1;
        long long records = 0, searches = 0, losses = 0, broken = 0;
    };

    double doppler_at(const Sat& s, double dt) const;
    double carrier_at(const Sat& s, double dt) const;
    /// The carrier loop's correction to the model's carrier at input sample @p sample, cycles.
    double correction_at(const Sat& s, double sample) const;
    /// Put @p s at the first dump of its model's code starting at or after input sample @p x.
    void seed(Sat& s, int64_t x);
    void start_search(Sat& s, int64_t x);
    /// Move @p s's code phase later by @p chips.
    void shift(Sat& s, double chips);
    /// Dumps for @p s that the running sums in hand cover: true when its window filled.
    bool run_window(Sat& s, std::vector<PwRecord>& out);
    /// A filled window: the search's verdict, or the loop's step and its lock check.
    void end_window(Sat& s);
    void finish_dump(Sat& s, const std::complex<float>& z, int64_t end_sample,
                     std::vector<PwRecord>& out);

    double _fs, _chip_per_sample, _chip_per_cycle;
    PwParams _p;
    const gps_p::Tables& _tables;
    // X1 and X2 packed 64 chips a word, chip k at bit k % 64 of word k / 64, and continued a
    // word past their period, so that any 64-chip window of the periodic code is two words.
    std::vector<uint64_t> _x1, _x2;
    int64_t _week_dumps;
    // The mix to the L2 carrier: sample n is multiplied by _mix[n mod _mix_den].
    int64_t _mix_den;
    std::vector<int16_t> _mix; // re, im
    size_t _lookbehind, _lookahead;
    // Running sums: _sum[2 i], _sum[2 i + 1] is the mixed input summed over samples before
    // _base + i, valid from sample _valid_from.
    std::vector<uint32_t> _sum;
    std::vector<int32_t> _mixed; ///< a block of mixed input
    int64_t _base = 0, _end = 0, _valid_from = 0;
    bool _have = false;
    std::map<int, Sat> _sats;
};

} // namespace gnss

#endif // GNSS_PW_DESPREAD_HPP
