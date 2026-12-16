/**
 * @file
 * @brief One satellite's data symbols, demodulated as records arrive.
 *  - gnss::NavSymbolTrack
 */

#ifndef GNSS_NAV_SYMBOLS_HPP
#define GNSS_NAV_SYMBOLS_HPP

#include <complex> // for complex
#include <cstdint> // for int8_t
#include <deque>   // for deque

namespace gnss {

/**
 * @class NavSymbolTrack
 * @brief One satellite's data symbols from its records, decided as they arrive.
 *
 * The records are summed per code period: a record holding a code-period boundary (head energy
 * below its prompt's) ends one period at its head, and its tail starts the next.
 *
 * With a pilot, the data component (GPS_L5_I_NH) is despread at the pilot's code phase and
 * carrier (cudaGnssTrack's data block), so each record's data prompt is the pilot prompt turned
 * by the components' fixed carrier offset (90 degrees between L5's I5 and Q5) times the symbol's
 * sign. The caller puts both on one carrier reference that follows the carrier from record to
 * record: the pilot's assembler rotation (gnss::REC_PHI0). A period is one symbol, and the
 * boundary record's pilot is split between the two by the head's share. Symbol k is decided once
 * k+1 has ended, against the pilot summed over symbols k-1 to k+1: the reference is centred on
 * the symbol, so a residual carrier, which turns both components alike, cancels. The decision is
 * the sign of the data along the pilot turned by the expected offset and by the residual angle
 * measured from the squared symbols.
 *
 * Without a pilot (GW_1202, whose ranging half carries the data sign), a frequency-locked loop
 * on the squared periods, which the sign does not reach, measures the carrier the tracker left,
 * and each period is turned back by it. A symbol is one period or two; two are paired the way
 * that gives the larger symbols, since the sign changes only between symbols. Symbol k is decided
 * once k+1 has ended, against the phase of the squared symbols k-1 to k+1, kept continuous
 * across the squaring's half-turn ambiguity. A pairing is chosen once its symbols have been
 * PAIR_MARGIN stronger than the other way's for PAIR_CHOOSE periods in a row, and changed only
 * when the other way's stay that much stronger for @c pair_hold periods, so a stretch of the
 * message where both ways look alike (a run of one sign) neither chooses nor flips it.
 *
 * Either way the decisions' overall sign is open, and a decoder resolves it (a CRC).
 *
 * A record that does not follow the previous one, a period of the wrong length, a change of
 * pairing, or @ref reset starts a new stream: the decisions so far are dropped, and symbol 0 is
 * the second whole symbol after it, the first one being its reference's lead. @ref n_end counts
 * the streams each of these ends.
 *
 * With @c exact_edges the caller places each boundary from the record's code phase
 * (@ref period_edge_frac), and a period's length is measured from the two boundaries' positions
 * rather than counted in records: one within PERIOD_TOL records of the nominal length is kept,
 * and a boundary within PERIOD_TOL of the previous one is that one again, placed by the next
 * record's code model (two records' models differ by ~0.01 sample), so the record adds to the
 * period it started. With one-record periods, a period two records long holds a boundary that
 * neither record placed (one each side of PERIOD_LEAD), and is ended as two.
 */
class NavSymbolTrack {
public:
    /// One record, on the pilot's carrier reference if there is one.
    struct Rec {
        long long seq = 0;          ///< the record's first sample
        double utc = 0.0;           ///< the record's capture UTC
        std::complex<double> pilot; ///< pilot prompt; unused without a pilot
        std::complex<double> data;  ///< data prompt
        std::complex<double> head;  ///< data prompt before the code-period boundary
        /// Where the record's code-period boundary falls, as a share of the record from its
        /// start; >= 1 = none. Data head energy over prompt energy, or, with exact_edges, the
        /// boundary's place from the code phase, down to -PERIOD_LEAD for one just before the
        /// record that the previous record's model put just after it.
        double head_frac = 1.0;
        /// With exact_edges: where the tracker split the head off, as a share of the record
        /// (its energy share); >= 1 = no split.
        double split_frac = 1.0;
    };

    /// Periods in a row the other pairing must lead by PAIR_MARGIN before the pairing changes
    /// (~1 s of GW_1202's 2 ms periods).
    static constexpr int PAIR_HOLD = 500;
    /// Periods in a row a pairing must lead by PAIR_MARGIN to be chosen in a new stream.
    static constexpr int PAIR_CHOOSE = 100;
    /// How much stronger, as a ratio less one, one pairing's symbols must be to lead.
    static constexpr double PAIR_MARGIN = 0.1;
    /// With exact_edges: a period's length may be this many records off its nominal length
    /// (more is a jump of the code model, ~200 chips for GW_1202), and a boundary this close to
    /// the previous one is the same boundary.
    static constexpr double PERIOD_TOL = 0.1;
    /// With exact_edges: how far before a record's start, in records, a boundary placed by its
    /// code model still counts (@ref period_edge_frac's lead), so that one the previous record's
    /// model put just past its end is not lost. Consecutive records' models place a boundary
    /// ~0.01 sample apart, and up to ~150 samples apart at some seed updates.
    static constexpr double PERIOD_LEAD = 0.01;

    /// @p symbol_records records per symbol in @p periods_per_symbol code periods (1 with a
    /// pilot), @p rec_samples samples and @p rec_dt seconds per record, @p offset_rad the data
    /// carrier's offset from the pilot's, and @p keep the decisions held for export. With
    /// @p short_ok a period one record short is kept: when the caller drops the records that
    /// hold a boundary (@ref symbol_edge_frac), the boundary crossing a record edge shortens one.
    /// With @p exact_edges the boundaries are placed from the code phase (see the class note).
    /// Without a pilot and with two periods to a symbol, a change of pairing needs the other
    /// way ahead for @p pair_hold periods in a row; 0 chooses and changes it at the first
    /// crossing of the two ways' running means, without PAIR_MARGIN or PAIR_CHOOSE.
    NavSymbolTrack(int symbol_records, int periods_per_symbol, long long rec_samples, double rec_dt,
                   bool pilot, double offset_rad, size_t keep, bool short_ok = false,
                   bool exact_edges = false, int pair_hold = PAIR_HOLD);

    /// Add the next record.
    void push(const Rec& r);
    /// Why a stream ended: a record that did not follow on, a period of the wrong length, a change
    /// of pairing, a loss of signal (@ref end_if_lost), a new satellite in the slot, or a record
    /// without the satellite's pilot or data.
    enum End { END_GAP, END_PERIOD, END_PAIRING, END_LOST, END_SLOT, END_INPUT, N_END };

    /// Start a new stream, for @p why (END_SLOT or END_INPUT).
    void reset(End why);
    /// End the stream once its decisions' SNR, having reached @p min_snr_db, falls below it, so
    /// that the decisions after a loss of signal start a new stream: without a pilot the sign
    /// rides the phase reference, which a loss can turn half a cycle. True if it ended one.
    bool end_if_lost(double min_snr_db);

    double t0 = 0.0;        ///< UTC of the start of symbol 0 of this stream
    double t_last = 0.0;    ///< UTC of the start of the newest decision, symbol n_sym - 1
    long long n_sym = 0;    ///< symbols decided in this stream
    std::deque<int8_t> sym; ///< the newest decisions, +-1; back() is symbol n_sym - 1
    /// Their projections on the decision axis, in units of the reference's amplitude over a
    /// symbol (+-1 for data and pilot of equal power, as L5's).
    std::deque<float> soft;
    /// Their |LLR|: 2 A |y| / sigma^2 for a projection y = +-A plus Gaussian noise of variance
    /// sigma^2 on the decision axis, so p = 1 / (1 + e^|LLR|) is the chance a decision is wrong.
    /// sigma^2 is the running mean power across the axis, where only noise falls, and A^2 the
    /// power along it less that, and less two standard errors of the two means. Without a pilot
    /// the means take the axis of the symbol's neighbours alone, which its own noise does not
    /// turn. The projection, not the soft value: dividing by the reference's own noisy amplitude
    /// makes the soft values' tails heavier than the noise's.
    std::deque<float> llr;
    long long n_restart = 0;     ///< streams started after the first
    long long n_end[N_END] = {}; ///< streams with decisions ended, by why
    double residual_rad = 0.0;   ///< with a pilot: the measured offset beyond offset_rad
    double carrier_hz = 0.0;     ///< without one: the carrier the frequency-locked loop measures

    /// The decisions' SNR, dB, from the mean and spread of the soft values' magnitude.
    double snr_db() const;
    /// Data prompt power over pilot prompt power per record, dB: ~0 for components of equal
    /// power, and the data's SNR below that when its despread finds nothing.
    double data_pilot_db() const;
    long long n_records = 0;   ///< records pushed
    long long n_boundary = 0;  ///< of which held a code-period boundary
    long long n_pair_kept = 0; ///< times the other pairing led by PAIR_MARGIN and fell back
                               ///< before pair_hold periods: changes the hysteresis held off

private:
    struct Sym {
        std::complex<double> data, pilot;
        double t_start;
    };
    void restart(End why);
    void end_period(const Sym& s, double len);
    bool _snr_reached = false; ///< this stream's SNR has reached end_if_lost's level
    void end_symbol(const Sym& s);
    /// Decide a symbol: its projection on the decision axis, its soft value, and the symbol on
    /// an axis that does not depend on its own noise (for the llr's amplitude and noise).
    void decide(double t_start, double proj, double v, std::complex<double> ax);

    const int _period_records;
    const int _periods_per_symbol;
    const long long _rec_samples;
    const double _rec_dt;
    const bool _pilot;
    const bool _short_ok;
    const bool _exact;
    const int _pair_hold;
    const std::complex<double> _unturn; ///< e^{-i offset_rad}
    const size_t _keep;

    long long _next_seq = -1;
    bool _in_period = false; ///< a boundary has been seen: _cur started at one
    Sym _cur{};
    int _cur_records = 0;
    long long _cur_seq = 0;   ///< with exact_edges: the record holding _cur's starting boundary
    double _cur_frac = 0.0;   ///< and the boundary's place in it (Rec::head_frac)
    std::deque<Sym> _ended;   ///< the last two symbols ended: the newest awaits its decision
    std::complex<double> _sq; ///< running mean of the squared unit projections
    double _m1 = 0.0, _m2 = 0.0;
    double _pp = 0.0, _qq = 0.0; ///< running means of the power along and across the axis
    long long _n_axis = 0;       ///< decisions in those means, since the last reset
    double _pow_data = 0.0, _pow_pilot = 0.0; ///< running means of the prompts' power

    // Without a pilot.
    std::complex<double> _fll;     ///< running mean of the squared periods' unit phase steps
    std::complex<double> _last_sq; ///< the previous period squared
    bool _have_sq = false;
    double _phase = 0.0;     ///< the loop's carrier phase at the latest period
    long long _n_period = 0; ///< periods in this stream
    Sym _last{};             ///< the previous period, turned back
    bool _have_last = false;
    double _pair_e[2] = {0.0, 0.0}; ///< running mean of the paired symbols' power, per parity
    long long _pair_n[2] = {0, 0};
    int _parity = -1;      ///< the pairing in use; -1 until chosen
    int _pair_lead = 0;    ///< periods in a row _lead_parity has led by PAIR_MARGIN
    int _lead_parity = -1; ///< the pairing _pair_lead counts for
    double _th = 0.0;      ///< the reference phase, continuous
    bool _have_th = false;
};

/// Where a record starts a symbol of @p symbol_chips chips on a code longer than the symbol
/// (GLONASS P: 4 ms symbols on a 1 s code): the share of the record before the edge, in [0, 1),
/// or 1 when the record holds none.
///
/// The physical code phase at the record is formed as ChannelizedReplicaBank::phase_from_arg
/// forms it, from the record's code argument @p cp_arg and Doppler @p doppler_hz (gnssRecord.hpp
/// slots 2 and 1) at its first sample @p seq, so the argument must be reduced mod a multiple of
/// @p symbol_chips (the assembler's record_cp_mod_chips). @p carrier_hz is the signal's nominal
/// carrier, as the generators take it.
double symbol_edge_frac(double cp_arg, double doppler_hz, long long seq, long long rec_samples,
                        double chip_rate, double sample_rate, double carrier_hz,
                        double code_doppler_sign, double symbol_chips);

/// Where a record holds a boundary of a code of @p period_chips chips, from its code phase as
/// @ref symbol_edge_frac forms it (the code argument @p cp_arg reduced mod a multiple of
/// @p period_chips): the share of the record before the boundary, in [-@p lead, 1), or 1 when
/// the record holds none. A boundary up to @p lead records before the record's start counts,
/// negative, so that one the previous record's model put just past its end is not lost.
double period_edge_frac(double cp_arg, double doppler_hz, long long seq, long long rec_samples,
                        double chip_rate, double sample_rate, double carrier_hz,
                        double code_doppler_sign, double period_chips, double lead);

} // namespace gnss

#endif // GNSS_NAV_SYMBOLS_HPP
