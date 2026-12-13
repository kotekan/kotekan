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
 * across the squaring's half-turn ambiguity.
 *
 * Either way the decisions' overall sign is open, and a decoder resolves it (a CRC).
 *
 * A record that does not follow the previous one, a period of the wrong length, a change of
 * pairing, or @ref reset starts a new stream: the decisions so far are dropped, and symbol 0 is
 * the second whole symbol after it, the first one being its reference's lead. @ref n_end counts
 * the streams each of these ends.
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
        double head_frac = 1.0;     ///< data head energy over prompt energy; 1 = no boundary
    };

    /// @p symbol_records records per symbol in @p periods_per_symbol code periods (1 with a
    /// pilot), @p rec_samples samples and @p rec_dt seconds per record, @p offset_rad the data
    /// carrier's offset from the pilot's, and @p keep the decisions held for export. With
    /// @p short_ok a period one record short is kept: when the caller drops the records that
    /// hold a boundary (@ref symbol_edge_frac), the boundary crossing a record edge shortens one.
    NavSymbolTrack(int symbol_records, int periods_per_symbol, long long rec_samples, double rec_dt,
                   bool pilot, double offset_rad, size_t keep, bool short_ok = false);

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
    long long n_restart = 0;     ///< streams started after the first
    long long n_end[N_END] = {}; ///< streams with decisions ended, by why
    double residual_rad = 0.0;   ///< with a pilot: the measured offset beyond offset_rad
    double carrier_hz = 0.0;     ///< without one: the carrier the frequency-locked loop measures

    /// The decisions' SNR, dB, from the mean and spread of the soft values' magnitude.
    double snr_db() const;
    /// Data prompt power over pilot prompt power per record, dB: ~0 for components of equal
    /// power, and the data's SNR below that when its despread finds nothing.
    double data_pilot_db() const;
    long long n_records = 0;  ///< records pushed
    long long n_boundary = 0; ///< of which held a code-period boundary

private:
    struct Sym {
        std::complex<double> data, pilot;
        double t_start;
    };
    void restart(End why);
    void end_period(const Sym& s, int n_rec);
    bool _snr_reached = false; ///< this stream's SNR has reached end_if_lost's level
    void end_symbol(const Sym& s);
    void decide(double t_start, double proj, double v);

    const int _period_records;
    const int _periods_per_symbol;
    const long long _rec_samples;
    const double _rec_dt;
    const bool _pilot;
    const bool _short_ok;
    const std::complex<double> _unturn; ///< e^{-i offset_rad}
    const size_t _keep;

    long long _next_seq = -1;
    bool _in_period = false; ///< a boundary has been seen: _cur started at one
    Sym _cur{};
    int _cur_records = 0;
    std::deque<Sym> _ended;   ///< the last two symbols ended: the newest awaits its decision
    std::complex<double> _sq; ///< running mean of the squared unit projections
    double _m1 = 0.0, _m2 = 0.0;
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
    int _parity = -1; ///< the pairing in use; -1 until chosen
    double _th = 0.0; ///< the reference phase, continuous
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

} // namespace gnss

#endif // GNSS_NAV_SYMBOLS_HPP
