/**
 * @file
 * @brief Data symbols of a pilot chain's data component, decided as the records arrive.
 *  - GnssNavSymbols : public kotekan::Stage
 */

#ifndef GNSS_NAV_SYMBOLS_STAGE_HPP
#define GNSS_NAV_SYMBOLS_STAGE_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "gnssNavSymbols.hpp"  // for NavSymbolTrack
#include "restServer.hpp"      // for connectionInstance

#include <mutex>  // for mutex
#include <string> // for string
#include <vector> // for vector

/**
 * @class GnssNavSymbols
 * @brief Each satellite's data symbols, decided as the records arrive (gnss::NavSymbolTrack):
 *        from a data component's records against its pilot chain's (cudaGnssTrack's data
 *        block), or, with no pilot_buf, from a data-modulated chain's own (GW_1202).
 *
 * With a pilot the two record buffers come from GnssGpuRecordAssemble stages fed by one
 * cudaGnssTrack, so their frames pair up by sample_seq and their slots by PRN. A slot whose
 * pilot or data record has no job, or whose PRN changes, starts a new stream.
 *
 * @par REST
 * GET `<unique_name>/get_status`: one row per slot with decisions, {prn, n_sym, n_restart, n_end
 * (the streams ended, by why: {gap, period, pairing, lost, slot, input}), t0,
 * t_last (the start of symbol n_sym - 1, host-labelled UTC), stream_id, snr_db, residual_deg,
 * carrier_hz, data_pilot_db, n_records, n_boundary, n_pair_kept (NavSymbolTrack's counts),
 * nav_obs} (t0 the stream's start, host-labelled UTC, and stream_id it in ms, as out_buf's rows),
 * nav_obs in the combiner's form (bit_export) holding the newest @c symbol_export decisions:
 * {utc_ref, rec_dt, phase: 0, br, bits: [[index, sign]], soft: [10 x value]}, symbol `index`
 * starting at utc_ref + index * br * rec_dt and utc_ref the oldest one's start, and soft each
 * decision's projection in units of the reference's amplitude (NavSymbolTrack::soft), 10x and
 * rounded. The broker's
 * --cnav-combiner reads it.
 *
 * @buffer pilot_buf (optional) The pilot chain's records (gnssRecord.hpp), one record per
 *     frame.
 *     @buffer_format n_prn * record_stride(n_elements) float32
 *     @buffer_metadata GnssChanMetadata
 * @buffer data_buf The data component's records, as pilot_buf's.
 *     @buffer_format n_prn * record_stride(n_elements) float32
 *     @buffer_metadata GnssChanMetadata
 * @buffer out_buf (optional) Each slot's new decisions as they are made, for the nav-symbol feed
 *     (GnssNavSymbolSend): a frame whenever a record decides any, each decision with its
 *     confidence (gnss::nav_conf of NavSymbolTrack::llr). Never waited on: with no empty frame
 *     the rows are dropped and counted, so a stalled feed cannot hold the records back.
 *     @buffer_format gnss::nav_sym_frame_bytes(n_prn): an int32 row count, 4 bytes, then
 *         72 B gnss::NavSymRow rows (gnssNavSym.hpp)
 *     @buffer_metadata none
 *
 * @conf n_prn           Int. PRN slots per record.
 * @conf n_elements      Int. Element blocks per record.
 * @conf hops_per_record Int. Hops per record.
 * @conf fft_length      Int. Samples per hop.
 * @conf sample_rate     Double. Sample rate, Hz.
 * @conf symbol_records  Int. Records per symbol.
 * @conf periods_per_symbol Int (default 1). Data code periods per symbol: 1 with a pilot, 1 or
 *                       2 without (GW_1202's 4 ms symbols span two 2 ms frames).
 * @conf offset_deg      Double, with a pilot. The data carrier's phase offset from the pilot's,
 *                       degrees (90 for GPS L5's I5 and Q5).
 * @conf symbol_export   Int (default 1500). Decisions per slot in get_status.
 * @conf symbol_chips    Double (default 0 = off). Without a pilot, on a code longer than its
 *                       symbols (GLO_L2P: 20440, the 4 ms symbols of the 1 s code): the symbol
 *                       edges come from each record's code phase (gnss::symbol_edge_frac), not
 *                       from the tracker's code-period boundary, and a record holding one adds
 *                       nothing to either symbol. data_buf's assembler must reduce the code
 *                       argument mod a multiple of it (record_cp_mod_chips). Needs chip_rate and
 *                       carrier_hz, and periods_per_symbol 1.
 * @conf min_snr_db      Double (default none). A slot whose decisions' SNR (get_status snr_db)
 *                       is below it writes nothing to out_buf, and its decisions meanwhile are
 *                       dropped: with no decoder to show a stream is a signal (GLO_L2P, anchored
 *                       from geometry), a slot without one must not feed its noise on.
 * @conf restart_below_min_snr Bool (default false). With min_snr_db: a stream whose SNR falls
 *                       below it, having reached it, ends there (NavSymbolTrack::end_if_lost), so
 *                       the decisions after a loss of signal start a new stream that its anchor
 *                       must place again, rather than carrying a sign the loss may have turned.
 * @conf sync_word       String (default none). A frame sync pattern of '+' and '-' (GLO_L2P: the 32
 *                       symbols that open every 4 s frame). Each stream scans its decisions for
 *                       it; a match within @c sync_max_errors fixes the stream's polarity, and
 *                       from then on out_buf's rows and get_status's bits and soft carry the TRUE
 *                       sign (decision x polarity). A later sync of the other sign is a slip: the
 *                       polarity follows it. A stream's first sync, and one off the
 *                       @c sync_period grid of the last, is taken only with at most one error. A
 * new stream starts unresolved (polarity 0: decisions as decided). get_status adds sync: {polarity,
 *                       n_sync, n_flip, last (stream index of the newest sync's first symbol),
 *                       last_err}.
 * @conf sync_max_errors Int (default 2). Mismatched symbols a sync may have.
 * @conf sync_period     Int (default 0 = none). Symbols from one sync to the next (GLO_L2P 1000).
 * @conf period_chips    Double (default 0 = off). The code period, chips (GW_1202: 4092). Each
 *                       code-period boundary is placed from the record's code phase
 *                       (gnss::period_edge_frac) instead of from its head energy, and the
 *                       records' head split (REC_PH_*) is kept. GW_1202 needs it: its head
 *                       before a boundary is the previous period's CSK half, where the replica is
 *                       zero, so the head energy does not say where the boundary falls; and the
 *                       tracker makes no head split for a boundary in a record's first hop, which
 *                       the code Doppler carries every boundary through as it crosses a record
 *                       edge. data_buf's REC_CP must be reduced mod a multiple of it (GW_1202's
 *                       is, mod its 4092-chip code). Needs chip_rate and carrier_hz; not with
 *                       symbol_chips.
 * @conf pair_hold_periods Int (default NavSymbolTrack::PAIR_HOLD, 500). With two periods to a
 *                       symbol, the periods in a row the other pairing must lead by
 *                       NavSymbolTrack::PAIR_MARGIN before the pairing changes; 0 chooses and
 *                       changes it at the first crossing of the two pairings' running means.
 * @conf chip_rate       Double, with symbol_chips or period_chips. The code's chip rate, Hz.
 * @conf carrier_hz      Double, with symbol_chips or period_chips. The signal's nominal carrier,
 *                       Hz.
 */
class GnssNavSymbols : public kotekan::Stage {
public:
    GnssNavSymbols(kotekan::Config& config, const std::string& unique_name,
                   kotekan::bufferContainer& buffer_container);
    ~GnssNavSymbols() override;
    void main_thread() override;

private:
    void get_status_callback(kotekan::connectionInstance& conn);
    /// Add one record pair, @p pilot and @p data, to every slot's track.
    void push_records(const float* pilot, const float* data, long long seq);
    /// Write the decisions made since the last call to out_buf, if any.
    void emit_symbols();
    /// Scan slot @p p's decisions since the last scan for the sync word (under _m).
    void scan_sync(int p);

    Buffer* _pilot_buf;
    Buffer* _data_buf;
    int _n_prn, _n_elem, _symbol_records;
    long long _rec_samples;
    double _rec_dt;
    double _sample_rate;
    double _symbol_chips = 0.0, _period_chips = 0.0, _chip_rate = 0.0, _carrier_hz = 0.0;
    double _min_snr_db;
    bool _restart_below_min_snr = false;

    std::mutex _m; ///< guards _tracks and _prn against get_status
    std::vector<gnss::NavSymbolTrack> _tracks;
    std::vector<int> _prn; ///< the PRN each track follows; 0 = none

    /// A stream's frame-sync polarity (sync_word).
    struct SyncState {
        double t0 = -1.0;      ///< the stream (track t0) this state belongs to
        long long scanned = 0; ///< decisions scanned: the next window ends at this index
        int pol = 0;           ///< +1 / -1: the factor that makes decisions true; 0 unresolved
        long long last = -1;   ///< stream index of the newest sync's first symbol
        long long n_sync = 0, n_flip = 0;
        int last_err = -1;
    };
    std::vector<int8_t> _sync_word; ///< +-1; empty = no sync scan
    int _sync_max_err = 2;
    long long _sync_period = 0;
    std::vector<SyncState> _sync;

    Buffer* _out_buf = nullptr;
    int _out_frame = 0;
    std::vector<long long> _sent_n; ///< per slot: n_sym when last written to out_buf
    std::vector<double> _sent_t0;   ///< per slot: the stream (t0) _sent_n counts in
    long long _n_dropped = 0;       ///< out_buf frames dropped for want of an empty one
};

#endif // GNSS_NAV_SYMBOLS_STAGE_HPP
