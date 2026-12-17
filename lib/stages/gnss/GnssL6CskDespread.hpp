/**
 * @file
 * @brief QZSS L6 (L62) code-shift-keyed symbols, despread under the QZSS L5 tracker's model.
 *  - GnssL6CskDespread : public kotekan::Stage
 */
#ifndef GNSS_L6_CSK_DESPREAD_HPP
#define GNSS_L6_CSK_DESPREAD_HPP

#include "Config.hpp"
#include "Stage.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "gnssChannelizedReplica.hpp"
#include "gnssNavSym.hpp"
#include "restServer.hpp"

#include "json.hpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <complex>
#include <condition_variable>
#include <deque>
#include <fftw3.h>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

/**
 * @class GnssL6CskDespread
 * @brief QZSS L6 (IS-QZSS-L6): two 2.5575 Mcps codes interleaved chip by chip (5.115 Mcps),
 *        Code 1 (L6D, PRN 193-202) and Code 2 (L6E, PRN 203-212), 10230 chips per 4 ms, both
 *        code shift keyed: each 4 ms symbol is the code rotated by N = 0..255 chips (8 bits), and
 *        there is no pilot. For each satellite the QZSS L5 tracker holds, every 4 ms symbol is
 *        despread at all rotations of both codes and the strongest kept.
 *
 * L6 has no pilot to track, so the model is the satellite's QZSS L5-Q record (the qzss_l5
 * chain's tracker, QZSS_L5_Q_NH, 204600 chips in 20 ms): both signals keep the satellite's time,
 * so the L6 composite chip at a sample is half the L5 chip (5.115 / 10.23 Mcps), the 20 ms NH
 * period holds five 4 ms L6 periods, and the L6 Doppler is the L5 Doppler times
 * 1278.75 / 1176.45. One pass of the replica bank's adjoint over the L6 channels gives a
 * symbol's 20460 chip outputs; the even and the odd chips are each correlated with both codes
 * at every rotation by one FFT, and the code whose peak stands highest over its parity fixes
 * the interleave (the status counts which parity carries which code). Once the strong symbols
 * agree on it, a slot keeps it (par_lock) and tests both only every 16th symbol.
 *
 * Symbols are numbered per slot as GnssCskDespread's frames (receiver time over 4 ms). A
 * message second starts with the 32-bit preamble 0x1ACFFC1D, the four symbols 26, 207, 252, 29,
 * at a QZSST (= GPST) second: each preamble found places the slot's symbols in satellite time,
 * the index NSYM uses (GPST since 1980-01-06 over 4 ms).
 *
 * With out_d_buf and out_e_buf, each anchored slot's symbols go out in satellite time as rows of
 * values (gnss::NavSymRow::value), a code's from when its mean symbol power reaches
 * @c min_out_db until it falls below @c min_out_db - @c min_out_hyst_db, to GnssNavSymbolSend
 * (an input flagged in its @c values). A symbol not despread leaves a gap. The stream id is the
 * slot's anchor offset, so a moved anchor starts a new stream. Symbols wait a little for the
 * workers' stragglers, but not once the records stop despreading the slot (its L5 power under
 * @c min_snr_db): the last ones go out then. Each value carries its confidence
 * (gnss::nav_conf) from its peak and the code's mean symbol power (gnss::csk_log_odds, the other
 * 511 rotations of both parities its rivals).
 *
 * @par REST
 * GET `<unique_name>/get_status`: one row per slot with symbols, {l5_prn, d_prn, e_prn, snr_db_d,
 * snr_db_e, out_d, out_e, live, n_sym, n_drop, preambles_d, preambles_e, parity_d_even,
 * parity_d_odd, parity_lock, utc_ref, id_ref, sym}: out_d and out_e, whether each code's values go out; live,
 * whether the newest record despreads the slot; sym, the newest
 * @c symbol_export symbols as [id, n_d, db_d, n_e, db_e], each code's strongest rotation and its
 * power over the mean of the other rotations, dB.
 *
 * @buffer rec_buf  The QZSS L5 tracker's records.
 *     @buffer_format n_prn * record_stride(n_elements) float32
 *     @buffer_metadata GnssChanMetadata
 * @buffer chan_buf Channelized data as the CPU search reads it: [hop][channel] cfloat32.
 *     @buffer_format n_hops * channel_ids.size() complex64
 *     @buffer_metadata GnssChanMetadata
 * @buffer out_d_buf, out_e_buf Optional. Code 1's and Code 2's values.
 *     @buffer_format gnss::nav_sym_frame_bytes(rows): 8 + 72 B per row (gnssNavSym.hpp)
 *     @buffer_metadata none
 *
 * @conf signal        String. The bank's chip rate and carrier: GAL_E6_C (5.115 Mcps, 1278.75 MHz;
 *                     only the chip grid is used, not the code).
 * @conf l5_carrier_hz Double (default 1176.45e6). The tracker's carrier.
 * @conf prns          List of int. The L5 tracker's slot -> PRN map at start.
 * @conf l6_prns       List of [l5_prn, d_prn, e_prn]: the satellites to despread and their codes.
 * @conf f_offset      Double. The L6 carrier's offset from the tuned frequency, Hz.
 * @conf channel_ids   List of int. The channel each chan_buf column holds.
 * @conf csk_channels  List of int. The channels to despread (the L6 main lobe's).
 * @conf min_snr_db    Double (default 6). A slot is despread while its L5 prompt power stands this
 *                     far over the median slot's.
 * @conf n_workers     Int (default 2). Despread threads.
 * @conf ring_frames   Int (default 16). chan_buf frames kept for the records to catch up.
 * @conf symbol_export Int (default 1000). Symbols per slot in get_status.
 * @conf gps_minus_utc_s Double (default 18). GPS time minus UTC, s (the leap seconds).
 * @conf min_out_db    Double (default 10). A code's values go out once its mean symbol power
 *                     over the other rotations reaches this (noise alone gives ~8 dB).
 * @conf min_out_hyst_db Double (default 0.5). They stop only when it falls below min_out_db
 *                     minus this. The mean jitters by ~0.15 dB near 10 dB, so a code sitting at
 *                     min_out_db does not flap, and noise alone still turns it off.
 * @conf n_elements, hops_per_record, fft_length, sample_rate, spectrum_length, num_taps,
 *       pfb_window, input_type, pfb_time_order  As the tracker's and the search's.
 */
class GnssL6CskDespread : public kotekan::Stage {
public:
    GnssL6CskDespread(kotekan::Config& config, const std::string& unique_name,
                      kotekan::bufferContainer& buffer_container);
    ~GnssL6CskDespread() override;
    void main_thread() override;

private:
    struct RecordBatch {
        long long wstart;
        std::vector<int> prn;
        std::vector<float> dop, arg;
        std::vector<double> utc;
        std::vector<char> active;
    };
    struct ChanFrame {
        long long first_hop = -1;
        int n_hops = 0;
        std::vector<std::vector<std::complex<float>>> data;
    };
    struct Symbol {
        long long id;
        int n_d, n_e;
        float db_d, db_e;
        bool one_par; // correlated on the kept interleave only (par_lock)
    };
    struct Slot {
        int prn = 0;             // the L5 slot's PRN
        int d = -1, e = -1;      // index into _codes, or -1: not an L6 satellite
        std::map<long long, Symbol> sym; // by id; workers finish out of order
        long long n_sym = 0, n_drop = 0, pre_d = 0, pre_e = 0;
        long long par_d[2] = {0, 0}; // which parity (even, odd) carried code D
        // The parity kept for code D (code E the other), or -1: each symbol tests both. Set when
        // PARITY_VOTES strong symbols that tested both mostly agree, and checked likewise.
        int par_lock = -1;
        std::array<int, 2> par_votes{{0, 0}};
        long long peak_in = 0, peak_mirror = 0; // where code D's global peak fell
        int ms_off = 0;  // the symbol epoch's offset into the 4 ms grid, ms (symbol sync)
        std::array<int, 4> votes{{0, 0, 0, 0}};
        int n_votes = 0, n_sync = 0;
        bool sv_ok = false;     // sv_off is anchored by a preamble
        long long sv_off = 0;   // satellite-time symbol index (GPS epoch, 4 ms) = id + sv_off
        long long n_anchor = 0, n_anchor_moved = 0;
        long long next_out = -1; // the next symbol id to send, -1 before the first
        FILE* cap = nullptr;
        double cap_until = 0.0;
        double snr_d = 0.0, snr_e = 0.0, utc_ref = 0.0;
        bool out_d = false, out_e = false; // each code's values go out (min_out_db, latched)
        bool live = false; // the newest record despreads it (its L5 power is over min_snr_db)
        long long id_ref = 0;
    };
    struct Work {
        int w = 0;
        fftwf_complex* in = nullptr;
        fftwf_complex* out = nullptr;
        fftwf_complex* spec = nullptr; // one parity's spectrum, shared by both codes
        // per slot, private to the worker: its hop-rate filter, and the last symbol it despread
        std::vector<gnss::ChannelizedReplicaBank::HopRateFilter> filt;
        std::vector<double> filt_dop;
        std::vector<long double> last_n;
        std::vector<int> slot_prn;
    };

    void chan_thread();
    void worker(int w);
    void push_record(const float* rec, long long wstart);
    int gather(long long h0, int n, std::vector<std::vector<std::complex<float>>>& out);
    void despread(Slot& s, const RecordBatch& b, int p, std::vector<std::complex<double>>& z,
                  std::vector<std::vector<std::complex<float>>>& scratch, Work& wk);
    // The spectrum of one parity of z (conjugated) into wk.spec, for correlate.
    void spectrum(const std::vector<std::complex<double>>& z, int parity, Work& wk) const;
    // Peak rotation (0..255) of code `ci` against the parity in wk.spec, and its power over the
    // mean.
    void correlate(int ci, Work& wk, int& n_best, double& db, int& n_global) const;
    void anchor(Slot& s, long long st);
    void send_symbols();
    void write_rows(Buffer* buf, int& frame, const std::vector<gnss::NavSymRow>& rows);
    void get_status_callback(kotekan::connectionInstance& conn);
    void capture_callback(kotekan::connectionInstance& conn, nlohmann::json& body);

    Buffer* _rec_buf;
    Buffer* _chan_buf;
    Buffer* _out_d_buf = nullptr;
    Buffer* _out_e_buf = nullptr;
    int _out_d_frame = 0, _out_e_frame = 0;
    long long _n_out_dropped = 0;
    double _min_out_db, _min_out_hyst_db;
    std::unique_ptr<gnss::ChannelizedReplicaBank> _bank;
    double _carrier, _l5_carrier, _fs, _min_snr, _gps_minus_utc;
    int _n_prn, _n_elem, _fft_len, _n_cols, _n_workers, _keep, _max_queue;
    long long _rec_samples;
    std::vector<int> _want, _cols;
    std::map<int, std::array<int, 2>> _l6; // l5 prn -> {d code index, e code index}
    std::vector<int> _code_prn;            // code index -> L6 PRN
    std::vector<std::vector<std::complex<float>>> _code_fft; // FFT of each code, 10230 bins
    fftwf_plan _fwd = nullptr, _inv = nullptr;

    std::vector<ChanFrame> _ring;
    size_t _ring_next = 0;
    long long _ring_end = -1;
    std::shared_mutex _ring_m;
    std::mutex _new_m;
    std::condition_variable _new_cv;

    std::vector<Slot> _slots;
    std::vector<double> _pw_avg;
    double _bar = 0.0; // the last median-slot power bar (push_record)
    std::vector<int> _pw_prn;
    std::vector<std::deque<std::shared_ptr<const RecordBatch>>> _queues;
    std::mutex _q_m, _m;
    std::condition_variable _q_cv;
    std::thread _chan_th;
    std::vector<std::thread> _workers;
    // Workers' thread CPU, ns: every batch, and per despread symbol its gather, adjoint,
    // correlations and the rest; logged each minute by main_thread.
    std::atomic<long long> _cpu_batch{0}, _cpu_gather{0}, _cpu_adjoint{0}, _cpu_corr{0},
        _cpu_rest{0}, _n_timed{0};
};

#endif // GNSS_L6_CSK_DESPREAD_HPP
