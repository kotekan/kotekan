/**
 * @file
 * @brief Data symbols shorter than the code period (CentiSpace-1): each period despread in two
 *        parts for a pilot and its data code, recorded for every pass.
 *  - GnssHalfSymbols : public kotekan::Stage
 */
#ifndef GNSS_HALF_SYMBOLS_STAGE_HPP
#define GNSS_HALF_SYMBOLS_STAGE_HPP

#include "Config.hpp"                 // for Config
#include "Stage.hpp"                  // for Stage
#include "buffer.hpp"                 // for Buffer
#include "bufferContainer.hpp"        // for bufferContainer
#include "gnssChannelizedReplica.hpp" // for ChannelizedReplicaBank, HopRateFilter
#include "restServer.hpp"             // for connectionInstance

#include <complex>            // for complex
#include <condition_variable> // for condition_variable
#include <cstdint>            // for int64_t
#include <cstdio>             // for FILE
#include <deque>              // for deque
#include <memory>             // for shared_ptr, unique_ptr
#include <mutex>              // for mutex
#include <shared_mutex>       // for shared_mutex
#include <string>             // for string
#include <thread>             // for thread
#include <vector>             // for vector

/**
 * @class GnssHalfSymbols
 * @brief A data code whose symbols are shorter than its code period, despread against its pilot
 *        and recorded from rise to set. CentiSpace-1 sends two 2046-chip codes per satellite at
 *        one code phase, in quadrature: a pilot, and a data code whose BPSK symbol can change at
 *        chip 0 and at chip 1023 (0.5 ms symbols). The tracker's records are hop-aligned and
 *        split only at the code-period boundary, so they mix the data code's two symbols.
 *
 * As GnssCskDespread does for GuoWang, each pilot's record gives the code model (Doppler,
 * code-phase argument and start sample, gnssRecord.hpp), and the channelized data come from the
 * CPU search's buffer. For every code period whose middle chip falls in the record, one pass of
 * the replica bank's adjoint gives the period's 2046 chip outputs under that model; the pilot's
 * and the data code's chips over [0, split) and [split, 2046) then give both halves of both
 * codes (gnss::split_despread). The data codes need no tracker slot: the stage's replica bank
 * holds them after the tracker's PRNs.
 *
 * A pair is despread while its pilot's prompt power stands @c min_snr_db over the median slot's.
 * Each pass of a pilot goes to its own file in @c out_dir, cs_<pilot PRN>_<UTC start>.bin,
 * closed when the pilot has been idle for @c idle_close_s. Per code period, 56 bytes,
 * little-endian: int64 period id (receiver time over the code period, rounded), float64 UTC of
 * the period's chip 0 (host-labelled), float32 Doppler (Hz), float32 the code offset applied
 * (chips), then complex64 pilot half 0, pilot half 1, data half 0, data half 1.
 *
 * The tracker's code phase reaches this despread with an offset of its own (the GPU despread's
 * timing and the replica bank's differ). Every @c scan_every periods of a pair, the pilot is also
 * despread at offsets of -1.5 to +1.5 chips in 0.25-chip steps from the tracker's phase; the
 * normalised powers accumulate over all pairs, and once @c scan_min scans are in, the peak
 * (a parabola through the best step and its neighbours) is the offset applied, unless
 * @c auto_offset is false.
 *
 * Both buffers are released at once. Workers take the pairs round-robin and drop their oldest
 * records when they fall behind, so the tracker's records and the search's data never wait.
 *
 * With @c slots_config, an updatable config block sets @c prns and @c pairs while the stage
 * runs: the tracker's and the search's block (gnss::TrackChain's slots_config) with
 * `pairs: [[pilot, data], ...]` added. An update is refused (400, nothing changes) unless prns is
 * a map the tracker takes, each pair is [pilot PRN, data PRN] with its pilot in prns, and every
 * PRN has a code on the signal. The new replica bank is built on the REST thread. The records
 * from the first one at or after hop @c at_hop (at once for at_hop < 0, or when the hop counter
 * goes back) are handed out with the new pairs, and the workers change over together between two
 * records: a pair in both sets keeps its file and statistics, a pair dropped has its file closed.
 * ```
 * cs_slots:
 *     kotekan_update_endpoint: "json"
 *     prns: *cs_prns
 *     at_hop: -1
 *     pairs: [[25, 1365], [53, 1368]]
 * ```
 * with `slots_config: /cs_slots` here, on the tracker and on the search.
 *
 * @par REST
 * GET `<unique_name>/get_status`: one row per pair with periods, {prn, data_prn, snr_db, sym_s,
 * pilot_db, age_s, n_period, n_drop, n_skip, utc_ref, id_ref, path, sym}: n_skip counts the
 * periods whose channel data had left the ring or did not come; sym holds the newest
 * @c symbol_export periods as [id, s0, s1], each half's data symbol against the pilot turned by
 * @c data_offset_deg, in units of the pilot half's amplitude averaged over ~32 periods (about
 * +-1; one period's own amplitude ripples by several times); period id starts at
 * utc_ref + (id - id_ref) * the code period. snr_db is the data symbols' decision SNR over this
 * pass, as GnssNavSymbols reports it, for symbols of sym_s (half the code period); pilot_db is the
 * pilot's prompt power over the median slot's; age_s is the time since the newest period. Each
 * row also carries code_offset_chips (applied), scan_n and scan_db (the accumulated scan, dB
 * from its peak, at offsets -1.5..+1.5 chips).
 *
 * @buffer rec_buf  The tracker's records, one record per frame.
 *     @buffer_format n_prn * record_stride(n_elements) float32
 *     @buffer_metadata GnssChanMetadata
 * @buffer chan_buf Channelized data as the CPU search reads it: [hop][channel] cfloat32.
 *     @buffer_format n_hops * channel_ids.size() complex64
 *     @buffer_metadata GnssChanMetadata
 *
 * @conf signal          String. The tracker's signal (CS_1176).
 * @conf prns            List of int. The tracker's slot -> PRN map (pilots only is enough).
 * @conf pairs           List of [pilot PRN, data PRN].
 * @conf slots_config    String (default ""). Config path of an updatable config block
 *                       {prns: [...], at_hop: Int, pairs: [[pilot, data], ...]} that sets prns
 *                       and pairs (see above); prns must then be the tracker's whole map.
 * @conf split_chip      Int (default half the code length). The chip the data symbol can
 *                       change at, besides chip 0.
 * @conf data_offset_deg Double (default 90). The data carrier's phase offset from the pilot's,
 *                       degrees, for get_status's symbols only; the files keep both codes as
 *                       despread.
 * @conf f_offset        Double. Carrier offset from the tuned frequency, Hz.
 * @conf channel_ids     List of int. The channel each chan_buf column holds.
 * @conf despread_channels List of int. The channels to despread (the tracker's channel_ids).
 * @conf min_snr_db      Double (default 6). See above.
 * @conf out_dir         String. Where the pass files go.
 * @conf idle_close_s    Double (default 10). See above.
 * @conf n_workers       Int (default 2). Despread threads.
 * @conf ring_frames     Int (default 16). chan_buf frames kept for the records to catch up.
 * @conf symbol_export   Int (default 2000). Periods per pair in get_status.
 * @conf code_offset_chips Double (default 0). The code offset applied before any scan decides.
 * @conf auto_offset     Bool (default true). Apply the scan's peak.
 * @conf scan_every      Int (default 100). Periods of a pair between scans.
 * @conf scan_min        Int (default 30). Scans before the peak is applied.
 * @conf n_elements, hops_per_record, fft_length, sample_rate, spectrum_length, num_taps,
 *       pfb_window, input_type, pfb_time_order  As the tracker's and the search's.
 */
class GnssHalfSymbols : public kotekan::Stage {
public:
    GnssHalfSymbols(kotekan::Config& config, const std::string& unique_name,
                    kotekan::bufferContainer& buffer_container);
    ~GnssHalfSymbols() override;
    void main_thread() override;

private:
    struct PairSet;
    /// One record's models for the slots.
    struct RecordBatch {
        long long wstart;
        std::vector<int> prn;
        std::vector<float> dop, arg; // Doppler, code-phase argument
        std::vector<double> utc;
        std::vector<float> snr_db;  // prompt power over the median slot's
        std::vector<char> active;   // a pilot in its slot, over min_snr_db
        std::shared_ptr<const PairSet> set; // the pairs @c active indexes
    };
    /// One chan_buf frame's despread channels, [channel][hop].
    struct ChanFrame {
        long long first_hop = -1;
        int n_hops = 0;
        std::vector<std::vector<std::complex<float>>> data;
    };
    struct Period {
        long long id;
        float s0, s1;
    };
    /// A pilot's tracker slot and its data code's bank slot.
    struct Pair {
        int pilot = -1, data = -1; ///< tracker slot, bank slot
        int prn = 0, data_prn = 0;
        long long last_id = -1;
        long double last_n = 0.0L; ///< receiver sample of the last despread period's start
        double filt_dop = 1e30;
        gnss::ChannelizedReplicaBank::HopRateFilter filt;
        FILE* out = nullptr;
        std::string path;
        double last_write = 0.0; ///< steady-clock time of the newest period written
        std::deque<Period> sym;
        long long n_period = 0, n_drop = 0, n_skip = 0;
        double utc_ref = 0.0;
        long long id_ref = 0;
        float snr_db = 0.0f;
        double m1 = 0.0, m2 = 0.0; ///< mean |s| and s^2 of this pass's half-period symbols
        long long n_sym = 0;
        double amp = 0.0; ///< the pilot's half-period amplitude, averaged over periods
        double t_last = 0.0; ///< steady-clock time of the newest period
    };
    /// The tracker's slot -> PRN map, the pairs on it (their slots and PRNs only) and the
    /// replica bank holding the codes: the tracker's PRNs, then any data code they do not have.
    struct PairSet {
        long long gen = 0;   ///< 0 for the config's, one more for each update staged
        int64_t at_hop = -1; ///< the first record hop to hand out with it; < 0: the next record
        std::vector<int> prns;
        std::vector<Pair> pairs;
        std::shared_ptr<gnss::ChannelizedReplicaBank> bank;
    };

    void chan_thread();
    void worker(int w);
    void push_record(const float* rec, long long wstart);
    /// Despread the periods whose middle chip falls in this record, for pair @p q.
    void despread(Pair& q, const RecordBatch& b, std::vector<std::complex<double>>& z,
                  std::vector<std::vector<std::complex<float>>>& scratch);
    /// Copy hops [h0, h0 + n) of every channel into @p out: 0 when done, 1 when the newest
    /// chan_buf frame ends before them (wait for it), -1 when some are gone.
    int gather(long long h0, int n, std::vector<std::vector<std::complex<float>>>& out);
    void close_file(Pair& q);
    /// Add one scan of pair @p q's period starting at @p chip_lo to the accumulated curve.
    void scan(const Pair& q, long long chip_lo, long double arg,
              long double cps, double dop, std::vector<std::complex<double>>& z,
              std::vector<std::vector<std::complex<float>>>& scratch);
    void get_status_callback(kotekan::connectionInstance& conn);

    /// The set @p prns and @p pairs make, into @p out, or why it is refused: a pair that is not
    /// [pilot PRN, data PRN], a pilot not in @p prns, or a PRN with no code on the signal.
    std::string make_set(const std::vector<int>& prns, const std::vector<std::vector<int>>& pairs,
                         PairSet& out);
    /// @c slots_config: the prns and at_hop of an update of the block into @p out, and its
    /// pairs into @p pairs, or why it is refused.
    std::string parse_slots(const nlohmann::json& update, PairSet& out,
                            std::vector<std::vector<int>>& pairs);
    /// @c slots_config: why an update of the block is refused, or "".
    std::string slots_validator(const nlohmann::json& update);
    /// @c slots_config: stage the update's set for push_record, unless it is the one staged last.
    bool slots_callback(nlohmann::json& update);
    /// Whether a worker may despread a batch handed out with @p set. A worker whose batch has a
    /// newer set than the pairs waits for every worker to reach one, and the last of them
    /// changes the pairs over (apply_set). A batch with an older set is skipped.
    bool take_set(const std::shared_ptr<const PairSet>& set);
    /// Change the pairs and the bank over to @p set. The last worker in take_set only, while
    /// the others wait there.
    void apply_set(const std::shared_ptr<const PairSet>& set);

    Buffer* _rec_buf;
    Buffer* _chan_buf;
    /// The workers' bank, changed by apply_set only.
    std::shared_ptr<gnss::ChannelizedReplicaBank> _bank;
    /// The signal and channelization the banks are built for.
    const gnss::SignalDescriptor* _sig = nullptr;
    gnss::Channelization _chz;
    double _f_offset = 0.0;
    std::vector<int> _bds3s_prns;
    double _carrier, _period_s, _data_offset_rad;
    int _n_prn, _n_elem, _fft_len, _n_cols, _code_len, _split;
    long long _rec_samples;
    double _fs, _min_snr, _idle_close_s;
    int _n_workers, _keep, _max_queue;
    std::string _out_dir;
    std::vector<int> _want; ///< channels to despread
    std::vector<int> _cols; ///< their columns in chan_buf

    std::shared_mutex _ring_m;
    std::vector<ChanFrame> _ring;
    size_t _ring_next = 0;
    long long _ring_end = 0; ///< one past the newest hop in the ring
    std::mutex _new_m;
    std::condition_variable _new_cv;

    std::mutex _q_m;
    std::condition_variable _q_cv;
    std::vector<std::deque<std::shared_ptr<const RecordBatch>>> _queues;

    std::mutex _m; ///< guards the pairs' REST fields, and the vector and _pairs_set in apply_set
    std::vector<Pair> _pairs;
    std::shared_ptr<const PairSet> _pairs_set; ///< the set _pairs is on (_m)
    std::vector<double> _pw_avg;
    std::vector<int> _pw_prn;
    long long _n_idle = 0; ///< records with no pair active (main thread only)

    static constexpr int SCAN_HALF = 6;      ///< scan steps either side of the tracker's phase
    static constexpr double SCAN_STEP = 0.25; ///< chips
    bool _auto_offset;
    int _scan_every, _scan_min;
    double _offset;                 ///< chips, guarded by _m
    std::vector<double> _scan_pow;  ///< normalised power per step, summed over scans (_m)
    long long _scan_n = 0;          ///< scans summed (_m)

    /// The set push_record hands out (main thread only), and the next one, staged by
    /// slots_callback (_staged_m).
    std::shared_ptr<const PairSet> _set;
    std::mutex _staged_m;
    std::shared_ptr<const PairSet> _staged;
    long long _last_hop = -1; ///< the newest record's hop (main thread only)
    /// The prns and pairs slots_callback staged last, and its generation count (REST thread).
    std::vector<int> _slots_prns;
    std::vector<std::vector<int>> _slots_pairs;
    long long _slots_gen = 0;
    /// The change-over in take_set: the set the workers are on, the workers waiting for a newer
    /// one, and the change-overs done.
    std::mutex _swap_m;
    std::condition_variable _swap_cv;
    std::shared_ptr<const PairSet> _applied;
    int _swap_waiting = 0;
    long long _swap_round = 0;

    std::thread _chan_th;
    std::vector<std::thread> _workers;
};

#endif // GNSS_HALF_SYMBOLS_STAGE_HPP
