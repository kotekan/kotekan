/**
 * @file
 * @brief One GNSS chain's broker seeds, fleet code trims and slot membership, for
 *        cudaGnssInject.
 *  - gnss::TrackChain
 */

#ifndef GNSS_TRACK_CHAIN_HPP
#define GNSS_TRACK_CHAIN_HPP

#include "Config.hpp"                 // for Config
#include "GnssCudaDespread.hpp"       // for GnssCudaDespread
#include "gnssChannelizedReplica.hpp" // for ChannelizedReplicaBank
#include "gnssCombPlan.hpp"           // for ChainComb
#include "gnssGpuChain.hpp"           // for PrnCtl
#include "gnssHostRows.hpp"           // for RestVerb
#include "gnssNavMask.hpp"            // for NavMask
#include "gnssNavSymbolRing.hpp"      // for NavSymbolRing
#include "guowang1202Nav.hpp"         // for Gw1202NavPages
#include "kotekanLogging.hpp"         // for kotekanLogging
#include "restServer.hpp"             // for connectionInstance

#include <chrono> // for steady_clock
#include <deque>  // for deque
#include <map>    // for map
#include <memory> // for shared_ptr, unique_ptr
#include <mutex>  // for mutex
#include <string> // for string
#include <vector> // for vector

namespace gnss {

/**
 * @class TrackChain
 * @brief One chain's broker seeds, fleet code trims and slot membership, shared by its GNSS
 *        command's instances, plus the replica bank and GPU despread engine they build from.
 *
 * @conf prns            List of Int. PRN in each slot; the slot count n_prn is fixed.
 * @conf signal          String. Signal descriptor name (gnssSignal.hpp).
 * @conf prn_freq_offset_hz List of Double (optional). Per-slot FDMA carrier offsets from the
 *                       descriptor's carrier, Hz (GLONASS L2OF: k * 437.5 kHz). Empty for CDMA.
 * @conf n_channels      Int. Covering channels; for a chain given by its band, the most its
 *                       comb can carry (max_chan).
 * @conf channel_ids     List of Int. Global PFB bin of each covering channel, in local order;
 *                       for a chain given by its band, every bin of the band (second-zone ids
 *                       for a carrier above the Nyquist frequency), on any comb.
 * @conf n_elements      Int. Required, but only logged.
 * @conf samples_per_data_set Int. Hops per frame.
 * @conf hops_per_record Int. Hops per record; must divide samples_per_data_set.
 * @conf fft_length      Int. Input samples per hop.
 * @conf sample_rate     Double. Input sample rate, Hz.
 * @conf input_type      String. "real", or "complex" or "complex_int8" for I/Q input
 *                       (gnss::Channelization::complex_input). Default "real".
 * @conf num_taps        Int. The F-engine's PFB taps per channel. Default 4.
 * @conf pfb_window      String. The F-engine's PFB window. Default "hamming".
 * @conf pfb_time_order  Bool. The F-engine folds in time order, as fftwEngine does
 *                       (gnss::Channelization::time_order_fold). Default false.
 * @conf f_offset_hz     Double. Carrier frequency at the F-engine's input, Hz: on CHORD the
 *                       carrier itself, for I/Q input the carrier minus the tuned frequency.
 * @conf conjugate       Bool. Must be true: the F-engine output is conjugated, and
 *                       cudaGnssInject always conjugates the replica. Default true.
 * @conf dll_spacing     Double. Early/Late offset, chips.
 * @conf frame0_utc      Double. UTC of absolute sample 0; overrides the telescope's. Default 0.
 * @conf trim_ttl_s      Double. Trim lifetime without a refresh, s; must be > 0. Default 4.
 * @conf despread_max_chips      Int. Must be 80: the despread gathers an 80-chip window
 *                               centred on the PFB span. Default 80. Not read under psi_synth.
 * @conf despread_chips_centered Bool. Must be true. Default true. Not read under psi_synth.
 * @conf phi_fp16        Bool. Must be true: the Phi tables are fp16. Default true. Not read
 *                       under psi_synth, which builds no Phi table.
 * @conf epl_from_prompt Bool. Synthesise the prompt replica only and take the E and L lanes as
 *                       its per-channel rotations (GnssCudaDespread::set_epl_from_prompt): one
 *                       chip walk per hop instead of three. Default false.
 * @conf psi_synth       Bool. Replica synthesis from per-PRN code-phase tables
 *                       (GnssCudaDespread::set_psi_synth, lib/cuda/cudaGnssPsiSynth.hpp), fused
 *                       with the N^2 pack in cudaGnssInject. The tables are the full PFB span,
 *                       so the replica carries +1.1% more energy (~1% in correlation) than the
 *                       80-chip Phi replica: every absolute SNR gate sees that step at a
 *                       cutover. Default false.
 * @conf psi_fp16        Bool. Under psi_synth, store the tables as fp16 (storage error
 *                       ~1.8e-4 per sample). Default true.
 * @conf psi_refresh_hz  Double. Under psi_synth, rebuild a slot's table when its Doppler moves
 *                       further than this from the table's. Default 30.
 * @conf psi_sync_build  Bool. Under psi_synth, for tests only: wait for each Psi build on the
 *                       GPU thread (GnssCudaDespread::set_psi_sync_build), so the outputs do
 *                       not depend on the builder's timing. A node config must not set it.
 *                       Default false.
 * @conf seed_endpoint   String. POST /set_seeds.
 * @conf trim_endpoint   String, ignored (read only so a usage report does not list it).
 * @conf set_trim_endpoint String. POST /set_trim.
 * @conf get_prns_endpoint String. GET /get_prns.
 * @conf set_prns_endpoint String. POST /set_prns.
 * @conf slots_config    String (default ""). Config path of an updatable config block
 *                       (configUpdater) {prns: [...], at_hop: Int} that sets the slot -> PRN map:
 *                       each update is checked and staged as POST /set_prns is, at_hop < 0 being
 *                       the next frame boundary. An update /set_prns would refuse is answered 400
 *                       and changes nothing. The block's initial prns are staged too, so they
 *                       replace @c prns at the first frame. Several chains and the search can
 *                       share a block, as one chain's tracker and search do:
 * ```
 * cs_slots:
 *     kotekan_update_endpoint: "json"
 *     prns: *cs_prns
 *     at_hop: -1
 * ```
 *                       with `slots_config: /cs_slots` on both.
 * @conf set_nav_symbols_endpoint String. POST /set_nav_symbols, optional (empty: none). Data
 *                       symbols streamed from another receiver, a JSON array of {prn, sym0,
 *                       signs, stream_id, conf} (gnss::parse_nav_symbols): signs a string of '+'
 *                       and '-', sym0 the first's index as gnss::NavSymbolRing keys it, conf
 *                       (optional) each symbol's confidence in sigma. A seed's nav_frame_at_ref
 *                       is then the index of the frame its code phase 0 falls in
 *                       (gnss::nav_symbol_index), and a record's replica takes the signs of the
 *                       symbols of its span, masking those not held or held under
 *                       nav_conf_min (gnssNavMask.hpp): the record is wiped unless its masked
 *                       symbols cover more than nav_mask_max_frac of its hops. QZSS_L6D and
 *                       QZSS_L6E are code shift keyed: their rows carry values, a list of code
 *                       shifts 0..255, instead of signs, and the replica of each symbol is the
 *                       code shifted by its value; a record that is not wiped is dark (as a
 *                       slot without a seed). Not under psi_synth. The chain also serves POST
 *                       set_nav_mask and GET get_nav_mask beside it, in the same directory.
 * @conf nav_conf_min     Double, default 0. A held symbol whose confidence is under this many
 *                       sigma is masked, as one not held is. POST set_nav_mask changes it.
 * @conf nav_mask_max_frac Double in [0, 1], default 0. The share of a record's hops its masked
 *                       symbols may cover with the record still wiped. 0: every symbol of the
 *                       span must be held at nav_conf_min or over. POST set_nav_mask changes it.
 * @conf nav_frame_chips  Int, default the code length. Component chips per unit of a seed's
 *                       nav_frame_at_ref: the broker counts its primary periods (GLO_L2P: 1 ms,
 *                       5110 chips, of the 1 s code).
 * @conf nav_symbol_chips Int, default nav_frame_chips. Component chips per streamed symbol
 *                       (GLO_L2P: 4 ms, 20440). A multiple of nav_frame_chips that divides the
 *                       code length; under psi_synth, the code length.
 *
 * A pilot with a per-PRN overlay its descriptor does not tile (gnss::prn_overlay: GPS_L1C_P,
 * BDS_B1C_P) needs no stream: under psi_synth a seed's nav_frame_at_ref indexes the overlay,
 * and every record of that seed carries the overlay's signs for its periods. A seed without
 * the index is despread as the bare primary, each record's sign then the overlay's. Such a
 * signal takes no set_nav_symbols_endpoint.
 */
class TrackChain : public kotekan::kotekanLogging {
public:
    /// Reads its config at @p cfg_path. With @p band the chain is given by its band, and has
    /// no channels, and no despread, until plan_comb.
    TrackChain(kotekan::Config& config, const std::string& cfg_path, bool band = false);

    /// A chain given by its band: its channels on the comb whose frames carry @p coarse_freq,
    /// in the order of their frame channels (gnss::plan_real_comb, so a second-zone id matches
    /// its frame channel), and the despread for them. With none the chain has no despread and
    /// does nothing. FATAL if the comb carries more than n_channels of the band. Call once,
    /// before the first frame.
    gnss::ChainComb plan_comb(const std::vector<int>& coarse_freq);

    /// The endpoints its config names, for its owner to register: set_seeds, set_trim, get_prns
    /// and set_prns.
    std::vector<RestVerb> rest_verbs();

    /// POST endpoint: a JSON array of {prn, doppler_hz, code_phase_chips, code_phase_rate,
    /// doppler_rate_hz_s, doppler_rate2_hz_s2, carrier_trim_hz, ref_hop,
    /// code_phase_at_ref_chips, at_hop}. The first three are required; each seed replaces the
    /// slot's whole seed, at once or at its at_hop (see @ref seeds_staged). PRNs not in the map
    /// are ignored.
    void set_seeds_callback(kotekan::connectionInstance& conn, nlohmann::json& request);

    /// POST endpoint: the fleet controller's code trim, a JSON array of {prn, trim_chips}. See
    /// @ref trim_ttl_s for why this is not a /set_seeds field.
    void set_trim_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    /// POST endpoint: streamed data symbols (@c set_nav_symbols_endpoint).
    void set_nav_symbols_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    /// POST endpoint: {"conf_min": sigma, "mask_max_frac": share}, the masking of streamed
    /// symbols (nav_conf_min, nav_mask_max_frac); a key left out keeps its value.
    void set_nav_mask_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    /// GET endpoint: the masking of streamed symbols and its counts since start: records of
    /// seeds that index the stream, of them those wiped with no symbol masked and those wiped
    /// with masked symbols, and the symbols those masked.
    nlohmann::json get_nav_mask();
    /// The slot and clamped trim of each entry of a /set_trim request whose PRN is in the map,
    /// into @p upd, or why the request is refused. The caller holds prn_mtx.
    std::string parse_trims(const nlohmann::json& request,
                            std::vector<std::pair<int, double>>& upd);
    /// Apply trims parsed by parse_trims, stamped now. The caller holds prn_mtx since the parse.
    void apply_trims(const std::vector<std::pair<int, double>>& upd);

    // ---- Slot membership (docs/CHORD_LIVE_PRN_RECONFIG.md) ----
    // The broker reassigns slots to satellites as the sky changes. The slot count n_prn never
    // changes: it sizes every buffer, GPU allocation and wire frame, so a resize is a restart.
    // Changing which PRN a slot holds leaves every size the same.
    //
    // Lock order: prn_mtx is taken before seed_mtx or trim_mtx, never after. The REST callbacks
    // that resolve a PRN to a slot hold it across their seed_mtx/trim_mtx section. Other
    // threads read @c prns only under prn_mtx. The GPU thread is its only writer
    // (apply_prn_swaps, under prn_mtx), so it may read @c prns without the lock
    // (snapshot_seeds, snapshot_trims, cudaGnssInject::execute).

    /// POST endpoint: the whole slot->PRN map in slot order, as {"prns": [...]}.
    /// The node diffs it against its own map, so re-sending the current map is a no-op and a
    /// lost post costs only latency. The length must equal n_prn exactly; a different length is
    /// refused, not padded. An optional "at_hop" schedules the swap (see @ref prn_at_hop).
    /// Staged, not applied: @ref apply_prn_swaps applies it at a frame boundary, so no record
    /// is built from half a map.
    void set_prns_callback(kotekan::connectionInstance& conn, nlohmann::json& request);

    /// GET endpoint: {prns, pending, last_hop, slots_config, seeds_staged, seeds_late}, the live
    /// map, whether a new one is staged, the newest frame hop seen, the path of the
    /// @c slots_config block ("" for none), and the scheduled seeds waiting and applied late
    /// (see @ref seeds_staged).
    nlohmann::json get_prns();

    /// Stage @p want for @ref apply_prn_swaps, at the first frame with hop0 >= @p at_hop (< 0:
    /// the next frame), unless it is the live map. @p want has been checked by
    /// gnss::parse_track_prn_map.
    void stage_prns(const std::vector<int>& want, int64_t at_hop);

    /// @c slots_config: why an update of the block is refused, as /set_prns refuses it, or "".
    std::string slots_validator(const nlohmann::json& update);
    /// @c slots_config: stage the block's map, as /set_prns does.
    bool slots_callback(nlohmann::json& update);

    /// Apply the staged map if it is due. GPU thread only: it re-uploads device code tables on
    /// @c stream. Resets each swapped slot's seed, trim and trim diagnostics and, through
    /// GnssCudaDespread::set_prn, its device code table, Phi cache and last_ang0/last_phi_ddop
    /// records. Anything left over would attribute the old satellite's state to the new one.
    /// The fold history is not reset here: the slot's @ref slot_gen is bumped, and
    /// cudaGnssInject resets it from that.
    void apply_prn_swaps(void* stream /*cudaStream_t*/);

    std::mutex prn_mtx; ///< taken before seed_mtx/trim_mtx; guards @c prns (see above), the
                        ///< staging below and last_hop
    std::vector<int> pending_prns; ///< staged map; empty = nothing staged
    /// Per-slot swap counter, incremented on every swap of the slot. A holder of per-slot
    /// history compares it with the generation it last saw (FoldHist::slot_gen_seen) to know
    /// when to reset.
    std::vector<uint64_t> slot_gen;

    // ---- Scheduled swaps ----
    // A swap applied at each node's next frame boundary lands on a different frame on every
    // node, and the combiner would then fold a window whose instances disagree about which
    // satellite a slot holds. `at_hop` pins the swap to an absolute F-engine hop: the broker
    // picks one a few seconds ahead and every node applies it at its first frame boundary at
    // or after it, before any job of that frame is built.
    //
    // The deadline is on the F-engine's hop counter, which is the same on every node; wall time
    // is not. It is in hops, not samples (GnssChanMetadata::sample_seq is hop * fft_len); the
    // broker derives it from the combiner's hop axis.
    int64_t prn_at_hop = -1;    ///< apply at the first frame with hop0 >= this; <0 = next frame
    int64_t prn_stage_hop = -1; ///< last_hop when the map was staged (re-base guard)
    int64_t last_hop = -1;      ///< newest frame hop0 seen; the deadline is tested on it

    /// Record this frame's absolute first hop. Whatever owns the frame loop must call this at
    /// every frame boundary, before @ref apply_prn_swaps: without it last_hop stays -1 and
    /// every scheduled swap applies immediately, with no error.
    void note_frame_hop(long long hop);

    // Geometry. n_prn is immutable; @c prns is not (see above).
    std::vector<int> prns;
    int n_prn = 0, n_chan = 0, n_elem = 0;
    const gnss::SignalDescriptor* sig = nullptr; ///< the signal; /set_prns checks its PRNs
    int hops_per_record = 0, n_hops_frame = 0, fft_len = 0;
    double sample_rate = 0.0, f_offset_hz = 0.0, dll_spacing = 0.0;
    bool epl_from_prompt = false;
    bool psi_synth = false; ///< cudaGnssInject takes GnssCudaDespread::enqueue_psi_pack
    /// Startup coverage under psi_synth, kept here because the command's instances (one per
    /// in-flight frame) share it: the frame hop at which a seeded slot was first found waiting
    /// for its Psi tables, -1 while none is. Written by the GPU thread only.
    long long psi_dark_hop0 = -1;
    double frame0_utc = 0.0; ///< UTC of absolute sample 0; 0 = unknown, which the record
                             ///< assembler refuses

    /// One PRN's live seed. The broker owns these and refreshes them every cycle; one not
    /// refreshed within @ref seed_ttl_s expires.
    struct Seed {
        bool have = false;
        double doppler_hz = 0.0;
        double cp_chips = 0.0;  ///< prompt code-phase argument at ref_hop (gnss::SeedState)
        double cp_rate = 0.0;   ///< residual code rate, chips per hop
        double dop_rate = 0.0;  ///< Hz/s
        double dop_rate2 = 0.0; ///< Hz/s^2
        double ctrim_hz = 0.0;  ///< broker carrier trim
        long long ref_hop = 0;
        double phase_ref_chips = -1.0; ///< physical code phase at ref_hop (-1 = derive from cp)
        double t_recv = 0.0;           ///< steady_clock seconds when this seed last arrived
        /// GuoWang data-sign wipe: the satellite's absolute 2 ms frame index (from the BDT
        /// week start) of the phase at ref_hop, -1 = none, and its message pages
        /// (guowang1202Nav); shared so that the per-frame seed snapshot copies a pointer.
        long long nav_frame_at_ref = -1;
        std::shared_ptr<const guowang::Gw1202NavPages> nav_pages;
        long long at_hop = -1; ///< apply at the first frame with hop0 >= this; <0 = at once
    };
    /// Drop a seed not refreshed within this many seconds, so a satellite that has set stops
    /// being despread within a minute. The broker re-seeds every cycle, so this is many
    /// refreshes of margin.
    static constexpr double seed_ttl_s = 60.0;

    // ---- One frame of records ----
    // The command that owns the frame loop calls begin_frame once, then record_specs and
    // record_built for each record in order, on the GPU thread.

    /// Start the frame whose first hop is @p hop0_frame: note_frame_hop, apply_prn_swaps on
    /// @p stream, and drop the fold history of any slot swapped since.
    void begin_frame(long long hop0_frame, void* stream /*cudaStream_t*/);

    /// The despread requests of the record window starting at hop @p hop0: one per slot with a
    /// live seed, propagated to the window with its fleet trim (gnss::propagate_seed). Fills
    /// the record's control rows @p pctl ([n_prn], zeroed by the caller) as gnssGpuChain.hpp
    /// defines them, with each slot's rows starting @p jobs_before specs into the frame, and
    /// advances the fold history.
    ///
    /// @p seeds and @p trim_now are the frame's snapshots. @p slot2spec, if not null, takes
    /// each slot's index in the result, -1 for a slot left out. Under psi_synth a slot whose
    /// tables are not on the device is left out and counted in @p n_psi_dark; @p stream is
    /// GnssCudaDespread::psi_ready's. A slot whose seed fails gnss::seed_plausible is left out.
    std::vector<GnssCudaDespread::Spec> record_specs(long long hop0, const std::vector<Seed>& seeds,
                                                     const std::vector<double>& trim_now,
                                                     int jobs_before, gnss_gpu::PrnCtl* pctl,
                                                     int* slot2spec, void* stream /*cudaStream_t*/,
                                                     int& n_psi_dark);

    /// After the despread has built the jobs of @p specs: copy what it handed the kernel
    /// (ang0, the Phi staleness, the E rotation) into the record's control rows.
    void record_built(const std::vector<GnssCudaDespread::Spec>& specs, gnss_gpu::PrnCtl* pctl);

    /// Snapshot the live trims, expiring any whose controller stopped posting.
    std::vector<double> snapshot_trims(std::vector<int>& expired);

    /// The expiry sweep itself. The caller must hold trim_mtx.
    ///
    /// snapshot_trims runs it before every copy, so the GPU thread never applies an expired
    /// trim. set_trim_callback runs it too, so each post also expires stale trims in the shared
    /// state while the GPU thread is stalled.
    void expire_trims_locked(std::vector<int>& expired);

    /// Snapshot the live seeds for the frame whose first hop is @p hop0_frame: the staged seeds
    /// that are due go live first, then stale ones expire in the shared state so every reader
    /// sees the live set. Expired PRN numbers land in @c expired for the caller to log outside
    /// the lock.
    std::vector<Seed> snapshot_seeds(long long hop0_frame, std::vector<int>& expired);
    std::mutex seed_mtx;
    std::vector<Seed> seeds;

    // ---- Scheduled seeds ----
    // A seed applied at each instance's next frame boundary lands on a different frame on
    // different instances, and until the last one has it their replicas run on different
    // Dopplers. A seed posted with "at_hop" is staged instead and goes live at the first frame
    // with hop0 >= at_hop, the same frame on every instance, as a scheduled PRN swap does
    // (prn_at_hop). A slot's staged seeds wait in a queue and each goes live on its own frame,
    // so an instance whose frames run later than the time between two posts still gets every
    // one. A post drops the staged seeds due at or after its own at_hop, which it supersedes.

    /// Take a parsed seed for @p slot: staged when its at_hop is ahead of @c last_hop by no
    /// more than @ref seed_ttl_s, otherwise live at once, dropping any staged ones. A deadline
    /// further off than a seed lives means the sender's hop axis is not this node's (an
    /// F-engine re-base it has not seen). The caller holds prn_mtx.
    void stage_seed(int slot, const Seed& sd);
    std::vector<std::deque<Seed>> seeds_staged; ///< per slot, at_hop ascending. Under seed_mtx.
    /// Bound on a slot's queue: @ref seed_ttl_s of posts a second apart. A post to a full queue
    /// replaces the last in it.
    static constexpr size_t max_seeds_staged = 64;
    /// Staged seeds that went live a frame or more after the one they were due on, since
    /// start: the sender's lead is too short. Under seed_mtx.
    uint64_t seeds_late = 0;

    // ---- Fleet code trim ----
    // `trim` is written by GnssFleetTrim through /set_trim and added to the propagated code
    // phase (gnss::propagate_seed).
    //
    // It is not a /set_seeds field because a seed post replaces the whole seed, zeroing any
    // field it omits, so a trim sender would have to resend the broker's exact seed. /set_trim
    // carries one number per PRN and touches nothing else, not even the seed's t_recv. It is
    // absolute, not a delta, so a lost post costs latency only.
    //
    // A trim expires: one not refreshed within trim_ttl_s goes to zero (a step of up to
    // trim_clamp) rather than stand as a fixed code offset once its controller has stopped,
    // which the broker's own DLL would then fight.
    double trim_ttl_s = 0.0;
    std::vector<double> trim_t_recv; ///< steady-clock stamp of the last /set_trim, per PRN

    static constexpr double trim_clamp = 3.0; ///< |trim| bound, chips
    std::mutex trim_mtx;                      ///< guards the trim vectors
    std::vector<double> trim; ///< per-PRN cp trim, chips (applied cp = model + trim)
    /// Re-pin fold history per slot, shared by the command's instances; GPU thread only. The
    /// producer's dcyc = (applied - dop_prev) * t_abs is the carrier-phase step from the
    /// previous record. A cudaCommand has one instance per in-flight GPU frame and frames
    /// round-robin over them, so a history kept per instance would hold the record a whole
    /// buffer depth of frames back. gpuProcess runs every instance's execute() on one thread in
    /// frame order, so a history kept here is always the true previous record.
    struct FoldHist {
        std::vector<double> dop_prev; ///< previous record's applied carrier (dop + ctrim), Hz
        std::vector<uint8_t> ok;      ///< 0 = no previous record (arc start)
        std::vector<uint64_t> slot_gen_seen; ///< slot_gen already acknowledged (history reset once)
        void init(int n) {
            dop_prev.assign((size_t)n, 0.0);
            ok.assign((size_t)n, 0);
            slot_gen_seen.assign((size_t)n, 0);
        }
    };
    FoldHist fold;
    /// [n_prn] 1 while a slot's live seed fails gnss::seed_plausible, so each refusal is logged
    /// once; GPU thread only.
    std::vector<uint8_t> _seed_refused;


    std::unique_ptr<gnss::ChannelizedReplicaBank> replica;
    /// Null for a chain given by its band until plan_comb, and after it if the comb carries
    /// none of the band.
    std::unique_ptr<GnssCudaDespread> despread;
    std::vector<int> covering; ///< local channel indices this signal occupies (0..n_chan-1)
    /// FDMA only (empty for CDMA): per slot, the local channels of its own lobe and their bit
    /// mask. A slot owns only its own k's main lobe, not the whole comb.
    std::vector<std::vector<int>> slot_covering;
    std::vector<uint64_t> slot_chan_mask;

private:
    /// Set the covering channels to the bins @p channel_ids, and make their despread.
    void set_channels(const std::vector<int>& channel_ids);

    /// channel_ids as configured, and whether it is the band (plan_comb).
    std::vector<int> _channel_ids;
    bool _band = false;
    /// The despread's settings, for set_channels.
    double _psi_refresh_hz = 30.0;
    bool _psi_fp16 = true, _psi_sync_build = false;

    /// The paths of its endpoints, from its config; the nav mask's beside _set_nav_ep.
    std::string _seed_ep, _set_trim_ep, _get_prns_ep, _set_prns_ep, _set_nav_ep;
    std::string _set_nav_mask_ep, _get_nav_mask_ep;
    /// The path of the updatable block that sets the map; empty for none.
    std::string _slots_config;
    /// Component chips per unit of a seed's nav_frame_at_ref, and per streamed symbol.
    long nav_frame_chips = 0, nav_symbol_chips = 0;
    /// Streamed data symbols per PRN, written by set_nav_symbols, read by record_specs; and the
    /// masking and counts below.
    std::mutex nav_mtx;
    gnss::NavMask _nav_mask;
    std::map<int, gnss::NavSymbolRing<int8_t>> nav_rings;
    /// The signal is code shift keyed (QZSS L6): its streamed symbols are code shifts, held in
    /// csk_rings instead of nav_rings.
    bool _csk = false;
    std::map<int, gnss::NavSymbolRing<uint8_t>> csk_rings;
    /// Per slot: a ring for its PRN since the slot took it (GPU thread only).
    gnss::CskStreamSeen csk_seen;
    /// Records of seeds that index the stream (tried), of them those wiped with no symbol
    /// masked (held) and those wiped with masked symbols (masked), and the symbols masked in
    /// those that cover a hop (sym_masked).
    struct NavCounts {
        long long tried = 0, held = 0, masked = 0, sym_masked = 0;
        void add(const NavCounts& o) {
            tried += o.tried;
            held += o.held;
            masked += o.masked;
            sym_masked += o.sym_masked;
        }
    };
    /// Since the last log line (record_specs only, the GPU thread), and since start (nav_mtx).
    NavCounts _nav_win, _nav_total;
    std::chrono::steady_clock::time_point _nav_log_t = std::chrono::steady_clock::now();
    /// The signal has a per-PRN overlay (gnss::prn_overlay), and each PRN's, made at its first
    /// record. record_specs only (the GPU thread).
    bool _has_prn_overlay = false;
    std::map<int, std::vector<int8_t>> _prn_overlays;
};

} // namespace gnss

#endif // GNSS_TRACK_CHAIN_HPP
