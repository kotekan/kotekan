#ifndef GNSS_RECORD_CHAIN_HPP
#define GNSS_RECORD_CHAIN_HPP

#include "Config.hpp"
#include "buffer.hpp"
#include "gnssBadInputs.hpp"
#include "gnssChanPower.hpp"
#include "gnssElemCal.hpp"
#include "gnssElemSteer.hpp"
#include "gnssFleetLane.hpp"     // for InstCarryCache (#246)
#include "gnssGpuChain.hpp"      // for FrameHdr, PrnCtl
#include "gnssHostRows.hpp"      // for RestVerb, RestQuery
#include "gnssLaneDirection.hpp" // for LaneDirection, InstDelay (#190)
#include "gnssPolCombine.hpp"    // for PolCombine
#include "gnssProjSubspace.hpp"
#include "gnssRecRows.hpp"   // for RecRow
#include "gnssSharedPin.hpp" // for ReseedState, OwnPinState
#include "kotekanLogging.hpp"
#include "prometheusMetrics.hpp" // for Gauge
#include "restServer.hpp"

#include "json.hpp" // nlohmann::json for the REST POST callbacks

#include <atomic>
#include <cmath>
#include <complex>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace gnss {

/// The steady clock in seconds, the production clock of a RecordChain.
double steady_now_s();

/**
 * @class RecordChain
 * @brief The record assembly of one GPU tracking chain (see GnssGpuRecordAssemble), without
 *        the buffers: a host feeds it frames and takes its records and cube windows.
 *
 * Per input frame the host calls begin_frame(), then assemble_record() for each of its
 * records, and after each record moves any completed cube window out with take_cube_window().
 * The config is read at @c cfg_path; @c name prefixes the log lines, REST paths, board owners
 * and metric labels. A one-row host passes its unique_name as both. @c clock_s is the clock of
 * every freshness and cadence decision (steady_now_s, or a test's own).
 */
class RecordChain : public kotekan::kotekanLogging {
public:
    RecordChain(kotekan::Config& config, const std::string& cfg_path, const std::string& name,
                ProjBoard& board, ChanPower& chan_power, double (*clock_s)());

    /// FATAL unless @p out_buf's frames hold one record per slot, and the comb block with
    /// chan_export.
    void check_out_buf(const Buffer* out_buf);
    /// FATAL unless rec_row @p r holds one record: its slots, and the comb with chan_export.
    void check_rec_row(const gnss::RecRow& r) const;
    /// Whether the beam cube is on; the host then gives it a cube_buf.
    bool cube_on() const {
        return _cube_on;
    }
    /// FATAL unless @p cube_buf (named @p cbuf) holds a cube frame of this chain.
    void check_cube_buf(const std::string& cbuf, const Buffer* cube_buf);

    /// The config's band_freq_ids, the chain's whole band; empty in a config without one.
    const std::vector<int>& band() const {
        return _band;
    }
    /// The comb columns of its record: max_chan with a band, else channel_ids' count.
    int max_chan() const {
        return _rec_chan;
    }
    /// With a band, the channels the frames carry (gnss::plan_chain_comb's freq_ids, at least
    /// one), and @p coarse_freq, the frames' channels. Called once, before the first
    /// begin_frame(); a chain with channel_ids sets them itself.
    void set_channels(const std::vector<int>& freq_ids, const std::vector<int>& coarse_freq);

    /// Start a frame: apply the staged REST state, adopt the frame's slot -> PRN map
    /// (@ref follow_frame_prns) and set the channel weights. @p in stays valid, and may be
    /// written in place by the live projection, until the frame's last assemble_record().
    /// Returns the frame's record count.
    int begin_frame(const uint8_t* in);
    /// Write record @p r of the current frame into @p out (an out_buf frame). Returns its
    /// wstart.
    int64_t assemble_record(int r, float* out);
    /// A cube window completed in the last assemble_record() and waits for take_cube_window().
    bool cube_window_ready() const {
        return _cube_ready != nullptr;
    }
    /// Pack the completed window into @p f, a cube_buf frame, or count it dropped when @p f is
    /// null. Returns its first wstart.
    int64_t take_cube_window(uint8_t* f);

    /// The endpoints this chain's config serves, each at `<name>/<verb>`, in registration order.
    std::vector<RestVerb> rest_verbs();

private:
    const std::string _name;
    ProjBoard& _board;
    ChanPower& _chan_power;
    double (*const _clock_s)();
    /// The current frame (begin_frame).
    gnss_gpu::FrameHdr _hdr;
    const int64_t* _winstart = nullptr;
    const gnss_gpu::PrnCtl* _pctl = nullptr;
    const double* _corr = nullptr;
    const double* _energy = nullptr;

    /// Slot -> PRN, seeded from config and then taken from each frame (@ref follow_frame_prns),
    /// which is authoritative after a live swap.
    std::vector<int> _prns;
    double _sample_rate;
    /// Slot 2's modulus (chips), 0 = unreduced; see record_cp_mod_chips.
    double _rec_cp_mod_chips = 0.0;

    /// band_freq_ids, or empty; the record's comb columns; set_channels has run.
    std::vector<int> _band;
    int _rec_chan = 0;
    std::atomic<bool> _planned{false};

    /// Element axis (>= 1).
    int _n_elements = 0;
    /// The element the record header's correlation slots carry: the broker's loop reference.
    int _reference_element = 0;
    std::vector<uint8_t> _elem_prev_ok; ///< element-cal continuity, independent of the carrier's
    std::vector<double> _fnco_prev;     ///< previous record's f_nco; the NCO advance over
                                        ///< [t_prev, t_now] uses the mean of it and this f_nco
    /// Self-calibrated element sum (gnssElemCal.hpp). Once a PRN's cal is warm (~3 tau) the
    /// header correlation slots carry the calibrated weighted mean over the elements: the
    /// reference element's phase and single-element scale, with per-record SNR up
    /// ~sqrt(N_healthy). Until then the header is the bare reference element.
    bool _elem_sum = false;
    double _elem_sum_tau_s = 0.5; ///< cal EMA time constant (s), short enough to follow the
                                  ///< inter-element fringe rotation as a satellite transits
    // Element steering (gnssElemSteer.hpp).
    std::vector<double> _steer_pos; ///< elem_positions_enu from the reference element; empty = off
    double _steer_sign = 1.0;
    gnss::ElemSteer _steer;          ///< per-(slot, channel, element) geometric phasors
    std::mutex _steer_mtx;           ///< guards _steer (REST vs main)
    double _elem_sum_min_w = 0.02;   ///< the reference element stays the phase anchor while its
                                     ///< weight is at least this fraction of the strongest's
    std::vector<gnss::ElemCal> _cal; ///< per PRN slot
    /// Hold vs adapt (config elem_sum_adapt, POST /set_elem_sum_adapt). With adapt false every
    /// PRN's live weights are held and _cal_shadow learns instead; _cal_sim[p] is the shadow's
    /// normalised |<held, shadow>|^2 (the capture detector), -1 until both are warm.
    std::atomic<bool> _elem_adapt{true};
    std::vector<gnss::ElemCal> _cal_shadow;
    std::vector<double> _cal_sim;
    /// Shared instrument model (config elem_sum_shared, POST /set_elem_sum_shared). With
    /// geometry steered, every satellite sees the same per-element instrument, but only within
    /// a polarisation: between a dish's two feeds the phase is direction dependent. So the
    /// model is one per-element gain per pol (_g_shared, each half normalised to sum|g| = 1, a
    /// slow consensus of the per-PRN shadow cals) plus the two pols' weights per PRN (_pol, a
    /// fast EMA, gnssPolCombine.hpp). A bright satellite captures a per-PRN learner in seconds but
    /// barely moves the consensus. Shared implies held (_elem_adapt = false): the live weights
    /// are rebuilt from the model every record.
    std::atomic<bool> _elem_shared{false};
    double _elem_shared_tau_s = 300.0; ///< consensus EMA, s (slower than any transit)
    /// A PRN's shadow feeds the shared model only while its lane is at least this coherent on
    /// one channel (0: every warm shadow). A shadow learns whatever its rows hold, so one of a
    /// PRN the fleet does not hold (a noise probe, a satellite below the horizon) is noise.
    /// While no shadow qualifies the model holds.
    double _elem_shared_learn_coh_min = 0.0;
    bool shadow_held(size_t q) const;
    /// per-PRN inter-pol weights' EMA, s: elem_sum_pol_tau_s, changed live by
    /// /set_elem_pol_tau (read once per record in shared_pol_update)
    std::atomic<double> _elem_pol_tau_s{3.0};
    double _elem_pol_tau_cfg_s = 3.0;            ///< the config's value, for the replies
    std::vector<std::complex<double>> _g_shared; ///< [n_elem]: pol-0 half then pol-1 half
    bool _g_shared_warm = false;
    uint8_t _g_shared_collapsed = 0; ///< last consensus refused (one element > 50%)
    int _g_shared_n = 0;             ///< PRNs that fed the last consensus
    double _g_shared_t = 0.0;        ///< steady time of the last consensus pass
    /// Transit freeze. Near boresight a bright satellite's leakage captures every weak
    /// satellite's per-PRN learner, and a consensus of captured learners is a captured model.
    /// While the broker's pooled (all-constellation) nearest-to-boresight separation is inside
    /// _elem_shared_freeze_deg, and for _elem_shared_freeze_hold_s after, the model does not
    /// learn, nor do the inter-pol weights of the slots _pol_freeze holds. A post older than
    /// BORE_POST_MAX_AGE_S arms no new freeze.
    static constexpr double BORE_POST_MAX_AGE_S = 120.0;
    double _elem_shared_freeze_deg = 6.0;
    double _elem_shared_freeze_hold_s = 60.0;
    /// Which slots' inter-pol weights learn during a freeze (config elem_sum_pol_freeze, POST
    /// /set_elem_pol_freeze). HOLD: none. TRANSIT: a slot whose own satellite is inside
    /// _elem_shared_freeze_deg of the beam centre, and for as long after as the freeze it armed
    /// can last (_cone_until). ALL: every slot. In every mode a slot without fresh geometry (a
    /// dark code, a satellite the broker posts no direction for) holds, and the model is frozen.
    enum PolFreeze : int { POL_FREEZE_HOLD = 0, POL_FREEZE_TRANSIT = 1, POL_FREEZE_ALL = 2 };
    std::atomic<int> _pol_freeze{POL_FREEZE_HOLD};
    int _pol_freeze_cfg = POL_FREEZE_HOLD; ///< the config's mode, for the replies
    /// The beam centre (unit vector, ENU) from the telescope block's dish_coelev_deg, the number
    /// the broker's separation is from too; not known without one, and then no slot is in the cone.
    bool _beam_known = false;
    double _beam_enu[3] = {0.0, 0.0, 1.0};
    double _cone_cos = 1.0;           ///< cos(_elem_shared_freeze_deg)
    std::vector<double> _slot_cos;    ///< per slot: cos of its separation from the beam centre at
                                      ///< its last record, -2 without fresh geometry
    std::vector<double> _cone_until;  ///< per slot: POL_FREEZE_TRANSIT learns while now < this
    std::vector<uint8_t> _pol_learnt; ///< per slot: its last record went into its weights
    /// Slot @p p's line of sight at this record (unit vector, ENU), null without fresh geometry:
    /// sets _slot_cos and _cone_until.
    void slot_cone(size_t p, const double* los);
    /// Whether slot @p p's inter-pol weights learn while the freeze holds.
    bool pol_learns_frozen(size_t p, bool steered, double now_s) const;
    /// The freeze as last seen (freeze_seen): its gauge, and one INFO line at each end.
    bool _freeze_on = false;
    double _freeze_t0 = 0.0;
    double _freeze_sep_min = 0.0;
    kotekan::prometheus::Gauge* _m_frozen = nullptr;
    kotekan::prometheus::Gauge* _m_bore_sep_deg = nullptr;
    kotekan::prometheus::Gauge* _m_pol_freeze = nullptr;
    double _gauges_t = -1.0e18; ///< when begin_frame last set _m_frozen and _m_pol_freeze again
    void freeze_seen(bool frozen, double now_s);
    /// No first model while the nearest satellite is inside this wider cone: a model formed at
    /// 5-8 deg learns the leakage as its shape.
    double _elem_shared_form_deg = 8.0;
    // Per-channel noise weights for the cross-channel sums (gnssChanPower.hpp).
    bool _chan_norm = false;           ///< config chan_noise_norm
    std::vector<int> _chan_norm_elems; ///< config chan_noise_norm_elems: the frame inputs the
                                       ///< power is averaged over, less _bad_inputs
    std::vector<double> _chan_w;       ///< [n_chan] this frame's weights (1 when off or unknown)
    std::vector<double> _chan_pw;      ///< [n_chan] scratch: the looked-up power
    std::vector<double> _chan_w_pub;   ///< the last applied weights, for /get_elem_cal
    std::mutex _chan_w_mtx;
    std::atomic<bool> _chan_norm_applied{false};
    std::atomic<long> _chan_norm_miss{0};      ///< frames without a complete power table
    std::atomic<double> _bore_sep_deg{1.0e9};  ///< last posted pooled boresight separation, deg
    std::atomic<double> _bore_post_t{-1.0e18}; ///< steady time of that post
    double _freeze_until = -1.0e18;            ///< main thread: frozen while now < this
    /// Own phase pin. The model's global phase per pol is pinned to the first healthy model
    /// (all elements, <ref, G> real positive), not to one element: an element's weight can
    /// collapse, and a pin on it then goes to noise independently on every instance, which
    /// cancels the instances in the fleet sum. The first model is pinned on the reference
    /// element, which is what makes the instances agree to begin with.
    std::vector<std::complex<double>> _g_pin_ref;
    bool _g_pin_ref_ok = false;
    /// The own pin is latched only from a mature model, and dropped when a mature model no
    /// longer matches it (gnssSharedPin.hpp own_pin_latchable, own_pin_drop_due): config
    /// elem_sum_shared_pin_min_agree (4 warm shadows each at ref_offset shape similarity
    /// >= _pin_agree_sim 0.7 to the model; healthy ones read ~0.9, four noise shadows ~0.5 to
    /// their own mean), _pin_drop_sim (0.5) for _pin_drop_s (120 s).
    int _pin_min_agree = 4;
    double _pin_agree_sim = 0.7;
    double _pin_drop_sim = 0.5;
    double _pin_drop_s = 120.0;
    gnss::OwnPinState _pin_drop;
    /// Fleet reference F (config elem_sum_shared_ref, POST /set_elem_sum_shared_ref): one
    /// vector per band shared by every instance (python/scripts/gnss/elem_shared_ref.py), so a
    /// poor own pin cannot leave this instance's global phase arbitrary against the others.
    /// "live" pins each pol's <F, G> real positive, in full for a first model and slewed at
    /// _fleet_slew_rad_s for a warm one (gnssSharedPin.hpp); "off" ignores F. A half F does not
    /// describe (sim < _fleet_min_sim) keeps the own pin, which follows the model's phase in
    /// live mode so that falling back never steps it. "shape" is live, and the weights in force
    /// take F's shape as well (_g_apply).
    std::vector<std::complex<double>> _g_fleet_ref; ///< [n_elem]; empty = no reference
    std::atomic<int> _fleet_mode{0};                ///< 0 off, 1 live, 2 shape
    std::atomic<bool> _fleet_ref_present{false};    ///< _g_fleet_ref non-empty (for REST)
    double _fleet_slew_rad_s = M_PI / 180.0;
    double _fleet_min_sim = 0.5; ///< a 16-element noise model scores ~0.2 against any F
    /// Per pol, after the last consensus update (diagnostics, read unlocked by REST):
    double _fleet_err_deg[2] = {0.0, 0.0}; ///< arg<F, G>: the offset still to remove
    double _fleet_sim[2] = {0.0, 0.0};     ///< |<F, G>| / (|F| |G|)
    bool _fleet_applied[2] = {false, false};
    bool _fleet_slewing[2] = {false, false}; ///< one WARN per slew episode, one when done
    /// A warm half below _fleet_min_sim for this long takes the reference's shape (live mode
    /// only; config elem_sum_shared_reseed_s). Once per episode, at most once per interval.
    double _fleet_reseed_s = 600.0;
    /// ... and only while the sibling pol matches F at this similarity or better: both pols off
    /// F at once means F is the stale one.
    double _fleet_reseed_sib_sim = 0.8;
    gnss::ReseedState _fleet_reseed[2];
    /// The F-engine start F was made under (frame0, integer second; config
    /// elem_sum_shared_ref_frame0, POST frame0), 0 if not known. While it is the start of the
    /// records in hand, both pols off F means the model failed, not F, and each pol re-seeds
    /// without its sibling's agreement.
    int64_t _fleet_ref_frame0 = 0;
    std::atomic<double> _frame0_utc{0.0}; ///< utc0 of the newest records
    /// REST staging (under _gain_mtx), applied by fleet_ref_apply_pending in the next
    /// shared_consensus on the main thread, which runs only while elem_sum_shared is on.
    std::vector<std::complex<double>> _pending_fleet_ref;
    bool _pending_fleet_ref_set = false;
    int _pending_fleet_mode = -1;
    double _pending_fleet_slew_deg_s = -1.0;
    int64_t _pending_fleet_ref_frame0 = -1;
    void fleet_ref_apply_pending();
    /// Bad inputs (gnssBadInputs.hpp): frame inputs out of the channel-noise average and F. The
    /// static config manual_bad_inputs, plus the node's bad-input list (config
    /// updatable_config/bad_inputs), followed at frame boundaries.
    std::vector<int> _elem_inputs; ///< [n_elem] config elem_inputs: each element's frame input
    std::vector<int> _manual_bad_inputs;               ///< sorted
    std::vector<int> _bad_inputs;                      ///< sorted: manual plus the update in force
    std::vector<int> _chan_norm_elems_cfg;             ///< chan_noise_norm_elems as configured
    std::vector<std::complex<double>> _g_fleet_ref_in; ///< F as configured or posted
    std::string _bad_inputs_path;                      ///< the block followed; empty = none
    gnss::BadInputsQueue _bad_inputs_queue;
    nlohmann::json _bad_inputs_pub; ///< for /get_elem_cal, under _chan_w_mtx
    bool bad_inputs_callback(nlohmann::json& update);
    void bad_inputs_apply(const gnss::BadInputs& u);
    /// _g_fleet_ref = _g_fleet_ref_in with the entries of _bad_inputs at 0.
    void fleet_ref_mask();
    /// The weights in force for every PRN (each pol scaled by the PRN's _pol weight): the model,
    /// blended toward F's shape in shape mode by _shape_mix, which ramps over _shape_ramp_s.
    std::vector<std::complex<double>> _g_apply;
    double _shape_mix = 0.0;
    double _shape_ramp_s = 60.0;
    double _shape_t = 0.0;
    void shared_apply(double now_s);
    bool shared_frozen(double now_s);
    std::vector<gnss::PolCombine> _pol; ///< per PRN: the two pols' weights
    /// Per PRN: the gauge of the weights this record was combined with (1 unless the shared
    /// model's are in force); the record's rotation carries it.
    std::vector<std::complex<double>> _pol_gauge;
    std::vector<std::complex<double>> _w_scratch; ///< [n_elem] held weights being built
    void shared_reset_prn(size_t p);
    void shared_consensus(double now_s);
    void shared_reseed_idle(double now_s);
    void shared_hold(size_t p);
    /// @p steered: the slot's geometry is fresh and steers this record.
    void shared_pol_update(size_t p, const std::complex<double>* g_prompt, double dt_s,
                           bool steered);
    std::vector<gnss::ElemSteer::cf>
        _steer_buf; ///< this PRN's [n_chan][n_elem] phasors, copied under _steer_mtx
    uint8_t _steer_nchan_warned = 0;
    std::vector<uint8_t> _anchor_warned; ///< one WARN per PRN when the phase anchor leaves the
                                         ///< reference element; cleared when the cal is rebuilt
    /// Scratch, [ROWS_PLAIN][n_elem]: the per-antenna covering-mask sum, reused per PRN so the
    /// per-record path does not allocate.
    std::vector<std::complex<double>> _g_elem;

    // Carrier NCO state per PRN slot.
    std::vector<double> _phi;
    std::vector<double> _phi_cyc;      ///< NCO phase in cycles, unwrapped, for the commanded-phase
                                       ///< export; _phi takes the same steps, wrapped, in rad
    std::vector<double> _phi_cmd_prev; ///< previous record's commanded phase (cycles)
    std::vector<uint8_t> _phi_cmd_ok;
    std::vector<uint8_t> _fcar_prev_ok;
    std::vector<uint8_t> _a_prev_ok;
    std::vector<int64_t> _wstart_prev;

    /// Per-channel prompt spectrum, served on `<unique_name>/get_spectrum?window=N`: per PRN
    /// and covering channel, the window sum of the prompt with the header's element combine
    /// and the record's NCO rotation `rot`, for the broker's phase-slope delay fit. `rot` is
    /// one phase per record, so it stops the residual carrier winding the sum without touching
    /// the cross-channel phases. Needs `channel_ids`. The window index is floor(wstart /
    /// _spec_win_samples) on the F-engine sample clock, so every instance puts a record in the
    /// same window; a ring keeps recent windows and reads reset nothing.
    ///
    /// Comb export (gnssRecord.hpp's chan block): the same per-channel prompt, with early and
    /// late, written per record for fits across records. Off by default; needs channel_ids.
    bool _chan_export = false;
    std::vector<int> _spec_freq_ids; ///< [n_chan] F-engine freq_id per channel
    int64_t _spec_win_samples = 0;   ///< window length, samples
    /// One accumulated window. Window i lives in _spec_ring[i mod depth] until the ring wraps
    /// past it; the slot's own `idx` says which window it holds.
    struct SpecWindow {
        int64_t idx = -1;                   ///< window index, or -1 for an unused slot
        int64_t w0 = -1, w1 = -1;           ///< wstart of the first/last record in it
        std::vector<double> re, im, energy; ///< [n_prn * n_chan]
        std::vector<int> nrec;              ///< [n_prn]
        /// [n_prn] REC_PHI0 at the window's first record, published so a consumer can put
        /// windows on one phase reference; and the count of fresh acquisitions (reanchored == 1)
        /// in the window, across which no constant relates its records.
        std::vector<double> phi0;
        std::vector<int> nreanchor;
    };
    std::vector<SpecWindow> _spec_ring; ///< depth from config; index -> idx % depth
    int64_t _spec_max_idx = -1;         ///< newest index seen; complete windows are < this
    std::mutex _spec_mtx;               ///< guards _spec_* between the record path and REST
    // Per-element complex gain prior from POST /set_elem_gain (e.g. an N2 eigenvector with the
    // sky removed): staged here by REST, seeded into every PRN's ElemCal by begin_frame.
    std::mutex _gain_mtx; ///< guards every _pending_* field between REST and the record path
    std::vector<std::complex<double>> _pending_gain;
    bool _pending_gain_set = false;
    /// Reference element staged by POST /set_reference_element, applied at the next frame
    /// boundary; -1 = nothing pending. Applying rebuilds every PRN's ElemCal cold (prior and
    /// learned gains are anchored to the old reference) and resets the shared model, so the
    /// header rides the bare new reference for ~3 tau.
    int _pending_ref = -1;
    std::vector<std::complex<double>> _spec_scratch; ///< [n_elem] per-channel cal-combine input

    // Beam cube: per-(PRN, subband bin, element) sums over a window.
    /// The element blocks sum over channels and the comb block over elements; the cube keeps
    /// both axes, from `corr` (unsteered, after any live projection), because the beam changes
    /// across a wide or BOC signal. Pushed to cube_buf, not written into the record. Each term
    /// is A_e,c = G_e,c / E_c: one replica is
    /// correlated against every element, so a common channel energy keeps the antenna ratios
    /// comparable. The incoherent sum still carries the noise pedestal; the reader debiases it
    /// from the probe PRNs, in the power domain.
    bool _cube_on = false;
    int _cube_bins = 0; ///< subband bins: one per channel

    /// The incoherent sum is the beam; the coherent sum (terms rotated by the NCO) keeps the arc
    /// for calibration, phased-array maps and delay. Its phase reference _phi[p] resets on a
    /// fresh acquisition and steps on a re-pin, so phi0 is published with it. Do not reference
    /// each window to its own first record instead: that gives every window its own arbitrary
    /// phase. Residual carrier, a limping carrier loop and symbol flips the replica does not
    /// remove all shrink the coherent sum as a weak beam would, so the window's coherence is
    /// |SUM coh|^2 / (w * SUM |A|^2): 1 when fully coherent, ~1/w when the arc was lost.
    /// Windows are indexed as for the spectrum ring.
    struct CubeWindow {
        int64_t idx = -1;                   ///< window index, or -1 for an unused slot
        int64_t w0 = -1, w1 = -1;           ///< wstart of the first/last record in it
        double utc0 = 0.0;                  ///< UTC of sample 0 as stamped on its records
        std::vector<double> coh_re, coh_im; ///< [n_prn * n_bin * n_elem] SUM A_e,c * rot_nco
        std::vector<double> incoh;          ///< [n_prn * n_bin * n_elem] SUM |A_e,c|^2
        std::vector<double> w;              ///< [n_prn * n_bin] (record, channel) term count
        std::vector<double> energy;         ///< [n_prn * n_bin] SUM replica energy
        std::vector<int> nrec;              ///< [n_prn] records contributing
        std::vector<double> phi0;           ///< [n_prn] _phi[p] at this window's first record
        std::vector<int> nreanchor;         ///< [n_prn] fresh acquisitions (reanchored == 1)
        /// cube_window_for() calls into this window so far: one per running PRN per record,
        /// so not a record count. Used only by the window-length unit check there (a length
        /// given in hops rather than samples gives one record per window).
        int nrec_seen = 0;
    };
    std::vector<CubeWindow> _cube_ring; ///< depth from config; index -> idx % depth
    int64_t _cube_win_samples = 0;      ///< window length in F-engine samples
    int64_t _cube_max_idx = -1;         ///< newest index seen; complete windows are < this
    int _cube_singleton_windows = 0;    ///< consecutive windows that saw only one call
    bool _cube_win_warned = false;      ///< the unit-error warning fires once, not per record
    /// The window cube_window_for() completed, until take_cube_window().
    const CubeWindow* _cube_ready = nullptr;
    int _cube_max_bins = 0;    ///< frame is sized for this many bins, zero-padded
    int _cube_max_prn = 0;     ///< and this many PRN slots, the same on every sender
    int64_t _cube_dropped = 0; ///< windows lost to a full buffer, cumulative
    std::string _cube_chain;   ///< "<host>/<stage>" (or beam_cube_chain), stamped in every frame
    int _cube_gpu = -1;        ///< beam_cube_gpu, stamped in every frame for the reader

    /// The ring slot for the window owning `wstart`, cleared when a new window takes it.
    /// Opening a later window completes the previous newest one, for take_cube_window().
    CubeWindow& cube_window_for(int64_t wstart);
    /// The ring slot for the window owning `wstart`, cleared when a new window takes it. Caller
    /// holds _spec_mtx.
    SpecWindow& spec_window_for(int64_t wstart);
    /// GET get_spectrum: window `?window=N` of the per-channel spectrum, or the newest complete
    /// one.
    nlohmann::json get_spectrum(const RestQuery& query);
    void set_elem_gain_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    /// Geometry for the element steering: POST {"<prn>": [az_deg, el_deg, az_rate_dps,
    /// el_rate_dps, t_utc], ...} (a bare [az_deg, el_deg] is held), with optional
    /// "_bore": [sep_deg, t_utc].
    void set_sat_geometry_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    void set_elem_sum_adapt_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    void set_elem_sum_shared_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    /// {"ref": [[re, im], ...] ([] clears), "mode": "off|live|shape", "slew_deg_s": x}, every
    /// field optional; staged, applied at the next consensus update (about once a second, and
    /// only while elem_sum_shared is on).
    void set_elem_sum_shared_ref_callback(kotekan::connectionInstance& conn,
                                          nlohmann::json& request);
    nlohmann::json get_elem_cal();
    /// The per-element instrumental delay estimate behind lane_transfer_inst_slope.
    nlohmann::json get_lane_inst();
    void set_reference_element_callback(kotekan::connectionInstance& conn, nlohmann::json& request);

    /// Live slot membership (docs/CHORD_LIVE_PRN_RECONFIG.md). Reconcile @c _prns with the
    /// PRNs the producer stamped into this frame's first-record @ref gnss_gpu::PrnCtl, and
    /// cold-reset every per-slot accumulator of a slot whose satellite changed. The producer
    /// owns slot membership, so this stage has no /set_prns of its own. Returns the number of
    /// slots that changed (0 in steady state).
    int follow_frame_prns(const void* pctl, int n_prn);

    // Bright-satellite projection (gnssProjSubspace.hpp).
    /// v' = v - Q (Q^H v) per channel, on every row of every slot that is not itself a source.
    /// Mode (elem_proj_mode, POST /set_elem_proj) 0 = off. 1 = shadow: the projected prompt
    /// feeds a second learner (_cal_proj) and the capture diagnostics only. 2 = live: rows are
    /// projected in place in the input frame (this stage is its only consumer) before anything
    /// reads them, so everything downstream sees projected data. Basis sources, in order: own
    /// slots inside elem_proj_deg of boresight (their prompt row); sibling chains' entries on
    /// the ProjBoard (same group, matched by freq_id); the top eigenvectors of the probe rows'
    /// covariance. A probe direction (own or a sibling's) is used only while the broker reports
    /// a satellite inside elem_proj_deg, and not when proj_identify names it as one steered
    /// slot's own signature. A slot that has run for _proj_probe_since_s and has no fresh
    /// geometry is a probe.
    std::atomic<int> _proj_mode{0};
    std::atomic<double> _proj_deg{4.0};
    std::atomic<int> _proj_rank_max{2};
    std::atomic<double> _proj_max_age_s{2.0};
    std::atomic<double> _proj_probe_frac_min{0.5};
    int _proj_kmax_alloc = 2; ///< basis columns allocated
    /// Covariance time constants. The own-row tracker accumulates in the source's steered
    /// frame (its geometric phase ramp removed), so it can average for seconds without
    /// smearing the direction as the satellite moves. The probe stack has no geometry to
    /// remove (its emitter is unnamed), so its time constant is short.
    double _proj_tau_s = 4.0;
    double _proj_probe_tau_s = 1.0;
    std::vector<gnss::ElemSteer::cf> _proj_steer; ///< [kmax][n_chan][n_elem] the sources' steering
    double _proj_probe_since_s = 90.0;
    double _bore_az_deg = 180.0, _bore_el_deg = 81.41;
    std::string _proj_group;     ///< board key: the GPU instance ("gnss0")
    char _proj_sys = '?';        ///< constellation letter of this chain's PRNs
    std::vector<int> _proj_fids; ///< [n_chan] freq_id per channel (channel_ids)
    // #190 lane directions: every running non-probe slot's averaged steered prompt row,
    // published per channel on the ProjBoard (src 2) for GnssN2Project. Config
    // elem_dir_publish off|all, elem_dir_tau_s (0.5), elem_dir_every records (4),
    // elem_dir_fit 0 average | 1 line per element, elem_dir_lead_s (0, fit 1 only),
    // elem_dir_coh_min (0.05: ~3x the noise floor 1/n, so probe slots never publish). Owner
    // "<unique_name>/lane/<prn>"; retired when the slot
    // stops or changes PRN. Rows are taken after the in-place elem projection, so a
    // victim's row carries no bright-source leakage. elem_dir_hold_s (0 = off): a channel whose
    // row falls below elem_dir_coh_min (a bright pass takes the tracker's lock) keeps
    // publishing its last coherent mean, steered with the current geometry, for this long.
    // elem_dir_hold_agree_cos2 (0 = off): that mean is kept only while it agrees with the
    // slot's most coherent channel (LaneDirection::cross_overlap).
    bool _lane_on = false;
    double _lane_tau_s = 0.5, _lane_best_tau_s = 6000.0, _lane_lead_s = 0.0;
    int _lane_fit = 0;
    int _lane_every = 4;
    double _lane_coh_min = 0.02;
    double _lane_hold_s = 0.0;
    double _lane_hold_coh_min = 0.08;   ///< the hold snapshot's coherence floor
    double _lane_hold_frac = 0.9;       ///< ... and within this of the slot's best (peak-hold)
    double _lane_capture_cos2 = 0.5;    ///< a live direction further from the held one is captured
    double _lane_capture_gain = 1.5;    ///< ... and its coherence jumped this much above the best
    double _lane_hold_agree_cos2 = 0.0; ///< a snapshot agrees with the slot's best channel (0 off)
    std::vector<std::complex<double>> _lane_hdir; ///< [n_elem] scratch: the held direction
    /// Running totals of lane publish outcomes (the lane_publish_total gauge).
    uint64_t _dg_live = 0, _dg_held = 0, _dg_no_snap = 0, _dg_expired = 0, _dg_unsteered = 0,
             _dg_captured = 0, _dg_hold_refused = 0;
    std::string _lane_group;
    std::vector<int> _lane_fids;
    gnss::LaneDirection _lane;
    std::vector<std::complex<double>> _lane_scratch;
    std::vector<double> _lane_t_prev; ///< [n_prn] utc of the last fed record, 0 = none
    std::vector<int> _lane_prn, _lane_pub, _lane_cnt;
    std::vector<std::string> _lane_owner;
    // lane_transfer_freq_ids: channels outside channel_ids where the same satellites carry
    // another signal (the Galileo E6 PRS lobe beside E6-B/C, GPS L2 P(Y) beside L2C). Each gets
    // the direction of the nearest channel published this round, turned through the slot's
    // geometric delay: q(f2) = q(f1) exp(-i sign 2 pi (f2 - f1) tau_e), under the same owner.
    // With lane_transfer_inst_slope (default true) the transfer also turns each element by its
    // instrumental delay (gnss::InstDelay), measured from adjacent published channels of every
    // slot and forgotten over lane_transfer_inst_tau_s (300 s); until that has averaged for
    // tau_s the transfer is geometric only. With lane_transfer_inst_apply false (GnssN2Project
    // lane_inst_phase) the delays are still estimated and served (get_lane_inst) but not applied:
    // the transfer is carried by the instrumental phase table and the pooled delays GnssN2Project
    // holds (gnss::InstCarryBoard) and marked carried, or, while it holds none, published geometric
    // only for the stage to carry. A transfer records its source channel (fid_src).
    std::vector<int> _lane_xfer_fids;
    // lane_transfer_prns, lane_transfer_prn_freq_ids: more channels for these PRNs' lanes only,
    // where they carry a signal no chain tracks (Galileo E14 and E18 send no E6-C).
    std::vector<int> _lane_xfer_prns;
    std::vector<int> _lane_xfer_prn_fids; ///< _lane_xfer_fids and lane_transfer_prn_freq_ids
    std::vector<char> _lane_ok;           ///< [n_chan] published this round: 1 live, 2 held
    std::vector<std::complex<double>> _lane_pubdir; ///< [n_chan][n_elem]
    std::vector<gnss::ElemSteer::cf> _lane_shift;   ///< [n_elem]
    bool _inst_on = false;
    bool _inst_apply = true; ///< lane_transfer_inst_apply
    double _inst_tau_s = 300.0;
    int _inst_df_fid = 0; ///< the channel spacing the estimate is fed at, freq_ids
    gnss::InstDelay _inst;
    /// !_inst_apply: the transfers' carry by InstCarryBoard
    gnss::InstCarryCache _inst_carry;
    double _inst_gauge_t = 0.0; ///< utc of the last gauge update
    kotekan::prometheus::Gauge* _m_inst_rms_ns = nullptr;
    kotekan::prometheus::Gauge* _m_inst_weight = nullptr;
    kotekan::prometheus::Gauge* _m_inst_warm = nullptr;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* _m_lane_pub = nullptr;
    bool _proj_ready = false;
    std::string _proj_mode_s; ///< elem_proj_mode as configured
    uint8_t _proj_nchan_warned = 0;
    std::vector<std::unique_ptr<gnss::ProjSubspace>> _proj_own; ///< per slot, while it is a source
    gnss::ProjSubspace _proj_probe;                             ///< the probe-row stack
    std::vector<gnss::ProjBasis> _proj_Q; ///< [n_chan] the basis in force this record
    std::vector<uint8_t> _proj_isB;       ///< [n_prn] slot is a source this record
    std::vector<uint8_t> _proj_isProbe;   ///< [n_prn] slot fed the probe stack this record
    std::vector<uint8_t> _slot_was_run;   ///< [n_prn] run flag of the previous record
    std::vector<double> _slot_run_since;  ///< [n_prn] steady time the slot started running
    int64_t _proj_wstart_prev = 0;
    int _proj_k_rec = 0; ///< max k over channels this record (0 = inert)
    uint64_t _proj_solve_ctr = 0;
    bool _proj_pub_own = false, _proj_pub_probe = false;
    std::vector<gnss::ElemCal> _cal_proj; ///< per slot: the learner fed the projected prompt
    std::vector<double> _cap_plain, _cap_proj, _b_cos2, _sim_pp; ///< per slot (-1 = not measured)
    std::vector<std::complex<double>>
        _g_proj; ///< [n_elem] projected, steered, channel-summed prompt
    std::vector<std::complex<double>> _v_scratch; ///< [n_elem]
    std::vector<uint8_t> _proj_steered;           ///< [n_prn] slot had a fresh table this record
    std::string _proj_owner_probe; ///< unique_name + "/probe" (the board owner of the probe stack)
    std::vector<int> _proj_sig;    ///< signature of the source set, for change detection
    std::vector<uint8_t> _proj_probe_used;  ///< [n_chan] a probe direction was used this record
    const double* _proj_corr_rec = nullptr; ///< this record's raw corr rows (proj_identify)
    // Served state: written by the record path, read by REST without a lock (torn reads of a
    // diagnostic double are acceptable; a lock on the per-record path is not).
    std::vector<double> _proj_probe_frac; ///< [n_chan] probe-stack component-0 energy fraction
    std::vector<uint8_t> _proj_probe_on;  ///< [n_chan] probe trigger latched (hysteresis)
    double _proj_log_t = -1.0e18;         ///< steady time of the last source-change log line
    std::vector<int> _proj_k_ch;          ///< [n_chan] k in force
    std::vector<int> _proj_src_ch;        ///< [n_chan] bitmask: 1 own row, 2 sibling, 4 probe stack
    double _proj_us = 0.0;                ///< EMA of proj_prepare_record's elapsed time, us
    uint64_t _proj_active_records = 0;
    std::string _proj_desc; ///< the current sources (log/REST); under _proj_mtx
    std::mutex _proj_mtx;
    void proj_prepare_record(const double* corr, const void* pctl_rec, int n_chan, int n_e,
                             int64_t wstart, double utc, double now_s);
    void proj_reset_slot(size_t p, double now_s);
    void proj_slot_inplace(double* corr_rw, const void* pctl_slot, int n_chan, int n_e, int n_rows);
    void proj_slot_shadow(const double* corr, const void* pctl_slot, int n_chan, int n_e,
                          bool steered);
    void proj_slot_diag(size_t p, const void* pctl_slot, int n_chan, int n_e, bool steered);
    /// Which own slot a raw-frame direction is: among this record's raw prompt rows on the
    /// channel (running, non-probe slots), the one lying along q (cos^2 >= 0.5) when it is the
    /// only one, or the one 10x brighter (cos^2 x |row|^2) than the next when several do.
    /// -1 = none: nothing of ours along it, or several rows along it with no dominant one --
    /// the signature of a common interferer captured in every victim's row, i.e. an emitter we
    /// do not track. @p n_along receives the count of rows along q.
    int proj_identify(const std::complex<double>* q, int ch, int n_e, const void* pctl_rec,
                      int* n_along);
    std::vector<uint8_t> _proj_dropped; ///< [n_prn] a probe direction was this steered slot's own
                                        ///< signature and was dropped this record
    void set_elem_proj_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    void set_elem_pol_tau_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    void set_elem_pol_freeze_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
};

} // namespace gnss

#endif // GNSS_RECORD_CHAIN_HPP
