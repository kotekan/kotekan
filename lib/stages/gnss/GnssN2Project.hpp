/**
 * @file
 * @brief Project the brightest spatially coherent components (the transiting GNSS
 *        satellites) out of the science N^2 per frame, before N2Accumulate.
 *  - GnssN2Project : public kotekan::Stage
 */
#ifndef GNSS_N2_PROJECT_HPP
#define GNSS_N2_PROJECT_HPP

#include "Config.hpp"
#include "Stage.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "gnssCombPlan.hpp" // for CombWatch, ChainComb
#include "gnssElemSteer.hpp"
#include "gnssFleetLane.hpp"
#include "gnssFleetPlan.hpp" // for LanePlan, PlanWant
#include "gnssN2ProjectMath.hpp"
#include "gnssProjSubspace.hpp"
#include "restServer.hpp"

#include "json.hpp" // nlohmann::json for the REST callbacks

#include <atomic>
#include <complex>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

/**
 * @class GnssN2Project
 * @brief Per frame, per channel: EMA the live block's off-diagonal covariance, solve its top-k
 *        subspace, and write (I - QQ^H) V (I - QQ^H) for the frame's live block V into the
 *        output copy.
 *
 * The N^2 is linear in the visibilities, so projecting the correlator's own per-frame matrix
 * is exact and needs no second quantisation. The direction comes from the data: the EMA of the
 * live block's off-diagonal part, solved by ProjSubspace (which completes the diagonal from its
 * rank-k model), so per-input noise levels never enter the eigenproblem and no satellite
 * identity, ephemeris or health is needed. The applied direction lags by the EMA and up to
 * solve_every frames; a direction ~1 s old nulls within 0.1 dB of the current one, while 10 s
 * old loses 8-9 dB.
 *
 * Rank. k is gated per channel. Components with participation ratio below pr_min are skipped.
 * The first remaining one must carry frac_first_min of the off-diagonal energy left after the
 * skipped ones (0.8x that while already on) and lambda_min_rel mean autos: the quiet-sky GNSS
 * ensemble is full rank and its brightest member carries ~13% of the energy, so nothing is
 * projected until one emitter dominates. Further components must pass ProjSubspace's rel_min
 * and frac_next_min gates; k_max caps k. Each projected direction removes ~1/n_live of the sky
 * with it, so the cap stays small on a small array.
 *
 * Output. The projected live block is written into the output copy that N2Accumulate reads,
 * with the products between the stations and the other inputs projected on the station side
 * (X <- (I - QQ^H) X): the frame is that of the projected station voltages, and the other
 * inputs' own products are unchanged. The input frame stays raw, as the subspace estimator must
 * see it: a projected input would null its own source and oscillate.
 *
 * Reporting. Per-channel gauges labelled by freq_id: k; lambda0_rel and frac0, the first
 * spread component's eigenvalue in mean autos and its energy fraction (the trigger); pr0,
 * component 0's participation ratio; null_db, the strongest spread component left after
 * projection relative to the first projected one (a second ProjSubspace tracks the projected
 * matrix every frame and is solved on the frame before each gauge update, as are the lanes'
 * Rayleigh quotients lane_rq_{conj,raw}_db).
 *
 * Timing. kotekan_gnss_n2project_frame_ms is the mean time from a frame's arrival to its last
 * channel. kotekan_gnss_n2project_phase_ms{phase} splits it, ms per frame over the same frames:
 * `serial`, the stage thread's time outside the channel loop; `loop`, the loop's wall time; the
 * loop's phases (Phase), thread time summed over the workers; and `loop_cpu`, the workers' CPU
 * time in the loop's channels, which falls short of the phases' sum by the time they were
 * blocked or descheduled there.
 *
 * @buffer in_buf   int32 n2k_correlation [Tc][F][blocks][16][16][2] (host_correlation_buffer);
 *                  with gpu, cudaGnssN2Project's live-block frames
 * @buffer out_buf  same shape: the projected copy for N2Accumulate; not with gpu
 *
 * @conf num_elements, num_local_freq, samples_per_data_set, sub_integration_ntime  as the N^2
 * @conf stations         Int list. Live station indices (correlator order).
 * @conf updatable_config/bad_inputs String, optional. The updatable bad-input block bufferBadInputs
 *                        reads (bad_inputs, start_time, update_id). Its bad_inputs index the same
 *                        flat input axis as the stations. From the first frame at or after
 *                        start_time (with gpu, the first frame the basis is applied to; no
 *                        start_time: the next frame) a flagged station is masked: its rows and
 *                        columns of the live block are zeroed before anything is estimated, it is
 *                        left out of every lane direction and of the noise model, and the frame
 *                        is written as for an input outside the stations. The stations axis and
 *                        every record keep their size. A change of mask restarts the eigen
 *                        subspaces, lane_rank_min_rel's subspace and the lane memory; the noise
 *                        model of a station unmasked again is reseeded from its block. An update
 *                        flagging more than half the stations is an outage and is ignored.
 *                        GET <unique_name>/get_bad_inputs serves the mask in force (update_id,
 *                        seq, the masked stations' inputs).
 *
 * The first frame's coarse frequencies label the channels; a later frame with other ones is
 * FATAL (a rewired comb: kotekan restarts). GET <unique_name>/comb serves live_freq_ids on them
 * (gnss::comb_reply; with gpu, local_channels are the slots).
 * @conf mode             String, default live, and live is the only value accepted.
 * @conf tau_s            Double. Covariance EMA time constant, s (0.5).
 * @conf k_max            Int. Rank cap (3).
 * @conf frac_first_min   Double. Trigger: the first spread component's energy fraction (0.4).
 * @conf lambda_min_rel   Double. Trigger: its eigenvalue / mean auto (3.0).
 * @conf live_freq_ids    Int list. The projected block is written only for these absolute
 *                        freq_ids, resolved against the first frame's coarse frequencies (fatal
 *                        if its metadata has none); must not be empty. Metrics cover every
 *                        channel unless eigen_channels is live. The contract with the cosmology
 *                        pipeline: live writes touch exactly the GNSS lobes exempted from
 *                        first-stage RFI excision (the config generator's "exempt").
 * @conf eigen_channels   String, all (default), live or list. With live, a channel outside
 *                        live_freq_ids is skipped entirely: no covariance, no solve and no
 *                        gauges. Its output is the input copy either way, and each channel's
 *                        subspace is its own, so the live channels' output is unchanged. The
 *                        cost is per channel and ~n^2 in the stations, so this is what pays for
 *                        a larger station set; the price is the other channels' diagnostics.
 *                        With list, the eigen path runs on eigen_freq_ids; a live channel
 *                        outside them gets the lane projection only (a lane target beside the
 *                        lobes), and null_db and the eigen gauges stay 0 there.
 * @conf eigen_freq_ids   Int list. With eigen_channels list: the eigen path's absolute
 *                        freq_ids, resolved like live_freq_ids.
 * @conf pr_min           Double. A component must be spread over the array: participation
 *                        ratio 1 / sum |q_i|^4 >= pr_min (6.0). A lone correlated input pair
 *                        (cross-talk, or one saturated dish's two pols) is a rank-1 term with
 *                        PR = 2 that the least-squares fit scores as a full component; a
 *                        satellite spans 20-40 of 48 inputs.
 * @conf solve_every      Int. Frames between solves per channel (4).
 * @conf metric_period_s  Double. Gauge update period (1.0).
 * @conf archive_period_s Double. Accepted; it has no effect.
 * @conf num_workers      Int. OpenMP threads sharing the channel loop, the frame copy included
 *                        (1). They inherit the stage's cpu_affinity, which should list as many
 *                        cpus. The output does not depend on it.
 *
 * Known-satellite directions (#190). With source lanes or lanes+residual the stage first
 * projects, per live channel, the directions the chains publish on the process-wide ProjBoard
 * (src 2, gnssLaneDirection.hpp: each tracked PRN's averaged prompt row, in the tracker's
 * element frame), mapped onto the stations axis through tracker_stations, conjugated
 * (lane_conj: the N^2 is E_i conj(E_j) and a row is conj(E_e), so the N^2-frame direction is
 * the row's conjugate; the two Rayleigh quotients lane_rq_{conj,raw}_db settle it on sky),
 * ordered by row power, gated by coherence and Gram-Schmidt'd (a sibling chain's copy of the
 * same emitter is dropped). lanes+residual then runs the data-driven path above on what is
 * left, as the detector of unlisted emitters; lanes alone runs no eigen path. Each lane costs
 * 1/n of the sky and ~4 n^2 operations per channel-frame, so k_lanes_max is a budget. An entry
 * the assembler holds (elem_dir_hold_s: the row lost coherence) is a lane like any other;
 * lane_held_k counts them per freq_id.
 *
 * @conf source            String. eigen (default: the data-driven subspace only), lanes, or
 *                         lanes+residual.
 * @conf board_group       String. The ProjBoard group of this GPU's chains, e.g. "/gnss0"
 *                         (an assembler's unique_name up to its first '_'). Required with lanes.
 * @conf tracker_stations  Int list. The chains' element axis: station of tracker element e
 *                         (live_element_tiles[e >> 4] * 16 + (e & 15)). Required with lanes.
 * @conf k_lanes_max       Int. Lane directions per channel at most (8).
 * @conf lane_max_age_s    Double. A board entry older than this is ignored (1.0).
 * @conf lane_coh_min      Double. Minimum LaneDirection coherence of a usable row (0.08: five
 *                         times the noise floor ~1/n at 96 elements; a satellite at per-record
 *                         SNR 0.1 per element reads ~0.11).
 * @conf lane_min_new_frac Double. Gram-Schmidt: a direction with less than this fraction of
 *                         its energy outside the basis so far is a duplicate (0.1).
 * @conf lane_one_per_sat_coh Double (0: off). One lane per satellite per channel: a satellite
 *                         whose most coherent native lane (measured on this node, in this channel:
 *                         board, not carried, not relayed) reaches this coherence keeps that lane
 *                         alone; its other lanes (other native ones, e.g. L2C beside L2 P(Y), and
 *                         every carried, relayed or planned one) are dropped before the
 *                         Gram-Schmidt (gnssLaneSat.hpp; the lane dump records them as verdict 0,
 *                         new_frac -2). A satellite without one keeps all its lanes.
 * @conf lane_conj         Bool. Conjugate the row into the N^2 frame (true).
 * @conf lane_probe        Bool. Measure what k_lanes_max cuts (false): each frame, one live
 *                         channel in turn continues the Gram-Schmidt past the cap without
 *                         projecting it. Per freq_id, lane_sats counts the satellites among the
 *                         lanes projected (the chains of one constellation share PRNs),
 *                         lane_demand_k the lanes the duplicate test admits with no cap, and
 *                         lane_sats_cut the satellites with an admitted lane past the cap and
 *                         none before it.
 *
 * Fleet lanes (docs/CHORD_FLEET_LANES.md). With lanes, GET <unique_name>/get_lanes serves the
 * board's measured lane directions (per owner the channel of best coherence, with the track
 * each was steered with) for the relay that carries them to the other nodes. With fleet_lanes,
 * POST <unique_name>/set_lanes takes the relay's set: each lane is evaluated on the live
 * channels its target ranges cover (gnssFleetLane.hpp: the lane_transfer_freq_ids transfer
 * with the line of sight moved along its track, every fleet_lane_rebuild_s) and appended to
 * build_lanes' candidates after the board's, so a local lane always wins the duplicate test
 * and the budget. A set older than fleet_lane_max_age_s is not used: a dead relay leaves the
 * local lanes. The body may carry the instrumental phase table (inst_phase: made_frame0, fids
 * ascending, phase_deg [knot][tracker element] with null where a knot does not hold the
 * element; {} clears it, absent keeps it); inst_phase_knots (0 = none) and inst_phase_age_s
 * report it.
 *
 * @conf lane_serve_freq_ids   Int list. Channels outside live_freq_ids whose board lanes
 *                             get_lanes also serves, for the relay to carry into the
 *                             projected band (L1 C/A to L2). Nothing is written on them
 *                             (empty).
 * @conf lane_serve_freq_ids_max Int, optional. With it, lane_serve_freq_ids lists the whole
 *                             band and only those on the comb of the first frame (freq_id mod
 *                             16) are served; at most this many.
 * @conf fleet_lanes           Bool. Accept posted lanes (false).
 * @conf elem_positions_enu    Double list, [n][3]. The tracker elements' positions, metres
 *                             ENU (the assemblers' value). Required with fleet_lanes.
 * @conf elem_steer_sign       Double. The assemblers' steering sign (1.0).
 * @conf fleet_lane_max_age_s  Double. A posted set older than this is ignored (10.0).
 * @conf fleet_lane_rebuild_s  Double. How often the posted lanes are re-evaluated along their
 *                             tracks (0.25).
 * @conf lane_resteer          Bool. Turn each board lane whose line of sight moves faster
 *                             than LANE_RESTEER_RATE (a LEO satellite) along its track to
 *                             the integration's own time before using it (false). A lane is
 *                             used up to lane_max_age_s after the instant its track
 *                             describes, ~0.3 deg for a GuoWang satellite. Needs
 *                             elem_positions_enu.
 * @conf lane_inst_phase       Bool. Carry every transferred lane, the board's (ProjEntry xfer,
 *                             from fid_src) and the relay's, through the instrumental phase
 *                             table set_lanes posts (inst_phase), per element where the table
 *                             holds it and through the pooled delays (inst_delay_ns) where it
 *                             does not (false). The stage hands the table and the delays to the
 *                             assemblers (gnss::InstCarryBoard), which then carry their
 *                             transfers before publishing them (ProjEntry carried), so their
 *                             own projection reads the same lanes; they must apply no delays of
 *                             their own (lane_transfer_inst_apply false). A transfer that is not
 *                             carried is carried here. Needs fleet_lanes. Off, a posted table
 *                             is kept and reported but not used.
 * @conf lane_inst_phase_max_age_s Double. The table is cleared when the last post that carried
 *                             it is older than this, s (900, three of the relay's reposts; 0 =
 *                             never): a dead relay must not leave a table from before an
 *                             F-engine start.
 * @conf lane_rank_min_rel     Double. Where the raw block holds a mode of at least this many
 *                             mean autos, the board lanes that explain at least as much of it
 *                             go first, in order of the power they explain, and the rest
 *                             follow in tracker-power order (0 = off: tracker-power order).
 *                             At a bright pass every lane on the channel carries some of the
 *                             source; ranked by tracker power, a contaminated lane could go in
 *                             first and drop the satellite's own lane as its duplicate (#229).
 *                             The block's top LANE_RANK_MODES modes are tracked by one step of
 *                             subspace iteration per frame.
 *
 * auto_raw_db / auto_proj_db per freq_id: the mean auto over the live block before and
 * after projection, dB of correlator units, so a spectrum of what the projection removed
 * can be drawn from the gauges (null_db is a ratio of coherent components, not of power).
 *
 * Fleet lane plan (docs/CHORD_FLEET_LANE_PLAN.md). With lane_report_buf the stage reports,
 * every lane_report_period_s, the lanes the board holds that a chain measured itself (to the
 * gather, where they are every GPU's sources); that alone changes nothing of what it projects.
 * With lane_plan_buf too it reads the plan the gather sends back: per satellite and wanted
 * channel, the one or two measured channels to take the lane from, on any GPU. The plan's
 * lanes join the board's on those channels. Each plan is evaluated once, a sixth of the
 * channels per frame (a source on this GPU from the board as it is then), and a fast mover's
 * lane is turned along its track to each integration as the board's are. No transfer made on
 * this
 * GPU is then used: a carried channel has the plan's lane or none. Where the plan sends a lane
 * for a satellite the board holds a measured lane of on that channel, the gather has found the
 * board's at odds with the fleet's measurements beside it, and the plan's is used in its place
 * (lane_plan_replaced_total). A plan older than lane_plan_max_age_s on the data clock is not
 * used: the carried channels then have no lanes of their own satellites, and
 * lane_plan_stale_frames_total counts the frames. Under a plan, lanes posted at set_lanes are
 * not used (its delays, phase table and protected sources are). The stage never waits on
 * either buffer.
 * @buffer lane_report_buf  Optional. gnssFleetPlan.hpp report frames; any metadata pool (a
 *                          bufferSend needs an object per frame).
 * @buffer lane_plan_buf    Optional. gnssFleetPlan.hpp plan frames. Needs fleet_lanes and
 *                          lane_report_buf.
 * @conf lane_report_period_s Double. Seconds between reports (1.0), in whole frames.
 * @conf lane_plan_max_age_s  Double. The oldest plan used, from the frame it answers (3.0).
 * @conf lane_plan_node       String. This node's name in the reports. Default: the short
 *                           hostname.
 * @conf lane_plan_gpu        Int. This GPU's index in the reports.
 * @conf lane_plan_wants      Array of strings "chain:lo-hi,lo-hi,..." (freq_id ranges; a bare
 *                            id is one channel): where the plan's lanes of each chain are
 *                            wanted. The ranges are the fleet's: the stage asks for the live
 *                            channels it holds, as the frames name them.
 *
 * Lane dump. With lane_dump_buf (and lanes), the first frame of every lane_dump_period_s block
 * of sequence numbers (so every node dumps the same frames) records, per live channel, the raw
 * live block of the frame's first integration and every lane candidate build_lanes tested
 * there, in order: its owner, power, coherence, hold age, track, the Gram-Schmidt verdict and
 * the direction. The stage never waits on the dump: with no empty frame in lane_dump_buf the
 * dump is dropped and counted (lane_dump_dropped_total). A FrameWindowGate downstream picks the
 * windows written. Layout, little-endian, version 1:
 *  - header, 64 bytes: int64 seq (the gate's clock), double t_utc, int32 version, n (stations),
 *    n_ch (slots filled), max_cand, slot_bytes, lane_conj, int64 frame_bytes, int32 magic
 *    0x454e414c ("LANE");
 *  - n_ch slots of slot_bytes = 64 + 4 n (n + 1) + max_cand (160 + 8 n):
 *    - 64 bytes: int32 freq_id, n_cand (recorded), n_cand_total, n_local (the board's; the
 *      fleet lanes follow), k (the lane basis built); double mean_auto (at byte 24);
 *    - the raw block's upper triangle (i <= j, row-major), complex<float>;
 *    - max_cand records of 160 + 8 n bytes: char owner[64]; double power, coh, held_s, t_utc,
 *      los[3], los_rate[3]; int32 src (0 board, 1 fleet), xfer, verdict (1 added, 0 duplicate,
 *      -1 not tested: the budget was spent); float new_frac (energy outside the span, -1 if not
 *      tested); complex<float> v[n], the candidate as tested (stations axis, after lane_conj).
 *
 * @buffer lane_dump_buf  Optional. The dump frames, no metadata.
 * @conf lane_dump_period_s Double. Seconds between dump frames (2.0), in whole frames.
 * @conf lane_dump_max_cand Int. Candidates recorded per channel (96); lane_dump_buf's frame must
 *                          hold a slot per live channel.
 *
 * Measured lanes. With lane_meas_buf (and lane_inchannel), every transfer lane_inchannel replaced
 * is recorded as measured, before lane_protect, for beam maps: a lane whenever its direction has
 * moved lane_meas_move since its last record on the channel, or lane_meas_max_age_s has passed.
 * The records are packed into frames in arrival order; a frame is written when the next records
 * do not fit, or lane_meas_max_age_s after its first. The stage never waits: with no empty frame
 * the records are dropped and counted (lane_meas_dropped_total). Layout, little-endian, version 1:
 *  - header, 64 bytes: int32 version, n (stations), n_rec, rec_bytes, magic 0x5341454d ("MEAS"),
 *    then 44 zero bytes; then int32 stations[n], zero-padded to a multiple of 8 bytes;
 *  - n_rec records of 160 + 8 n bytes: char owner[64]; double t_utc (the integration's data
 *    time), los[3] (at t_utc), los_rate[3], z (the gate statistic; -1 without
 *    lane_inchannel_successive, or for a lane measured on lane_inchannel_memory_s's mean), mu
 *    (the anchor's noise edge); int32 freq_id, rank (the order measured on the channel, 0
 *    first; -1 where z is), n_native (lanes
 *    deflated before the transfers, 0 without lane_inchannel_native_deflate), src; float
 *    overlap (|carried^H measured|^2, both unit norm); 4 zero bytes; complex<float> v[n], the
 *    measured lane (stations axis, unit norm).
 *
 * @buffer lane_meas_buf      Optional. The measured lane records, no metadata.
 * @conf lane_meas_move       Double. Direction change between records of a lane, rad (4.4e-3).
 * @conf lane_meas_max_age_s  Double. Longest time between records of a lane, s (60).
 *
 * Basis record. With basis_buf, every frame also carries the directions each live channel was
 * projected with, so N2Accumulate can average the projector over its bins (in_proj_basis_buf).
 * The output's live block is (I - Q Q^H) V (I - Q Q^H), Q the slot's k orthonormal columns
 * given row-wise (gnss_n2proj::project's layout). The basis is rounded to complex<float>
 * before it is applied, so the record is exactly the basis used.
 * Source lanes+residual is refused: it projects twice in turn, which one basis cannot describe.
 * Layout, little-endian, version 1:
 *  - header, 64 bytes: int64 seq; int32 version, n (stations), n_integrations, n_slots (the
 *    live channels, in local channel order), k_slot (k_lanes_max with lanes, else k_max),
 *    slot_bytes, magic 0x53414250 ("PBAS"); int64 at byte 40, the frame the basis was built
 *    from (seq here; cudaGnssN2Project's copy keeps it and sets seq to the frame it applied
 *    the basis to);
 *  - int32 stations[n];
 *  - n_integrations x n_slots slots of slot_bytes = 16 + 8 k_slot n: int32 freq_id, k, two
 *    int32 unused; complex<float> q[k_slot][n] on the stations axis, the first k rows set.
 * Version 2 (noise_model) adds int32 n_pairs and int32 pairs[n_pairs][2] after the stations,
 * and to each slot the flag BASIS_FLAG_MODEL in its third int32 and, after q, the model applied:
 * float d[n], complex<float> s[n_pairs] (gnssN2ProjectMath.hpp).
 *
 * Noise model. A projection removes the noise along its lanes too, and the lanes move within an
 * N2 bin, so the bin's noise hole is the mean of P N P over its frames, which the mean projector
 * gives only to first order. With noise_model the stage keeps, per live channel, a model N of the
 * block's expectation on the stations axis: each station's auto and the product of each pair in
 * noise_model_pairs. The block is written as P (V - N) P + N, so the bin's visibilities minus the
 * bin mean of N are the mean of P (V - N) P, with no hole. N is estimated from the projected
 * blocks themselves (gnss_n2proj::model_update, time constant noise_model_tau_s) and goes into
 * the version 2 record with the basis it was applied with; N2Accumulate records its bin mean.
 * The model holds no products between dishes, so no satellite power is added back into them.
 * noise_frac (mean modelled auto over mean raw auto) and noise_xpol (mean |s_p| over
 * sqrt(d_a d_b)) per freq_id report it.
 * @conf noise_model         Bool (false). Needs source lanes and basis_buf.
 * @conf noise_model_tau_s   Double. The estimate's time constant, s (10).
 * @conf noise_model_pairs   Int list [m][2]. Station pairs whose product is modelled (the two
 *                           inputs of each dish); empty models the autos only.
 *
 * In-channel lanes. A transfer (a board entry with xfer 1) predicts a closed channel's direction
 * from another band, to ~0.85-0.9 overlap. With lane_inchannel, each live channel's transfers in
 * the basis build_lanes chose are measured again from that channel's raw block less the noise
 * model, Rs = V - N, using only its cross-hand products (gnssN2ProjectMath.hpp xhand_z,
 * xhand_update): a satellite's X and Y voltages are fully correlated, the sky's and the
 * receivers' noise nearly not. A transfer is replaced only where its own cross-hand power is
 * detected, z = |v_X^H Rs[X][Y] v_Y| / sigma > lane_inchannel_z_min, sigma the thermal rms of that
 * number from N's autos and the samples per integration, and the measurement is anchored toward
 * the carried lane at lane_inchannel_anchor noise edges, mu = 2 mean(N_aa) sqrt(n / samples). The
 * basis is then rebuilt from the lanes in their order. Native lanes (xfer 0, the fleet's
 * included) are not touched. X are the stations of the first half of the tracker element axis,
 * Y the rest. A channel whose model is seeded on this frame is left as built. The lane dump
 * records the lanes as carried, the basis record the basis applied; with gpu the basis measured
 * on a frame is applied from the next. lane_inchannel_k per freq_id counts the lanes replaced.
 * With lane_inchannel_successive (the default) the gated transfers are measured in order of z,
 * strongest first, each in the complement of the X and Y halves of the lanes measured before it
 * (gnssN2ProjectMath.hpp xhand_successive): a faint satellite's lane measured on its own pointer
 * alone is drawn to a brighter neighbour, whose power reaches it through the pointer's sidelobe
 * overlap (fixtures/lane_refine_1203 defl_test*.py: 11-63% of stepped lanes ended mostly on
 * another satellite; successive 0-15%, and B3 / E6 cleaned deeper).
 *
 * With lane_protect, set_lanes may also carry "protect": [{"name", "los": [E, N, U], "los_rate":
 * [E, N, U], "t_utc"}, ...], the tracks of bright modelled sources ([] clears them, absent keeps
 * them; a list not posted again within fleet_lane_max_age_s is not used). Each source's
 * direction on a live channel is evaluated as a fleet lane's is (gnssFleetLane.hpp
 * source_direction, with the instrumental phase table under lane_inst_phase). Where lanes were
 * replaced, they are projected off the part of each source's X and Y halves outside the basis as
 * built (gnssN2ProjectMath.hpp protect_dirs), so the new projector leaves the sources as the
 * carried one did. lane_protect_dirs per freq_id counts the directions withheld.
 * @conf lane_inchannel        Bool (false). Needs noise_model.
 * @conf lane_inchannel_z_min  Double. The detection threshold on z (8.0).
 * @conf lane_inchannel_anchor Double. The anchor, in noise edges (3.0).
 * @conf lane_inchannel_successive Bool (true). Measure the gated transfers strongest first, each
 *                             in the complement of those before it; false: each from its own
 *                             pointer alone (the first canary's step).
 * @conf lane_inchannel_native_deflate Bool (false). With lane_inchannel_successive: the lanes that
 *                             are not transfers (native, fleet) are taken out of the block and the
 *                             pointers as FULL vectors before the transfers are measured
 *                             (gnssN2ProjectMath.hpp xhand_successive_full).
 * @conf lane_inchannel_full_deflate Bool (false). With lane_inchannel_successive: each measured
 *                             transfer is taken out as a full vector (one dimension, which the
 *                             basis projects) rather than by its X and Y halves (two).
 * @conf lane_inchannel_memory_s Double. With > 0 (lane_inchannel_successive and
 *                             lane_inchannel_native_deflate), the slow transfers, those whose
 *                             direction moves less than lane_inchannel_memory_max_move over this
 *                             time, s, are measured on the exponential running mean of the
 *                             channel's blocks with this time constant, and only where z on that
 *                             mean exceeds lane_inchannel_memory_z_min; every transfer not
 *                             measured there is then measured on the integration's block as
 *                             without it, the lanes measured on the mean deflated as the natives
 *                             are (0: off). A lane measured on a bright satellite is barely moved
 *                             by a faint source (fixtures/lane_refine_1203 blind_test.py). A lane
 *                             with no direction rate counts as fast. POST {"memory_s", "z_min"}
 *                             to <unique_name>/lane_memory sets both while running; a new time
 *                             constant starts the means again.
 * @conf lane_inchannel_memory_z_min Double. The detection threshold on the mean's z (300).
 * @conf lane_inchannel_memory_max_move Double. The largest move of a slow transfer's direction
 *                             over lane_inchannel_memory_s, rad (1e-3: the MEO satellites move
 *                             ~1.5e-4 rad per s, GuoWang 1.4e-3 to 5e-3).
 * @conf lane_protect          Bool (false). Needs lane_inchannel and fleet_lanes.
 *
 * With lane_model, set_lanes may also carry "model": [{"name", "los", "los_rate", "t_utc",
 * "fids": [[lo, hi], ...], "g": [[re, im], ...]}, ...], the tracks of emitters no chain tracks
 * ([] clears them, absent keeps them; a list not posted again within fleet_lane_max_age_s is not
 * used). On each live channel in its fids, a source's lane is its direction as a protected
 * source's (source_direction, then the instrumental phase table), times the per-element response
 * g where given (n_elem entries, tracker element order; a response learned along the source's
 * track, gnssFleetLane.hpp model_direction). The lanes go after all others as transfers, so they
 * take no other lane's place and lane_inchannel measures them where detected. lane_model_k per
 * freq_id counts those in the basis. A source posted with "apply": false is measured (below) but
 * never enters the basis.
 * With lane_model_measure_every, each source is also measured on its channels: on integration 0
 * of one frame in every lane_model_measure_every, staggered by channel, its direction's
 * cross-hand statistic outside the basis' other lanes (gnssN2ProjectMath.hpp xhand_z_outside:
 * the board's, fleet's and plan's lanes as applied, not the model lanes), on the block less the
 * noise model. z^2 is ~1 on noise. get_lanes reports, per source posted, the channel
 * measurements n and the sum of z^2 since the list was taken ("model": [{"name", "n", "z2"}]):
 * the relay sums them over the fleet and decides per source whether it is projected.
 * @conf lane_model            Bool (false). Needs fleet_lanes and lane_inst_phase.
 * @conf lane_model_measure_every Int (0: off). Frames per measurement of each channel. Needs
 *                             lane_model and lane_inchannel.
 *
 * @buffer basis_buf  Optional. The basis record, one frame per input frame, no metadata.
 *
 * GPU (docs/CHORD_GPU_PROJECTION.md). With gpu, cudaGnssN2Project projects the correlation
 * frame in place on the GPU, before it is copied out, and N2Accumulate reads that frame and the
 * GPU's copy of the record it applied. This stage then reads, per frame, the live channels'
 * raw and projected blocks (in_buf: the live-block frame, gnssN2ProjectMath.hpp; num_local_freq
 * is the most live channels a comb has, the frame's header gives its count, the same on every
 * frame, and every channel is live), builds each basis from the raw block as
 * above, turned to the next frame's time, and writes it to basis_buf for the GPU, which applies
 * the newest it has from the next frame on. Neither side waits for the other: a frame the GPU
 * has no empty live-block frame for is not seen here, and a record with no empty basis_buf frame
 * is dropped (kotekan_gnss_n2project_basis_dropped_total). auto_proj_db and null_db come from
 * the GPU's projected blocks, so they describe the basis it applied; the lane gauges and the
 * lane dump describe the basis built from the frame. Needs source lanes and one integration
 * per frame; there is no output copy.
 *
 * @conf gpu  Bool. The GPU projects (false).
 */
class GnssN2Project : public kotekan::Stage {
public:
    GnssN2Project(kotekan::Config& config, const std::string& unique_name,
                  kotekan::bufferContainer& buffer_container);
    ~GnssN2Project() override = default;
    void main_thread() override;
    /// The updatable_config/bad_inputs callback: stages the update for main_thread.
    bool bad_inputs_callback(nlohmann::json& json);

private:
    using cd = std::complex<double>;

    Buffer* in_buf;
    Buffer* out_buf = nullptr;

    const int num_elements;
    const int num_local_freq;
    const int samples_per_data_set;
    const int sub_integration_ntime;
    const int n_integrations;
    std::vector<int> stations;
    const std::vector<int> live_freq_ids;
    std::vector<char> live_ch; ///< per local channel: live writes allowed (set on frame 1)
    bool live_ch_resolved = false;
    std::vector<int> freq_ids; ///< per local channel: the absolute freq_id once labelled
    const double tau_s;
    const int k_max;
    const double frac_first_min;
    const double lambda_min_rel;
    const double pr_min;
    const int solve_every;
    const double metric_period_s;
    const int num_workers;

    gnss_n2proj::Layout layout;
    std::vector<uint32_t> xtab; ///< extract_table(layout, stations)
    gnss::ProjSubspace sub;     ///< the raw live block's subspace
    gnss::ProjSubspace nul;     ///< the projected block's (for null_db)
    std::vector<int> k_cur, on;
    std::vector<double> lam0_rel, frac0, null_db, mean_auto, pr0;
    std::vector<int> q_use; ///< per channel: the solved components the gates accepted, in order
    // #190 lane directions
    const std::string source;
    const bool use_lanes;            ///< source != eigen
    const bool use_residual;         ///< the eigen path runs (eigen, or on the residual)
    std::string eigen_channels;      ///< all, live or list
    std::vector<int> eigen_freq_ids; ///< eigen_channels list: the eigen path's absolute freq_ids
    std::vector<char> eigen_ch;      ///< per local channel: the eigen path runs (set on frame 1)
    const std::string board_group;
    std::vector<int> tracker_stations;
    const int k_lanes_max;
    const double lane_max_age_s;
    /// With lane_serve_freq_ids_max (lane_serve_max >= 0), the list's channels on this GPU's
    /// comb once labelled.
    std::vector<int> lane_serve_freq_ids;
    const int lane_serve_max;
    const double lane_coh_min;
    const double lane_min_new_frac;
    const double lane_one_per_sat_coh;
    const bool lane_conj;
    const bool lane_probe;
    std::vector<int> e2a;    ///< tracker element e -> index on the stations axis, -1 if absent
    std::vector<int> lane_k; ///< per channel: lanes projected this frame
    std::vector<int> lane_sats, lane_demand,
        lane_sats_cut; ///< lane_probe, per channel: the last probe's counts, -1 before one
    std::vector<double> lane_rq_conj_db,
        lane_rq_raw_db; ///< per channel: top lane's q^H V q / mean auto
    std::vector<double> auto_raw,
        auto_proj; ///< per channel: mean live auto before / after projection
    uint64_t lane_dup = 0, lane_used = 0, inch_used = 0;
    struct LaneCand {
        double power, coh;
        bool held = false; ///< the assembler's held direction (ProjEntry::held_s > 0)
        std::vector<cd> v; ///< on the stations axis, conjugated per lane_conj
        int verdict = -1;  ///< 1 added, 0 duplicate, -1 not tested
        double new_frac = -1.0;
        double rank = 0.0;         ///< lane_rank_min_rel: the block power it explains, if ranked
        int src = 0;               ///< 0 board, 1 fleet, 2 model
        int xfer = 0, fid_src = 0; ///< the board entry's (ProjEntry)
        bool carried = false;      ///< ... and whether its publisher carried it
        // Kept only for the lane dump and the measured lanes
        double held_s = 0.0, t_utc = 0.0;
        double los[3] = {0.0, 0.0, 0.0}, los_rate[3] = {0.0, 0.0, 0.0};
        std::string owner;
    };
    /// The channel loop's phases, as kotekan_gnss_n2project_phase_ms labels them.
    enum Phase {
        PH_EXTRACT,   ///< extract: the raw block, its mean auto, the model as applied
        PH_RANK,      ///< rank: rank_step
        PH_BOARD,     ///< board: the board's entries copied out, its lock included
        PH_SELECT,    ///< select: carry, re-steer, rank keys, order, fleet lanes, lane_rq
        PH_ORTH,      ///< gram_schmidt: the candidates into the basis, lane_probe
        PH_XBLOCKS,   ///< xhand_blocks: lane_inchannel's blocks
        PH_STEP,      ///< step: the gate statistics and the measured lanes
        PH_PROTECT,   ///< protect
        PH_REORTH,    ///< reorth: the basis from the measured lanes
        PH_MODEL,     ///< model_measure: lane_model_measure_every's statistics
        PH_RECORD,    ///< record: rounding, the dump slot, the basis slot
        PH_PROJECT,   ///< project: the CPU path's projection and write-back
        PH_EIGEN,     ///< eigen: the eigen path
        PH_PROJECTED, ///< projected_block: the GPU's block, its mean auto, model_update
        PH_NULL,      ///< null: null_db's tracker
        N_PHASE
    };
    static constexpr const char* PHASE_NAME[N_PHASE] = {
        "extract",      "rank",    "board",   "select",          "gram_schmidt",
        "xhand_blocks", "step",    "protect", "reorth",          "model_measure",
        "record",       "project", "eigen",   "projected_block", "null"};
    /// One worker's scratch for the channel loop, and its counts for the frame.
    struct Scratch {
        std::vector<cd> V, W, M, q, X, Y;
        gnss_n2proj::LaneBasis lanes; ///< the channel's lane basis, rebuilt every frame
        gnss::ProjBasis probe;        ///< lane_probe: the lane basis continued past the cap
        std::vector<LaneCand> cand;
        size_t cand_n_local = 0; ///< build_lanes: the board's candidates (the fleet's follow)
        std::vector<gnss::ElemSteer::cf> lane_sh; ///< lane_resteer scratch [n_elem]
        std::vector<cd> inst_uf, inst_us;         ///< inst_u_at scratch [n_elem]
        std::vector<double> rank_y;
        std::vector<double> nd, pd;  ///< noise model: d as applied (float-rounded); scratch
        std::vector<cd> ns;          ///< noise model: s as applied
        gnss_n2proj::XhandBlocks xb; ///< lane_inchannel: the channel's Rs blocks
        gnss_n2proj::XhandLane xl;
        std::vector<cd> xv;    ///< lane_inchannel: the basis' lanes, measured where detected [k][n]
        std::vector<char> xup; ///< ... per lane: replaced
        std::vector<int> xc;   ///< ... per lane: its candidate in cand
        std::vector<int32_t> xf;        ///< lane_inchannel_successive: per lane, a transfer
        gnss_n2proj::XhandSucc xs;      ///< ... and its scratch
        gnss_n2proj::XhandSuccFull xsf; ///< ... with whole-vector deflation
        gnss_n2proj::XhandBlocks xbm;   ///< lane_inchannel_memory_s: the blocks' running mean
        std::vector<int32_t> xfs, xff;  ///< ... per lane: a slow transfer; one left
        std::vector<char> xup2;         ///< ... per lane: replaced in the second pass
        std::vector<double> xrate;      ///< ... per lane: |los_rate|, rad / s
        std::vector<cd> xw, xa; ///< lane_protect: the sources' directions; protect_dirs' result
        std::vector<double> xo; ///< orth_rows scratch
        int k_lead = 0;         ///< the basis' rows ahead of its model lanes (they come last)
        std::vector<cd> xz;     ///< xhand_z_outside scratch
        uint64_t lane_dup = 0, lane_used = 0, proj = 0, inch = 0;
        uint64_t plan_replaced = 0; ///< board lanes the plan's lane took the place of
        /// Since the last gauge update: the thread's time in each phase of the channel loop and
        /// its CPU time in the loop's channels, s; and the running phase's start.
        double ph[N_PHASE] = {};
        double cpu_s = 0.0, t_lap = 0.0;
    };
    /// Charge the time since @p w's last lap to @p phase.
    static void lap(Scratch& w, Phase phase);
    std::vector<Scratch> work; ///< per worker
    /// Read the board for local channel f, build `w.lanes` from the fresh, coherent entries in
    /// power order, then the fleet lanes that cover the channel; with @p diag also the two
    /// Rayleigh quotients of the strongest one against the raw block V. With @p dump, keep each
    /// candidate's owner and track for dump_channel. @p t_utc is the integration's data time
    /// (0 = unknown) for lane_resteer. With @p probe, also lane_probe's counts for channel f.
    /// Returns the basis size.
    int build_lanes(Scratch& w, int f, int freq_id, const cd* V, double now_s, double t_utc,
                    bool diag, bool dump = false, bool probe = false);
    /// lane_probe's counts for channel f from build_lanes' candidates; @p i_cut is the first
    /// candidate the cap left untested.
    void probe_lanes(Scratch& w, int f, size_t i_cut);

    // Lane dump
    Buffer* dump_buf = nullptr;
    const double lane_dump_period_s;
    const int lane_dump_max_cand;
    const double lane_meas_move;
    const double lane_meas_max_age_s;
    size_t dump_cand_bytes = 0, dump_slot_bytes = 0;
    int dump_slots = 0;
    /// Write channel f's slot: the raw block V and build_lanes' candidates in @p w.
    void dump_channel(uint8_t* slot, const Scratch& w, int f, const cd* V) const;

    // Measured lanes
    Buffer* meas_buf = nullptr;
    size_t meas_head_bytes = 0, meas_rec_bytes = 0;
    struct MeasLast {
        double t;
        double u[3];
    };
    /// Per local channel: each owner's last record (time, direction), and the frame's records.
    /// Only the worker on the channel touches them.
    std::vector<std::map<std::string, MeasLast>> meas_last;
    std::vector<std::vector<uint8_t>> meas_ch;
    /// Append channel f's replaced transfers among the first @p k_meas lanes of `w.xv` that are
    /// due to meas_ch[f]; @p z and @p order are the measuring step's.
    void record_measured(Scratch& w, int f, int k_meas, double t_int, const std::vector<double>& z,
                         const std::vector<int>& order);

    // Basis record
    Buffer* basis_buf = nullptr;
    int basis_k = 0;
    size_t basis_head_bytes = 0, basis_slot_bytes = 0;
    int live_slots = 0;
    std::vector<int> live_slot; ///< per local channel: its basis and dump slot, -1 if not live
    /// Write a slot: @p freq_id and the first @p k rows of @p q ([k][n]); with the noise model
    /// also its flag and @p d and @p s (nullptr: none on this channel).
    void write_basis_slot(uint8_t* slot, int freq_id, int k, const cd* q, const double* d = nullptr,
                          const cd* s = nullptr) const;

    // Fleet lanes (docs/CHORD_FLEET_LANES.md)
    const bool fleet_lanes;
    const double fleet_lane_max_age_s;
    const double fleet_lane_rebuild_s;
    const bool lane_resteer;
    /// lane_resteer turns lanes whose line of sight moves faster than this, rad/s: a GuoWang
    /// satellite ~5e-3, a GNSS satellite at most ~1.5e-4.
    static constexpr double LANE_RESTEER_RATE = 1.0e-3;
    const double lane_rank_min_rel;
    static constexpr int LANE_RANK_MODES = 3;
    /// lane_rank_min_rel, per channel: the subspace S describes ([m][n]), the next iterate
    /// ([m][n]) and S ([m][m]); rank_step's scratch
    std::vector<cd> rank_uk, rank_un, rank_s;
    std::vector<int> lane_ranked;          ///< per channel: board lanes ranked by explained power
    gnss::ElemSteer geo;                   ///< element positions and steering sign (shift() only)
    std::atomic<bool> labelled_pub{false}; ///< freq_ids and live_ch are resolved
    std::mutex fleet_mtx;                  ///< guards the pending set between REST and main_thread
    std::vector<gnss::FleetLane> fleet_pending;
    bool fleet_pending_set = false;
    std::vector<double> inst_pending; ///< per-element instrumental delay, s; empty = none
    bool inst_pending_set = false;
    std::vector<gnss::FleetLane> fleet; ///< main_thread's set
    std::vector<double> inst_delay_s;
    double fleet_t_rx = 0.0;    ///< steady seconds the set was taken
    double fleet_t_built = 0.0; ///< utc the directions were last evaluated at (0 = never)
    bool fleet_on = false;      ///< the set is fresh enough to use this frame
    std::vector<std::vector<std::vector<cd>>> fleet_v; ///< [lane][channel][stations]; empty
                                                       ///< where the lane does not cover it
    std::vector<gnss::ElemSteer::cf> fleet_sh;         ///< scratch
    std::vector<cd> fleet_tmp;                         ///< scratch [n_elem]
    std::vector<int> fleet_k;                          ///< per channel: fleet lanes in the basis
    // The fleet lane plan (docs/CHORD_FLEET_LANE_PLAN.md)
    Buffer* report_buf = nullptr;
    Buffer* plan_buf = nullptr;
    double lane_report_period_s = 1.0;
    double lane_plan_max_age_s = 3.0;
    std::string plan_node;
    int plan_gpu = 0;
    /// A chain's wanted freq_ids lo..hi, on whichever GPU holds them
    struct PlanRange {
        std::string chain;
        int lo, hi;
    };
    std::vector<PlanRange> plan_want_ranges;
    /// The pairs wanted on this GPU's live channels
    std::vector<gnss::PlanWant> plan_wants;
    std::mutex plan_mtx; ///< guards the pending plan between plan_reader and main_thread
    gnss::LanePlan plan_pending;
    bool plan_pending_set = false;
    uint64_t plan_bad_frames = 0; ///< frames that were no plan for this GPU, under plan_mtx
    uint64_t plans_taken = 0, plan_stale_frames = 0, plan_replaced = 0, reports_written = 0;
    gnss::LanePlan plan;  ///< main_thread's
    double plan_t = 0.0;  ///< the data time of the report the plan answers (0 = none)
    bool plan_on = false; ///< the plan is fresh enough to use this frame
    /// One of the plan's lanes on a channel, on the stations axis
    struct PlanVec {
        std::string chain;
        int prn;
        double power, coh;
        bool held;
        int fid_src;
        double t_utc;               ///< the instant v and los describe
        double los[3], los_rate[3]; ///< the nearer source's track, for a fast mover's turn
        std::vector<cd> v;
    };
    std::vector<std::vector<PlanVec>> plan_v; ///< [channel], strongest first
    std::map<int, int> plan_f_of_fid;         ///< live channel index by freq_id
    /// Per channel: the (chain, PRN) the plan's lanes in plan_v are of
    std::vector<std::set<std::pair<std::string, int>>> plan_has;
    /// Reads plan_buf until shutdown, leaving the newest plan in plan_pending.
    void plan_reader();
    /// The board's measured lanes and this GPU's wants, into a report frame.
    size_t write_report(uint8_t* frame, int64_t seq, double t_utc, double now_s, size_t& dropped);
    /// Takes the pending plan.
    void take_plan();
    /// Evaluates the plan's lanes at @p t_utc on the next share of the channels still due.
    void build_plan(double t_utc, double now_s);
    /// Turns a fast mover's lane (LANE_RESTEER_RATE) along its track from c.t_utc to @p t_utc.
    void turn_lane(Scratch& w, LaneCand& c, double t_utc, double f_hz);
    /// A plan's lanes are evaluated over this many frames, a share of the channels in each
    static constexpr size_t PLAN_BUILD_FRAMES = 6;
    std::vector<std::vector<int>> plan_by_ch; ///< [channel]: the plan's lanes on it
    std::vector<int> plan_chans;              ///< the live channels, in the order of their turn
    size_t plan_next = 0, plan_due = 0; ///< whose turn it is; how many the current plan still owes
    std::vector<int> held_k;            ///< per channel: held local lanes in the basis
    // The instrumental phase table (#246)
    const bool lane_inst_phase;
    const double lane_inst_phase_max_age_s;
    /// cudaGnssN2Project projects the frame; this stage builds the bases from its live blocks.
    const bool gpu;

    // Noise model
    const bool noise_model;
    const double noise_model_tau_s;
    int nm_n = -1;                   ///< pairs modelled; -1 without the model (record version 1)
    std::vector<int32_t> nm_pairs;   ///< [pair][2] positions on the stations axis, a < b
    std::vector<double> nm_d;        ///< per channel [n]: modelled autos
    std::vector<cd> nm_s;            ///< per channel [nm_n]: modelled pair products
    std::vector<char> nm_set;        ///< per channel: the model has been seeded
    gnss::InstPhaseTable inst_phase; ///< main_thread's; empty = none
    gnss::InstPhaseTable inst_phase_pending;
    bool inst_phase_pending_set = false;
    double inst_phase_t_rx = 0.0; ///< steady seconds the table was taken
    bool inst_u_stale = true;
    /// lane_inst_phase: gnss::inst_carry_phasors per freq_id, for the live channels and the
    /// relay's sources; rebuilt in main_thread when the table or the delays change
    std::map<int, std::vector<cd>> inst_u;
    /// inst_u's row for @p fid; a channel it does not hold is computed into @p scratch.
    const cd* inst_u_at(int fid, std::vector<cd>& scratch) const;
    /// inst_u's row for @p fid, added if missing. main_thread only.
    const cd* inst_u_row(int fid);

    // Bad inputs (updatable_config/bad_inputs)
    struct MaskUpdate {
        int64_t seq;            ///< the first frame it applies to
        std::vector<char> mask; ///< per station: 1 masked
        std::string update_id;
    };
    bool bi_initialised = false;       ///< the initial block has been taken
    std::mutex bi_mtx;                 ///< guards bi_pending and bi_seq
    std::deque<MaskUpdate> bi_pending; ///< updates not yet applied, by seq
    int64_t bi_seq = -1;               ///< the last frame the mask was looked up for
    std::vector<int> e2a_all;          ///< e2a with no station masked
    std::vector<char> masked;          ///< per station: masked now (main_thread's)
    std::vector<int> masked_at;        ///< the masked stations' positions
    std::vector<char> unmasked_now;    ///< per station: unmasked by this frame's update (reseeded)
    std::vector<int> others;           ///< the inputs written as outside the stations
    nlohmann::json bi_pub;             ///< the mask in force, for /get_bad_inputs (bi_mtx)
    /// Take the newest pending update due at frame @p seq and, if its mask differs, apply it.
    void take_bad_inputs(int64_t seq);
    /// Zero the masked stations' rows and columns of the block @p V.
    void zero_masked(cd* V) const;
    void take_fleet(double now_s);
    void build_fleet(double t_utc);
    void get_lanes_callback(kotekan::connectionInstance& conn);
    void get_bad_inputs_callback(kotekan::connectionInstance& conn);
    /// freq_ids from the first labelled frame's coarse frequencies @p cf, of @p n_chan channels,
    /// and the comb they make.
    void label(const std::vector<int>& cf, int n_chan);
    /// The comb of the first labelled frame and live_freq_ids on it, for GET <unique_name>/comb;
    /// a later frame with other coarse frequencies is FATAL.
    std::mutex comb_mtx;
    gnss::CombWatch comb_watch;
    gnss::ChainComb comb_live;
    /// gpu: the live slots per frame, from the first frame (0 before it)
    int n_slots = 0;
    void set_lanes_callback(kotekan::connectionInstance& conn, nlohmann::json& request);

    // In-channel lanes
    const bool lane_inchannel;
    const double lane_inchannel_z_min;
    const double lane_inchannel_anchor;
    const bool lane_inchannel_successive;
    const bool lane_inchannel_native_deflate;
    const bool lane_inchannel_full_deflate;
    std::atomic<double> lane_memory_s{0.0};           ///< lane_inchannel_memory_s (0: off)
    std::atomic<double> lane_memory_z_min{0.0};       ///< lane_inchannel_memory_z_min
    double lane_memory_max_move = 1e-3;               ///< lane_inchannel_memory_max_move
    std::atomic<uint64_t> lane_memory_gen{0};         ///< bumped by a new time constant
    std::vector<gnss_n2proj::XhandBlocks> mem_blocks; ///< per channel: the running mean
    std::vector<uint64_t> mem_gen;                    ///< per channel: lane_memory_gen of its mean
    std::vector<uint64_t> mem_frame;                  ///< per channel: the frame its mean last took
    void lane_memory_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    /// lane_inchannel_memory_s runs on xhand_successive_full with the natives deflated, so the
    /// second pass takes out the lanes the first measured.
    bool memory_ok() const {
        return lane_inchannel_successive && lane_inchannel_native_deflate;
    }
    const bool lane_protect;
    std::vector<int> pol_x, pol_y; ///< the X and Y stations, positions on the stations axis
    std::vector<int> inch_k;       ///< per channel: lanes measured in the channel this frame
    std::vector<int> prot_k;       ///< per channel: protected directions withheld this frame
    std::vector<gnss::FleetLane> protect_src;     ///< the protected sources' tracks (main_thread's)
    std::vector<gnss::FleetLane> protect_pending; ///< set_lanes' list, under fleet_mtx
    bool protect_pending_set = false;
    double protect_t_rx = 0.0; ///< steady seconds the list was taken
    bool protect_on = false;   ///< lane_protect and the list is fresh this frame
    std::vector<std::vector<std::vector<cd>>> protect_v; ///< [source][channel][stations]; empty
                                                         ///< where not evaluated
    const bool lane_model;
    std::vector<int> model_k;                   ///< per channel: model lanes in the basis
    std::vector<gnss::FleetLane> model_src;     ///< the modelled emitters' tracks (main_thread's)
    std::vector<gnss::FleetLane> model_pending; ///< set_lanes' list, under fleet_mtx
    bool model_pending_set = false;
    double model_t_rx = 0.0; ///< steady seconds the list was taken
    bool model_on = false;   ///< lane_model and the list is fresh this frame
    std::vector<std::vector<std::vector<cd>>> model_v; ///< [source][channel][stations]; empty
                                                       ///< where not evaluated
    const int lane_model_measure_every;
    std::vector<double> model_z2_ch; ///< [channel][source]: sum of z^2 this frame (its worker's)
    std::vector<int> model_n_ch;     ///< ... and the measurements
    std::mutex model_stat_mtx;       ///< guards the totals between main_thread and get_lanes
    std::vector<std::string> model_stat_name; ///< per source of the list taken: its name
    std::vector<double> model_stat_z2;        ///< ... sum of z^2 since it was taken
    std::vector<int64_t> model_stat_n;        ///< ... and the measurements
    /// lane_model_measure_every: measure each model source on channel @p f, the block @p V less
    /// the noise model as applied (w.nd, w.ns), outside the first w.k_lead rows of w.lanes.
    void measure_models(Scratch& w, int f, const cd* V);
    /// lane_inchannel: measure the transfers in the basis build_lanes left in @p w for channel
    /// @p f from the block @p V less the noise model as applied (w.nd, w.ns), and rebuild it.
    /// @p dt_int is the integration's length, s, @p frame the frame's count and @p t_int the
    /// integration's data time (0 = unknown) for lane_meas_buf.
    void inchannel_lanes(Scratch& w, int f, const cd* V, double dt_int, uint64_t frame,
                         double t_int);
};

#endif
