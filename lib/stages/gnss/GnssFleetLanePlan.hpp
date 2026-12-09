/**
 * @file
 * @brief Stage that turns the GPUs' lane reports into each GPU's lane plan.
 *  - GnssFleetLanePlan : public kotekan::Stage
 */
#ifndef GNSS_FLEET_LANE_PLAN_HPP
#define GNSS_FLEET_LANE_PLAN_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "gnssElemSteer.hpp"   // for ElemSteer
#include "gnssFleetPlan.hpp"   // for PlanReport, fleet_plan::Params

#include <map>
#include <string>
#include <utility>
#include <vector>

/**
 * @class GnssFleetLanePlan
 * @brief The fleet's choice of lane sources (docs/CHORD_FLEET_LANE_PLAN.md).
 *
 * Every GPU's GnssN2Project reports the lanes its chains measured and the carried channels it
 * needs lanes on (gnssFleetPlan.hpp report frames, all GPUs into @c in_buf). This stage keeps
 * each GPU's newest report. A report is answered at once with that GPU's plan, built from every
 * GPU's newest report no older than @c source_max_age_s: per satellite and wanted channel, the
 * nearest measured channel below and above within @c reach_mhz, on any GPU, leaving out a lane
 * that matches no neighbouring channel's (gnss::fleet_plan::choose). The plan goes to the
 * buffer configured for that GPU; a GPU with no buffer here gets none.
 *
 * The stage never waits on an output: a plan with no empty frame is dropped and counted.
 *
 * @par Buffers
 * @buffer in_buf   Report frames from every GPU.
 *         @buffer_format gnssFleetPlan.hpp report
 *         @buffer_metadata none
 * @buffer plan_bufs One per GPU served, in the order of @c plan_gpus.
 *         @buffer_format gnssFleetPlan.hpp plan
 *         @buffer_metadata any (an object per frame, for a bufferSend)
 *
 * @conf plan_bufs          Array of buffer names.
 * @conf plan_gpus          Array of strings "node/gpu" ("cx43/0"), one per plan_bufs entry.
 * @conf elem_positions_enu Array of 3 n doubles: the tracker elements' positions, metres ENU,
 *                          as the nodes' assemblers have them.
 * @conf elem_steer_sign    Double. The geometric phase's sign (1.0), as the nodes'.
 * @conf coh_min            Double. A source's coherence, at least (0.08).
 * @conf neighbour_min      Double. Overlap^2 with a neighbouring channel's lane, at least (0.5).
 * @conf neighbour_mhz      Double. How far a neighbour may be (4.0).
 * @conf reach_mhz          Double. How far a source may be from its target (12.0).
 * @conf source_max_age_s   Double. A report older than this, on the data clock, gives no source
 *                          (3.0).
 * @conf chain_reach_mhz    Array of strings "chain:MHz": a chain's own reach, where it is not
 *                          @c reach_mhz ("gps_l1ca:400": L1 C/A's lanes carried to L2).
 * @conf chain_gives_way    Array of strings "chain:chain,chain": the first chain gets no lane
 *                          for a PRN on a channel where one of the others has that PRN's lane
 *                          ("gps_l1ca:gps_l2c"). The PRNs of both name the same satellites.
 * @conf chain_siblings     Array of strings "chain:chain,chain": the other chains' measured
 *                          lanes of a PRN are sources of the first chain's lane too
 *                          ("gal_e5b:gal_e5a": a channel between the E5a and E5b lobes gets a
 *                          source on each side). The PRNs of all name the same satellites.
 * @conf carry_loss_per_mhz Double. The share of its satellite a lane is taken to lose per MHz
 *                          it is carried, in the choice between sources (0.02).
 * @conf chain_prn_only     Array of strings "chain:freq_id-freq_id:prn+prn": on the chain's
 *                          wanted channels in that range only those PRNs get a lane
 *                          ("gal_e5b:6392-6681:14+18").
 * @conf max_remote         Int. Sources from other GPUs a plan may carry; the frame must hold
 *                          them (default: what the frame holds beside @c max_lanes).
 * @conf max_lanes          Int. Lanes a plan may hold (4096).
 *
 * @par Metrics
 * @metric kotekan_gnss_fleet_lane_plan_reports_total  Reports taken, by GPU.
 * @metric kotekan_gnss_fleet_lane_plan_bad_frames_total  Frames that were no report.
 * @metric kotekan_gnss_fleet_lane_plan_plans_total  Plans sent, by GPU.
 * @metric kotekan_gnss_fleet_lane_plan_dropped_total  Plans with no empty frame, by GPU.
 * @metric kotekan_gnss_fleet_lane_plan_lanes  Lanes in the last plan, by GPU.
 * @metric kotekan_gnss_fleet_lane_plan_lanes_cut  Lanes of the last plan that did not fit.
 * @metric kotekan_gnss_fleet_lane_plan_candidates  Measured lanes the last plan chose from.
 * @metric kotekan_gnss_fleet_lane_plan_rejected  ... that matched no neighbouring channel.
 * @metric kotekan_gnss_fleet_lane_plan_unfilled  Wanted (satellite, channel) pairs of the last
 *         plan with no source within reach, by GPU.
 */
class GnssFleetLanePlan : public kotekan::Stage {
public:
    GnssFleetLanePlan(kotekan::Config& config, const std::string& unique_name,
                      kotekan::bufferContainer& buffer_container);
    ~GnssFleetLanePlan() override = default;
    void main_thread() override;

private:
    Buffer* in_buf;
    std::vector<Buffer*> plan_bufs;
    std::vector<std::string> plan_gpus; ///< "node/gpu", as plan_bufs
    gnss::ElemSteer geo;
    gnss::fleet_plan::Params par;
    size_t max_lanes, max_remote;
    std::vector<gnss::PlanReport> reports;   ///< every GPU's newest
    std::map<std::string, size_t> report_of; ///< its place in reports, by "node/gpu"
};

#endif // GNSS_FLEET_LANE_PLAN_HPP
