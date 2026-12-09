#include "GnssFleetLanePlan.hpp"

#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "kotekanLogging.hpp"    // for INFO, FATAL_ERROR
#include "prometheusMetrics.hpp" // for Metrics

#include <algorithm>
#include <cstring>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;
namespace fp = gnss::fleet_plan;

REGISTER_KOTEKAN_STAGE(GnssFleetLanePlan);

GnssFleetLanePlan::GnssFleetLanePlan(Config& config, const std::string& unique_name,
                                     bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssFleetLanePlan::main_thread, this)) {
    in_buf = get_buffer("in_buf");
    in_buf->register_consumer(unique_name);
    plan_gpus = config.get<std::vector<std::string>>(unique_name, "plan_gpus");
    const std::vector<std::string> names =
        config.get<std::vector<std::string>>(unique_name, "plan_bufs");
    if (names.size() != plan_gpus.size())
        FATAL_ERROR("GnssFleetLanePlan: {:d} plan_bufs for {:d} plan_gpus", (int)names.size(),
                    (int)plan_gpus.size());
    for (const std::string& name : names) {
        Buffer* b = buffer_container.get_buffer(name);
        b->register_producer(unique_name);
        plan_bufs.push_back(b);
    }
    std::vector<double> pos = config.get<std::vector<double>>(unique_name, "elem_positions_enu");
    if (pos.empty() || pos.size() % 3 != 0)
        FATAL_ERROR("GnssFleetLanePlan: elem_positions_enu holds {:d} numbers, not 3 per element",
                    (int)pos.size());
    const int n_elem = (int)(pos.size() / 3);
    geo = gnss::ElemSteer(std::move(pos), std::vector<double>(), 0,
                          config.get_default<double>(unique_name, "elem_steer_sign", 1.0), 0.0);
    par.coh_min = config.get_default<double>(unique_name, "coh_min", par.coh_min);
    par.neighbour_min = config.get_default<double>(unique_name, "neighbour_min", par.neighbour_min);
    par.neighbour_mhz = config.get_default<double>(unique_name, "neighbour_mhz", par.neighbour_mhz);
    par.reach_mhz = config.get_default<double>(unique_name, "reach_mhz", par.reach_mhz);
    par.source_max_age_s = config.get_default<double>(unique_name, "source_max_age_s", 3.0);
    for (const std::string& e :
         config.get_default<std::vector<std::string>>(unique_name, "chain_reach_mhz", {})) {
        const size_t colon = e.find(':');
        if (colon == std::string::npos || colon == 0)
            FATAL_ERROR("GnssFleetLanePlan: chain_reach_mhz '{:s}' is not chain:MHz", e);
        par.chain_reach_mhz[e.substr(0, colon)] = std::stod(e.substr(colon + 1));
    }
    for (const std::string& e :
         config.get_default<std::vector<std::string>>(unique_name, "chain_gives_way", {})) {
        const size_t colon = e.find(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 == e.size())
            FATAL_ERROR("GnssFleetLanePlan: chain_gives_way '{:s}' is not chain:chain,chain", e);
        std::vector<std::string>& to = par.gives_way[e.substr(0, colon)];
        for (size_t at = colon + 1; at <= e.size();) {
            const size_t comma = std::min(e.find(',', at), e.size());
            to.push_back(e.substr(at, comma - at));
            at = comma + 1;
        }
    }
    for (const std::string& e :
         config.get_default<std::vector<std::string>>(unique_name, "chain_siblings", {})) {
        const size_t colon = e.find(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 == e.size())
            FATAL_ERROR("GnssFleetLanePlan: chain_siblings '{:s}' is not chain:chain,chain", e);
        std::vector<std::string>& to = par.siblings[e.substr(0, colon)];
        for (size_t at = colon + 1; at <= e.size();) {
            const size_t comma = std::min(e.find(',', at), e.size());
            to.push_back(e.substr(at, comma - at));
            at = comma + 1;
        }
    }
    par.carry_loss_per_mhz =
        config.get_default<double>(unique_name, "carry_loss_per_mhz", par.carry_loss_per_mhz);
    for (const std::string& e :
         config.get_default<std::vector<std::string>>(unique_name, "chain_prn_only", {})) {
        fp::Params::PrnOnly p;
        const size_t c1 = e.find(':'), c2 = e.find(':', c1 + 1), dash = e.find('-', c1 + 1);
        if (c1 == std::string::npos || c2 == std::string::npos || dash == std::string::npos
            || dash > c2 || c2 + 1 == e.size())
            FATAL_ERROR("GnssFleetLanePlan: chain_prn_only '{:s}' is not "
                        "chain:freq_id-freq_id:prn+prn",
                        e);
        p.chain = e.substr(0, c1);
        p.lo = std::stoi(e.substr(c1 + 1, dash - c1 - 1));
        p.hi = std::stoi(e.substr(dash + 1, c2 - dash - 1));
        for (size_t at = c2 + 1; at <= e.size();) {
            const size_t plus = std::min(e.find('+', at), e.size());
            p.prns.insert(std::stoi(e.substr(at, plus - at)));
            at = plus + 1;
        }
        par.prn_only.push_back(p);
    }
    max_lanes = (size_t)config.get_default<int>(unique_name, "max_lanes", 4096);
    size_t frame = plan_bufs.empty() ? 0 : (size_t)plan_bufs[0]->frame_size;
    for (const Buffer* b : plan_bufs)
        frame = std::min(frame, (size_t)b->frame_size);
    if (!plan_bufs.empty() && frame < fp::plan_bytes(n_elem, max_lanes, 1))
        FATAL_ERROR("GnssFleetLanePlan: a plan frame of {:d} bytes does not hold {:d} lanes and "
                    "a source of {:d} elements",
                    (int)frame, (int)max_lanes, n_elem);
    const size_t room = plan_bufs.empty() ? 0
                                          : (frame - fp::plan_bytes(n_elem, max_lanes, 0))
                                                / fp::entry_bytes(n_elem);
    max_remote = (size_t)config.get_default<int>(unique_name, "max_remote", (int)room);
    if (max_remote > room)
        FATAL_ERROR("GnssFleetLanePlan: max_remote {:d}, but a plan frame holds {:d} sources "
                    "beside {:d} lanes",
                    (int)max_remote, (int)room, (int)max_lanes);
    INFO("GnssFleetLanePlan: plans for {:d} GPUs from {:s}: {:d} elements, sources within "
         "{:.1f} MHz, coherence >= {:.2f}, neighbours within {:.1f} MHz at overlap^2 >= {:.2f}, "
         "reports up to {:.1f} s old; up to {:d} lanes and {:d} remote sources per plan",
         (int)plan_bufs.size(), in_buf->buffer_name, n_elem, par.reach_mhz, par.coh_min,
         par.neighbour_mhz, par.neighbour_min, par.source_max_age_s, (int)max_lanes,
         (int)max_remote);
}

void GnssFleetLanePlan::main_thread() {
    auto& m = Metrics::instance();
    auto& c_reports =
        m.add_counter("kotekan_gnss_fleet_lane_plan_reports_total", unique_name, {"gpu"});
    auto& c_bad = m.add_counter("kotekan_gnss_fleet_lane_plan_bad_frames_total", unique_name);
    auto& c_plans = m.add_counter("kotekan_gnss_fleet_lane_plan_plans_total", unique_name, {"gpu"});
    auto& c_drop =
        m.add_counter("kotekan_gnss_fleet_lane_plan_dropped_total", unique_name, {"gpu"});
    auto& g_lanes = m.add_gauge("kotekan_gnss_fleet_lane_plan_lanes", unique_name, {"gpu"});
    auto& g_cut = m.add_gauge("kotekan_gnss_fleet_lane_plan_lanes_cut", unique_name, {"gpu"});
    auto& g_cand = m.add_gauge("kotekan_gnss_fleet_lane_plan_candidates", unique_name);
    auto& g_rej = m.add_gauge("kotekan_gnss_fleet_lane_plan_rejected", unique_name);
    auto& g_unfilled = m.add_gauge("kotekan_gnss_fleet_lane_plan_unfilled", unique_name, {"gpu"});
    c_bad.inc(0);
    std::vector<int> out_id(plan_bufs.size(), 0);
    std::vector<gnss::ElemSteer::cf> sh;
    int in_id = 0;
    uint64_t n_reports = 0, n_plans = 0;
    while (!stop_thread) {
        const uint8_t* frame = in_buf->wait_for_full_frame(unique_name, in_id);
        if (frame == nullptr)
            break;
        gnss::PlanReport r;
        const bool ok =
            fp::unpack_report(frame, (size_t)in_buf->frame_size, r) && r.n_elem == geo.n_elem();
        in_buf->mark_frame_empty(unique_name, in_id);
        in_id = (in_id + 1) % in_buf->num_frames;
        if (!ok) {
            c_bad.inc();
            continue;
        }
        for (gnss::PlanEntry& e : r.entries)
            fp::desteer(e, geo, sh);
        const std::string who = r.node + "/" + std::to_string(r.gpu);
        c_reports.labels({who}).inc();
        ++n_reports;
        const double now = r.t_utc; // the data clock: the reports' own time
        const auto at = report_of.emplace(who, reports.size());
        if (at.second)
            reports.emplace_back();
        const gnss::PlanReport& mine = reports[at.first->second] = std::move(r);
        const size_t g =
            (size_t)(std::find(plan_gpus.begin(), plan_gpus.end(), who) - plan_gpus.begin());
        if (g == plan_gpus.size())
            continue; // a source only
        fp::Stats st;
        const gnss::LanePlan pl = fp::choose(reports, mine, geo, par, now, &st);
        g_cand.set((double)st.candidates);
        g_rej.set((double)st.rejected);
        g_unfilled.labels({who}).set((double)st.unfilled);
        Buffer* out = plan_bufs[g];
        if (!out->is_frame_empty(out_id[g])) {
            c_drop.labels({who}).inc();
            continue;
        }
        uint8_t* of = out->wait_for_empty_frame(unique_name, out_id[g]);
        if (of == nullptr)
            break;
        size_t cut = 0;
        const size_t used =
            fp::pack_plan(pl, of, (size_t)out->frame_size, max_lanes, max_remote, cut);
        std::memset(of + used, 0, (size_t)out->frame_size - used);
        out->allocate_new_metadata_object(out_id[g]);
        out->mark_frame_full(unique_name, out_id[g]);
        out_id[g] = (out_id[g] + 1) % out->num_frames;
        c_plans.labels({who}).inc();
        ++n_plans;
        g_lanes.labels({who}).set((double)(pl.lanes.size() - cut));
        g_cut.labels({who}).set((double)cut);
    }
    INFO("GnssFleetLanePlan: {:d} reports from {:d} GPUs, {:d} plans sent", (int)n_reports,
         (int)reports.size(), (int)n_plans);
}
