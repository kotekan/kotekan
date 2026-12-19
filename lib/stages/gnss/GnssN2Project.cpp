#include "GnssN2Project.hpp"

#include "N2Util.hpp"            // for frameID
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "SystemInterface.hpp"   // for get_short_hostname
#include "Telescope.hpp"         // for Telescope
#include "chordMetadata.hpp"     // for chordMetadata
#include "configUpdater.hpp"     // for configUpdater
#include "gnssLaneSat.hpp"       // for lane_sat, one_lane_per_sat
#include "kotekanLogging.hpp"    // for INFO, WARN, ERROR, FATAL_ERROR
#include "prometheusMetrics.hpp" // for Metrics

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime> // for clock_gettime, timespec
#include <map>
#include <memory>
#include <set>
#include <thread>
#include <tuple>
#ifdef WITH_OMP
#include <omp.h>
#endif

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;
using N2::frameID;

REGISTER_KOTEKAN_STAGE(GnssN2Project);

namespace {
// The satellite of a lane owner "[<node>/]/gnss<g>_<sys>_<signal>_n2assemble/lane/<prn>":
// "<sys>/<prn>", since the chains of one constellation share PRNs. Any other owner is its own.
std::string lane_sat(const std::string& owner) {
    const size_t l = owner.rfind("/lane/");
    if (l == std::string::npos || l == 0)
        return owner;
    const size_t s = owner.rfind('/', l - 1);
    const size_t a = owner.find('_', s == std::string::npos ? 0 : s);
    const size_t b = a == std::string::npos ? a : owner.find('_', a + 1);
    if (b == std::string::npos || b > l)
        return owner;
    return owner.substr(a + 1, b - a - 1) + owner.substr(l + 5);
}

double steady_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// The calling thread's CPU time, s.
double thread_cpu_s() {
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
} // namespace

void GnssN2Project::lap(Scratch& w, Phase phase) {
    const double t = steady_s();
    w.ph[phase] += t - w.t_lap;
    w.t_lap = t;
}

GnssN2Project::GnssN2Project(Config& config, const std::string& unique_name,
                             bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssN2Project::main_thread, this)),
    num_elements(config.get<int>(unique_name, "num_elements")),
    num_local_freq(config.get<int>(unique_name, "num_local_freq")),
    samples_per_data_set(config.get<int>(unique_name, "samples_per_data_set")),
    sub_integration_ntime(config.get<int>(unique_name, "sub_integration_ntime")),
    n_integrations(samples_per_data_set / sub_integration_ntime),
    stations(config.get<std::vector<int>>(unique_name, "stations")),
    live_freq_ids(config.get<std::vector<int>>(unique_name, "live_freq_ids")),
    tau_s(config.get_default<double>(unique_name, "tau_s", 0.5)),
    k_max(config.get_default<int>(unique_name, "k_max", 3)),
    frac_first_min(config.get_default<double>(unique_name, "frac_first_min", 0.4)),
    lambda_min_rel(config.get_default<double>(unique_name, "lambda_min_rel", 3.0)),
    pr_min(config.get_default<double>(unique_name, "pr_min", 6.0)),
    solve_every(std::max(1, config.get_default<int>(unique_name, "solve_every", 4))),
    metric_period_s(config.get_default<double>(unique_name, "metric_period_s", 1.0)),
    num_workers(std::max(1, config.get_default<int>(unique_name, "num_workers", 1))),
    source(config.get_default<std::string>(unique_name, "source", "eigen")),
    use_lanes(source != "eigen"), use_residual(source != "lanes"),
    board_group(config.get_default<std::string>(unique_name, "board_group", "")),
    tracker_stations(config.get_default<std::vector<int>>(unique_name, "tracker_stations", {})),
    k_lanes_max(config.get_default<int>(unique_name, "k_lanes_max", 8)),
    lane_max_age_s(config.get_default<double>(unique_name, "lane_max_age_s", 1.0)),
    lane_serve_freq_ids(
        config.get_default<std::vector<int>>(unique_name, "lane_serve_freq_ids", {})),
    lane_serve_max(config.get_default<int>(unique_name, "lane_serve_freq_ids_max", -1)),
    lane_coh_min(config.get_default<double>(unique_name, "lane_coh_min", 0.08)),
    lane_min_new_frac(config.get_default<double>(unique_name, "lane_min_new_frac", 0.1)),
    lane_one_per_sat_coh(config.get_default<double>(unique_name, "lane_one_per_sat_coh", 0.0)),
    lane_conj(config.get_default<bool>(unique_name, "lane_conj", true)),
    lane_probe(config.get_default<bool>(unique_name, "lane_probe", false)),
    lane_dump_period_s(config.get_default<double>(unique_name, "lane_dump_period_s", 2.0)),
    lane_dump_max_cand(config.get_default<int>(unique_name, "lane_dump_max_cand", 96)),
    lane_meas_move(config.get_default<double>(unique_name, "lane_meas_move", 4.4e-3)),
    lane_meas_max_age_s(config.get_default<double>(unique_name, "lane_meas_max_age_s", 60.0)),
    fleet_lanes(config.get_default<bool>(unique_name, "fleet_lanes", false)),
    fleet_lane_max_age_s(config.get_default<double>(unique_name, "fleet_lane_max_age_s", 10.0)),
    fleet_lane_rebuild_s(config.get_default<double>(unique_name, "fleet_lane_rebuild_s", 0.25)),
    lane_resteer(config.get_default<bool>(unique_name, "lane_resteer", false)),
    lane_rank_min_rel(config.get_default<double>(unique_name, "lane_rank_min_rel", 0.0)),
    lane_inst_phase(config.get_default<bool>(unique_name, "lane_inst_phase", false)),
    lane_inst_phase_max_age_s(
        config.get_default<double>(unique_name, "lane_inst_phase_max_age_s", 900.0)),
    gpu(config.get_default<bool>(unique_name, "gpu", false)),
    noise_model(config.get_default<bool>(unique_name, "noise_model", false)),
    noise_model_tau_s(config.get_default<double>(unique_name, "noise_model_tau_s", 10.0)),
    lane_inchannel(config.get_default<bool>(unique_name, "lane_inchannel", false)),
    lane_inchannel_z_min(config.get_default<double>(unique_name, "lane_inchannel_z_min", 8.0)),
    lane_inchannel_anchor(config.get_default<double>(unique_name, "lane_inchannel_anchor", 3.0)),
    lane_inchannel_successive(
        config.get_default<bool>(unique_name, "lane_inchannel_successive", true)),
    lane_inchannel_native_deflate(
        config.get_default<bool>(unique_name, "lane_inchannel_native_deflate", false)),
    lane_inchannel_full_deflate(
        config.get_default<bool>(unique_name, "lane_inchannel_full_deflate", false)),
    lane_protect(config.get_default<bool>(unique_name, "lane_protect", false)),
    lane_model(config.get_default<bool>(unique_name, "lane_model", false)),
    lane_model_measure_every(config.get_default<int>(unique_name, "lane_model_measure_every", 0)) {
    if (source != "eigen" && source != "lanes" && source != "lanes+residual")
        FATAL_ERROR("GnssN2Project: source '{:s}' must be eigen, lanes or lanes+residual", source);
    eigen_channels = config.get_default<std::string>(unique_name, "eigen_channels", "all");
    if (eigen_channels != "all" && eigen_channels != "live" && eigen_channels != "list")
        FATAL_ERROR("GnssN2Project: eigen_channels '{:s}' must be all, live or list",
                    eigen_channels);
    eigen_freq_ids = config.get_default<std::vector<int>>(unique_name, "eigen_freq_ids", {});
    if (eigen_channels == "list" && eigen_freq_ids.empty())
        FATAL_ERROR("GnssN2Project: eigen_channels list needs eigen_freq_ids");

    // The stage always writes the projected copy; mode is read only to refuse another value.
    const std::string mode = config.get_default<std::string>(unique_name, "mode", "live");
    if (mode != "live")
        FATAL_ERROR("GnssN2Project: mode '{:s}' is not supported; it must be 'live'", mode);
    // archive_period_s has no effect; it is read only so a generated config that still carries
    // it does not report it unused.
    config.get_default<double>(unique_name, "archive_period_s", 10.0);
    if (live_freq_ids.empty())
        FATAL_ERROR("GnssN2Project: live_freq_ids is empty; it must list the freq_ids to write");
    if (num_elements % 16 != 0 || n_integrations < 1)
        FATAL_ERROR("num_elements {:d} must be a multiple of 16 and samples_per_data_set / "
                    "sub_integration_ntime ({:d}) >= 1",
                    num_elements, n_integrations);
    layout.n_elem = num_elements;
    std::sort(stations.begin(), stations.end());
    stations.erase(std::unique(stations.begin(), stations.end()), stations.end());
    for (const int s : stations)
        if (s < 0 || s >= num_elements)
            FATAL_ERROR("stations: {:d} is outside [0, {:d})", s, num_elements);
    if (k_max < 1 || k_max > (int)stations.size())
        FATAL_ERROR("k_max {:d} must be in [1, {:d}]", k_max, (int)stations.size());

    in_buf = get_buffer("in_buf");
    in_buf->register_consumer(unique_name);
    if (gpu) {
        // cudaGnssN2Project projects the frame in place and hands this stage the live blocks.
        if (config.exists(unique_name, "out_buf"))
            FATAL_ERROR("GnssN2Project: with gpu the GPU projects the frame in place; out_buf "
                        "is not used");
        if (source != "lanes" || n_integrations != 1 || !config.exists(unique_name, "basis_buf"))
            FATAL_ERROR("GnssN2Project: gpu needs source lanes ({:s}), one integration per "
                        "frame ({:d}) and basis_buf",
                        source, n_integrations);
        const size_t need = gnss_n2proj::live_head_bytes(num_local_freq)
                            + 2 * layout.per_freq() * num_local_freq * sizeof(int32_t);
        if ((size_t)in_buf->frame_size < need)
            FATAL_ERROR("GnssN2Project: {:s} frames hold {:d} bytes; the live blocks of {:d} "
                        "channels need {:d}",
                        in_buf->buffer_name, (int)in_buf->frame_size, num_local_freq, (int)need);
    } else {
        out_buf = get_buffer("out_buf");
        out_buf->register_producer(unique_name);
        const auto desc = kotekan::GenericNDArray::describe(
            kotekan::int32, "n2k_correlation",
            {n_integrations, num_local_freq, layout.num_blocks(), layout.bs, layout.bs, 2},
            {"Tc", "F", "DPhi", "DPlo1", "DPlo2", "C"}, {sub_integration_ntime, 1, 16, 1, 1, 1});
        in_buf->require_frame_desc(desc);
        out_buf->require_frame_desc(desc);
    }

    const int n = (int)stations.size();
    sub = gnss::ProjSubspace(n, num_local_freq, tau_s, k_max);
    // The projected block's tracker keeps all k_max components (no rank gates) and null_db
    // takes its first spread one: a lone pair the PR gate skipped survives the projection and
    // would otherwise floor the metric.
    nul = gnss::ProjSubspace(n, num_local_freq, tau_s, k_max);
    nul.rel_min = 0.0;
    nul.frac_next_min = 0.0;
    live_ch.assign(num_local_freq, 0);
    eigen_ch.assign(num_local_freq, 1);
    k_cur.assign(num_local_freq, 0);
    on.assign(num_local_freq, 0);
    lam0_rel.assign(num_local_freq, 0.0);
    frac0.assign(num_local_freq, 0.0);
    null_db.assign(num_local_freq, 0.0);
    mean_auto.assign(num_local_freq, 0.0);
    pr0.assign(num_local_freq, 0.0);
    q_use.assign((size_t)num_local_freq * k_max, -1);
    lane_k.assign(num_local_freq, 0);
    lane_sats.assign(num_local_freq, -1);
    lane_demand.assign(num_local_freq, -1);
    lane_sats_cut.assign(num_local_freq, -1);
    lane_rq_conj_db.assign(num_local_freq, 0.0);
    lane_rq_raw_db.assign(num_local_freq, 0.0);
    auto_raw.assign(num_local_freq, 0.0);
    auto_proj.assign(num_local_freq, 0.0);
    if (use_lanes) {
        if (board_group.empty() || tracker_stations.empty())
            FATAL_ERROR("GnssN2Project: source {:s} needs board_group and tracker_stations",
                        source);
        if (k_lanes_max < 1 || k_lanes_max > n)
            FATAL_ERROR("k_lanes_max {:d} must be in [1, {:d}]", k_lanes_max, n);
        e2a.assign(tracker_stations.size(), -1);
        int n_mapped = 0;
        for (size_t e = 0; e < tracker_stations.size(); ++e) {
            const int st = tracker_stations[e];
            if (st < 0 || st >= num_elements)
                FATAL_ERROR("tracker_stations: {:d} is outside [0, {:d})", st, num_elements);
            const auto it = std::lower_bound(stations.begin(), stations.end(), st);
            if (it != stations.end() && *it == st) {
                e2a[e] = (int)(it - stations.begin());
                ++n_mapped;
            }
        }
        if (n_mapped < n)
            WARN("GnssN2Project: {:d} of the {:d} stations have no tracker element: a lane "
                 "direction is zero there and the projection cannot null those inputs",
                 n - n_mapped, n);
        if (n_mapped < (int)tracker_stations.size())
            WARN("GnssN2Project: {:d} of the {:d} tracker elements are outside the stations block "
                 "and are dropped from every lane direction",
                 (int)tracker_stations.size() - n_mapped, (int)tracker_stations.size());
        INFO("GnssN2Project: source {:s}, board {:s}, {:d} tracker elements mapped onto {:d} "
             "stations, up to {:d} lanes per channel, max age {:.1f} s, coherence >= {:.2f}, "
             "conj {:d}",
             source, board_group, n_mapped, n, k_lanes_max, lane_max_age_s, lane_coh_min,
             (int)lane_conj);
    }
    if (use_lanes) {
        fleet_k.assign(num_local_freq, 0);
        held_k.assign(num_local_freq, 0);
        using namespace std::placeholders;
        kotekan::restServer::instance().register_get_callback(
            unique_name + "/get_lanes", std::bind(&GnssN2Project::get_lanes_callback, this, _1));
    }
    if (fleet_lanes && !use_lanes)
        FATAL_ERROR("GnssN2Project: fleet_lanes needs source lanes or lanes+residual");
    if (lane_resteer && !use_lanes)
        FATAL_ERROR("GnssN2Project: lane_resteer needs source lanes or lanes+residual");
    double sign = 1.0;
    if (fleet_lanes || lane_resteer) {
        std::vector<double> pos =
            config.get<std::vector<double>>(unique_name, "elem_positions_enu");
        if (pos.size() != 3 * tracker_stations.size())
            FATAL_ERROR("elem_positions_enu: {:d} positions for {:d} tracker elements",
                        (int)(pos.size() / 3), (int)tracker_stations.size());
        sign = config.get_default<double>(unique_name, "elem_steer_sign", 1.0);
        geo = gnss::ElemSteer(std::move(pos), std::vector<double>(), 0, sign, 0.0);
    }
    if (fleet_lanes) {
        using namespace std::placeholders;
        kotekan::restServer::instance().register_post_callback(
            unique_name + "/set_lanes",
            std::bind(&GnssN2Project::set_lanes_callback, this, _1, _2));
        INFO("GnssN2Project: fleet lanes on ({:d} element positions, sign {:+.0f}), max age "
             "{:.1f} s, re-evaluated every {:.2f} s",
             (int)tracker_stations.size(), sign, fleet_lane_max_age_s, fleet_lane_rebuild_s);
    }
    if (config.exists(unique_name, "lane_report_buf")) {
        report_buf = get_buffer("lane_report_buf");
        report_buf->register_producer(unique_name);
        lane_report_period_s = config.get_default<double>(unique_name, "lane_report_period_s", 1.0);
        plan_node =
            config.get_default<std::string>(unique_name, "lane_plan_node", get_short_hostname());
        plan_gpu = config.get<int>(unique_name, "lane_plan_gpu");
        if (!(lane_report_period_s > 0.0))
            FATAL_ERROR("GnssN2Project: lane_report_period_s {:f} must be > 0",
                        lane_report_period_s);
        INFO("GnssN2Project: fleet lane plan: {:s}/{:d} reports its measured lanes to {:s} every "
             "{:.2f} s",
             plan_node, plan_gpu, report_buf->buffer_name, lane_report_period_s);
    }
    if (config.exists(unique_name, "lane_plan_buf")) {
        if (!fleet_lanes || !report_buf)
            FATAL_ERROR("GnssN2Project: lane_plan_buf needs fleet_lanes (the element positions) "
                        "and lane_report_buf (a plan answers a report)");
        plan_buf = get_buffer("lane_plan_buf");
        plan_buf->register_consumer(unique_name);
        lane_plan_max_age_s = config.get_default<double>(unique_name, "lane_plan_max_age_s", 3.0);
        // Ranges of freq_ids, whichever GPU holds them: the stage keeps the channels it has.
        for (const std::string& w :
             config.get_default<std::vector<std::string>>(unique_name, "lane_plan_wants", {})) {
            const size_t colon = w.find(':');
            if (colon == std::string::npos || colon == 0)
                FATAL_ERROR("lane_plan_wants: '{:s}' is not chain:lo-hi,lo-hi,...", w);
            size_t at = colon + 1;
            while (at < w.size()) {
                const size_t comma = std::min(w.find(',', at), w.size());
                const std::string r = w.substr(at, comma - at);
                const size_t dash = r.find('-');
                plan_want_ranges.push_back(
                    {w.substr(0, colon), std::stoi(r),
                     std::stoi(dash == std::string::npos ? r : r.substr(dash + 1))});
                at = comma + 1;
            }
        }
        plan_v.resize((size_t)num_local_freq);
        plan_has.resize((size_t)num_local_freq);
        plan_by_ch.resize((size_t)num_local_freq);
        INFO("GnssN2Project: fleet lane plan: takes its carried lanes from {:s}, plans up to "
             "{:.1f} s old",
             plan_buf->buffer_name, lane_plan_max_age_s);
    }
    if (lane_inst_phase && !fleet_lanes)
        FATAL_ERROR("GnssN2Project: lane_inst_phase needs fleet_lanes: the table and the delays "
                    "arrive at set_lanes");
    if (lane_probe && !use_lanes)
        FATAL_ERROR("GnssN2Project: lane_probe needs source lanes or lanes+residual");
    if (lane_inst_phase)
        INFO("GnssN2Project: transferred lanes are carried by the instrumental phase table, the "
             "pooled delays where it does not hold an element");
    if (lane_resteer)
        INFO("GnssN2Project: lanes moving faster than {:g} rad/s are turned to each "
             "integration's time",
             LANE_RESTEER_RATE);
    if (lane_rank_min_rel > 0.0) {
        if (!use_lanes)
            FATAL_ERROR("GnssN2Project: lane_rank_min_rel needs source lanes or lanes+residual");
        const size_t un = (size_t)LANE_RANK_MODES * n;
        rank_uk.assign(un * num_local_freq, cd(0.0, 0.0));
        rank_un.assign(un * num_local_freq, cd(0.0, 0.0));
        rank_s.assign((size_t)LANE_RANK_MODES * LANE_RANK_MODES * num_local_freq, cd(0.0, 0.0));
        for (int f = 0; f < num_local_freq; ++f) {
            cd* u = &rank_un[un * f];
            for (int j = 0; j < LANE_RANK_MODES; ++j)
                for (int i = 0; i < n; ++i)
                    u[(size_t)j * n + i] = gnss_n2proj::rank_seed(j, i);
            gnss_n2proj::rank_orth(n, LANE_RANK_MODES, u);
        }
        lane_ranked.assign(num_local_freq, 0);
        INFO("GnssN2Project: where the raw block holds a mode of >= {:g} mean autos, the lanes "
             "that explain as much of it go first",
             lane_rank_min_rel);
    }
    if (config.exists(unique_name, "lane_dump_buf")) {
        if (!use_lanes)
            FATAL_ERROR("GnssN2Project: lane_dump_buf needs source lanes or lanes+residual");
        if (lane_dump_max_cand < 1 || !(lane_dump_period_s > 0.0))
            FATAL_ERROR("GnssN2Project: lane_dump_max_cand {:d} must be >= 1 and "
                        "lane_dump_period_s {:f} > 0",
                        lane_dump_max_cand, lane_dump_period_s);
        dump_buf = get_buffer("lane_dump_buf");
        dump_buf->register_producer(unique_name);
        dump_cand_bytes = 160 + 8 * (size_t)n;
        dump_slot_bytes =
            64 + 4 * (size_t)n * (n + 1) + (size_t)lane_dump_max_cand * dump_cand_bytes;
        const size_t fs = (size_t)dump_buf->frame_size;
        dump_slots = fs > 64 ? (int)((fs - 64) / dump_slot_bytes) : 0;
        INFO("GnssN2Project: lane dump every {:.1f} s into {:s}, {:d} channel slots of {:d} "
             "candidates",
             lane_dump_period_s, dump_buf->buffer_name, dump_slots, lane_dump_max_cand);
    }
    if (config.exists(unique_name, "lane_meas_buf")) {
        if (!lane_inchannel)
            FATAL_ERROR("GnssN2Project: lane_meas_buf needs lane_inchannel");
        if (!(lane_meas_move > 0.0) || !(lane_meas_max_age_s > 0.0))
            FATAL_ERROR("GnssN2Project: lane_meas_move {:g} and lane_meas_max_age_s {:g} must be "
                        "> 0",
                        lane_meas_move, lane_meas_max_age_s);
        meas_buf = get_buffer("lane_meas_buf");
        meas_buf->register_producer(unique_name);
        meas_head_bytes = 64 + ((4 * (size_t)n + 7) / 8) * 8;
        meas_rec_bytes = gnss_n2proj::meas_rec_bytes(n);
        if ((size_t)meas_buf->frame_size < meas_head_bytes + meas_rec_bytes)
            FATAL_ERROR("GnssN2Project: {:s}'s frame of {:d} bytes holds no record of {:d}",
                        meas_buf->buffer_name, (int)meas_buf->frame_size, (int)meas_rec_bytes);
        meas_last.resize(num_local_freq);
        meas_ch.resize(num_local_freq);
        INFO("GnssN2Project: measured lanes into {:s}, {:d} per frame, a lane again after {:g} rad "
             "or {:g} s",
             meas_buf->buffer_name,
             (int)(((size_t)meas_buf->frame_size - meas_head_bytes) / meas_rec_bytes),
             lane_meas_move, lane_meas_max_age_s);
    }
    if (config.exists(unique_name, "basis_buf")) {
        if (use_lanes && use_residual)
            FATAL_ERROR("GnssN2Project: basis_buf needs source eigen or lanes, not {:s}", source);
        basis_buf = get_buffer("basis_buf");
        basis_buf->register_producer(unique_name);
        basis_k = use_lanes ? k_lanes_max : k_max;
        basis_head_bytes = gnss_n2proj::basis_head_bytes(n);
        basis_slot_bytes = gnss_n2proj::basis_slot_bytes(basis_k, n);
    }
    if (noise_model) {
        if (source != "lanes" || !basis_buf)
            FATAL_ERROR("GnssN2Project: noise_model needs source lanes ({:s}) and basis_buf",
                        source);
        if (!(noise_model_tau_s > 0.0))
            FATAL_ERROR("GnssN2Project: noise_model_tau_s {:f} must be > 0", noise_model_tau_s);
        for (const std::vector<int>& pr : config.get_default<std::vector<std::vector<int>>>(
                 unique_name, "noise_model_pairs", {})) {
            const auto ia = std::find(stations.begin(), stations.end(), pr.empty() ? -1 : pr[0]);
            const auto ib = std::find(stations.begin(), stations.end(), pr.size() < 2 ? -1 : pr[1]);
            if (pr.size() != 2 || ia == stations.end() || ib == stations.end() || ia == ib)
                FATAL_ERROR("GnssN2Project: noise_model_pairs entry {:d} is not a pair of two "
                            "stations",
                            (int)nm_pairs.size() / 2);
            nm_pairs.push_back((int32_t)(std::min(ia, ib) - stations.begin()));
            nm_pairs.push_back((int32_t)(std::max(ia, ib) - stations.begin()));
        }
        nm_n = (int)nm_pairs.size() / 2;
        basis_head_bytes = gnss_n2proj::basis_head_bytes(n, nm_n);
        basis_slot_bytes = gnss_n2proj::basis_slot_bytes(basis_k, n, nm_n);
        nm_d.assign((size_t)num_local_freq * n, 0.0);
        nm_s.assign((size_t)num_local_freq * nm_n, cd(0.0, 0.0));
        nm_set.assign(num_local_freq, 0);
        INFO("GnssN2Project: noise model on the autos and {:d} station pairs, time constant "
             "{:.1f} s; basis record version {:d}",
             nm_n, noise_model_tau_s, gnss_n2proj::BASIS_VERSION_MODEL);
    }
    if (lane_inchannel) {
        if (!noise_model)
            FATAL_ERROR("GnssN2Project: lane_inchannel needs noise_model: the lanes are measured "
                        "on the block less the noise model");
        if ((lane_inchannel_native_deflate || lane_inchannel_full_deflate)
            && !lane_inchannel_successive)
            FATAL_ERROR("GnssN2Project: lane_inchannel_native_deflate and "
                        "lane_inchannel_full_deflate need lane_inchannel_successive");
        if (!(lane_inchannel_z_min >= 0.0) || !(lane_inchannel_anchor >= 0.0))
            FATAL_ERROR("GnssN2Project: lane_inchannel_z_min {:f} and lane_inchannel_anchor {:f} "
                        "must be >= 0",
                        lane_inchannel_z_min, lane_inchannel_anchor);
        // X: the stations of the first half of the tracker element axis (the first polarisation)
        std::vector<char> x((size_t)n, 0);
        for (size_t e = 0; e < e2a.size() / 2; ++e)
            if (e2a[e] >= 0)
                x[(size_t)e2a[e]] = 1;
        for (int a = 0; a < n; ++a)
            (x[(size_t)a] ? pol_x : pol_y).push_back(a);
        if (pol_x.empty() || pol_y.empty())
            FATAL_ERROR("GnssN2Project: lane_inchannel needs stations of both polarisations ({:d} "
                        "X, {:d} Y)",
                        (int)pol_x.size(), (int)pol_y.size());
        inch_k.assign(num_local_freq, 0);
        prot_k.assign(num_local_freq, 0);
        INFO("GnssN2Project: transfers measured in their own channel where z > {:g}, anchored at "
             "{:g} noise edges, {:s}; {:d} X and {:d} Y stations, {:d} samples per integration",
             lane_inchannel_z_min, lane_inchannel_anchor,
             !lane_inchannel_successive ? "each from its own pointer"
             : lane_inchannel_native_deflate && lane_inchannel_full_deflate
                 ? "strongest first, natives and measured lanes deflated as full vectors"
             : lane_inchannel_native_deflate
                 ? "strongest first, natives deflated as full vectors, measured lanes by halves"
             : lane_inchannel_full_deflate
                 ? "strongest first, measured lanes deflated as full vectors"
                 : "strongest first, each in the complement of those before",
             (int)pol_x.size(), (int)pol_y.size(), sub_integration_ntime);
        lane_memory_s.store(
            config.get_default<double>(unique_name, "lane_inchannel_memory_s", 0.0));
        lane_memory_z_min.store(
            config.get_default<double>(unique_name, "lane_inchannel_memory_z_min", 300.0));
        lane_memory_max_move =
            config.get_default<double>(unique_name, "lane_inchannel_memory_max_move", 1e-3);
        if (!(lane_memory_s.load() >= 0.0) || !(lane_memory_z_min.load() >= 0.0)
            || !(lane_memory_max_move >= 0.0))
            FATAL_ERROR("GnssN2Project: lane_inchannel_memory_s {:f}, "
                        "lane_inchannel_memory_z_min {:f} and lane_inchannel_memory_max_move {:f} "
                        "must be >= 0",
                        lane_memory_s.load(), lane_memory_z_min.load(), lane_memory_max_move);
        if (lane_memory_s.load() > 0.0 && !memory_ok())
            FATAL_ERROR("GnssN2Project: lane_inchannel_memory_s needs lane_inchannel_successive "
                        "with lane_inchannel_native_deflate");
        mem_blocks.resize(num_local_freq);
        mem_gen.assign(num_local_freq, 0);
        mem_frame.assign(num_local_freq, 0);
        using namespace std::placeholders;
        kotekan::restServer::instance().register_post_callback(
            unique_name + "/lane_memory",
            std::bind(&GnssN2Project::lane_memory_callback, this, _1, _2));
        INFO("GnssN2Project: lane memory {:g} s (0: off), measured where z on the mean > {:g}, "
             "for transfers moving < {:g} rad over it",
             lane_memory_s.load(), lane_memory_z_min.load(), lane_memory_max_move);
    }
    if (lane_protect && !(lane_inchannel && fleet_lanes))
        FATAL_ERROR("GnssN2Project: lane_protect needs lane_inchannel and fleet_lanes: the "
                    "protected sources arrive at set_lanes");
    if (lane_model && !(fleet_lanes && lane_inst_phase))
        FATAL_ERROR("GnssN2Project: lane_model needs fleet_lanes and lane_inst_phase: the sources "
                    "arrive at set_lanes, and a direction needs the instrumental phases");
    if (lane_model)
        model_k.assign(num_local_freq, 0);
    if (lane_model_measure_every < 0)
        FATAL_ERROR("GnssN2Project: lane_model_measure_every {:d} must be >= 0",
                    lane_model_measure_every);
    if (lane_model_measure_every > 0 && !(lane_model && lane_inchannel))
        FATAL_ERROR("GnssN2Project: lane_model_measure_every needs lane_model and lane_inchannel: "
                    "the sources arrive with lane_model, and are measured on lane_inchannel's "
                    "block less the noise model");
    if (lane_model_measure_every > 0)
        INFO("GnssN2Project: model sources measured on each channel every {:d} frames",
             lane_model_measure_every);
    xtab = gnss_n2proj::extract_table(layout, stations);
    e2a_all = e2a;
    masked.assign((size_t)n, 0);
    unmasked_now.assign((size_t)n, 0);
    // The inputs outside the stations: their products with the stations are projected on the
    // station side, so the frame stays the projection of the station voltages.
    for (int i = 0; i < num_elements; ++i)
        if (!std::binary_search(stations.begin(), stations.end(), i))
            others.push_back(i);
    work.resize((size_t)num_workers);
    for (Scratch& w : work) {
        if (use_lanes)
            w.lanes.init(n, k_lanes_max);
        if (lane_probe)
            w.probe.init(n, n);
        w.xb.xi = pol_x;
        w.xb.yi = pol_y;
        // The samples in one integration (8192 at 41.9 ms), the thermal scale of z and mu
        w.xb.ns = sub_integration_ntime;
    }
    INFO("GnssN2Project {:s}: {:d} live stations of {:d}, k_max {:d}, tau {:.2f} s, trigger "
         "frac0 >= {:.2f}, lambda0 >= {:.1f} x mean auto, spread >= {:.1f} inputs, solve every "
         "{:d} frames, {:d} workers -> {:s}",
         mode, n, num_elements, k_max, tau_s, frac_first_min, lambda_min_rel, pr_min, solve_every,
         num_workers, gpu ? basis_buf->buffer_name + " (the GPU projects)" : out_buf->buffer_name);
    // Last: the subscription stages the block's initial value at once. exists() does not look
    // up the tree, where the root's updatable_config holds the block itself.
    if (config.exists(unique_name, "updatable_config/bad_inputs")) {
        using namespace std::placeholders;
        bi_pub = {{"update_id", nullptr}, {"seq", -1}, {"masked", nlohmann::json::array()}};
        kotekan::restServer::instance().register_get_callback(
            unique_name + "/get_bad_inputs",
            std::bind(&GnssN2Project::get_bad_inputs_callback, this, _1));
        kotekan::configUpdater::instance().subscribe(
            config.get<std::string>(unique_name, "updatable_config/bad_inputs"),
            std::bind(&GnssN2Project::bad_inputs_callback, this, _1));
    }
    kotekan::restServer::instance().register_get_callback(
        unique_name + "/comb", [this](kotekan::connectionInstance& conn) {
            std::lock_guard<std::mutex> lk(comb_mtx);
            conn.send_json_reply(gnss::comb_reply(comb_watch, {{"live_freq_ids", comb_live}}));
        });
    bi_initialised = true;
}

bool GnssN2Project::bad_inputs_callback(nlohmann::json& json) {
    // Returning false stops kotekan, and the block is shared with bufferBadInputs: only a
    // malformed initial block is fatal, a bad update is logged and ignored.
    const int n = (int)stations.size();
    std::vector<int> bad;
    std::string id;
    int64_t start_ns = 0;
    try {
        bad = json.at("bad_inputs").get<std::vector<int>>();
        if (json.contains("update_id"))
            id = json.at("update_id").get<std::string>();
        if (json.contains("start_time")) {
            if (!(json.at("start_time").get<double>() >= 0.0))
                throw std::invalid_argument("negative start_time " + json.at("start_time").dump());
            // Whole seconds apart, as double_to_ts
            const double t = json.at("start_time").get<double>();
            start_ns =
                (int64_t)std::floor(t) * 1000000000 + std::llround((t - std::floor(t)) * 1e9);
        }
    } catch (std::exception const& e) {
        ERROR("GnssN2Project: failed to parse a bad input update, ignoring it: {:s}", e.what());
        return bi_initialised;
    }
    MaskUpdate u{-1, std::vector<char>((size_t)n, 0), id};
    int n_bad = 0;
    for (const int el : bad) {
        if (el < 0 || el >= num_elements) {
            ERROR("GnssN2Project: bad input update '{:s}' holds input {:d} (num_elements {:d}), "
                  "ignoring it",
                  id, el, num_elements);
            return bi_initialised;
        }
        const auto it = std::lower_bound(stations.begin(), stations.end(), el);
        if (it != stations.end() && *it == el && !u.mask[it - stations.begin()]) {
            u.mask[it - stations.begin()] = 1;
            ++n_bad;
        }
    }
    if (2 * n_bad > n) {
        WARN("GnssN2Project: bad input update '{:s}' flags {:d} of the {:d} stations: an outage, "
             "not bad feeds; ignoring it",
             id, n_bad, n);
        return true;
    }
    // The first frame starting at or after start_time, as bufferBadInputs; a start_time at or
    // before FPGA sample 0 (or no GPS time) means the next frame.
    const Telescope& tel = Telescope::instance();
    if (tel.gps_time_enabled() && start_ns > tel.to_time_ns(0)) {
        u.seq = (int64_t)tel.to_seq(start_ns);
        if (start_ns > tel.to_time_ns((uint64_t)u.seq))
            ++u.seq;
    }
    std::lock_guard<std::mutex> lk(bi_mtx);
    if (u.seq < 0)
        u.seq = bi_seq < INT64_MAX ? bi_seq + 1 : bi_seq;
    if (!bi_pending.empty() && bi_pending.back().seq > u.seq) {
        WARN("GnssN2Project: ignoring out-of-order bad input update '{:s}': seq {:d} precedes "
             "the newest pending update's {:d}",
             id, u.seq, bi_pending.back().seq);
        return true;
    }
    INFO("GnssN2Project: bad input update '{:s}': {:d} of the {:d} stations masked from seq {:d}",
         id, n_bad, n, u.seq);
    bi_pending.push_back(std::move(u));
    return true;
}

void GnssN2Project::take_bad_inputs(int64_t seq) {
    MaskUpdate u{-1, {}, ""};
    {
        std::lock_guard<std::mutex> lk(bi_mtx);
        while (!bi_pending.empty() && bi_pending.front().seq <= seq) {
            u = std::move(bi_pending.front());
            bi_pending.pop_front();
        }
        bi_seq = seq;
    }
    if (u.seq < 0 || u.mask == masked)
        return;
    const int n = (int)stations.size();
    masked_at.clear();
    for (int a = 0; a < n; ++a) {
        unmasked_now[a] = masked[a] && !u.mask[a];
        if (u.mask[a])
            masked_at.push_back(a);
    }
    masked.swap(u.mask);
    // A masked station is an input outside the stations: in no lane direction, and written as
    // the other inputs are.
    for (size_t e = 0; e < e2a.size(); ++e)
        e2a[e] = e2a_all[e] >= 0 && masked[e2a_all[e]] ? -1 : e2a_all[e];
    others.clear();
    for (int i = 0; i < num_elements; ++i) {
        const auto it = std::lower_bound(stations.begin(), stations.end(), i);
        if (it == stations.end() || *it != i || masked[it - stations.begin()])
            others.push_back(i);
    }
    for (Scratch& w : work)
        w.X.assign((size_t)n * others.size(), cd(0.0, 0.0));
    // The lanes evaluated before the change: masked entries out now. The relay's are evaluated
    // again on this frame, the plan's with the next plan.
    for (auto* vs : {&fleet_v, &protect_v, &model_v})
        for (auto& vf : *vs)
            for (std::vector<cd>& v : vf)
                for (const int a : masked_at)
                    if (!v.empty())
                        v[a] = 0.0;
    for (auto& pvs : plan_v)
        for (PlanVec& pv : pvs)
            for (const int a : masked_at)
                pv.v[a] = 0.0;
    fleet_t_built = 0.0;
    // History estimated with the old mask
    sub.reset();
    nul.reset();
    std::fill(k_cur.begin(), k_cur.end(), 0);
    std::fill(on.begin(), on.end(), 0);
    if (lane_rank_min_rel > 0.0)
        for (int f = 0; f < num_local_freq; ++f) {
            cd* r = &rank_un[(size_t)LANE_RANK_MODES * n * f];
            for (int j = 0; j < LANE_RANK_MODES; ++j)
                for (int i = 0; i < n; ++i)
                    r[(size_t)j * n + i] = gnss_n2proj::rank_seed(j, i);
            gnss_n2proj::rank_orth(n, LANE_RANK_MODES, r);
        }
    for (gnss_n2proj::XhandBlocks& b : mem_blocks)
        b.xyr.clear();
    // The noise model holds nothing of a masked station; an unmasked one is reseeded.
    for (int f = 0; f < num_local_freq && nm_n >= 0; ++f) {
        for (const int a : masked_at)
            nm_d[(size_t)f * n + a] = 0.0;
        for (int p = 0; p < nm_n; ++p)
            if (masked[nm_pairs[2 * p]] || masked[nm_pairs[2 * p + 1]])
                nm_s[(size_t)f * nm_n + p] = 0.0;
    }
    // WARN: production logs at WARN, and a mask change should be visible there.
    WARN("GnssN2Project: bad inputs '{:s}' from seq {:d}: {:d} of the {:d} stations masked",
         u.update_id, seq, (int)masked_at.size(), n);
    std::vector<int> el;
    for (const int a : masked_at)
        el.push_back(stations[a]);
    std::lock_guard<std::mutex> lk(bi_mtx);
    bi_pub = {{"update_id", u.update_id}, {"seq", seq}, {"masked", el}, {"n_stations", n}};
}

void GnssN2Project::get_bad_inputs_callback(kotekan::connectionInstance& conn) {
    // The mask main_thread applied last: update_id null until the first.
    nlohmann::json out;
    {
        std::lock_guard<std::mutex> lk(bi_mtx);
        out = bi_pub;
    }
    conn.send_json_reply(out);
}

void GnssN2Project::zero_masked(cd* V) const {
    const size_t n = stations.size();
    for (const int a : masked_at)
        for (size_t b = 0; b < n; ++b)
            V[a * n + b] = V[b * n + a] = 0.0;
}

int GnssN2Project::build_lanes(Scratch& w, int f, int freq_id, const cd* V, double now_s,
                               double t_utc, bool diag, bool dump, bool probe) {
    const int n = (int)stations.size();
    const double f_hz = freq_id * 195312.5;
    gnss_n2proj::LaneBasis& lanes = w.lanes;
    std::vector<LaneCand>& cand = w.cand;
    lanes.clear();
    cand.clear();
    // Copy the fresh, coherent lane entries out under the board's lock, mapped onto the
    // stations axis; everything else happens on the copies. The not-owner argument must
    // be a name no publisher has: an empty one matches every owner's prefix and skips all.
    gnss::ProjBoard::instance().for_each(
        board_group, freq_id, unique_name, now_s, lane_max_age_s, [&](const gnss::ProjEntry& e) {
            if (e.src != 2 || e.k < 1 || e.coh < lane_coh_min || (size_t)e.n != e2a.size()
                || e.q.size() < (size_t)e.n)
                return;
            // Under a plan the carried lanes are the plan's, not a transfer made on this GPU.
            // A lane the plan sends for a satellite measured on this channel replaces the
            // board's: the fleet's measurements beside the channel disagree with it.
            if (plan_buf) {
                if (e.xfer)
                    return;
                std::string chain;
                int prn = 0;
                if (plan_on && !plan_has[(size_t)f].empty()
                    && gnss::fleet_plan::owner_chain_prn(e.owner, chain, prn)
                    && plan_has[(size_t)f].count({chain, prn})) {
                    ++w.plan_replaced;
                    return;
                }
            }
            cand.emplace_back();
            LaneCand& c = cand.back();
            c.power = e.power;
            c.coh = e.coh;
            c.held = e.held_s > 0.0;
            c.held_s = e.held_s;
            c.t_utc = e.t_utc;
            std::copy(e.los, e.los + 3, c.los);
            std::copy(e.los_rate, e.los_rate + 3, c.los_rate);
            c.xfer = e.xfer;
            c.fid_src = e.fid_src;
            c.carried = e.carried;
            if (dump || probe || meas_buf || lane_one_per_sat_coh > 0.0)
                c.owner = e.owner;
            c.v.assign((size_t)n, cd(0.0, 0.0));
            for (int el = 0; el < e.n; ++el) {
                const int a = e2a[(size_t)el];
                if (a < 0)
                    continue;
                const cd x((double)e.q[(size_t)el].real(), (double)e.q[(size_t)el].imag());
                c.v[(size_t)a] = lane_conj ? std::conj(x) : x;
            }
        });
    lap(w, PH_BOARD);
    // lane_inst_phase: a transfer its publisher did not carry (published before the table and
    // delays reached InstCarryBoard) is carried here from the channel it was measured on, as
    // build_fleet carries the relay's lanes.
    if (lane_inst_phase) {
        const cd* uf = inst_u_at(freq_id, w.inst_uf);
        for (LaneCand& c : cand) {
            if (!c.xfer || c.fid_src <= 0 || c.carried)
                continue;
            const cd* us = inst_u_at(c.fid_src, w.inst_us);
            for (size_t el = 0; el < e2a.size(); ++el) {
                const int a = e2a[el];
                if (a >= 0)
                    c.v[(size_t)a] *= uf[el] * std::conj(us[el]);
            }
        }
    }
    // A fast mover's lane is turned along its track from the instant its los describes to this
    // integration's time (the factor is in the raw frame; conjugated with the lane).
    if (lane_resteer && t_utc > 0.0)
        for (LaneCand& c : cand)
            turn_lane(w, c, t_utc, f_hz);
    // #229: on a channel with a bright mode, the lanes that explain the most of it go first,
    // so a satellite's own lane enters ahead of the lanes its signal has leaked into.
    if (lane_rank_min_rel > 0.0) {
        const size_t un = (size_t)LANE_RANK_MODES * n;
        const cd* uk = &rank_uk[un * f];
        const cd* s = &rank_s[(size_t)LANE_RANK_MODES * LANE_RANK_MODES * f];
        const double thr = lane_rank_min_rel * mean_auto[f];
        int nr = 0;
        if (thr > 0.0 && gnss_n2proj::rank_top(LANE_RANK_MODES, s) >= thr)
            for (LaneCand& c : cand) {
                const double r = gnss_n2proj::rank_key(n, LANE_RANK_MODES, uk, s, c.v.data());
                if (r >= thr) {
                    c.rank = r;
                    ++nr;
                }
            }
        lane_ranked[f] = nr;
    }
    std::sort(cand.begin(), cand.end(), [](const LaneCand& a, const LaneCand& b) {
        return a.rank != b.rank ? a.rank > b.rank : a.power > b.power;
    });
    // Fleet lanes after the board's, in the posted order: a local lane always wins the
    // duplicate test and the budget.
    const size_t n_local = cand.size();
    w.cand_n_local = n_local;
    if (fleet_on)
        for (size_t l = 0; l < fleet_v.size(); ++l) {
            const std::vector<cd>& v = fleet_v[l][(size_t)f];
            if (v.empty())
                continue;
            cand.emplace_back();
            LaneCand& c = cand.back();
            c.power = fleet[l].power;
            c.coh = fleet[l].coh;
            c.v = v;
            c.src = 1;
            if (dump || probe || meas_buf || lane_one_per_sat_coh > 0.0)
                c.owner = fleet[l].id;
            if (dump || meas_buf) {
                c.t_utc = fleet[l].t_utc;
                std::copy(fleet[l].los, fleet[l].los + 3, c.los);
                std::copy(fleet[l].los_rate, fleet[l].los_rate + 3, c.los_rate);
            }
        }
    // The plan's lanes on a carried channel, strongest first: the board's go ahead of them too.
    // A fast mover's is turned from the instant it was evaluated to this integration, as the
    // board's are: the plan's lanes are evaluated once per plan.
    if (plan_on)
        for (const PlanVec& pv : plan_v[(size_t)f]) {
            cand.emplace_back();
            LaneCand& c = cand.back();
            c.power = pv.power;
            c.coh = pv.coh;
            c.held = pv.held;
            c.v = pv.v;
            c.src = 1;
            c.xfer = 1;
            c.fid_src = pv.fid_src;
            c.carried = true;
            c.t_utc = pv.t_utc;
            std::copy(pv.los, pv.los + 3, c.los);
            std::copy(pv.los_rate, pv.los_rate + 3, c.los_rate);
            if (lane_resteer && t_utc > 0.0)
                turn_lane(w, c, t_utc, f_hz);
            if (dump || probe || meas_buf || lane_one_per_sat_coh > 0.0)
                c.owner = "plan/" + pv.chain + "/lane/" + std::to_string(pv.prn);
        }
    // The modelled emitters' lanes last, as transfers: they take no other lane's place, and
    // lane_inchannel measures them where detected.
    if (model_on)
        for (size_t s = 0; s < model_v.size(); ++s) {
            const std::vector<cd>& v = model_v[s][(size_t)f];
            if (v.empty() || !model_src[s].apply)
                continue;
            cand.emplace_back();
            LaneCand& c = cand.back();
            c.power = c.coh = 0.0;
            c.v = v;
            c.src = 2;
            c.xfer = 1;
            c.carried = true;
            c.t_utc = model_src[s].t_utc;
            std::copy(model_src[s].los, model_src[s].los + 3, c.los);
            std::copy(model_src[s].los_rate, model_src[s].los_rate + 3, c.los_rate);
            if (dump || probe || meas_buf || lane_one_per_sat_coh > 0.0)
                c.owner = "model/" + model_src[s].id;
        }
    if (cand.empty()) {
        if (diag)
            lane_rq_conj_db[f] = lane_rq_raw_db[f] = 0.0;
        fleet_k[f] = held_k[f] = 0;
        if (lane_model)
            model_k[f] = 0;
        w.k_lead = 0;
        if (probe)
            lane_sats[f] = lane_demand[f] = lane_sats_cut[f] = 0;
        lap(w, PH_SELECT);
        return 0;
    }
    if (diag) {
        // The strongest lane's q^H V q / mean auto both ways: the right conjugation reads the
        // emitter's INR, the wrong one ~1/n of it.
        const double ma = mean_auto[f] > 0.0 ? mean_auto[f] : 1.0;
        double e = 0.0;
        for (const cd& x : cand[0].v)
            e += std::norm(x);
        if (e > 0.0) {
            double rq[2] = {0.0, 0.0};
            for (int way = 0; way < 2; ++way) {
                cd acc(0.0, 0.0);
                for (int i = 0; i < n; ++i) {
                    const cd qi = way ? std::conj(cand[0].v[(size_t)i]) : cand[0].v[(size_t)i];
                    cd s(0.0, 0.0);
                    for (int c = 0; c < n; ++c) {
                        const cd qc = way ? std::conj(cand[0].v[(size_t)c]) : cand[0].v[(size_t)c];
                        s += V[(size_t)i * n + c] * qc;
                    }
                    acc += std::conj(qi) * s;
                }
                rq[way] = acc.real() / (e * ma);
            }
            // way 0 is the configured convention; the gauges are named by what the vector IS
            const double as_conf = 10.0 * std::log10(std::max(rq[0], 1e-6));
            const double as_other = 10.0 * std::log10(std::max(rq[1], 1e-6));
            lane_rq_conj_db[f] = lane_conj ? as_conf : as_other;
            lane_rq_raw_db[f] = lane_conj ? as_other : as_conf;
        }
    }
    lap(w, PH_SELECT);
    // One lane per satellite (lane_one_per_sat_coh): the satellite's best native lane alone.
    std::vector<char> one_drop;
    if (lane_one_per_sat_coh > 0.0) {
        std::vector<gnss::LaneSatCand> ls(cand.size());
        for (size_t i = 0; i < cand.size(); ++i)
            ls[i] = {cand[i].owner, cand[i].coh,
                     cand[i].src == 0 && cand[i].xfer == 0 && !cand[i].carried
                         && cand[i].owner.find("//") == std::string::npos};
        one_drop = gnss::one_lane_per_sat(ls, lane_one_per_sat_coh);
    }
    int kf = 0, kh = 0, km = 0;
    size_t i_cut = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
        if (!one_drop.empty() && one_drop[i]) {
            cand[i].verdict = 0;
            cand[i].new_frac = -2.0;
            ++w.lane_dup;
            continue;
        }
        if (lanes.k >= k_lanes_max) {
            i_cut = i;
            break;
        }
        if (lanes.add(cand[i].v.data(), lane_min_new_frac, &cand[i].new_frac)) {
            cand[i].verdict = 1;
            ++w.lane_used;
            if (cand[i].src == 2)
                ++km;
            else if (i >= n_local)
                ++kf;
            else if (cand[i].held)
                ++kh;
        } else {
            cand[i].verdict = 0;
            ++w.lane_dup;
        }
    }
    fleet_k[f] = kf;
    held_k[f] = kh;
    if (lane_model)
        model_k[f] = km;
    // The model lanes were the last candidates, so they are the basis' last rows.
    w.k_lead = lanes.k - km;
    if (probe)
        probe_lanes(w, f, i_cut);
    lap(w, PH_ORTH);
    return lanes.k;
}

void GnssN2Project::probe_lanes(Scratch& w, int f, size_t i_cut) {
    const std::vector<LaneCand>& cand = w.cand;
    std::set<std::string> in, cut;
    for (size_t i = 0; i < i_cut; ++i)
        if (cand[i].verdict == 1)
            in.insert(lane_sat(cand[i].owner));
    gnss::ProjBasis& p = w.probe;
    std::copy(w.lanes.q.begin(), w.lanes.q.begin() + (size_t)w.lanes.k * p.n, p.q.begin());
    p.k = w.lanes.k;
    for (size_t i = i_cut; i < cand.size(); ++i)
        if (p.add(cand[i].v.data(), lane_min_new_frac) && !in.count(lane_sat(cand[i].owner)))
            cut.insert(lane_sat(cand[i].owner));
    lane_sats[f] = (int)in.size();
    lane_demand[f] = p.k;
    lane_sats_cut[f] = (int)cut.size();
}

void GnssN2Project::inchannel_lanes(Scratch& w, int f, const cd* V, double dt_int, uint64_t frame,
                                    double t_int) {
    const int n = (int)stations.size();
    gnss_n2proj::LaneBasis& lanes = w.lanes;
    const int k = lanes.k;
    gnss_n2proj::xhand_blocks(n, V, w.nd.data(), nm_n, nm_pairs.data(), w.ns.data(), w.xb);
    const double mem_s = memory_ok() ? lane_memory_s.load() : 0.0;
    if (mem_s > 0.0) {
        // A new time constant or a skipped frame starts the mean again.
        const uint64_t g = lane_memory_gen.load();
        if (mem_gen[(size_t)f] != g || mem_frame[(size_t)f] + 1 < frame)
            mem_blocks[(size_t)f].xyr.clear();
        mem_gen[(size_t)f] = g;
        mem_frame[(size_t)f] = frame;
        w.xbm = w.xb;
        gnss_n2proj::xhand_blocks_mean(w.xbm, mem_blocks[(size_t)f], std::min(1.0, dt_int / mem_s));
    }
    lap(w, PH_XBLOCKS);
    const double anchor = lane_inchannel_anchor * w.xb.mu;
    // The basis' lanes in its order, unit norm, each transfer measured where it is detected
    w.xv.resize((size_t)k * n);
    w.xup.assign((size_t)k, 0);
    w.xf.assign((size_t)k, 0);
    w.xrate.assign((size_t)k, 0.0);
    w.xc.assign((size_t)k, -1);
    int j = 0, nu = 0, j_model = 0;
    for (size_t ic = 0; ic < w.cand.size(); ++ic) {
        const LaneCand& c = w.cand[ic];
        if (c.verdict != 1 || j >= k)
            continue;
        w.xc[(size_t)j] = (int)ic;
        j_model += c.src == 2;
        cd* v = &w.xv[(size_t)j * n];
        double e = 0.0;
        for (int i = 0; i < n; ++i)
            e += std::norm(c.v[(size_t)i]);
        const double inv = 1.0 / std::sqrt(e);
        for (int i = 0; i < n; ++i)
            v[i] = c.v[(size_t)i] * inv;
        w.xf[(size_t)j] = c.xfer == 1;
        w.xrate[(size_t)j] = std::sqrt(c.los_rate[0] * c.los_rate[0] + c.los_rate[1] * c.los_rate[1]
                                       + c.los_rate[2] * c.los_rate[2]);
        if (!lane_inchannel_successive && c.xfer == 1
            && gnss_n2proj::xhand_z(w.xb, v, w.xl) > lane_inchannel_z_min
            && gnss_n2proj::xhand_update(w.xb, anchor, w.xl, v)) {
            w.xup[(size_t)j] = 1;
            ++nu;
        }
        ++j;
    }
    if (mem_s > 0.0) {
        // The slow transfers on the mean; then every transfer not measured there on the
        // integration's block, as without the memory, the lanes measured on the mean taken as
        // natives.
        w.xfs.assign((size_t)j, 0);
        for (int l = 0; l < j; ++l)
            w.xfs[(size_t)l] = w.xf[(size_t)l] && w.xrate[(size_t)l] > 0.0
                               && w.xrate[(size_t)l] * mem_s <= lane_memory_max_move;
        nu = gnss_n2proj::xhand_successive_full(
            w.xbm, lane_inchannel_anchor * w.xbm.mu, lane_memory_z_min.load(), n, j, w.xfs.data(),
            w.xv.data(), w.xup.data(), w.xl, w.xsf, lane_inchannel_native_deflate,
            lane_inchannel_full_deflate);
        w.xff.assign((size_t)j, 0);
        for (int l = 0; l < j; ++l)
            w.xff[(size_t)l] = w.xf[(size_t)l] && !w.xup[(size_t)l];
        w.xup2.resize((size_t)j);
        nu += gnss_n2proj::xhand_successive_full(
            w.xb, anchor, lane_inchannel_z_min, n, j, w.xff.data(), w.xv.data(), w.xup2.data(),
            w.xl, w.xsf, lane_inchannel_native_deflate, lane_inchannel_full_deflate);
        for (int l = 0; l < j; ++l)
            w.xup[(size_t)l] = w.xup[(size_t)l] || w.xup2[(size_t)l];
    } else if (lane_inchannel_successive
               && (lane_inchannel_native_deflate || lane_inchannel_full_deflate))
        nu = gnss_n2proj::xhand_successive_full(
            w.xb, anchor, lane_inchannel_z_min, n, j, w.xf.data(), w.xv.data(), w.xup.data(), w.xl,
            w.xsf, lane_inchannel_native_deflate, lane_inchannel_full_deflate);
    else if (lane_inchannel_successive)
        nu = gnss_n2proj::xhand_successive(w.xb, anchor, lane_inchannel_z_min, n, j, w.xf.data(),
                                           w.xv.data(), w.xup.data(), w.xl, w.xs);
    inch_k[f] = nu;
    w.inch += (uint64_t)nu;
    lap(w, PH_STEP);
    if (nu == 0)
        return;
    if (meas_buf) {
        // The gate statistics and order of the step that ran last
        static const std::vector<double> no_z;
        static const std::vector<int> no_order;
        const bool full = mem_s > 0.0
                          || (lane_inchannel_successive
                              && (lane_inchannel_native_deflate || lane_inchannel_full_deflate));
        if (full)
            record_measured(w, f, j, t_int, w.xsf.z, w.xsf.order);
        else if (lane_inchannel_successive)
            record_measured(w, f, j, t_int, w.xs.z, w.xs.order);
        else
            record_measured(w, f, j, t_int, no_z, no_order);
    }
    if (protect_on) {
        int n_src = 0;
        w.xw.resize(protect_v.size() * n);
        for (const std::vector<std::vector<cd>>& pv : protect_v)
            if (pv.size() > (size_t)f && !pv[(size_t)f].empty())
                std::copy(pv[(size_t)f].begin(), pv[(size_t)f].end(),
                          w.xw.begin() + (size_t)n_src++ * n);
        if (n_src > 0) {
            const int m = gnss_n2proj::protect_dirs(n, k, lanes.q.data(), n_src, w.xw.data(), pol_x,
                                                    pol_y, w.xa);
            for (int l = 0; l < k; ++l)
                if (w.xup[(size_t)l])
                    gnss_n2proj::protect_lane(n, m, w.xa.data(), &w.xv[(size_t)l * n]);
            prot_k[f] = m;
        }
        lap(w, PH_PROTECT);
    }
    lanes.k = gnss_n2proj::orth_rows(n, k, w.xv.data(), gnss_n2proj::XHAND_ORTH_MIN, lanes.q.data(),
                                     w.xo, j - j_model, &w.k_lead);
    lap(w, PH_REORTH);
}

void GnssN2Project::record_measured(Scratch& w, int f, int k_meas, double t_int,
                                    const std::vector<double>& z, const std::vector<int>& order) {
    const int n = (int)stations.size();
    std::map<std::string, MeasLast>& last = meas_last[(size_t)f];
    std::vector<uint8_t>& out = meas_ch[(size_t)f];
    const double cos_move = std::cos(lane_meas_move);
    int n_native = 0;
    if (lane_inchannel_native_deflate)
        for (int j = 0; j < k_meas; ++j)
            n_native += w.xf[(size_t)j] == 0;
    for (int j = 0; j < k_meas; ++j) {
        if (!w.xup[(size_t)j] || w.xc[(size_t)j] < 0)
            continue;
        const LaneCand& c = w.cand[(size_t)w.xc[(size_t)j]];
        const double t = t_int > 0.0 ? t_int : c.t_utc;
        double u[3], norm = 0.0;
        for (int a = 0; a < 3; ++a) {
            u[a] = c.los[a] + c.los_rate[a] * (t - c.t_utc);
            norm += u[a] * u[a];
        }
        if (!(norm > 0.0))
            continue;
        norm = std::sqrt(norm);
        for (int a = 0; a < 3; ++a)
            u[a] /= norm;
        auto it = last.find(c.owner);
        if (it != last.end()
            && !gnss_n2proj::meas_due(u, t, it->second.u, it->second.t, cos_move,
                                      lane_meas_max_age_s))
            continue;
        MeasLast& m = last[c.owner];
        m.t = t;
        std::copy(u, u + 3, m.u);
        const cd* v = &w.xv[(size_t)j * n];
        double ev = 0.0, ec = 0.0;
        cd dot(0.0, 0.0);
        for (int i = 0; i < n; ++i) {
            ev += std::norm(v[i]);
            ec += std::norm(c.v[(size_t)i]);
            dot += std::conj(c.v[(size_t)i]) * v[i];
        }
        const float overlap = ev > 0.0 && ec > 0.0 ? (float)(std::norm(dot) / (ev * ec)) : -1.0f;
        int rank = -1;
        for (size_t r = 0; r < order.size(); ++r)
            if (order[r] == j)
                rank = (int)r;
        const double d[9] = {t,
                             u[0],
                             u[1],
                             u[2],
                             c.los_rate[0],
                             c.los_rate[1],
                             c.los_rate[2],
                             (size_t)j < z.size() ? z[(size_t)j] : -1.0,
                             w.xb.mu};
        const int32_t k4[4] = {freq_ids[f], rank, n_native, c.src};
        const size_t o = out.size();
        out.resize(o + meas_rec_bytes, 0);
        gnss_n2proj::meas_write(out.data() + o, c.owner, d, k4, overlap, n, v);
    }
    // Owners not seen for a while
    for (auto it = last.begin(); it != last.end();)
        if (t_int > 0.0 && t_int - it->second.t > 10.0 * lane_meas_max_age_s)
            it = last.erase(it);
        else
            ++it;
}

void GnssN2Project::lane_memory_callback(kotekan::connectionInstance& conn,
                                         nlohmann::json& request) {
    double s = lane_memory_s.load(), z = lane_memory_z_min.load();
    try {
        s = request.value("memory_s", s);
        z = request.value("z_min", z);
    } catch (std::exception& ex) {
        conn.send_error(std::string("lane_memory: ") + ex.what(),
                        kotekan::HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    if (!(s >= 0.0) || !(z >= 0.0)) {
        conn.send_error("lane_memory: memory_s and z_min must be >= 0",
                        kotekan::HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    if (s > 0.0 && !memory_ok()) {
        conn.send_error("lane_memory: needs lane_inchannel_successive with "
                        "lane_inchannel_native_deflate",
                        kotekan::HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    if (s != lane_memory_s.load())
        ++lane_memory_gen;
    lane_memory_z_min.store(z);
    lane_memory_s.store(s);
    INFO("GnssN2Project: lane memory {:g} s (0: off), measured where z on the mean > {:g}", s, z);
    conn.send_json_reply(nlohmann::json{{"memory_s", s}, {"z_min", z}});
}

void GnssN2Project::measure_models(Scratch& w, int f, const cd* V) {
    const int n = (int)stations.size();
    const size_t n_src = model_src.size();
    if (model_v.size() != n_src || model_z2_ch.size() != n_src * (size_t)num_local_freq)
        return;
    double* z2 = &model_z2_ch[(size_t)f * n_src];
    int* nz = &model_n_ch[(size_t)f * n_src];
    for (size_t s = 0; s < n_src; ++s) {
        const std::vector<std::vector<cd>>& vf = model_v[s];
        if (vf.size() <= (size_t)f || vf[(size_t)f].empty())
            continue;
        const double z = gnss_n2proj::xhand_z_outside(n, V, w.nd.data(), nm_n, nm_pairs.data(),
                                                      w.ns.data(), pol_x, pol_y, w.xb.ns, w.k_lead,
                                                      w.lanes.q.data(), vf[(size_t)f].data(), w.xz);
        if (z >= 0.0) {
            z2[s] += z * z;
            ++nz[s];
        }
    }
    lap(w, PH_MODEL);
}

void GnssN2Project::dump_channel(uint8_t* slot, const Scratch& w, int f, const cd* V) const {
    const int n = (int)stations.size();
    const std::vector<LaneCand>& cand = w.cand;
    const int n_rec = std::min((int)cand.size(), lane_dump_max_cand);
    const int32_t head[5] = {freq_ids[f], n_rec, (int32_t)cand.size(), (int32_t)w.cand_n_local,
                             w.lanes.k};
    std::memcpy(slot, head, sizeof(head));
    std::memcpy(slot + 24, &mean_auto[f], sizeof(double));
    std::complex<float>* tri = (std::complex<float>*)(slot + 64);
    for (int i = 0; i < n; ++i)
        for (int c = i; c < n; ++c)
            *tri++ = std::complex<float>(V[(size_t)i * n + c]);
    uint8_t* r = slot + 64 + 4 * (size_t)n * (n + 1);
    for (int j = 0; j < n_rec; ++j, r += dump_cand_bytes) {
        const LaneCand& c = cand[(size_t)j];
        std::memcpy(r, c.owner.data(), std::min(c.owner.size(), (size_t)63));
        const double d[10] = {c.power,  c.coh,    c.held_s,      c.t_utc,       c.los[0],
                              c.los[1], c.los[2], c.los_rate[0], c.los_rate[1], c.los_rate[2]};
        std::memcpy(r + 64, d, sizeof(d));
        const int32_t k3[3] = {c.src, c.xfer, c.verdict};
        std::memcpy(r + 144, k3, sizeof(k3));
        const float nf = (float)c.new_frac;
        std::memcpy(r + 156, &nf, sizeof(nf));
        std::complex<float>* v = (std::complex<float>*)(r + 160);
        for (int i = 0; i < n; ++i)
            v[i] = std::complex<float>(c.v[(size_t)i]);
    }
}

void GnssN2Project::write_basis_slot(uint8_t* slot, int freq_id, int k, const cd* q,
                                     const double* d, const cd* s) const {
    const size_t n = stations.size();
    const int32_t head[4] = {freq_id, k, d ? gnss_n2proj::BASIS_FLAG_MODEL : 0, 0};
    std::memcpy(slot, head, sizeof(head));
    std::complex<float>* v = (std::complex<float>*)(slot + sizeof(head));
    for (size_t i = 0; i < (size_t)k * n; ++i)
        v[i] = std::complex<float>(q[i]);
    if (!noise_model)
        return;
    // The model's blocks follow all k_slot rows; a channel without the model leaves them zero.
    float* dd = (float*)(slot + sizeof(head) + 8 * (size_t)basis_k * n);
    std::complex<float>* ss = (std::complex<float>*)(dd + n);
    for (size_t a = 0; a < n; ++a)
        dd[a] = d ? (float)d[a] : 0.0f;
    for (int p = 0; p < nm_n; ++p)
        ss[p] = s ? std::complex<float>(s[p]) : std::complex<float>(0.0f, 0.0f);
}

void GnssN2Project::take_fleet(double now_s) {
    std::lock_guard<std::mutex> lk(fleet_mtx);
    bool carry_changed = false;
    if (fleet_pending_set) {
        fleet.swap(fleet_pending);
        fleet_pending.clear();
        fleet_pending_set = false;
        fleet_t_rx = now_s;
        fleet_t_built = 0.0;
    }
    if (protect_pending_set) {
        protect_src.swap(protect_pending);
        protect_pending.clear();
        protect_pending_set = false;
        protect_t_rx = now_s;
        if (lane_protect)
            fleet_t_built = 0.0;
    }
    if (model_pending_set) {
        model_src.swap(model_pending);
        model_pending.clear();
        model_pending_set = false;
        model_t_rx = now_s;
        if (lane_model)
            fleet_t_built = 0.0;
        if (lane_model_measure_every > 0) {
            const size_t ns = model_src.size();
            model_z2_ch.assign(ns * num_local_freq, 0.0);
            model_n_ch.assign(ns * num_local_freq, 0);
            std::lock_guard<std::mutex> ls(model_stat_mtx);
            model_stat_name.resize(ns);
            for (size_t s = 0; s < ns; ++s)
                model_stat_name[s] = model_src[s].id;
            model_stat_z2.assign(ns, 0.0);
            model_stat_n.assign(ns, 0);
        }
    }
    if (inst_pending_set) {
        inst_delay_s.swap(inst_pending);
        inst_pending.clear();
        inst_pending_set = false;
        fleet_t_built = 0.0;
        inst_u_stale = true;
        carry_changed = true;
    }
    if (inst_phase_pending_set) {
        if (inst_phase_pending.made_frame0 != inst_phase.made_frame0
            || inst_phase_pending.fids.size() != inst_phase.fids.size())
            INFO("GnssN2Project: instrumental phase table of {:d} knots, F-engine start {:d}",
                 (int)inst_phase_pending.fids.size(), inst_phase_pending.made_frame0);
        inst_phase = std::move(inst_phase_pending);
        inst_phase_pending = gnss::InstPhaseTable();
        inst_phase_pending_set = false;
        inst_phase_t_rx = now_s;
        if (lane_inst_phase)
            fleet_t_built = 0.0;
        inst_u_stale = true;
        carry_changed = true;
    }
    // Not reposted: the relay is gone, and a start since may have moved every phase.
    if (lane_inst_phase_max_age_s > 0.0 && !inst_phase.empty()
        && now_s - inst_phase_t_rx > lane_inst_phase_max_age_s) {
        WARN("GnssN2Project: instrumental phase table not posted for {:.0f} s: cleared",
             now_s - inst_phase_t_rx);
        inst_phase = gnss::InstPhaseTable();
        if (lane_inst_phase)
            fleet_t_built = 0.0;
        inst_u_stale = true;
        carry_changed = true;
    }
    // The assemblers carry their transfers by the same table and delays.
    if (lane_inst_phase && carry_changed) {
        std::shared_ptr<gnss::InstCarry> c;
        if (!inst_phase.empty() || !inst_delay_s.empty())
            c = std::make_shared<gnss::InstCarry>(
                gnss::InstCarry{inst_phase, inst_delay_s, lane_conj});
        gnss::InstCarryBoard::instance().set(std::move(c));
    }
}

const GnssN2Project::cd* GnssN2Project::inst_u_at(int fid, std::vector<cd>& scratch) const {
    const auto it = inst_u.find(fid);
    if (it != inst_u.end())
        return it->second.data();
    const int n_e = (int)tracker_stations.size();
    scratch.resize((size_t)n_e);
    gnss::inst_carry_phasors(inst_phase,
                             inst_delay_s.size() == (size_t)n_e ? inst_delay_s.data() : nullptr,
                             lane_conj, n_e, fid, scratch.data());
    return scratch.data();
}

const GnssN2Project::cd* GnssN2Project::inst_u_row(int fid) {
    auto it = inst_u.find(fid);
    if (it == inst_u.end()) {
        std::vector<cd> u;
        inst_u_at(fid, u);
        it = inst_u.emplace(fid, std::move(u)).first;
    }
    return it->second.data();
}

void GnssN2Project::build_fleet(double t_utc) {
    const int n = (int)stations.size();
    const int n_e = (int)tracker_stations.size();
    // lane_inst_phase: the instrumental turn is applied below, in the N^2 frame.
    const double* inst =
        inst_delay_s.size() == (size_t)n_e && !lane_inst_phase ? inst_delay_s.data() : nullptr;
    fleet_v.resize(fleet.size());
    fleet_tmp.resize((size_t)n_e);
    for (size_t l = 0; l < fleet.size(); ++l) {
        std::vector<std::vector<cd>>& vf = fleet_v[l];
        vf.resize((size_t)num_local_freq);
        const cd* us =
            lane_inst_phase ? inst_u_row((int)std::lround(fleet[l].f_src_hz / 195312.5)) : nullptr;
        for (int f = 0; f < num_local_freq; ++f) {
            std::vector<cd>& v = vf[(size_t)f];
            if (!live_ch[f] || !fleet[l].covers(freq_ids[f])
                || !gnss::fleet_lane_direction(fleet[l], geo, freq_ids[f] * 195312.5, t_utc, inst,
                                               fleet_sh, fleet_tmp.data())) {
                v.clear();
                continue;
            }
            const cd* uf = us ? inst_u_row(freq_ids[f]) : nullptr;
            v.assign((size_t)n, cd(0.0, 0.0));
            for (int el = 0; el < n_e; ++el) {
                const int a = e2a[(size_t)el];
                if (a < 0)
                    continue;
                v[(size_t)a] = lane_conj ? std::conj(fleet_tmp[(size_t)el]) : fleet_tmp[(size_t)el];
                if (us)
                    v[(size_t)a] *= uf[el] * std::conj(us[el]);
            }
        }
    }
    // lane_protect: each protected source on the live channels, with lane_inst_phase through
    // the instrumental phase there
    protect_v.resize(lane_protect ? protect_src.size() : 0);
    for (size_t s = 0; s < protect_v.size(); ++s) {
        std::vector<std::vector<cd>>& vf = protect_v[s];
        vf.resize((size_t)num_local_freq);
        for (int f = 0; f < num_local_freq; ++f) {
            std::vector<cd>& v = vf[(size_t)f];
            if (!live_ch[f]
                || !gnss::source_direction(protect_src[s], geo, freq_ids[f] * 195312.5, t_utc,
                                           fleet_sh, fleet_tmp.data())) {
                v.clear();
                continue;
            }
            const cd* uf = lane_inst_phase ? inst_u_row(freq_ids[f]) : nullptr;
            v.assign((size_t)n, cd(0.0, 0.0));
            for (int el = 0; el < n_e; ++el) {
                const int a = e2a[(size_t)el];
                if (a < 0)
                    continue;
                v[(size_t)a] = lane_conj ? std::conj(fleet_tmp[(size_t)el]) : fleet_tmp[(size_t)el];
                if (uf)
                    v[(size_t)a] *= uf[el];
            }
        }
    }
    // lane_model: each modelled emitter on the live channels in its fids, through the
    // instrumental phase there, times its response
    model_v.resize(lane_model ? model_src.size() : 0);
    for (size_t s = 0; s < model_v.size(); ++s) {
        std::vector<std::vector<cd>>& vf = model_v[s];
        vf.resize((size_t)num_local_freq);
        for (int f = 0; f < num_local_freq; ++f) {
            std::vector<cd>& v = vf[(size_t)f];
            if (!live_ch[f] || !model_src[s].covers(freq_ids[f])
                || !gnss::model_direction(model_src[s], geo, freq_ids[f] * 195312.5, t_utc,
                                          lane_conj, inst_u_row(freq_ids[f]), fleet_sh,
                                          fleet_tmp.data())) {
                v.clear();
                continue;
            }
            v.assign((size_t)n, cd(0.0, 0.0));
            for (int el = 0; el < n_e; ++el) {
                const int a = e2a[(size_t)el];
                if (a >= 0)
                    v[(size_t)a] = fleet_tmp[(size_t)el];
            }
        }
    }
    fleet_t_built = t_utc;
}

void GnssN2Project::plan_reader() {
    int id = 0;
    while (!stop_thread) {
        const uint8_t* frame = plan_buf->wait_for_full_frame(unique_name, id);
        if (frame == nullptr)
            break;
        gnss::LanePlan pl;
        const bool ok = gnss::fleet_plan::unpack_plan(frame, (size_t)plan_buf->frame_size, pl)
                        && pl.n_elem == (int)tracker_stations.size();
        {
            std::lock_guard<std::mutex> lk(plan_mtx);
            if (ok) {
                plan_pending = std::move(pl);
                plan_pending_set = true;
            } else
                ++plan_bad_frames;
        }
        plan_buf->mark_frame_empty(unique_name, id);
        id = (id + 1) % plan_buf->num_frames;
    }
}

size_t GnssN2Project::write_report(uint8_t* frame, int64_t seq, double t_utc, double now_s,
                                   size_t& dropped) {
    gnss::PlanReport r;
    r.node = plan_node;
    r.gpu = plan_gpu;
    r.n_elem = (int)tracker_stations.size();
    r.seq = seq;
    r.t_utc = t_utc;
    r.wants = plan_wants;
    // Channel by channel, as get_lanes reads the board: the lock is held for one channel's
    // entries at a time, never for a copy of the whole board.
    std::vector<int> fids = lane_serve_freq_ids;
    for (const auto& kv : plan_f_of_fid)
        fids.push_back(kv.first);
    for (const int fid : fids)
        gnss::ProjBoard::instance().for_each(
            board_group, fid, unique_name, now_s, lane_max_age_s, [&](const gnss::ProjEntry& e) {
                if (e.src != 2 || e.xfer || e.k < 1 || e.coh < lane_coh_min || e.n != r.n_elem
                    || e.q.size() < (size_t)e.n)
                    return;
                gnss::PlanEntry p;
                if (!gnss::fleet_plan::owner_chain_prn(e.owner, p.chain, p.prn))
                    return;
                p.freq_id = fid;
                p.held = e.held_s > 0.0;
                p.coh = e.coh;
                p.power = e.power;
                p.held_s = e.held_s;
                p.t_utc = e.t_utc;
                std::copy(e.los, e.los + 3, p.los);
                std::copy(e.los_rate, e.los_rate + 3, p.los_rate);
                p.q.assign(e.q.begin(), e.q.begin() + e.n);
                r.entries.push_back(std::move(p));
            });
    const size_t used =
        gnss::fleet_plan::pack_report(r, frame, (size_t)report_buf->frame_size, dropped);
    std::memset(frame + used, 0, (size_t)report_buf->frame_size - used);
    return used;
}

void GnssN2Project::turn_lane(Scratch& w, LaneCand& c, double t_utc, double f_hz) {
    const double* r = c.los_rate;
    if (!(c.t_utc > 0.0) || std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) <= LANE_RESTEER_RATE)
        return;
    w.lane_sh.resize(e2a.size());
    if (!gnss::lane_turn(geo, c.los, r, c.t_utc, t_utc, f_hz, w.lane_sh.data()))
        return;
    for (size_t el = 0; el < e2a.size(); ++el) {
        const int a = e2a[el];
        if (a < 0)
            continue;
        const cd s(w.lane_sh[el].real(), w.lane_sh[el].imag());
        c.v[(size_t)a] *= lane_conj ? std::conj(s) : s;
    }
}

void GnssN2Project::take_plan() {
    std::lock_guard<std::mutex> lk(plan_mtx);
    if (!plan_pending_set)
        return;
    plan = std::move(plan_pending);
    plan_pending = gnss::LanePlan();
    plan_pending_set = false;
    plan_t = Telescope::instance().to_time_ns((uint64_t)plan.seq) * 1e-9;
    ++plans_taken;
    // Its lanes by channel, and every channel due: build_plan takes a few per frame.
    for (std::vector<int>& ch : plan_by_ch)
        ch.clear();
    for (size_t li = 0; li < plan.lanes.size(); ++li) {
        const auto fit = plan_f_of_fid.find(plan.lanes[li].freq_id);
        if (fit != plan_f_of_fid.end())
            plan_by_ch[(size_t)fit->second].push_back((int)li);
    }
    if (plan_chans.size() != plan_f_of_fid.size()) {
        plan_chans.clear();
        for (const auto& kv : plan_f_of_fid)
            plan_chans.push_back(kv.second);
    }
    plan_due = plan_chans.size();
}

void GnssN2Project::build_plan(double t_utc, double now_s) {
    const int n = (int)stations.size();
    const int n_e = (int)tracker_stations.size();
    const double* inst =
        inst_delay_s.size() == (size_t)n_e && !lane_inst_phase ? inst_delay_s.data() : nullptr;
    // A share of the channels per frame, so that no frame pays for a whole plan: evaluating
    // every lane at once takes about half a frame. A channel keeps the last plan's lanes
    // until its turn, at most PLAN_BUILD_FRAMES frames.
    // The channels go round in turn, so plans that come faster than that still reach each one.
    const size_t share = (plan_chans.size() + PLAN_BUILD_FRAMES - 1) / PLAN_BUILD_FRAMES;
    const size_t n_now = std::min(plan_due, share);
    std::vector<int> chans(n_now);
    for (size_t i = 0; i < n_now; ++i)
        chans[i] = plan_chans[(plan_next + i) % plan_chans.size()];
    plan_next = (plan_next + n_now) % std::max<size_t>(1, plan_chans.size());
    plan_due -= n_now;
    // The board's lanes the plan names on this GPU, by (channel, chain, PRN).
    std::map<std::tuple<int, std::string, int>, gnss::ProjEntry> own;
    std::set<int> own_fids;
    for (const int f : chans)
        for (const int li : plan_by_ch[(size_t)f]) {
            const gnss::PlanLane& l = plan.lanes[(size_t)li];
            for (int s = 0; s < l.n_src; ++s)
                if (l.src[s].remote < 0)
                    own_fids.insert(l.src[s].freq_id);
        }
    for (const int fid : own_fids)
        gnss::ProjBoard::instance().for_each(
            board_group, fid, unique_name, now_s, lane_max_age_s, [&](const gnss::ProjEntry& e) {
                std::string chain;
                int prn = 0;
                if (e.src == 2 && !e.xfer && e.k >= 1 && e.n == n_e && e.q.size() >= (size_t)e.n
                    && gnss::fleet_plan::owner_chain_prn(e.owner, chain, prn))
                    own[std::make_tuple(fid, chain, prn)] = e;
            });
    std::vector<cd> va((size_t)n), vb((size_t)n);
    fleet_tmp.resize((size_t)n_e);
    for (const int f : chans) {
        std::vector<PlanVec>& out = plan_v[(size_t)f];
        out.clear();
        plan_has[(size_t)f].clear();
        for (const int li : plan_by_ch[(size_t)f]) {
            const gnss::PlanLane& l = plan.lanes[(size_t)li];
            const cd* uf = lane_inst_phase ? inst_u_row(l.freq_id) : nullptr;
            PlanVec pv;
            pv.chain = l.chain;
            pv.prn = l.prn;
            pv.t_utc = t_utc;
            int n_ok = 0, d[2] = {0, 0};
            for (int s = 0; s < l.n_src; ++s) {
                const gnss::PlanSource& src = l.src[s];
                double coh, power, t_src, los_t[3];
                const double *los, *los_rate;
                const std::complex<float>* q;
                bool held;
                if (src.remote < 0) {
                    const auto it = own.find(std::make_tuple(src.freq_id, l.chain, l.prn));
                    if (it == own.end())
                        continue; // the board no longer holds it
                    const gnss::ProjEntry& e = it->second;
                    coh = e.coh, power = e.power, t_src = e.t_utc, held = e.held_s > 0.0;
                    los = e.los, los_rate = e.los_rate, q = e.q.data();
                } else {
                    const gnss::PlanEntry& e = plan.remote[(size_t)src.remote];
                    coh = e.coh, power = e.power, t_src = e.t_utc, held = e.held;
                    los = e.los, los_rate = e.los_rate, q = e.q.data();
                }
                if (!gnss::fleet_plan::source_on_channel(src.freq_id, t_src, los, los_rate, q, geo,
                                                         l.freq_id, t_utc, fleet_sh,
                                                         fleet_tmp.data(), los_t))
                    continue;
                const double df = (l.freq_id - src.freq_id) * gnss::fleet_plan::CHANNEL_HZ;
                const cd* us = lane_inst_phase ? inst_u_row(src.freq_id) : nullptr;
                std::vector<cd>& v = n_ok ? vb : va;
                std::fill(v.begin(), v.end(), cd(0.0, 0.0));
                for (int el = 0; el < n_e; ++el) {
                    const int a = e2a[(size_t)el];
                    if (a < 0)
                        continue;
                    cd x = fleet_tmp[(size_t)el];
                    if (inst)
                        x *= std::polar(1.0, 2.0 * M_PI * df * inst[el]);
                    v[(size_t)a] = lane_conj ? std::conj(x) : x;
                    if (us)
                        v[(size_t)a] *= uf[el] * std::conj(us[el]);
                }
                // The nearer source's numbers and track stand for the lane.
                d[n_ok] = std::abs(l.freq_id - src.freq_id);
                if (n_ok == 0 || d[1] < d[0]) {
                    pv.power = power;
                    pv.coh = coh;
                    pv.fid_src = src.freq_id;
                    std::copy(los_t, los_t + 3, pv.los);
                    std::copy(los_rate, los_rate + 3, pv.los_rate);
                }
                pv.held = (n_ok ? pv.held : false) || held;
                ++n_ok;
            }
            if (n_ok == 0)
                continue;
            if (n_ok == 2)
                gnss::fleet_plan::mix_sources(n, va.data(), vb.data(), d[0], d[1], va.data());
            pv.v = va;
            out.push_back(std::move(pv));
            plan_has[(size_t)f].insert({l.chain, l.prn});
        }
        std::sort(out.begin(), out.end(),
                  [](const PlanVec& a, const PlanVec& b) { return a.power > b.power; });
    }
}

void GnssN2Project::get_lanes_callback(kotekan::connectionInstance& conn) {
    // Per owner, the measured entry of best coherence on this GPU's board (its live channels
    // and lane_serve_freq_ids), with its track; the transfers are left out. freq_ids and
    // live_ch are read only once labelled_pub is set.
    nlohmann::json out;
    const bool ready = labelled_pub.load();
    out["ready"] = ready;
    out["n"] = (int)tracker_stations.size();
    nlohmann::json lanes_j = nlohmann::json::array();
    if (ready) {
        const double now_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
                .count();
        std::map<std::string, std::pair<int, gnss::ProjEntry>> best;
        std::vector<int> fids = lane_serve_freq_ids;
        for (int f = 0; f < num_local_freq; ++f)
            if (live_ch[f])
                fids.push_back(freq_ids[f]);
        for (const int fid : fids) {
            gnss::ProjBoard::instance().for_each(
                board_group, fid, unique_name, now_s, lane_max_age_s,
                [&](const gnss::ProjEntry& e) {
                    if (e.src != 2 || e.xfer || e.k < 1 || (size_t)e.n != tracker_stations.size()
                        || e.q.size() < (size_t)e.n
                        || (e.los[0] == 0.0 && e.los[1] == 0.0 && e.los[2] == 0.0))
                        return;
                    auto it = best.find(e.owner);
                    if (it == best.end())
                        best.emplace(e.owner, std::make_pair(fid, e));
                    else if (e.coh > it->second.second.coh)
                        it->second = std::make_pair(fid, e);
                });
        }
        for (const auto& [owner, fe] : best) {
            const gnss::ProjEntry& e = fe.second;
            nlohmann::json q = nlohmann::json::array();
            for (int i = 0; i < e.n; ++i)
                q.push_back({e.q[(size_t)i].real(), e.q[(size_t)i].imag()});
            lanes_j.push_back({{"owner", owner},
                               {"freq_id", fe.first},
                               {"t_utc", e.t_utc},
                               {"los", {e.los[0], e.los[1], e.los[2]}},
                               {"los_rate", {e.los_rate[0], e.los_rate[1], e.los_rate[2]}},
                               {"coh", e.coh},
                               {"power", e.power},
                               {"q", q}});
        }
    }
    out["lanes"] = lanes_j;
    if (lane_model_measure_every > 0) {
        nlohmann::json model_j = nlohmann::json::array();
        std::lock_guard<std::mutex> ls(model_stat_mtx);
        for (size_t s = 0; s < model_stat_name.size(); ++s)
            model_j.push_back(
                {{"name", model_stat_name[s]}, {"n", model_stat_n[s]}, {"z2", model_stat_z2[s]}});
        out["model"] = model_j;
    }
    conn.send_json_reply(out);
}

void GnssN2Project::set_lanes_callback(kotekan::connectionInstance& conn, nlohmann::json& request) {
    // docs/CHORD_FLEET_LANES.md: the relay's whole set, staged for main_thread.
    const int n_e = (int)tracker_stations.size();
    std::vector<gnss::FleetLane> in;
    std::vector<double> inst;
    bool inst_given = false;
    gnss::InstPhaseTable tab;
    bool tab_given = false;
    std::vector<gnss::FleetLane> prot;
    bool prot_given = false;
    std::vector<gnss::FleetLane> model;
    bool model_given = false;
    try {
        auto di = request.find("inst_delay_ns");
        if (di != request.end()) {
            if (!di->is_array())
                throw std::runtime_error("'inst_delay_ns' must be an array");
            inst_given = true;
            if (!di->empty()) {
                if ((int)di->size() != n_e)
                    throw std::runtime_error("'inst_delay_ns' length != tracker elements");
                inst.reserve((size_t)n_e);
                for (auto& x : *di)
                    inst.push_back(x.get<double>() * 1e-9);
            }
        }
        // The instrumental phase table: {} clears it.
        auto ip = request.find("inst_phase");
        if (ip != request.end()) {
            if (!ip->is_object())
                throw std::runtime_error("'inst_phase' must be an object");
            tab_given = true;
            if (!ip->empty()) {
                if (!ip->at("made_frame0").is_number_integer())
                    throw std::runtime_error("'inst_phase' made_frame0 must be an integer");
                tab.made_frame0 = ip->at("made_frame0").get<int64_t>();
                auto& fids = ip->at("fids");
                auto& rows = ip->at("phase_deg");
                if (!fids.is_array() || !rows.is_array() || fids.empty()
                    || fids.size() != rows.size())
                    throw std::runtime_error("'inst_phase' needs a phase_deg row per fid");
                tab.n = n_e;
                for (auto& x : fids) {
                    if (!x.is_number_integer()
                        || (!tab.fids.empty() && x.get<int>() <= tab.fids.back()))
                        throw std::runtime_error("'inst_phase' fids must be ascending integers");
                    tab.fids.push_back(x.get<int>());
                }
                tab.phase.reserve(rows.size() * (size_t)n_e);
                for (auto& r : rows) {
                    if (!r.is_array() || (int)r.size() != n_e)
                        throw std::runtime_error("'inst_phase' row length != tracker elements");
                    for (auto& x : r) {
                        if (!x.is_null() && !x.is_number())
                            throw std::runtime_error("'inst_phase' phases must be numbers or null");
                        tab.phase.push_back(x.is_null() ? std::nan("")
                                                        : x.get<double>() * M_PI / 180.0);
                    }
                }
            }
        }
        // lane_protect's sources: [] clears them, absent keeps them.
        auto pj = request.find("protect");
        if (pj != request.end()) {
            if (!pj->is_array())
                throw std::runtime_error("'protect' must be an array");
            prot_given = true;
            for (auto& j : *pj) {
                gnss::FleetLane S;
                S.id = j.value("name", std::string());
                S.t_utc = j.value("t_utc", 0.0);
                auto& los = j.at("los");
                auto& rate = j.at("los_rate");
                if (!los.is_array() || los.size() != 3 || !rate.is_array() || rate.size() != 3)
                    throw std::runtime_error("'protect' los and los_rate must be [E, N, U]");
                for (int i = 0; i < 3; ++i) {
                    S.los[i] = los[i].get<double>();
                    S.los_rate[i] = rate[i].get<double>();
                }
                prot.push_back(std::move(S));
            }
        }
        // lane_model's sources: [] clears them, absent keeps them.
        auto mj = request.find("model");
        if (mj != request.end()) {
            if (!mj->is_array())
                throw std::runtime_error("'model' must be an array");
            model_given = true;
            for (auto& j : *mj) {
                gnss::FleetLane S;
                S.id = j.value("name", std::string());
                S.t_utc = j.value("t_utc", 0.0);
                S.apply = j.value("apply", true);
                auto& los = j.at("los");
                auto& rate = j.at("los_rate");
                if (!los.is_array() || los.size() != 3 || !rate.is_array() || rate.size() != 3)
                    throw std::runtime_error("'model' los and los_rate must be [E, N, U]");
                for (int i = 0; i < 3; ++i) {
                    S.los[i] = los[i].get<double>();
                    S.los_rate[i] = rate[i].get<double>();
                }
                for (auto& r : j.at("fids")) {
                    if (!r.is_array() || r.size() != 2)
                        throw std::runtime_error("each of a model's 'fids' must be [lo, hi]");
                    S.fids.emplace_back(r[0].get<int>(), r[1].get<int>());
                }
                auto g = j.find("g");
                if (g != j.end()) {
                    if (!g->is_array() || (int)g->size() != n_e)
                        throw std::runtime_error("a model's 'g' length != tracker elements");
                    for (auto& x : *g) {
                        if (!x.is_array() || x.size() != 2)
                            throw std::runtime_error("each of a model's 'g' must be [re, im]");
                        S.q.emplace_back(x[0].get<double>(), x[1].get<double>());
                    }
                }
                model.push_back(std::move(S));
            }
        }
        auto& arr = request.at("lanes");
        if (!arr.is_array())
            throw std::runtime_error("'lanes' must be an array");
        in.reserve(arr.size());
        for (auto& j : arr) {
            gnss::FleetLane L;
            L.id = j.value("id", std::string());
            L.f_src_hz = j.at("f_src_hz").get<double>();
            L.t_utc = j.value("t_utc", 0.0);
            L.coh = j.value("coh", 0.0);
            L.power = j.value("power", 0.0);
            auto& los = j.at("los");
            auto& rate = j.at("los_rate");
            if (!los.is_array() || los.size() != 3 || !rate.is_array() || rate.size() != 3)
                throw std::runtime_error("'los' and 'los_rate' must be [E, N, U]");
            for (int i = 0; i < 3; ++i) {
                L.los[i] = los[i].get<double>();
                L.los_rate[i] = rate[i].get<double>();
            }
            for (auto& r : j.at("fids")) {
                if (!r.is_array() || r.size() != 2)
                    throw std::runtime_error("each of 'fids' must be [lo, hi]");
                L.fids.emplace_back(r[0].get<int>(), r[1].get<int>());
            }
            auto& q = j.at("q");
            if (!q.is_array() || (int)q.size() != n_e)
                throw std::runtime_error("'q' length != tracker elements");
            L.q.reserve((size_t)n_e);
            for (auto& x : q) {
                if (!x.is_array() || x.size() != 2)
                    throw std::runtime_error("each of 'q' must be [re, im]");
                L.q.emplace_back(x[0].get<double>(), x[1].get<double>());
            }
            in.push_back(std::move(L));
        }
    } catch (const std::exception& ex) {
        conn.send_error(std::string("set_lanes: ") + ex.what(),
                        kotekan::HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    const int n_in = (int)in.size();
    {
        std::lock_guard<std::mutex> lk(fleet_mtx);
        fleet_pending.swap(in);
        fleet_pending_set = true;
        if (inst_given) {
            inst_pending.swap(inst);
            inst_pending_set = true;
        }
        if (tab_given) {
            inst_phase_pending = std::move(tab);
            inst_phase_pending_set = true;
        }
        if (prot_given) {
            protect_pending.swap(prot);
            protect_pending_set = true;
        }
        if (model_given) {
            model_pending.swap(model);
            model_pending_set = true;
        }
    }
    conn.send_json_reply(nlohmann::json{{"lanes", n_in}, {"ready", labelled_pub.load()}});
}

void GnssN2Project::label(const std::vector<int>& cf, int n_chan) {
    // A frame with fewer channels than num_local_freq (gpu: the comb's live slots) leaves the
    // last places unnamed (-1): never live, never on the eigen path.
    if ((int)cf.size() == n_chan)
        for (int f = 0; f < num_local_freq; ++f)
            freq_ids[f] = f < n_chan ? cf[f] : -1;
    else if (gpu)
        FATAL_ERROR("GnssN2Project: {:s} names {:d} coarse frequencies for {:d} slots",
                    in_buf->buffer_name, (int)cf.size(), n_chan);
    std::string err;
    gnss::ChainComb c = gnss::plan_chain_comb(live_freq_ids, cf, err, num_local_freq);
    if (!err.empty())
        FATAL_ERROR("GnssN2Project: live_freq_ids: {:s}", err);
    // lane_serve_freq_ids over the whole band: the channels of this GPU's comb.
    if (lane_serve_max >= 0) {
        const std::vector<int> combs = gnss::CombWatch::combs(cf);
        std::vector<int> serve;
        for (int f : lane_serve_freq_ids)
            if (std::binary_search(combs.begin(), combs.end(), f % 16))
                serve.push_back(f);
        if ((int)serve.size() > lane_serve_max)
            FATAL_ERROR("GnssN2Project: {:d} of lane_serve_freq_ids on this comb, more than "
                        "lane_serve_freq_ids_max {:d}",
                        (int)serve.size(), lane_serve_max);
        lane_serve_freq_ids = serve;
    }
    std::lock_guard<std::mutex> lk(comb_mtx);
    comb_watch.plan(cf);
    comb_live = std::move(c);
}

void GnssN2Project::main_thread() {
    frameID in_id(in_buf);
    frameID out_id(gpu ? in_buf : out_buf); // no output with gpu
    const int n = (int)stations.size();
    const size_t per_freq = layout.per_freq();
    const size_t per_int = per_freq * (size_t)num_local_freq; // words per integration
    for (Scratch& w : work) {
        w.V.assign((size_t)n * n, cd(0.0, 0.0));
        w.q.assign((size_t)k_max * n, cd(0.0, 0.0));
        w.X.assign((size_t)n * others.size(), cd(0.0, 0.0));
    }
    freq_ids.assign((size_t)num_local_freq, 0);
    for (int f = 0; f < num_local_freq; ++f)
        freq_ids[f] = f;
    bool labelled = false;

    auto& g_k = Metrics::instance().add_gauge("kotekan_gnss_n2project_k", unique_name, {"freq_id"});
    auto& g_lam = Metrics::instance().add_gauge("kotekan_gnss_n2project_lambda0_rel", unique_name,
                                                {"freq_id"});
    auto& g_frac =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_frac0", unique_name, {"freq_id"});
    auto& g_null =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_null_db", unique_name, {"freq_id"});
    auto& g_pr =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_pr0", unique_name, {"freq_id"});
    auto& c_frames =
        Metrics::instance().add_counter("kotekan_gnss_n2project_frames_total", unique_name);
    auto& c_proj = Metrics::instance().add_counter(
        "kotekan_gnss_n2project_projected_channel_frames_total", unique_name);
    auto& g_lane_k =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_k", unique_name, {"freq_id"});
    auto& g_lane_rqc = Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_rq_conj_db",
                                                     unique_name, {"freq_id"});
    auto& g_lane_rqr = Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_rq_raw_db",
                                                     unique_name, {"freq_id"});
    auto& g_auto_raw = Metrics::instance().add_gauge("kotekan_gnss_n2project_auto_raw_db",
                                                     unique_name, {"freq_id"});
    auto& g_auto_proj = Metrics::instance().add_gauge("kotekan_gnss_n2project_auto_proj_db",
                                                      unique_name, {"freq_id"});
    auto& g_noise_frac = Metrics::instance().add_gauge("kotekan_gnss_n2project_noise_frac",
                                                       unique_name, {"freq_id"});
    auto& g_noise_xpol = Metrics::instance().add_gauge("kotekan_gnss_n2project_noise_xpol",
                                                       unique_name, {"freq_id"});
    auto& g_lane_used =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_directions_used", unique_name);
    auto& g_lane_dup = Metrics::instance().add_gauge(
        "kotekan_gnss_n2project_lane_directions_duplicate", unique_name);
    auto& g_fleet_k = Metrics::instance().add_gauge("kotekan_gnss_n2project_fleet_lane_k",
                                                    unique_name, {"freq_id"});
    auto& g_held_k = Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_held_k",
                                                   unique_name, {"freq_id"});
    auto& g_plan_lanes =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_plan_lanes", unique_name);
    auto& g_plan_age =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_plan_age_s", unique_name);
    auto& c_plan_replaced = Metrics::instance().add_counter(
        "kotekan_gnss_n2project_lane_plan_replaced_total", unique_name);
    auto& c_plan_stale = Metrics::instance().add_counter(
        "kotekan_gnss_n2project_lane_plan_stale_frames_total", unique_name);
    auto& c_report_drop = Metrics::instance().add_counter(
        "kotekan_gnss_n2project_lane_report_dropped_total", unique_name);
    auto& g_report_lanes =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_report_lanes", unique_name);
    if (plan_buf) {
        c_plan_stale.inc(0); // served from the start
        c_plan_replaced.inc(0);
    }
    if (report_buf)
        c_report_drop.inc(0);
    auto& g_ranked = Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_ranked",
                                                   unique_name, {"freq_id"});
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* g_inch_k = nullptr;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* g_prot_k = nullptr;
    if (lane_inchannel)
        g_inch_k = &Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_inchannel_k",
                                                  unique_name, {"freq_id"});
    if (lane_protect)
        g_prot_k = &Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_protect_dirs",
                                                  unique_name, {"freq_id"});
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* g_model_k = nullptr;
    if (lane_model)
        g_model_k = &Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_model_k",
                                                   unique_name, {"freq_id"});
    auto& g_lane_sats =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_sats", unique_name, {"freq_id"});
    auto& g_lane_demand = Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_demand_k",
                                                        unique_name, {"freq_id"});
    auto& g_lane_cut = Metrics::instance().add_gauge("kotekan_gnss_n2project_lane_sats_cut",
                                                     unique_name, {"freq_id"});
    auto& g_fleet_lanes =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_fleet_lanes", unique_name);
    auto& g_fleet_age =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_fleet_lane_age_s", unique_name);
    auto& g_inst_knots =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_inst_phase_knots", unique_name);
    auto& g_inst_age =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_inst_phase_age_s", unique_name);
    auto& c_dump_drop = Metrics::instance().add_counter(
        "kotekan_gnss_n2project_lane_dump_dropped_total", unique_name);
    auto& c_meas_drop = Metrics::instance().add_counter(
        "kotekan_gnss_n2project_lane_meas_dropped_total", unique_name);
    auto& c_meas_rec = Metrics::instance().add_counter(
        "kotekan_gnss_n2project_lane_meas_records_total", unique_name);
    auto& g_frame_ms =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_frame_ms", unique_name);
    auto& g_phase =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_phase_ms", unique_name, {"phase"});
    auto& g_masked =
        Metrics::instance().add_gauge("kotekan_gnss_n2project_masked_stations", unique_name);
    auto& c_basis_drop =
        Metrics::instance().add_counter("kotekan_gnss_n2project_basis_dropped_total", unique_name);
    if (gpu)
        c_basis_drop.inc(0); // served from the start

    const double tick_s = Telescope::instance().seq_length_nsec() * 1e-9;
    int64_t prev_seq = -1;
    double since_metric = 1e9;
    uint64_t frame_count = 0;
    // Lane dump: the first frame of each block of whole frames, the same frames on every node.
    const int64_t dump_period_seq =
        std::max<int64_t>(1, std::llround(lane_dump_period_s / (samples_per_data_set * tick_s)))
        * samples_per_data_set;
    int64_t dump_block = -1;
    int dump_id = 0;
    int basis_id = 0;
    // Measured lanes waiting for a frame, and the steady time of the first
    std::vector<uint8_t> meas_stage;
    double meas_t0 = 0.0;
    int meas_id = 0;
    // The plan's report: the same frames on every node, as the dump's.
    const int64_t report_period_seq =
        std::max<int64_t>(1, std::llround(lane_report_period_s / (samples_per_data_set * tick_s)))
        * samples_per_data_set;
    int64_t report_block = -1;
    int report_id = 0;
    double plan_warned_s = 0.0;
    std::thread plan_thread;
    if (plan_buf)
        plan_thread = std::thread(&GnssN2Project::plan_reader, this);
    // The time from the empty output frame to the frame's end, per metric period and in all
    double busy_s = 0.0, busy_all_s = 0.0, loop_s = 0.0;
    int busy_frames = 0;

    while (!stop_thread) {
        const int32_t* in = (const int32_t*)in_buf->wait_for_full_frame(unique_name, in_id);
        if (in == nullptr)
            break;
        int32_t* out = nullptr;
        // With gpu, the live-block frame: the raw channels (in), the projected ones (proj) and
        // the k each was projected with (k_app).
        const int32_t* proj = nullptr;
        const int32_t* k_app = nullptr;
        if (gpu) {
            const uint8_t* h = (const uint8_t*)in;
            int32_t hh[4];
            std::memcpy(hh, h + 16, sizeof(hh));
            // The slots are the comb's live channels: at most num_local_freq, the same on every
            // frame.
            if (hh[0] != gnss_n2proj::LIVE_VERSION || hh[1] < 1 || hh[1] > num_local_freq
                || (n_slots > 0 && hh[1] != n_slots) || hh[2] != (int32_t)per_freq
                || hh[3] != gnss_n2proj::LIVE_MAGIC)
                FATAL_ERROR("GnssN2Project: {:s} holds a live-block frame of version {:d}, {:d} "
                            "channels of {:d} words; expected version {:d}, {:d} of {:d}",
                            in_buf->buffer_name, hh[0], hh[1], hh[2], gnss_n2proj::LIVE_VERSION,
                            n_slots > 0 ? n_slots : num_local_freq, (int)per_freq);
            n_slots = hh[1];
            k_app = (const int32_t*)(h + 64);
            in = (const int32_t*)(h + gnss_n2proj::live_head_bytes(n_slots));
            proj = in + (size_t)n_slots * per_freq;
        } else {
            out = (int32_t*)out_buf->wait_for_empty_frame(unique_name, out_id);
            if (out == nullptr)
                break;
        }
        const auto t_start = std::chrono::steady_clock::now();
        // The workers copy the channels below; this is whatever follows them in the frame.
        const size_t body = (size_t)n_integrations * per_int * sizeof(int32_t);
        if (!gpu && (size_t)in_buf->frame_size > body)
            std::memcpy((uint8_t*)out + body, (const uint8_t*)in + body, in_buf->frame_size - body);
        // Frame spacing from the sequence numbers, so a dropped frame lengthens dt; freq_id
        // labels from the first frame that carries them.
        double dt = samples_per_data_set * tick_s;
        const auto meta = std::dynamic_pointer_cast<chordMetadata>(in_buf->get_metadata(in_id));
        if (meta) {
            const int64_t seq = meta->get_fpga_seq_num();
            if (prev_seq >= 0 && seq > prev_seq)
                dt = (double)(seq - prev_seq) * tick_s;
            prev_seq = seq;
            if (meta->has_coarse_freq()) {
                const std::vector<int> cf = meta->get_coarse_freq();
                if (!labelled) {
                    label(cf, gpu ? n_slots : num_local_freq);
                    labelled = true;
                } else if (comb_watch.changed(cf)) {
                    FATAL_ERROR("{:s}", comb_watch.change_message(unique_name, cf));
                }
            }
        }
        // The mask of the frame this one's basis is applied to: with gpu, the next.
        if (meta)
            take_bad_inputs(meta->get_fpga_seq_num() + (gpu ? samples_per_data_set : 0));
        else
            take_bad_inputs(INT64_MAX); // no clock: every update at once
        g_masked.set((double)masked_at.size());
        // mean_auto over the stations not masked (their rows are zero)
        const double auto_scale = (double)n / (n - (int)masked_at.size());
        const bool reseed = std::count(unmasked_now.begin(), unmasked_now.end(), 1) > 0;
        if (!live_ch_resolved) {
            // Absolute ids need the labels, so the first frame must carry them.
            if (!labelled)
                FATAL_ERROR("live_freq_ids needs the coarse frequencies in {:s}'s metadata",
                            in_buf->buffer_name);
            std::vector<int> wanted(live_freq_ids);
            std::sort(wanted.begin(), wanted.end());
            int n_live_ch = 0;
            for (int f = 0; f < num_local_freq; ++f) {
                live_ch[f] = std::binary_search(wanted.begin(), wanted.end(), freq_ids[f]) ? 1 : 0;
                n_live_ch += live_ch[f];
            }
            std::vector<int> eig(eigen_freq_ids);
            std::sort(eig.begin(), eig.end());
            int n_eig = 0;
            for (int f = 0; f < num_local_freq; ++f) {
                eigen_ch[f] = freq_ids[f] < 0                                           ? 0
                              : eigen_channels == "all"                                 ? 1
                              : eigen_channels == "live"                                ? live_ch[f]
                              : std::binary_search(eig.begin(), eig.end(), freq_ids[f]) ? 1
                                                                                        : 0;
                n_eig += eigen_ch[f];
            }
            live_ch_resolved = true;
            labelled_pub.store(true);
            for (int f = 0; f < num_local_freq; ++f)
                if (live_ch[f])
                    plan_f_of_fid[freq_ids[f]] = f;
            if (plan_buf) {
                // What this GPU wants: the configured ranges on the channels it holds.
                std::set<std::pair<std::string, int>> pairs;
                for (const auto& kv : plan_f_of_fid)
                    for (const PlanRange& r : plan_want_ranges)
                        if (r.lo <= kv.first && kv.first <= r.hi)
                            pairs.insert({r.chain, kv.first});
                for (const auto& p : pairs)
                    plan_wants.push_back({p.first, p.second});
                INFO("GnssN2Project: fleet lane plan: {:d} (chain, channel) wanted on this GPU's "
                     "{:d} live channels",
                     (int)plan_wants.size(), (int)plan_f_of_fid.size());
            }
            if (report_buf
                && (size_t)report_buf->frame_size < gnss::fleet_plan::report_bytes(
                       (int)tracker_stations.size(), 1, plan_wants.size()))
                FATAL_ERROR("GnssN2Project: {:s}'s frame does not hold the {:d} wants and a lane",
                            report_buf->buffer_name, (int)plan_wants.size());
            INFO("GnssN2Project: live writes restricted to {:d} of {:d} channels, the eigen "
                 "path on {:d}",
                 n_live_ch, num_local_freq, n_eig);
            if (n_live_ch == 0)
                WARN("GnssN2Project: none of the {:d} live_freq_ids is on this GPU: it writes "
                     "nothing here",
                     (int)live_freq_ids.size());
            if (dump_buf && n_live_ch > dump_slots)
                FATAL_ERROR("GnssN2Project: {:s} holds {:d} channel slots of {:d} bytes, fewer "
                            "than the {:d} live channels",
                            dump_buf->buffer_name, dump_slots, (int)dump_slot_bytes, n_live_ch);
            live_slot.assign(num_local_freq, -1);
            for (int f = 0; f < num_local_freq; ++f)
                if (live_ch[f])
                    live_slot[f] = live_slots++;
            if (basis_buf) {
                const size_t need =
                    basis_head_bytes + (size_t)n_integrations * live_slots * basis_slot_bytes;
                if ((size_t)basis_buf->frame_size < need)
                    FATAL_ERROR("GnssN2Project: {:s} frames hold {:d} bytes; the basis of {:d} "
                                "live channels needs {:d}",
                                basis_buf->buffer_name, (int)basis_buf->frame_size, live_slots,
                                (int)need);
            }
        }
        const double dt_int = dt / n_integrations;
        const double nm_alpha = noise_model ? 1.0 - std::exp(-dt_int / noise_model_tau_s) : 0.0;
        const bool solve_now = (frame_count % (uint64_t)solve_every) == 0;
        // The frame the gauges are updated after: null_db and the lanes' Rayleigh quotients
        // are evaluated on it alone.
        const bool gauge_now = since_metric + dt >= metric_period_s;
        const double now_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
                .count();
        // The frame's own time, the data clock; 0 without metadata.
        double t_frame = 0.0;
        if (use_lanes && meta)
            t_frame = Telescope::instance().to_time_ns((uint64_t)meta->get_fpga_seq_num()) * 1e-9;
        if (use_lanes) {
            take_fleet(now_s);
            // The workers read inst_u and add nothing to it.
            if (lane_inst_phase && inst_u_stale) {
                inst_u.clear();
                for (int f = 0; f < num_local_freq; ++f)
                    if (live_ch[f])
                        inst_u_row(freq_ids[f]);
                inst_u_stale = false;
            }
            // With a plan buffer the carried lanes are the plan's: a relay's are not used.
            fleet_on = !plan_buf && !fleet.empty() && now_s - fleet_t_rx <= fleet_lane_max_age_s;
            protect_on = lane_protect && !protect_src.empty()
                         && now_s - protect_t_rx <= fleet_lane_max_age_s;
            model_on =
                lane_model && !model_src.empty() && now_s - model_t_rx <= fleet_lane_max_age_s;
            if (fleet_on || protect_on || model_on) {
                // The tracks are evaluated at the frame's own time.
                double t_utc = t_frame;
                if (!(t_utc > 0.0))
                    t_utc = std::chrono::duration<double>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();
                if (fleet_t_built <= 0.0 || t_utc - fleet_t_built >= fleet_lane_rebuild_s)
                    build_fleet(t_utc);
            }
        }
        if (plan_buf) {
            take_plan();
            // The plan's age is on the data clock: the frame it answers against this one.
            plan_on = plan_t > 0.0 && t_frame > 0.0 && t_frame - plan_t <= lane_plan_max_age_s;
            if (plan_on) {
                if (plan_due > 0)
                    build_plan(t_frame, now_s);
            } else {
                c_plan_stale.inc();
                ++plan_stale_frames;
                if (now_s - plan_warned_s >= 60.0) {
                    plan_warned_s = now_s;
                    WARN("GnssN2Project: no lane plan younger than {:.1f} s (the last answers a "
                         "frame {:.1f} s old): the carried channels have no lanes",
                         lane_plan_max_age_s, plan_t > 0.0 ? t_frame - plan_t : -1.0);
                }
            }
        }
        if (report_buf) {
            if (meta && meta->get_fpga_seq_num() / report_period_seq != report_block) {
                // The report never waits: a full buffer drops it.
                const int64_t seq = meta->get_fpga_seq_num();
                report_block = seq / report_period_seq;
                if (report_buf->is_frame_empty(report_id)) {
                    uint8_t* fr = report_buf->wait_for_empty_frame(unique_name, report_id);
                    if (fr == nullptr)
                        break;
                    size_t dropped = 0;
                    const size_t used = write_report(fr, seq, t_frame, now_s, dropped);
                    g_report_lanes.set(
                        used > 0 ? (double)((used - gnss::fleet_plan::REPORT_HEADER
                                             - plan_wants.size() * gnss::fleet_plan::WANT_BYTES)
                                            / gnss::fleet_plan::entry_bytes(
                                                (int)tracker_stations.size()))
                                 : 0.0);
                    if (dropped > 0)
                        c_report_drop.inc((double)dropped);
                    report_buf->allocate_new_metadata_object(report_id);
                    report_buf->mark_frame_full(unique_name, report_id);
                    report_id = (report_id + 1) % report_buf->num_frames;
                    ++reports_written;
                } else
                    c_report_drop.inc();
            }
        }
        // The dump never waits: an empty frame now cannot block, a full buffer drops the dump.
        uint8_t* dump = nullptr;
        if (dump_buf && meta && meta->get_fpga_seq_num() / dump_period_seq != dump_block) {
            const int64_t seq = meta->get_fpga_seq_num();
            dump_block = seq / dump_period_seq;
            if (dump_buf->is_frame_empty(dump_id)) {
                dump = dump_buf->wait_for_empty_frame(unique_name, dump_id);
                if (dump == nullptr)
                    break;
                std::memset(dump, 0, dump_buf->frame_size);
                const double t_utc = Telescope::instance().to_time_ns((uint64_t)seq) * 1e-9;
                const int32_t head[6] = {
                    1, n, 0, lane_dump_max_cand, (int32_t)dump_slot_bytes, (int32_t)lane_conj};
                const int64_t frame_bytes = (int64_t)dump_buf->frame_size;
                const int32_t magic = 0x454e414c;
                std::memcpy(dump, &seq, sizeof(seq));
                std::memcpy(dump + 8, &t_utc, sizeof(t_utc));
                std::memcpy(dump + 16, head, sizeof(head));
                std::memcpy(dump + 40, &frame_bytes, sizeof(frame_bytes));
                std::memcpy(dump + 48, &magic, sizeof(magic));
            } else
                c_dump_drop.inc();
        }
        // With gpu the record goes to cudaGnssN2Project, which never waits for it: neither does
        // this stage, and a record with no empty frame is dropped.
        uint8_t* basis = nullptr;
        if (basis_buf && gpu && !basis_buf->is_frame_empty(basis_id))
            c_basis_drop.inc();
        else if (basis_buf) {
            basis = basis_buf->wait_for_empty_frame(unique_name, basis_id);
            if (basis == nullptr)
                break;
            // The frame the basis was built from; on the CPU path also the one it is applied to.
            const int64_t seq = meta ? meta->get_fpga_seq_num() : -1;
            const int32_t head[7] = {noise_model ? gnss_n2proj::BASIS_VERSION_MODEL
                                                 : gnss_n2proj::BASIS_VERSION,
                                     n,
                                     n_integrations,
                                     live_slots,
                                     basis_k,
                                     (int32_t)basis_slot_bytes,
                                     gnss_n2proj::BASIS_MAGIC};
            std::memset(basis, 0, 64);
            std::memcpy(basis, &seq, sizeof(seq));
            std::memcpy(basis + 8, head, sizeof(head));
            std::memcpy(basis + gnss_n2proj::BASIS_SRC_SEQ, &seq, sizeof(seq));
            std::memcpy(basis + 64, stations.data(), 4 * (size_t)n);
            if (noise_model) {
                std::memcpy(basis + 64 + 4 * (size_t)n, &nm_n, sizeof(nm_n));
                std::memcpy(basis + 68 + 4 * (size_t)n, nm_pairs.data(), 4 * nm_pairs.size());
            }
        }

        // lane_probe: one channel per frame, in turn.
        const int probe_ch = lane_probe ? (int)(frame_count % (uint64_t)num_local_freq) : -1;
        const double t_loop = steady_s();
        // The channels are independent: the workers take them in turn, each copying its
        // channels of the frame before writing them; the integrations of a channel stay in order.
#pragma omp parallel for schedule(dynamic) num_threads(num_workers)
        for (int f = 0; f < num_local_freq; ++f) {
#ifdef WITH_OMP
            Scratch& w = work[(size_t)omp_get_thread_num()];
#else
            Scratch& w = work[0];
#endif
            const double cpu0 = thread_cpu_s();
            w.t_lap = steady_s();
            for (int t = 0; t < n_integrations; ++t) {
                const size_t off = (size_t)t * per_int + (size_t)f * per_freq;
                if (!gpu) {
                    std::memcpy(out + off, in + off, per_freq * sizeof(int32_t));
                    lap(w, PH_PROJECT);
                }
                // A channel neither written nor on the eigen path costs nothing.
                if (!live_ch[f] && !eigen_ch[f])
                    continue;
                const int32_t* fin = in + off;
                gnss_n2proj::extract(xtab.data(), fin, n, w.V.data());
                zero_masked(w.V.data());
                mean_auto[f] = gnss_n2proj::mean_auto(n, w.V.data()) * auto_scale;
                auto_raw[f] = mean_auto[f];
                // The noise model as applied this frame: seeded from the first raw block, and
                // rounded to the record's precision so the record holds what is applied.
                const bool nm = noise_model && live_ch[f];
                const bool nm_warm = nm && nm_set[f]; // seeded before this frame
                double* nd = nm ? &nm_d[(size_t)f * n] : nullptr;
                cd* ns = nm ? &nm_s[(size_t)f * nm_n] : nullptr;
                if (nm && !nm_set[f]) {
                    for (int a = 0; a < n; ++a)
                        nd[a] = w.V[(size_t)a * n + a].real();
                    for (int p = 0; p < nm_n; ++p)
                        ns[p] = w.V[(size_t)nm_pairs[2 * p] * n + nm_pairs[2 * p + 1]];
                    nm_set[f] = 1;
                } else if (nm && reseed && t == 0) {
                    for (int a = 0; a < n; ++a)
                        if (unmasked_now[a])
                            nd[a] = w.V[(size_t)a * n + a].real();
                    for (int p = 0; p < nm_n; ++p) {
                        const int a = nm_pairs[2 * p], b = nm_pairs[2 * p + 1];
                        if ((unmasked_now[a] || unmasked_now[b]) && !masked[a] && !masked[b])
                            ns[p] = w.V[(size_t)a * n + b];
                    }
                }
                if (nm) {
                    w.nd.resize(n);
                    w.ns.resize(nm_n);
                    for (int a = 0; a < n; ++a)
                        w.nd[a] = (float)nd[a];
                    for (int p = 0; p < nm_n; ++p)
                        w.ns[p] = cd(std::complex<float>(ns[p]));
                }
                lap(w, PH_EXTRACT);
                // #190: the known directions first, on the live channels (the only ones a
                // chain publishes for); what follows sees the residual.
                int kl = 0;
                if (use_lanes && live_ch[f]) {
                    const bool dump_f = dump && t == 0;
                    if (lane_rank_min_rel > 0.0 && t == 0) {
                        const size_t un = (size_t)LANE_RANK_MODES * n;
                        gnss_n2proj::rank_step(
                            n, LANE_RANK_MODES, w.V.data(), &rank_uk[un * f], &rank_un[un * f],
                            &rank_s[(size_t)LANE_RANK_MODES * LANE_RANK_MODES * f], w.rank_y);
                        lap(w, PH_RANK);
                    }
                    // The integration's data time; with gpu the basis is applied from the next
                    // frame on, so build_lanes turns it to that frame's time instead.
                    const double t_meas = t_frame <= 0.0 ? 0.0 : t_frame + (t + 0.5) * dt_int;
                    const double t_int = t_frame <= 0.0 ? 0.0
                                         : gpu ? t_frame + 1.5 * samples_per_data_set * tick_s
                                               : t_meas;
                    kl = build_lanes(w, f, freq_ids[f], w.V.data(), now_s, t_int, gauge_now, dump_f,
                                     t == 0 && f == probe_ch);
                    if (lane_inchannel) {
                        inch_k[f] = prot_k[f] = 0;
                        if (nm_warm && kl > 0) {
                            inchannel_lanes(w, f, w.V.data(), dt_int, frame_count, t_meas);
                            kl = w.lanes.k;
                        }
                    }
                    // Each channel on one frame in lane_model_measure_every, the channels in turn
                    if (lane_model_measure_every > 0 && model_on && nm_warm && t == 0
                        && (frame_count + (uint64_t)f) % (uint64_t)lane_model_measure_every == 0)
                        measure_models(w, f, w.V.data());
                    // The record's precision, so the record is the basis applied, on either path.
                    gnss_n2proj::round_to_float(w.lanes.q.data(), (size_t)kl * n);
                    if (dump_f)
                        dump_channel(dump + 64 + (size_t)live_slot[f] * dump_slot_bytes, w, f,
                                     w.V.data());
                    lap(w, PH_RECORD);
                    if (kl > 0 && !gpu) {
                        if (nm)
                            gnss_n2proj::model_add(n, nm_n, nm_pairs.data(), w.nd.data(),
                                                   w.ns.data(), -1.0, w.V.data());
                        gnss_n2proj::project(n, kl, w.lanes.q.data(), w.V.data(), w.W, w.M);
                        if (nm)
                            gnss_n2proj::model_add(n, nm_n, nm_pairs.data(), w.nd.data(),
                                                   w.ns.data(), 1.0, w.V.data());
                        lap(w, PH_PROJECT);
                    }
                }
                lane_k[f] = kl;
                // eigen_channels list: a live channel outside it gets the lanes only.
                const bool eig = use_residual && eigen_ch[f];
                if (!eig) {
                    k_cur[f] = 0;
                    frac0[f] = lam0_rel[f] = pr0[f] = 0.0;
                }
                if (eig)
                    sub.push_cov(f, w.V.data(), dt_int);
                if (eig && solve_now) {
                    const int ks = sub.solve(f, 2);
                    // Components spread over the array, in energy order; a lone correlated
                    // pair (PR 2) is skipped and the next component judged.
                    int* use = &q_use[(size_t)f * k_max];
                    int nuse = 0;
                    int first = -1;
                    for (int j = 0; j < ks; ++j) {
                        const cd* qj = sub.q(f, j);
                        double s4 = 0.0;
                        for (int i = 0; i < n; ++i)
                            s4 += std::norm(qj[i]) * std::norm(qj[i]);
                        const double pr = s4 > 0.0 ? 1.0 / s4 : 0.0;
                        if (j == 0)
                            pr0[f] = pr;
                        if (pr >= pr_min) {
                            if (first < 0)
                                first = j;
                            use[nuse++] = j;
                        }
                    }
                    for (int j = nuse; j < k_max; ++j)
                        use[j] = -1;
                    // The trigger is judged on the first spread component: its share of the
                    // off-diagonal energy left after the ones before it, and its eigenvalue.
                    frac0[f] = first >= 0 ? sub.frac(f, first) : 0.0;
                    const double lam0 = first >= 0 ? sub.lambda(f, first) : 0.0;
                    lam0_rel[f] = mean_auto[f] > 0.0 ? lam0 / mean_auto[f] : 0.0;
                    // Hysteresis on the trigger so a threshold-grazing emitter does not
                    // flicker the rank frame by frame.
                    const double fmin = on[f] ? 0.8 * frac_first_min : frac_first_min;
                    on[f] = (first >= 0 && sub.warm(f) && frac0[f] >= fmin
                             && lam0_rel[f] >= lambda_min_rel)
                                ? 1
                                : 0;
                    k_cur[f] = on[f] ? std::min(nuse, k_max) : 0;
                }
                const int k = k_cur[f];
                if (k > 0) {
                    const int* use = &q_use[(size_t)f * k_max];
                    for (int j = 0; j < k; ++j)
                        std::copy(sub.q(f, use[j]), sub.q(f, use[j]) + n,
                                  w.q.begin() + (size_t)j * n);
                    gnss_n2proj::round_to_float(w.q.data(), (size_t)k * n);
                    gnss_n2proj::project(n, k, w.q.data(), w.V.data(), w.W, w.M);
                }
                lap(w, PH_EIGEN);
                // At most one of kl and k is nonzero: lanes+residual has no basis record.
                if (basis && live_ch[f])
                    write_basis_slot(
                        basis + basis_head_bytes
                            + ((size_t)t * live_slots + live_slot[f]) * basis_slot_bytes,
                        freq_ids[f], kl > 0 ? kl : k, kl > 0 ? w.lanes.q.data() : w.q.data(),
                        nm ? w.nd.data() : nullptr, nm ? w.ns.data() : nullptr);
                lap(w, PH_RECORD);
                // With gpu, the GPU's projected block, projected with the basis it applied.
                const bool projected = gpu ? k_app[f] > 0 : (k > 0 || kl > 0);
                if (gpu && projected) {
                    gnss_n2proj::extract(xtab.data(), proj + off, n, w.V.data());
                    zero_masked(w.V.data());
                }
                auto_proj[f] =
                    projected ? gnss_n2proj::mean_auto(n, w.V.data()) * auto_scale : auto_raw[f];
                // The model learns from the block it was applied to. With gpu that block was
                // projected with the previous frame's basis; this frame's stands in for it in
                // the step size only.
                if (nm)
                    gnss_n2proj::model_update(n, projected ? kl : 0, w.lanes.q.data(), nm_n,
                                              nm_pairs.data(), w.V.data(), nm_alpha, nd, ns, w.pd);
                lap(w, PH_PROJECTED);
                if (projected) {
                    if (eigen_ch[f])
                        nul.push_cov(f, w.V.data(), dt_int);
                    if (eigen_ch[f] && gauge_now) {
                        const int kn = nul.solve(f, 2);
                        double l1 = 0.0;
                        for (int j = 0; j < kn; ++j) {
                            const cd* qj = nul.q(f, j);
                            double s4 = 0.0;
                            for (int i = 0; i < n; ++i)
                                s4 += std::norm(qj[i]) * std::norm(qj[i]);
                            if (s4 > 0.0 && 1.0 / s4 >= pr_min) {
                                l1 = std::fabs(nul.lambda(f, j));
                                break;
                            }
                        }
                        // Reference: the first eigen component projected, else the strongest
                        // lane's Rayleigh quotient on the raw block (lane_rq, in mean autos).
                        const double l0 = k > 0
                                              ? sub.lambda(f, q_use[(size_t)f * k_max])
                                              : mean_auto[f]
                                                    * std::pow(10.0, (lane_conj ? lane_rq_conj_db[f]
                                                                                : lane_rq_raw_db[f])
                                                                         / 10.0);
                        null_db[f] =
                            (l0 > 0.0) ? 10.0 * std::log10(std::max(l1, 1e-12 * l0) / l0) : 0.0;
                    }
                    lap(w, PH_NULL);
                    if (live_ch[f] && !gpu) {
                        int32_t* fout = out + off;
                        gnss_n2proj::writeback(layout, fout, stations, w.V.data());
                        const int n_o = (int)others.size();
                        if (n_o > 0) {
                            gnss_n2proj::extract_cross(layout, fin, stations, others, w.X.data());
                            gnss_n2proj::project_cross(n, n_o, kl, w.lanes.q.data(), w.X.data(),
                                                       w.Y);
                            gnss_n2proj::project_cross(n, n_o, k, w.q.data(), w.X.data(), w.Y);
                            gnss_n2proj::writeback_cross(layout, fout, stations, others,
                                                         w.X.data());
                        }
                        lap(w, PH_PROJECT);
                    }
                    ++w.proj;
                } else {
                    null_db[f] = 0.0;
                }
            }
            w.cpu_s += thread_cpu_s() - cpu0;
        }
        loop_s += steady_s() - t_loop;
        if (reseed)
            std::fill(unmasked_now.begin(), unmasked_now.end(), 0);
        for (Scratch& w : work) {
            lane_used += w.lane_used;
            lane_dup += w.lane_dup;
            inch_used += w.inch;
            c_proj.inc(w.proj);
            if (w.plan_replaced) {
                plan_replaced += w.plan_replaced;
                c_plan_replaced.inc((double)w.plan_replaced);
            }
            w.lane_used = w.lane_dup = w.proj = w.inch = w.plan_replaced = 0;
        }
        if (lane_model_measure_every > 0) {
            const size_t n_src = model_src.size();
            std::lock_guard<std::mutex> ls(model_stat_mtx);
            if (model_z2_ch.size() == n_src * (size_t)num_local_freq
                && model_stat_z2.size() == n_src)
                for (int f = 0; f < num_local_freq; ++f)
                    for (size_t s = 0; s < n_src; ++s) {
                        const size_t i = (size_t)f * n_src + s;
                        model_stat_z2[s] += model_z2_ch[i];
                        model_stat_n[s] += model_n_ch[i];
                        model_z2_ch[i] = 0.0;
                        model_n_ch[i] = 0;
                    }
        }
        if (meas_buf) {
            for (std::vector<uint8_t>& ch : meas_ch) {
                meas_stage.insert(meas_stage.end(), ch.begin(), ch.end());
                ch.clear();
            }
            if (!meas_stage.empty() && meas_t0 <= 0.0)
                meas_t0 = now_s;
            const size_t cap =
                ((size_t)meas_buf->frame_size - meas_head_bytes) / meas_rec_bytes * meas_rec_bytes;
            while (meas_stage.size() >= cap
                   || (!meas_stage.empty() && now_s - meas_t0 >= lane_meas_max_age_s)) {
                const size_t take = std::min(cap, meas_stage.size());
                const int n_rec = (int)(take / meas_rec_bytes);
                // Never waits: a full buffer drops the records.
                if (meas_buf->is_frame_empty(meas_id)) {
                    uint8_t* fr = meas_buf->wait_for_empty_frame(unique_name, meas_id);
                    if (fr == nullptr)
                        break;
                    std::memset(fr, 0, meas_buf->frame_size);
                    const int32_t head[5] = {1, (int32_t)stations.size(), n_rec,
                                             (int32_t)meas_rec_bytes, 0x5341454d};
                    std::memcpy(fr, head, sizeof(head));
                    std::memcpy(fr + 64, stations.data(), 4 * stations.size());
                    std::memcpy(fr + meas_head_bytes, meas_stage.data(), take);
                    meas_buf->mark_frame_full(unique_name, meas_id);
                    meas_id = (meas_id + 1) % meas_buf->num_frames;
                    c_meas_rec.inc((double)n_rec);
                } else
                    c_meas_drop.inc((double)n_rec);
                meas_stage.erase(meas_stage.begin(), meas_stage.begin() + take);
                meas_t0 = meas_stage.empty() ? 0.0 : now_s;
            }
        }
        if (dump) {
            std::memcpy(dump + 24, &live_slots, sizeof(live_slots));
            dump_buf->mark_frame_full(unique_name, dump_id);
            dump_id = (dump_id + 1) % dump_buf->num_frames;
        }
        if (basis) {
            basis_buf->mark_frame_full(unique_name, basis_id);
            basis_id = (basis_id + 1) % basis_buf->num_frames;
        }
        ++frame_count;
        c_frames.inc();
        const double busy =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        busy_s += busy;
        busy_all_s += busy;
        ++busy_frames;
        since_metric += dt;
        if (since_metric >= metric_period_s) {
            since_metric = 0.0;
            g_frame_ms.set(1e3 * busy_s / busy_frames);
            const double per_frame = 1e3 / busy_frames;
            double cpu = 0.0;
            for (int p = 0; p < N_PHASE; ++p) {
                double sum = 0.0;
                for (Scratch& w : work) {
                    sum += w.ph[p];
                    w.ph[p] = 0.0;
                }
                g_phase.labels({PHASE_NAME[p]}).set(sum * per_frame);
            }
            for (Scratch& w : work) {
                cpu += w.cpu_s;
                w.cpu_s = 0.0;
            }
            g_phase.labels({"loop_cpu"}).set(cpu * per_frame);
            g_phase.labels({"loop"}).set(loop_s * per_frame);
            g_phase.labels({"serial"}).set((busy_s - loop_s) * per_frame);
            busy_s = loop_s = 0.0;
            busy_frames = 0;
            for (int f = 0; f < num_local_freq; ++f) {
                if (!live_ch[f] && !eigen_ch[f])
                    continue;
                const std::string fid = std::to_string(freq_ids[f]);
                g_k.labels({fid}).set(k_cur[f]);
                g_lam.labels({fid}).set(lam0_rel[f]);
                g_frac.labels({fid}).set(frac0[f]);
                g_null.labels({fid}).set(null_db[f]);
                g_pr.labels({fid}).set(pr0[f]);
                g_auto_raw.labels({fid}).set(auto_raw[f] > 0.0 ? 10.0 * std::log10(auto_raw[f])
                                                               : -120.0);
                g_auto_proj.labels({fid}).set(auto_proj[f] > 0.0 ? 10.0 * std::log10(auto_proj[f])
                                                                 : -120.0);
                if (noise_model && live_ch[f] && nm_set[f]) {
                    const double* nd = &nm_d[(size_t)f * n];
                    const cd* ns = &nm_s[(size_t)f * nm_n];
                    double dm = 0.0, xp = 0.0;
                    for (int a = 0; a < n; ++a)
                        dm += nd[a] / n;
                    for (int p = 0; p < nm_n; ++p) {
                        const double dd = nd[nm_pairs[2 * p]] * nd[nm_pairs[2 * p + 1]];
                        xp += dd > 0.0 ? std::abs(ns[p]) / std::sqrt(dd) / nm_n : 0.0;
                    }
                    g_noise_frac.labels({fid}).set(auto_raw[f] > 0.0 ? dm / auto_raw[f] : 0.0);
                    g_noise_xpol.labels({fid}).set(xp);
                }
                if (use_lanes && live_ch[f]) {
                    g_lane_k.labels({fid}).set(lane_k[f]);
                    g_lane_rqc.labels({fid}).set(lane_rq_conj_db[f]);
                    g_lane_rqr.labels({fid}).set(lane_rq_raw_db[f]);
                    g_fleet_k.labels({fid}).set(fleet_k[f]);
                    g_held_k.labels({fid}).set(held_k[f]);
                    if (lane_rank_min_rel > 0.0)
                        g_ranked.labels({fid}).set(lane_ranked[f]);
                    if (g_inch_k)
                        g_inch_k->labels({fid}).set(inch_k[f]);
                    if (g_prot_k)
                        g_prot_k->labels({fid}).set(prot_k[f]);
                    if (g_model_k)
                        g_model_k->labels({fid}).set(model_k[f]);
                    if (lane_sats[f] >= 0) {
                        g_lane_sats.labels({fid}).set(lane_sats[f]);
                        g_lane_demand.labels({fid}).set(lane_demand[f]);
                        g_lane_cut.labels({fid}).set(lane_sats_cut[f]);
                    }
                }
            }
            if (use_lanes) {
                g_lane_used.set((double)lane_used);
                g_lane_dup.set((double)lane_dup);
                g_fleet_lanes.set(fleet_on ? (double)fleet.size() : 0.0);
                g_fleet_age.set(fleet.empty() ? -1.0 : now_s - fleet_t_rx);
                if (plan_buf) {
                    g_plan_lanes.set(plan_on ? (double)plan.lanes.size() : 0.0);
                    g_plan_age.set(plan_t > 0.0 && t_frame > 0.0 ? t_frame - plan_t : -1.0);
                }
                g_inst_knots.set((double)inst_phase.fids.size());
                g_inst_age.set(inst_phase.empty() ? -1.0 : now_s - inst_phase_t_rx);
            }
        }
        if (!gpu) {
            out_buf->allocate_new_metadata_object(out_id);
            in_buf->copy_metadata(in_id, out_buf, out_id);
            out_buf->mark_frame_full(unique_name, out_id++);
        }
        in_buf->mark_frame_empty(unique_name, in_id++);
    }
    if (plan_thread.joinable())
        plan_thread.join();
    if (report_buf)
        INFO("GnssN2Project: fleet lane plan: {:d} reports written", (int)reports_written);
    if (plan_buf)
        INFO("GnssN2Project: fleet lane plan: {:d} plans taken ({:d} lanes in the last), {:d} "
             "frames without a current one, {:d} frames that were no plan; the board's lane "
             "replaced by the plan's {:d} times",
             (int)plans_taken, (int)plan.lanes.size(), (int)plan_stale_frames, (int)plan_bad_frames,
             (int)plan_replaced);
    if (use_lanes)
        INFO("GnssN2Project {:s}: {:d} frames; lane directions used {:d}, duplicates {:d}", source,
             (int)frame_count, (int)lane_used, (int)lane_dup);
    if (lane_inchannel)
        INFO("GnssN2Project: {:d} lanes measured in their own channel", (int)inch_used);
    INFO("GnssN2Project: {:d} frames, {:.2f} ms each on {:d} workers", (int)frame_count,
         frame_count ? 1e3 * busy_all_s / frame_count : 0.0, num_workers);
}
