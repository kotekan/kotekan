#include "GnssMirrorLanes.hpp"

#include "StageFactory.hpp"     // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"        // for Telescope
#include "chordMetadata.hpp"    // for get_chord_metadata
#include "gnssCombPlan.hpp"     // for plan_real_comb, CombWatch, comb_reply
#include "gnssGpuChain.hpp"     // for FrameHdr, PrnCtl, off_*, frame_bytes, ROW_P
#include "gnssGpuRows.hpp"      // for gpu_row
#include "gnssMirrorPack.hpp"   // for MIRROR_N_PRN, MIRROR_LANES
#include "gnssProjSubspace.hpp" // for ProjBoard, ProjEntry
#include "gnssRecordChain.hpp"  // for steady_now_s
#include "kotekanLogging.hpp"   // for FATAL_ERROR, INFO

#include "json.hpp" // for json

#include <algorithm>    // for max, copy
#include <cmath>        // for atan2, asin, cos
#include <cstdlib>      // for atoi
#include <fmt/ranges.h> // for vector formatting
#include <functional>   // for bind
#include <map>          // for map

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(GnssMirrorLanes);

namespace {
constexpr double RAD2DEG = 180.0 / M_PI;
} // namespace

GnssMirrorLanes::GnssMirrorLanes(Config& config, const std::string& unique_name,
                                 bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssMirrorLanes::main_thread, this)) {
    using gnss::mirror::MIRROR_LANES;
    using gnss::mirror::MIRROR_N_PRN;
    _tiles_buf = get_buffer("tiles_buf");
    _ctl_buf = get_buffer("ctl_buf");
    _tiles_buf->register_consumer(unique_name);
    _ctl_buf->register_consumer(unique_name);

    _gpu = gnss_gpu::gpu_row(config.get<nlohmann::json>(unique_name, "gnss_row"));
    const int n_elem = config.get<int>(unique_name, "num_elements");
    const int n_live = config.get<int>(unique_name, "num_live_elements");
    const int hpr = config.get<int>(unique_name, "hops_per_record");
    _fft_len = config.get<int64_t>(unique_name, "fft_len");
    _frame0_unix_ns = config.get_default<int64_t>(unique_name, "frame0_unix_ns", 0);
    if (_frame0_unix_ns == 0) {
        const auto& tel = Telescope::instance();
        if (!tel.gps_time_enabled())
            FATAL_ERROR("GnssMirrorLanes[{:s}]: the telescope has no GPS time and frame0_unix_ns "
                        "is not set",
                        unique_name);
        _frame0_unix_ns = tel.to_time_ns(0);
    }
    // With a band the row is sized for max_chan, and the comb names its channels.
    _band = config.get_default<std::vector<int>>(unique_name, "band_freq_ids", {});
    const std::vector<int> fids = _band.empty()
                                      ? config.get<std::vector<int>>(unique_name, "channel_ids")
                                      : std::vector<int>();
    const gnss_gpu::GpuRow& g = _gpu;
    const int n_chan = g.max_chan;
    if (g.band == _band.empty() || (_band.empty() && (int)fids.size() != n_chan)
        || g.n_prn != MIRROR_N_PRN || g.lanes != MIRROR_LANES * MIRROR_N_PRN)
        FATAL_ERROR("GnssMirrorLanes[{:s}]: gnss_row {:s} is {:d} channels x {:d} PRN on {:d} "
                    "lanes; a mirror row is {:d} PRN on {:d} lanes, and channel_ids has {:d}",
                    unique_name, g.name, n_chan, g.n_prn, g.lanes, MIRROR_N_PRN,
                    MIRROR_LANES * MIRROR_N_PRN, fids.size());
    _shape = gnss_gpu::EplShape{
        n_elem,       g.lanes,
        n_live,       n_chan,
        MIRROR_N_PRN, gnss_gpu::LANES_PROMPT,
        hpr,          (int)(config.get<int>(unique_name, "samples_per_data_set") / hpr)};
    _shape.fg_total = config.get<int>(unique_name, "fg_total");
    _shape.fg_offset = g.fg_offset;
    _shape.check(unique_name, _tiles_buf->frame_size);
    if (g.ctl_offset + g.ctl_bytes > _ctl_buf->frame_size
        || g.ctl_bytes != gnss_gpu::ctl_bytes(MIRROR_N_PRN, n_chan))
        FATAL_ERROR("GnssMirrorLanes[{:s}]: control block [{:d}, {:d}) does not fit ctl_buf's {:d} "
                    "bytes or the row's shape",
                    unique_name, g.ctl_offset, g.ctl_offset + g.ctl_bytes, _ctl_buf->frame_size);
    _ctl_offset = g.ctl_offset;
    _tag = g.tag();
    _owner_base = "/" + g.name + "_n2assemble/lane/";
    _group = "/" + g.name.substr(0, g.name.find('_'));
    _epl.assign(gnss_gpu::frame_bytes(MIRROR_N_PRN, n_chan, gnss_gpu::ROWS_PLAIN, n_live), 0);

    _pos = config.get<std::vector<double>>(unique_name, "elem_positions_enu");
    const int ref = config.get_default<int>(unique_name, "reference_element", 0);
    if ((int)_pos.size() != 3 * n_live || ref < 0 || ref >= n_live)
        FATAL_ERROR("GnssMirrorLanes[{:s}]: elem_positions_enu needs 3 x {:d} values and "
                    "reference_element one of them",
                    unique_name, n_live);
    for (int i = 0; i < 3; ++i) {
        const double r0 = _pos[(size_t)ref * 3 + i];
        for (int e = 0; e < n_live; ++e)
            _pos[(size_t)e * 3 + i] -= r0;
    }
    _steer_sign = config.get_default<double>(unique_name, "elem_steer_sign", 1.0);
    _tau_s = config.get_default<double>(unique_name, "elem_dir_tau_s", 0.5);
    if (_band.empty())
        set_channels(fids);
    _every = std::max(1, config.get_default<int>(unique_name, "elem_dir_every", 4));
    _coh_min = config.get_default<double>(unique_name, "elem_dir_coh_min", 0.05);
    _geo_chains = config.get_default<std::vector<std::string>>(unique_name, "geo_chains",
                                                               {"gps_l1ca", "gps_l5", "gps_l2c"});
    _geo_every_s = config.get_default<double>(unique_name, "geo_every_s", 1.0);
    _geo_max_age_s = config.get_default<double>(unique_name, "geo_max_age_s", 10.0);

    _t_prev.assign(MIRROR_N_PRN, 0.0);
    _geo_t.assign(MIRROR_N_PRN, 0.0);
    _cnt.assign(MIRROR_N_PRN, 0);
    _records.assign(MIRROR_N_PRN, 0);
    _published.assign(MIRROR_N_PRN, 0);
    _v.resize((size_t)n_live);
    _dir.resize((size_t)n_live);

    kotekan::restServer::instance().register_get_callback(
        unique_name + "/get_status",
        std::bind(&GnssMirrorLanes::get_status_callback, this, std::placeholders::_1));
    if (!_band.empty()) {
        _chain_name = g.chain;
        kotekan::restServer::instance().register_get_callback(
            unique_name + "/comb", [this](kotekan::connectionInstance& conn) {
                std::lock_guard<std::mutex> lk(_m);
                std::map<std::string, gnss::ChainComb> chains;
                if (_watch.planned())
                    chains[_chain_name] = _comb;
                conn.send_json_reply(gnss::comb_reply(_watch, chains));
            });
    }
    INFO("GnssMirrorLanes[{:s}]: row {:s}, {:d} channels, board group {:s}, lines of sight from "
         "{:d} chains",
         unique_name, g.name, n_chan, _group, _geo_chains.size());
}

void GnssMirrorLanes::set_channels(const std::vector<int>& fids) {
    using gnss::mirror::MIRROR_N_PRN;
    const int n_live = _shape.n_live;
    _fids = fids;
    _shape.n_chan = (int)fids.size();
    std::vector<double> f_mhz;
    for (int f : _fids)
        f_mhz.push_back(f * 0.1953125);
    _steer = gnss::ElemSteer(_pos, std::move(f_mhz), MIRROR_N_PRN, _steer_sign, 120.0);
    _lane = gnss::LaneDirection(n_live, _shape.n_chan, MIRROR_N_PRN, _tau_s);
    _steer_buf.resize((size_t)_shape.n_chan * n_live);
}

GnssMirrorLanes::~GnssMirrorLanes() {
    kotekan::restServer::instance().remove_get_callback(unique_name + "/get_status");
    if (!_band.empty())
        kotekan::restServer::instance().remove_get_callback(unique_name + "/comb");
}

void GnssMirrorLanes::read_geometry() {
    using gnss::mirror::MIRROR_N_PRN;
    const double now = gnss::steady_now_s();
    std::vector<gnss::ProjEntry> best(MIRROR_N_PRN);
    for (const auto& kv : gnss::ProjBoard::instance().snapshot()) {
        const gnss::ProjEntry& e = kv.second;
        if (e.src != 2 || e.xfer != 0 || e.t_utc <= 0.0 || now - e.t_pub > _geo_max_age_s)
            continue;
        const size_t at = e.owner.rfind("/lane/");
        if (at == std::string::npos)
            continue;
        bool ours = false;
        for (const std::string& c : _geo_chains)
            ours = ours || e.owner.find("_" + c + "_n2assemble/lane/") != std::string::npos;
        const int prn = std::atoi(e.owner.c_str() + at + 6);
        if (!ours || prn < 1 || prn > MIRROR_N_PRN || e.t_utc <= best[(size_t)prn - 1].t_utc)
            continue;
        best[(size_t)prn - 1] = e;
    }
    for (int s = 0; s < MIRROR_N_PRN; ++s) {
        const gnss::ProjEntry& e = best[(size_t)s];
        if (e.t_utc <= 0.0 || e.t_utc == _geo_t[(size_t)s])
            continue;
        const double el = std::asin(e.los[2]), az = std::atan2(e.los[0], e.los[1]);
        const double h2 = e.los[0] * e.los[0] + e.los[1] * e.los[1];
        const double daz =
            h2 > 0.0 ? (e.los[1] * e.los_rate[0] - e.los[0] * e.los_rate[1]) / h2 : 0.0;
        const double del = std::cos(el) > 0.0 ? e.los_rate[2] / std::cos(el) : 0.0;
        _steer.update(s, az * RAD2DEG, el * RAD2DEG, now, daz * RAD2DEG, del * RAD2DEG, e.t_utc);
        _geo_t[(size_t)s] = e.t_utc;
    }
}

void GnssMirrorLanes::take_frame() {
    using namespace gnss_gpu;
    using gnss::mirror::MIRROR_N_PRN;
    const auto* hdr = (const FrameHdr*)_epl.data();
    const auto* win = (const int64_t*)(_epl.data() + off_winstart());
    const auto* pc = (const PrnCtl*)(_epl.data() + off_prnctl());
    const auto* corr = (const double*)(_epl.data() + off_corr(MIRROR_N_PRN));
    const int n_chan = _shape.n_chan, n_e = _shape.n_live;
    const double now = gnss::steady_now_s();
    for (int r = 0; r < hdr->n_rec; ++r) {
        const double utc =
            (double)(_frame0_unix_ns + win[r] / _fft_len * gnss::mirror::HOP_NS) * 1e-9;
        for (int s = 0; s < MIRROR_N_PRN; ++s) {
            const PrnCtl& c = pc[(size_t)r * MIRROR_N_PRN + s];
            if (!c.run || !_steer.warm(s, now))
                continue;
            _steer.refresh(s, utc);
            _steer.copy_slot(s, _steer_buf.data());
            const double dt = _t_prev[(size_t)s] > 0.0 ? utc - _t_prev[(size_t)s] : 0.0;
            _t_prev[(size_t)s] = utc;
            for (int ch = 0; ch < n_chan; ++ch) {
                const double* row = corr + ((size_t)(c.job0 + ROW_P) * n_chan + ch) * n_e * 2;
                const auto* st = &_steer_buf[(size_t)ch * n_e];
                for (int e = 0; e < n_e; ++e)
                    _v[(size_t)e] = std::complex<double>(row[2 * e], row[2 * e + 1])
                                    * std::complex<double>(st[e].real(), st[e].imag());
                _lane.push(s, ch, _v.data(), dt);
            }
            ++_records[(size_t)s];
            if (++_cnt[(size_t)s] % _every)
                continue;
            double los[3], los_rate[3], t_geo = 0.0;
            _steer.track(s, los, los_rate, &t_geo);
            for (int ch = 0; ch < n_chan; ++ch) {
                const double coh = _lane.warm(s, ch) ? _lane.coherence(s, ch) : 0.0;
                if (coh < _coh_min
                    || !_lane.direction(s, ch, &_steer_buf[(size_t)ch * n_e], _dir.data()))
                    continue;
                gnss::ProjEntry e;
                e.owner = _owner_base + std::to_string(c.prn);
                e.src = 2;
                e.t_pub = now;
                e.power = _lane.power(s, ch);
                e.coh = coh;
                e.n = n_e;
                e.k = 1;
                e.q.reserve((size_t)n_e);
                for (int i = 0; i < n_e; ++i)
                    e.q.emplace_back((float)_dir[(size_t)i].real(), (float)_dir[(size_t)i].imag());
                e.t_utc = t_geo;
                std::copy(los, los + 3, e.los);
                std::copy(los_rate, los_rate + 3, e.los_rate);
                gnss::ProjBoard::instance().publish(_group, _fids[(size_t)ch], e);
                ++_published[(size_t)s];
            }
        }
    }
}

void GnssMirrorLanes::main_thread() {
    int tiles_id = 0, ctl_id = 0;
    while (!stop_thread) {
        const uint8_t* tiles = _tiles_buf->wait_for_full_frame(unique_name, tiles_id);
        if (tiles == nullptr)
            break;
        const uint8_t* ctl = _ctl_buf->wait_for_full_frame(unique_name, ctl_id);
        if (ctl == nullptr)
            break;
        if (!_band.empty()) {
            const std::shared_ptr<chordMetadata> meta = get_chord_metadata(_tiles_buf, tiles_id);
            if (!meta || !meta->has_coarse_freq())
                FATAL_ERROR("GnssMirrorLanes[{:s}]: tiles frame {:d} carries no CHORD metadata "
                            "with the channels (coarse_freq) to plan its band on",
                            unique_name, tiles_id);
            const std::vector<int> cf = meta->get_coarse_freq();
            if (!_watch.planned()) {
                std::string err;
                const gnss::ChainComb comb =
                    gnss::plan_real_comb(_band, cf, err, _shape.n_chan, _fft_len);
                if (!err.empty())
                    FATAL_ERROR("GnssMirrorLanes[{:s}]: {:s}", unique_name, err);
                gnss_gpu::plan_row(_gpu, cf);
                if (std::vector<int32_t>(comb.local.begin(), comb.local.end()) != _gpu.channels)
                    FATAL_ERROR("GnssMirrorLanes[{:s}]: band_freq_ids put the comb on local "
                                "channels {}, gnss_row on {}",
                                unique_name, comb.local, _gpu.channels);
                std::lock_guard<std::mutex> lk(_m);
                _watch.plan(cf);
                _comb = comb;
                _idle = comb.empty();
                set_channels(comb.freq_ids);
                INFO("GnssMirrorLanes[{:s}]: {:s}", unique_name, gnss::to_json(comb).dump());
            } else if (_watch.changed(cf)) {
                FATAL_ERROR("{:s}", _watch.change_message(unique_name, cf));
            }
        }
        const uint8_t* blk = ctl + _ctl_offset;
        const bool tagged = !_idle && ((const gnss_gpu::FrameHdr*)blk)->_pad1 == _tag;
        if (tagged)
            _shape.assemble(unique_name, blk, (const int32_t*)tiles, _epl.data(), _epl.size());
        _tiles_buf->mark_frame_empty(unique_name, tiles_id);
        _ctl_buf->mark_frame_empty(unique_name, ctl_id);
        tiles_id = (tiles_id + 1) % _tiles_buf->num_frames;
        ctl_id = (ctl_id + 1) % _ctl_buf->num_frames;
        const double now = gnss::steady_now_s();
        if (now >= _geo_next) {
            read_geometry();
            _geo_next = now + _geo_every_s;
        }
        std::lock_guard<std::mutex> lk(_m);
        if (tagged)
            take_frame();
        ++_frames;
        _untagged += !tagged && !_idle;
    }
}

void GnssMirrorLanes::get_status_callback(kotekan::connectionInstance& conn) {
    using gnss::mirror::MIRROR_N_PRN;
    const double now = gnss::steady_now_s();
    std::lock_guard<std::mutex> lk(_m);
    nlohmann::json sats = nlohmann::json::array();
    for (int s = 0; s < MIRROR_N_PRN; ++s) {
        if (!_records[(size_t)s])
            continue;
        nlohmann::json coh = nlohmann::json::array(), pw = nlohmann::json::array();
        for (int ch = 0; ch < _shape.n_chan; ++ch) {
            coh.push_back(_lane.coherence(s, ch));
            pw.push_back(_lane.power(s, ch));
        }
        sats.push_back({{"prn", s + 1},
                        {"records", _records[(size_t)s]},
                        {"steered", _steer.warm(s, now)},
                        {"published", _published[(size_t)s]},
                        {"coherence", coh},
                        {"power", pw}});
    }
    conn.send_json_reply(
        {{"frames", _frames}, {"untagged", _untagged}, {"freq_ids", _fids}, {"satellites", sats}});
}
