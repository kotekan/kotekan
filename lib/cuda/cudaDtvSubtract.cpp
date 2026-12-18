#include "cudaDtvSubtract.hpp"

#include "cudaGnssBeamDumpKernel.hpp" // for launch_beam_eig
#include "cudaUtils.hpp"              // for CHECK_CUDA_ERROR
#include "kotekanLogging.hpp"
#include "restServer.hpp"

#include "fmt.hpp"
#include "json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>

using kotekan::bufferContainer;
using kotekan::Config;
using namespace gnss_cuda;

REGISTER_CUDA_COMMAND(cudaDtvSubtract);

namespace {
constexpr double HOP_S = 5.12e-6; // one sample of a 195.3125 kHz channel

/// A per-channel setting: one Int for every channel, or a List with one per channel (the caller
/// checks the length).
std::vector<int> per_channel(const Config& config, const std::string& unique_name,
                             const std::string& name, int def, size_t n) {
    if (!config.exists(unique_name, name))
        return std::vector<int>(n, def);
    if (config.get_value(unique_name, name).is_array())
        return config.get<std::vector<int>>(unique_name, name);
    return std::vector<int>(n, config.get<int>(unique_name, name));
}

/// [n][2]: lag_min, n_lag per channel.
std::vector<std::int32_t> lag_windows(const Config& config, const std::string& unique_name,
                                      size_t n) {
    const std::vector<int> lo = per_channel(config, unique_name, "dtv_lag_min", -8, n);
    const std::vector<int> nl = per_channel(config, unique_name, "dtv_n_lag", 49, n);
    std::vector<std::int32_t> out;
    for (size_t c = 0; c < std::min(lo.size(), nl.size()); c++) {
        out.push_back(lo[c]);
        out.push_back(nl[c]);
    }
    return out;
}

int max_every(const std::vector<std::int32_t>& v, size_t first, size_t step) {
    int m = 0;
    for (size_t q = first; q < v.size(); q += step)
        m = std::max(m, (int)v[q]);
    return m;
}

bool all_equal_windows(const std::vector<std::int32_t>& lags) {
    for (size_t q = 2; q < lags.size(); q += 2)
        if (lags[q] != lags[0] || lags[q + 1] != lags[1])
            return false;
    return true;
}

/// The output frame's bytes: the table's layout, or with @p band the largest of one comb's
/// (freq_id mod 16).
size_t out_bytes(bool band, const std::vector<std::int32_t>& fids,
                 const std::vector<std::int32_t>& lags, const std::vector<int>& src) {
    size_t m = 0;
    for (int r = 0; r < (band ? 16 : 1); r++) {
        std::vector<std::int32_t> l, k;
        for (size_t c = 0; c < fids.size() && c < src.size(); c++)
            if (!band || fids[c] % 16 == r) {
                l.insert(l.end(), {lags[2 * c], lags[2 * c + 1]});
                k.push_back(src[c]);
            }
        m = std::max(m, dtv_out_layout((int)k.size(), max_every(k, 0, 1), max_every(l, 1, 2),
                                       !all_equal_windows(l))
                            .bytes);
    }
    return m;
}

/// g[n_lag][DTV_INPUTS] times e^{sign i psi_i}.
void turn_g(float2* g, int n_lag, const float* psi, float sign) {
    for (int i = 0; i < DTV_INPUTS; i++) {
        const float c = std::cos(psi[i]), s = sign * std::sin(psi[i]);
        for (int j = 0; j < n_lag; j++) {
            const float2 v = g[(size_t)j * DTV_INPUTS + i];
            g[(size_t)j * DTV_INPUTS + i] = make_float2(v.x * c - v.y * s, v.y * c + v.x * s);
        }
    }
}

/// The weights and g in use for a turn psi: w e^{-i psi}, g e^{+i psi} (launch_dtv_steer on the
/// host).
void turn_wg(float2* w, float2* g, int n_lag, const float* psi) {
    for (int i = 0; i < DTV_INPUTS; i++) {
        const float c = std::cos(psi[i]), s = std::sin(psi[i]);
        w[i] = make_float2(w[i].x * c + w[i].y * s, w[i].y * c - w[i].x * s);
    }
    turn_g(g, n_lag, psi, 1.0f);
}

/// sel[c] for the listed freq_ids; false with the reason if one is not a channel of the command.
bool select_channels(const nlohmann::json& ids, const std::vector<std::int32_t>& freq_ids,
                     std::vector<char>& sel, std::string& err) {
    sel.assign(freq_ids.size(), 0);
    for (int f : ids.get<std::vector<int>>()) {
        auto it = std::find(freq_ids.begin(), freq_ids.end(), f);
        if (it == freq_ids.end()) {
            err = "freq_id " + std::to_string(f) + " is not one of this command's channels";
            return false;
        }
        sel[(size_t)(it - freq_ids.begin())] = 1;
    }
    return true;
}
} // namespace

std::shared_ptr<cudaDtvSubtract::Shared> cudaDtvSubtract::shared_for(const std::string& name) {
    static std::mutex mtx;
    static std::map<std::string, std::shared_ptr<Shared>> by_name;
    std::lock_guard<std::mutex> lk(mtx);
    auto& p = by_name[name];
    if (!p)
        p = std::make_shared<Shared>();
    return p;
}

cudaDtvSubtract::cudaDtvSubtract(Config& config, const std::string& unique_name,
                                 bufferContainer& host_buffers, cudaDeviceInterface& device,
                                 int instance_num) :
    cudaCommand(config, unique_name, host_buffers, device, instance_num, no_cuda_command_state,
                "cudaDtvSubtract", ""),
    _input_size(config.get<size_t>(unique_name, "input_size")),
    _ring_buffer_size(config.get<size_t>(unique_name, "ring_buffer_size")),
    _gpu_mem_output(config.get<std::string>(unique_name, "gpu_mem_output")),
    _ring(dynamic_cast<RingBuffer*>(
        host_buffers.get_generic_buffer(config.get<std::string>(unique_name, "signal_buf")))),
    _num_times(config.get<int>(unique_name, "samples_per_data_set")),
    _num_elements(config.get<int>(unique_name, "num_elements")),
    _num_local_freq(config.get<int>(unique_name, "num_local_freq")),
    _band(config.exists(unique_name, "dtv_freq_ids_max")),
    _cfg_local(config.get<std::vector<std::int32_t>>(unique_name, "dtv_local_channels")),
    _cfg_freq_ids(config.get<std::vector<std::int32_t>>(unique_name, "dtv_freq_ids")),
    _out_name(config.get<std::string>(unique_name, "dtv_out_name")),
    _cfg_lags(lag_windows(config, unique_name, _cfg_local.size())),
    _cfg_src(per_channel(config, unique_name, "dtv_sources", 1, _cfg_local.size())),
    _n_max(_band ? config.get<int>(unique_name, "dtv_freq_ids_max") : (int)_cfg_local.size()),
    _src_max(max_every(_cfg_src, 0, 1)), _lag_max(max_every(_cfg_lags, 1, 2)),
    _eig_iters(config.get_default<int>(unique_name, "dtv_eig_iters", 24)),
    _out_bytes(out_bytes(_band, _cfg_freq_ids, _cfg_lags, _cfg_src)),
    out(_out_name, "dtv_out", std::array<std::ptrdiff_t, 2>{1, (std::ptrdiff_t)_out_bytes},
        std::array<std::string, 2>{"B", "X"}, std::array<std::ptrdiff_t, 2>{1, 1}, *this),
    _sh(shared_for(unique_name)), _owner(instance_num == 0) {
    const int n = (int)_cfg_local.size();
    if (!_ring)
        FATAL_ERROR("cudaDtvSubtract: signal_buf {:s} is not a ring buffer",
                    config.get<std::string>(unique_name, "signal_buf"));
    set_command_type(gpuCommandType::KERNEL);
    // The ring's store, which the copy before this command allocates; this command reads and
    // rewrites the frame in place.
    device.register_gpu_memory_name(_gpu_mem_output);
    register_gpu_buffer_user({.name = _gpu_mem_output,
                              .is_array = false,
                              .does_read = true,
                              .does_write = true,
                              .signal_buffer = _ring->buffer_name});
    if (_num_elements != DTV_INPUTS)
        FATAL_ERROR("cudaDtvSubtract: num_elements {:d} != {:d}; the kernels are written for 128 "
                    "inputs",
                    _num_elements, DTV_INPUTS);
    if (_num_times % 256 || _num_times < DTV_HIST)
        FATAL_ERROR("cudaDtvSubtract: samples_per_data_set {:d} must be a multiple of 256",
                    _num_times);
    if ((size_t)_input_size != (size_t)_num_times * _num_local_freq * _num_elements)
        FATAL_ERROR("cudaDtvSubtract: input_size {:d} != samples_per_data_set x num_local_freq x "
                    "num_elements ({:d})",
                    _input_size, (size_t)_num_times * _num_local_freq * _num_elements);
    if (n == 0 || _cfg_local.size() != _cfg_freq_ids.size())
        FATAL_ERROR("cudaDtvSubtract: dtv_local_channels ({:d}) and dtv_freq_ids ({:d}) must be "
                    "non-empty and the same length",
                    n, (int)_cfg_freq_ids.size());
    if (_band && (_cfg_local != _cfg_freq_ids || _n_max < 1))
        FATAL_ERROR("cudaDtvSubtract: with dtv_freq_ids_max ({:d}, >= 1) dtv_local_channels "
                    "must be dtv_freq_ids",
                    _n_max);
    for (std::int32_t f : _cfg_local)
        if (!_band && (f < 0 || f >= _num_local_freq))
            FATAL_ERROR("cudaDtvSubtract: dtv_local_channels entry {:d} outside [0, {:d}) -- "
                        "LOCAL indices, not freq_ids",
                        f, _num_local_freq);
    if (_cfg_lags.size() != (size_t)2 * n || _cfg_src.size() != (size_t)n)
        FATAL_ERROR("cudaDtvSubtract: dtv_lag_min, dtv_n_lag and dtv_sources must be an Int or a "
                    "List with one entry per channel ({:d})",
                    n);
    for (int c = 0; c < n; c++) {
        const int lo = _cfg_lags[(size_t)2 * c], nl = _cfg_lags[(size_t)2 * c + 1];
        if (nl < 1 || nl > DTV_MAX_LAGS || lo < -16 || lo + nl - 1 > DTV_HIST - 1)
            FATAL_ERROR("cudaDtvSubtract: freq_id {:d}: lags {:d}..{:d} outside [-16, {:d}] or "
                        "more than {:d}",
                        _cfg_freq_ids[(size_t)c], lo, lo + nl - 1, DTV_HIST - 1, DTV_MAX_LAGS);
        if (_cfg_src[(size_t)c] < 1 || _cfg_src[(size_t)c] > DTV_MAX_SRC)
            FATAL_ERROR("cudaDtvSubtract: freq_id {:d}: dtv_sources {:d} outside [1, {:d}]",
                        _cfg_freq_ids[(size_t)c], _cfg_src[(size_t)c], DTV_MAX_SRC);
    }
    if (_eig_iters < 1 || _eig_iters > 256)
        FATAL_ERROR("cudaDtvSubtract: dtv_eig_iters {:d} outside [1, 256]", _eig_iters);
    _roll_tau = config.get_default<std::vector<double>>(unique_name, "dtv_roll_tau_s",
                                                        {1.5, 4.0, 8.0, 8.0});
    _roll_interval = config.get_default<int>(unique_name, "dtv_roll_interval", 24);
    _roll_min_explained = config.get_default<double>(unique_name, "dtv_roll_min_explained", 0.05);
    _roll_max_power = config.get_default<double>(unique_name, "dtv_roll_max_power", 2.0);
    if (_roll_tau.empty())
        FATAL_ERROR("cudaDtvSubtract: dtv_roll_tau_s is empty");
    _roll_tau.resize((size_t)_src_max, _roll_tau.back());
    for (double t : _roll_tau)
        if (!(t > 0.0 && t <= 3600.0))
            FATAL_ERROR("cudaDtvSubtract: dtv_roll_tau_s entry {:g} outside (0, 3600] s", t);
    if (_roll_interval < 1 || _roll_interval > 10000)
        FATAL_ERROR("cudaDtvSubtract: dtv_roll_interval {:d} outside [1, 10000]", _roll_interval);

    gpu_buffers_used.push_back(std::make_tuple(_out_name, true, false, true));

    // Device state shared by the instances, named here so --dry-run sees it, and sized for the
    // most channels, sources and lags.
    const size_t N = _n_max, S = _src_max, L = _lag_max, I = DTV_INPUTS;
    const size_t w_max = N * S * I * sizeof(float2),
                 gs_max = N * S * 2 * dtv_l16(L) * I * sizeof(float),
                 q_max = N * I * sizeof(float2);
    _dev = {{"_x", N * 2 * _num_times * I * sizeof(float)},
            {"_s", N * S * (DTV_HIST + _num_times) * sizeof(float2)},
            {"_w", w_max},
            {"_g", gs_max},
            {"_w_anchor", w_max},
            {"_g_anchor", gs_max},
            {"_psi", N * S * I * sizeof(float)},
            {"_act", N * S * sizeof(int)},
            {"_sel", N * sizeof(int)},
            {"_lags", N * 2 * sizeof(int)},
            {"_cov", N * I * I * sizeof(float2)},
            {"_q1", q_max},
            {"_q2", q_max},
            {"_wtmp", q_max},
            {"_pwtmp", N * I * sizeof(float)},
            {"_lam", N * 4 * sizeof(float)},
            {"_ref", N * sizeof(int)},
            {"_acc_rxs", N * S * L * I * sizeof(float2)},
            {"_acc_rss", N * S * L * sizeof(float2)},
            {"_acc_pw", 3 * N * sizeof(float)}};
    for (const auto& d : _dev)
        device.get_gpu_memory(unique_name + d.first, d.second);
    CHECK_CUDA_ERROR(cudaEventCreateWithFlags(&_lam_event, cudaEventDisableTiming));

    if (!_band) {
        std::vector<int> idx((size_t)n);
        std::iota(idx.begin(), idx.end(), 0);
        set_channels(_cfg_local, idx);
        if (_owner)
            start_shared();
    } else if (_owner) {
        auto sh = _sh;
        kotekan::restServer::instance().register_get_callback(
            unique_name + "/comb", [sh](kotekan::connectionInstance& conn) {
                std::lock_guard<std::mutex> lk(sh->mtx);
                conn.send_json_reply(gnss::comb_reply(sh->watch, {{"dtv_freq_ids", sh->comb}}));
            });
    }
}

void* cudaDtvSubtract::dev(const std::string& name) {
    return device.get_gpu_memory(unique_name + name, _dev.at(name));
}

void cudaDtvSubtract::set_channels(const std::vector<std::int32_t>& local,
                                   const std::vector<int>& idx) {
    const int n = (int)idx.size();
    _local_channels = local;
    _freq_ids.clear();
    _lags.clear();
    _src.clear();
    for (int i : idx) {
        _freq_ids.push_back(_cfg_freq_ids[(size_t)i]);
        _lags.insert(_lags.end(), {_cfg_lags[(size_t)2 * i], _cfg_lags[(size_t)2 * i + 1]});
        _src.push_back(_cfg_src[(size_t)i]);
    }
    _n_lag = max_every(_lags, 1, 2);
    _n_src = max_every(_src, 0, 1);
    _uniform_lags = all_equal_windows(_lags);
    _layout = dtv_out_layout(n, _n_src, _n_lag, !_uniform_lags);
    if (_layout.bytes > _out_bytes)
        FATAL_ERROR("cudaDtvSubtract: the output of these {:d} channels takes {:d} B, more than "
                    "the frame's {:d}",
                    n, _layout.bytes, _out_bytes);

    _hdr_stage.assign(_layout.off_act, 0); // the header, the freq_ids and the windows
    auto* hdr = reinterpret_cast<DtvOutHdr*>(_hdr_stage.data());
    hdr->magic = DTV_OUT_MAGIC;
    hdr->version = _uniform_lags ? DTV_OUT_VERSION : DTV_OUT_VERSION_LAGS;
    hdr->n_chan = n;
    hdr->n_times = _num_times;
    hdr->n_inputs = DTV_INPUTS;
    hdr->n_lag = _n_lag;
    hdr->lag_min = _uniform_lags && n ? _lags[0] : 0;
    hdr->n_src = _n_src;
    std::memcpy(_hdr_stage.data() + _layout.off_freq, _freq_ids.data(), sizeof(std::int32_t) * n);
    if (!_uniform_lags)
        std::memcpy(_hdr_stage.data() + _layout.off_lags, _lags.data(),
                    sizeof(std::int32_t) * 2 * n);
    _lam_stage.assign((size_t)n * 4, 0.0f);
    _w_stage.assign((size_t)n * _n_src * DTV_INPUTS, make_float2(0.0f, 0.0f));
    _psi_stage.assign((size_t)n * _n_src * DTV_INPUTS, 0.0f);

    if (n == 0) {
        INFO("cudaDtvSubtract: none of dtv_freq_ids on this comb; output '{:s}' carries only "
             "the header",
             _out_name);
        return;
    }
    INFO("cudaDtvSubtract: {:d} channels (freq_ids {:d}..{:d}) x {:d} samples, lags {:s}, up to "
         "{:d} source slot(s), output '{:s}' ({:.3f} MB/frame)",
         n, _freq_ids.front(), _freq_ids.back(), _num_times,
         _uniform_lags ? fmt::format("{:d}..{:d}", _lags[0], _lags[0] + _lags[1] - 1)
                       : fmt::format("per channel (up to {:d})", _n_lag),
         _n_src, _out_name, _layout.bytes / 1.0e6);
}


void cudaDtvSubtract::plan(const std::vector<int>& coarse, cudaStream_t stream) {
    std::string err;
    const gnss::ChainComb c = gnss::plan_chain_comb(
        std::vector<int>(_cfg_freq_ids.begin(), _cfg_freq_ids.end()), coarse, err, _n_max);
    if (!err.empty())
        FATAL_ERROR("cudaDtvSubtract {:s}: {:s}", unique_name, err);
    std::vector<int> idx;
    for (int f : c.freq_ids)
        idx.push_back((int)(std::find(_cfg_freq_ids.begin(), _cfg_freq_ids.end(), f)
                            - _cfg_freq_ids.begin()));
    set_channels(std::vector<std::int32_t>(c.local.begin(), c.local.end()), idx);
    _watch.plan(coarse);
    // Beyond this comb's layout the frame stays zero.
    CHECK_CUDA_ERROR(cudaMemsetAsync(out.get_ndarray().data(), 0, _out_bytes, stream));
    bool start = false;
    {
        std::lock_guard<std::mutex> lk(_sh->mtx);
        if (!_sh->planned) {
            _sh->planned = true;
            _sh->watch = _watch;
            _sh->comb = c;
            start = !c.empty();
        }
    }
    if (start)
        start_shared();
}

void cudaDtvSubtract::start_shared() {
    _starter = true;
    const int n = (int)_local_channels.size();
    const size_t g_bytes = (size_t)n * _n_src * _n_lag * DTV_INPUTS * sizeof(float2);
    const size_t rss_bytes = (size_t)n * _n_src * _n_lag * sizeof(float2);
    const size_t pw_bytes = (size_t)3 * n * sizeof(float);
    for (const char* d : {"_s", "_w", "_g", "_w_anchor", "_g_anchor", "_psi", "_act", "_acc_rxs",
                          "_acc_rss", "_acc_pw"})
        CHECK_CUDA_ERROR(cudaMemset(dev(d), 0, _dev.at(d)));
    CHECK_CUDA_ERROR(cudaMemcpy(dev("_sel"), _local_channels.data(), (size_t)n * sizeof(int),
                                cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(dev("_lags"), _lags.data(), (size_t)n * 2 * sizeof(int),
                                cudaMemcpyHostToDevice));
    {
        std::lock_guard<std::mutex> lk(_sh->mtx);
        _sh->w.assign((size_t)n * _n_src * DTV_INPUTS, make_float2(0.0f, 0.0f));
        _sh->g.assign((size_t)n * _n_src * _n_lag * DTV_INPUTS, make_float2(0.0f, 0.0f));
        _sh->act.assign((size_t)n * _n_src, 0);
        _sh->state_file = config.get_default<std::string>(unique_name, "dtv_state_file", "");
        _sh->roll = config.get_default<bool>(unique_name, "dtv_roll", false);
        _sh->roll_tau.assign(_roll_tau.begin(), _roll_tau.begin() + _n_src);
        _sh->roll_freeze.assign((size_t)_n_src, 0);
        _sh->roll_interval = _roll_interval;
        _sh->roll_min_explained = _roll_min_explained;
        _sh->roll_max_power = _roll_max_power;
        _sh->roll_reset.assign((size_t)n * _n_src, 0);
        _sh->roll_since.assign((size_t)n * _n_src, 0);
        _sh->roll_trip.assign((size_t)n, 0);
        _sh->steer_ph.assign((size_t)n * _n_src * DTV_INPUTS, 0.0f);
        _sh->steer_rate.assign((size_t)n * _n_src * DTV_INPUTS, 0.0f);
        _sh->steer_ref.assign((size_t)n * _n_src, -1);
        _sh->anchor_seq.assign((size_t)n * _n_src, -1);
        _sh->start_sel.assign((size_t)n, 1);
        CHECK_CUDA_ERROR(cudaHostAlloc((void**)&_sh->snap_rxs, g_bytes, cudaHostAllocDefault));
        CHECK_CUDA_ERROR(cudaHostAlloc((void**)&_sh->snap_rss, rss_bytes, cudaHostAllocDefault));
        CHECK_CUDA_ERROR(cudaHostAlloc((void**)&_sh->snap_pw, pw_bytes, cudaHostAllocDefault));
        CHECK_CUDA_ERROR(cudaEventCreateWithFlags(&_sh->snap_event, cudaEventDisableTiming));
    }

    {
        std::string err;
        std::vector<std::int32_t> missing;
        if (!_sh->state_file.empty()) {
            if (!load_state_file(_sh->state_file, true, missing, err))
                WARN("cudaDtvSubtract: dtv_state_file {:s}: {:s}; starting without it",
                     _sh->state_file, err);
            else if (!missing.empty())
                WARN("cudaDtvSubtract: dtv_state_file {:s} has no record for freq_ids {}: those "
                     "channels start off",
                     _sh->state_file, fmt::join(missing, ","));
        }

        auto sh = _sh;
        const int n_src = _n_src;
        auto& rest = kotekan::restServer::instance();
        rest.register_post_callback(
            unique_name + "/start",
            [this, sh, n_src, n](kotekan::connectionInstance& conn, nlohmann::json& json) {
                const int k = json.value("source", 0);
                const int frames = json.value("frames", 24);
                if (k < 0 || k >= n_src || frames < 1 || frames > 100000) {
                    conn.send_error("expected {\"source\": 0.." + std::to_string(n_src - 1)
                                        + ", \"frames\": 1..100000, \"freq_ids\": [...]}",
                                    kotekan::HTTP_RESPONSE::BAD_REQUEST);
                    return;
                }
                std::vector<char> sel((size_t)n, 1);
                std::string err;
                try {
                    if (json.contains("freq_ids")
                        && !select_channels(json["freq_ids"], _freq_ids, sel, err)) {
                        conn.send_error(err, kotekan::HTTP_RESPONSE::BAD_REQUEST);
                        return;
                    }
                } catch (const std::exception& ex) {
                    conn.send_error(std::string("freq_ids: ") + ex.what(),
                                    kotekan::HTTP_RESPONSE::BAD_REQUEST);
                    return;
                }
                const int n_sel = (int)std::count(sel.begin(), sel.end(), 1);
                const bool subtract = json.value("subtract", false);
                {
                    std::lock_guard<std::mutex> lk(sh->mtx);
                    sh->start_src = k;
                    sh->start_left = sh->start_total = frames;
                    sh->start_sel = sel;
                    sh->start_subtract = subtract;
                }
                INFO("cudaDtvSubtract[{:s}]: eigen start of source {:d} over {:d} frames on {:d} "
                     "channels",
                     unique_name, k, frames, n_sel);
                nlohmann::json r;
                r["source"] = k;
                r["frames"] = frames;
                r["channels"] = n_sel;
                conn.send_json_reply(r);
            });
        rest.register_post_callback(
            unique_name + "/load", [this](kotekan::connectionInstance& conn, nlohmann::json& json) {
                std::string path;
                bool partial;
                try {
                    path = json.at("file").get<std::string>();
                    partial = json.value("partial", false);
                } catch (const std::exception& ex) {
                    conn.send_error(std::string("expected {\"file\": <path>, \"partial\": false}: ")
                                        + ex.what(),
                                    kotekan::HTTP_RESPONSE::BAD_REQUEST);
                    return;
                }
                std::string err;
                std::vector<std::int32_t> missing;
                if (!load_state_file(path, partial, missing, err)) {
                    conn.send_error(err, kotekan::HTTP_RESPONSE::BAD_REQUEST);
                    return;
                }
                std::vector<std::int32_t> loaded;
                for (std::int32_t f : _freq_ids)
                    if (std::find(missing.begin(), missing.end(), f) == missing.end())
                        loaded.push_back(f);
                INFO("cudaDtvSubtract[{:s}]: loaded {:s}: {:d} channels, {:d} left off",
                     unique_name, path, (int)loaded.size(), (int)missing.size());
                nlohmann::json r;
                r["file"] = path;
                r["loaded"] = loaded;
                r["missing"] = missing;
                conn.send_json_reply(r);
            });
        rest.register_post_callback(
            unique_name + "/clear",
            [this, sh, n_src, n](kotekan::connectionInstance& conn, nlohmann::json& json) {
                const int k = json.value("source", 0);
                if (k < 0 || k >= n_src) {
                    conn.send_error("expected {\"source\": 0.." + std::to_string(n_src - 1) + "}",
                                    kotekan::HTTP_RESPONSE::BAD_REQUEST);
                    return;
                }
                {
                    std::lock_guard<std::mutex> lk(sh->mtx);
                    for (int c = 0; c < n; c++)
                        for (int j = k; j < n_src; j++) {
                            sh->act[(size_t)c * n_src + j] = 0;
                            sh->steer_ref[(size_t)c * n_src + j] = -1;
                        }
                    sh->start_src = -1;
                    sh->roll_gen++;
                    sh->dirty_w = true;
                }
                INFO("cudaDtvSubtract[{:s}]: sources {:d}.. cleared", unique_name, k);
                nlohmann::json r;
                r["cleared_from"] = k;
                conn.send_json_reply(r);
            });
        rest.register_get_callback(
            unique_name + "/status", [this, sh, n_src, n](kotekan::connectionInstance& conn) {
                nlohmann::json r;
                std::lock_guard<std::mutex> lk(sh->mtx);
                r["frames"] = sh->frames;
                r["seq"] = sh->seq;
                r["state_file"] = sh->state_file;
                r["last_error"] = sh->last_error;
                r["start_source"] = sh->start_src;
                r["start_frames_left"] = sh->start_left;
                r["lag_min"] = _uniform_lags ? nlohmann::json(_lags[0]) : nlohmann::json();
                r["n_lag"] = _uniform_lags ? nlohmann::json(_lags[1]) : nlohmann::json();
                nlohmann::json ch = nlohmann::json::array();
                for (int c = 0; c < n; c++) {
                    nlohmann::json e;
                    e["freq_id"] = _freq_ids[(size_t)c];
                    e["local_channel"] = _local_channels[(size_t)c];
                    e["lag_min"] = _lags[(size_t)2 * c];
                    e["n_lag"] = _lags[(size_t)2 * c + 1];
                    e["sources"] = _src[(size_t)c];
                    e["act"] = std::vector<int>(sh->act.begin() + (size_t)c * n_src,
                                                sh->act.begin() + (size_t)(c + 1) * n_src);
                    e["anchor_seq"] =
                        std::vector<long long>(sh->anchor_seq.begin() + (size_t)c * n_src,
                                               sh->anchor_seq.begin() + (size_t)(c + 1) * n_src);
                    std::vector<int> steered;
                    for (int k = 0; k < n_src; k++)
                        steered.push_back(sh->steer_ref[(size_t)c * n_src + k] >= 0);
                    e["steered"] = steered;
                    ch.push_back(e);
                }
                r["channels"] = ch;
                r["rolling"] = roll_status();
                conn.send_json_reply(r);
            });
        rest.register_post_callback(
            unique_name + "/rolling",
            [this, sh, n_src, n](kotekan::connectionInstance& conn, nlohmann::json& json) {
                std::vector<double> tau;
                std::vector<int> freeze;
                std::string save;
                try {
                    if (json.contains("tau_s")) {
                        if (json["tau_s"].is_number())
                            tau.assign((size_t)n_src, json["tau_s"].get<double>());
                        else
                            tau = json["tau_s"].get<std::vector<double>>();
                    }
                    if (json.contains("freeze"))
                        freeze = json["freeze"].get<std::vector<int>>();
                    save = json.value("save", std::string());
                    for (const char* key : {"enable", "reset"})
                        if (json.contains(key))
                            (void)json[key].get<bool>();
                    for (const char* key : {"interval", "min_explained", "max_power"})
                        if (json.contains(key))
                            (void)json[key].get<double>();
                } catch (const std::exception& ex) {
                    conn.send_error(std::string("bad /rolling request: ") + ex.what(),
                                    kotekan::HTTP_RESPONSE::BAD_REQUEST);
                    return;
                }
                const int interval = json.value("interval", 24);
                const double min_explained = json.value("min_explained", 0.05);
                const double max_power = json.value("max_power", 2.0);
                bool ok = tau.size() <= (size_t)n_src && freeze.size() <= (size_t)n_src
                          && interval >= 1 && interval <= 10000 && min_explained >= 0.0
                          && min_explained <= 1.0 && max_power > 0.0;
                for (double t : tau)
                    ok = ok && t > 0.0 && t <= 3600.0;
                if (!ok) {
                    conn.send_error("expected tau_s in (0, 3600] s and freeze for at most "
                                        + std::to_string(n_src)
                                        + " sources, interval 1..10000 frames, min_explained in "
                                          "[0, 1], max_power > 0",
                                    kotekan::HTTP_RESPONSE::BAD_REQUEST);
                    return;
                }
                nlohmann::json r;
                {
                    std::lock_guard<std::mutex> lk(sh->mtx);
                    if (json.contains("enable")) {
                        const bool on = json["enable"].get<bool>();
                        if (on && !sh->roll)
                            roll_reset_all();
                        sh->roll = on;
                    }
                    for (size_t k = 0; k < tau.size(); k++)
                        sh->roll_tau[k] = tau[k];
                    for (size_t k = 0; k < freeze.size(); k++)
                        sh->roll_freeze[k] = freeze[k] != 0;
                    if (json.contains("interval"))
                        sh->roll_interval = interval;
                    if (json.contains("min_explained"))
                        sh->roll_min_explained = min_explained;
                    if (json.contains("max_power"))
                        sh->roll_max_power = max_power;
                    if (json.value("reset", false)) {
                        roll_reset_all();
                        sh->roll_trip.assign((size_t)n, 0);
                    }
                    r = roll_status();
                }
                INFO("cudaDtvSubtract[{:s}]: rolling fit {:s}", unique_name, json.dump());
                std::string err;
                if (!save.empty() && !save_state_file(save, err)) {
                    conn.send_error(err, kotekan::HTTP_RESPONSE::INTERNAL_ERROR);
                    return;
                }
                conn.send_json_reply(r);
            });
        rest.register_post_callback(unique_name + "/steer", [this, sh, n_src,
                                                             n](kotekan::connectionInstance& conn,
                                                                nlohmann::json& json) {
            const int k = json.value("source", -1);
            if (k < 0 || k >= n_src) {
                conn.send_error("expected {\"source\": 0.." + std::to_string(n_src - 1)
                                    + ", \"ref_seq\": seq, \"channels\": [{\"freq_id\": f, "
                                      "\"phase\": [128], \"rate\": [128]}]} or {\"source\": k, "
                                      "\"stop\": true, \"freq_ids\": [...]}",
                                kotekan::HTTP_RESPONSE::BAD_REQUEST);
                return;
            }
            std::string err;
            std::vector<char> sel;
            std::vector<size_t> chans;
            std::vector<std::vector<float>> ph, rate;
            long long ref = -1;
            const bool stop = json.value("stop", false);
            try {
                if (stop) {
                    if (json.contains("freq_ids"))
                        select_channels(json["freq_ids"], _freq_ids, sel, err);
                } else {
                    ref = json.at("ref_seq").get<long long>();
                    for (const auto& e : json.at("channels")) {
                        const int f = e.at("freq_id").get<int>();
                        auto it = std::find(_freq_ids.begin(), _freq_ids.end(), f);
                        if (it == _freq_ids.end() || k >= _src[(size_t)(it - _freq_ids.begin())]) {
                            err = "freq_id " + std::to_string(f)
                                  + " is not a channel of this "
                                    "command with source slot "
                                  + std::to_string(k);
                            break;
                        }
                        chans.push_back((size_t)(it - _freq_ids.begin()));
                        ph.push_back(e.at("phase").get<std::vector<float>>());
                        rate.push_back(e.at("rate").get<std::vector<float>>());
                        bool ok =
                            ph.back().size() == DTV_INPUTS && rate.back().size() == DTV_INPUTS;
                        for (size_t i = 0; ok && i < DTV_INPUTS; i++)
                            ok = std::isfinite(ph.back()[i]) && std::isfinite(rate.back()[i]);
                        if (!ok) {
                            err = "freq_id " + std::to_string(f) + ": phase and rate must be "
                                  + std::to_string(DTV_INPUTS) + " finite numbers each";
                            break;
                        }
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("bad /steer request: ") + ex.what();
            }
            if (!err.empty()) {
                conn.send_error(err, kotekan::HTTP_RESPONSE::BAD_REQUEST);
                return;
            }
            nlohmann::json r;
            r["source"] = k;
            {
                std::lock_guard<std::mutex> lk(sh->mtx);
                if (stop) {
                    steer_bake(k, sel);
                    r["stopped"] = true;
                } else {
                    for (size_t q = 0; q < chans.size(); q++) {
                        const size_t ck = chans[q] * n_src + k;
                        const bool fresh = sh->steer_ref[ck] < 0;
                        std::copy(ph[q].begin(), ph[q].end(),
                                  sh->steer_ph.begin() + ck * DTV_INPUTS);
                        std::copy(rate[q].begin(), rate[q].end(),
                                  sh->steer_rate.begin() + ck * DTV_INPUTS);
                        sh->steer_ref[ck] = ref;
                        // the rolling fit has followed the response so far: the g in use stays as
                        // it is, and only the weights turn to the emitter
                        float psi[DTV_INPUTS];
                        if (fresh && steer_psi(ck, sh->seq, psi)) {
                            turn_g(&sh->g[ck * _n_lag * DTV_INPUTS], _n_lag, psi, -1.0f);
                            sh->dirty_g = true;
                        }
                    }
                    r["channels"] = chans.size();
                    r["ref_seq"] = ref;
                }
            }
            if (stop)
                INFO("cudaDtvSubtract[{:s}]: steering of source {:d} stopped", unique_name, k);
            else
                DEBUG("cudaDtvSubtract[{:s}]: steering source {:d} on {:d} channels from seq "
                      "{:d}",
                      unique_name, k, chans.size(), ref);
            conn.send_json_reply(r);
        });
        _sh->roll_thread = std::thread(&cudaDtvSubtract::roll_main, this);
    }
}

cudaDtvSubtract::~cudaDtvSubtract() {
    if (_owner && _band)
        kotekan::restServer::instance().remove_get_callback(unique_name + "/comb");
    if (_starter) {
        {
            std::lock_guard<std::mutex> lk(_sh->mtx);
            _sh->roll_stop = true;
        }
        _sh->roll_cv.notify_all();
        if (_sh->roll_thread.joinable())
            _sh->roll_thread.join();
        if (_sh->snap_event)
            cudaEventDestroy(_sh->snap_event);
        cudaFreeHost(_sh->snap_rxs);
        cudaFreeHost(_sh->snap_rss);
        cudaFreeHost(_sh->snap_pw);
    }
    if (_lam_event)
        cudaEventDestroy(_lam_event);
}

void cudaDtvSubtract::roll_reset_all() {
    std::fill(_sh->roll_reset.begin(), _sh->roll_reset.end(), 1);
    _sh->roll_gen++;
}

bool cudaDtvSubtract::steer_psi(size_t ck, long long seq, float* out) const {
    const long long ref = _sh->steer_ref[ck];
    if (ref < 0)
        return false;
    const double dt = (double)(seq - ref) * HOP_S;
    for (size_t i = 0; i < DTV_INPUTS; i++)
        out[i] = (float)(_sh->steer_ph[ck * DTV_INPUTS + i]
                         + (double)_sh->steer_rate[ck * DTV_INPUTS + i] * dt);
    return true;
}

void cudaDtvSubtract::steer_bake(int k, const std::vector<char>& sel) {
    float psi[DTV_INPUTS];
    for (size_t c = 0; c < _local_channels.size(); c++) {
        const size_t ck = c * _n_src + k;
        if ((!sel.empty() && !sel[c]) || !steer_psi(ck, _sh->seq, psi))
            continue;
        turn_wg(&_sh->w[ck * DTV_INPUTS], &_sh->g[ck * _n_lag * DTV_INPUTS], _n_lag, psi);
        _sh->steer_ref[ck] = -1;
        _sh->anchor_seq[ck] = _sh->seq;
        _sh->dirty_w = _sh->dirty_g = true;
    }
}

nlohmann::json cudaDtvSubtract::roll_status() const {
    const int n = (int)_local_channels.size();
    const DtvRollOutcome& o = _sh->roll_out;
    nlohmann::json r;
    r["enable"] = _sh->roll;
    r["tau_s"] = _sh->roll_tau;
    r["freeze"] = _sh->roll_freeze;
    r["interval"] = _sh->roll_interval;
    r["min_explained"] = _sh->roll_min_explained;
    r["max_power"] = _sh->roll_max_power;
    r["refits"] = _sh->roll_updates;
    r["holds"] = _sh->roll_holds;
    r["trips"] = _sh->roll_trips;
    r["failed_fits"] = _sh->roll_bad;
    r["last_refit_frame"] = _sh->roll_last;
    r["refit_ms"] = _sh->roll_ms;
    nlohmann::json ch = nlohmann::json::array();
    for (int c = 0; c < n; c++) {
        nlohmann::json e;
        e["freq_id"] = _freq_ids[(size_t)c];
        e["tripped"] = _sh->roll_trip[(size_t)c] != 0;
        if (o.trip.size() == (size_t)n) {
            e["power_ratio"] = o.ratio[(size_t)c];
            e["explained0"] = o.expl0[(size_t)c];
            e["weak"] = o.weak[(size_t)c] != 0;
            e["updated"] = std::vector<int>(o.upd.begin() + (size_t)c * _n_src,
                                            o.upd.begin() + (size_t)(c + 1) * _n_src);
            e["gain"] = std::vector<float>(o.gain.begin() + (size_t)c * _n_src,
                                           o.gain.begin() + (size_t)(c + 1) * _n_src);
            e["step"] = std::vector<float>(o.step.begin() + (size_t)c * _n_src,
                                           o.step.begin() + (size_t)(c + 1) * _n_src);
        }
        ch.push_back(e);
    }
    r["channels"] = ch;
    return r;
}

void cudaDtvSubtract::roll_main() {
    const int n = (int)_local_channels.size();
    const double frame_s = _num_times * HOP_S;
    const size_t blk = (size_t)_n_lag * DTV_INPUTS; // complex entries per (channel, source)
    std::vector<float> g_cur(_sh->g.size() * 2), g_new(_sh->g.size() * 2);
    std::vector<int> n_lag_ch((size_t)n);
    for (int c = 0; c < n; c++)
        n_lag_ch[(size_t)c] = _lags[(size_t)2 * c + 1];
    float psi[DTV_INPUTS];
    DtvRollSnapshot s;
    s.n_chan = n;
    s.n_src = _n_src;
    s.n_lag = _n_lag;
    s.n_lag_ch = n_lag_ch.data();
    s.ni = DTV_INPUTS;
    s.rxs = _sh->snap_rxs;
    s.rss = _sh->snap_rss;
    s.pw = _sh->snap_pw;
    std::unique_lock<std::mutex> lk(_sh->mtx);
    for (;;) {
        _sh->roll_cv.wait(lk, [this] { return _sh->roll_stop || _sh->roll_solving; });
        if (_sh->roll_stop)
            return;
        DtvRollParams p;
        p.freeze = _sh->roll_freeze;
        p.min_explained = _sh->roll_min_explained;
        p.max_power = _sh->roll_max_power;
        for (int k = 0; k < _n_src; k++)
            p.warm.push_back(std::max((long)_sh->roll_interval,
                                      std::lround(_sh->roll_tau[(size_t)k] / frame_s)));
        std::memcpy(g_cur.data(), _sh->g.data(), g_cur.size() * sizeof(float));
        s.act = _sh->snap_act.data();
        s.since = _sh->snap_since.data();
        const long gen = _sh->snap_gen;
        lk.unlock();

        const auto t0 = std::chrono::steady_clock::now();
        g_new = g_cur;
        DtvRollOutcome o = dtv_roll_step(s, p, g_cur.data(), g_new.data());
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();

        lk.lock();
        _sh->roll_solving = false;
        if (gen != _sh->roll_gen || !_sh->roll)
            continue;
        std::string tripped, weak_on, weak_off;
        for (int c = 0; c < n; c++) {
            if (o.trip[(size_t)c]) {
                for (int k = 0; k < _n_src; k++) {
                    int& a = _sh->act[(size_t)c * _n_src + k];
                    a = std::min(a, 1);
                }
                _sh->roll_trip[(size_t)c] = 1;
                _sh->roll_trips++;
                _sh->dirty_g = true; // uploads act with g
                tripped += fmt::format(" {:d}:{:.3g}", _freq_ids[(size_t)c], o.ratio[(size_t)c]);
            }
            const bool was_weak =
                _sh->roll_out.weak.size() == (size_t)n && _sh->roll_out.weak[(size_t)c];
            if (o.weak[(size_t)c]) {
                _sh->roll_holds++;
                if (!was_weak)
                    weak_on +=
                        fmt::format(" {:d}:{:.3f}", _freq_ids[(size_t)c], o.expl0[(size_t)c]);
            } else if (was_weak) {
                weak_off += fmt::format(" {:d}", _freq_ids[(size_t)c]);
            }
            for (int k = 0; k < _n_src; k++) {
                const size_t ck = (size_t)c * _n_src + k;
                if (!o.upd[ck] || _sh->act[ck] != 2)
                    continue;
                std::memcpy(&_sh->g[ck * blk], &g_new[ck * blk * 2], blk * sizeof(float2));
                // fitted to the turned weights of the snapshot: kept as the anchor's
                if (steer_psi(ck, _sh->snap_seq, psi))
                    turn_g(&_sh->g[ck * blk], _n_lag, psi, -1.0f);
                _sh->dirty_g = true;
            }
        }
        _sh->roll_updates++;
        _sh->roll_bad += o.n_bad;
        _sh->roll_last = _sh->snap_frame;
        _sh->roll_ms = ms;
        _sh->roll_out = std::move(o);
        lk.unlock();
        if (!tripped.empty())
            WARN("cudaDtvSubtract: rolling fit: residual / input power above {:g}; stopped "
                 "subtracting on freq_id:ratio{:s} until the next load",
                 p.max_power, tripped);
        if (!weak_on.empty())
            INFO("cudaDtvSubtract: rolling fit: source 0 explains less than {:g}; holding g of "
                 "freq_id:fraction{:s}",
                 p.min_explained, weak_on);
        if (!weak_off.empty())
            INFO("cudaDtvSubtract: rolling fit: refitting again on freq_ids{:s}", weak_off);
        lk.lock();
    }
}

bool cudaDtvSubtract::save_state_file(const std::string& path, std::string& err) {
    const int n = (int)_local_channels.size();
    std::vector<float2> w, g;
    std::vector<int> act;
    {
        std::lock_guard<std::mutex> lk(_sh->mtx);
        w = _sh->w;
        g = _sh->g;
        act = _sh->act;
        float psi[DTV_INPUTS];
        for (size_t ck = 0; ck < act.size(); ck++)
            if (steer_psi(ck, _sh->seq, psi))
                turn_wg(&w[ck * DTV_INPUTS], &g[ck * _n_lag * DTV_INPUTS], _n_lag, psi);
    }
    const std::string tmp = path + ".tmp";
    {
        std::ofstream fh(tmp, std::ios::binary | std::ios::trunc);
        if (!fh) {
            err = "cannot write " + tmp;
            return false;
        }
        DtvStateHdr h{DTV_STATE_MAGIC, DTV_STATE_VERSION, n,      DTV_INPUTS,
                      _lags[1],        _lags[0],          _n_src, 0};
        if (!_uniform_lags) {
            h.version = DTV_STATE_VERSION_LAGS;
            h.n_lag = h.lag_min = 0;
        }
        fh.write(reinterpret_cast<const char*>(&h), sizeof(h));
        for (int c = 0; c < n; c++) {
            const int lo = _lags[(size_t)2 * c], nl = _lags[(size_t)2 * c + 1];
            int n_set = 0, subtract = 0;
            for (int k = 0; k < _n_src; k++) {
                const int a = act[(size_t)c * _n_src + k];
                if (a >= 1)
                    n_set = k + 1;
                if (a >= 2)
                    subtract = 1;
            }
            if (_uniform_lags) {
                const DtvStateRec rec{_freq_ids[(size_t)c], n_set, subtract, 0};
                fh.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
            } else {
                const DtvStateRecLags rec{_freq_ids[(size_t)c], n_set, subtract, lo, nl, {0, 0, 0}};
                fh.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
            }
            fh.write(reinterpret_cast<const char*>(&w[(size_t)c * _n_src * DTV_INPUTS]),
                     (size_t)_n_src * DTV_INPUTS * sizeof(float2));
            // the record's own lags: the first nl of each source's block
            for (int k = 0; k < _n_src; k++)
                fh.write(reinterpret_cast<const char*>(
                             &g[((size_t)c * _n_src + k) * _n_lag * DTV_INPUTS]),
                         (size_t)nl * DTV_INPUTS * sizeof(float2));
        }
        if (!fh) {
            err = "write to " + tmp + " failed";
            return false;
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        err = "cannot rename " + tmp + " to " + path;
        return false;
    }
    return true;
}

bool cudaDtvSubtract::load_state_file(const std::string& path, bool partial,
                                      std::vector<std::int32_t>& missing, std::string& err) {
    const int n = (int)_local_channels.size();
    std::ifstream fh(path, std::ios::binary);
    if (!fh) {
        err = "cannot open " + path;
        return false;
    }
    DtvStateHdr h;
    fh.read(reinterpret_cast<char*>(&h), sizeof(h));
    const bool per_rec = h.version == DTV_STATE_VERSION_LAGS;
    if (!fh || h.magic != DTV_STATE_MAGIC || (h.version != DTV_STATE_VERSION && !per_rec)) {
        err = path + ": not a DTV state file (magic/version)";
        return false;
    }
    if (h.n_inputs != DTV_INPUTS || h.n_src < 1 || h.n_src > DTV_MAX_SRC) {
        err = path + ": " + std::to_string(h.n_src) + " sources, " + std::to_string(h.n_inputs)
              + " inputs; expected 1.." + std::to_string(DTV_MAX_SRC) + " and "
              + std::to_string(DTV_INPUTS);
        return false;
    }
    std::vector<float2> w((size_t)n * _n_src * DTV_INPUTS, make_float2(0.0f, 0.0f));
    std::vector<float2> g((size_t)n * _n_src * _n_lag * DTV_INPUTS, make_float2(0.0f, 0.0f));
    std::vector<int> act((size_t)n * _n_src, 0);
    std::vector<float2> rw((size_t)h.n_src * DTV_INPUTS), rg;
    std::vector<char> loaded((size_t)n, 0);
    int matched = 0;
    for (int r = 0; r < h.n_chan; r++) {
        int freq_id, n_set, subtract, lo = h.lag_min, nl = h.n_lag;
        if (per_rec) {
            DtvStateRecLags rec;
            fh.read(reinterpret_cast<char*>(&rec), sizeof(rec));
            freq_id = rec.freq_id;
            n_set = rec.n_src_set;
            subtract = rec.subtract;
            lo = rec.lag_min;
            nl = rec.n_lag;
        } else {
            DtvStateRec rec;
            fh.read(reinterpret_cast<char*>(&rec), sizeof(rec));
            freq_id = rec.freq_id;
            n_set = rec.n_src_set;
            subtract = rec.subtract;
        }
        if (fh && (nl < 1 || nl > DTV_MAX_LAGS)) {
            err = path + ": record " + std::to_string(r) + " has " + std::to_string(nl) + " lags";
            return false;
        }
        rg.resize((size_t)h.n_src * nl * DTV_INPUTS);
        fh.read(reinterpret_cast<char*>(rw.data()), rw.size() * sizeof(float2));
        fh.read(reinterpret_cast<char*>(rg.data()), rg.size() * sizeof(float2));
        if (!fh) {
            err = path + ": truncated at record " + std::to_string(r);
            return false;
        }
        for (int c = 0; c < n; c++) {
            if (_freq_ids[(size_t)c] != freq_id)
                continue;
            if (lo != _lags[(size_t)2 * c] || nl != _lags[(size_t)2 * c + 1]) {
                err =
                    fmt::format("{:s}: freq_id {:d} has lags {:d}..{:d}; this command's {:d}..{:d}",
                                path, freq_id, lo, lo + nl - 1, _lags[(size_t)2 * c],
                                _lags[(size_t)2 * c] + _lags[(size_t)2 * c + 1] - 1);
                return false;
            }
            matched++;
            loaded[(size_t)c] = 1;
            const int ks = std::min({n_set, h.n_src, _src[(size_t)c]});
            for (int k = 0; k < ks; k++) {
                std::memcpy(&w[((size_t)c * _n_src + k) * DTV_INPUTS], &rw[(size_t)k * DTV_INPUTS],
                            DTV_INPUTS * sizeof(float2));
                std::memcpy(&g[((size_t)c * _n_src + k) * _n_lag * DTV_INPUTS],
                            &rg[(size_t)k * nl * DTV_INPUTS],
                            (size_t)nl * DTV_INPUTS * sizeof(float2));
                act[(size_t)c * _n_src + k] = subtract ? 2 : 1;
            }
        }
    }
    if (matched == 0) {
        err = path + ": none of its " + std::to_string(h.n_chan)
              + " channels is one of this "
                "command's";
        return false;
    }
    missing.clear();
    for (int c = 0; c < n; c++)
        if (!loaded[(size_t)c])
            missing.push_back(_freq_ids[(size_t)c]);
    if (!missing.empty() && !partial) {
        err = fmt::format("{:s}: no record for {:d} of this command's {:d} channels (freq_ids {}); "
                          "load with \"partial\": true to leave them off",
                          path, (int)missing.size(), n, fmt::join(missing, ","));
        return false;
    }
    std::lock_guard<std::mutex> lk(_sh->mtx);
    // A source's rolling sums restart when it starts or its w changes, and so do the sums of the
    // sources after it, whose input it changes.
    for (int c = 0; c < n; c++) {
        bool restart = false;
        for (int k = 0; k < _n_src; k++) {
            const size_t ck = (size_t)c * _n_src + k;
            restart = restart
                      || (act[ck] >= 1
                          && (_sh->act[ck] < 1
                              || std::memcmp(&w[ck * DTV_INPUTS], &_sh->w[ck * DTV_INPUTS],
                                             DTV_INPUTS * sizeof(float2))
                                     != 0));
            if (restart)
                _sh->roll_reset[ck] = 1;
        }
    }
    _sh->roll_trip.assign((size_t)n, 0);
    _sh->roll_gen++;
    for (int c = 0; c < n; c++)
        for (int k = 0; loaded[(size_t)c] && k < _n_src; k++) {
            _sh->steer_ref[(size_t)c * _n_src + k] = -1;
            _sh->anchor_seq[(size_t)c * _n_src + k] = _sh->seq;
        }
    _sh->w.swap(w);
    _sh->g.swap(g);
    _sh->act.swap(act);
    _sh->dirty_w = _sh->dirty_g = true;
    _sh->start_src = -1;
    _sh->state_file = path;
    _sh->last_error.clear();
    INFO("cudaDtvSubtract: {:s}: {:d} of this command's {:d} channels loaded", path, matched, n);
    return true;
}

cudaEvent_t cudaDtvSubtract::execute(cudaPipelineState& pipestate,
                                     const std::vector<cudaEvent_t>&) {
    pre_execute();
    record_start_event();
    const cudaStream_t stream = device.getStream(cuda_stream_id);

    // The frame the copy before this command just enqueued, in the ring. Whole frames: the ring
    // is a multiple of the frame.
    std::int64_t cursor = 0;
    try {
        cursor = pipestate.get_int(_ring->buffer_name);
    } catch (const std::out_of_range&) {
        FATAL_ERROR("cudaDtvSubtract: no ring offset for {:s} in the pipeline state; a "
                    "cudaCopyToRingbuffer into it must come before this command",
                    _ring->buffer_name);
    }
    const size_t start = (size_t)cursor % _ring_buffer_size;
    if (start + _input_size > _ring_buffer_size)
        FATAL_ERROR("cudaDtvSubtract: frame at ring offset {:d} wraps the {:d}-byte ring", start,
                    _ring_buffer_size);
    auto* d_frame =
        static_cast<unsigned char*>(device.get_gpu_memory(_gpu_mem_output, _ring_buffer_size))
        + start;
    // The ring's metadata are its first frame's: the frame's fpga_seq_num follows from its
    // offset, as for the ring's readers.
    const std::shared_ptr<chordMetadata> meta =
        std::dynamic_pointer_cast<chordMetadata>(_ring->get_metadata(0));
    const long long seq0 = meta ? meta->get_fpga_seq_num()
                                      + meta->get_time_downsampling_fpga()
                                            * (long long)((size_t)cursor / meta->sample_bytes())
                                : 0;

    if (_band) {
        if (!meta || !meta->has_coarse_freq())
            FATAL_ERROR("cudaDtvSubtract {:s}: dtv_freq_ids_max needs the frames' coarse "
                        "frequencies",
                        unique_name);
        const std::vector<int> coarse = meta->get_coarse_freq();
        if (!_watch.planned())
            plan(coarse, stream);
        else if (_watch.changed(coarse))
            FATAL_ERROR("{:s}", _watch.change_message(unique_name, coarse));
    } else if (!_checked_freqs) {
        const int n = (int)_local_channels.size();
        if (meta && meta->has_coarse_freq()) {
            const std::vector<int> coarse = meta->get_coarse_freq();
            for (int c = 0; c < n; c++) {
                const int f = _local_channels[(size_t)c];
                if (f >= (int)coarse.size() || coarse[(size_t)f] != _freq_ids[(size_t)c])
                    FATAL_ERROR("cudaDtvSubtract: local channel {:d} carries freq_id {:d}, config "
                                "expects {:d}",
                                f, f < (int)coarse.size() ? coarse[(size_t)f] : -1,
                                _freq_ids[(size_t)c]);
            }
        } else {
            WARN("cudaDtvSubtract: the frames carry no coarse frequencies (test data?); "
                 "dtv_freq_ids are taken on trust");
        }
        _checked_freqs = true;
    }
    if (meta) {
        out.set_metadata(meta);
        out.get_metadata()->set_fpga_seq_num(seq0);
    }
    const int n = (int)_local_channels.size();
    unsigned char* d_out = out.get_ndarray().data();
    auto* hdr = reinterpret_cast<DtvOutHdr*>(_hdr_stage.data());
    hdr->seq0 = seq0;
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_out, _hdr_stage.data(), _hdr_stage.size(),
                                     cudaMemcpyHostToDevice, stream));
    if (n == 0)
        return record_end_event();

    const size_t w_bytes = (size_t)n * _n_src * DTV_INPUTS * sizeof(float2);
    const size_t g_bytes = (size_t)n * _n_src * _n_lag * DTV_INPUTS * sizeof(float2);
    const size_t gs_bytes = (size_t)n * _n_src * 2 * dtv_l16(_n_lag) * DTV_INPUTS * sizeof(float);
    const size_t act_bytes = (size_t)n * _n_src * sizeof(int);
    const size_t cov_bytes = (size_t)n * DTV_INPUTS * DTV_INPUTS * sizeof(float2);
    const size_t q_bytes = (size_t)n * DTV_INPUTS * sizeof(float2);
    const size_t rss_bytes = (size_t)n * _n_src * _n_lag * sizeof(float2);
    const size_t pw_bytes = (size_t)3 * n * sizeof(float);
    auto* d_x = (float*)dev("_x");
    auto* d_s = (float2*)dev("_s");
    auto* d_w = (float2*)dev("_w");
    auto* d_g = (float*)dev("_g");
    auto* d_w_anchor = (float2*)dev("_w_anchor");
    auto* d_g_anchor = (float*)dev("_g_anchor");
    auto* d_psi = (float*)dev("_psi");
    auto* d_act = (int*)dev("_act");
    auto* d_sel = (const int*)dev("_sel");
    auto* d_lags = (const int*)dev("_lags");
    auto* d_cov = (float2*)dev("_cov");
    auto* d_q1 = (float2*)dev("_q1");
    auto* d_q2 = (float2*)dev("_q2");
    auto* d_wtmp = (float2*)dev("_wtmp");
    auto* d_pwtmp = (float*)dev("_pwtmp");
    auto* d_lam = (float*)dev("_lam");
    auto* d_ref = (int*)dev("_ref");
    auto* d_acc_rxs = (float2*)dev("_acc_rxs");
    auto* d_acc_rss = (float2*)dev("_acc_rss");
    auto* d_acc_pw = (float*)dev("_acc_pw");

    // The eigenvalues and weights of a finished eigen start, once their copies have landed.
    if (_lam_pending && cudaEventQuery(_lam_event) == cudaSuccess) {
        _lam_pending = false;
        std::lock_guard<std::mutex> lk(_sh->mtx);
        if (!_sh->dirty_w)
            _sh->w.assign(_w_stage.begin(), _w_stage.end());
        std::string s;
        for (int c = 0; c < n; c++)
            s += fmt::format(" {:d}:{:.1f}/{:.1f}", _freq_ids[(size_t)c], _lam_stage[(size_t)c * 4],
                             _lam_stage[(size_t)c * 4 + 1]);
        INFO("cudaDtvSubtract: eigen start of source {:d} done; whitened lambda1/lambda2 per "
             "freq_id:{:s}",
             _lam_src, s);
    }

    // State changes from the REST side, under the shared lock; the uploads are pageable copies,
    // which return once the bytes are staged.
    int start_src = -1, start_total = 0;
    bool do_cov = false, do_finish = false, do_steer = false;
    bool roll = false, roll_ready = false;
    bool src_on[DTV_MAX_SRC]; // any channel observing source k
    std::vector<char> start_sel;
    DtvDecay lam = {};
    {
        std::lock_guard<std::mutex> lk(_sh->mtx);
        _sh->seq = seq0;
        // a finished snapshot copy goes to the refit thread
        if (_sh->roll_copying) {
            const cudaError_t e = cudaEventQuery(_sh->snap_event);
            if (e == cudaSuccess) {
                _sh->roll_copying = false;
                _sh->roll_solving = roll_ready = true;
            } else if (e != cudaErrorNotReady) {
                CHECK_CUDA_ERROR(e);
            }
        }
        const size_t blk = (size_t)_n_lag * DTV_INPUTS;
        if (_sh->start_src >= 0 && _sh->start_left > 0) {
            start_src = _sh->start_src;
            do_cov = true;
            if (_sh->start_left == _sh->start_total) {
                CHECK_CUDA_ERROR(cudaMemsetAsync(d_cov, 0, cov_bytes, stream));
                CHECK_CUDA_ERROR(cudaMemsetAsync(d_q1, 0, q_bytes, stream));
                CHECK_CUDA_ERROR(cudaMemsetAsync(d_q2, 0, q_bytes, stream));
            }
            if (--_sh->start_left == 0) {
                do_finish = true;
                start_total = _sh->start_total;
                _sh->start_src = -1;
                start_sel = _sh->start_sel;
                for (int c = 0; c < n; c++) {
                    const size_t ck = (size_t)c * _n_src + start_src;
                    if (start_src >= _src[(size_t)c] || !start_sel[(size_t)c]) {
                        start_sel[(size_t)c] = 0;
                        continue;
                    }
                    // the g of a subtracting source does not fit its new weights: it subtracts
                    // nothing until the rolling fit or a load gives it one
                    if (_sh->act[ck] == 2 || _sh->start_subtract) {
                        std::fill(_sh->g.begin() + ck * blk, _sh->g.begin() + (ck + 1) * blk,
                                  make_float2(0.0f, 0.0f));
                        _sh->act[ck] = 2;
                    }
                    _sh->act[ck] = std::max(_sh->act[ck], 1);
                    _sh->steer_ref[ck] = -1;
                    _sh->anchor_seq[ck] = seq0;
                    for (int k = start_src; k < _n_src; k++)
                        _sh->roll_reset[(size_t)c * _n_src + k] = 1;
                }
                _sh->roll_gen++;
                _sh->dirty_g = true; // uploads act with g
            }
        }
        const bool upload = _sh->dirty_w || _sh->dirty_g;
        if (upload) {
            if (_sh->dirty_w)
                CHECK_CUDA_ERROR(cudaMemcpyAsync(d_w_anchor, _sh->w.data(), w_bytes,
                                                 cudaMemcpyHostToDevice, stream));
            // g de-interleaved as the fused pass takes it, zero where a source does not subtract
            const size_t l16_blk = dtv_l16(_n_lag) * DTV_INPUTS;
            _g_upload.assign(gs_bytes / sizeof(float), 0.0f);
            for (size_t ck = 0; ck < _sh->act.size(); ck++) {
                if (_sh->act[ck] < 2)
                    continue;
                const float2* g = _sh->g.data() + ck * blk;
                float* re = _g_upload.data() + ck * 2 * l16_blk;
                float* im = re + l16_blk;
                for (size_t q = 0; q < blk; q++) {
                    re[q] = g[q].x;
                    im[q] = g[q].y;
                }
            }
            CHECK_CUDA_ERROR(cudaMemcpyAsync(d_g_anchor, _g_upload.data(), gs_bytes,
                                             cudaMemcpyHostToDevice, stream));
            CHECK_CUDA_ERROR(
                cudaMemcpyAsync(d_act, _sh->act.data(), act_bytes, cudaMemcpyHostToDevice, stream));
            _sh->dirty_w = _sh->dirty_g = false;
        }
        // the turn of each steered source at the middle of the frame (zero elsewhere); the weights
        // and g in use follow from the anchors whenever either changes
        bool steering = false;
        for (size_t ck = 0; ck < _sh->steer_ref.size(); ck++)
            if (steer_psi(ck, seq0 + _num_times / 2, &_psi_stage[ck * DTV_INPUTS]))
                steering = true;
        if (steering) {
            for (size_t ck = 0; ck < _sh->steer_ref.size(); ck++)
                if (_sh->steer_ref[ck] < 0)
                    std::fill(_psi_stage.begin() + ck * DTV_INPUTS,
                              _psi_stage.begin() + (ck + 1) * DTV_INPUTS, 0.0f);
        } else if (upload) {
            std::fill(_psi_stage.begin(), _psi_stage.end(), 0.0f);
        }
        do_steer = steering || upload;
        if (do_steer)
            CHECK_CUDA_ERROR(cudaMemcpyAsync(d_psi, _psi_stage.data(),
                                             _psi_stage.size() * sizeof(float),
                                             cudaMemcpyHostToDevice, stream));
        for (int k = 0; k < _n_src; k++) {
            src_on[k] = false;
            for (int c = 0; c < n; c++)
                src_on[k] = src_on[k] || _sh->act[(size_t)c * _n_src + k] >= 1;
        }
        roll = _sh->roll;
        if (roll) {
            for (int c = 0; c < n; c++)
                for (int k = 0; k < _n_src; k++) {
                    const size_t ck = (size_t)c * _n_src + k;
                    if (!_sh->roll_reset[ck])
                        continue;
                    CHECK_CUDA_ERROR(cudaMemsetAsync(d_acc_rxs + ck * _n_lag * DTV_INPUTS, 0,
                                                     (size_t)_n_lag * DTV_INPUTS * sizeof(float2),
                                                     stream));
                    CHECK_CUDA_ERROR(cudaMemsetAsync(d_acc_rss + ck * _n_lag, 0,
                                                     (size_t)_n_lag * sizeof(float2), stream));
                    if (k == 0)
                        for (int q = 0; q < 3; q++)
                            CHECK_CUDA_ERROR(
                                cudaMemsetAsync(d_acc_pw + q * n + c, 0, sizeof(float), stream));
                    _sh->roll_reset[ck] = 0;
                    _sh->roll_since[ck] = 0;
                }
            for (int k = 0; k < _n_src; k++)
                lam.lam[k] = (float)std::exp(-_num_times * HOP_S / _sh->roll_tau[(size_t)k]);
        }
        _sh->frames++;
    }
    if (roll_ready)
        _sh->roll_cv.notify_one();

    CHECK_CUDA_ERROR(
        cudaMemsetAsync(d_out + _layout.off_ps, 0, _layout.bytes - _layout.off_ps, stream));

    float* d_ps = (float*)(d_out + _layout.off_ps);
    if (do_steer)
        launch_dtv_steer(d_w_anchor, d_g_anchor, d_psi, n, _n_src, _n_lag, d_w, d_g, stream);
    launch_dtv_shift(d_s, n, _n_src, _num_times, stream);
    launch_dtv_decode(d_frame, d_sel, d_w, d_act, n, _n_src, _num_local_freq, _num_times, d_x,
                      (float*)(d_out + _layout.off_pw_raw), d_s, d_ps, stream);
    for (int k = 0; k < _n_src; k++) {
        if (do_cov && k == start_src) {
            launch_dtv_cov(d_x, n, _num_times, d_cov, stream);
            if (do_finish) {
                launch_dtv_pick_ref(d_cov, n, d_ref, stream);
                launch_beam_eig(d_cov, n, start_total * _num_times, 0, _eig_iters, d_q1, d_q2,
                                d_wtmp, d_pwtmp, d_lam, stream, d_ref);
                // the new weights, unturned, on the channels the start re-points
                for (int c = 0; c < n; c++) {
                    if (!start_sel[(size_t)c])
                        continue;
                    const size_t off = ((size_t)c * _n_src + k) * DTV_INPUTS;
                    for (float2* dst : {d_w_anchor + off, d_w + off})
                        CHECK_CUDA_ERROR(cudaMemcpyAsync(dst, d_wtmp + (size_t)c * DTV_INPUTS,
                                                         DTV_INPUTS * sizeof(float2),
                                                         cudaMemcpyDeviceToDevice, stream));
                }
                // source k's timestream again, with the new weights
                CHECK_CUDA_ERROR(cudaMemset2DAsync(d_ps + k, (size_t)_n_src * sizeof(float), 0,
                                                   sizeof(float), n, stream));
                launch_dtv_beam(d_x, d_w, d_act, k, n, _n_src, _num_times, d_s, d_ps, stream);
                CHECK_CUDA_ERROR(cudaMemcpyAsync(_lam_stage.data(), d_lam,
                                                 _lam_stage.size() * sizeof(float),
                                                 cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA_ERROR(cudaMemcpyAsync(_w_stage.data(), d_w_anchor, w_bytes,
                                                 cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA_ERROR(cudaEventRecord(_lam_event, stream));
                _lam_pending = true;
                _lam_src = k;
            }
        }
        // the pass of source k also forms the timestream of source k + 1
        if (!src_on[k] && !(k + 1 < _n_src && src_on[k + 1]))
            continue;
        launch_dtv_rss(d_s, d_act, d_lags, k, n, _n_src, _num_times, _n_lag,
                       (float2*)(d_out + _layout.off_rss), stream);
        launch_dtv_fused(d_x, d_s, d_g, d_w, d_act, d_lags, k, n, _n_src, _num_times, _n_lag,
                         (float2*)(d_out + _layout.off_rxs), d_ps, stream);
    }
    launch_dtv_encode(d_x, d_sel, d_act, n, _n_src, _num_local_freq, _num_times, d_frame,
                      (float*)(d_out + _layout.off_pw_res), stream);
    if (roll) {
        launch_dtv_roll_accum(
            (const float2*)(d_out + _layout.off_rxs), (const float2*)(d_out + _layout.off_rss),
            (const float*)(d_out + _layout.off_pw_raw), (const float*)(d_out + _layout.off_pw_res),
            n, _n_src, _n_lag, lam, d_acc_rxs, d_acc_rss, d_acc_pw, stream);
        std::lock_guard<std::mutex> lk(_sh->mtx);
        for (long& v : _sh->roll_since)
            v++;
        if (++_sh->roll_frames >= _sh->roll_interval && !_sh->roll_copying && !_sh->roll_solving) {
            CHECK_CUDA_ERROR(
                cudaMemcpyAsync(_sh->snap_rxs, d_acc_rxs, g_bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERROR(cudaMemcpyAsync(_sh->snap_rss, d_acc_rss, rss_bytes,
                                             cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERROR(
                cudaMemcpyAsync(_sh->snap_pw, d_acc_pw, pw_bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERROR(cudaMemsetAsync(d_acc_pw + n, 0, 2 * n * sizeof(float), stream));
            CHECK_CUDA_ERROR(cudaEventRecord(_sh->snap_event, stream));
            _sh->snap_act = _sh->act;
            _sh->snap_since = _sh->roll_since;
            _sh->snap_gen = _sh->roll_gen;
            _sh->snap_frame = _sh->frames;
            _sh->snap_seq = seq0;
            _sh->roll_copying = true;
            _sh->roll_frames = 0;
        }
    }
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_out + _layout.off_act, d_act, act_bytes,
                                     cudaMemcpyDeviceToDevice, stream));
    CHECK_CUDA_ERROR(
        cudaMemcpyAsync(d_out + _layout.off_w, d_w, w_bytes, cudaMemcpyDeviceToDevice, stream));
    return record_end_event();
}
