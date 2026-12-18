#include "cudaGnssMirrorInject.hpp"

#include "cudaGnssMirrorPack.hpp" // for launch_mirror_pack
#include "cudaUtils.hpp"          // for CHECK_CUDA_ERROR
#include "gnssCombPlan.hpp"       // for plan_chain_comb, comb_reply
#include "gnssGpuChain.hpp"       // for ctl_bytes, LANES_PROMPT
#include "gnssMirrorFeed.hpp"     // for Board
#include "gnssMirrorPack.hpp"     // for plan_frame, write_ctl, MIRROR_N_PRN, MIRROR_LANES
#include "kotekanLogging.hpp"     // for FATAL_ERROR, INFO
#include "restServer.hpp"         // for restServer

#include "json.hpp" // for json

#include <algorithm>         // for find
#include <chordMetadata.hpp> // for chordMetadata
#include <chrono>            // for steady_clock
#include <cstring>           // for memcpy, memset
#include <map>               // for map
#include <mutex>             // for mutex, lock_guard

using kotekan::bufferContainer;
using kotekan::Config;
namespace mir = gnss::mirror;

REGISTER_CUDA_COMMAND(cudaGnssMirrorInject);

namespace {
double steady_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
} // namespace

cudaGnssMirrorInject::cudaGnssMirrorInject(Config& config, const std::string& unique_name,
                                           bufferContainer& host_buffers,
                                           cudaDeviceInterface& device, int instance_num) :
    cudaCommand(config, unique_name, host_buffers, device, instance_num),
    _buffer_depth(config.get<int>(unique_name, "buffer_depth")),
    _num_times(config.get<int>(unique_name, "num_times")),
    _num_elements(config.get<int>(unique_name, "num_elements")),
    _num_local_freq(config.get<int>(unique_name, "num_local_freq")),
    _voltage_name(config.get<std::string>(unique_name, "voltage_name")),
    _synth_name(config.get<std::string>(unique_name, "gnss_synth_name")),
    _ctl_name(config.get<std::string>(unique_name, "gnss_rows_ctl_name")),
    _lane_pitch(config.get<int>(unique_name, "synth_lane_pitch")),
    voltage(_voltage_name, "E",
            std::array<std::ptrdiff_t, 4>{_buffer_depth * _num_times, _num_local_freq, 2,
                                          _num_elements / 2},
            std::array<std::string, 4>{"T", "F", "P", "D"},
            std::array<std::ptrdiff_t, 4>{1, 1, 1, 1}, *this) {
    using mir::MIRROR_LANES;
    using mir::MIRROR_N_PRN;
    _row = gnss_gpu::gpu_row(config.get<nlohmann::json>(unique_name, "gnss_row"));
    const std::vector<gnss_gpu::GpuRow> rows = gnss_gpu::gpu_rows(config, unique_name);
    _ctl_array_bytes = rows.back().ctl_offset + rows.back().ctl_bytes;
    if (std::none_of(rows.begin(), rows.end(),
                     [&](const gnss_gpu::GpuRow& r) { return r.tag() == _row.tag(); }))
        FATAL_ERROR("cudaGnssMirrorInject: gnss_row {:s} is not in the half's gnss_rows",
                    _row.name);
    // A row given by its band names its channels by freq_id, and the frames say which it has.
    if (!_row.band)
        _fids = config.get<std::vector<int>>(unique_name, "channel_ids");
    _hops_per_record = config.get<int>(unique_name, "hops_per_record");
    _fft_len = config.get<int64_t>(unique_name, "fft_length");
    _max_age_s = config.get_default<double>(unique_name, "max_model_age_s", 2.0);
    _min_present = config.get_default<double>(unique_name, "min_present", 1.0);
    const int n_chan = _row.max_chan;
    _n_rec = _num_times / _hops_per_record;
    if ((!_row.band && (int)_fids.size() != n_chan) || _row.n_prn != MIRROR_N_PRN
        || _row.lanes != MIRROR_LANES * MIRROR_N_PRN || _num_times % _hops_per_record
        || _row.ctl_bytes != gnss_gpu::ctl_bytes(MIRROR_N_PRN, n_chan))
        FATAL_ERROR("cudaGnssMirrorInject: gnss_row {:s} must be {:d} PRN on {:d} lanes with "
                    "channel_ids for its {:d} channels, and records must tile the frame",
                    _row.name, MIRROR_N_PRN, MIRROR_LANES * MIRROR_N_PRN, n_chan);
    if (_row.lane_base < 0 || _row.lane_base % 16 || _lane_pitch % 16
        || _row.lane_base + _row.lanes > _lane_pitch)
        FATAL_ERROR("cudaGnssMirrorInject: lanes [{:d}, {:d}) do not fit a synth lane axis of {:d} "
                    "on 16-lane tile rows",
                    _row.lane_base, _row.lane_base + _row.lanes, _lane_pitch);
    _synth_channels = config.get<std::vector<std::int32_t>>(unique_name, "gnss_synth_channels");
    if (_row.band != config.exists(unique_name, "gnss_synth_channels_max"))
        FATAL_ERROR("cudaGnssMirrorInject: gnss_synth_channels_max must be set with a gnss_row "
                    "given by its band, and only then");
    if (_row.band) {
        _synth_max = config.get<int>(unique_name, "gnss_synth_channels_max");
    } else {
        _synth_n_chan = _synth_max = (int)_synth_channels.size();
        map_channels(_synth_channels);
    }

    _off_run = (size_t)n_chan * _num_times;
    _off_rot = (_off_run + (size_t)_n_rec * MIRROR_N_PRN + 7) / 8 * 8;
    _off_scale = _off_rot + sizeof(double) * 3 * MIRROR_N_PRN;
    _off_ctl = (_off_scale + sizeof(float) * n_chan + 15) / 16 * 16;
    _stage_bytes = (_off_ctl + _row.ctl_bytes + 15) / 16 * 16;
    CHECK_CUDA_ERROR(
        cudaHostAlloc((void**)&_stage, _stage_bytes * _gpu_buffer_depth, cudaHostAllocDefault));
    // write_ctl writes the block for the channels present; the rest of max_chan's stays zero.
    std::memset(_stage, 0, _stage_bytes * _gpu_buffer_depth);
    for (const char* a : {"_mirr_codes", "_mirr_run", "_mirr_rot", "_mirr_scale", "_mirr_chan_map"})
        device.register_gpu_memory_name(_row.name + a);
    device.register_gpu_memory_name(_ctl_name);
    voltage.register_consumer();
    set_command_type(gpuCommandType::KERNEL);
    if (_row.band && instance_num == 0)
        kotekan::restServer::instance().register_get_callback(
            unique_name + "/comb", [this](kotekan::connectionInstance& conn) {
                std::lock_guard<std::mutex> lk(_comb_mtx);
                std::map<std::string, gnss::ChainComb> chains;
                if (_watch.planned())
                    chains[_row.chain] = _comb;
                conn.send_json_reply(gnss::comb_reply(_watch, chains));
            });
    INFO("cudaGnssMirrorInject: row {:s}, {:d} channels{:s}, lanes [{:d}, {:d}) of {:d}, control "
         "block at {:d}, {:d} records/frame",
         _row.name, n_chan, _row.band ? " at most, planned from the first frame" : "",
         _row.lane_base, _row.lane_base + _row.lanes, _lane_pitch, _row.ctl_offset, _n_rec);
}

cudaGnssMirrorInject::~cudaGnssMirrorInject() {
    if (_row.band && get_instance_num() == 0)
        kotekan::restServer::instance().remove_get_callback(unique_name + "/comb");
    cudaFreeHost(_stage);
}

void cudaGnssMirrorInject::map_channels(const std::vector<std::int32_t>& synth_local) {
    _chan_map.clear();
    for (std::int32_t f : _row.channels) {
        const auto it = std::find(synth_local.begin(), synth_local.end(), f);
        if (it == synth_local.end())
            FATAL_ERROR("cudaGnssMirrorInject: channel {:d} of row {:s} is not on the synth "
                        "array's channel axis",
                        f, _row.name);
        _chan_map.push_back((int)(it - synth_local.begin()));
    }
}

void cudaGnssMirrorInject::plan_comb(const std::vector<int>& coarse_freq) {
    std::string err;
    const gnss::ChainComb synth =
        gnss::plan_chain_comb(_synth_channels, coarse_freq, err, _synth_max);
    if (!err.empty())
        FATAL_ERROR("cudaGnssMirrorInject: gnss_synth_channels: {:s}", err);
    _synth_n_chan = synth.n();
    const gnss::ChainComb c = gnss_gpu::plan_row(_row, coarse_freq);
    map_channels(std::vector<std::int32_t>(synth.local.begin(), synth.local.end()));
    _fids = c.freq_ids;
    std::lock_guard<std::mutex> lk(_comb_mtx);
    _watch.plan(coarse_freq);
    _comb = c;
    if (get_instance_num() == 0)
        INFO("cudaGnssMirrorInject: {:s}: {:s}{:s}", _row.name, gnss::to_json(c).dump(),
             c.empty() ? ": idle" : "");
}

int cudaGnssMirrorInject::wait_on_precondition() {
    // The claim is the time reference, as cudaGnssInject's.
    const int errcode = voltage.wait_and_claim_readable([&](const std::ptrdiff_t available) {
        if (available < _num_times)
            return read_descriptor_t{.claimed = 0, .read = 0};
        else
            return read_descriptor_t{.claimed = _num_times, .read = _num_times};
    });
    if (errcode < 0)
        return errcode;
    if (_row.band) {
        const std::shared_ptr<const chordMetadata> meta = voltage.get_metadata();
        if (!meta->has_coarse_freq())
            FATAL_ERROR("cudaGnssMirrorInject: the voltage ring carries no coarse_freq, which a "
                        "gnss_row given by its band needs");
        const std::vector<int> coarse_freq = meta->get_coarse_freq();
        if (!_watch.planned())
            plan_comb(coarse_freq);
        else if (_watch.changed(coarse_freq))
            FATAL_ERROR("{:s}", _watch.change_message(unique_name, coarse_freq));
    }
    return 0;
}

cudaEvent_t cudaGnssMirrorInject::execute(cudaPipelineState& pipestate,
                                          const std::vector<cudaEvent_t>&) {
    using mir::MIRROR_N_PRN;
    pre_execute();
    record_start_event();
    const cudaStream_t stream = device.getStream(cuda_stream_id);
    voltage.check_metadata();
    const std::shared_ptr<const chordMetadata> meta = voltage.get_metadata();
    if (meta->get_time_downsampling_fpga() != 1)
        FATAL_ERROR("cudaGnssMirrorInject: voltage ring time_downsampling_fpga = {:d}, expected 1 "
                    "(hop-counted seq)",
                    (int)meta->get_time_downsampling_fpga());
    const int64_t hop0 = meta->get_fpga_seq_num() + voltage.get_read_valid().begin();
    const int n_chan = (int)_fids.size();
    // A comb without the row's band: GnssMirrorLanes reads no block, and no lane is written.
    if (n_chan == 0)
        return record_end_event();

    uint8_t* st = _stage + _stage_bytes * (size_t)(pipestate.gpu_frame_id % _gpu_buffer_depth);
    const mir::Board& board = mir::Board::instance();
    board.fill(_fids, hop0, _num_times, st);
    const mir::Grid g = board.grid();
    const auto models = board.models_at(g.gpst_of_hop(hop0 + _num_times / 2), _max_age_s);
    const mir::FramePlan p =
        mir::plan_frame(st, n_chan, _n_rec, _hops_per_record, models, g, hop0, _min_present);
    std::memcpy(st + _off_run, p.run.data(), p.run.size());
    std::memcpy(st + _off_rot, p.rot.data(), p.rot.size() * sizeof(double));
    std::memcpy(st + _off_scale, p.scale.data(), p.scale.size() * sizeof(float));
    mir::write_ctl(p, hop0, _fft_len, 0.0, _row.tag(), st + _off_ctl);

    const int fid = pipestate.gpu_frame_id;
    auto* d_codes = (uint8_t*)device.get_gpu_memory_array(_row.name + "_mirr_codes", fid,
                                                          _gpu_buffer_depth, _off_run);
    auto* d_run = (uint8_t*)device.get_gpu_memory_array(_row.name + "_mirr_run", fid,
                                                        _gpu_buffer_depth, p.run.size());
    auto* d_rot = (double*)device.get_gpu_memory_array(
        _row.name + "_mirr_rot", fid, _gpu_buffer_depth, p.rot.size() * sizeof(double));
    auto* d_scale = (float*)device.get_gpu_memory_array(
        _row.name + "_mirr_scale", fid, _gpu_buffer_depth, p.scale.size() * sizeof(float));
    auto* d_map =
        (int*)device.get_gpu_memory(_row.name + "_mirr_chan_map", _chan_map.size() * sizeof(int));
    auto* d_ctl =
        (uint8_t*)device.get_gpu_memory_array(_ctl_name, fid, _gpu_buffer_depth, _ctl_array_bytes);
    auto* d_synth = (unsigned char*)device.get_gpu_memory_array(
        _synth_name, fid, _gpu_buffer_depth, (size_t)_num_times * _synth_max * _lane_pitch);

    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_codes, st, _off_run, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(
        cudaMemcpyAsync(d_run, st + _off_run, p.run.size(), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_rot, st + _off_rot, p.rot.size() * sizeof(double),
                                     cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_scale, st + _off_scale, p.scale.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_map, _chan_map.data(), _chan_map.size() * sizeof(int),
                                     cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_ctl + _row.ctl_offset, st + _off_ctl, _row.ctl_bytes,
                                     cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(gnss_cuda::launch_mirror_pack(d_codes, d_run, d_rot, d_scale, d_map, n_chan,
                                                   _num_times, _hops_per_record, _synth_n_chan,
                                                   _row.lane_base, _lane_pitch, d_synth, stream));

    ++_frames;
    int sats = 0;
    for (int s = 0; s < MIRROR_N_PRN; ++s)
        sats += p.active[(size_t)s];
    for (uint8_t r : p.run)
        _records_run += r;
    _sat_frames += sats;
    const double now = steady_s();
    if (now >= _log_next) {
        if (_log_next > 0)
            INFO("cudaGnssMirrorInject: {:s}: {:d} frames, {:.1f} satellites a frame, {:d} "
                 "satellite records run",
                 _row.name, _frames, _frames ? (double)_sat_frames / _frames : 0.0, _records_run);
        _frames = _sat_frames = _records_run = 0;
        _log_next = now + 60.0;
    }
    return record_end_event();
}

void cudaGnssMirrorInject::finalize_frame() {
    voltage.finish_read();
    cudaCommand::finalize_frame();
}
