#include "cudaGnssInject.hpp"

#include "cudaGnssChordDespread.hpp"  // for launch_pack44
#include "cudaGnssDespreadKernel.hpp" // for DespreadJob
#include "cudaGnssPsiSynth.hpp"       // for PsiJob (the Psi path's per-record slots)
#include "cudaUtils.hpp"              // for CHECK_CUDA_ERROR
#include "gnssCombPlan.hpp"           // for plan_chain_comb
#include "gnssGpuChain.hpp"           // for max_specs
#include "gnssPwBoard.hpp"            // for Board (GPS_L2PW rows)
#include "gnssSeedTransport.hpp"      // for propagate_seed
#include "kotekanLogging.hpp"
#include "kotekanTrackers.hpp" // for KotekanTrackers

#include <algorithm> // for find
#include <array>
#include <chordMetadata.hpp>
#include <cmath>
#include <cstring>
#include <memory> // for shared_ptr

using kotekan::bufferContainer;
using kotekan::Config;

REGISTER_CUDA_COMMAND_WITH_STATE(cudaGnssInject, cudaGnssChordTrackState);

cudaGnssInject::cudaGnssInject(Config& config, const std::string& unique_name,
                               bufferContainer& host_buffers, cudaDeviceInterface& device,
                               int instance_num, std::shared_ptr<cudaCommandState> state) :
    cudaCommand(config, unique_name, host_buffers, device, instance_num, state, "cudaGnssInject",
                "cudaGnssInject"),
    _hosted(st()->hosted()), _buffer_depth(config.get<int>(unique_name, "buffer_depth")),
    _num_times(config.get<int>(unique_name, "num_times")),
    _num_elements(config.get<int>(unique_name, "num_elements")),
    _num_local_freq(config.get<int>(unique_name, "num_local_freq")),
    _voltage_name(config.get<std::string>(unique_name, "voltage_name")),
    _gnss_synth_name(config.get<std::string>(unique_name, "gnss_synth_name")),
    _synth_lane_pitch(config.get<int>(unique_name, "synth_lane_pitch")),
    _gnss_synth_channels(config.get<std::vector<std::int32_t>>(unique_name, "gnss_synth_channels")),
    voltage(_voltage_name, "E",
            std::array<std::ptrdiff_t, 4>{_buffer_depth * _num_times, _num_local_freq, 2,
                                          _num_elements / 2},
            std::array<std::string, 4>{"T", "F", "P", "D"},
            std::array<std::ptrdiff_t, 4>{1, 1, 1, 1}, *this) {
    _gps_utc_s = config.get_default<int>(unique_name, "gps_utc_leap_s", 18);
    // The synth array's channel axis is the correlator's comb (gnss_synth_compact). With rows
    // given by their bands, gnss_synth_channels names the comb's freq_ids on any comb and the
    // axis is planned from the frames (plan_channels).
    if (st()->band() != config.exists(unique_name, "gnss_synth_channels_max"))
        FATAL_ERROR("cudaGnssInject: gnss_synth_channels_max must be set with gnss_rows given by "
                    "their bands, and only then");
    if (st()->band()) {
        _synth_max = config.get<int>(unique_name, "gnss_synth_channels_max");
    } else {
        _synth_local = _gnss_synth_channels;
        _synth_n_chan = (int)_gnss_synth_channels.size();
        _synth_max = _synth_n_chan;
    }

    size_t slot2spec_ints = 0;
    for (cudaGnssChordTrackState::Row& sr : st()->rows) {
        const gnss::TrackChain& S = *sr.chain;
        const std::string& path = sr.host.cfg_path;
        const gnss_gpu::GpuRow& g = sr.gpu;
        Row row;
        row.chain = sr.chain.get();
        row.gpu = g;
        row.name = sr.host.name;
        row.label = _hosted ? sr.host.key + ": " : "";
        row.num_synth = g.name.empty() ? config.get<int>(path, "num_synth") : g.lanes;
        row.lanes_per_slot = config.get_default<int>(path, "lanes_per_slot", gnss_gpu::LANES_FULL);
        row.local_channels =
            g.name.empty() ? config.get<std::vector<std::int32_t>>(path, "gnss_local_channels")
                           : g.channels;
        row.lane_base = g.name.empty() ? config.get<int>(path, "synth_lane_base") : g.lane_base;

        if (row.lanes_per_slot != gnss_gpu::LANES_FULL
            && row.lanes_per_slot != gnss_gpu::LANES_PROMPT)
            FATAL_ERROR("cudaGnssInject: {:s}lanes_per_slot {:d} must be {:d} (E/P/L/P_HEAD "
                        "lanes) or {:d} (P/P_HEAD lanes, E and L rotated from the prompt on the "
                        "host)",
                        row.label, row.lanes_per_slot, gnss_gpu::LANES_FULL,
                        gnss_gpu::LANES_PROMPT);
        if (row.lanes_per_slot == gnss_gpu::LANES_PROMPT && !S.epl_from_prompt)
            FATAL_ERROR("cudaGnssInject: {:s}lanes_per_slot {:d} needs epl_from_prompt: the E "
                        "and L rows are the prompt rotated by what the kernel applied, which only "
                        "that path computes",
                        row.label, row.lanes_per_slot);
        if (row.lanes_per_slot == gnss_gpu::LANES_PROMPT && S.n_chan > gnss_gpu::MAX_ROT_CHAN)
            FATAL_ERROR("cudaGnssInject: {:s}{:d} covering channels exceed the {:d} PrnCtl::rot "
                        "carries; this chain must pack {:d} lanes per slot",
                        row.label, S.n_chan, gnss_gpu::MAX_ROT_CHAN, gnss_gpu::LANES_FULL);
        if (row.lanes_per_slot * S.n_prn > row.num_synth)
            FATAL_ERROR("cudaGnssInject: {:s}{:d}*n_prn ({:d}) exceeds num_synth ({:d}) -- "
                        "shrink the PRN list or widen the synth axis.",
                        row.label, row.lanes_per_slot, row.lanes_per_slot * S.n_prn, row.num_synth);
        if (!g.band && (int)row.local_channels.size() != S.n_chan)
            FATAL_ERROR("cudaGnssInject: {:s}gnss_local_channels has {:d} entries but "
                        "n_channels is {:d} -- one LOCAL frame index per covering channel, in "
                        "local order.",
                        row.label, (int)row.local_channels.size(), S.n_chan);
        for (std::int32_t f : row.local_channels)
            if (f < 0 || f >= _num_local_freq)
                FATAL_ERROR("cudaGnssInject: {:s}gnss_local_channels entry {:d} outside "
                            "[0, num_local_freq {:d}) -- LOCAL indices, not global freq_ids.",
                            row.label, f, _num_local_freq);
        if (S.n_hops_frame != _num_times)
            FATAL_ERROR("cudaGnssInject: {:s}state samples_per_data_set {:d} != num_times {:d}",
                        row.label, S.n_hops_frame, _num_times);
        // The lane range must be whole tile rows (16 lanes) inside the shared axis, or the
        // correlator's tile arithmetic and this pack disagree about which lane is whose.
        if (row.lane_base < 0 || row.lane_base % 16 || _synth_lane_pitch % 16
            || row.lane_base + row.num_synth > _synth_lane_pitch)
            FATAL_ERROR("cudaGnssInject: {:s}lanes [{:d}, {:d}) do not fit a synth lane axis of "
                        "{:d} on 16-lane tile rows (synth_lane_base / synth_lane_pitch / "
                        "num_synth)",
                        row.label, row.lane_base, row.lane_base + row.num_synth, _synth_lane_pitch);
        if (!g.band)
            map_channels(row);

        // Control block: the epl layout without corr (see the header), sized for every PRN
        // active in every record (gnss_gpu::max_jobs).
        const int n_rec = S.n_hops_frame / S.hops_per_record;
        row.ctl_off_energy =
            gnss_gpu::off_prnctl() + sizeof(gnss_gpu::PrnCtl) * gnss_gpu::MAX_REC * S.n_prn;
        row.ctl_bytes =
            row.ctl_off_energy
            + sizeof(double) * gnss_gpu::max_jobs(S.n_prn, gnss_gpu::ROWS_PLAIN) * S.n_chan;
        row.ctl_offset = 0;
        if (g.name.empty()) {
            _mem_ctl = config.get<std::string>(path, "gnss_ctl_name");
            _ctl_array_bytes = row.ctl_bytes;
        } else {
            if (g.n_prn != S.n_prn || g.ctl_bytes != row.ctl_bytes)
                FATAL_ERROR("cudaGnssInject: gnss_rows {:s} has {:d} PRN slots and {:d} control "
                            "bytes, this chain {:d} and {:d}",
                            g.name, g.n_prn, g.ctl_bytes, S.n_prn, row.ctl_bytes);
            const gnss_gpu::GpuRow last = gnss_gpu::gpu_rows(config, path).back();
            _mem_ctl = config.get<std::string>(path, "gnss_rows_ctl_name");
            row.ctl_offset = g.ctl_offset;
            _ctl_array_bytes = last.ctl_offset + last.ctl_bytes;
        }
        slot2spec_ints += (size_t)n_rec * S.n_prn;

        // Taken in execute(); attribute them to this stage now (see gpuMemoryClaims.hpp).
        std::vector<std::string> arrays = {"_jobs", "_slot2spec", "_energy", "_energy0",
                                           "_chan_map"};
        if (S.psi_synth)
            arrays.insert(arrays.end(), {"_pjobs", "_theta"});
        else
            arrays.push_back("_wave");
        row.pw = S.sig != nullptr && std::string(S.sig->name) == "GPS_L2PW";
        if (row.pw) {
            if (S.psi_synth)
                FATAL_ERROR("cudaGnssInject: {:s}GPS_L2PW has no fixed code table: it cannot take "
                            "psi_synth",
                            row.label);
            // The chips a record's hops advance (the fastest code Doppler included), and
            // PW_REACH either side for the filter's span and the early and late trials.
            const double cps = S.sig->chip_rate_hz / S.sample_rate * (1.0 + 2e-5);
            row.pw_n =
                (int)std::ceil(cps * (double)S.fft_len * (double)S.hops_per_record) + 2 * PW_REACH;
            row.pw_lvl = row.pw_n / gnss::pw::W_CHIPS + 3;
            row.pw_jobs.resize((size_t)n_rec * S.n_prn);
            row.pw_levels.resize((size_t)n_rec * S.n_prn * row.pw_lvl);
            arrays.insert(arrays.end(), {"_pw_x1", "_pw_x2", "_pw_jobs", "_pw_levels"});
            gnss::pw::Board::instance().tables(); // built here, not in the first frame
        }
        for (const std::string& a : arrays)
            device.register_gpu_memory_name(row.name + a);
        if (_hosted) {
            row.execute_time = kotekan::KotekanTrackers::instance().add_tracker(
                row.name, get_name() + "_execute_time", "seconds");
            row.utilization =
                kotekan::KotekanTrackers::instance().add_tracker(row.name, get_name() + "_u", "");
        }

        INFO("cudaGnssInject: {:s}{:d} PRN slots x {:d} lanes into '{:s}' [{:d}][{:d}][{:d}] at "
             "lanes [{:d}, {:d}), {:d} records/frame, channels {:d}; synthesis: {:s}",
             row.label, S.n_prn, row.lanes_per_slot, _gnss_synth_name, _num_times, _synth_max,
             _synth_lane_pitch, row.lane_base, row.lane_base + row.num_synth, n_rec, S.n_chan,
             S.psi_synth ? "Psi code-phase tables, fused with the pack (launch_psi_pack)"
                         : "Phi chip walk (launch_waveform + launch_pack44)");
        _rows.push_back(row);
    }
    device.register_gpu_memory_name(_mem_ctl);

    voltage.register_consumer();

    // The rows' blocks are one span of the control array: cudaGnssChordTrackState keeps hosted
    // rows in gnss_rows order, which gpu_rows checks is the array's.
    _ctl_begin = _rows.front().ctl_offset;
    _ctl_span = _rows.back().ctl_offset + _rows.back().ctl_bytes - _ctl_begin;
    CHECK_CUDA_ERROR(cudaHostAlloc((void**)&_stage, _ctl_span + slot2spec_ints * sizeof(int),
                                   cudaHostAllocDefault));
    int* slot2spec = (int*)(_stage + _ctl_span);
    for (Row& row : _rows) {
        row.slot2spec = slot2spec;
        slot2spec +=
            (size_t)row.chain->n_hops_frame / row.chain->hops_per_record * row.chain->n_prn;
    }

    set_command_type(gpuCommandType::KERNEL);
}

cudaGnssInject::~cudaGnssInject() {
    cudaFreeHost(_stage);
}

cudaGnssChordTrackState* cudaGnssInject::st() {
    return static_cast<cudaGnssChordTrackState*>(command_state.get());
}

void cudaGnssInject::map_channels(Row& row) {
    // Each covering channel maps to its index on the synth array's channel axis.
    row.chan_map.clear();
    for (std::int32_t f : row.local_channels) {
        const auto it = std::find(_synth_local.begin(), _synth_local.end(), f);
        if (it == _synth_local.end())
            FATAL_ERROR("cudaGnssInject: {:s}covering channel {:d} is not on the synth "
                        "array's channel axis (gnss_synth_channels) -- the correlator would "
                        "never read this chain's replica there",
                        row.label, f);
        row.chan_map.push_back((int)(it - _synth_local.begin()));
    }
}

void cudaGnssInject::plan_channels(const std::vector<int>& coarse_freq) {
    std::string err;
    const gnss::ChainComb synth =
        gnss::plan_chain_comb(_gnss_synth_channels, coarse_freq, err, _synth_max);
    if (!err.empty())
        FATAL_ERROR("cudaGnssInject: gnss_synth_channels: {:s}", err);
    _synth_local.assign(synth.local.begin(), synth.local.end());
    _synth_n_chan = synth.n();
    for (size_t i = 0; i < _rows.size(); ++i) {
        Row& row = _rows[i];
        row.gpu = st()->rows[i].gpu;
        row.local_channels = row.gpu.channels;
        map_channels(row);
        if (get_instance_num() == 0)
            INFO("cudaGnssInject: {:s}{:d} of at most {:d} channels on this comb{:s}", row.label,
                 row.chain->n_chan, row.gpu.max_chan, row.chain->n_chan ? "" : ": idle");
    }
    _planned = true;
}

int cudaGnssInject::wait_on_precondition() {
    // The claim is the time reference: this command produces the synth window for exactly the
    // voltage window the correlator (a sibling consumer of the same ring) will process.
    const int errcode = voltage.wait_and_claim_readable([&](const std::ptrdiff_t available) {
        if (available < _num_times)
            return read_descriptor_t{.claimed = 0, .read = 0};
        else
            return read_descriptor_t{.claimed = _num_times, .read = _num_times};
    });
    if (errcode < 0)
        return errcode;
    if (st()->band()) {
        const std::shared_ptr<const chordMetadata> meta = voltage.get_metadata();
        if (!meta->has_coarse_freq())
            FATAL_ERROR("cudaGnssInject: the voltage ring carries no coarse_freq, which gnss_rows "
                        "given by their bands need");
        const std::vector<int> coarse_freq = meta->get_coarse_freq();
        st()->plan_comb(unique_name, coarse_freq);
        if (!_planned)
            plan_channels(coarse_freq);
    }
    return 0;
}

cudaEvent_t cudaGnssInject::execute(cudaPipelineState& pipestate, const std::vector<cudaEvent_t>&) {
    pre_execute();
    record_start_event();
    const cudaStream_t stream = device.getStream(cuda_stream_id);

    voltage.check_metadata();
    const std::shared_ptr<const chordMetadata> meta = voltage.get_metadata();

    // The frame's absolute hop. The F-engine frame counter counts hops (as in
    // GnssChordVoltageTap), i.e. time_downsampling_fpga == 1 on this ring. Anything else breaks
    // the seq -> sample conversion below, and one hop is 52.4 chips at 10.23 Mcps.
    if (meta->get_time_downsampling_fpga() != 1)
        FATAL_ERROR("cudaGnssInject: voltage ring time_downsampling_fpga = {:d}, expected 1 "
                    "(hop-counted seq). The wstart arithmetic must be revisited for this "
                    "convention -- refusing to inject at a wrong code phase.",
                    (int)meta->get_time_downsampling_fpga());
    const long long hop0_frame = meta->get_fpga_seq_num() + voltage.get_read_valid().begin();

    auto* d_ctl = (char*)device.get_gpu_memory_array(_mem_ctl, pipestate.gpu_frame_id,
                                                     _gpu_buffer_depth, _ctl_array_bytes);

    const size_t synth_len = (size_t)_num_times * _synth_max * _synth_lane_pitch;
    auto* d_synth = (unsigned char*)device.get_gpu_memory_array(
        _gnss_synth_name, pipestate.gpu_frame_id, _gpu_buffer_depth, synth_len);

    // Every row's control block for this frame, zeroed each frame: a PRN that just set must read
    // as run=0, never as last frame's contents.
    std::memset(_stage, 0, _ctl_span);
    for (Row& row : _rows)
        enqueue_row(row, pipestate, hop0_frame, d_synth, stream);

    // Every row's block in one copy, then each row's energy rows over the zeros the copy left
    // in them. The consumer needs the true replica energy to undo the pack's per-lane scale:
    // the quantizer holds every lane near a constant M^2, so V/M^2 alone would weight the
    // channel combine by the PFB response instead of by SNR.
    CHECK_CUDA_ERROR(
        cudaMemcpyAsync(d_ctl + _ctl_begin, _stage, _ctl_span, cudaMemcpyHostToDevice, stream));
    for (const Row& row : _rows)
        if (row.n_jobs > 0)
            CHECK_CUDA_ERROR(cudaMemcpyAsync(
                d_ctl + row.ctl_offset + row.ctl_off_energy, row.d_energy,
                (size_t)row.n_jobs * gnss_gpu::ROWS_PLAIN * row.chain->n_chan * sizeof(double),
                cudaMemcpyDeviceToDevice, stream));
    // The last row's time carries the shared copies, so the rows' times sum to the command's.
    if (_hosted && profiling) {
        CHECK_CUDA_ERROR(cudaEventCreate(&_rows.back().end_event));
        CHECK_CUDA_ERROR(cudaEventRecord(_rows.back().end_event, stream));
    }

    return record_end_event();
}

void cudaGnssInject::enqueue_pw_fill(Row& row, const std::vector<GnssCudaDespread::Spec>& specs,
                                     long long wstart, int r, const cudaPipelineState& pipestate,
                                     cudaStream_t stream) {
    gnss::TrackChain& S = *row.chain;
    gnss::pw::Board& board = gnss::pw::Board::instance();
    const gps_p::Tables& tables = board.tables();
    const int n_rec = S.n_hops_frame / S.hops_per_record;
    auto* d_x1 = (uint8_t*)device.get_gpu_memory(row.name + "_pw_x1", tables.x1.size());
    auto* d_x2 = (uint8_t*)device.get_gpu_memory(row.name + "_pw_x2", tables.x2.size());
    if (!row.pw_uploaded) {
        // The board's tables live as long as the process.
        CHECK_CUDA_ERROR(cudaMemcpyAsync(d_x1, tables.x1.data(), tables.x1.size(),
                                         cudaMemcpyHostToDevice, stream));
        CHECK_CUDA_ERROR(cudaMemcpyAsync(d_x2, tables.x2.data(), tables.x2.size(),
                                         cudaMemcpyHostToDevice, stream));
        row.pw_uploaded = true;
    }
    const size_t rec0 = (size_t)r * S.n_prn;
    auto* d_jobs = (gnss_cuda::PwFillJob*)device.get_gpu_memory_array(
        row.name + "_pw_jobs", pipestate.gpu_frame_id, _gpu_buffer_depth,
        (size_t)n_rec * S.n_prn * sizeof(gnss_cuda::PwFillJob));
    auto* d_levels = (int8_t*)device.get_gpu_memory_array(row.name + "_pw_levels",
                                                          pipestate.gpu_frame_id, _gpu_buffer_depth,
                                                          (size_t)n_rec * S.n_prn * row.pw_lvl);
    gnss_cuda::PwFillJob* jobs = row.pw_jobs.data() + rec0;
    int8_t* levels = row.pw_levels.data() + rec0 * row.pw_lvl;
    const long L = S.despread->code_length();
    // The record's transmit time in the GPS week, to well within the X1 epoch's half (0.75 s):
    // the light time is 67-86 ms and the satellite clocks are within a millisecond.
    const double gpst =
        S.frame0_utc + (double)wstart / S.sample_rate + (double)_gps_utc_s - GPS_EPOCH_UNIX_S;
    const double t_tx = std::fmod(gpst, 604800.0) - 0.075;
    for (size_t i = 0; i < specs.size(); ++i) {
        const GnssCudaDespread::Spec& sp = specs[i];
        const double phase = S.despread->code_phase_at(sp, wstart);
        const long c0 = (long)std::floor(phase) - PW_REACH;
        const int prn = S.prns[(size_t)sp.p];
        gnss_cuda::PwFillJob& j = jobs[i];
        j.first = (int)(((c0 % L) + L) % L);
        j.n = row.pw_n;
        j.code_offset = S.despread->code_offset(sp.p);
        j.prn = prn;
        j.lvl_offset = (int)((rec0 + i) * row.pw_lvl);
        // Without the F-engine's start time the epoch is unknown: every chip is written as zero.
        j.k0 = S.frame0_utc > 0.0 ? gnss::pw::x1_epoch_chip(t_tx, phase) + c0 : -(int64_t)row.pw_n;
        j.j0 = (j.k0 > 0 ? j.k0 : 0) / gnss::pw::W_CHIPS;
        j.n_lvl = row.pw_lvl;
        const int held =
            S.frame0_utc > 0.0 ? board.levels(prn, j.j0, row.pw_lvl, levels + i * row.pw_lvl) : 0;
        // No dump at all: a stand-in sequence, so the slot is a noise probe and not a dark one.
        if (held == 0)
            gnss::pw::probe_levels(prn, j.j0, row.pw_lvl, levels + i * row.pw_lvl);
        ++row.pw_filled;
        row.pw_empty += held == 0;
    }
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_jobs + rec0, jobs,
                                     specs.size() * sizeof(gnss_cuda::PwFillJob),
                                     cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_levels + rec0 * row.pw_lvl, levels,
                                     specs.size() * row.pw_lvl, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(gnss_cuda::launch_pw_fill(d_x1, d_x2, d_levels, d_jobs + rec0,
                                               (int)specs.size(), row.pw_n, (int)L,
                                               (int8_t*)S.despread->device_code(), stream));
}

void cudaGnssInject::enqueue_row(Row& row, const cudaPipelineState& pipestate, long long hop0_frame,
                                 unsigned char* d_synth, cudaStream_t stream) {
    if (_hosted && profiling) {
        CHECK_CUDA_ERROR(cudaEventCreate(&row.start_event));
        CHECK_CUDA_ERROR(cudaEventRecord(row.start_event, stream));
    }
    gnss::TrackChain& S = *row.chain;
    const int n_rec = S.n_hops_frame / S.hops_per_record;

    // Slot swaps (docs/CHORD_LIVE_PRN_RECONFIG.md) are applied here, at the frame boundary,
    // before any job is built. note_frame_hop must come first: it is the clock the scheduled
    // deadline is tested on. apply_prn_swaps resets the state's per-slot seeds and trims; the
    // fold history of a swapped slot is reset below, through slot_gen, so the new satellite's
    // arc does not continue the old one's.
    S.begin_frame(hop0_frame, (void*)stream);
    // This row's control block in the stage, zeroed by execute().
    char* ctl_stage = _stage + (row.ctl_offset - _ctl_begin);
    auto* hdr = (gnss_gpu::FrameHdr*)ctl_stage;
    auto* winstart = (int64_t*)(ctl_stage + gnss_gpu::off_winstart());
    auto* pctl = (gnss_gpu::PrnCtl*)(ctl_stage + gnss_gpu::off_prnctl());
    hdr->n_rec = n_rec;
    hdr->n_prn = S.n_prn;
    hdr->n_chan = S.n_chan;
    hdr->n_rows_spec = gnss_gpu::ROWS_PLAIN;
    hdr->lanes_per_slot = row.lanes_per_slot;
    hdr->seq0 = hop0_frame * (long long)S.fft_len;
    hdr->utc0 = S.frame0_utc;
    if (!row.gpu.name.empty())
        hdr->_pad1 = row.gpu.tag();
    row.n_jobs = 0;

    // A comb without the chain's band: no jobs and no lanes.
    if (S.n_chan == 0) {
        if (_hosted && profiling && &row != &_rows.back()) {
            CHECK_CUDA_ERROR(cudaEventCreate(&row.end_event));
            CHECK_CUDA_ERROR(cudaEventRecord(row.end_event, stream));
        }
        return;
    }

    // Device buffers. jobs, the Psi path's pjobs and theta, and slot2spec are per frame slot
    // (frames pipeline); wave, energy and energy0 are shared scratch, which is safe because
    // every frame's work is enqueued on the same stream. The Psi path writes the lanes straight
    // from the synthesis, so it has no wave buffer. The energy rows of every record are kept
    // until the frame's control blocks are uploaded.
    const size_t max_jobs = (size_t)gnss_gpu::max_specs(S.n_prn);
    auto* d_jobs = (gnss_cuda::DespreadJob*)device.get_gpu_memory_array(
        row.name + "_jobs", pipestate.gpu_frame_id, _gpu_buffer_depth,
        max_jobs * sizeof(gnss_cuda::DespreadJob));
    auto* d_slot2spec =
        (int*)device.get_gpu_memory_array(row.name + "_slot2spec", pipestate.gpu_frame_id,
                                          _gpu_buffer_depth, (size_t)n_rec * S.n_prn * sizeof(int));
    gnss_cuda::PsiJob* d_pjobs = nullptr;
    float* d_theta = nullptr;
    float2* d_wave = nullptr;
    if (S.psi_synth) {
        d_pjobs = (gnss_cuda::PsiJob*)device.get_gpu_memory_array(
            row.name + "_pjobs", pipestate.gpu_frame_id, _gpu_buffer_depth,
            max_jobs * sizeof(gnss_cuda::PsiJob));
        d_theta = (float*)device.get_gpu_memory_array(row.name + "_theta", pipestate.gpu_frame_id,
                                                      _gpu_buffer_depth,
                                                      max_jobs * S.n_chan * sizeof(float));
    } else {
        d_wave = (float2*)device.get_gpu_memory(row.name + "_wave", (size_t)3 * S.n_prn * S.n_chan
                                                                        * S.hops_per_record
                                                                        * sizeof(float2));
    }
    row.d_energy = (double*)device.get_gpu_memory(row.name + "_energy",
                                                  (size_t)gnss_gpu::ROWS_PLAIN * n_rec * S.n_prn
                                                      * S.n_chan * sizeof(double));
    // The quantizer scale rows per slot, [n_prn][4][n_chan]: a slot's pack scales every record
    // of the frame by the energy of its first running record, as gnss_gpu::assemble_epl undoes it.
    auto* d_energy0 = (double*)device.get_gpu_memory(
        row.name + "_energy0", (size_t)4 * S.n_prn * S.n_chan * sizeof(double));
    auto* d_chan_map =
        (int*)device.get_gpu_memory(row.name + "_chan_map", (size_t)S.n_chan * sizeof(int));
    if (!row.uploaded_static) {
        CHECK_CUDA_ERROR(cudaMemcpyAsync(d_chan_map, row.chan_map.data(),
                                         (size_t)S.n_chan * sizeof(int), cudaMemcpyHostToDevice,
                                         stream));
        row.uploaded_static = true;
    }

    std::vector<int> expired;
    const std::vector<gnss::TrackChain::Seed> seeds = S.snapshot_seeds(hop0_frame, expired);
    for (int prn : expired)
        INFO("cudaGnssInject: {:s}PRN {:d} seed expired -- lane group goes dark", row.label, prn);

    // The fleet code trim (/set_trim), applied in propagate_seed below.
    std::vector<int> trim_gone;
    const std::vector<double> trim_now = S.snapshot_trims(trim_gone);
    for (int prn : trim_gone)
        WARN("cudaGnssInject: {:s}PRN {:d} trim EXPIRED with no /set_trim -- zeroed; the code "
             "phase has stepped back to the broker's bare model.",
             row.label, prn);

    // Unset (NaN) until the pack sets them.
    CHECK_CUDA_ERROR(
        cudaMemsetAsync(d_energy0, 0xFF, (size_t)4 * S.n_prn * S.n_chan * sizeof(double), stream));
    int n_jobs_frame = 0, n_active = 0, n_psi_dark0 = 0;
    for (int r = 0; r < n_rec; ++r) {
        const long long hop0 = hop0_frame + (long long)r * S.hops_per_record;
        const long long wstart = hop0 * (long long)S.fft_len;

        int n_psi_dark = 0;
        int* slot2spec = row.slot2spec + (size_t)r * S.n_prn;
        const std::vector<GnssCudaDespread::Spec> specs =
            S.record_specs(hop0, seeds, trim_now, n_jobs_frame, pctl + (size_t)r * S.n_prn,
                           slot2spec, (void*)stream, n_psi_dark);
        if (r == 0) {
            n_active = (int)specs.size();
            n_psi_dark0 = n_psi_dark;
        }

        // Upload slot2spec even when empty: the pack must still refresh this record's rows (the
        // frame slot's contents are a buffer depth of frames old, and a PRN that just set must
        // go dark, not replay).
        CHECK_CUDA_ERROR(cudaMemcpyAsync(d_slot2spec + (size_t)r * S.n_prn, slot2spec,
                                         (size_t)S.n_prn * sizeof(int), cudaMemcpyHostToDevice,
                                         stream));

        winstart[r] = wstart;

        gnss_cuda::DespreadJob* d_jobs_r = d_jobs + (size_t)r * S.n_prn;
        unsigned char* d_synth_rec =
            d_synth + (size_t)r * S.hops_per_record * _synth_n_chan * _synth_lane_pitch;
        // This record's energy rows, after the records before it.
        double* d_energy_r = row.d_energy + (size_t)n_jobs_frame * gnss_gpu::ROWS_PLAIN * S.n_chan;
        if (S.psi_synth)
            // Synthesis and pack in one launch, every record (an empty record still refreshes
            // its lanes).
            S.despread->enqueue_psi_pack(wstart, specs, d_jobs_r, d_pjobs + (size_t)r * S.n_prn,
                                         d_theta + (size_t)r * S.n_prn * S.n_chan,
                                         d_slot2spec + (size_t)r * S.n_prn, S.n_prn,
                                         row.lanes_per_slot, d_chan_map, _synth_n_chan,
                                         row.num_synth, row.lane_base, _synth_lane_pitch, d_energy0,
                                         d_energy_r, d_synth_rec, (void*)stream);
        else if (!specs.empty()) {
            if (row.pw)
                enqueue_pw_fill(row, specs, wstart, r, pipestate, stream);
            S.despread->enqueue_waveform(wstart, specs, d_jobs_r, d_wave, d_energy_r,
                                         (void*)stream);
        }
        S.record_built(specs, pctl + (size_t)r * S.n_prn);
        n_jobs_frame += (int)specs.size();

        if (!S.psi_synth)
            CHECK_CUDA_ERROR(gnss_cuda::launch_pack44(
                d_wave, d_energy_r, d_energy0, d_jobs_r, d_slot2spec + (size_t)r * S.n_prn, S.n_prn,
                row.lanes_per_slot, S.n_chan, S.hops_per_record, d_chan_map, _synth_n_chan,
                row.num_synth, row.lane_base, _synth_lane_pitch, d_synth_rec, stream,
                S.despread->second_zone_mask()));
    }

    hdr->n_jobs = n_jobs_frame * gnss_gpu::ROWS_PLAIN;
    row.n_jobs = n_jobs_frame;

    // Startup coverage: seeded slots waiting for their Psi tables, by record 0 of each frame.
    // Logged at the first frame with a dark slot and at the first with none again; the state
    // holds it because this command's instances (one per in-flight frame) each see every
    // n-th frame.
    if (S.psi_synth) {
        if (n_psi_dark0 > 0 && S.psi_dark_hop0 < 0) {
            S.psi_dark_hop0 = hop0_frame;
            INFO("cudaGnssInject: {:s}Psi tables pending for {:d} of {:d} seeded slots: dark "
                 "until built (frame hop0 {:d})",
                 row.label, n_psi_dark0, n_psi_dark0 + n_active, hop0_frame);
        } else if (n_psi_dark0 == 0 && S.psi_dark_hop0 >= 0) {
            const double frames = (double)(hop0_frame - S.psi_dark_hop0) / S.n_hops_frame;
            S.psi_dark_hop0 = -1;
            INFO("cudaGnssInject: {:s}Psi coverage complete: {:d} seeded slots, {:.0f} frames "
                 "({:.0f} ms) after the first dark one",
                 row.label, n_active, frames,
                 frames * S.n_hops_frame * S.fft_len / S.sample_rate * 1e3);
        }
    }

    if ((++row.frames & 0xFF) == 1)
        INFO("cudaGnssInject: {:s}frame hop0 {:d}, {:d} active PRNs, {:d} jobs across {:d} "
             "records",
             row.label, hop0_frame, n_active, n_jobs_frame, n_rec);

    if (_hosted && profiling && &row != &_rows.back()) {
        CHECK_CUDA_ERROR(cudaEventCreate(&row.end_event));
        CHECK_CUDA_ERROR(cudaEventRecord(row.end_event, stream));
    }
}

void cudaGnssInject::finalize_frame() {
    // As cudaCommand::finalize_frame, per row.
    for (Row& row : _rows) {
        if (!_hosted)
            continue;
        if (profiling && row.start_event != nullptr && row.end_event != nullptr) {
            float exec_time;
            CHECK_CUDA_ERROR(cudaEventElapsedTime(&exec_time, row.start_event, row.end_event));
            row.execute_time->add_sample(exec_time * 1e-3);
            row.utilization->add_sample(exec_time * 1e-3 / frame_arrival_period);
        } else {
            row.execute_time->add_sample(0.);
            row.utilization->add_sample(0.);
        }
        for (cudaEvent_t* e : {&row.start_event, &row.end_event})
            if (*e != nullptr) {
                CHECK_CUDA_ERROR(cudaEventDestroy(*e));
                *e = nullptr;
            }
    }
    voltage.finish_read();
    cudaCommand::finalize_frame();
}

std::vector<std::pair<std::string, std::shared_ptr<StatTracker>>> cudaGnssInject::profile_rows() {
    if (!_hosted)
        return cudaCommand::profile_rows();
    std::vector<std::pair<std::string, std::shared_ptr<StatTracker>>> out;
    for (const Row& row : _rows)
        out.emplace_back(get_name(), row.execute_time);
    return out;
}
