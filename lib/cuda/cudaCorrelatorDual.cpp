#include "cudaCorrelatorDual.hpp"

#include "DataType.hpp"            // for int4x2_swapped_withoffset_t, uint1x8_t
#include "NDArray.hpp"             // for NDArray
#include "NDArrayBuffer.hpp"       // for NDArrayBuffer
#include "NDArrayRingBuffer.hpp"   // for NDArrayRingBuffer, extent_t, read_descriptor_t
#include "cudaCommand.hpp"         // for cudaCommand, REGISTER_CUDA_COMMAND
#include "cudaDeviceInterface.hpp" // for cudaDeviceInterface
#include "cudaUtils.hpp"           // for CHECK_CUDA_ERROR
#include "div.hpp"                 // for div_noremainder
#include "gnssCombPlan.hpp"        // for plan_chain_comb
#include "gnssGpuRows.hpp"         // for GpuRow, gpu_rows, plan_row
#include "gnssTileSelection.hpp"   // for build_tile_selection, build_rows_selection
#include "gpuCommand.hpp"          // for gpuCommandType
#include "kotekanLogging.hpp"      // for DEBUG, INFO, FATAL_ERROR
#include "restServer.hpp"          // for restServer, connectionInstance

#include "fmt.hpp" // for compile_string_to_view

#include <algorithm>          // for find
#include <array>              // for array
#include <cassert>            // for assert
#include <chordMetadata.hpp>  // for chordMetadata
#include <cstddef>            // for ptrdiff_t
#include <cstdint>            // for int32_t, int8_t, uint32_t
#include <cuda_runtime_api.h> // for cudaGetLastError
#include <stdexcept>          // for runtime_error
#include <string>             // for string
#include <tuple>              // for tuple, make_tuple

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::div_noremainder;

REGISTER_CUDA_COMMAND(cudaCorrelatorDual);

// The live-antenna tile columns to gather, as `live_element_tiles` lists them: a count alone
// cannot describe live elements that are not a prefix (e.g. {0..15, 64..79}, columns {0, 4}).
// There must be one column per 16 of num_live_elements. Entries must be below
// num_elements/16, and ascending when AA tiles are gathered; neither is checked.
static std::vector<int> live_tile_columns(Config& config, const std::string& unique_name) {
    const std::vector<int> cols = config.get<std::vector<int>>(unique_name, "live_element_tiles");
    const int num_live_elements = config.get<int>(unique_name, "num_live_elements");
    if ((int)cols.size() != (num_live_elements + 15) / 16)
        throw std::runtime_error("cudaCorrelatorDual: live_element_tiles lists "
                                 + std::to_string(cols.size()) + " columns, but num_live_elements "
                                 + std::to_string(num_live_elements) + " needs "
                                 + std::to_string((num_live_elements + 15) / 16));
    return cols;
}

// Does any gather want the AA block? Needed before the kernel wrapper is built, since it sets
// the block-class mask.
static bool any_gather_aa(Config& config, const std::string& unique_name) {
    const std::vector<std::string> names =
        config.get_default<std::vector<std::string>>(unique_name, "gnss_gathers", {});
    for (const std::string& g : names)
        if (config.get_default<bool>(unique_name, "gather_" + g + "_aa", false))
            return true;
    return false;
}

// Each gather selects whole tile rows inside num_synth.
static void check_lanes(const std::string& tiles_name, int lane_base, int n_lanes, int num_synth) {
    if (lane_base < 0 || lane_base % 16 || n_lanes <= 0 || n_lanes % 16
        || lane_base + n_lanes > num_synth)
        throw std::runtime_error("cudaCorrelatorDual: gather '" + tiles_name + "' lanes ["
                                 + std::to_string(lane_base) + ", "
                                 + std::to_string(lane_base + n_lanes)
                                 + ") are not whole tile rows inside num_synth");
}

cudaCorrelatorDual::cudaCorrelatorDual(Config& config, const std::string& unique_name,
                                       bufferContainer& host_buffers, cudaDeviceInterface& device,
                                       const int inst) :
    cudaCommand(config, unique_name, host_buffers, device, inst),
    _buffer_depth(config.get<int>(unique_name, "buffer_depth")),
    _num_times(config.get<int>(unique_name, "num_times")),
    _num_elements(config.get<int>(unique_name, "num_elements")),
    _num_synth(config.get_default<int>(unique_name, "num_synth", 128)),
    _num_local_freq(config.get<int>(unique_name, "num_local_freq")),
    _sub_integration_ntime(config.get<int>(unique_name, "sub_integration_ntime")),
    _voltage_name(config.get<std::string>(unique_name, "voltage_name")),
    _gnss_synth_name(config.get_default<std::string>(unique_name, "gnss_synth_name", "gnss_synth")),
    // The mixed and synthetic blocks over only the GNSS comb, plus the AA block when a gather
    // wants the live antennas' own N^2 (the visibility capture).
    _block_mask(n2k_dual::BLOCK_MASK_MIXED | n2k_dual::BLOCK_MASK_BB
                | (any_gather_aa(config, unique_name) ? n2k_dual::BLOCK_MASK_AA : 0)),
    _live_tile_cols(live_tile_columns(config, unique_name)),
    voltage(_voltage_name, "E",
            std::array<std::ptrdiff_t, 4>{_buffer_depth * _num_times, _num_local_freq, 2,
                                          _num_elements / 2},
            std::array<std::string, 4>{"T", "F", "P", "D"},
            std::array<std::ptrdiff_t, 4>{1, 1, 1, 1}, *this) {
    // The live configs still carry these keys. The three flags name the only layout this
    // command has, so they are read to refuse false; the three names have no effect and are
    // read only so a usage report does not list them unused.
    for (const char* key : {"gnss_freq_map", "gnss_synth_compact", "rfi_all_pass"})
        if (!config.get_default<bool>(unique_name, key, true))
            throw std::runtime_error(std::string("cudaCorrelatorDual: ") + key
                                     + " false is not supported; it must be true");
    for (const char* key : {"n2k_correlation_name", "rfi_RFImask_name", "gnss_tiles_name"})
        config.get_default<std::string>(unique_name, key, "");

    if (_num_times % _sub_integration_ntime)
        throw std::runtime_error(
            "The sub_integration_ntime parameter must evenly divide samples_per_data_set");

    voltage.register_consumer();

    // Constant all-ones RFI mask, as cudaRFISKtilde writes with first-stage excision off. The
    // layout does not matter when every bit is set.
    const size_t mask_bytes = (size_t)_num_times / 8 * _num_local_freq;
    void* d_mask = device.get_gpu_memory(unique_name + "_allpass_mask", mask_bytes);
    CHECK_CUDA_ERROR(cudaMemset(d_mask, 0xFF, mask_bytes));

    // A GPU half's gnss_rows (gnssGpuRows.hpp) replaces gnss_gathers.
    const bool rows =
        !config.get_default<nlohmann::json>(unique_name, "gnss_rows", nlohmann::json()).is_null();
    if (rows && config.exists(unique_name, "gnss_gathers"))
        throw std::runtime_error("cudaCorrelatorDual: set gnss_gathers or gnss_rows, not both");
    const std::vector<std::string> gnames =
        rows ? std::vector<std::string>{}
             : config.get<std::vector<std::string>>(unique_name, "gnss_gathers");
    if (!rows && gnames.empty())
        throw std::runtime_error("cudaCorrelatorDual: gnss_gathers is empty; it must name at "
                                 "least one gather");
    if (rows)
        _rows = gnss_gpu::gpu_rows(config, unique_name);
    _band = !_rows.empty() && _rows[0].band;
    if (_band != config.exists(unique_name, "gnss_local_channels_max"))
        throw std::runtime_error("cudaCorrelatorDual: gnss_local_channels_max must be set with "
                                 "gnss_rows given by their bands, and only then");
    if (_band) {
        _comb_freq_ids = config.get<std::vector<int>>(unique_name, "gnss_local_channels");
        _max_comb = config.get<int>(unique_name, "gnss_local_channels_max");
    } else {
        _gnss_local_channels =
            config.get<std::vector<std::int32_t>>(unique_name, "gnss_local_channels");
        for (std::int32_t f : _gnss_local_channels)
            if (f < 0 || f >= _num_local_freq)
                throw std::runtime_error(
                    "cudaCorrelatorDual: gnss_local_channels entry outside [0, num_local_freq) -- "
                    "these are LOCAL frame indices, not global freq_ids");
        _max_comb = (int)_gnss_local_channels.size();
    }

    // The gathers, one per output buffer. Each buffer is zeroed once: places no tile is
    // gathered to stay zero.
    const int num_subintegrations = div_noremainder(_num_times, _sub_integration_ntime);
    auto add_gather = [&](const std::string& tiles_name, int n_chan, int tiles_per_chan) {
        Gather g;
        g.name = tiles_name;
        g.n_chan = n_chan;
        g.n_tiles = n_chan * tiles_per_chan;
        const std::array<std::ptrdiff_t, 6> lengths{
            num_subintegrations, g.n_chan, tiles_per_chan, 16, 16, 2};
        const std::array<std::string, 6> dimnames{"Tc", "Fg", "Tile", "DPlo1", "DPlo2", "C"};
        const std::array<std::ptrdiff_t, 6> dimscalings{_sub_integration_ntime, 1, 1, 1, 1, 1};
        g.buf = std::make_unique<NDArrayBuffer<std::int32_t, 6>>(
            tiles_name, "gnss_n2_tiles", lengths, dimnames, dimscalings, *this);
        gpu_buffers_used.push_back(std::make_tuple(tiles_name, true, false, true));
        CHECK_CUDA_ERROR(
            cudaMemset(g.buf->get_ndarray().data(), 0,
                       (size_t)num_subintegrations * g.n_tiles * 512 * sizeof(std::int32_t)));
        // The selection, for at most every place of the buffer; filled when the comb is known.
        g.d_sel = (int2*)device.get_gpu_memory_array(unique_name + "_tile_sel_" + tiles_name, inst,
                                                     _gpu_buffer_depth, g.n_tiles * sizeof(int2));
        if (rows)
            g.d_out = (std::int32_t*)device.get_gpu_memory_array(
                unique_name + "_tile_out_" + tiles_name, inst, _gpu_buffer_depth,
                g.n_tiles * sizeof(std::int32_t));
        _gathers.push_back(std::move(g));
    };
    // gnss_rows: one gather over every row, in list order on one channel axis, so a row's tiles
    // are places [fg_offset, fg_offset + max_chan) of every Tc slice. The rows must gather the
    // same tile count per channel.
    if (rows) {
        int fg_total = 0;
        const std::string tiles_name = config.get<std::string>(unique_name, "gnss_rows_tiles_name");
        for (const gnss_gpu::GpuRow& r : _rows) {
            if (r.lanes != _rows[0].lanes)
                throw std::runtime_error("cudaCorrelatorDual: gnss_rows " + r.name + " has "
                                         + std::to_string(r.lanes)
                                         + " lanes, unlike the first row: one gather needs one "
                                           "tile count per channel");
            check_lanes(tiles_name, r.lane_base, r.lanes, _num_synth);
            fg_total += r.max_chan;
        }
        add_gather(tiles_name, fg_total, (int)_live_tile_cols.size() * _rows[0].lanes / 16);
    }
    if (!_band)
        plan(_gnss_local_channels);
    for (const std::string& g : gnames) {
        const std::string pre = "gather_" + g + "_";
        const std::string tiles_name = config.get<std::string>(unique_name, pre + "tiles_name");
        const std::vector<std::int32_t> chans = config.get_default<std::vector<std::int32_t>>(
            unique_name, pre + "channels", _gnss_local_channels);
        const int lane_base = config.get_default<int>(unique_name, pre + "lane_base", 0);
        const int lanes = config.get_default<int>(unique_name, pre + "lanes", _num_synth);
        check_lanes(tiles_name, lane_base, lanes, _num_synth);
        std::vector<int2> sel = build_tile_selection<int2>(
            _gnss_local_channels, chans, _num_elements, _live_tile_cols, lane_base, lanes,
            config.get_default<bool>(unique_name, pre + "aa", false),
            config.get_default<bool>(unique_name, pre + "bb", false));
        const int n_chan = (int)chans.size();
        add_gather(tiles_name, n_chan, n_chan > 0 ? (int)sel.size() / n_chan : 0);
        _gathers.back().sel = std::move(sel);
        upload(_gathers.back());
    }

    // Zero-fill (0x88 == 0+0j offset-encoded) every synth frame slot once. The injectors
    // overwrite only their lanes and channels each frame, so unused lanes stay zero. One
    // slice per comb channel (the injectors' gnss_synth_channels), not per local channel.
    _synth_len = (size_t)_num_times * _max_comb * _num_synth;
    for (int s = 0; s < _buffer_depth; s++) {
        void* d_synth = device.get_gpu_memory_array(_gnss_synth_name, s, _buffer_depth, _synth_len);
        CHECK_CUDA_ERROR(cudaMemset(d_synth, 0x88, _synth_len));
    }

    // The extended triangle, per frame slot, for the most channels a comb can have.
    const n2k_dual::DualCorrelatorParams shape(_num_elements, _num_synth, _num_local_freq,
                                               _block_mask);
    _vis_len = (size_t)num_subintegrations * _max_comb * shape.vmat_fstride * sizeof(std::int32_t);
    if (_vis_len > 0)
        device.get_gpu_memory_array(unique_name + "_vis", inst, _gpu_buffer_depth, _vis_len);

    if (_band && inst == 0)
        kotekan::restServer::instance().register_get_callback(
            unique_name + "/comb", [this](kotekan::connectionInstance& conn) {
                std::lock_guard<std::mutex> lock(_comb_mutex);
                conn.send_json_reply(gnss::comb_reply(_watch, _chain_combs));
            });

    set_command_type(gpuCommandType::KERNEL);
    set_name("cudaCorrelatorDual");
    INFO("cudaCorrelatorDual: {:d}+{:d} stations, {:d} freqs, {:d} gnss channels (compact "
         "synth){:s}, {:d} gather(s) vs {:.1f} MB full triangle",
         _num_elements, _num_synth, _num_local_freq, _max_comb,
         _band ? " at most, planned from the first frame" : "", (int)_gathers.size(),
         (double)num_subintegrations * _num_local_freq * shape.vmat_fstride * 4 / 1.0e6);
    for (const Gather& g : _gathers)
        INFO("cudaCorrelatorDual: gather '{:s}': {:d} channels x {:d} tiles ({:.2f} MB/frame)",
             g.name, g.n_chan, g.n_chan > 0 ? g.n_tiles / g.n_chan : 0,
             (double)g.n_tiles * 512 * 4 * num_subintegrations / 1.0e6);
}

void cudaCorrelatorDual::upload(const Gather& g) {
    CHECK_CUDA_ERROR(
        cudaMemcpy(g.d_sel, g.sel.data(), g.sel.size() * sizeof(int2), cudaMemcpyHostToDevice));
    if (!g.out.empty())
        CHECK_CUDA_ERROR(cudaMemcpy(g.d_out, g.out.data(), g.out.size() * sizeof(std::int32_t),
                                    cudaMemcpyHostToDevice));
}

// The kernel for the comb @p comb (local channels), and the rows' gather for their channels.
void cudaCorrelatorDual::plan(const std::vector<std::int32_t>& comb) {
    _gnss_local_channels = comb;
    if (!comb.empty())
        dual_correlator = std::make_unique<n2k_dual::DualCorrelator>(
            n2k_dual::DualCorrelatorParams(_num_elements, _num_synth, _num_local_freq, _block_mask,
                                           std::vector<int>(comb.begin(), comb.end()), true));
    if (!_rows.empty()) {
        Gather& g = _gathers[0];
        g.sel = build_rows_selection<int2>(comb, _rows, _num_elements, _live_tile_cols, g.out);
        upload(g);
    }
}

// The comb from the frames' coarse_freq: gnss_local_channels' freq_ids the frames carry, and
// each row's channels.
void cudaCorrelatorDual::plan_comb(const std::vector<int>& coarse_freq) {
    if ((int)coarse_freq.size() != _num_local_freq)
        FATAL_ERROR("{:s}: the frames' coarse_freq names {:d} channels, not num_local_freq {:d}",
                    unique_name, coarse_freq.size(), _num_local_freq);
    std::string err;
    const gnss::ChainComb c = gnss::plan_chain_comb(_comb_freq_ids, coarse_freq, err, _max_comb);
    if (!err.empty())
        FATAL_ERROR("{:s}: gnss_local_channels: {:s}", unique_name, err);
    const std::vector<std::int32_t> comb(c.local.begin(), c.local.end());
    std::map<std::string, gnss::ChainComb> chain_combs;
    for (gnss_gpu::GpuRow& r : _rows) {
        chain_combs[r.name] = gnss_gpu::plan_row(r, coarse_freq);
        for (std::int32_t ch : r.channels)
            if (std::find(comb.begin(), comb.end(), ch) == comb.end())
                FATAL_ERROR("{:s}: gnss_rows {:s} has freq_id {:d} (local channel {:d}), which "
                            "gnss_local_channels does not list",
                            unique_name, r.name, coarse_freq[ch], ch);
        INFO("{:s}: gnss_rows {:s}: {:d} of {:d} channels on this comb", unique_name, r.name,
             r.channels.size(), r.max_chan);
    }
    plan(comb);
    std::lock_guard<std::mutex> lock(_comb_mutex);
    _watch.plan(coarse_freq);
    _chain_combs = std::move(chain_combs);
    INFO("{:s}: comb {:d} channels of at most {:d}", unique_name, comb.size(), _max_comb);
}

cudaCorrelatorDual::~cudaCorrelatorDual() {
    if (_band && get_instance_num() == 0)
        kotekan::restServer::instance().remove_get_callback(unique_name + "/comb");
}

int cudaCorrelatorDual::wait_on_precondition() {
    // Wait for data to be available in input ringbuffers
    DEBUG("Waiting for voltage input ringbuffer data for frame {:d}...", gpu_frame_id);
    const int voltage_errcode =
        voltage.wait_and_claim_readable([&](const std::ptrdiff_t available_elements) {
            if (available_elements < _num_times)
                return read_descriptor_t{.claimed = 0, .read = 0};
            else
                return read_descriptor_t{.claimed = _num_times, .read = _num_times};
        });
    if (voltage_errcode < 0)
        return voltage_errcode;
    DEBUG("Finished waiting for voltage input for data frame {:d}.", gpu_frame_id);

    if (_band) {
        const std::shared_ptr<const chordMetadata> meta = voltage.get_metadata();
        if (!meta->has_coarse_freq())
            FATAL_ERROR("{:s}: the voltage ring carries no coarse_freq, which gnss_rows given by "
                        "their bands need",
                        unique_name);
        const std::vector<int> coarse_freq = meta->get_coarse_freq();
        if (!_watch.planned())
            plan_comb(coarse_freq);
        else if (_watch.changed(coarse_freq))
            FATAL_ERROR("{:s}", _watch.change_message(unique_name, coarse_freq));
    }

    return 0;
}

cudaEvent_t cudaCorrelatorDual::execute(cudaPipelineState& pipestate,
                                        const std::vector<cudaEvent_t>&) {
    pre_execute();

    voltage.check_metadata();
    for (Gather& g : _gathers)
        g.buf->set_metadata(voltage.get_metadata());

    const std::shared_ptr<const chordMetadata> voltage_meta = voltage.get_metadata();

    // The input ringbuffer metadata do not contain time-dependent metadata,
    // so we must reconstruct it here. (fpga_seq_num)
    const auto seq0 =
        voltage_meta->get_fpga_seq_num()
        + voltage.get_read_valid().begin() * voltage_meta->get_time_downsampling_fpga();
    for (Gather& g : _gathers) {
        const std::shared_ptr<chordMetadata> tiles_meta = g.buf->get_metadata();
        tiles_meta->set_fpga_seq_num(seq0);
        tiles_meta->set_time_downsampling_fpga(_sub_integration_ntime
                                               * voltage_meta->get_time_downsampling_fpga());
    }

    // The ringbuffering here is fishy. We should fix the kernel instead.

    const std::ptrdiff_t time_offset =
        voltage.get_read_valid().begin() % voltage.get_ndarray().extent(0);
    // Ensure there is no ring-buffer wrap-around
    assert((voltage.get_read_valid().end() - 1) % voltage.get_ndarray().extent(0) >= time_offset);
    const kotekan::int4x2_swapped_withoffset_t* const input_memory =
        &voltage.get_ndarray()(time_offset, 0, 0, 0);

    const size_t mask_bytes = (size_t)_num_times / 8 * _num_local_freq;
    const kotekan::uint1x8_t* const rfi_RFImask_memory =
        (const kotekan::uint1x8_t*)device.get_gpu_memory(unique_name + "_allpass_mask", mask_bytes);

    // aka "nt_outer" in n2k.hpp
    const int num_subintegrations = div_noremainder(_num_times, _sub_integration_ntime);

    // The synthetic input: this frame slot's array, not a ring. The injectors must run earlier
    // in this command list on the same stream, so that their packs are complete before the
    // kernel reads them.
    const int8_t* const synth_memory = (const int8_t*)device.get_gpu_memory_array(
        _gnss_synth_name, pipestate.gpu_frame_id, _gpu_buffer_depth, _synth_len);

    record_start_event();
    // A comb without GNSS channels has nothing to compute; its tiles stay zero.
    if (!dual_correlator)
        return record_end_event();

    // The extended triangle, per frame slot; never leaves the GPU.
    const auto& dp = dual_correlator->params;
    // Per-subintegration stride of the output: n_freq_out slices.
    const size_t vis_tstride = (size_t)dp.n_freq_out * dp.vmat_fstride;
    std::int32_t* const d_vis = (std::int32_t*)device.get_gpu_memory_array(
        unique_name + "_vis", pipestate.gpu_frame_id, _gpu_buffer_depth, _vis_len);

    const cudaStream_t stream = device.getStream(cuda_stream_id);

    dual_correlator->launch(d_vis, (const int8_t*)input_memory, synth_memory,
                            (const uint32_t*)rfi_RFImask_memory, num_subintegrations,
                            _sub_integration_ntime, stream, false);

    // The GNSS tiles of the comb channels, one gather per output buffer.
    for (Gather& g : _gathers)
        CHECK_CUDA_ERROR(gnss_cuda::launch_gather_gnss_tiles(
            d_vis, g.d_sel, g.out.empty() ? nullptr : g.d_out, (int)g.sel.size(), g.n_tiles,
            num_subintegrations, dp.vmat_fstride, (int)vis_tstride, g.buf->get_ndarray().data(),
            stream));

    CHECK_CUDA_ERROR(cudaGetLastError());

    return record_end_event();
}

void cudaCorrelatorDual::finalize_frame() {
    // Advance the input ringbuffers
    voltage.finish_read();
    cudaCommand::finalize_frame();
}
