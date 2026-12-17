#include "N2Accumulate.hpp"

#include "Config.hpp"            // for Config
#include "DataType.hpp"          // for DataType
#include "FrameDesc.hpp"         // for FrameDesc
#include "Hash.hpp"              // for operator!=
#include "N2FrameDesc.hpp"       // for N2FrameDesc
#include "N2FrameView.hpp"       // for N2FrameView
#include "N2Layout.hpp"          // for N2Layout
#include "N2Metadata.hpp"        // for N2Metadata, get_N2_metadata
#include "N2Util.hpp"            // for frameID, modulo, operator+, cfloat, cmap
#include "NDArray.hpp"           // for GenericNDArray
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"         // for Telescope, freq_id_t
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "chordMetadata.hpp"     // for chordMetadata, get_chord_metadata
#include "configUpdater.hpp"     // for configUpdater
#include "dataset.hpp"           // for dset_id_t
#include "div.hpp"               // for div_ceil, num_triangle_blocks
#include "kotekanLogging.hpp"    // for FATAL_ERROR, DEBUG, FATAL_ERROR_NON_OO, INFO
#include "prometheusMetrics.hpp" // for Metrics, Gauge
#include "timeUtil.hpp"          // for EOP, get_UT1_from_ERA, get_ERA_from_UT1, get_UT1_from_time

#include "fmt.hpp"          // for compile_string_to_view
#include "gsl-lite.hpp"     // for span
#include "jsonMetadata.hpp" // for MAX_NUM_RFI_THRESHOLDS

#include <algorithm>  // for fill, find, sort
#include <array>      // for array
#include <assert.h>   // for assert
#include <cmath>      // for isfinite
#include <complex>    // for complex, operator*, conj, operator-, norm
#include <cstring>    // for memcpy, memset
#include <exception>  // for exception
#include <functional> // for bind, function, placeholders
#include <limits>     // for numeric_limits
#include <math.h>     // for floor
#include <memory>     // for shared_ptr, __shared_ptr_access, dynamic_pointer_cast
#include <mutex>      // for mutex, lock_guard
#include <ostream>    // for ostream, basic_ostream
#include <string>     // for string, to_string
#include <utility>    // for pair, swap
#include <vector>     // for vector
#ifdef WITH_OMP
#include <omp.h>
#endif
#include <time.h> // for timespec, size_t
#include <vector> // for vector


using namespace std::placeholders;

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;
using N2::frameID;

REGISTER_KOTEKAN_STAGE(N2Accumulate);

enum class AccumState {
    START,
    WAITING_FOR_ALIGNMENT,
    READY,
    ACCUMULATING,
};


static std::vector<int> element_reorder(const Telescope& tel, int64_t num_elements,
                                        ElementOrder from, ElementOrder to) {
    std::vector<int> reorder(num_elements);
    for (int64_t el = 0; el < num_elements; ++el)
        reorder[el] =
            tel.station_id_to_element_index(tel.element_index_to_station_id(el, from), to);
    return reorder;
}

N2Accumulate::N2Accumulate(Config& config, const std::string& unique_name,
                           bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&N2Accumulate::main_thread, this)),
    _num_freq_per_n2k_frame(config.get<int64_t>(unique_name, "num_freq_per_n2k_frame")),
    _bin_in_ERA(config.get_default<bool>(unique_name, "bin_in_ERA", false)),
    _num_subintegrations_per_bin(
        config.get_default<int64_t>(unique_name, "num_subintegrations_per_bin", 0)),
    _num_bins_per_rotation(config.get_default<uint32_t>(unique_name, "num_bins_per_rotation", 0)),
    _packet_loss_is_scalar(config.get<bool>(unique_name, "packet_loss_is_scalar")),
    _upchannelization_factor(
        config.get_default<int64_t>(unique_name, "input_upchannelization_factor", 1)),
    _n_fpga_samples_per_n2k_frame(config.get<int64_t>(unique_name, "samples_per_data_set")
                                  * _upchannelization_factor),
    _n_fpga_samples_per_n2k_correlation(config.get<int64_t>(unique_name, "sub_integration_ntime")
                                        * _upchannelization_factor),
    _num_polarizations(config.get<int64_t>(unique_name, "num_polarizations")),
    _num_dishes(config.get<int64_t>(unique_name, "num_dishes")),
    _num_elements(_num_polarizations * _num_dishes),
    _num_workers(config.get_default<int>(unique_name, "num_workers", 1)),
    _do_fringestop(config.get_default<bool>(unique_name, "do_fringestop", false)),
    _fringestop_config_path(
        config.get_default<std::string>(unique_name, "fringestop_updatable_config", "")),
    _next_do_fringestop(_do_fringestop),
    _next_fringestop_valid_at_seq(std::numeric_limits<int64_t>::max()),
    _variance_mode(config.get<N2VarianceMode>(unique_name, "variance_mode")),
    _debug_accum_mode(config.get_default<bool>(unique_name, "debug_accum_mode", false)),
    _profile_info(config.get_default<bool>(unique_name, "profile_info", false)),
    _rfi_first_stage_config_path(config.get_default<std::string>(
        unique_name, "rfi_first_stage_enabled_updatable_config", "")),
    _rfi_first_stage_enabled(true), _next_rfi_first_stage_enabled(true),
    _next_rfi_first_stage_valid_at_seq(std::numeric_limits<int64_t>::max()),
    _dtv_mask_config_path(
        config.get_default<std::string>(unique_name, "dtv_mask_enabled_updatable_config", "")),
    _dtv_mask_enabled(false), _next_dtv_mask_enabled(false),
    _next_dtv_mask_valid_at_seq(std::numeric_limits<int64_t>::max()), _tel(Telescope::instance()),
    _input_order(config.get_default<ElementOrder>(unique_name, "input_order",
                                                  _tel.fiducial_element_order())),
    _output_order(config.get_default<ElementOrder>(unique_name, "output_order",
                                                   _tel.fiducial_element_order())),
    _reorder(element_reorder(_tel, _num_elements, _input_order, _output_order)),
    _feed_positions_m(_tel.get_feed_positions_m(_num_elements, _input_order)),
    _fringestop_mask(_tel.get_fringestop_mask(_num_elements, _input_order)),
    n_valid_gauge(Metrics::instance().add_gauge("kotekan_N2accumulate_frac_valid_fpga_ticks",
                                                unique_name, {"freq_id"})),
    n_pl_gauge(Metrics::instance().add_gauge("kotekan_N2accumulate_frac_flagged_fpga_ticks_pl",
                                             unique_name, {"freq_id"})),
    n_rfi_gauge(Metrics::instance().add_gauge("kotekan_N2accumulate_frac_flagged_fpga_ticks_rfi",
                                              unique_name, {"freq_id"})),
    n_rfi_only_gauge(Metrics::instance().add_gauge(
        "kotekan_N2accumulate_frac_flagged_fpga_ticks_rfi_only", unique_name, {"freq_id"})) {

    out_buf = get_buffer("out_buf");
    out_buf->register_producer(unique_name);

    // Ensure outgoing buffer is of type N2
    if (out_buf->buffer_type != "N2")
        FATAL_ERROR("N2Accumulate out_buf ({:s}) is not of type N2.", out_buf->buffer_name);

    in_buf = get_buffer("in_buf");
    in_buf->register_consumer(unique_name);

    in_counts_buf = get_buffer("in_counts_buf");
    in_counts_buf->register_consumer(unique_name);

    in_rficounts_buf = get_buffer("in_rficounts_buf");
    in_rficounts_buf->register_consumer(unique_name);

    in_plcounts_buf = get_buffer("in_plcounts_buf");
    in_plcounts_buf->register_consumer(unique_name);

    in_rfiframemask_buf = config.exists(unique_name, "in_rfiframemask_buf")
                              ? get_buffer("in_rfiframemask_buf")
                              : nullptr;
    if (in_rfiframemask_buf != nullptr)
        in_rfiframemask_buf->register_consumer(unique_name);

    if (!_fringestop_config_path.empty()) {
        using namespace std::placeholders;
        INFO("Subscribing {:s} to updatable config.", _fringestop_config_path);
        kotekan::configUpdater::instance().subscribe(
            _fringestop_config_path,
            std::bind(&N2Accumulate::receive_fringestop_enabled, this, _1));
        // Only a setting valid from startup overrides do_fringestop for the first bins.
        update_fringestop(0);
    }

    // Optional bad feed mask (1 == good), folded into the output frames'
    // per-element flags. Consumed 1:1 with the correlation frames.
    in_bad_feed_mask_buf = config.exists(unique_name, "in_bad_feed_mask_buf")
                               ? get_buffer("in_bad_feed_mask_buf")
                               : nullptr;
    if (in_bad_feed_mask_buf != nullptr)
        in_bad_feed_mask_buf->register_consumer(unique_name);

    // Optional gains, recorded in the output frames. Polled, not consumed 1:1.
    in_gains_buf =
        config.exists(unique_name, "in_gains_buf") ? get_buffer("in_gains_buf") : nullptr;
    if (in_gains_buf != nullptr)
        _gains_reader.emplace(in_gains_buf, unique_name);

    // Optional mean projector: GnssN2Project's basis record in, one frame per bin out.
    in_proj_basis_buf =
        config.exists(unique_name, "in_proj_basis_buf") ? get_buffer("in_proj_basis_buf") : nullptr;
    out_proj_mean_buf =
        config.exists(unique_name, "out_proj_mean_buf") ? get_buffer("out_proj_mean_buf") : nullptr;
    if ((in_proj_basis_buf == nullptr) != (out_proj_mean_buf == nullptr))
        FATAL_ERROR("N2Accumulate: in_proj_basis_buf and out_proj_mean_buf go together");
    if (in_proj_basis_buf != nullptr) {
        in_proj_basis_buf->register_consumer(unique_name);
        out_proj_mean_buf->register_producer(unique_name);
    }

    // Sanity checks on initialization
    {
        if (_do_fringestop && !_tel.phase_center_is_set())
            FATAL_ERROR("do_fringestop is set but the telescope phase center (dish_coelev_deg) is "
                        "not.");

        // number of frequencies in incoming frames from n2k
        if (_num_freq_per_n2k_frame <= 0)
            FATAL_ERROR("num_freq_per_n2k_frame is not positive: {:d}", _num_freq_per_n2k_frame);

        // accumulation setup
        if (!_bin_in_ERA
            && (_num_subintegrations_per_bin <= 0 || _num_subintegrations_per_bin % 2 != 0))
            FATAL_ERROR("N2Accumulate configured to use fixed-sample accumulation "
                        "(bin_in_ERA is false) with non-positive or odd (should be "
                        "positive and even!) num_subintegrations_per_bin: {:d}",
                        _num_subintegrations_per_bin);
        if (_bin_in_ERA && _num_bins_per_rotation <= 0)
            FATAL_ERROR("N2Accumulate configured to use ERA-based binning (bin_in_ERA is true) "
                        "with non-positive num_bins_per_rotation {:d}.",
                        _num_bins_per_rotation);

        if (!_packet_loss_is_scalar)
            FATAL_ERROR(
                "N2Accumulate configured to use packet loss matrix, which is not implemented.");

        // sampling information
        if (!(_upchannelization_factor > 0))
            FATAL_ERROR("input_upchannelization_factor is not positive: {:d}",
                        _upchannelization_factor);
        if (!(_n_fpga_samples_per_n2k_frame > 0))
            FATAL_ERROR("samples_per_data_set is not positve: {:d}", _n_fpga_samples_per_n2k_frame);
        if (!(_n_fpga_samples_per_n2k_correlation > 0))
            FATAL_ERROR("sub_integration_ntime is not positve: {:d}",
                        _n_fpga_samples_per_n2k_correlation);
        if (!(_n_fpga_samples_per_n2k_frame % _n_fpga_samples_per_n2k_correlation == 0))
            FATAL_ERROR(
                "samples_per_data_set ({:d}) is not a multiple of sub_integration_ntime ({:d})",
                _n_fpga_samples_per_n2k_frame, _n_fpga_samples_per_n2k_correlation);

        // Number of elements (polarization x dish) in the array.
        if (_num_elements <= 0)
            FATAL_ERROR("num_elements is not positive: {:d}", _num_elements);

        // Check num_elements is consistent with the count & correlation blocksizes.
        if (!(_num_elements % _n2k_correlation_blocksize == 0))
            FATAL_ERROR(
                "num_elements ({:d}) is not a multiple of the correlation block size ({:d})",
                _num_elements, _n2k_correlation_blocksize);

        if (!(_num_elements % (8 * _n2k_counts_blocksize) == 0))
            FATAL_ERROR("num_elements ({:d}) / 8 is not a multiple of the counts block size ({:d})",
                        _num_elements, _n2k_counts_blocksize);
    }

    // Compute derived quantities
    {
        // number of "integrations" (coarse time samples) per n2k (gpu) frame
        _n_integrations_per_n2k_frame =
            _n_fpga_samples_per_n2k_frame / _n_fpga_samples_per_n2k_correlation;
        assert(_n_fpga_samples_per_n2k_frame % _n_fpga_samples_per_n2k_correlation == 0
               && "_n_fpga_samples_per_n2k_frame must be a multiple of "
                  "_n_fpga_samples_per_n2k_correlation");

        // sizes for blocked input correlation matrix
        _n2k_correlation_lin_blocks = kotekan::div_ceil(_num_elements, _n2k_correlation_blocksize);
        _n2k_correlation_num_blocks =
            kotekan::num_triangle_blocks(_num_elements, _n2k_correlation_blocksize);

        // Total number of correlation values per time & frequency,
        // because of blocking this will include some redundant values.
        _n2k_correlation_num_products =
            _n2k_correlation_num_blocks * _n2k_correlation_blocksize * _n2k_correlation_blocksize;

        // sizes for blocked input counts matrix
        _n2k_counts_lin_blocks = kotekan::div_ceil(_num_elements / 8, _n2k_counts_blocksize);
        _n2k_counts_num_blocks =
            kotekan::num_triangle_blocks(_num_elements / 8, _n2k_counts_blocksize);

        // Total number of counts values per time & frequency,
        // because of blocking this will include some redundant values.
        _n2k_counts_num_products =
            _n2k_counts_num_blocks * _n2k_counts_blocksize * _n2k_counts_blocksize;

        // Total number of visibilities per time & frequency in output.
        _N2_num_products = (_num_elements * (_num_elements + 1)) / 2;
    }

    // Initialize these here using the computed _n2k_correlation_num_products *
    // _num_freq_per_n2k_frame (accumulate the full, blocked matrix x frequencies from the GPU)
    _vis = std::vector<int32_t>(2 * _num_freq_per_n2k_frame * _n2k_correlation_num_products,
                                0); // vis with complex as 2 ints
    _var = std::vector<float>(_num_freq_per_n2k_frame * _n2k_correlation_num_products,
                              0.0f); // real-valued variance estimates

    // number of fpga samples, per frequency, in frame
    _n_valid_fpga_samples_in_vis = std::vector<int32_t>(_num_freq_per_n2k_frame, 0);
    _n_valid_sample_diff_sq_sum = std::vector<float>(_num_freq_per_n2k_frame, 0);
    _n_usable_variance_pairs = std::vector<int32_t>(_num_freq_per_n2k_frame, 0);
    _n_rfi_samples_in_vis = std::vector<uint64_t>(_num_freq_per_n2k_frame, 0);
    _n_pl_samples_in_vis = std::vector<uint64_t>(_num_freq_per_n2k_frame, 0);
    _accum_bad_feed_mask = std::vector<uint8_t>(_num_elements, 1u);

    _vis_samples_in_out_frame = 0;
    _n_rfi_first_stage_enabled_ticks = 0;
    _n_dtv_mask_enabled_ticks = 0;
    _accum_fpga_start_tick = -1;
    _accum_bin_idx = -1;

    if (!_rfi_first_stage_config_path.empty())
        kotekan::configUpdater::instance().subscribe(
            _rfi_first_stage_config_path,
            std::bind(&N2Accumulate::receive_rfi_first_stage_enabled, this, _1));
    if (!_dtv_mask_config_path.empty())
        kotekan::configUpdater::instance().subscribe(
            _dtv_mask_config_path, std::bind(&N2Accumulate::receive_dtv_mask_enabled, this, _1));

    // Ensure incoming buffer shapes and type are correct
    in_buf->require_frame_desc(kotekan::GenericNDArray::describe(
        kotekan::int32, "n2k_correlation",
        {_n_integrations_per_n2k_frame, _num_freq_per_n2k_frame, _n2k_correlation_num_blocks,
         _n2k_correlation_blocksize, _n2k_correlation_blocksize, 2},
        {"Tc", "F", "DPhi", "DPlo1", "DPlo2", "C"},
        {_n_fpga_samples_per_n2k_correlation, 1, 16, 1, 1, 1}));

    in_counts_buf->require_frame_desc(kotekan::GenericNDArray::describe(
        kotekan::int32, "n2k_counts",
        {_n_integrations_per_n2k_frame, _num_freq_per_n2k_frame, _n2k_counts_num_blocks,
         _n2k_counts_blocksize, _n2k_counts_blocksize},
        {"Tc", "F", "D8Phi", "D8Plo1", "D8Plo2"},
        {_n_fpga_samples_per_n2k_correlation, 1, 64, 8, 8}));

    in_rficounts_buf->require_frame_desc(kotekan::GenericNDArray::describe(
        kotekan::int32, "RFImask_counts", {_n_integrations_per_n2k_frame, _num_freq_per_n2k_frame},
        {"Tc", "F"}, {_n_fpga_samples_per_n2k_correlation, 1}));

    in_plcounts_buf->require_frame_desc(
        kotekan::GenericNDArray::describe(kotekan::int32, "pl_lost_counts_scalar",
                                          {_n_integrations_per_n2k_frame, _num_freq_per_n2k_frame},
                                          {"Tc", "F"}, {_n_fpga_samples_per_n2k_correlation, 1}));

    if (in_rfiframemask_buf != nullptr)
        in_rfiframemask_buf->require_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::uint8, "RFIFrameMask",
            {_n_integrations_per_n2k_frame, _num_freq_per_n2k_frame}, {"Tc", "F"},
            {_n_fpga_samples_per_n2k_correlation, 1}));

    if (in_bad_feed_mask_buf != nullptr) {
        // The mask is consumed 1:1 with the correlation frames, so each mask frame must be
        // one mask sample covering exactly one correlation frame.
        const std::shared_ptr<const kotekan::GenericNDArray> mask_desc =
            in_bad_feed_mask_buf->require_frame_desc<kotekan::GenericNDArray>();
        if (mask_desc->get_value_datatype() != kotekan::int8 || mask_desc->get_rank() != 3
            || mask_desc->get_extent(0) != 1 || mask_desc->get_extent(1) != _num_polarizations
            || mask_desc->get_extent(2) != _num_dishes)
            FATAL_ERROR("in_bad_feed_mask_buf {:s} must be int8 [1, {:d}, {:d}]",
                        in_bad_feed_mask_buf->buffer_name, _num_polarizations, _num_dishes);
        if (mask_desc->get_dimscaling(0) != _n_fpga_samples_per_n2k_frame)
            FATAL_ERROR("each bad feed mask frame must cover exactly one correlation frame: "
                        "{:d} samples != {:d}",
                        mask_desc->get_dimscaling(0), _n_fpga_samples_per_n2k_frame);
    }

    if (in_gains_buf != nullptr) {
        in_gains_buf->require_frame_desc(
            gains_frame_desc(_num_freq_per_n2k_frame, _num_polarizations, _num_dishes));
        _gain_reorder =
            element_reorder(_tel, _num_elements, _tel.fiducial_element_order(), _output_order);
        _gains.assign(_num_freq_per_n2k_frame * _num_elements, N2::cfloat{-1.0f, 0.0f});
    }


    // Validate that the output buffer's frame descriptor (set by bufferFactory) matches
    // what this stage will produce
    {
        auto n2_desc = out_buf->require_frame_desc<kotekan::N2FrameDesc>();
        // Validate the descriptor matches what we expect to produce
        if (n2_desc->get_num_elements() != (uint32_t)_num_elements) {
            FATAL_ERROR(
                "N2Accumulate: Output buffer num_elements ({:d}) does not match expected ({:d})",
                n2_desc->get_num_elements(), _num_elements);
        }
        if (n2_desc->get_num_ev() != 0) {
            FATAL_ERROR("N2Accumulate: Output buffer num_ev ({:d}) must be 0",
                        n2_desc->get_num_ev());
        }
        if (n2_desc->get_num_products() != (uint32_t)_N2_num_products) {
            FATAL_ERROR(
                "N2Accumulate: Output buffer num_products ({:d}) does not match expected ({:d})",
                n2_desc->get_num_products(), _N2_num_products);
        }
        if (n2_desc->get_n2_layout() != N2Layout::FullUpperTri) {
            FATAL_ERROR("N2Accumulate: Output buffer n2_layout must be FullUpperTri");
        }
    }
}

void N2Accumulate::main_thread() {

    auto& comp_time_seconds_metric =
        Metrics::instance().add_gauge("kotekan_N2accumulate_accum_time", unique_name);
    auto& samples_in_out_frame = Metrics::instance().add_gauge(
        "kotekan_N2accumulate_samples_in_accumulated_out_frame", unique_name);
    auto& skipped_input_frames = Metrics::instance().add_gauge(
        "kotekan_N2accumulate_skipped_frames", unique_name, {"freq_id", "reason"});
    auto& proj_mean_dropped = Metrics::instance().add_counter(
        "kotekan_N2accumulate_proj_mean_dropped_total", unique_name);

    frameID in_frame_id(in_buf);
    frameID in_counts_frame_id(in_counts_buf);
    frameID in_rficounts_frame_id(in_rficounts_buf);
    frameID in_plcounts_frame_id(in_plcounts_buf);
    // Without a frame mask input this is not used; any buffer gives it a valid range
    frameID in_rfiframemask_frame_id(in_rfiframemask_buf != nullptr ? in_rfiframemask_buf : in_buf);
    int in_bad_feed_mask_frame_id = 0; // only used when the mask input is wired
    int in_proj_basis_frame_id = 0;    // only used when the basis input is wired
    int previous_in_proj_basis_frame_id = -1;
    frameID out_frame_id(out_buf);

    int previous_in_frame_id = -1;
    int previous_in_counts_frame_id = -1;
    int previous_in_rficounts_frame_id = -1;
    int previous_in_plcounts_frame_id = -1;
    int previous_in_rfiframemask_frame_id = -1;
    int previous_in_bad_feed_mask_frame_id = -1; // only used when the mask input is wired
    bool have_previous_seq = false;
    int64_t previous_seq = 0;
    std::vector<int> coarse_freq_order;

    INFO("Accumulating GPU output for {:s}[{:d}] putting result in {:s}[{:d}]", in_buf->buffer_name,
         in_frame_id, out_buf->buffer_name, out_frame_id);

    uint64_t corr_stride_t = 2 * _n2k_correlation_num_products * _num_freq_per_n2k_frame;
    uint64_t corr_stride_f = 2 * _n2k_correlation_num_products;
    int64_t counts_stride_t = _n2k_counts_num_products * _num_freq_per_n2k_frame;
    int64_t counts_stride_f = _n2k_counts_num_products;

    // Pointers to individual frames' data
    const int32_t* corr_t0 = nullptr;
    const int32_t* corr_t1 = nullptr;
    const int32_t* counts_mat_t0 = nullptr;
    const int32_t* counts_mat_t1 = nullptr;
    const int32_t* rficounts_t0 = nullptr;
    const int32_t* rficounts_t1 = nullptr;
    const int32_t* plcounts_t0 = nullptr;
    const int32_t* plcounts_t1 = nullptr;
    const uint8_t* rfiframemask_t0 = nullptr;
    const uint8_t* rfiframemask_t1 = nullptr;
    const uint8_t* basis_t0 = nullptr;
    const uint8_t* basis_t1 = nullptr;

    // EOP at target fringestop time.
    EOP target_eop = eop_null;

    // storage for each frequency's fringe phases, declared here so it is only
    // allocated once.
    std::vector<std::vector<std::complex<float>>> fringe_phase_t0(
        _num_freq_per_n2k_frame, std::vector<std::complex<float>>(_num_elements, _sentinel_phase));
    std::vector<std::vector<std::complex<float>>> fringe_phase_t1(
        _num_freq_per_n2k_frame, std::vector<std::complex<float>>(_num_elements, _sentinel_phase));

    // We start with START.
    AccumState state = AccumState::START;

    // track the number of skipped input frames per frequency
    std::vector<uint64_t> _vis_input_frames_skipped_rfi(_num_freq_per_n2k_frame, 0);

    // Frame mask used without an RFI frame mask input
    const std::vector<uint8_t> all_good_rfiframemask(
        _n_integrations_per_n2k_frame * _num_freq_per_n2k_frame, 1);
    // Time samples per correlation; the counts are in these units
    const int64_t samples_per_correlation =
        _n_fpga_samples_per_n2k_correlation / _upchannelization_factor;

#ifdef WITH_OMP
    [[maybe_unused]] double prof_last_time = omp_get_wtime();
#endif

    while (!stop_thread) {

        // Fetch a new correlation frame
        DEBUG("Waiting for new correlation frame {:s}[{:d}].", in_buf->buffer_name, in_frame_id);
        const int32_t* corr = (int32_t*)in_buf->wait_for_full_frame(unique_name, in_frame_id);
        if (corr == nullptr)
            break;

        // Fetch a new counts frame
        DEBUG("Waiting for new input counts frame {:s}[{:d}].", in_counts_buf->buffer_name,
              in_counts_frame_id);
        const int32_t* counts_mat =
            (int32_t*)in_counts_buf->wait_for_full_frame(unique_name, in_counts_frame_id);
        if (counts_mat == nullptr)
            break;

        // Fetch a new rficounts frame
        DEBUG("Waiting for new input RFIcounts frame {:s}[{:d}].", in_rficounts_buf->buffer_name,
              in_rficounts_frame_id);
        const int32_t* rficounts =
            (int32_t*)in_rficounts_buf->wait_for_full_frame(unique_name, in_rficounts_frame_id);
        if (rficounts == nullptr)
            break;

        // Fetch a new plcounts frame
        DEBUG("Waiting for new input PLcounts frame {:s}[{:d}].", in_plcounts_buf->buffer_name,
              in_plcounts_frame_id);
        const int32_t* plcounts =
            (int32_t*)in_plcounts_buf->wait_for_full_frame(unique_name, in_plcounts_frame_id);
        if (plcounts == nullptr)
            break;

        // Fetch a new rfiframemask frame, if any. Without one all samples are kept.
        const uint8_t* rfiframemask = nullptr;
        if (in_rfiframemask_buf != nullptr) {
            DEBUG("Waiting for new input RFIFrameMask frame {:s}[{:d}].",
                  in_rfiframemask_buf->buffer_name, in_rfiframemask_frame_id);
            rfiframemask = (uint8_t*)in_rfiframemask_buf->wait_for_full_frame(
                unique_name, in_rfiframemask_frame_id);
            if (rfiframemask == nullptr)
                break;
        } else {
            rfiframemask = all_good_rfiframemask.data();
        }

        // Fetch the bad feed mask applied to this frame, when wired. Masks arrive 1:1
        // with the correlation frames, so the recorded flags are exactly the masks the
        // GPU applied to the accumulated data.
        const uint8_t* bad_feed_mask = nullptr;
        if (in_bad_feed_mask_buf != nullptr) {
            DEBUG("Waiting for new bad feed mask frame {:s}[{:d}].",
                  in_bad_feed_mask_buf->buffer_name, in_bad_feed_mask_frame_id);
            bad_feed_mask = (uint8_t*)in_bad_feed_mask_buf->wait_for_full_frame(
                unique_name, in_bad_feed_mask_frame_id);
            if (bad_feed_mask == nullptr)
                break;
        }

        // Fetch the basis record of this frame's projection, when wired.
        const uint8_t* proj_basis = nullptr;
        if (in_proj_basis_buf != nullptr) {
            proj_basis =
                in_proj_basis_buf->wait_for_full_frame(unique_name, in_proj_basis_frame_id);
            if (proj_basis == nullptr)
                break;
        }

        // Get metadata for all incoming frames.
        std::shared_ptr<chordMetadata> frame_metadata = get_chord_metadata(in_buf, in_frame_id);

        std::shared_ptr<chordMetadata> counts_metadata =
            get_chord_metadata(in_counts_buf, in_counts_frame_id);
        std::shared_ptr<chordMetadata> rficounts_metadata =
            get_chord_metadata(in_rficounts_buf, in_rficounts_frame_id);
        std::shared_ptr<chordMetadata> plcounts_metadata =
            get_chord_metadata(in_plcounts_buf, in_plcounts_frame_id);
        const std::shared_ptr<chordMetadata> rfiframemask_metadata =
            in_rfiframemask_buf != nullptr
                ? get_chord_metadata(in_rfiframemask_buf, in_rfiframemask_frame_id)
                : nullptr;

        // Check synchronization
        if (frame_metadata->get_fpga_seq_num() != counts_metadata->get_fpga_seq_num()) {
            FATAL_ERROR("Correlation buffer {:s}[{:d}] seq={:d} has lost synchronization with "
                        "Counts buffer {:s}[{:d}] seq={:d}",
                        in_buf->buffer_name, in_frame_id, frame_metadata->get_fpga_seq_num(),
                        in_counts_buf->buffer_name, in_counts_frame_id,
                        counts_metadata->get_fpga_seq_num());
        }
        if (frame_metadata->get_fpga_seq_num() != rficounts_metadata->get_fpga_seq_num()) {
            FATAL_ERROR("Correlation buffer {:s}[{:d}] seq={:d} has lost synchronization with "
                        "RFICounts buffer {:s}[{:d}] seq={:d}",
                        in_buf->buffer_name, in_frame_id, frame_metadata->get_fpga_seq_num(),
                        in_rficounts_buf->buffer_name, in_rficounts_frame_id,
                        rficounts_metadata->get_fpga_seq_num());
        }
        if (frame_metadata->get_fpga_seq_num() != plcounts_metadata->get_fpga_seq_num()) {
            FATAL_ERROR("Correlation buffer {:s}[{:d}] seq={:d} has lost synchronization with "
                        "PLCounts buffer {:s}[{:d}] seq={:d}",
                        in_buf->buffer_name, in_frame_id, frame_metadata->get_fpga_seq_num(),
                        in_plcounts_buf->buffer_name, in_plcounts_frame_id,
                        plcounts_metadata->get_fpga_seq_num());
        }
        if (rfiframemask_metadata
            && frame_metadata->get_fpga_seq_num() != rfiframemask_metadata->get_fpga_seq_num()) {
            FATAL_ERROR("Correlation buffer {:s}[{:d}] seq={:d} has lost synchronization with "
                        "RFIFrameMask buffer {:s}[{:d}] seq={:d}",
                        in_buf->buffer_name, in_frame_id, frame_metadata->get_fpga_seq_num(),
                        in_rfiframemask_buf->buffer_name, in_rfiframemask_frame_id,
                        rfiframemask_metadata->get_fpga_seq_num());
        }
        if (in_bad_feed_mask_buf != nullptr) {
            const std::shared_ptr<chordMetadata> bad_feed_mask_metadata =
                get_chord_metadata(in_bad_feed_mask_buf, in_bad_feed_mask_frame_id);
            if (frame_metadata->get_fpga_seq_num() != bad_feed_mask_metadata->get_fpga_seq_num()) {
                FATAL_ERROR("Correlation buffer {:s}[{:d}] seq={:d} has lost synchronization with "
                            "bad feed mask buffer {:s}[{:d}] seq={:d}",
                            in_buf->buffer_name, in_frame_id, frame_metadata->get_fpga_seq_num(),
                            in_bad_feed_mask_buf->buffer_name, in_bad_feed_mask_frame_id,
                            bad_feed_mask_metadata->get_fpga_seq_num());
            }
        }

        // Counts and masks must refer to the same times and frequencies as the correlations.
        std::vector<std::pair<const char*, std::shared_ptr<chordMetadata>>> stream_metadata{
            {{"correlation", frame_metadata},
             {"counts", counts_metadata},
             {"RFI counts", rficounts_metadata},
             {"packet-loss counts", plcounts_metadata}}};
        if (rfiframemask_metadata)
            stream_metadata.push_back({"RFI frame mask", rfiframemask_metadata});
        for (const auto& stream : stream_metadata) {
            if (!stream.second->has_coarse_freq()) {
                FATAL_ERROR("N2Accumulate missing coarse-frequency metadata in {} stream",
                            stream.first);
            }
            if (!stream.second->has_time_downsampling_fpga()) {
                FATAL_ERROR("N2Accumulate missing time-downsampling metadata in {} stream",
                            stream.first);
            }
        }
        const auto frame_coarse_freq = frame_metadata->get_coarse_freq();
        const int64_t frame_time_downsampling = frame_metadata->get_time_downsampling_fpga();
        if (frame_coarse_freq.size() != static_cast<size_t>(_num_freq_per_n2k_frame)) {
            FATAL_ERROR("N2Accumulate coarse-frequency length mismatch: got {:d}, expected {:d}",
                        frame_coarse_freq.size(), _num_freq_per_n2k_frame);
        }
        for (const auto& stream : stream_metadata) {
            if (stream.second->get_coarse_freq() != frame_coarse_freq) {
                FATAL_ERROR("N2Accumulate coarse-frequency mismatch in {} stream", stream.first);
            }
            if (stream.second->get_time_downsampling_fpga() != frame_time_downsampling) {
                FATAL_ERROR("N2Accumulate time-downsampling mismatch in {} stream", stream.first);
            }
        }

        // The correlation period in the metadata must be the configured sub-integration.
        if (frame_time_downsampling != _n_fpga_samples_per_n2k_correlation) {
            FATAL_ERROR("N2Accumulate correlation period {:d} in the metadata differs from "
                        "sub_integration_ntime {:d}",
                        frame_time_downsampling, _n_fpga_samples_per_n2k_correlation);
        }
        if (coarse_freq_order.empty()) {
            coarse_freq_order = frame_coarse_freq;
            // Coarse channels may leave the upchannelization factors unset
            const std::vector<int> frame_upchan_factor =
                frame_metadata->has_freq_upchan_factor()
                    ? frame_metadata->get_freq_upchan_factor()
                    : std::vector<int>(_num_freq_per_n2k_frame, 1);
            if (frame_upchan_factor
                != std::vector<int>(_num_freq_per_n2k_frame, _upchannelization_factor))
                FATAL_ERROR("N2Accumulate input_upchannelization_factor {:d} differs from the "
                            "upchannelization factors in the correlation metadata",
                            _upchannelization_factor);
            set_frequencies(*frame_metadata);
        } else if (frame_coarse_freq != coarse_freq_order) {
            FATAL_ERROR("N2Accumulate coarse-frequency order changed between correlation frames");
        }

        // The newest gains. The first frame is waited for, so that the record never starts on
        // the sentinel: bufferGains produces it at startup. At shutdown the next buffer wait
        // returns.
        if (_gains_reader && _gains_reader->update(frame_coarse_freq, _gains) > 0)
            INFO("Recording the gains of {:s}[{:d}] from seq {:d}", in_gains_buf->buffer_name,
                 _gains_reader->frame_id(), frame_metadata->get_fpga_seq_num());

        // The even frame may be saved for the next iteration, so frames must be consecutive.
        const int64_t frame_seq = frame_metadata->get_fpga_seq_num();
        // Even/odd pairing requires frames to start on the global frame grid.
        if (frame_seq % _n_fpga_samples_per_n2k_frame != 0) {
            FATAL_ERROR("N2Accumulate unaligned correlation frame: sequence {:d} is not a multiple "
                        "of frame span {:d} FPGA ticks",
                        frame_seq, _n_fpga_samples_per_n2k_frame);
        }
        if (have_previous_seq && frame_seq != previous_seq + _n_fpga_samples_per_n2k_frame) {
            FATAL_ERROR(
                "N2Accumulate nonconsecutive correlation frame: previous {:d}, current {:d}, "
                "required increment {:d}",
                previous_seq, frame_seq, _n_fpga_samples_per_n2k_frame);
        }
        previous_seq = frame_seq;
        have_previous_seq = true;

        if (proj_basis != nullptr) {
            int64_t basis_seq;
            std::memcpy(&basis_seq, proj_basis, sizeof(basis_seq));
            if (basis_seq != frame_seq)
                FATAL_ERROR("Correlation buffer {:s} seq={:d} has lost synchronization with basis "
                            "buffer {:s}[{:d}] seq={:d}",
                            in_buf->buffer_name, frame_seq, in_proj_basis_buf->buffer_name,
                            in_proj_basis_frame_id, basis_seq);
            if (_proj_slot.empty())
                init_proj(proj_basis, frame_metadata->get_coarse_freq());
            for (int64_t t = 0; t < _n_integrations_per_n2k_frame; ++t)
                for (int s = 0; s < _proj_slots; ++s) {
                    int32_t fid;
                    std::memcpy(&fid,
                                proj_basis + _proj_head_bytes
                                    + (t * _proj_slots + s) * _proj_slot_bytes,
                                sizeof(fid));
                    if (fid != _proj_freq_id[s])
                        FATAL_ERROR("N2Accumulate: basis slot {:d} moved from freq_id {:d} to {:d}",
                                    s, _proj_freq_id[s], fid);
                }
        }

        // Only the first count entry of each subintegration and frequency is used
        // (packet_loss_is_scalar), so that is the one that has to be sane.
        for (int64_t t = 0; t < _n_integrations_per_n2k_frame; ++t) {
            for (int64_t f = 0; f < _num_freq_per_n2k_frame; ++f) {
                const int64_t count = counts_mat[t * counts_stride_t + f * counts_stride_f];
                const int64_t rfi_count = rficounts[t * _num_freq_per_n2k_frame + f];
                const int64_t pl_count = plcounts[t * _num_freq_per_n2k_frame + f];
                if (count < 0 || pl_count < 0 || count + pl_count > samples_per_correlation
                    || rfi_count < 0 || rfi_count > samples_per_correlation) {
                    FATAL_ERROR(
                        "N2Accumulate counts out of range at subintegration {:d}, frequency "
                        "{:d}: valid {:d}, packet loss {:d}, RFI {:d}, period {:d}",
                        t, f, count, pl_count, rfi_count, samples_per_correlation);
                }
            }
        }

        // Record the current frame time being processed.
        comp_time_seconds_metric.set(_tel.to_time_ns(frame_metadata->get_fpga_seq_num()) / 1e9);


        // Sequence number for the start of this frame.
        int64_t seq0 = frame_metadata->get_fpga_seq_num();

        // Absolute frame number for this frame (since frame 0)
        int64_t in_frame_num = frame_metadata->get_fpga_seq_num() / _n_fpga_samples_per_n2k_frame;


        // Do some first-time initialization
        if (state == AccumState::START) {

            // During startup, _accum_bin_idx stores the bin index of the last
            // sample (e.g. the one *before* the stage started). This is usually
            // also the bin index of the current (first) frame.
            _accum_bin_idx = get_accum_abs_bin_idx(seq0);

            // Unless the first frame happens to start a new bin! Then
            // _accum_bin_idx should refer to the previous bin.
            if (is_seq_start_of_bin(seq0, _accum_bin_idx))
                _accum_bin_idx--;

            // Now the WAITING_FOR_ALIGNMENT check later will correctly detect
            // if the current frame starts a new bin.

            state = AccumState::WAITING_FOR_ALIGNMENT;
        }

        // Apply a pending first-stage excision switch from the first frame starting at or
        // after its valid seq, the rule cudaRFISKtilde applies. This matches the GPU while
        // each n2k frame covers one voltage frame.
        {
            std::lock_guard<std::mutex> lock(_rfi_first_stage_mutex);
            if (seq0 >= _next_rfi_first_stage_valid_at_seq) {
                _rfi_first_stage_enabled = _next_rfi_first_stage_enabled;
                _next_rfi_first_stage_valid_at_seq = std::numeric_limits<int64_t>::max();
            }
        }
        // The same rule for the DTV mask, which DtvRfiMask applies per n2k frame.
        {
            std::lock_guard<std::mutex> lock(_dtv_mask_mutex);
            if (seq0 >= _next_dtv_mask_valid_at_seq) {
                _dtv_mask_enabled = _next_dtv_mask_enabled;
                _next_dtv_mask_valid_at_seq = std::numeric_limits<int64_t>::max();
            }
        }

        // Accumulate each visibility sample in the in_frame
        // t_outer
        for (int64_t t = 0; t < _n_integrations_per_n2k_frame; ++t) {

#ifdef WITH_OMP
            [[maybe_unused]] double prof_start_time = omp_get_wtime();
#endif


            // "absolute" vis sample number
            int64_t t_abs = t + in_frame_num * _n_integrations_per_n2k_frame;

            // sequence number of this sample in the frame.
            int64_t seq = seq0 + t * _n_fpga_samples_per_n2k_correlation;

            DEBUG("Frame: {0:d}  Sample {1:d}: {2:d} seq: {3:d}", in_frame_num, t, t_abs, seq);

            int64_t bin_idx = get_accum_abs_bin_idx(seq);

            // Startup - wait to be at the beginning of an accumulation bin.
            if (state == AccumState::WAITING_FOR_ALIGNMENT) {

                if (bin_idx > _accum_bin_idx) {
                    // Away we go!
                    assert(t_abs % 2 == 0);
                    _vis_samples_in_out_frame = 0;
                    _n_rfi_first_stage_enabled_ticks = 0;
                    _n_dtv_mask_enabled_ticks = 0;
                    _accum_fpga_start_tick = seq;
                    _accum_bin_idx = bin_idx;
                    target_eop = get_accum_bin_EOP(bin_idx);
                    update_fringestop(seq);

                    state = AccumState::ACCUMULATING;
                    DEBUG("MODE: Setting accum_fpga_start_tick: {0:d}", _accum_fpga_start_tick);
                }
            }

            // If we're not ready to accumulate, keep on spinning until we reach the correct frame.
            if (state != AccumState::ACCUMULATING) {
                DEBUG("Waiting for accumulation bin {:d} to start, currently at {:d}. Skipping"
                      " visibility sample {:d} of {:d} in frame with seq {:d}.",
                      _accum_bin_idx + 1, bin_idx, t, _n_integrations_per_n2k_frame, seq);
                continue;
            }

            DEBUG("Accumulating new visibility sample ({:d} of {:d} in frame).", t,
                  _n_integrations_per_n2k_frame);

            if (_rfi_first_stage_enabled)
                _n_rfi_first_stage_enabled_ticks += _n_fpga_samples_per_n2k_correlation;
            if (_dtv_mask_enabled)
                _n_dtv_mask_enabled_ticks += _n_fpga_samples_per_n2k_correlation;

            // AND the mask of this sample's frame into the current bin's flags: a feed
            // flagged in any frame contributing to the bin is flagged for the whole bin.
            if (bad_feed_mask != nullptr)
                fold_bad_feed_mask_into_accum(bad_feed_mask);

            uint64_t corr_offset_t = t * corr_stride_t;
            uint64_t counts_offset_t = t * counts_stride_t;
            uint64_t rfipl_offset_t = t * _num_freq_per_n2k_frame;

            // Double checking the accumulation arrays are the right shape
            assert(_vis.size() == corr_stride_t);
            assert(_var.size() == corr_stride_t / 2);


            // First: If we're an even frame, save pointers to the correlation and counts matrices
            // and get outta here.
            if (t_abs % 2 == 0) {
                corr_t0 = corr + corr_offset_t;
                counts_mat_t0 = counts_mat + counts_offset_t;
                rficounts_t0 = rficounts + rfipl_offset_t;
                plcounts_t0 = plcounts + rfipl_offset_t;
                rfiframemask_t0 = rfiframemask + rfipl_offset_t;
                if (proj_basis != nullptr)
                    basis_t0 = proj_basis + _proj_head_bytes + t * _proj_slots * _proj_slot_bytes;
                continue;
            }

            // If we're here, this is an odd frame, and the _t0 pointers have been set.
            corr_t1 = corr + corr_offset_t;
            counts_mat_t1 = counts_mat + counts_offset_t;
            rficounts_t1 = rficounts + rfipl_offset_t;
            plcounts_t1 = plcounts + rfipl_offset_t;
            rfiframemask_t1 = rfiframemask + rfipl_offset_t;
            if (proj_basis != nullptr)
                basis_t1 = proj_basis + _proj_head_bytes + t * _proj_slots * _proj_slot_bytes;

            EOP eop_t0 =
                _tel.get_EOP_at_time(_tel.to_time(seq - _n_fpga_samples_per_n2k_correlation / 2));
            EOP eop_t1 =
                _tel.get_EOP_at_time(_tel.to_time(seq + _n_fpga_samples_per_n2k_correlation / 2));

            int64_t n_samples_per_pair = 2 * samples_per_correlation;

#ifdef WITH_OMP
#pragma omp parallel for num_threads(_num_workers)
#endif
            for (int64_t f = 0; f < _num_freq_per_n2k_frame; ++f) {

                // Second: accum packet loss, it's always present.
                _n_pl_samples_in_vis[f] += plcounts_t0[f] + plcounts_t1[f];

                // Second-stage RFI excision.
                if ((!rfiframemask_t0[f]) || (!rfiframemask_t1[f])) {
                    _n_rfi_samples_in_vis[f] += n_samples_per_pair;
                    _vis_input_frames_skipped_rfi.at(f) += 1;
                    continue;
                }

                // Third: accum RFI samples
                _n_rfi_samples_in_vis[f] += rficounts_t0[f] + rficounts_t1[f];

                // Fourth: Normalization - accum the remaining good ticks.
                int64_t count_idx = f * counts_stride_f;

                int32_t count_t0 = counts_mat_t0[count_idx];
                int32_t count_t1 = counts_mat_t1[count_idx];

                _n_valid_fpga_samples_in_vis[f] += count_t0 + count_t1;

                // Both frames need samples to estimate variance; either can contribute to the mean.
                if (count_t0 > 0 && count_t1 > 0)
                    ++_n_usable_variance_pairs[f];

                float samples_diff = count_t1 - count_t0;
                _n_valid_sample_diff_sq_sum[f] += samples_diff * samples_diff;

                // Fifth: Now for the hard part, visibilities and variances
                accum_corr_and_var(_vis.data() + f * corr_stride_f,
                                   _var.data() + f * corr_stride_f / 2, corr_t0 + f * corr_stride_f,
                                   corr_t1 + f * corr_stride_f, _freq_MHz.at(f), target_eop, eop_t0,
                                   eop_t1, count_t0, count_t1, fringe_phase_t0.at(f),
                                   fringe_phase_t1.at(f));

                if (proj_basis != nullptr && _proj_slot[f] >= 0) {
                    const int s = _proj_slot[f];
                    accum_proj(s, basis_t0, count_t0, fringe_phase_t0.at(f));
                    accum_proj(s, basis_t1, count_t1, fringe_phase_t1.at(f));
                    _proj_n_valid[s] += count_t0 + count_t1;
                    _proj_frames[s] += 2;
                }
            }

            // We're adding frames in pairs, increment frame count by 2
            _vis_samples_in_out_frame += 2;

            // Finalize accumulation if the next sample is in a new bin.
            int64_t next_bin_idx = get_accum_abs_bin_idx(seq + _n_fpga_samples_per_n2k_correlation);
            if (next_bin_idx != _accum_bin_idx) {

                DEBUG("Finishing N2Accumulate output frame. Accumulated {:d} visibility samples.",
                      _vis_samples_in_out_frame);
                samples_in_out_frame.set(_vis_samples_in_out_frame);
                // set skipped frame metrics and reset counter
                for (int64_t f = 0; f < _num_freq_per_n2k_frame; ++f) {
                    // _vis_samples_in_out_frame counts both samples of a pair; the skip
                    // counter counts a flagged pair once.
                    float frac_skipped = 2.0
                                         * static_cast<float>(_vis_input_frames_skipped_rfi.at(f))
                                         / _vis_samples_in_out_frame;
                    skipped_input_frames.labels({_freq_labels.at(f), "rfi"}).set(frac_skipped);
                }
                if (in_proj_basis_buf != nullptr)
                    output_proj_mean(proj_mean_dropped);
                output_and_reset(in_frame_id, in_rfiframemask_frame_id, out_frame_id);

                _vis_samples_in_out_frame = 0;
                _n_rfi_first_stage_enabled_ticks = 0;
                _n_dtv_mask_enabled_ticks = 0;
                std::fill(_vis_input_frames_skipped_rfi.begin(),
                          _vis_input_frames_skipped_rfi.end(), 0);
                _accum_fpga_start_tick = seq + _n_fpga_samples_per_n2k_correlation;
                _accum_bin_idx = next_bin_idx;
                target_eop = get_accum_bin_EOP(next_bin_idx);
                update_fringestop(_accum_fpga_start_tick);
            }

#ifdef WITH_OMP
            [[maybe_unused]] double prof_curr_time = omp_get_wtime();
            if (_profile_info) {
                INFO("Adding input frame pair took {:f} ms + {:f} ms idle",
                     (prof_curr_time - prof_start_time) * 1000,
                     (prof_start_time - prof_last_time) * 1000);
            } else {
                DEBUG("Adding input frame pair took {:f} ms + {:f} ms idle",
                      (prof_curr_time - prof_start_time) * 1000,
                      (prof_start_time - prof_last_time) * 1000);
            }
            prof_last_time = prof_curr_time;
#endif

        } // t (vis samples in frame)

        // Advance to the next frame
        if (previous_in_frame_id != -1)
            in_buf->mark_frame_empty(unique_name, previous_in_frame_id);
        previous_in_frame_id = in_frame_id++;
        if (previous_in_counts_frame_id != -1)
            in_counts_buf->mark_frame_empty(unique_name, previous_in_counts_frame_id);
        previous_in_counts_frame_id = in_counts_frame_id++;
        if (previous_in_rficounts_frame_id != -1)
            in_rficounts_buf->mark_frame_empty(unique_name, previous_in_rficounts_frame_id);
        previous_in_rficounts_frame_id = in_rficounts_frame_id++;
        if (previous_in_plcounts_frame_id != -1)
            in_plcounts_buf->mark_frame_empty(unique_name, previous_in_plcounts_frame_id);
        previous_in_plcounts_frame_id = in_plcounts_frame_id++;
        if (in_rfiframemask_buf != nullptr) {
            if (previous_in_rfiframemask_frame_id != -1)
                in_rfiframemask_buf->mark_frame_empty(unique_name,
                                                      previous_in_rfiframemask_frame_id);
            previous_in_rfiframemask_frame_id = in_rfiframemask_frame_id++;
        }
        if (in_bad_feed_mask_buf != nullptr) {
            if (previous_in_bad_feed_mask_frame_id != -1)
                in_bad_feed_mask_buf->mark_frame_empty(unique_name,
                                                       previous_in_bad_feed_mask_frame_id);
            previous_in_bad_feed_mask_frame_id = in_bad_feed_mask_frame_id;
            in_bad_feed_mask_frame_id =
                (in_bad_feed_mask_frame_id + 1) % in_bad_feed_mask_buf->num_frames;
        }
        if (in_proj_basis_buf != nullptr) {
            if (previous_in_proj_basis_frame_id != -1)
                in_proj_basis_buf->mark_frame_empty(unique_name, previous_in_proj_basis_frame_id);
            previous_in_proj_basis_frame_id = in_proj_basis_frame_id;
            in_proj_basis_frame_id = (in_proj_basis_frame_id + 1) % in_proj_basis_buf->num_frames;
        }
    }
}

bool N2Accumulate::receive_rfi_first_stage_enabled(nlohmann::json& update) {
    bool enabled;
    int64_t time_ns;
    try {
        enabled = update.at("enabled").get<bool>();
        time_ns = update.at("valid_at_time_ns").get<int64_t>();
    } catch (const std::exception& e) {
        WARN("Failed to read update to {:s}: {:s}", _rfi_first_stage_config_path, e.what());
        return false;
    }
    // Same rule as cudaRFISKtilde: 0 means from startup, a time before the stream start is
    // refused (it would underflow in to_seq) and true is returned so kotekan keeps running.
    int64_t seq = 0;
    if (time_ns != 0) {
        if (time_ns < _tel.to_time_ns(0)) {
            WARN("Got invalid start time: {:d} - keeping the current first-stage excision state",
                 time_ns);
            return true;
        }
        seq = _tel.to_seq(time_ns);
    }
    INFO("Recording first-stage RFI excision {:s} from seq {:d}", enabled ? "on" : "off", seq);
    std::lock_guard<std::mutex> lock(_rfi_first_stage_mutex);
    _next_rfi_first_stage_enabled = enabled;
    _next_rfi_first_stage_valid_at_seq = seq;
    return true;
}

bool N2Accumulate::receive_dtv_mask_enabled(nlohmann::json& update) {
    // configUpdater passes the config value first, then each POST
    const bool posted = _dtv_mask_config_read;
    _dtv_mask_config_read = true;
    bool enabled;
    int64_t time_ns;
    try {
        enabled = update.at("enabled").get<bool>();
        time_ns = update.at("valid_at_time_ns").get<int64_t>();
    } catch (const std::exception& e) {
        WARN("Failed to read update to {:s}: {:s}", _dtv_mask_config_path, e.what());
        return false;
    }
    std::lock_guard<std::mutex> lock(_dtv_mask_mutex);
    if (!posted) {
        _dtv_mask_enabled = _next_dtv_mask_enabled = enabled;
        return true;
    }
    // Same rule as DtvRfiMask, so both switch at the same frame
    time_ns = N2::switch_time_ns(time_ns, N2::current_system_time_ns());
    update["valid_at_time_ns"] = time_ns;
    // to_seq underflows before the stream start
    const int64_t seq = time_ns < _tel.to_time_ns(0) ? 0 : _tel.to_seq(time_ns);
    INFO("Recording the DTV mask {:s} from time {:d} ns, seq {:d}", enabled ? "on" : "off", time_ns,
         seq);
    _next_dtv_mask_enabled = enabled;
    _next_dtv_mask_valid_at_seq = seq;
    return true;
}

void N2Accumulate::init_proj(const uint8_t* basis, const std::vector<int>& coarse_freq) {
    int32_t head[7];
    std::memcpy(head, basis + 8, sizeof(head));
    int32_t n_pairs = 0;
    if (head[0] == 2 && head[1] >= 1 && head[1] <= _num_elements)
        std::memcpy(&n_pairs, basis + 64 + 4 * (size_t)head[1], sizeof(n_pairs));
    const int32_t model_bytes = head[0] == 2 ? 4 * head[1] + 8 * n_pairs : 0;
    if ((head[0] != 1 && head[0] != 2) || head[6] != 0x53414250 || head[1] < 1
        || head[1] > _num_elements || head[2] != _n_integrations_per_n2k_frame || head[3] < 0
        || head[4] < 0 || n_pairs < 0 || n_pairs > head[1]
        || head[5] != 16 + 8 * head[4] * head[1] + model_bytes)
        FATAL_ERROR("N2Accumulate: {:s} is not a version 1 or 2 basis record for {:d} "
                    "sub-integrations per frame",
                    in_proj_basis_buf->buffer_name, _n_integrations_per_n2k_frame);
    _proj_version = head[0];
    _proj_n = head[1];
    _proj_slots = head[3];
    _proj_n_pairs = n_pairs;
    _proj_k_slot = head[4];
    _proj_head_bytes =
        64 + 4 * (size_t)_proj_n + (_proj_version == 2 ? 4 + 8 * (size_t)n_pairs : 0);
    _proj_slot_bytes = (size_t)head[5];
    _proj_pairs.resize(2 * (size_t)n_pairs);
    if (n_pairs > 0)
        std::memcpy(_proj_pairs.data(), basis + 68 + 4 * (size_t)_proj_n, 8 * (size_t)n_pairs);
    for (const int32_t a : _proj_pairs)
        if (a < 0 || a >= _proj_n)
            FATAL_ERROR("N2Accumulate: a noise model pair names station {:d} of {:d}", a, _proj_n);
    if ((size_t)in_proj_basis_buf->frame_size
        < _proj_head_bytes + (size_t)_n_integrations_per_n2k_frame * _proj_slots * _proj_slot_bytes)
        FATAL_ERROR("N2Accumulate: {:s}'s frames are smaller than its header says",
                    in_proj_basis_buf->buffer_name);
    const size_t out_bytes = _proj_head_bytes + (size_t)_proj_slots * proj_mean_slot_bytes();
    if ((size_t)out_proj_mean_buf->frame_size < out_bytes)
        FATAL_ERROR("N2Accumulate: {:s} frames hold {:d} bytes; {:d} slots of {:d} stations need "
                    "{:d}",
                    out_proj_mean_buf->buffer_name, (int)out_proj_mean_buf->frame_size, _proj_slots,
                    _proj_n, (int)out_bytes);

    _proj_stations.resize(_proj_n);
    std::memcpy(_proj_stations.data(), basis + 64, 4 * (size_t)_proj_n);
    for (int a = 0; a < _proj_n; ++a)
        if (_proj_stations[a] < 0 || _proj_stations[a] >= _num_elements)
            FATAL_ERROR("N2Accumulate: basis station {:d} is outside [0, {:d})", _proj_stations[a],
                        _num_elements);
    _proj_out.resize(_proj_n);
    for (int a = 0; a < _proj_n; ++a)
        _proj_out[a] = a;
    std::sort(_proj_out.begin(), _proj_out.end(), [this](int a, int b) {
        return _reorder.at(_proj_stations[a]) < _reorder.at(_proj_stations[b]);
    });

    _proj_slot.assign(_num_freq_per_n2k_frame, -1);
    _proj_freq_id.resize(_proj_slots);
    for (int s = 0; s < _proj_slots; ++s) {
        std::memcpy(&_proj_freq_id[s], basis + _proj_head_bytes + s * _proj_slot_bytes,
                    sizeof(int32_t));
        const auto it = std::find(coarse_freq.begin(), coarse_freq.end(), _proj_freq_id[s]);
        if (it == coarse_freq.end())
            FATAL_ERROR("N2Accumulate: basis slot {:d} is for freq_id {:d}, not in this stream", s,
                        _proj_freq_id[s]);
        _proj_slot[it - coarse_freq.begin()] = s;
    }
    _proj_acc.assign((size_t)_proj_slots * 2 * _proj_n * _proj_n, 0.0);
    _proj_tmp.assign((size_t)_proj_slots * 2 * _proj_n, 0.0);
    _proj_n_valid.assign(_proj_slots, 0);
    _proj_frames.assign(_proj_slots, 0);
    _proj_d.assign((size_t)_proj_slots * _proj_n, 0.0);
    _proj_s.assign((size_t)_proj_slots * 2 * _proj_n_pairs, 0.0);
    _proj_model_frames.assign(_proj_slots, 0);
    INFO("N2Accumulate: the mean projector of {:d} channels over {:d} stations into {:s}",
         _proj_slots, _proj_n, out_proj_mean_buf->buffer_name);
}

void N2Accumulate::accum_proj(int slot, const uint8_t* basis_t, int32_t count,
                              const std::vector<std::complex<float>>& phase) {
    const uint8_t* p = basis_t + (size_t)slot * _proj_slot_bytes;
    int32_t k, flags;
    std::memcpy(&k, p + 4, sizeof(k));
    std::memcpy(&flags, p + 8, sizeof(flags));
    const int n = _proj_n;
    // The noise model is in each frame's own units (a sum over its samples) and was added back
    // whatever the frame's k or count, so the visibilities hold sum_s N_s / sum_s n_s: it is
    // summed unweighted, over every frame that carried it.
    if (_proj_version == 2 && (flags & 1)) {
        const float* d = (const float*)(p + 16 + 8 * (size_t)_proj_k_slot * n);
        const std::complex<float>* sp = (const std::complex<float>*)(d + n);
        double* ad = _proj_d.data() + (size_t)slot * n;
        double* as = _proj_s.data() + (size_t)slot * 2 * _proj_n_pairs;
        for (int a = 0; a < n; ++a)
            ad[a] += (double)d[a];
        for (int q = 0; q < _proj_n_pairs; ++q) {
            std::complex<float> v = sp[q];
            if (_do_fringestop && !_debug_accum_mode)
                v *= phase[_proj_stations[_proj_pairs[2 * q]]]
                     * std::conj(phase[_proj_stations[_proj_pairs[2 * q + 1]]]);
            as[q] += (double)v.real();
            as[_proj_n_pairs + q] += (double)v.imag();
        }
        ++_proj_model_frames[slot];
    }
    if (k <= 0 || count <= 0)
        return;
    const std::complex<float>* q = (const std::complex<float>*)(p + 16);
    double* cr = _proj_acc.data() + (size_t)slot * 2 * n * n;
    double* ci = cr + (size_t)n * n;
    double* xr = _proj_tmp.data() + (size_t)slot * 2 * n;
    double* xi = xr + n;
    for (int j = 0; j < k; ++j) {
        for (int a = 0; a < n; ++a) {
            std::complex<float> v = q[(size_t)j * n + a];
            if (_do_fringestop && !_debug_accum_mode)
                v *= phase[_proj_stations[a]];
            xr[a] = v.real();
            xi[a] = v.imag();
        }
        // C[a][b] += count q_a conj(q_b), a <= b
        for (int a = 0; a < n; ++a) {
            const double wr = count * xr[a], wi = count * xi[a];
            double* rr = cr + (size_t)a * n;
            double* ri = ci + (size_t)a * n;
            for (int b = a; b < n; ++b) {
                rr[b] += wr * xr[b] + wi * xi[b];
                ri[b] += wi * xr[b] - wr * xi[b];
            }
        }
    }
}

void N2Accumulate::output_proj_mean(kotekan::prometheus::Counter& dropped) {
    const int n = _proj_n;
    if (out_proj_mean_buf->is_frame_empty(_proj_mean_frame_id)) {
        uint8_t* out = out_proj_mean_buf->wait_for_empty_frame(unique_name, _proj_mean_frame_id);
        if (out == nullptr)
            return;
        const int64_t ticks = _vis_samples_in_out_frame * _n_fpga_samples_per_n2k_correlation;
        const timespec ts = _tel.to_time(_accum_fpga_start_tick);
        const double t_start = ts.tv_sec + 1e-9 * ts.tv_nsec;
        // Version 3: the noise model as the visibilities hold it (version 2 weighted it by count).
        const int32_t head[5] = {_proj_version == 2 ? 3 : 1, n, _proj_slots, _do_fringestop ? 1 : 0,
                                 0x4e41454d};
        std::memset(out, 0, 64);
        std::memcpy(out, &_accum_fpga_start_tick, 8);
        std::memcpy(out + 8, &ticks, 8);
        std::memcpy(out + 16, &t_start, 8);
        std::memcpy(out + 24, head, sizeof(head));
        std::vector<int> pos_out(n); // basis station position -> output position
        for (int p = 0; p < n; ++p) {
            const int32_t st = _reorder.at(_proj_stations[_proj_out[p]]);
            std::memcpy(out + 64 + 4 * (size_t)p, &st, 4);
            pos_out[_proj_out[p]] = p;
        }
        if (_proj_version == 2) {
            std::memcpy(out + 64 + 4 * (size_t)n, &_proj_n_pairs, 4);
            for (int q = 0; q < _proj_n_pairs; ++q) {
                const int32_t a = pos_out[_proj_pairs[2 * q]], b = pos_out[_proj_pairs[2 * q + 1]];
                const int32_t pr[2] = {std::min(a, b), std::max(a, b)};
                std::memcpy(out + 68 + 4 * (size_t)n + 8 * (size_t)q, pr, 8);
            }
        }
        uint8_t* slot = out + _proj_head_bytes;
        for (int s = 0; s < _proj_slots; ++s, slot += proj_mean_slot_bytes()) {
            const int32_t sh[2] = {_proj_freq_id[s], _proj_frames[s]};
            std::memcpy(slot, sh, sizeof(sh));
            std::memcpy(slot + 8, &_proj_n_valid[s], 8);
            const double* cr = _proj_acc.data() + (size_t)s * 2 * n * n;
            const double* ci = cr + (size_t)n * n;
            const double norm = _proj_n_valid[s] > 0 ? 1.0 / _proj_n_valid[s] : 0.0;
            std::complex<float>* tri = (std::complex<float>*)(slot + 16);
            // The upper triangle in the output order; the sums hold the input order's.
            for (int p = 0; p < n; ++p)
                for (int r = p; r < n; ++r) {
                    const int a = _proj_out[p], b = _proj_out[r];
                    const size_t i = a <= b ? (size_t)a * n + b : (size_t)b * n + a;
                    const double im = a <= b ? ci[i] : -ci[i];
                    *tri++ = std::complex<float>(norm * cr[i], norm * im);
                }
            if (_proj_version == 2) {
                const double* ad = _proj_d.data() + (size_t)s * n;
                const double* as = _proj_s.data() + (size_t)s * 2 * _proj_n_pairs;
                float* d = (float*)tri;
                for (int p = 0; p < n; ++p)
                    d[p] = (float)(norm * ad[_proj_out[p]]);
                std::complex<float>* sp = (std::complex<float>*)(d + n);
                for (int q = 0; q < _proj_n_pairs; ++q) {
                    // N at (a, b) in the output's order; the conjugate if that swaps the pair.
                    const bool swap = pos_out[_proj_pairs[2 * q]] > pos_out[_proj_pairs[2 * q + 1]];
                    const double im = norm * as[_proj_n_pairs + q];
                    sp[q] = std::complex<float>(norm * as[q], swap ? -im : im);
                }
                const int32_t tail[2] = {_proj_model_frames[s], 0};
                std::memcpy(sp + _proj_n_pairs, tail, sizeof(tail));
            }
        }
        out_proj_mean_buf->mark_frame_full(unique_name, _proj_mean_frame_id);
        _proj_mean_frame_id = (_proj_mean_frame_id + 1) % out_proj_mean_buf->num_frames;
    } else
        dropped.inc();
    std::fill(_proj_acc.begin(), _proj_acc.end(), 0.0);
    std::fill(_proj_n_valid.begin(), _proj_n_valid.end(), 0);
    std::fill(_proj_frames.begin(), _proj_frames.end(), 0);
    std::fill(_proj_d.begin(), _proj_d.end(), 0.0);
    std::fill(_proj_s.begin(), _proj_s.end(), 0.0);
    std::fill(_proj_model_frames.begin(), _proj_model_frames.end(), 0);
}

void N2Accumulate::fold_bad_feed_mask_into_accum(const uint8_t* bad_feed_mask) {
    for (int64_t el = 0; el < _num_elements; ++el)
        if (!bad_feed_mask[el])
            _accum_bad_feed_mask[el] = 0;
}

int64_t N2Accumulate::calculate_ERA_bin_idx_from_time(const timespec& t_inst) {

    EOP eop = _tel.get_EOP_at_time(t_inst);
    int64_t t_ut1 = get_UT1_from_time(t_inst, eop.delta_UT1_inst);
    int64_t nrot;
    double ERA_deg = get_ERA_from_UT1(t_ut1, &nrot); // ERA is always in [0.0, 360.0)

    // Calculate which bin this index is in
    int64_t ERA_idx = static_cast<int64_t>(floor((ERA_deg / 360.0) * _num_bins_per_rotation));

    return _num_bins_per_rotation * nrot + ERA_idx;
}

bool N2Accumulate::receive_fringestop_enabled(nlohmann::json& json) {
    bool enabled;
    int64_t time_ns;
    try {
        enabled = json.at("enabled").get<bool>();
        time_ns = json.at("valid_at_time_ns").get<int64_t>();
    } catch (std::exception& e) {
        WARN("N2Accumulate failed to read update to {:s}: {:s}", _fringestop_config_path, e.what());
        return false;
    }
    if (enabled && !_tel.phase_center_is_set()) {
        ERROR("Cannot enable fringestopping: the telescope phase center (dish_coelev_deg) is not "
              "set; stopping kotekan.");
        return false;
    }
    // Times before the telescope's time zero would underflow to_seq. A past time applies at
    // the next bin start; refusing it would leave the live config out of step with the stage.
    // 0 means from startup.
    if (time_ns != 0 && time_ns < _tel.to_time_ns(0))
        ERROR("Fringestop update valid_at_time_ns {:d} is before the telescope's time zero; "
              "applying it at the next bin start",
              time_ns);
    int64_t seq = time_ns < _tel.to_time_ns(0) ? 0 : int64_t(_tel.to_seq(time_ns));
    INFO("{:s} fringestopping from the first bin starting at or after t_inst {:d} ns (seq {:d})",
         enabled ? "Enabling" : "Disabling", time_ns, seq);
    std::lock_guard<std::mutex> lock(_fringestop_mutex);
    _next_do_fringestop = enabled;
    _next_fringestop_valid_at_seq = seq;
    return true;
}

void N2Accumulate::update_fringestop(int64_t bin_start_seq) {
    std::lock_guard<std::mutex> lock(_fringestop_mutex);
    if (bin_start_seq >= _next_fringestop_valid_at_seq) {
        _do_fringestop = _next_do_fringestop;
        _next_fringestop_valid_at_seq = std::numeric_limits<int64_t>::max();
    }
}

void N2Accumulate::set_frequencies(const chordMetadata& metadata) {
    const std::vector<int> coarse_freq = metadata.get_coarse_freq();
    // Coarse channels have index 0
    const std::vector<int> upchan_index = metadata.has_freq_upchan_index()
                                              ? metadata.get_freq_upchan_index()
                                              : std::vector<int>(coarse_freq.size(), 0);
    const int U = _upchannelization_factor;
    // The fine channels count up in sky frequency in odd Nyquist zones and down in even ones
    const double sign = _tel.nyquist_zone() % 2 ? 1 : -1;
    _freq_MHz.resize(_num_freq_per_n2k_frame);
    _freq_upchan_index.resize(_num_freq_per_n2k_frame);
    _freq_labels.resize(_num_freq_per_n2k_frame);
    for (int64_t f = 0; f < _num_freq_per_n2k_frame; ++f) {
        const freq_id_t freq_id = static_cast<freq_id_t>(coarse_freq.at(f));
        const int u = upchan_index.at(f);
        if (u < 0 || u >= U)
            FATAL_ERROR("N2Accumulate: fine channel index {:d} of frequency {:d} is outside "
                        "[0, {:d})",
                        u, f, U);
        // Fine channel `u` of `U` is centred at an offset of (u + 1/2) / U - 1/2 coarse channels
        _freq_MHz.at(f) =
            _tel.to_freq_MHz(freq_id) + sign * _tel.freq_width_MHz(freq_id) * ((u + 0.5) / U - 0.5);
        _freq_upchan_index.at(f) = u;
        _freq_labels.at(f) =
            U == 1 ? std::to_string(freq_id) : fmt::format(fmt("{:d}_{:d}"), freq_id, u);
    }
}

int64_t N2Accumulate::get_accum_abs_bin_idx(uint64_t seq) {

    if (_bin_in_ERA) {

        // number of ticks in an even/odd pair of samples
        uint64_t ticks_per_sample_pair = 2 * _n_fpga_samples_per_n2k_correlation;

        // the tick number for the start of the current even/odd pair
        uint64_t seq_start = (seq / ticks_per_sample_pair) * ticks_per_sample_pair;

        // sequence number for the center of the pair (the beginning of the odd sample)
        uint64_t seq_cen = seq_start + _n_fpga_samples_per_n2k_correlation;

        // Get the instrument time at the center of the pair
        timespec t_inst = _tel.to_time(seq_cen);

        // Return the bin idx;
        return calculate_ERA_bin_idx_from_time(t_inst);

    } else {
        int64_t fpga_ticks_per_accum =
            _num_subintegrations_per_bin * _n_fpga_samples_per_n2k_correlation;
        int64_t idx = seq / fpga_ticks_per_accum;

        return idx;
    }
}

EOP N2Accumulate::get_accum_bin_EOP(int64_t accum_bin_idx) {
    if (_bin_in_ERA) {
        // extract the rotation number and ERA bin from the index
        int64_t nrot = accum_bin_idx / _num_bins_per_rotation;
        int64_t ERA_idx = accum_bin_idx % _num_bins_per_rotation;

        // ERA of bin center
        double ERA_cen = (360.0 * (ERA_idx + 0.5)) / _num_bins_per_rotation;

        // UT1 time at bin center
        int64_t t_ut1 = get_UT1_from_ERA(nrot, ERA_cen);

        // return the EOP
        return _tel.get_EOP_at_UT1(t_ut1);
    } else {

        // extract the sequence number of the start of the bin
        int64_t fpga_ticks_per_accum =
            _num_subintegrations_per_bin * _n_fpga_samples_per_n2k_correlation;
        uint64_t seq_start = static_cast<uint64_t>(accum_bin_idx) * fpga_ticks_per_accum;

        // sequence number at center of bin, we know fpga_ticks_per_accum is even
        uint64_t seq_cen = seq_start + fpga_ticks_per_accum / 2;

        // instrument time at bin center
        timespec ts_cen = _tel.to_time(seq_cen);

        // Return the EOP
        return _tel.get_EOP_at_time(ts_cen);
    }
}

bool N2Accumulate::is_seq_start_of_bin(uint64_t seq, int64_t bin_idx) {
    if (_bin_in_ERA) {

        // Only way to check this is to check the bin idx of the last frame.
        // Since seq >= 0, we have to be a little tricky since we might be looking
        // before frame 0.

        // number of ticks in an even/odd pair of samples
        uint64_t ticks_per_sample_pair = 2 * _n_fpga_samples_per_n2k_correlation;
        // the tick number for the start of the current even/odd pair

        if (seq % ticks_per_sample_pair != 0)
            return false;

        // Get the instrument time of the center of the last sample pair.
        int64_t t_start_ns = _tel.to_time_ns(seq);
        int64_t t_cen_ns = _tel.to_time_ns(seq + ticks_per_sample_pair / 2);
        int64_t t_last_cen_ns = t_start_ns - (t_cen_ns - t_start_ns);
        timespec t_last_cen = nanosec_i64_to_timespec(t_last_cen_ns);

        int64_t last_bin_idx = calculate_ERA_bin_idx_from_time(t_last_cen);

        return last_bin_idx != bin_idx;

    } else {
        int64_t fpga_ticks_per_accum =
            _num_subintegrations_per_bin * _n_fpga_samples_per_n2k_correlation;

        return (seq % fpga_ticks_per_accum == 0);
    }
}

void N2Accumulate::accum_corr_and_var(int32_t* vis_f, float* var_f, const int32_t* corr_t0_f,
                                      const int32_t* corr_t1_f, double freq_MHz, EOP& target_eop,
                                      EOP& eop_t0, EOP& eop_t1, int32_t count_t0, int32_t count_t1,
                                      std::vector<std::complex<float>>& fringe_phase_t0,
                                      std::vector<std::complex<float>>& fringe_phase_t1) {

    if (_debug_accum_mode) {
        for (int64_t d = 0; d < 2 * _n2k_correlation_num_products; d++) {
            vis_f[d] += corr_t0_f[d] + corr_t1_f[d];
        }
        for (int64_t d = 0; d < _n2k_correlation_num_products; d++) {
            float dr = corr_t1_f[2 * d + 0] - corr_t0_f[2 * d + 0];
            float di = corr_t1_f[2 * d + 1] - corr_t0_f[2 * d + 1];
            var_f[d] += dr * dr + di * di;
        }

        return;
    } // if debug_accum_mode

    uint64_t corr_stride_b = 2 * _n2k_correlation_blocksize * _n2k_correlation_blocksize;

    // 1/N for even (idx ~ 0) sample
    float inv_n_t0 = (count_t0 <= 0) ? 0.0f : 1.0f / count_t0;
    // 1/N for odd  (idx ~ 1) sample
    float inv_n_t1 = (count_t1 <= 0) ? 0.0f : 1.0f / count_t1;
    // var(corr_e/Ne / corr_o/No) ~ 1/Ne + 1/No
    // 1/var ~ 1/(1/Ne + 1/No) = Ne No / (Ne + No)
    float inv_dvis_var = 0.0f;
    if (count_t0 > 0 && count_t1 > 0) {
        inv_dvis_var = static_cast<float>(count_t0 * count_t1) / (count_t0 + count_t1);
    }

    if (_do_fringestop) {
        // Physical frequency for this f
        // Compute the fringestopping phases for this frequency
        _tel.fill_fringestop_phases_1d(freq_MHz, eop_t1, target_eop, _feed_positions_m,
                                       _fringestop_mask, fringe_phase_t1);
        _tel.fill_fringestop_phases_1d(freq_MHz, eop_t0, target_eop, _feed_positions_m,
                                       _fringestop_mask, fringe_phase_t0);
        for (int64_t e = 0; e < _num_elements; e++) {
            if (fringe_phase_t1[e] == _sentinel_phase)
                FATAL_ERROR("fringe_phase_t1[%d] was never_set", e);
            if (fringe_phase_t0[e] == _sentinel_phase)
                FATAL_ERROR("fringe_phase_t0[%d] was never_set", e);
        }
    }

    uint64_t block_idx = 0;
    for (int64_t ihi = 0; ihi < _n2k_correlation_lin_blocks; ihi++) {
        for (int64_t jhi = 0; jhi <= ihi; jhi++) {
            // Element indices for the start of this block. Offsets into the fringe_phase vectors.
            uint64_t i0 = _n2k_correlation_blocksize * ihi;
            uint64_t j0 = _n2k_correlation_blocksize * jhi;

            // Offsets into the corr and var arrays
            uint64_t offset_b = block_idx * corr_stride_b;
            uint64_t var_offset_b = block_idx * corr_stride_b / 2;

            const int32_t* corr_t0_fb = corr_t0_f + offset_b;
            const int32_t* corr_t1_fb = corr_t1_f + offset_b;
            int32_t* vis_fb = vis_f + offset_b;
            float* var_fb = var_f + var_offset_b;

            const std::complex<float>* phase_i = fringe_phase_t1.data() + i0;
            const std::complex<float>* phase_j = fringe_phase_t1.data() + j0;
            const std::complex<float>* phase_even_i = fringe_phase_t0.data() + i0;
            const std::complex<float>* phase_even_j = fringe_phase_t0.data() + j0;

            const auto loop_over_block = [&](const auto calc_var_fb) {
                for (int64_t ilo = 0; ilo < _n2k_correlation_blocksize; ilo++) {
                    for (int64_t jlo = 0; jlo < _n2k_correlation_blocksize; jlo++) {

                        uint64_t idx = 2 * (ilo * _n2k_correlation_blocksize + jlo);
                        uint64_t w_idx = ilo * _n2k_correlation_blocksize + jlo;

                        std::complex<float> vis_even{static_cast<float>(corr_t0_fb[idx + 0]),
                                                     static_cast<float>(corr_t0_fb[idx + 1])};
                        std::complex<float> vis_odd{static_cast<float>(corr_t1_fb[idx + 0]),
                                                    static_cast<float>(corr_t1_fb[idx + 1])};

                        if (_do_fringestop) {
                            // To apply phases:
                            //  Fringestop(V_ij) = V_ij * exp{i*(phi_i - phi_j)}
                            //                   = V_ij * Phase_i *
                            //                   conj(Phase_j)
                            std::complex<float> phase_odd = phase_i[ilo] * std::conj(phase_j[jlo]);
                            std::complex<float> phase_even =
                                phase_even_i[ilo] * std::conj(phase_even_j[jlo]);

                            vis_odd *= phase_odd;
                            vis_even *= phase_even;
                        }

                        vis_fb[idx + 0] += vis_even.real() + vis_odd.real();
                        vis_fb[idx + 1] += vis_even.imag() + vis_odd.imag();

                        var_fb[w_idx] += calc_var_fb(vis_even, vis_odd);
                    } // jlo
                } // ilo
            };

            if (_variance_mode == N2VarianceMode::CHIMEv1) {
                loop_over_block([&](std::complex<float> vis_even, std::complex<float> vis_odd) {
                    std::complex<float> dvis = vis_odd - vis_even;
                    return dvis.real() * dvis.real() + dvis.imag() * dvis.imag();
                });
            } else if (_variance_mode == N2VarianceMode::EvenOddPosDef) {
                loop_over_block([&](std::complex<float> vis_even, std::complex<float> vis_odd) {
                    std::complex<float> dvis = inv_n_t1 * vis_odd - inv_n_t0 * vis_even;
                    return inv_dvis_var * (dvis.real() * dvis.real() + dvis.imag() * dvis.imag());
                });
            } // variance_mode

            block_idx++;
        } // jhi
    } // ihi
}

bool N2Accumulate::output_and_reset(frameID& in_frame_id, frameID& in_rfiframemask_frame_id,
                                    frameID& out_frame_id) {
#ifdef WITH_OMP
    [[maybe_unused]] double prof_out_start_time = omp_get_wtime();
#endif
    // Different frame for each frequency
    // But, mostly same metadata
    std::shared_ptr<chordMetadata> chord_frame_metadata = get_chord_metadata(in_buf, in_frame_id);

    int64_t ticks_in_accum = _vis_samples_in_out_frame * _n_fpga_samples_per_n2k_correlation;

    EOP eop_time_center =
        _tel.get_EOP_at_time(_tel.to_time(_accum_fpga_start_tick + ticks_in_accum / 2));
    EOP eop_target = get_accum_bin_EOP(_accum_bin_idx);

    double ERA_deg_start = -1.0;
    double ERA_deg_end = -1.0;
    double ERAL_deg_start = -1.0;
    double ERAL_deg_end = -1.0;

    if (_bin_in_ERA) {
        double era = eop_target.ERA_deg;
        int32_t era_idx = static_cast<int32_t>(floor((era / 360.0) * _num_bins_per_rotation));
        int64_t nrot = 0; // TODO: Make less awkward, put nrot into EOP.
        get_ERA_from_UT1(eop_target.t_ut1_ns, &nrot);
        ERA_deg_start = (era_idx * 360.0) / _num_bins_per_rotation;
        ERA_deg_end = ((era_idx + 1) * 360.0) / _num_bins_per_rotation;
        int64_t ut1_start = get_UT1_from_ERA(nrot, ERA_deg_start);
        int64_t ut1_end = get_UT1_from_ERA(nrot, ERA_deg_end);
        EOP eop_bin_start = _tel.get_EOP_at_UT1(ut1_start);
        EOP eop_bin_end = _tel.get_EOP_at_UT1(ut1_end);
        ERAL_deg_start = _tel.get_ERAL_deg(eop_bin_start);
        ERAL_deg_end = _tel.get_ERAL_deg(eop_bin_end);
    } else {
        // If not ERA, binning is simply the beginning of the first frame to end of the last.
        EOP eop_start = _tel.get_EOP_at_time(_tel.to_time(_accum_fpga_start_tick));
        EOP eop_end = _tel.get_EOP_at_time(_tel.to_time(_accum_fpga_start_tick + ticks_in_accum));

        ERA_deg_start = eop_start.ERA_deg;
        ERA_deg_end = eop_end.ERA_deg;
        ERAL_deg_start = _tel.get_ERAL_deg(eop_start);
        ERAL_deg_end = _tel.get_ERAL_deg(eop_end);
    }

    int64_t accum_start_time_ns = _tel.to_time_ns(_accum_fpga_start_tick);

    // Grab RFI excision metadata to paste into N2 metadata. Without a frame mask input there is
    // no second-stage excision.
    bool rfi_frame_excision_enabled = false;
    std::vector<std::array<float, 2>> thresholds_pack;
    if (in_rfiframemask_buf != nullptr) {
        const std::shared_ptr<chordMetadata> rfiframemask_metadata =
            get_chord_metadata(in_rfiframemask_buf, in_rfiframemask_frame_id);

        if (!rfiframemask_metadata->has_rfi_frame_excision_enabled())
            FATAL_ERROR(
                "RFIFrameMask buffer {:s}[{:d}] does not have rfi_frame_excision_enabled metadata.",
                in_rfiframemask_buf->buffer_name, in_rfiframemask_frame_id);

        rfi_frame_excision_enabled = rfiframemask_metadata->get_rfi_frame_excision_enabled();

        if (!rfiframemask_metadata->has_rfi_frame_excision_thresholds())
            FATAL_ERROR("RFIFrameMask buffer {:s}[{:d}] does not have "
                        "rfi_frame_excision_thresholds metadata.",
                        in_rfiframemask_buf->buffer_name, in_rfiframemask_frame_id);

        thresholds_pack = rfiframemask_metadata->get_rfi_frame_excision_thresholds();
        if (thresholds_pack.size() > MAX_NUM_RFI_THRESHOLDS) {
            FATAL_ERROR("RFIFrameMask buffer {:s}[{:d}] has too large rfi thresholds buffer {:d}, "
                        "expected <= {:d}",
                        in_rfiframemask_buf->buffer_name, in_rfiframemask_frame_id,
                        thresholds_pack.size(), MAX_NUM_RFI_THRESHOLDS);
        }
    }

    size_t num_thresholds = thresholds_pack.size();
    std::array<float, MAX_NUM_RFI_THRESHOLDS> rfi_threshold = {0.0f};
    std::array<float, MAX_NUM_RFI_THRESHOLDS> rfi_fraction = {0.0f};
    for (size_t k = 0; k < num_thresholds; k++) {
        rfi_threshold[k] = thresholds_pack[k][0];
        rfi_fraction[k] = thresholds_pack[k][1];
    }

    // strides into the N2K shaped accumulation array
    int64_t stride_ilo = _n2k_correlation_blocksize;
    int64_t stride_block = stride_ilo * _n2k_correlation_blocksize;
    int64_t stride_f = stride_block * _n2k_correlation_num_blocks;

    std::vector<std::shared_ptr<N2Metadata>> metas(_num_freq_per_n2k_frame);

    if (!_bin_in_ERA)
        assert(_vis_samples_in_out_frame == _num_subintegrations_per_bin);

    const auto& coarse_freq = chord_frame_metadata->get_coarse_freq();
    const dset_id_t dataset_id = chord_frame_metadata->has_dataset_id()
                                     ? chord_frame_metadata->get_dataset_id()
                                     : dset_id_t::null;

    [[maybe_unused]] double prof_out_setup_time = 0;
    [[maybe_unused]] double prof_out_work_time = 0;
    [[maybe_unused]] double prof_out_free_time = 0;

#ifdef WITH_OMP
    [[maybe_unused]] double prof_out_t0 = omp_get_wtime();
#endif

    // Wait for a block of frames to be available.  Grab them and get them metadata.
    for (int64_t f = 0; f < _num_freq_per_n2k_frame; ++f) {
        if (out_buf->wait_for_empty_frame(unique_name, out_frame_id + f) == nullptr) {
            return false;
        }
        out_buf->allocate_new_metadata_object(out_frame_id + f);
        metas.at(f) = get_N2_metadata(out_buf, out_frame_id + f);
        DEBUG("Creating N2FrameView for freq f[{:d}] = {:d}", f, coarse_freq.at(f));
    }

#ifdef WITH_OMP
    [[maybe_unused]] double prof_out_t1 = omp_get_wtime();
#endif

    // Write the accumulated data to the output frames, and set their metadata.
    // We can do this in parallel!
#ifdef WITH_OMP
#pragma omp parallel for num_threads(_num_workers)
#endif
    for (int64_t f = 0; f < _num_freq_per_n2k_frame; ++f) {

        const std::shared_ptr<N2Metadata>& meta = metas.at(f);

        meta->freq_id = coarse_freq.at(f);
        meta->freq_MHz = _freq_MHz.at(f);
        meta->freq_upchan_factor = _upchannelization_factor;
        meta->freq_upchan_index = _freq_upchan_index.at(f);

        meta->abs_time_idx = _accum_bin_idx;

        meta->time_center_eop = eop_time_center;
        meta->bin_eop = eop_target;

        meta->bin_start_ERA_deg = ERA_deg_start;
        meta->bin_end_ERA_deg = ERA_deg_end;
        meta->bin_start_ERAL_deg = ERAL_deg_start;
        meta->bin_end_ERAL_deg = ERAL_deg_end;

        meta->fpga_start_tick = _accum_fpga_start_tick;
        meta->frame_start_time_ns = accum_start_time_ns;
        meta->frame_length_fpga_ticks = ticks_in_accum;
        // The sample counts are in input time samples, of U FPGA ticks each
        const int64_t U = _upchannelization_factor;
        meta->n_valid_fpga_ticks = U * _n_valid_fpga_samples_in_vis.at(f);
        meta->n_rfi_fpga_ticks = U * _n_rfi_samples_in_vis.at(f);
        meta->n_rfi_only_fpga_ticks =
            ticks_in_accum - U * (_n_valid_fpga_samples_in_vis.at(f) + _n_pl_samples_in_vis.at(f));
        meta->n_pl_fpga_ticks = U * _n_pl_samples_in_vis.at(f);
        meta->n_rfi_first_stage_enabled_fpga_ticks = _n_rfi_first_stage_enabled_ticks;
        meta->n_dtv_mask_enabled_fpga_ticks = _n_dtv_mask_enabled_ticks;
        meta->n_usable_variance_pairs = _n_usable_variance_pairs.at(f);

        meta->rfi_frame_excision_enabled = rfi_frame_excision_enabled;
        meta->fringestop_enabled = _do_fringestop;
        meta->rfi_frame_excision_num = num_thresholds;
        meta->rfi_frame_excision_threshold = rfi_threshold;
        meta->rfi_frame_excision_fraction = rfi_fraction;

        if (dataset_id != dset_id_t::null) {
            meta->dataset_id = dataset_id;
        }
        N2FrameView out_vis(out_buf, out_frame_id + f);

        // Update some prometheus metrics here, since metadata is already available
        const std::string& fid = _freq_labels.at(f);
        n_valid_gauge.labels({fid}).set(static_cast<float>(meta->n_valid_fpga_ticks)
                                        / ticks_in_accum);
        n_pl_gauge.labels({fid}).set(static_cast<float>(meta->n_pl_fpga_ticks) / ticks_in_accum);
        n_rfi_gauge.labels({fid}).set(static_cast<float>(meta->n_rfi_fpga_ticks) / ticks_in_accum);
        n_rfi_only_gauge.labels({fid}).set(static_cast<float>(meta->n_rfi_only_fpga_ticks)
                                           / ticks_in_accum);

        // Sample numbers for normalizing variaces/weights
        int64_t ns = _n_valid_fpga_samples_in_vis.at(f); // ns = "number of samples"
        float ins = (ns != 0) ? (1.0f / ((float)ns)) : 0.0f;

        // Copy data into buffer.
        // This requires changing from the GPU's blocked format to the triangular format
        // N2Buffer expects.

        // iterate over the N2K format (blocked lower triangular)
        int64_t block_idx = 0;
        for (int64_t ihi = 0; ihi < _n2k_correlation_lin_blocks; ihi++) {
            // Lower triangular blocks
            for (int64_t jhi = 0; jhi <= ihi; jhi++) {

                const auto loop_over_block = [&](const auto calc_out_vis_weight) {
                    for (int64_t ilo = 0; ilo < _n2k_correlation_blocksize; ilo++) {
                        for (int64_t jlo = 0; jlo < _n2k_correlation_blocksize; jlo++) {
                            // 2D indices into the N2K matrix.
                            const int64_t i_in = ilo + _n2k_correlation_blocksize * ihi;
                            const int64_t j_in = jlo + _n2k_correlation_blocksize * jhi;

                            // Only proceed if we're in the *true* lower-triangular section of the
                            // matrix
                            if (j_in > i_in)
                                continue;

                            bool swapped = false;
                            int64_t i_out = _reorder.at(i_in);
                            int64_t j_out = _reorder.at(j_in);
                            if (j_out > i_out) { // re-ordering may (will) change relative ordering
                                swapped = true;
                                std::swap(i_out, j_out);
                            }

                            // index into the intermediate N2K-shaped array
                            int64_t idx =
                                jlo + ilo * stride_ilo + block_idx * stride_block + f * stride_f;

                            // Get the index into the n2 view.  N2 is an *upper* triangular
                            // unblocked form, so we use the global matrix indices to the
                            // lower-triangular N2K form, and compute the triangular index with
                            // their transpose.
                            //
                            //  N2K:                    N2:
                            //       j                        j
                            //       0  1  2  3               0  1  2  3
                            //      -----------              -----------
                            // i  0| 0                  i  0| 0  1  2  3
                            //    1| 1  2                  1|    4  5  6
                            //    2| 3  4  5               2|       7  8
                            //    3| 6  7  8  9            3|          9
                            //
                            // vis_N2(i, j) = vis_n2k(j, i)*

                            int64_t n2_idx = N2::cmap(j_out, i_out, _num_elements);

                            // Populate the visibility matrix, remember the upper-tri element
                            // is the conjugate of the lower-tri element.
                            N2::cfloat v{(float)_vis[2 * idx], (float)_vis[2 * idx + 1]};
                            if (swapped)
                                v = std::conj(v);
                            out_vis.vis[n2_idx] = ins * std::conj(v);

                            out_vis.weight[n2_idx] = calc_out_vis_weight(idx, v);

                        } // jlo
                    } // ilo
                };

                if (_variance_mode == N2VarianceMode::CHIMEv1) {
                    loop_over_block([&](int64_t idx, N2::cfloat v) {
                        float weight = 0.0f;

                        float bias = std::norm(v) * _n_valid_sample_diff_sq_sum.at(f) * ins * ins;

                        float var = _var[idx] - bias;

                        if (ns > 0 && var != 0.0f)
                            weight = ns * (ns / var);

                        return weight;
                    });

                } else if (_variance_mode == N2VarianceMode::EvenOddPosDef) {
                    if (_vis_samples_in_out_frame % 2 != 0) {
                        FATAL_ERROR("EvenOdd variance estimator requires an even number of "
                                    "frames, got: {} for accumulation {} at seq {}",
                                    _vis_samples_in_out_frame, _accum_bin_idx,
                                    _accum_fpga_start_tick);
                    }
                    assert(_vis_samples_in_out_frame % 2 == 0);

                    // Normalize by pairs that contributed to the variance estimate.
                    int64_t num_var_samp = _n_usable_variance_pairs.at(f);
                    int64_t norm = ns * num_var_samp;

                    loop_over_block([&](int64_t idx, [[maybe_unused]] N2::cfloat v) {
                        float weight = 0.0f;

                        float var = _var[idx];

                        if (norm > 0 && var > 0.0f && std::isfinite(var))
                            weight = norm / var;

                        return std::isfinite(weight) ? weight : 0.0f;
                    });

                } else {
                    FATAL_ERROR("Cannot output weights for variance_mode: {}", _variance_mode);
                }

                block_idx++;
            } // jhi
        } // ihi

        out_vis.erms = -1;

        // Per-element flags, 1.0 == good, from the bad feed mask folded (AND) over the
        // bin. The mask arrives in the input order, the flags leave in the output order.
        // Without a mask input nothing here knows about bad feeds, so report every element
        // good, as every other producer of these flags does; zero would tell a consumer
        // honouring them that every element is bad.
        std::fill(out_vis.flags.begin(), out_vis.flags.end(), 1.0f);
        if (in_bad_feed_mask_buf != nullptr)
            for (int64_t el = 0; el < _num_elements; ++el)
                if (!_accum_bad_feed_mask[el])
                    out_vis.flags[_reorder.at(el)] = 0.0f;

        // The gains in force now, when wired; they are recorded, not applied.
        if (in_gains_buf != nullptr)
            for (int64_t el = 0; el < _num_elements; ++el)
                out_vis.gain[_gain_reorder.at(el)] = _gains[f * _num_elements + el];
        else
            std::fill(out_vis.gain.begin(), out_vis.gain.end(), N2::cfloat{-1.0f, 0.0f});

        // Fill with sentinel values to be filled by another stage.
        std::fill(out_vis.radiometer_chi2.begin(), out_vis.radiometer_chi2.end(), -1.0f);
        std::fill(out_vis.mask.begin(), out_vis.mask.end(), static_cast<uint8_t>(255u));
    } // f

#ifdef WITH_OMP
    [[maybe_unused]] double prof_out_t2 = omp_get_wtime();
#endif

    // All the frames in the block are full. Release them and increment out_frame_id;
    for (int64_t f = 0; f < _num_freq_per_n2k_frame; ++f) {
        out_buf->mark_frame_full(unique_name, out_frame_id++);
    } // f

#ifdef WITH_OMP
    [[maybe_unused]] double prof_out_t3 = omp_get_wtime();
    prof_out_setup_time += prof_out_t1 - prof_out_t0;
    prof_out_work_time += prof_out_t2 - prof_out_t1;
    prof_out_free_time += prof_out_t3 - prof_out_t2;
#endif

    DEBUG("Wrapping up accumulation buffer output copy.");

#ifdef WITH_OMP
    [[maybe_unused]] double prof_out_fill_time = omp_get_wtime();
#endif

    // _vis and _var are large, 0 them in parallel.
#ifdef WITH_OMP
#pragma omp parallel for simd num_threads(_num_workers)
#endif
    for (uint64_t i = 0; i < _vis.size(); i++)
        _vis[i] = 0;

#ifdef WITH_OMP
#pragma omp parallel for simd num_threads(_num_workers)
#endif
    for (uint64_t i = 0; i < _var.size(); i++)
        _var[i] = 0.0f;

    // These arrays are smaller, single threaded is fine.
    std::fill(_n_valid_fpga_samples_in_vis.begin(), _n_valid_fpga_samples_in_vis.end(), 0);
    std::fill(_n_valid_sample_diff_sq_sum.begin(), _n_valid_sample_diff_sq_sum.end(), 0);
    std::fill(_n_usable_variance_pairs.begin(), _n_usable_variance_pairs.end(), 0);
    std::fill(_n_rfi_samples_in_vis.begin(), _n_rfi_samples_in_vis.end(), 0);
    std::fill(_n_pl_samples_in_vis.begin(), _n_pl_samples_in_vis.end(), 0);
    std::fill(_accum_bad_feed_mask.begin(), _accum_bad_feed_mask.end(), 1u);

#ifdef WITH_OMP
    [[maybe_unused]] double prof_out_end_time = omp_get_wtime();
    if (_profile_info) {
        INFO("Outputting {:d} frames took {:f} ms\n    setup: {:f} ms\n    work:  {:f} ms\n    "
             "free:  "
             "{:f} ms\n    fill:  {:f} ms",
             _num_freq_per_n2k_frame, 1000 * (prof_out_end_time - prof_out_start_time),
             1000 * prof_out_setup_time, 1000 * prof_out_work_time, 1000 * prof_out_free_time,
             1000 * (prof_out_end_time - prof_out_fill_time));
    } else {
        DEBUG("Outputting {:d} frames took {:f} ms\n    setup: {:f} ms\n    work:  {:f} ms\n    "
              "free:  "
              "{:f} ms\n    fill:  {:f} ms",
              _num_freq_per_n2k_frame, 1000 * (prof_out_end_time - prof_out_start_time),
              1000 * prof_out_setup_time, 1000 * prof_out_work_time, 1000 * prof_out_free_time,
              1000 * (prof_out_end_time - prof_out_fill_time));
    }
#endif

    return true;
}

std::string N2VarianceMode_to_string(const N2VarianceMode& m) {
    switch (m) {
        case N2VarianceMode::CHIMEv1:
            return "CHIMEv1";
        case N2VarianceMode::EvenOddPosDef:
            return "EvenOddPosDef";
        default:
            FATAL_ERROR_NON_OO("Unknown N2VarianceMode: {:d}", static_cast<uint32_t>(m));
    }
}

N2VarianceMode N2VarianceMode_from_string(const std::string& s) {
    if (s == "CHIMEv1") {
        return N2VarianceMode::CHIMEv1;
    } else if (s == "EvenOddPosDef") {
        return N2VarianceMode::EvenOddPosDef;
    } else {
        FATAL_ERROR_NON_OO(R"(Could not parse "{:s}" into N2VarianceMode)", s);
    }
}

std::ostream& operator<<(std::ostream& os, const N2VarianceMode& m) {
    os << N2VarianceMode_to_string(m);
    return os;
}

std::string format_as(const N2VarianceMode& m) {
    return N2VarianceMode_to_string(m);
}

void to_json(nlohmann::json& j, const N2VarianceMode& m) {
    j = N2VarianceMode_to_string(m);
}

void from_json(const nlohmann::json& j, N2VarianceMode& m) {
    m = N2VarianceMode_from_string(j);
}
