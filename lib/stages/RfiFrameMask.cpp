#include "Config.hpp"          // for Config
#include "DataType.hpp"        // for DataType
#include "N2Util.hpp"          // for frameID, modulo
#include "NDArray.hpp"         // for GenericNDArray, Config
#include "Stage.hpp"           // for Stage
#include "StageFactory.hpp"    // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"       // for Telescope
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "chordMetadata.hpp"   // for chordMetadata, get_chord_metadata
#include "configUpdater.hpp"   // for configUpdater
#include "div.hpp"             // for div_noremainder
#include "kotekanLogging.hpp"  // for FATAL_ERROR, WARN, INFO, DEBUG
#include "restServer.hpp"      // for restServer, connectionInstance

#include "fmt.hpp"          // for compile_string_to_view, format, format_string
#include "jsonMetadata.hpp" // for MAX_NUM_RFI_THRESHOLDS

#include <algorithm>        // for copy, max, fill, find
#include <array>            // for array
#include <exception>        // for exception
#include <functional>       // for bind, function, _1
#include <initializer_list> // for initializer_list
#include <json.hpp>         // for basic_json, json, iter_impl
#include <limits>           // for numeric_limits
#include <memory>           // for allocator, shared_ptr, __shared_ptr_access
#include <mutex>            // for mutex, lock_guard
#include <stddef.h>         // for size_t
#include <stdint.h>         // for int64_t, uint8_t
#include <string>           // for basic_string, operator+, char_traits, string, operator!=
#include <vector>           // for vector


using namespace std::placeholders;

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::connectionInstance;
using kotekan::div_noremainder;
using kotekan::restServer;
using kotekan::Stage;
using N2::frameID;

/**
 * @class RfiFrameMask
 * @brief Compute the mask for second stage RFI excision.
 *
 * rfi_num_times := samples_per_data_set / rfi_downsampling_factor
 * num_integrations := samples_per_data_set / sub_integration_ntime
 * num_freq := num_local_freq
 *
 * @par Buffers
 * @buffer  in_buf      SKtilde buffer
 *         @buffer_format   NDarray float [rfi_num_times, num_freq, 3]
 *         @buffer_metadata chordMetadata
 *
 * @buffer  out_buf         RFIFrameMask buffer. Array of bools (uint8) masking integrations in a
 frame. 1 is good, 0 is bad.
 *      @buffer_format      NDArray uint8 [num_integrations, num_freq]
 *      @buffer_metadata    chordMetadata

 * @par Config Parameters
 * @conf    num_local_freq              int64_t Number of frequencies in
 *                                          buffers, required.
 * @conf    samples_per_data_set        int64_t Total number of time samples covered by each
 *                                          input frame. nt_outer in n2k.
 * @conf    sub_integration_ntime       int64_t Number of time samples integrated in each
 *                                          entry in correlation and counts buffers.  n2_inner
 *                                          in n2k.
 * @conf    rfi_downsampling_factor     int64_t Number of time samples integrated into each SK
 entry.
 * @conf    rfi_first_stage_excision_exempt_freq_ids  vector of int  Default empty. Coarse
 *                                          frequency IDs that are never masked here. This is
 *                                          the list cudaRFISKtilde exempts from first-stage
 *                                          excision. They are matched against the coarse
 *                                          frequencies in the metadata of the first frame.
 *
 * @par Updatable Config
 * @conf    enabled_updatable_config    Set whether RFI excision is enabled. If false, the generated
 mask will be all 1's (good).  Contains two fields:
 *                                      - valid_at_time_ns  int64_t Instrument time at which to
 apply the change, in nanoseconds.
 *                                      - enabled           bool    Whether excision is enabled.
 * @conf    thresholds_updatable_config Set the SK thresholds for computing the mask. Contains two
 fields:
 *                                      - valid_at_time_ns  int64_t Instrument time at which to
 apply the change, in nanoseconds.
 *                                      - thresholds        List    List of thresholds entries, each
 with two fields:
 *                                          - threshold     float   The threshold for SK in sigmas.
 *                                          - fraction      float   The fraction of samples that
 must be above the threshold to excise an integration. SK entries with too few valid samples
 (sigma < 0) are never above a threshold.
 *
 *  REST Endpoints
 *
 *  @endpoint   /enabled    GET     Returns two JSON objects: "active" and "next", each with the
 "enabled" status (same format as the corresponding updatable config entry). "active" is the current
 status, "next" is the next status to be applied, once its valid time is reached.
 *
 *  @endpoint   /thresholds GET     Returns two JSON objects: "active" and "next", each with the
 "thresholds" status (same format as the corresponding updatable config entry). "active" is the
 current status, "next" is the next status to be applied, once its valid time is reached
 *
 *
 * @author  Geoff Ryan
 */
class RfiFrameMask : public kotekan::Stage {
public:
    RfiFrameMask(kotekan::Config& config, const std::string& unique_name,
                 kotekan::bufferContainer& buffer_container);
    ~RfiFrameMask();

    /**
     * @brief The main thread function for RfiFrameMask.
     *
     * This function is responsible for the main logic of the RfiFrameMask class.
     */
    void main_thread() override;

protected:
    /// Updates the `_next_enabled_*` fields from updatable config
    bool receive_rfi_excision_enabled(nlohmann::json& json);
    /// Updates the `_next_threshold*` fields from updatable config
    bool receive_rfi_excision_thresholds(nlohmann::json& json);
    void send_rfi_excision_enabled(connectionInstance& conn);
    void send_rfi_excision_thresholds(connectionInstance& conn);

private:
    /**
     * @brief Update the active `_enabled`, `_threshold`, and `_fraction` values from their `next_*`
     * values if the correct sequence number has been reached.
     */
    void update_enabled_and_thresholds(int64_t seq_num);

    // Buffers to read/write
    Buffer* in_buf;  /// Buffer containing SK data
    Buffer* out_buf; /// Second stage RFI boolean mask for frames.

    // Parameters saved from the config files
    const int64_t _num_local_freq;
    const int64_t _samples_per_data_set;
    const int64_t _sub_integration_ntime;
    const int64_t _rfi_downsampling_factor;
    const int64_t _rfi_num_times;
    const int64_t _num_integrations;
    const int64_t _num_rfi_per_int;
    const std::string _enabled_config_path;
    const std::string _thresholds_config_path;
    const std::vector<int> _exempt_freq_ids;

    std::mutex _update_mutex;
    int64_t _enabled_valid_at_seq;
    int64_t _thresholds_valid_at_seq;
    bool _enabled;
    std::vector<float> _threshold;
    std::vector<float> _fraction;
    int64_t _next_enabled_valid_at_seq;
    int64_t _next_thresholds_valid_at_seq;
    bool _next_enabled;
    std::vector<float> _next_threshold;
    std::vector<float> _next_fraction;
    int64_t _start_time_ns;
};

REGISTER_KOTEKAN_STAGE(RfiFrameMask);


RfiFrameMask::RfiFrameMask(Config& config, const std::string& unique_name,
                           bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&RfiFrameMask::main_thread, this)),
    _num_local_freq(config.get<int64_t>(unique_name, "num_local_freq")),
    _samples_per_data_set(config.get<int64_t>(unique_name, "samples_per_data_set")),
    _sub_integration_ntime(config.get<int64_t>(unique_name, "sub_integration_ntime")),
    _rfi_downsampling_factor(config.get<int64_t>(unique_name, "rfi_downsampling_factor")),
    _rfi_num_times(div_noremainder(_samples_per_data_set, _rfi_downsampling_factor)),
    _num_integrations(div_noremainder(_samples_per_data_set, _sub_integration_ntime)),
    _num_rfi_per_int(div_noremainder(_sub_integration_ntime, _rfi_downsampling_factor)),
    _enabled_config_path(config.get<std::string>(unique_name, "enabled_updatable_config")),
    _thresholds_config_path(config.get<std::string>(unique_name, "thresholds_updatable_config")),
    _exempt_freq_ids(config.get_default<std::vector<int>>(
        unique_name, "rfi_first_stage_excision_exempt_freq_ids", {})) {

    in_buf = get_buffer("in_buf");
    in_buf->register_consumer(unique_name);
    out_buf = get_buffer("out_buf");
    out_buf->register_producer(unique_name);

    // The output buffer must carry an NDArray frame descriptor (declared with
    // `kotekan_buffer: ndarray` in the config); require_frame_desc below validates
    // its shape/type.
    if (out_buf->buffer_type != "ndarray")
        FATAL_ERROR("RfiFrameMask out_buf ({:s}) is not of type ndarray.", out_buf->buffer_name);

    // Sanity checks on initialization
    {
        // number of frequencies in incoming frames from n2k
        if (!(_num_local_freq > 0))
            FATAL_ERROR("num_local_freq is not positive: {:d}", _num_local_freq);

        // sampling information
        if (!(_samples_per_data_set > 0))
            FATAL_ERROR("samples_per_data_set is not positve: {:d}", _samples_per_data_set);
        if (!(_sub_integration_ntime > 0))
            FATAL_ERROR("sub_integration_ntime is not positve: {:d}", _sub_integration_ntime);
        if (!(_samples_per_data_set % _sub_integration_ntime == 0))
            FATAL_ERROR(
                "samples_per_data_set ({:d}) is not a multiple of sub_integration_ntime ({:d})",
                _samples_per_data_set, _sub_integration_ntime);

        // RFI downsampling factor checks
        if (!(_rfi_downsampling_factor > 0))
            FATAL_ERROR("rfi_downsampling_factor is not positive: {:d}", _rfi_downsampling_factor);

        if (!(_samples_per_data_set % _rfi_downsampling_factor == 0))
            FATAL_ERROR("samples_per_data_set {} is not a multiple of rfi_downsampling_factor {}",
                        _samples_per_data_set, _rfi_downsampling_factor);
        if (!(_sub_integration_ntime % _rfi_downsampling_factor == 0))
            FATAL_ERROR("sub_integration_ntime {} is not a multiple of rfi_downsampling_factor {}",
                        _sub_integration_ntime, _rfi_downsampling_factor);
    }

    // Set up frame descriptors. This also checks their shape, type, and size is consistent with
    // other stages in the pipeline.
    in_buf->require_frame_desc(kotekan::GenericNDArray::describe(
        kotekan::float32, "SKtilde", {_rfi_num_times, _num_local_freq, 3}, {"Trfi", "F", "SK"},
        {_rfi_downsampling_factor, 1, 1}));
    out_buf->require_frame_desc(kotekan::GenericNDArray::describe(
        kotekan::uint8, "RFIFrameMask", {_num_integrations, _num_local_freq}, {"Tc", "F"},
        {_sub_integration_ntime, 1}));

    // Initialize current RFI excision status, the "next" values are taken care of by the
    // configUpdater)
    _enabled = false;
    _threshold = {};
    _fraction = {};
    _enabled_valid_at_seq = 0;
    _thresholds_valid_at_seq = 0;

    // Set up REST endpoints
    _start_time_ns = Telescope::instance().to_time_ns(0);

    INFO("Subscribing {:s} to updatable config.", _enabled_config_path);
    kotekan::configUpdater::instance().subscribe(
        _enabled_config_path, std::bind(&RfiFrameMask::receive_rfi_excision_enabled, this, _1));
    INFO("Subscribing {:s} to updatable config.", _thresholds_config_path);
    kotekan::configUpdater::instance().subscribe(
        _thresholds_config_path,
        std::bind(&RfiFrameMask::receive_rfi_excision_thresholds, this, _1));

    restServer& rest_server = restServer::instance();
    rest_server.register_get_callback(
        unique_name + "/enabled", std::bind(&RfiFrameMask::send_rfi_excision_enabled, this, _1));
    rest_server.register_get_callback(
        unique_name + "/thresholds",
        std::bind(&RfiFrameMask::send_rfi_excision_thresholds, this, _1));
}

RfiFrameMask::~RfiFrameMask() {
    // Must manually remove GET callbacks
    restServer& rest_server = restServer::instance();
    rest_server.remove_get_callback(unique_name + "/enabled");
    rest_server.remove_get_callback(unique_name + "/thresholds");
}

void RfiFrameMask::main_thread() {


    frameID in_frame_id(in_buf);
    frameID out_frame_id(out_buf);

    INFO("Generating RFI Frame Mask from {:s}[{:d}] putting result in {:s}[{:d}]",
         in_buf->buffer_name, in_frame_id, out_buf->buffer_name, out_frame_id);

    std::vector<int64_t> num_sk_exceeds(MAX_NUM_RFI_THRESHOLDS);

    // Local channels that are never masked, set from the first frame's coarse frequencies.
    std::vector<bool> exempt(_num_local_freq, false);
    bool exempt_resolved = _exempt_freq_ids.empty();

    while (!stop_thread) {

        // Fetch a new frame and get its sequence id
        DEBUG("Waiting for new SKtilde frame {:s}[{:d}].", in_buf->buffer_name, in_frame_id);
        const float* sktilde = (float*)in_buf->wait_for_full_frame(unique_name, in_frame_id);
        if (sktilde == nullptr)
            break;
        DEBUG("Waiting for new RFIFrameMask frame {:s}[{:d}].", out_buf->buffer_name, out_frame_id);
        uint8_t* frame_mask = (uint8_t*)out_buf->wait_for_empty_frame(unique_name, out_frame_id);
        if (frame_mask == nullptr)
            break;

        // Get metadata for incoming SK frame.
        std::shared_ptr<chordMetadata> in_meta = get_chord_metadata(in_buf, in_frame_id);

        const int64_t sk_f_stride = 3; // For 3 SK quantities in the buffer: {SK, bias, sigma}
        const int64_t sk_t_stride = 3 * _num_local_freq;
        const int64_t mask_t_stride = _num_local_freq;

        // update the thresholds and enabled status for this frame.
        const int64_t seq_num = in_meta->get_fpga_seq_num();
        update_enabled_and_thresholds(seq_num);

        if (_threshold.size() != _fraction.size() || _threshold.size() > MAX_NUM_RFI_THRESHOLDS) {
            FATAL_ERROR("'threshold' and 'fraction' arrays have bad sizes ({:d} and {:d}). Must be "
                        "identical and at most {:d}",
                        _threshold.size(), _fraction.size(), MAX_NUM_RFI_THRESHOLDS);
        }

        if (!exempt_resolved) {
            exempt_resolved = true;
            if (!in_meta->has_coarse_freq())
                FATAL_ERROR("rfi_first_stage_excision_exempt_freq_ids needs the coarse "
                            "frequencies in {:s}'s metadata, and it has none",
                            in_buf->buffer_name);
            const std::vector<int> coarse_freq = in_meta->get_coarse_freq();
            if (coarse_freq.size() != size_t(_num_local_freq))
                FATAL_ERROR("{:s} has {:d} coarse frequencies for {:d} channels",
                            in_buf->buffer_name, coarse_freq.size(), _num_local_freq);
            int64_t num_exempt = 0;
            for (int64_t f = 0; f < _num_local_freq; f++) {
                exempt[f] =
                    std::find(_exempt_freq_ids.begin(), _exempt_freq_ids.end(), coarse_freq[f])
                    != _exempt_freq_ids.end();
                num_exempt += exempt[f];
            }
            INFO("Second-stage RFI excision exempts {:d} of {:d} local channels", num_exempt,
                 _num_local_freq);
        }

        DEBUG("Computing RFI frame mask");
        for (int64_t t_int = 0; t_int < _num_integrations; t_int++) {

            for (int64_t f = 0; f < _num_local_freq; f++) {

                int64_t idx = t_int * mask_t_stride + f;

                // Default to 1 for the mask (integration is good)
                frame_mask[idx] = 1;

                // Only bother if we're enabled!
                if (_enabled && !exempt[f]) {
                    // Reset the counter array to 0
                    std::fill(num_sk_exceeds.begin(), num_sk_exceeds.end(), 0);

                    // Loop through all RFI entries for this integration, and count how many exceed
                    // each threshold.
                    for (int64_t t_rfi = t_int * _num_rfi_per_int;
                         t_rfi < (t_int + 1) * _num_rfi_per_int; t_rfi++) {
                        int64_t sk_idx = t_rfi * sk_t_stride + f * sk_f_stride;
                        float sk = sktilde[sk_idx + 0];
                        float sigma = sktilde[sk_idx + 2];
                        // sigma < 0 marks an entry with too few valid samples (rfi_kernels.hpp);
                        // these samples are lost, not RFI
                        if (sigma < 0)
                            continue;

                        for (size_t k = 0; k < _threshold.size(); k++) {
                            // thresholds are in "sigmas", so convert to SK scale for comparison.
                            // The mean SK is 1.0!
                            if (sk > _threshold.at(k) * sigma + 1.0f)
                                num_sk_exceeds.at(k) += 1;
                        } // k
                    } // t_rfi

                    // Loop through thresholds. If any are exceeded more than the given fraction,
                    // mark the integration for excision (0, bad).
                    for (size_t k = 0; k < _fraction.size(); k++) {
                        if (num_sk_exceeds.at(k) > _fraction.at(k) * _num_rfi_per_int) {
                            frame_mask[idx] = 0;
                            break;
                        }
                    } // k
                } // if enabled
            } // f
        } // t_int

        DEBUG("Setting Metadata");
        out_buf->allocate_new_metadata_object(out_frame_id);
        const std::shared_ptr<chordMetadata> out_meta = get_chord_metadata(out_buf, out_frame_id);

        // Start with a copy
        out_meta->deepCopy(in_meta);
        // Set the array shape stuff from the frame descriptor.
        out_meta->set_from_frame_desc(out_buf->get_frame_desc<kotekan::GenericNDArray>());

        // Set other metadata we changed or added.
        out_meta->set_time_downsampling_fpga(
            div_noremainder(in_meta->get_time_downsampling_fpga(), _rfi_downsampling_factor)
            * _sub_integration_ntime);

        std::vector<std::array<float, 2>> meta_thresholds{};
        for (size_t i = 0; i < _threshold.size(); i++)
            meta_thresholds.push_back({_threshold.at(i), _fraction.at(i)});

        out_meta->set_rfi_frame_excision_enabled(_enabled);
        out_meta->set_rfi_frame_excision_thresholds(meta_thresholds);

        // Check we're consistent with the frame desc, just in case!
        out_meta->check_frame_desc(out_buf->get_frame_desc<kotekan::GenericNDArray>());

        // Advance to the next frame
        in_buf->mark_frame_empty(unique_name, in_frame_id++);
        out_buf->mark_frame_full(unique_name, out_frame_id++);
    }
}

void RfiFrameMask::update_enabled_and_thresholds(int64_t seq_num) {

    // Acquire the lock so these don't get updated out from under us
    std::lock_guard<std::mutex> lock(_update_mutex);

    // Update the `enabled` flag if we're in its valid region
    if (seq_num >= _next_enabled_valid_at_seq) {
        // Copy the `next` values to the active ones.
        _enabled = _next_enabled;
        _enabled_valid_at_seq = _next_enabled_valid_at_seq;
        // Set the `next` valid time to the distant future so we don't copy again.
        _next_enabled_valid_at_seq = std::numeric_limits<int64_t>::max();
    }

    // Update `threshold` and `fraction` if we're in their valid region
    if (seq_num >= _next_thresholds_valid_at_seq) {
        // Copy the `next` values to the active ones.
        _threshold = _next_threshold;
        _fraction = _next_fraction;
        _thresholds_valid_at_seq = _next_thresholds_valid_at_seq;
        // Set the `next` valid time to the distant future so we don't copy again.
        _next_thresholds_valid_at_seq = std::numeric_limits<int64_t>::max();
    }
}

bool RfiFrameMask::receive_rfi_excision_enabled(nlohmann::json& json) {

    // To store the read values
    bool new_enabled;
    int64_t new_time_ns;

    // Attempt to get the values from the JSON.
    try {
        new_enabled = json.at("enabled").get<bool>();
        new_time_ns = json.at("valid_at_time_ns").get<int64_t>();
    } catch (std::exception& e) {
        WARN("RfiFrameMask failed to read update to {:s}: {:s}", _enabled_config_path, e.what());
        return false;
    }

    // We have values! Compute the sequence number and print a status message.
    int64_t seq_num;
    if (new_time_ns == 0) {
        // special case - assume this means we _always_ want to enable
        seq_num = 0;
    } else if (new_time_ns >= _start_time_ns) {
        seq_num = Telescope::instance().to_seq(new_time_ns);
    } else {
        WARN("Got invalid start time: {:d} - maintaining current state (excision enabled={})",
             new_time_ns, _enabled);
        // need to return `true` or else kotekan will abort
        return true;
    }

    std::string time_str =
        fmt::format("t_inst = {:d} s + {:d} ns (seq {:d})", new_time_ns / 1'000'000'000,
                    new_time_ns % 1'000'000'000, seq_num);

    if (new_enabled)
        INFO("Enabling RFI Frame Excision at: {:s}", time_str);
    else
        INFO("Disabling RFI Frame Excision at: {:s}", time_str);

    // Update the values. Must acquire the lock, and only touch the "next" values.
    {
        std::lock_guard<std::mutex> lock(_update_mutex);
        _next_enabled = new_enabled;
        _next_enabled_valid_at_seq = seq_num;
    }

    return true;
}

bool RfiFrameMask::receive_rfi_excision_thresholds(nlohmann::json& update) {

    nlohmann::json j;
    int64_t new_time_ns;

    // Parse the json update for the time
    try {
        new_time_ns = update.at("valid_at_time_ns").get<int64_t>();
    } catch (std::exception& e) {
        WARN("RfiFrameMask failed to read update to {:s} - 'valid_at_time_ns' not found: {:s}",
             _thresholds_config_path, e.what());
        return false;
    }

    // Parse the update for the thresholds list
    try {
        j = update.at("thresholds");
    } catch (std::exception& e) {
        WARN("RfiFrameMask failed to read update to {:s} - 'thresholds' not found: {:s}",
             _thresholds_config_path, e.what());
        return false;
    }

    if (!j.is_array()) {
        WARN("RfiFrameMask failed to read update to {:s} - 'thresholds' is not a list: {}",
             _thresholds_config_path, j.dump());
        return false;
    }

    if (j.size() > MAX_NUM_RFI_THRESHOLDS) {
        WARN("RfiFrameMask failed to read update to {:s} - 'thresholds' has length {:d}, maximum "
             "accepted is {:d}",
             _thresholds_config_path, j.size(), MAX_NUM_RFI_THRESHOLDS);
        return false;
    }

    // Parse the thresholds list
    std::vector<float> new_threshold;
    std::vector<float> new_fraction;

    for (const auto& t : j) {
        if (!t.is_object()) {
            WARN("RfiFrameMask failed to read update to {:s} - item in 'thresholds' is not a dict: "
                 "{}",
                 _thresholds_config_path, t.dump());
            return false;
        }

        float thresh, fract;
        try {
            thresh = t.at("threshold").get<float>();
        } catch (std::exception& e) {
            WARN("RfiFrameMask failed to read update to {:s} - float 'threshold' not present in "
                 "item {}: {:s}",
                 _thresholds_config_path, t.dump(), e.what());
            return false;
        }
        try {
            fract = t.at("fraction").get<float>();
        } catch (std::exception& e) {
            WARN("RfiFrameMask failed to read update to {:s} - float 'fraction' not present in "
                 "item {}: {:s}",
                 _thresholds_config_path, t.dump(), e.what());
            return false;
        }

        new_threshold.push_back(thresh);
        new_fraction.push_back(fract);
    }

    // We have values! Compute the sequence number and print a status message.
    int64_t seq_num;
    if (new_time_ns == 0) {
        // special case - assume this means we _always_ want to enable
        seq_num = 0;
    } else if (new_time_ns >= _start_time_ns) {
        seq_num = Telescope::instance().to_seq(new_time_ns);
    } else {
        WARN("Got invalid start time: {:d} - maintaining current state (excision enabled={})",
             new_time_ns, _enabled);
        // need to return `true` or else kotekan will abort
        return true;
    }

    std::string time_str =
        fmt::format("t_inst = {:d} s + {:d} ns (seq {:d})", new_time_ns / 1'000'000'000,
                    new_time_ns % 1'000'000'000, seq_num);

    INFO("Setting new RFI Frame Excision cuts to take effect at: {}", time_str);
    for (size_t i = 0; i < new_threshold.size(); i++)
        INFO("  {:d}: threshold={:f}, fraction={:f}", i, new_threshold.at(i), new_fraction.at(i));

    // Update the values. Must acquire the lock, and only touch the "next" values.
    {
        std::lock_guard<std::mutex> lock(_update_mutex);
        _next_threshold = new_threshold;
        _next_fraction = new_fraction;
        _next_thresholds_valid_at_seq = seq_num;
    }

    return true;
}

void RfiFrameMask::send_rfi_excision_enabled(connectionInstance& conn) {
    nlohmann::json reply;
    {
        std::lock_guard<std::mutex> lock(_update_mutex);

        nlohmann::json active = {};
        active["enabled"] = _enabled;
        active["valid_at_time_ns"] = Telescope::instance().to_time_ns(_enabled_valid_at_seq);


        nlohmann::json next = {};
        next["enabled"] = _next_enabled;
        next["valid_at_time_ns"] = Telescope::instance().to_time_ns(_next_enabled_valid_at_seq);

        reply["active"] = active;
        reply["next"] = next;
    }

    conn.send_json_reply(reply);
}

void RfiFrameMask::send_rfi_excision_thresholds(connectionInstance& conn) {
    nlohmann::json reply;
    {
        std::lock_guard<std::mutex> lock(_update_mutex);

        // Pack threshold & fraction arrays into array of dicts to mirror the input format
        nlohmann::json thresholds = nlohmann::json::array();
        for (size_t i = 0; i < _threshold.size(); i++) {
            nlohmann::json item;
            item["threshold"] = _threshold.at(i);
            item["fraction"] = _fraction.at(i);
            thresholds.push_back(item);
        }
        nlohmann::json next_thresholds = nlohmann::json::array();
        for (size_t i = 0; i < _next_threshold.size(); i++) {
            nlohmann::json item;
            item["threshold"] = _next_threshold.at(i);
            item["fraction"] = _next_fraction.at(i);
            next_thresholds.push_back(item);
        }

        // create the objects for active and next entries.
        nlohmann::json active = {};
        active["thresholds"] = thresholds;
        active["valid_at_time_ns"] = Telescope::instance().to_time_ns(_thresholds_valid_at_seq);

        nlohmann::json next = {};
        next["thresholds"] = next_thresholds;
        next["valid_at_time_ns"] = Telescope::instance().to_time_ns(_next_thresholds_valid_at_seq);

        // assemble the reply
        reply["active"] = active;
        reply["next"] = next;
    }

    conn.send_json_reply(reply);
}
