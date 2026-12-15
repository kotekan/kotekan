#include "Config.hpp"
#include "DataType.hpp"
#include "N2Util.hpp"
#include "NDArray.hpp"
#include "Stage.hpp"
#include "StageFactory.hpp"
#include "Telescope.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "chordMetadata.hpp"
#include "configUpdater.hpp"
#include "kotekanLogging.hpp"
#include "pilotproxy_decision.h" // for pilotproxy_v3_keep
#include "prometheusMetrics.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

/// Return why the runtime bundle may not mask, or an empty string when it may.
/// Every channel with status "calibrated" must carry the mask_qualification record that
/// pilotproxy's bind-fixed-words writes (qualify-bundle in earlier releases). Pending channels
/// never reach a mask; the control does only with mask_control, which needs no qualification.
std::string mask_unqualified_reason(const std::string& path) {
    std::ifstream stream(path);
    if (!stream)
        return "cannot open " + path;
    nlohmann::json bundle;
    try {
        stream >> bundle;
    } catch (const std::exception& e) {
        return path + " is not JSON: " + e.what();
    }
    if (!bundle.contains("profiles") || !bundle.at("profiles").is_array())
        return path + " has no profiles";
    for (const auto& row : bundle.at("profiles")) {
        const auto channel = row.value("physical_channel", -1);
        if (!row.contains("fine_calibration") || !row.at("fine_calibration").is_object())
            return fmt::format("physical channel {:d} has no fine_calibration", channel);
        const auto& calibration = row.at("fine_calibration");
        if (calibration.value("status", "") != "calibrated")
            continue;
        const auto provenance = calibration.value("provenance", nlohmann::json::object());
        const auto record = provenance.is_object()
                                ? provenance.value("mask_qualification", nlohmann::json())
                                : nlohmann::json();
        const auto digest = record.is_object() ? record.value("test_report_sha256", "") : "";
        const auto reviewer = record.is_object() ? record.value("reviewer", "") : "";
        if (digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != std::string::npos
            || reviewer.empty())
            return fmt::format("physical channel {:d} is not qualified for masking", channel);
    }
    return "";
}

/// Word and control flag of a fine_decision_v3 channel.
struct V3Channel {
    uint64_t word = 0;
    bool control = false;
};

/// Return the fine_decision_v3 channels of a bundle by receiver_channel_id. N2 takes the
/// power_limit_multiplier_q16 where an older bundle carries one, and cfar_multiplier_q16 otherwise.
std::map<int, V3Channel> v3_channels(const std::string& path) {
    std::map<int, V3Channel> result;
    std::ifstream stream(path);
    nlohmann::json bundle;
    if (!stream)
        return result; // mask_unqualified_reason reports it
    try {
        stream >> bundle;
    } catch (const std::exception&) {
        return result;
    }
    for (const auto& row : bundle.value("profiles", nlohmann::json::array())) {
        if (!row.is_object()
            || (row.contains("fine_calibration") && !row.at("fine_calibration").is_object()))
            FATAL_ERROR_NON_OO("DtvRfiMask: a profile of {:s} has no fine_calibration object",
                               path);
        const auto calibration = row.value("fine_calibration", nlohmann::json::object());
        const auto status = calibration.value("status", "");
        if (calibration.value("decision_version", "") != "fine_decision_v3"
            || (status != "calibrated" && status != "control"))
            continue;
        const char* key = calibration.contains("power_limit_multiplier_q16")
                              ? "power_limit_multiplier_q16"
                              : "cfar_multiplier_q16";
        if (!row.contains("receiver_channel_id")
            || !row.at("receiver_channel_id").is_number_integer() || !calibration.contains(key)
            || !calibration.at(key).is_number_unsigned()
            || calibration.at(key).get<uint64_t>() == 0)
            FATAL_ERROR_NON_OO("DtvRfiMask: fine_decision_v3 channel {:d} needs a "
                               "receiver_channel_id and a positive {:s}",
                               row.value("physical_channel", -1), key);
        result[row.at("receiver_channel_id").get<int>()] =
            V3Channel{calibration.at(key).get<uint64_t>(), status == "control"};
    }
    return result;
}

/// Return the receiver ID of every bound channel (status "calibrated") and of the control of a
/// bundle, with whether
/// it is the control. A row without receiver_channel_id takes the legacy CHORD key
/// chord_channel_id, and a row with neither is skipped.
std::map<int, bool> calibrated_channels(const std::string& path) {
    std::map<int, bool> result;
    std::ifstream stream(path);
    nlohmann::json bundle;
    if (!stream)
        return result; // mask_unqualified_reason reports it
    try {
        stream >> bundle;
    } catch (const std::exception&) {
        return result;
    }
    for (const auto& row : bundle.value("profiles", nlohmann::json::array())) {
        if (!row.is_object() || !row.contains("fine_calibration")
            || !row.at("fine_calibration").is_object())
            continue;
        const auto status = row.at("fine_calibration").value("status", "");
        if (status != "calibrated" && status != "control")
            continue;
        const char* key =
            row.contains("receiver_channel_id") ? "receiver_channel_id" : "chord_channel_id";
        if (row.contains(key) && row.at(key).is_number_integer())
            result[row.at(key).get<int>()] = status == "control";
    }
    return result;
}

} // namespace

/**
 * @class DtvRfiMask
 * @brief Fold one 8192- or 16384-sample DTV decision block into the aligned RFImask frame.
 *
 * The DTV mask int8[1,F] uses 1 to reject a frequency, and the RFImask
 * uint1x8[num_times/1024, F, 128] uses 1 to keep a sample. For a DTV
 * rejection, every time bit at that frequency is cleared. Otherwise the
 * existing RFImask is kept. Both the correlator and its packet-loss counter
 * must use this combined mask so that they count the same accepted samples.
 *
 * One detector block must match one RFImask frame in time and frequency,
 * and a mismatch stops the run. Optional fine-support rows distinguish a valid
 * keep from insufficient rank support. Invalid support and the permanent-mask
 * limit each clear every time bit without changing the raw detector products.
 *
 * @par Buffers
 * @buffer  rfi_buf     RFImask frames from n2k.
 *         @buffer_format   NDArray uint1x8 [num_times/1024, num_local_freq, 128]
 *         @buffer_metadata chordMetadata
 * @buffer  dtv_buf     DTV decisions from cudaPilotProxyDetector. Optional with out_dtv_gate_buf.
 *         @buffer_format   NDArray int8 [1,num_local_freq], or [num_local_freq].
 *         @buffer_metadata chordMetadata
 * @buffer  out_buf     The combined mask, same format as rfi_buf. Not used with
 *         out_dtv_gate_buf.
 * @buffer  out_dtv_gate_buf Optional, in place of out_buf. The stage writes the decision as a
 *         gate for N2Accumulate (in_dtv_gate_buf) and the RFImask is not changed: 1 keeps and 0
 *         skips a frequency, every row of the frame the same. A frequency the stage would
 *         clear in the RFImask gets 0, and every other frequency 1. A row that must be
 *         evaluated and was not gets 0 rather than stopping Kotekan, counted in
 *         kotekan_dtvrfimask_untested_frames_total. While the mask is off every byte is 1.
 *         With this buffer, dtv_buf, stat_buf and pilot_profiles_path are optional; without
 *         dtv_buf and stat_buf every byte is 1.
 *         @buffer_format   NDArray uint8 [num_times/sub_integration_ntime, num_local_freq],
 *                          named dtv_gate
 *         @buffer_metadata chordMetadata
 * @buffer  fine_support_buf Optional int32 [1,F,2] or [F,2] rows [rank_valid,n_bulk].
 *         (-1,-1) means no fine test; 0/1 means invalid/valid rank support.
 *         A leading T axis must have length 1 and scaling time_downsampling_fpga.
 * @buffer  stat_buf    uint64 [1,F,2] rows [n_peak, d_rho] from cudaPilotProxyDetector,
 *         required when the bundle has fine_decision_v3 channels. Such a channel is
 *         rejected unless pilotproxy_v3_keep keeps it at the channel's word: its
 *         power_limit_multiplier_q16, or cfar_multiplier_q16 when there is none. A row with
 *         d_rho = 0 has no decision and is rejected; [0, 2^64 - 1] was not evaluated and
 *         is kept. Its dtv_buf byte and fine support are not read.
 *
 * @conf    num_local_freq  int  Frequencies per frame.
 * @conf    num_times       int  Samples per detector block (8192 or 16384).
 * @conf    permanent_mask_freq_ids List of unique integer receiver coarse-frequency IDs
 *          in [0,CHORD_META_MAX_FREQ) at the reject-all limit (default []).
 * @conf    require_fine_freq_ids List of unique integer receiver coarse-frequency IDs
 *          in [0,CHORD_META_MAX_FREQ) that must have an evaluated fine decision (default []).
 *          An ID without a fine_decision_v3 word requires fine_support_buf. Both lists
 *          must be disjoint and contain only IDs in the input frequency assignment. While the mask
 * is on, every bound channel of the bundle in the frame, and the control with mask_control, must
 * also be evaluated unless it is permanently masked; a row without a fine_decision_v3 word is read
 * from fine_support_buf.
 * @conf    pilot_profiles_path String. pilot_profiles.json of the detector's runtime bundle.
 *          Optional with out_dtv_gate_buf when neither dtv_buf nor stat_buf is set; with
 *          either it must not be blank, and with stat_buf the bundle must be readable and
 *          have a fine_decision_v3 channel with a word (status calibrated or control).
 *          The mask can be on only when every bound channel in it carries the
 *          mask_qualification record of pilotproxy's bind-fixed-words. Otherwise the stage
 *          refuses to start with the mask on, and a POST that switches it on stops Kotekan.
 * @conf    mask_control Bool. Reject the fine_decision_v3 control (channel 37) like a pilot,
 *          so its false alarms show what the mask does without DTV (default false).
 * @conf    enabled_updatable_config Optional path to a block with `enabled` and
 *          `valid_at_time_ns`. While disabled, the RFImask is copied unchanged and
 *          require_fine_freq_ids is not checked. The config value applies from startup,
 *          whatever its valid_at_time_ns. A POST applies from the first frame starting at or
 *          after valid_at_time_ns, in the node's system time. A POST of 0, or of a time
 *          already passed, applies from the next whole 5 s at least 1 s ahead, as in
 *          N2Accumulate, which gets the resolved time from this stage. Every POST is kept until
 *          it applies, and cancels the switches posted for its time or later
 *          (N2::SwitchSchedule). Without this key the mask is always applied.
 */
class DtvRfiMask : public kotekan::Stage {
public:
    DtvRfiMask(kotekan::Config& config, const std::string& unique_name,
               kotekan::bufferContainer& buffers) :
        Stage(config, unique_name, buffers, std::bind(&DtvRfiMask::main_thread, this)),
        frequencies(config.get<int>(unique_name, "num_local_freq")),
        mask_rows(config.get<int>(unique_name, "num_times") / 1024), rfi(get_buffer("rfi_buf")),
        gate(config.exists(unique_name, "out_dtv_gate_buf") ? get_buffer("out_dtv_gate_buf")
                                                            : nullptr),
        dtv(!gate || config.exists(unique_name, "dtv_buf") ? get_buffer("dtv_buf") : nullptr),
        output(gate ? nullptr : get_buffer("out_buf")),
        support(config.exists(unique_name, "fine_support_buf") ? get_buffer("fine_support_buf")
                                                               : nullptr),
        stat(config.exists(unique_name, "stat_buf") ? get_buffer("stat_buf") : nullptr),
        mask_control(config.get_default<bool>(unique_name, "mask_control", false)) {
        const int num_times = config.get<int>(unique_name, "num_times");
        if (frequencies <= 0 || (num_times != 8192 && num_times != 16384))
            FATAL_ERROR("DtvRfiMask requires positive num_local_freq and num_times=8192 or 16384");
        if (gate && config.exists(unique_name, "out_buf"))
            FATAL_ERROR("DtvRfiMask takes out_buf or out_dtv_gate_buf, not both");
        rfi->register_consumer(unique_name);
        if (dtv)
            dtv->register_consumer(unique_name);
        if (output)
            output->register_producer(unique_name);
        if (gate) {
            gate->register_producer(unique_name);
            untested_frames = &kotekan::prometheus::Metrics::instance().add_counter(
                "kotekan_dtvrfimask_untested_frames_total", unique_name, {"freq_id"});
            // the shape is that of N2Accumulate's RFI frame mask, which this buffer declares
            gate_desc = gate->require_frame_desc<kotekan::GenericNDArray>();
            if (gate_desc->get_value_datatype() != kotekan::uint8 || gate_desc->get_rank() != 2
                || gate_desc->get_quantity_name() != kotekan::Symbol("dtv_gate")
                || gate_desc->get_extent(1) != frequencies || gate_desc->get_extent(0) <= 0)
                FATAL_ERROR("DtvRfiMask out_dtv_gate_buf {:s} must be uint8 dtv_gate [T, {:d}]",
                            gate->buffer_name, frequencies);
        }
        const auto read_ids = [&](const char* field, std::vector<int>& result) {
            const auto ids =
                config.get_default<nlohmann::json>(unique_name, field, nlohmann::json::array());
            if (!ids.is_array())
                FATAL_ERROR("DtvRfiMask {:s} must be an array", field);
            for (const auto& id : ids) {
                if (!id.is_number_integer() || id < 0 || id >= CHORD_META_MAX_FREQ)
                    FATAL_ERROR("DtvRfiMask threshold IDs must be exact nonnegative integers below "
                                "{:d}",
                                CHORD_META_MAX_FREQ);
                result.push_back(id.get<int>());
            }
            if (std::set<int>(result.begin(), result.end()).size() != result.size())
                FATAL_ERROR("DtvRfiMask threshold frequency IDs must be unique");
        };
        read_ids("permanent_mask_freq_ids", permanent);
        read_ids("require_fine_freq_ids", required);
        for (const int id : required)
            if (std::find(permanent.begin(), permanent.end(), id) != permanent.end())
                FATAL_ERROR("DtvRfiMask finite and permanent-mask thresholds overlap");
        // a gate without detector products is all 1 and needs no bundle
        if (dtv || stat || config.exists(unique_name, "pilot_profiles_path")) {
            pilot_profiles_path = config.get<std::string>(unique_name, "pilot_profiles_path");
            v3 = v3_channels(pilot_profiles_path);
            calibrated = calibrated_channels(pilot_profiles_path);
        }
        // detector products are decided by the bundle, so it must exist and match them
        if ((dtv || stat) && pilot_profiles_path.empty())
            FATAL_ERROR("DtvRfiMask reads detector products, so pilot_profiles_path must name "
                        "their bundle");
        if (stat && v3.empty())
            FATAL_ERROR("DtvRfiMask stat_buf needs a fine_decision_v3 bundle, and {:s} cannot be "
                        "read or has no fine_decision_v3 channel",
                        pilot_profiles_path);
        if (!v3.empty() && !stat)
            FATAL_ERROR(
                "DtvRfiMask: the bundle has fine_decision_v3 channels, which need stat_buf");
        for (const int id : required)
            if (!v3.count(id) && !support)
                FATAL_ERROR("DtvRfiMask required fine thresholds need fine_support_buf");
        if (rfi->frame_size != size_t(num_times / 8) * frequencies
            || (dtv && dtv->frame_size != size_t(frequencies))
            || (output && output->frame_size != rfi->frame_size))
            FATAL_ERROR("DtvRfiMask buffer sizes do not match one detector block");
        const auto desc = kotekan::GenericNDArray::describe(
            kotekan::uint1x8, "RFImask", {mask_rows, frequencies, 128}, {"T8hi128", "F", "T8lo128"},
            {1024, 1, 8});
        rfi->require_frame_desc(desc);
        if (output)
            output->require_frame_desc(desc);
        const auto dtv_desc = dtv ? dtv->get_frame_desc<kotekan::GenericNDArray>() : nullptr;
        if (dtv_desc)
            ensure_product_desc(dtv, Product::mask, dtv_desc->get_rank());
        if (support) {
            support->register_consumer(unique_name);
            if (support->frame_size != size_t(frequencies) * 2 * sizeof(int32_t))
                FATAL_ERROR("DtvRfiMask fine support buffer size mismatch");
            const auto support_desc = support->get_frame_desc<kotekan::GenericNDArray>();
            if (support_desc)
                ensure_product_desc(support, Product::support, support_desc->get_rank());
        }
        if (stat) {
            stat->register_consumer(unique_name);
            if (stat->frame_size != size_t(frequencies) * 2 * sizeof(uint64_t))
                FATAL_ERROR("DtvRfiMask statistic buffer size mismatch");
            const auto stat_desc = stat->get_frame_desc<kotekan::GenericNDArray>();
            if (stat_desc)
                ensure_product_desc(stat, Product::stat, stat_desc->get_rank());
        }
        if (!pilot_profiles_path.empty())
            unqualified_reason = mask_unqualified_reason(pilot_profiles_path);
        enabled_config_path =
            config.get_default<std::string>(unique_name, "enabled_updatable_config", "");
        // without the switch the mask is always on
        if (enabled_config_path.empty() && !unqualified_reason.empty())
            FATAL_ERROR("DtvRfiMask: the DTV mask is always on, but the bundle {:s} is "
                        "detect-only: {:s}",
                        pilot_profiles_path, unqualified_reason);
        if (!enabled_config_path.empty())
            kotekan::configUpdater::instance().subscribe(
                enabled_config_path,
                std::bind(&DtvRfiMask::receive_enabled, this, std::placeholders::_1));
    }

    void main_thread() override {
        N2::frameID rfi_id(rfi), dtv_id(dtv ? dtv : rfi), out_id(output ? output : rfi);
        N2::frameID support_id(support ? support : rfi);
        N2::frameID stat_id(stat ? stat : rfi);
        N2::frameID gate_id(gate ? gate : rfi);
        bool started = false;
        bool was_enabled = true;
        int64_t next_seq = 0;
        int64_t period = 0;
        std::vector<int> bound_freq;
        while (!stop_thread) {
            const auto* keep = rfi->wait_for_full_frame(unique_name, rfi_id);
            if (!keep)
                break;
            const uint8_t* reject = nullptr;
            if (dtv) {
                reject = dtv->wait_for_full_frame(unique_name, dtv_id);
                if (!reject)
                    break;
            }
            const int32_t* fine = nullptr;
            if (support) {
                fine = reinterpret_cast<const int32_t*>(
                    support->wait_for_full_frame(unique_name, support_id));
                if (!fine)
                    break;
            }
            const uint64_t* pair = nullptr;
            if (stat) {
                pair = reinterpret_cast<const uint64_t*>(
                    stat->wait_for_full_frame(unique_name, stat_id));
                if (!pair)
                    break;
            }
            const auto rm = get_chord_metadata(rfi, rfi_id);
            rm->check_frame_desc(rfi->get_frame_desc<kotekan::GenericNDArray>());
            const auto seq = rm->get_fpga_seq_num();
            const auto rp = rm->get_time_downsampling_fpga();
            // without detector products the RFImask alone gives the frame
            std::vector<std::shared_ptr<chordMetadata>> metas{rm};
            int64_t dp = rp * mask_rows;
            if (dtv) {
                const auto dm = get_chord_metadata(dtv, dtv_id);
                if (!started)
                    ensure_product_desc(dtv, Product::mask, dm->dims,
                                        dm->get_time_downsampling_fpga());
                dm->check_frame_desc(dtv->get_frame_desc<kotekan::GenericNDArray>());
                dp = dm->get_time_downsampling_fpga();
                if (seq != dm->get_fpga_seq_num() || (dm->dims == 2 && dm->dim_scaling[0] != dp))
                    FATAL_ERROR("DtvRfiMask time alignment mismatch");
                if (!dm->has_coarse_freq() || rm->get_coarse_freq() != dm->get_coarse_freq())
                    FATAL_ERROR("DtvRfiMask frequency identity mismatch");
                metas.push_back(dm);
            }
            if (seq < 0 || dp <= 0 || rp <= 0 || rp % 1024 || dp % mask_rows || rp != dp / mask_rows
                || seq > std::numeric_limits<int64_t>::max() - dp)
                FATAL_ERROR("DtvRfiMask time alignment mismatch");
            if (gate && gate_desc->get_extent(0) * gate_desc->get_dimscaling(0) != dp)
                FATAL_ERROR("DtvRfiMask gate rows of {:d} ticks do not cover a frame of {:d}",
                            gate_desc->get_dimscaling(0), dp);
            if (!rm->has_coarse_freq() || rm->get_coarse_freq().size() != size_t(frequencies))
                FATAL_ERROR("DtvRfiMask frequency identity mismatch");
            const auto freq = rm->get_coarse_freq();
            if (std::set<int>(freq.begin(), freq.end()).size() != freq.size())
                FATAL_ERROR("DtvRfiMask duplicate frequency identity");
            for (const auto& meta : metas) {
                if (!meta->has_freq_upchan_factor()
                    || meta->get_freq_upchan_factor() != std::vector<int>(frequencies, 1)
                    || (meta->has_freq_upchan_index()
                        && meta->get_freq_upchan_index() != std::vector<int>(frequencies, 0)))
                    FATAL_ERROR("DtvRfiMask requires un-upchannelized coarse frequencies");
            }
            if (started && (seq != next_seq || dp != period || freq != bound_freq))
                FATAL_ERROR("DtvRfiMask discontinuous time or frequency identity");
            if (!started)
                for (const auto& ids : {permanent, required})
                    for (const int id : ids)
                        if (std::find(freq.begin(), freq.end(), id) == freq.end())
                            FATAL_ERROR("DtvRfiMask threshold frequency ID {:d} is absent", id);
            if (support) {
                const auto sm = get_chord_metadata(support, support_id);
                if (!started)
                    ensure_product_desc(support, Product::support, sm->dims,
                                        sm->get_time_downsampling_fpga());
                sm->check_frame_desc(support->get_frame_desc<kotekan::GenericNDArray>());
                if (sm->get_fpga_seq_num() != seq || sm->get_time_downsampling_fpga() != dp
                    || (sm->dims == 3 && sm->dim_scaling[0] != dp) || !sm->has_coarse_freq()
                    || sm->get_coarse_freq() != freq || !sm->has_freq_upchan_factor()
                    || sm->get_freq_upchan_factor() != std::vector<int>(frequencies, 1)
                    || (sm->has_freq_upchan_index()
                        && sm->get_freq_upchan_index() != std::vector<int>(frequencies, 0)))
                    FATAL_ERROR("DtvRfiMask fine support identity mismatch");
            }
            if (stat) {
                const auto tm = get_chord_metadata(stat, stat_id);
                if (!started)
                    ensure_product_desc(stat, Product::stat, tm->dims,
                                        tm->get_time_downsampling_fpga());
                tm->check_frame_desc(stat->get_frame_desc<kotekan::GenericNDArray>());
                if (tm->get_fpga_seq_num() != seq || tm->get_time_downsampling_fpga() != dp
                    || (tm->dims == 3 && tm->dim_scaling[0] != dp) || !tm->has_coarse_freq()
                    || tm->get_coarse_freq() != freq || !tm->has_freq_upchan_factor()
                    || tm->get_freq_upchan_factor() != std::vector<int>(frequencies, 1)
                    || (tm->has_freq_upchan_index()
                        && tm->get_freq_upchan_index() != std::vector<int>(frequencies, 0)))
                    FATAL_ERROR("DtvRfiMask statistic identity mismatch");
            }
            // the frame's start time is needed only while a switch waits
            const bool enabled =
                enabled_switch.at(enabled_switch.waiting() ? Telescope::instance().to_time_ns(seq)
                                                           : std::numeric_limits<int64_t>::min());
            if (started && enabled != was_enabled)
                WARN("DTV mask {:s} from seq {:d}", enabled ? "on" : "off", seq);
            was_enabled = enabled;
            std::vector<bool> excluded(frequencies);
            for (int f = 0; f < frequencies; ++f) {
                if (reject && reject[f] != 0 && reject[f] != 1)
                    FATAL_ERROR("DtvRfiMask detector decision must be zero or one");
                const bool permanent_freq =
                    std::find(permanent.begin(), permanent.end(), freq[f]) != permanent.end();
                // a row this stage decides must have been tested while the mask is on: a required
                // frequency, a bound channel, and the control with mask_control, unless the
                // frequency is permanently masked
                const auto bound = calibrated.find(freq[f]);
                const bool must_test =
                    std::find(required.begin(), required.end(), freq[f]) != required.end()
                    || (bound != calibrated.end() && (!bound->second || mask_control)
                        && !permanent_freq);
                const auto channel = v3.find(freq[f]);
                if (channel != v3.end()) {
                    // fine decision v3, decided here with the channel's word
                    const uint64_t n_peak = pair[2 * f], d_rho = pair[2 * f + 1];
                    const bool evaluated = !(n_peak == 0 && d_rho == UINT64_MAX);
                    if (enabled && !evaluated && must_test) {
                        if (!gate)
                            FATAL_ERROR("DtvRfiMask required fine threshold was not evaluated for "
                                        "frequency {:d}",
                                        freq[f]);
                        excluded[f] = true;
                        untested_frames->labels({std::to_string(freq[f])}).inc();
                        continue;
                    }
                    const bool decided = !channel->second.control || mask_control;
                    excluded[f] =
                        enabled
                        && ((decided
                             && pilotproxy_v3_keep(n_peak, d_rho, channel->second.word) != 1)
                            || permanent_freq);
                    continue;
                }
                bool invalid = false;
                if (fine) {
                    const int32_t valid = fine[2 * f], count = fine[2 * f + 1];
                    if (!((valid == -1 && count == -1)
                          || ((valid == 0 || valid == 1) && count >= 0 && count <= 256
                              && (valid == 0 || count > 0))))
                        FATAL_ERROR("DtvRfiMask malformed fine support row");
                    if (enabled && valid == -1 && must_test)
                        FATAL_ERROR("DtvRfiMask required fine threshold was not evaluated for "
                                    "frequency {:d}",
                                    freq[f]);
                    invalid = valid == 0;
                }
                excluded[f] = enabled && ((reject && reject[f]) || invalid || permanent_freq);
            }

            if (output) {
                auto* combined = output->wait_for_empty_frame(unique_name, out_id);
                if (!combined)
                    break;
                std::memcpy(combined, keep, rfi->frame_size);
                for (int t = 0; t < mask_rows; ++t)
                    for (int f = 0; f < frequencies; ++f)
                        if (excluded[f])
                            std::memset(combined + (t * frequencies + f) * 128, 0, 128);
                output->allocate_new_metadata_object(out_id);
                const auto om = get_chord_metadata(output, out_id);
                om->deepCopy(rm);
                om->check_frame_desc(output->get_frame_desc<kotekan::GenericNDArray>());
            }
            if (gate) {
                auto* keep_gate = gate->wait_for_empty_frame(unique_name, gate_id);
                if (!keep_gate)
                    break;
                for (int t = 0; t < gate_desc->get_extent(0); ++t)
                    for (int f = 0; f < frequencies; ++f)
                        keep_gate[t * frequencies + f] = excluded[f] ? 0 : 1;
                gate->allocate_new_metadata_object(gate_id);
                const auto gm = get_chord_metadata(gate, gate_id);
                gm->deepCopy(rm);
                gm->set_from_frame_desc(gate_desc);
                gm->set_time_downsampling_fpga(gate_desc->get_dimscaling(0));
                gm->check_frame_desc(gate_desc);
            }
            started = true;
            next_seq = seq + dp;
            period = dp;
            bound_freq = freq;
            rfi->mark_frame_empty(unique_name, rfi_id++);
            if (dtv)
                dtv->mark_frame_empty(unique_name, dtv_id++);
            if (support)
                support->mark_frame_empty(unique_name, support_id++);
            if (stat)
                stat->mark_frame_empty(unique_name, stat_id++);
            if (output)
                output->mark_frame_full(unique_name, out_id++);
            if (gate)
                gate->mark_frame_full(unique_name, gate_id++);
        }
    }

private:
    bool receive_enabled(nlohmann::json& json) {
        // configUpdater passes the config value first, then each POST
        const bool posted = enabled_config_read;
        enabled_config_read = true;
        bool new_enabled;
        int64_t time_ns;
        try {
            new_enabled = json.at("enabled").get<bool>();
            time_ns = json.at("valid_at_time_ns").get<int64_t>();
        } catch (const std::exception& e) {
            WARN("Failed to read update to {:s}: {:s}", enabled_config_path, e.what());
            return false;
        }
        if (new_enabled && !unqualified_reason.empty()) {
            // a refused update stops Kotekan, so a detect-only bundle never masks data
            ERROR("DtvRfiMask: refusing to switch the DTV mask on: the bundle {:s} is "
                  "detect-only: {:s}",
                  pilot_profiles_path, unqualified_reason);
            return false;
        }
        if (!posted) {
            enabled_switch.reset(new_enabled);
            return true;
        }
        // The resolved time goes back into the update, so N2Accumulate keeps it
        time_ns = N2::switch_time_ns(time_ns, N2::current_system_time_ns());
        json["valid_at_time_ns"] = time_ns;
        if (!enabled_switch.post(new_enabled, time_ns)) {
            ERROR("DtvRfiMask: {:d} DTV mask switches already wait; refusing another",
                  N2::SwitchSchedule::max_pending);
            return false;
        }
        INFO("{:s} the DTV mask from the first frame starting at or after {:d} ns",
             new_enabled ? "Enabling" : "Disabling", time_ns);
        return true;
    }

    /// The detector products this stage reads: the mask byte, the fine support pair and the v3
    /// statistic pair, each per frequency.
    enum class Product { mask, support, stat };

    void ensure_product_desc(Buffer* buffer, Product product, size_t rank, int64_t period = 1) {
        std::vector<std::ptrdiff_t> extents{frequencies};
        std::vector<kotekan::Symbol> names{"F"};
        std::vector<std::ptrdiff_t> scalings{1};
        if (product != Product::mask) {
            extents.push_back(2);
            names.push_back("S");
            scalings.push_back(1);
        }
        if (rank == extents.size() + 1) {
            extents.insert(extents.begin(), 1);
            names.insert(names.begin(), "T");
            scalings.insert(scalings.begin(), period);
        } else if (rank != extents.size()) {
            FATAL_ERROR("DtvRfiMask input {:s} has unsupported rank {:d}", buffer->buffer_name,
                        rank);
        }
        if (product == Product::mask)
            buffer->ensure_frame_desc(kotekan::GenericNDArray::describe(kotekan::int8, "dtv_mask",
                                                                        extents, names, scalings));
        else if (product == Product::support)
            buffer->ensure_frame_desc(kotekan::GenericNDArray::describe(
                kotekan::int32, "dtv_fine_support", extents, names, scalings));
        else
            buffer->ensure_frame_desc(kotekan::GenericNDArray::describe(kotekan::uint64, "dtv_stat",
                                                                        extents, names, scalings));
    }

    const int frequencies;
    const int mask_rows;
    Buffer *rfi, *gate, *dtv, *output, *support, *stat;
    const bool mask_control;
    /// Frames of each frequency skipped by the gate because they were not evaluated
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>* untested_frames = nullptr;
    std::shared_ptr<const kotekan::GenericNDArray> gate_desc;
    std::map<int, V3Channel> v3;
    std::map<int, bool> calibrated;
    std::vector<int> permanent, required;
    std::string pilot_profiles_path;
    // empty when the bundle may mask
    std::string unqualified_reason;
    std::string enabled_config_path;
    /// Whether the mask is on, by frame start time
    N2::SwitchSchedule enabled_switch{true};
    // whether receive_enabled has had the config value, so later calls are POSTs
    bool enabled_config_read = false;
};

REGISTER_KOTEKAN_STAGE(DtvRfiMask);
