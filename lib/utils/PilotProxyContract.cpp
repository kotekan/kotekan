#include "PilotProxyContract.hpp"

#include "fmt.hpp" // for format

#include <utility> // for pair

using nlohmann::json;

namespace {

/// The value at pointer in a bundle file, or null when absent.
json field(const json& file, const json::json_pointer& pointer) {
    return file.contains(pointer) ? file.at(pointer) : json();
}

/// Return how the three files disagree at pointer, or "" when each holds the same value.
std::string compare_files(const json& contract, const json& pilot_profiles,
                          const json& weights_manifest, const std::string& pointer) {
    const json::json_pointer at(pointer);
    const json values[] = {field(contract, at), field(pilot_profiles, at),
                           field(weights_manifest, at)};
    if (!values[0].is_null() && values[0] == values[1] && values[0] == values[2])
        return "";
    return fmt::format("{:s}: detector_contract.json has {:s}, pilot_profiles.json {:s}, "
                       "weights.manifest.json {:s}",
                       pointer.substr(1), values[0].dump(), values[1].dump(), values[2].dump());
}

/// The coordinate system of raw-input weights and of the input they need.
constexpr const char* raw_input = "raw_input_frequency_coordinate";

} // namespace

std::string pilotproxy_contract_mismatch(const json& contract, const json& pilot_profiles,
                                         const json& weights_manifest,
                                         const PilotProxyKernelSpecs& kernel) {
    if (!contract.is_object() || !pilot_profiles.is_object() || !weights_manifest.is_object())
        return "detector_contract.json, pilot_profiles.json and weights.manifest.json must each "
               "be a JSON object";

    // detector geometry
    const std::pair<const char*, int> geometry[] = {
        {"detector_window_samples", kernel.window_samples},
        {"num_weight_terms", kernel.weight_terms},
        {"sample_bits_per_component", kernel.sample_bits},
        {"reference_offset_bins", kernel.reference_offset_bins}};
    for (const auto& [name, built] : geometry) {
        const json stated = field(contract, json::json_pointer(std::string("/") + name));
        if (stated != json(built))
            return fmt::format(
                "{:s}: detector_contract.json has {:s}, the kernel was built for {:d}", name,
                stated.dump(), built);
    }
    const json shape = field(weights_manifest, json::json_pointer("/weight_profile_shape"));
    if (shape != json::array({kernel.weight_terms, kernel.window_samples}))
        return fmt::format("weight_profile_shape: weights.manifest.json has {:s}, the kernel was "
                           "built for [{:d}, {:d}]",
                           shape.dump(), kernel.weight_terms, kernel.window_samples);

    // coordinate systems and window reversal
    for (const char* pointer :
         {"/weight_coordinate_system", "/input_coordinate_system",
          "/input_preprocessing/time_reverse_detector_windows_before_kernel"}) {
        const std::string mismatch =
            compare_files(contract, pilot_profiles, weights_manifest, pointer);
        if (!mismatch.empty())
            return mismatch;
    }
    // raw-input weights need raw input in its own time order, and every other weight
    // coordinate normalized input
    const json weight = contract.at("weight_coordinate_system"),
               input = contract.at("input_coordinate_system");
    if ((weight == raw_input) != (input == raw_input))
        return fmt::format("input_coordinate_system: {:s} does not suit weight_coordinate_system "
                           "{:s}",
                           input.dump(), weight.dump());
    const json reverse = field(
        contract,
        json::json_pointer("/input_preprocessing/time_reverse_detector_windows_before_kernel"));
    if (weight == raw_input && reverse != false)
        return "time_reverse_detector_windows_before_kernel: raw_input_frequency_coordinate "
               "weights take no time reversal";

    // fixed words
    for (const auto& row : pilot_profiles.value("profiles", json::array())) {
        const json word = field(row, json::json_pointer("/fine_calibration/cfar_multiplier_q16"));
        const json fixed =
            field(row, json::json_pointer("/fine_calibration/provenance/fixed_word/word_q16"));
        if (fixed.is_null())
            continue;
        const json channel = field(row, json::json_pointer("/physical_channel"));
        if (fixed != word)
            return fmt::format("fixed_word: physical channel {:s} has word_q16 {:s} but "
                               "cfar_multiplier_q16 {:s}",
                               channel.dump(), fixed.dump(), word.dump());
        // the fixed word is the channel's only word
        if (!field(row, json::json_pointer("/fine_calibration/power_limit_multiplier_q16"))
                 .is_null())
            return fmt::format("fixed_word: physical channel {:s} also has a "
                               "power_limit_multiplier_q16",
                               channel.dump());
    }
    return "";
}
