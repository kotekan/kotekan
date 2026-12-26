/**
 * @file
 * @brief Consistency of a PilotProxy runtime bundle with itself and with the compiled kernel.
 */
#ifndef PILOTPROXY_CONTRACT_HPP
#define PILOTPROXY_CONTRACT_HPP

#include "json.hpp" // for json

#include <string> // for string

/// The geometry the PilotProxy kernel was built for (PilotProxy_GetSpecs).
struct PilotProxyKernelSpecs {
    int window_samples = 0;
    int weight_terms = 0;
    int sample_bits = 0;
    int reference_offset_bins = 0;
};

/**
 * @brief Return how a runtime bundle contradicts itself or the kernel, or "" when it does not.
 *
 * Compares detector_contract.json with the kernel geometry, the manifest's weight profile
 * shape with the kernel, the weight and input coordinate systems and the detector-window
 * time reversal across detector_contract.json, pilot_profiles.json and
 * weights.manifest.json, and the input coordinate system with the one the weight coordinate
 * system needs (raw_input_frequency_coordinate for both, without time reversal, or neither,
 * as in the PilotProxy validator). A profile with a
 * fixed_word record must have that word as its cfar_multiplier_q16 and no
 * power_limit_multiplier_q16. The message names the field. The file digests do not cover
 * these: a bundle can be rehashed after an inconsistent edit.
 */
std::string pilotproxy_contract_mismatch(const nlohmann::json& contract,
                                         const nlohmann::json& pilot_profiles,
                                         const nlohmann::json& weights_manifest,
                                         const PilotProxyKernelSpecs& kernel);

#endif
