// Boost tests for the bundle consistency check of cudaPilotProxyDetector

#define BOOST_TEST_MODULE "test_pilotproxy_contract"

#include "PilotProxyContract.hpp"

#include <boost/test/included/unit_test.hpp>
#include <fstream>
#include <string>

using nlohmann::json;

namespace {

struct Bundle {
    json contract, profiles, manifest;
    PilotProxyKernelSpecs kernel;

    std::string mismatch() const {
        return pilotproxy_contract_mismatch(contract, profiles, manifest, kernel);
    }
};

json read(const std::string& path) {
    std::ifstream file(path);
    BOOST_REQUIRE_MESSAGE(file, "cannot open " + path);
    return json::parse(file);
}

/// An installed bundle, with the geometry of the kernel built for its window length.
Bundle installed(const std::string& name, int window_samples) {
    const std::string dir = std::string(BUNDLE_DIR) + "/" + name + "/";
    return {read(dir + "detector_contract.json"),
            read(dir + "pilot_profiles.json"),
            read(dir + "weights.manifest.json"),
            {window_samples, 3, 4, 2}};
}

const char* const pathfinder = "chord/dtv_bundles/pathfinder-p1-sweep-75ba842d";

void check_refused(const Bundle& bundle, const std::string& field) {
    const std::string mismatch = bundle.mismatch();
    BOOST_CHECK_MESSAGE(mismatch.find(field) != std::string::npos,
                        "expected a refusal naming " + field + ", got: " + mismatch);
}

} // namespace

BOOST_AUTO_TEST_CASE(installed_bundles_are_consistent) {
    BOOST_CHECK_EQUAL(installed(pathfinder, 64).mismatch(), "");
    BOOST_CHECK_EQUAL(installed("chord/dtv_bundles/pathfinder-run1-day1-ef14658c", 64).mismatch(),
                      "");
}

BOOST_AUTO_TEST_CASE(detector_geometry_must_match_the_kernel) {
    // a CHORD bundle on the kernel built for CHIME's 128-sample windows
    check_refused(installed(pathfinder, 128), "detector_window_samples");
}

BOOST_AUTO_TEST_CASE(coordinate_systems_must_agree) {
    for (const char* name : {"weight_coordinate_system", "input_coordinate_system"}) {
        Bundle b = installed(pathfinder, 64);
        b.profiles[name] = "raw_input";
        check_refused(b, name);
        Bundle missing = installed(pathfinder, 64);
        missing.manifest.erase(name);
        check_refused(missing, name);
    }
}

BOOST_AUTO_TEST_CASE(input_coordinates_must_suit_the_weights) {
    // the three files agree, but raw-input weights would read normalized input
    Bundle b = installed(pathfinder, 64);
    for (json* file : {&b.contract, &b.profiles, &b.manifest})
        (*file)["weight_coordinate_system"] = "raw_input_frequency_coordinate";
    check_refused(b, "input_coordinate_system");
    for (json* file : {&b.contract, &b.profiles, &b.manifest})
        (*file)["input_coordinate_system"] = "raw_input_frequency_coordinate";
    // raw input is read in its own time order
    check_refused(b, "time_reverse_detector_windows_before_kernel");
    for (json* file : {&b.contract, &b.profiles, &b.manifest})
        (*file)["input_preprocessing"]["time_reverse_detector_windows_before_kernel"] = false;
    BOOST_CHECK_EQUAL(b.mismatch(), "");
}
