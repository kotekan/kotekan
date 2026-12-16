#define BOOST_TEST_MODULE "test_N2Accumulate"

#include "Config.hpp"
#include "N2Accumulate.hpp"
#include "N2FrameDesc.hpp"
#include "N2Metadata.hpp"
#include "NDArray.hpp"
#include "Telescope.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "configUpdater.hpp"
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadata.hpp"
#include "prometheusMetrics.hpp"

#include "json.hpp"

#include <boost/test/included/unit_test.hpp>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace kotekan;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

static void check_without_pointing(bool do_fringestop, bool enabled, int64_t valid_at_time_ns,
                                   const std::string& expected_error) {
    json cfg;
    cfg["log_level"] = "WARN";
    cfg["num_polarizations"] = 2;
    cfg["num_dishes"] = 32;
    cfg["gps_time"] = {{"frame0_nano", 1'760'000'000'000'000'000LL}};
    // No dish_coelev_deg, so the phase center is not set.
    cfg["telescope"] = {{"name", "CHORDTelescope"},
                        {"dish_grid_size_x", 32},
                        {"dish_grid_size_y", 1},
                        {"dish_inputs", json::array()},
                        {"require_gps", false}};

    json fringestop;
    fringestop["kotekan_update_endpoint"] = "json";
    fringestop["enabled"] = enabled;
    fringestop["valid_at_time_ns"] = valid_at_time_ns;
    cfg["fringestop_enabled"] = fringestop;

    const std::map<std::string, std::shared_ptr<const FrameDesc>> descs = {
        {"in_buf", GenericNDArray::describe(
                       kotekan::int32, "n2k_correlation", {2, 1, 10, 16, 16, 2},
                       {"Tc", "F", "DPhi", "DPlo1", "DPlo2", "C"}, {128, 1, 16, 1, 1, 1})},
        {"in_counts_buf",
         GenericNDArray::describe(kotekan::int32, "n2k_counts", {2, 1, 1, 8, 8},
                                  {"Tc", "F", "D8Phi", "D8Plo1", "D8Plo2"}, {128, 1, 64, 8, 8})},
        {"in_rficounts_buf",
         GenericNDArray::describe(kotekan::int32, "RFImask_counts", {2, 1}, {"Tc", "F"}, {128, 1})},
        {"in_plcounts_buf", GenericNDArray::describe(kotekan::int32, "pl_lost_counts_scalar",
                                                     {2, 1}, {"Tc", "F"}, {128, 1})},
        {"in_rfiframemask_buf",
         GenericNDArray::describe(kotekan::uint8, "RFIFrameMask", {2, 1}, {"Tc", "F"}, {128, 1})},
        {"out_buf", std::make_shared<N2FrameDesc>(64, 0, 2080, N2Layout::FullUpperTri)}};
    json stage;
    stage["kotekan_stage"] = "N2Accumulate";
    stage["log_level"] = "WARN";
    stage["cpu_affinity"] = std::vector<int>{0};
    stage["num_freq_per_n2k_frame"] = 1;
    stage["packet_loss_is_scalar"] = true;
    stage["samples_per_data_set"] = 256;
    stage["sub_integration_ntime"] = 128;
    stage["num_subintegrations_per_bin"] = 2;
    stage["do_fringestop"] = do_fringestop;
    stage["variance_mode"] = "EvenOddPosDef";
    stage["fringestop_updatable_config"] = "/fringestop_enabled";
    for (const auto& [name, desc] : descs)
        stage[name] = name;
    cfg["accumulate"] = stage;

    Config conf;
    conf.update_config(cfg);
    configUpdater::instance().apply_config(conf);
    Telescope::instance(conf);
    BOOST_REQUIRE(!Telescope::instance().phase_center_is_set());

    auto pool =
        metadataPool::create(2 * descs.size(), sizeof(N2Metadata), "test_pool", "N2Metadata");
    std::vector<std::unique_ptr<Buffer>> bufs;
    bufferContainer bc;
    for (const auto& [name, desc] : descs) {
        bufs.push_back(std::make_unique<Buffer>(2, desc->get_byte_size(), pool, name,
                                                name == "out_buf" ? "N2" : "ndarray", 0, false,
                                                false, std::vector<int>{}, true));
        bufs.back()->ensure_frame_desc(desc);
        bc.add_buffer(name, bufs.back().get());
    }

    if (expected_error.empty()) {
        BOOST_CHECK_NO_THROW(N2Accumulate(conf, "/accumulate", bc));
    } else {
        BOOST_CHECK_EXCEPTION(
            N2Accumulate(conf, "/accumulate", bc), FatalError, [&](const FatalError& e) {
                return std::string(e.what()).find(expected_error) != std::string::npos;
            });
    }
    configUpdater::instance().reset();
    prometheus::Metrics::instance().remove_stage_metrics("/accumulate");
}

BOOST_AUTO_TEST_CASE(_fringestop_update_needs_phase_center) {
    check_without_pointing(false, true, 0, "Cannot enable fringestopping");
}

BOOST_AUTO_TEST_CASE(_fringestop_disable_without_phase_center) {
    // A disable at startup overrides do_fringestop. A later one leaves earlier bins enabled.
    check_without_pointing(true, false, 0, "");
    check_without_pointing(true, false, 1'760'000'005'120'000'000LL, "do_fringestop is set");
}
