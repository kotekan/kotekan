// Boost tests for the DTV gate: DtvRfiMask writes it and N2Accumulate skips by it

#define BOOST_TEST_MODULE "test_dtv_gate"

#include "CHIMETelescope.hpp"
#include "Config.hpp"
#include "N2FrameDesc.hpp"
#include "N2FrameView.hpp"
#include "N2Metadata.hpp"
#include "NDArray.hpp"
#include "StageFactory.hpp"
#include "Telescope.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "chordMetadata.hpp"
#include "configUpdater.hpp"
#include "kotekanLoggingFixture.hpp"
#include "prometheusMetrics.hpp"

#include <boost/test/included/unit_test.hpp>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

namespace {

const uint64_t not_evaluated = std::numeric_limits<uint64_t>::max();

/// Telescope and timing shared by every config here.
nlohmann::json base_config() {
    return {{"cpu_affinity", {0}},
            {"log_level", "ERROR"},
            {"num_polarizations", 2},
            {"num_dishes", 32},
            {"telescope",
             {{"name", "CHIMETelescope"},
              {"sampling_rate_MHz", 800.0},
              {"fft_length", 2048},
              {"nyquist_zone", 2},
              {"inst_lat", 50.0},
              {"inst_long", -120.0}}},
            {"gps_time", {{"frame0_nano", 1'700'000'000'000'000'000}}}};
}

Buffer* make_buffer(std::vector<std::unique_ptr<Buffer>>& owned, int frames, size_t size,
                    std::shared_ptr<metadataPool> pool, const std::string& name,
                    const std::string& type = "standard") {
    owned.emplace_back(std::make_unique<Buffer>(frames, size, pool, name, type, 0, false, false,
                                                std::vector<int>{}, true));
    return owned.back().get();
}

/// Start a frame at seq, with a fresh metadata object.
std::shared_ptr<chordMetadata> start_frame(Buffer* buffer, int index, int64_t seq, int64_t period,
                                           const std::vector<int>& freq) {
    BOOST_REQUIRE(buffer->wait_for_empty_frame("test", index));
    buffer->allocate_new_metadata_object(index);
    auto meta = get_chord_metadata(buffer, index);
    meta->set_from_frame_desc(buffer->get_frame_desc<kotekan::GenericNDArray>());
    meta->set_fpga_seq_num(seq);
    meta->set_time_downsampling_fpga(period);
    meta->set_coarse_freq(freq);
    meta->set_freq_upchan_factor(std::vector<int>(freq.size(), 1));
    return meta;
}

void stop_stage(std::unique_ptr<kotekan::Stage>& stage) {
    if (!stage)
        return;
    stage->stop();
    stage->join();
    kotekan::prometheus::Metrics::instance().remove_stage_metrics(stage->get_unique_name());
}

/// Wait up to 5 s for a full frame.
uint8_t* wait_full(Buffer* buffer, int index) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (buffer->get_num_full_frames() == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    BOOST_REQUIRE_GT(buffer->get_num_full_frames(), 0);
    return buffer->wait_for_full_frame("test", index);
}

/// A qualified fine_decision_v3 bundle: 10 with word 1, 11 with a power-limit word of 4, and 13
/// as the control.
std::string write_v3_profiles() {
    const nlohmann::json provenance = {
        {"mask_qualification",
         {{"test_report_sha256", std::string(64, 'a')}, {"reviewer", "test"}}}};
    nlohmann::json profiles = nlohmann::json::array();
    for (const auto& [id, channel, words] : std::vector<std::tuple<int, int, nlohmann::json>>{
             {10, 20, {{"cfar_multiplier_q16", 65536}}},
             {11, 21, {{"cfar_multiplier_q16", 65536}, {"power_limit_multiplier_q16", 4 * 65536}}},
             {13, 37, {{"cfar_multiplier_q16", 65536}}}}) {
        nlohmann::json calibration = {{"status", channel == 37 ? "control" : "calibrated"},
                                      {"decision_version", "fine_decision_v3"},
                                      {"provenance", provenance}};
        calibration.update(words);
        profiles.push_back({{"physical_channel", channel},
                            {"receiver_channel_id", id},
                            {"fine_calibration", calibration}});
    }
    const std::string path = "/tmp/test_dtv_gate_" + std::to_string(getpid()) + ".json";
    std::ofstream(path) << nlohmann::json({{"profiles", profiles}}).dump();
    return path;
}

/// DtvRfiMask frames span 8 RFImask rows of 4096 ticks; the gate has 2 rows of 16384.
constexpr int samples = 8192;
constexpr int64_t frame_ticks = 32768, sub = 16384;

/// DtvRfiMask in gate mode, with or without the detector products.
struct GatePipeline {
    const int F;
    const std::vector<int> freq;
    const bool detector;
    kotekan::Config config;
    std::shared_ptr<metadataPool> pool;
    std::vector<std::unique_ptr<Buffer>> owned;
    Buffer *rfi, *dtv, *stat, *gate;
    kotekan::bufferContainer buffers;
    std::unique_ptr<kotekan::Stage> stage;
    std::string profiles_path;

    GatePipeline(bool detector, bool with_output = false,
                 const nlohmann::json& settings = nlohmann::json::object(), bool enabled = true,
                 std::vector<int> freq_ = {10, 11, 12, 13}) :
        F(freq_.size()), freq(freq_), detector(detector),
        pool(metadataPool::create(64, sizeof(chordMetadata), "pool", "chordMetadata")) {
        chordMetadata metadata;
        rfi = make_buffer(owned, 2, samples / 8 * F, pool, "rfi");
        dtv = make_buffer(owned, 2, F, pool, "dtv");
        stat = make_buffer(owned, 2, F * 2 * sizeof(uint64_t), pool, "stat");
        gate = make_buffer(owned, 4, 2 * F, pool, "gate");
        nlohmann::json cfg = base_config();
        cfg["num_local_freq"] = F;
        cfg["num_times"] = samples;
        cfg["gate"] = {{"rfi_buf", "rfi"}, {"out_dtv_gate_buf", "gate"}};
        if (detector) {
            profiles_path = write_v3_profiles();
            cfg["gate"].update({{"pilot_profiles_path", profiles_path},
                                {"dtv_buf", "dtv"},
                                {"stat_buf", "stat"},
                                {"permanent_mask_freq_ids", {12}}});
        }
        if (with_output)
            cfg["gate"]["out_buf"] = "rfi";
        if (!enabled) {
            cfg["dtv_mask_enabled"] = {
                {"kotekan_update_endpoint", "json"}, {"enabled", false}, {"valid_at_time_ns", 0}};
            cfg["gate"]["enabled_updatable_config"] = "/dtv_mask_enabled";
        }
        cfg["gate"].update(settings);
        config.update_config(cfg);
        if (!enabled)
            kotekan::configUpdater::instance().apply_config(config);
        const auto rfi_desc =
            kotekan::GenericNDArray::describe(kotekan::uint1x8, "RFImask", {samples / 1024, F, 128},
                                              {"T8hi128", "F", "T8lo128"}, {1024, 1, 8});
        rfi->ensure_frame_desc(rfi_desc);
        dtv->ensure_frame_desc(
            kotekan::GenericNDArray::describe(kotekan::int8, "dtv_mask", {F}, {"F"}, {1}));
        stat->ensure_frame_desc(kotekan::GenericNDArray::describe(kotekan::uint64, "dtv_stat",
                                                                  {F, 2}, {"F", "S"}, {1, 1}));
        gate->ensure_frame_desc(kotekan::GenericNDArray::describe(kotekan::uint8, "dtv_gate",
                                                                  {2, F}, {"Tc", "F"}, {sub, 1}));
        for (auto& b : owned)
            buffers.add_buffer(b->buffer_name, b.get());
        for (auto* b : {rfi, dtv, stat})
            b->register_producer("test");
        gate->register_consumer("test");
        auto makers = kotekan::StageFactoryRegistry::get_registered_stages();
        stage.reset(makers.at("DtvRfiMask")->create(config, "/gate", buffers));
    }

    ~GatePipeline() {
        for (auto& b : owned)
            b->send_shutdown_signal();
        stop_stage(stage);
        if (!profiles_path.empty())
            std::remove(profiles_path.c_str());
    }

    /// Give the stage one frame: an RFImask of 0x5a and, with the detector, the pairs.
    void fill(int index, const std::vector<uint64_t>& pairs = {},
              const std::vector<uint8_t>& bytes = {}) {
        const int slot = index % 2;
        const int64_t seq = (int64_t(1) << 34) + index * frame_ticks;
        start_frame(rfi, slot, seq, 4096, freq);
        std::memset(rfi->frames[slot], 0x5a, rfi->frame_size);
        if (detector) {
            start_frame(dtv, slot, seq, frame_ticks, freq);
            start_frame(stat, slot, seq, frame_ticks, freq);
            std::vector<uint8_t> b = bytes.empty() ? std::vector<uint8_t>(F, 0) : bytes;
            std::memcpy(dtv->frames[slot], b.data(), F);
            std::memcpy(stat->frames[slot], pairs.data(), F * 2 * sizeof(uint64_t));
            dtv->mark_frame_full("test", slot);
            stat->mark_frame_full("test", slot);
        }
        rfi->mark_frame_full("test", slot);
    }

    /// Return the gate byte of each frequency, checking both rows agree and the metadata.
    std::vector<int> keep(int index) {
        const int slot = index % 4;
        const uint8_t* data = wait_full(gate, slot);
        BOOST_REQUIRE(data);
        std::vector<int> result(data, data + F);
        for (int f = 0; f < F; ++f)
            BOOST_CHECK_EQUAL(data[F + f], data[f]);
        const auto meta = get_chord_metadata(gate, slot);
        BOOST_CHECK_EQUAL(meta->get_fpga_seq_num(), (int64_t(1) << 34) + index * frame_ticks);
        BOOST_CHECK_EQUAL(meta->get_time_downsampling_fpga(), sub);
        BOOST_CHECK(meta->get_coarse_freq() == freq);
        BOOST_CHECK_EQUAL(meta->get_name(), "dtv_gate");
        BOOST_CHECK_EQUAL(meta->dims, 2);
        gate->mark_frame_empty("test", slot);
        return result;
    }
};

} // namespace

BOOST_AUTO_TEST_CASE(gate_writes_the_v3_decision) {
    for (const bool mask_control : {false, true}) {
        GatePipeline p(true, false, {{"mask_control", mask_control}});
        p.stage->start();
        // 10: 3/2 above its word 1; 11: 3/1 below its word 4; 12: permanent; 13: the control
        p.fill(0, {3, 2, 3, 1, 0, not_evaluated, 100, 1});
        BOOST_CHECK(p.keep(0) == std::vector<int>({0, 1, 0, mask_control ? 0 : 1}));
        // at the boundary the frame is kept; d_rho = 0 has no decision and is skipped
        p.fill(1, {1, 1, 0, 0, 0, not_evaluated, 1, 1});
        BOOST_CHECK(p.keep(1) == std::vector<int>({1, 0, 0, 1}));
    }
}

BOOST_AUTO_TEST_CASE(gate_without_detector_keeps_everything) {
    // a node with no detector: no bundle and no detector products
    GatePipeline p(false);
    p.stage->start();
    for (int k = 0; k < 6; ++k) {
        p.fill(k);
        BOOST_CHECK(p.keep(k) == std::vector<int>(4, 1));
    }
}

BOOST_AUTO_TEST_CASE(gate_is_all_one_while_the_mask_is_off) {
    GatePipeline p(true, false, {{"mask_control", true}}, false);
    p.stage->start();
    // every row would be skipped with the mask on, 11 because it was not evaluated
    p.fill(0, {3, 2, 0, not_evaluated, 0, not_evaluated, 100, 1});
    BOOST_CHECK(p.keep(0) == std::vector<int>(4, 1));
}

BOOST_AUTO_TEST_CASE(gate_skips_an_untested_frame) {
    GatePipeline p(true);
    p.stage->start();
    // 10 must be evaluated: the gate skips it and counts it rather than stopping
    p.fill(0, {0, not_evaluated, 3, 1, 0, not_evaluated, 0, not_evaluated});
    BOOST_CHECK(p.keep(0) == std::vector<int>({0, 1, 0, 1}));
    p.fill(1, {1, 1, 3, 1, 0, not_evaluated, 0, not_evaluated});
    BOOST_CHECK(p.keep(1) == std::vector<int>({1, 1, 0, 1}));
    const std::string metrics = kotekan::prometheus::Metrics::instance().serialize();
    BOOST_CHECK(metrics.find("kotekan_dtvrfimask_untested_frames_total{stage_name=\"/gate\","
                             "freq_id=\"10\"} 1\n")
                != std::string::npos);
}

BOOST_AUTO_TEST_CASE(gate_replaces_the_combined_mask) {
    // the correlator reads the RFImask itself, so the stage writes no combined mask
    BOOST_CHECK_THROW(GatePipeline(false, true), FatalError);
}

BOOST_AUTO_TEST_CASE(gate_shape_must_cover_the_frame) {
    // gate rows that do not add up to the frame
    GatePipeline p(false, false, nlohmann::json::object(), true, {10, 11});
    p.fill(0);
    get_chord_metadata(p.rfi, 0)->set_time_downsampling_fpga(2048);
    BOOST_CHECK_THROW(p.stage->main_thread(), FatalError);
}

BOOST_AUTO_TEST_CASE(gate_with_detector_needs_a_v3_bundle) {
    // 10 is 3/2, above its word 1: the bundle vetoes it
    {
        GatePipeline p(true);
        p.stage->start();
        p.fill(0, {3, 2, 3, 1, 0, not_evaluated, 0, not_evaluated});
        BOOST_CHECK(p.keep(0) == std::vector<int>({0, 1, 0, 1}));
    }
    // a qualified bundle without a fine_decision_v3 channel
    const std::string legacy = "/tmp/test_dtv_gate_legacy_" + std::to_string(getpid()) + ".json";
    std::ofstream(legacy) << nlohmann::json(
        {{"profiles",
          {{{"physical_channel", 20},
            {"receiver_channel_id", 10},
            {"fine_calibration",
             {{"status", "calibrated"},
              {"decision_version", "fine_decision_v1"},
              {"cfar_multiplier_q16", 65536},
              {"provenance",
               {{"mask_qualification",
                 {{"test_report_sha256", std::string(64, 'a')}, {"reviewer", "test"}}}}}}}}}}});
    // With the detector products connected, a blank, missing or non-v3 bundle stops the stage
    // at startup, whether the mask is always on or starts off and could be switched on later.
    for (const std::string& path : {std::string(), std::string("/nonexistent.json"), legacy})
        for (const bool enabled : {true, false}) {
            BOOST_CHECK_THROW(GatePipeline(true, false, {{"pilot_profiles_path", path}}, enabled),
                              FatalError);
            // the stage was not built, so nothing else removes its metrics
            kotekan::prometheus::Metrics::instance().remove_stage_metrics("/gate");
        }
    std::remove(legacy.c_str());
    // the fixture wrote its own bundle before the stage refused to start
    std::remove(("/tmp/test_dtv_gate_" + std::to_string(getpid()) + ".json").c_str());
}

BOOST_AUTO_TEST_CASE(gate_refuses_a_statistic_on_another_fine_grid) {
    // same coarse IDs and valid pairs, but the statistic is on an upchannelized grid
    for (const bool factor : {true, false}) {
        GatePipeline p(true);
        p.fill(0, {3, 2, 3, 1, 0, not_evaluated, 0, not_evaluated});
        auto meta = get_chord_metadata(p.stat, 0);
        if (factor) {
            meta->set_freq_upchan_factor({2, 2, 2, 2});
            meta->set_freq_upchan_index({0, 1, 0, 1});
        } else {
            meta->set_freq_upchan_index({1, 0, 0, 0});
        }
        BOOST_CHECK_THROW(p.stage->main_thread(), FatalError);
        BOOST_CHECK_EQUAL(p.gate->get_num_full_frames(), 0);
    }
}

namespace {

/// N2Accumulate on two frequencies with two sub-integrations per frame and two frames per bin,
/// with or without the gate input.
struct AccumPipeline {
    static constexpr int F = 2, nt = 2, elements = 64, frames = 4;
    static constexpr int corr_size = nt * F * 10 * 16 * 16 * 2, counts_size = nt * F * 8 * 8;
    const std::vector<int> freq = {10, 11};
    const std::string name;
    kotekan::Config config;
    std::shared_ptr<metadataPool> pool, n2_pool;
    std::vector<std::unique_ptr<Buffer>> owned;
    Buffer *corr, *counts, *rficounts, *plcounts, *framemask, *gate, *vis;
    kotekan::bufferContainer buffers;
    std::unique_ptr<kotekan::Stage> stage;

    /// With gate_producer, the gate buffer is left for another stage to fill.
    AccumPipeline(const std::string& name, bool with_gate, const std::string& variance_mode,
                  bool gate_producer = true, const char* gate_name = "dtv_gate") :
        name(name),
        pool(metadataPool::create(64, sizeof(chordMetadata), name + "pool", "chordMetadata")),
        n2_pool(metadataPool::create(16, sizeof(N2Metadata), name + "n2_pool", "N2Metadata")) {
        chordMetadata chord_metadata;
        N2Metadata n2_metadata;
        corr = make_buffer(owned, frames, corr_size * sizeof(int32_t), pool, name + "corr");
        counts = make_buffer(owned, frames, counts_size * sizeof(int32_t), pool, name + "counts");
        rficounts = make_buffer(owned, frames, nt * F * sizeof(int32_t), pool, name + "rficounts");
        plcounts = make_buffer(owned, frames, nt * F * sizeof(int32_t), pool, name + "plcounts");
        framemask = make_buffer(owned, frames, nt * F, pool, name + "framemask");
        gate = make_buffer(owned, frames, nt * F, pool, name + "gate");
        vis = make_buffer(
            owned, 8,
            kotekan::N2FrameDesc::calculate_frame_size(
                elements, 0, kotekan::N2FrameDesc::get_num_prod(elements, N2Layout::FullUpperTri)),
            n2_pool, name + "vis", "N2");
        nlohmann::json cfg = base_config();
        cfg[name] = {{"num_freq_per_n2k_frame", F},
                     {"num_subintegrations_per_bin", 2 * nt},
                     {"packet_loss_is_scalar", true},
                     {"samples_per_data_set", nt * sub},
                     {"sub_integration_ntime", sub},
                     {"variance_mode", variance_mode},
                     {"input_order", "CHIMEBeamformer"},
                     {"in_buf", name + "corr"},
                     {"in_counts_buf", name + "counts"},
                     {"in_rficounts_buf", name + "rficounts"},
                     {"in_plcounts_buf", name + "plcounts"},
                     {"in_rfiframemask_buf", name + "framemask"},
                     {"out_buf", name + "vis"}};
        if (with_gate)
            cfg[name]["in_dtv_gate_buf"] = name + "gate";
        config.update_config(cfg);
        Telescope::instance(config);
        BOOST_REQUIRE(dynamic_cast<const CHIMETelescope*>(&Telescope::instance()));
        corr->ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::int32, "n2k_correlation", {nt, F, 10, 16, 16, 2},
            {"Tc", "F", "DPhi", "DPlo1", "DPlo2", "C"}, {sub, 1, 16, 1, 1, 1}));
        counts->ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::int32, "n2k_counts", {nt, F, 1, 8, 8},
            {"Tc", "F", "D8Phi", "D8Plo1", "D8Plo2"}, {sub, 1, 64, 8, 8}));
        rficounts->ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::int32, "RFImask_counts", {nt, F}, {"Tc", "F"}, {sub, 1}));
        plcounts->ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::int32, "pl_lost_counts_scalar", {nt, F}, {"Tc", "F"}, {sub, 1}));
        framemask->ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::uint8, "RFIFrameMask", {nt, F}, {"Tc", "F"}, {sub, 1}));
        gate->ensure_frame_desc(kotekan::GenericNDArray::describe(kotekan::uint8, gate_name,
                                                                  {nt, F}, {"Tc", "F"}, {sub, 1}));
        vis->ensure_frame_desc(std::make_shared<kotekan::N2FrameDesc>(
            elements, 0, kotekan::N2FrameDesc::get_num_prod(elements, N2Layout::FullUpperTri),
            N2Layout::FullUpperTri));
        for (auto& b : owned)
            buffers.add_buffer(b->buffer_name, b.get());
        for (auto* b : {corr, counts, rficounts, plcounts, framemask})
            b->register_producer("test");
        if (gate_producer)
            gate->register_producer("test");
        vis->register_consumer("test");
    }

    void create() {
        auto makers = kotekan::StageFactoryRegistry::get_registered_stages();
        stage.reset(makers.at("N2Accumulate")->create(config, "/" + name, buffers));
    }

    ~AccumPipeline() {
        for (auto& b : owned)
            b->send_shutdown_signal();
        stop_stage(stage);
    }

    static int32_t pl_count(int k, int t, int f) {
        return (3 * k + 5 * t + 7 * f) % 4;
    }

    /// Give one frame of random data from seed k, the RFI frame mask and, with gate_bytes, the
    /// gate. The data depend only on k.
    void fill(int k, const std::vector<uint8_t>& mask_bytes, const std::vector<uint8_t>& gate_bytes,
              int64_t seq = -1) {
        if (seq < 0)
            seq = k * nt * sub;
        const int slot = k % frames;
        std::mt19937 rng(k);
        std::uniform_int_distribution<int32_t> value(-1000, 1000);
        start_frame(corr, slot, seq, sub, freq);
        auto* c = reinterpret_cast<int32_t*>(corr->frames[slot]);
        for (int i = 0; i < corr_size; ++i)
            c[i] = value(rng);
        start_frame(counts, slot, seq, sub, freq);
        start_frame(rficounts, slot, seq, sub, freq);
        start_frame(plcounts, slot, seq, sub, freq);
        auto* n = reinterpret_cast<int32_t*>(counts->frames[slot]);
        auto* r = reinterpret_cast<int32_t*>(rficounts->frames[slot]);
        auto* l = reinterpret_cast<int32_t*>(plcounts->frames[slot]);
        for (int t = 0; t < nt; ++t)
            for (int f = 0; f < F; ++f) {
                const int32_t pl = pl_count(k, t, f), rfi = (k + t + f) % 3;
                l[t * F + f] = pl;
                r[t * F + f] = rfi;
                for (int j = 0; j < 64; ++j)
                    n[(t * F + f) * 64 + j] = sub - pl - rfi;
            }
        auto mm = start_frame(framemask, slot, seq, sub, freq);
        mm->set_rfi_frame_excision_enabled(true);
        mm->set_rfi_frame_excision_thresholds({{3.0f, 0.1f}});
        std::memcpy(framemask->frames[slot], mask_bytes.data(), nt * F);
        for (auto* b : {corr, counts, rficounts, plcounts, framemask})
            b->mark_frame_full("test", slot);
        if (!gate_bytes.empty()) {
            start_frame(gate, slot, seq, sub, freq);
            std::memcpy(gate->frames[slot], gate_bytes.data(), nt * F);
            gate->mark_frame_full("test", slot);
        }
    }

    struct Output {
        std::vector<N2::cfloat> vis;
        std::vector<float> weight;
        N2MetadataFormat meta;
    };

    /// Read output frame i.
    Output read(int i) {
        BOOST_REQUIRE(wait_full(vis, i));
        N2FrameView view(vis, i);
        Output out{{view.vis.begin(), view.vis.end()},
                   {view.weight.begin(), view.weight.end()},
                   *get_N2_metadata(vis, i)};
        vis->mark_frame_empty("test", i);
        return out;
    }
};

const std::vector<uint8_t> all_one(AccumPipeline::nt* AccumPipeline::F, 1);

void check_same_data(const AccumPipeline::Output& a, const AccumPipeline::Output& b) {
    BOOST_REQUIRE_EQUAL(a.vis.size(), b.vis.size());
    for (size_t i = 0; i < a.vis.size(); ++i) {
        BOOST_REQUIRE(a.vis[i] == b.vis[i]);
        BOOST_REQUIRE_EQUAL(a.weight[i], b.weight[i]);
    }
    BOOST_CHECK_EQUAL(a.meta.freq_id, b.meta.freq_id);
    BOOST_CHECK_EQUAL(a.meta.fpga_start_tick, b.meta.fpga_start_tick);
    BOOST_CHECK_EQUAL(a.meta.frame_length_fpga_ticks, b.meta.frame_length_fpga_ticks);
    BOOST_CHECK_EQUAL(a.meta.n_valid_fpga_ticks, b.meta.n_valid_fpga_ticks);
    BOOST_CHECK_EQUAL(a.meta.n_pl_fpga_ticks, b.meta.n_pl_fpga_ticks);
    BOOST_CHECK_EQUAL(a.meta.n_usable_variance_pairs, b.meta.n_usable_variance_pairs);
}

/// Ticks of an output frame not counted as valid, RFI only or packet loss.
uint64_t unaccounted(const AccumPipeline::Output& out) {
    return out.meta.frame_length_fpga_ticks - out.meta.n_valid_fpga_ticks
           - out.meta.n_rfi_only_fpga_ticks - out.meta.n_pl_fpga_ticks;
}

/// Value of the DTV fraction gauge of a stage and frequency, or -1 when absent.
double dtv_fraction(const std::string& stage, int freq_id) {
    const std::string key = "kotekan_N2accumulate_frac_flagged_fpga_ticks_dtv{stage_name=\"/"
                            + stage + "\",freq_id=\"" + std::to_string(freq_id) + "\"} ";
    const std::string metrics = kotekan::prometheus::Metrics::instance().serialize();
    const size_t at = metrics.find(key);
    return at == std::string::npos ? -1 : std::stod(metrics.substr(at + key.size()));
}

} // namespace

BOOST_AUTO_TEST_CASE(gate_of_ones_changes_nothing) {
    for (const std::string mode : {"CHIMEv1", "EvenOddPosDef"}) {
        AccumPipeline plain("plain", false, mode), gated("gated", true, mode);
        plain.create();
        gated.create();
        plain.stage->start();
        gated.stage->start();
        // the RFI frame mask skips frequency 11 in the second sub-integration of frame 1
        std::vector<uint8_t> mask = all_one;
        for (int k = 0; k < 4; ++k) {
            mask[1 * AccumPipeline::F + 1] = k == 1 ? 0 : 1;
            plain.fill(k, mask, {});
            gated.fill(k, mask, all_one);
        }
        for (int i = 0; i < 2 * AccumPipeline::F; ++i) {
            const auto a = plain.read(i), b = gated.read(i);
            check_same_data(a, b);
            BOOST_CHECK_EQUAL(a.meta.n_rfi_fpga_ticks, b.meta.n_rfi_fpga_ticks);
            BOOST_CHECK_EQUAL(a.meta.n_rfi_only_fpga_ticks, b.meta.n_rfi_only_fpga_ticks);
            BOOST_CHECK_EQUAL(unaccounted(b), 0);
        }
        BOOST_CHECK_EQUAL(dtv_fraction("plain", 11), -1);
        BOOST_CHECK_EQUAL(dtv_fraction("gated", 11), 0);
    }
}

BOOST_AUTO_TEST_CASE(gate_skip_matches_rfi_frame_mask_skip) {
    for (const std::string mode : {"CHIMEv1", "EvenOddPosDef"}) {
        AccumPipeline rfi("rfi", true, mode), dtv("dtv", true, mode);
        rfi.create();
        dtv.create();
        rfi.stage->start();
        dtv.stage->start();
        // skip frequency 10 in the even sub-integration of frame 0 and frequency 11 in the odd
        // one of frame 3: each drops its whole pair
        const auto skips = [](int k) {
            std::vector<uint8_t> bytes = all_one;
            if (k == 0)
                bytes[0 * AccumPipeline::F + 0] = 0;
            if (k == 3)
                bytes[1 * AccumPipeline::F + 1] = 0;
            return bytes;
        };
        for (int k = 0; k < 4; ++k) {
            rfi.fill(k, skips(k), all_one);
            dtv.fill(k, all_one, skips(k));
        }
        for (int i = 0; i < 2 * AccumPipeline::F; ++i) {
            const auto a = rfi.read(i), b = dtv.read(i);
            check_same_data(a, b);
            // bin i / F holds frames 2 (i / F) and 2 (i / F) + 1; the skipped pair is frame 0
            // for frequency 10 and frame 3 for frequency 11
            const int f = i % AccumPipeline::F, bin = i / AccumPipeline::F;
            const bool skipped = (f == 0 && bin == 0) || (f == 1 && bin == 1);
            const int k = f == 0 ? 0 : 3;
            const uint64_t lost =
                AccumPipeline::pl_count(k, 0, f) + AccumPipeline::pl_count(k, 1, f);
            const uint64_t received = skipped ? 2 * sub - lost : 0;
            // the DTV skip is left out of the RFI counts and kept only in the metric
            BOOST_CHECK_EQUAL(a.meta.n_rfi_fpga_ticks,
                              b.meta.n_rfi_fpga_ticks + (skipped ? 2 * sub : 0));
            BOOST_CHECK_EQUAL(a.meta.n_rfi_only_fpga_ticks,
                              b.meta.n_rfi_only_fpga_ticks + received);
            BOOST_CHECK_EQUAL(unaccounted(a), 0);
            BOOST_CHECK_EQUAL(unaccounted(b), received);
            if (bin == 1) {
                BOOST_CHECK_EQUAL(dtv_fraction("rfi", 10 + f), 0);
                BOOST_CHECK_CLOSE(dtv_fraction("dtv", 10 + f),
                                  double(received) / b.meta.frame_length_fpga_ticks, 1e-4);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(gate_frames_must_match_the_correlation_frames) {
    for (int fault = 0; fault < 3; ++fault) {
        AccumPipeline p("fault", true, "EvenOddPosDef");
        p.create();
        p.fill(0, all_one, all_one);
        auto meta = get_chord_metadata(p.gate, 0);
        if (fault == 0)
            meta->set_fpga_seq_num(AccumPipeline::nt * sub);
        else if (fault == 1)
            meta->set_coarse_freq({11, 10});
        else
            meta->set_time_downsampling_fpga(2 * sub);
        BOOST_CHECK_THROW(p.stage->main_thread(), FatalError);
    }
}

BOOST_AUTO_TEST_CASE(gate_buffer_must_be_declared_as_a_gate) {
    AccumPipeline p("shape", true, "EvenOddPosDef", true, "RFIFrameMask");
    BOOST_CHECK_THROW(p.create(), FatalError);
}

BOOST_AUTO_TEST_CASE(dtv_rfi_mask_gate_feeds_n2_accumulate) {
    // DtvRfiMask writes the gate N2Accumulate reads: frequency 10 is skipped in frame 0
    AccumPipeline accum("chain", true, "EvenOddPosDef", false);
    nlohmann::json cfg = base_config();
    const std::string profiles = write_v3_profiles();
    cfg["chain_mask"] = {{"num_local_freq", 2},
                         {"num_times", samples},
                         {"rfi_buf", "chain_rfi"},
                         {"out_dtv_gate_buf", "chaingate"},
                         {"dtv_buf", "chain_dtv"},
                         {"stat_buf", "chain_stat"},
                         {"pilot_profiles_path", profiles}};
    kotekan::Config config;
    config.update_config(cfg);
    std::vector<std::unique_ptr<Buffer>> owned;
    auto pool = metadataPool::create(32, sizeof(chordMetadata), "chain_pool", "chordMetadata");
    Buffer* rfi = make_buffer(owned, 4, samples / 8 * 2, pool, "chain_rfi");
    Buffer* dtv = make_buffer(owned, 4, 2, pool, "chain_dtv");
    Buffer* stat = make_buffer(owned, 4, 2 * 2 * sizeof(uint64_t), pool, "chain_stat");
    rfi->ensure_frame_desc(
        kotekan::GenericNDArray::describe(kotekan::uint1x8, "RFImask", {samples / 1024, 2, 128},
                                          {"T8hi128", "F", "T8lo128"}, {1024, 1, 8}));
    dtv->ensure_frame_desc(
        kotekan::GenericNDArray::describe(kotekan::int8, "dtv_mask", {2}, {"F"}, {1}));
    stat->ensure_frame_desc(
        kotekan::GenericNDArray::describe(kotekan::uint64, "dtv_stat", {2, 2}, {"F", "S"}, {1, 1}));
    kotekan::bufferContainer buffers;
    for (auto& b : owned) {
        buffers.add_buffer(b->buffer_name, b.get());
        b->register_producer("test");
    }
    buffers.add_buffer("chaingate", accum.gate);
    auto makers = kotekan::StageFactoryRegistry::get_registered_stages();
    std::unique_ptr<kotekan::Stage> mask(
        makers.at("DtvRfiMask")->create(config, "/chain_mask", buffers));
    accum.create();
    mask->start();
    accum.stage->start();
    for (int k = 0; k < 4; ++k) {
        const int64_t seq = k * frame_ticks;
        start_frame(rfi, k, seq, 4096, accum.freq);
        std::memset(rfi->frames[k], 0xff, rfi->frame_size);
        start_frame(dtv, k, seq, frame_ticks, accum.freq);
        std::memset(dtv->frames[k], 0, 2);
        start_frame(stat, k, seq, frame_ticks, accum.freq);
        const std::vector<uint64_t> pairs = {k == 0 ? 3u : 1u, 2, 1, 1};
        std::memcpy(stat->frames[k], pairs.data(), sizeof(uint64_t) * 4);
        for (Buffer* b : {rfi, dtv, stat})
            b->mark_frame_full("test", k);
        accum.fill(k, all_one, {});
    }
    for (int i = 0; i < 2 * AccumPipeline::F; ++i) {
        const auto out = accum.read(i);
        const bool skipped = i == 0;
        const uint64_t lost = AccumPipeline::pl_count(0, 0, 0) + AccumPipeline::pl_count(0, 1, 0);
        BOOST_CHECK_EQUAL(unaccounted(out), skipped ? 2 * sub - lost : 0);
    }
    for (auto& b : owned)
        b->send_shutdown_signal();
    stop_stage(mask);
    std::remove(profiles.c_str());
}
