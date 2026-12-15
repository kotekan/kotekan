// Boost tests for the N2Accumulate DTV gate input

#define BOOST_TEST_MODULE "test_n2accumulate_gate"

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
#include "kotekanLoggingFixture.hpp"
#include "prometheusMetrics.hpp"

#include <atomic>
#include <boost/test/included/unit_test.hpp>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

namespace {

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

/// FPGA ticks in each correlation sample.
constexpr int64_t sub = 16384;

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

    AccumPipeline(const std::string& name, bool with_gate, const std::string& variance_mode,
                  const char* gate_name = "dtv_gate", int gate_frames = frames) :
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
        gate = make_buffer(owned, gate_frames, nt * F, pool, name + "gate");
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
        for (auto* b : {corr, counts, rficounts, plcounts, framemask, gate})
            b->register_producer("test");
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
        if (!gate_bytes.empty())
            fill_gate(k, gate_bytes, seq);
    }

    /// Give the gate of frame k.
    void fill_gate(int k, const std::vector<uint8_t>& gate_bytes, int64_t seq = -1) {
        if (seq < 0)
            seq = k * nt * sub;
        const int slot = k % gate->num_frames;
        start_frame(gate, slot, seq, sub, freq);
        std::memcpy(gate->frames[slot], gate_bytes.data(), nt * F);
        gate->mark_frame_full("test", slot);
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

/// Value of a serialized metric, or -1 when absent.
double metric_value(const std::string& key) {
    const std::string metrics = kotekan::prometheus::Metrics::instance().serialize();
    const size_t at = metrics.find(key);
    return at == std::string::npos ? -1 : std::stod(metrics.substr(at + key.size()));
}

/// Value of the DTV fraction gauge of a stage and frequency, or -1 when absent.
double dtv_fraction(const std::string& stage, int freq_id) {
    return metric_value("kotekan_N2accumulate_frac_flagged_fpga_ticks_dtv{stage_name=\"/" + stage
                        + "\",freq_id=\"" + std::to_string(freq_id) + "\"} ");
}

/// Number of WARNs that the correlation buffer was full after the wait for the gate.
std::atomic<int> gate_full_warnings{0};

/// Count those WARNs and pass every other event on to the fixture.
void count_gate_full_warnings(const kotekan::logLevel level, const char* const file, const int line,
                              const std::string& message) {
    if (level == kotekan::logLevel::WARN
        && message.find("is full after the wait for DTV gate") != std::string::npos)
        gate_full_warnings++;
    else
        kotekan_logging_fixture::handle(level, file, line, message);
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
    for (int fault = 0; fault < 5; ++fault) {
        AccumPipeline p("fault", true, "EvenOddPosDef");
        p.create();
        p.fill(0, all_one, all_one);
        auto meta = get_chord_metadata(p.gate, 0);
        if (fault == 0)
            meta->set_fpga_seq_num(AccumPipeline::nt * sub);
        else if (fault == 1)
            meta->set_coarse_freq({11, 10});
        else if (fault == 2)
            meta->set_time_downsampling_fpga(2 * sub);
        else if (fault == 3) {
            // same coarse IDs, another fine grid
            meta->set_freq_upchan_factor({2, 2});
            meta->set_freq_upchan_index({0, 1});
        } else
            meta->set_freq_upchan_index({1, 0});
        BOOST_CHECK_THROW(p.stage->main_thread(), FatalError);
    }
}

BOOST_AUTO_TEST_CASE(gate_buffer_must_be_declared_as_a_gate) {
    AccumPipeline p("shape", true, "EvenOddPosDef", "RFIFrameMask");
    BOOST_CHECK_THROW(p.create(), FatalError);
}

BOOST_AUTO_TEST_CASE(gate_wait_with_full_correlation_buffer_is_counted) {
    AccumPipeline p("held", true, "EvenOddPosDef");
    p.create();
    const auto fixture_hook = kotekan::log_event_hook.exchange(&count_gate_full_warnings);
    // fill the correlation buffer before any gate, so the stage waits on gate 0 with every
    // correlation frame full; frame 0 is released only after frame 1, so frames 0 and 1 are
    // counted and frames 2 and 3 are not
    for (int k = 0; k < AccumPipeline::frames; ++k)
        p.fill(k, all_one, {});
    p.stage->start();
    for (int k = 0; k < AccumPipeline::frames; ++k)
        p.fill_gate(k, all_one);
    for (int i = 0; i < 2 * AccumPipeline::F; ++i)
        p.read(i);
    kotekan::log_event_hook.store(fixture_hook);
    BOOST_CHECK_EQUAL(
        metric_value(
            "kotekan_N2accumulate_dtv_gate_correlation_buffer_full_total{stage_name=\"/held\"} "),
        2);
    BOOST_CHECK_EQUAL(gate_full_warnings.load(), 1);
}

BOOST_AUTO_TEST_CASE(gate_bytes_other_than_zero_and_one_skip_and_are_counted) {
    AccumPipeline ref("bytes_ref", true, "EvenOddPosDef"), test("bytes", true, "EvenOddPosDef");
    ref.create();
    test.create();
    ref.stage->start();
    test.stage->start();
    // frame k gates frequency 10 in its first sample with the byte k; only 1 keeps
    for (int k = 0; k < 256; ++k) {
        std::vector<uint8_t> bytes = all_one, want = all_one;
        bytes[0] = k;
        want[0] = k == 1;
        test.fill(k, all_one, bytes);
        ref.fill(k, all_one, want);
        if (k % 2 == 0)
            continue;
        for (int f = 0; f < AccumPipeline::F; ++f) {
            const int i = (k / 2 * AccumPipeline::F + f) % 8;
            const auto a = ref.read(i), b = test.read(i);
            check_same_data(a, b);
            BOOST_CHECK_EQUAL(a.meta.n_rfi_only_fpga_ticks, b.meta.n_rfi_only_fpga_ticks);
            BOOST_CHECK_EQUAL(unaccounted(a), unaccounted(b));
        }
    }
    BOOST_CHECK_EQUAL(
        metric_value("kotekan_N2accumulate_dtv_gate_invalid_bytes_total{stage_name=\"/bytes\"} "),
        254);
    // a counter that was never incremented is not serialized
    BOOST_CHECK_EQUAL(
        metric_value(
            "kotekan_N2accumulate_dtv_gate_invalid_bytes_total{stage_name=\"/bytes_ref\"} "),
        -1);
}

BOOST_AUTO_TEST_CASE(gate_ring_needs_two_frames) {
    {
        // the previous gate frame is held while the next is read
        AccumPipeline p("one_slot", true, "EvenOddPosDef", "dtv_gate", 1);
        BOOST_CHECK_THROW(p.create(), FatalError);
    }
    for (const std::string mode : {"CHIMEv1", "EvenOddPosDef"}) {
        AccumPipeline rfi("two_ref", true, mode), dtv("two_slot", true, mode, "dtv_gate", 2);
        rfi.create();
        dtv.create();
        rfi.stage->start();
        dtv.stage->start();
        // eight frames wrap the two-slot ring four times; frame 2 starts the second bin in
        // slot 0 and skips frequency 10, and frame 5 ends the third bin and skips 11
        for (int k = 0; k < 8; ++k) {
            std::vector<uint8_t> bytes = all_one;
            if (k == 2)
                bytes[0] = 0;
            if (k == 5)
                bytes[AccumPipeline::F + 1] = 0;
            rfi.fill(k, bytes, all_one);
            dtv.fill(k, all_one, bytes);
            if (k % 2 == 0)
                continue;
            for (int f = 0; f < AccumPipeline::F; ++f) {
                const int i = (k / 2 * AccumPipeline::F + f) % 8;
                const auto a = rfi.read(i), b = dtv.read(i);
                check_same_data(a, b);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(gate_wait_time_is_counted) {
    AccumPipeline p("wait", true, "EvenOddPosDef");
    p.create();
    p.stage->start();
    const std::string key =
        "kotekan_N2accumulate_dtv_gate_wait_microseconds_total{stage_name=\"/wait\"} ";
    // gate 0 is there with its correlation frame; gate 1 comes 500 ms after frame 1, and the
    // stage waits for it for most of that time
    p.fill(0, all_one, all_one);
    p.fill(1, all_one, {});
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const double before = metric_value(key);
    p.fill_gate(1, all_one);
    for (int f = 0; f < AccumPipeline::F; ++f)
        p.read(f);
    BOOST_CHECK_GE(before, 0);
    BOOST_CHECK_LT(before, 100'000);
    BOOST_CHECK_GE(metric_value(key) - before, 250'000);
}

BOOST_AUTO_TEST_CASE(tick_conservation_with_packet_loss_sk_and_dtv) {
    // Frame 0: the gate skips the pair of frequency 10, and the RFI frame mask and the gate
    // both skip the pair of 11. Frame 1 keeps both. Every sample has packet loss and SK
    // rejections (pl_count and the RFI counts of fill).
    constexpr int F = AccumPipeline::F;
    AccumPipeline p("mixed", true, "EvenOddPosDef");
    p.create();
    p.stage->start();
    std::vector<uint8_t> mask = all_one, gate = all_one;
    mask[F + 1] = 0;
    gate[F + 0] = 0;
    gate[0 + 1] = 0;
    p.fill(0, mask, gate);
    p.fill(1, all_one, all_one);
    for (int f = 0; f < F; ++f) {
        const auto out = p.read(f);
        uint64_t pl[2], sk[2];
        for (int k = 0; k < 2; ++k) {
            pl[k] = AccumPipeline::pl_count(k, 0, f) + AccumPipeline::pl_count(k, 1, f);
            sk[k] = (k + f) % 3 + (k + 1 + f) % 3;
        }
        const uint64_t received0 = 2 * sub - pl[0];
        // packet loss first, then the RFI frame mask, then the gate, then SK, then valid
        BOOST_CHECK_EQUAL(out.meta.frame_length_fpga_ticks, 4 * sub);
        BOOST_CHECK_EQUAL(out.meta.n_pl_fpga_ticks, pl[0] + pl[1]);
        BOOST_CHECK_EQUAL(out.meta.n_valid_fpga_ticks, 2 * sub - pl[1] - sk[1]);
        BOOST_CHECK_EQUAL(out.meta.n_rfi_only_fpga_ticks, (f == 1 ? received0 : 0) + sk[1]);
        BOOST_CHECK_EQUAL(out.meta.n_rfi_fpga_ticks, (f == 1 ? 2 * sub : 0) + sk[1]);
        BOOST_CHECK_EQUAL(unaccounted(out), f == 0 ? received0 : 0);
        BOOST_CHECK_EQUAL(out.meta.n_usable_variance_pairs, 1);
    }
}

BOOST_AUTO_TEST_CASE(every_rfi_and_gate_bit_combination) {
    constexpr int F = AccumPipeline::F;
    for (const std::string mode : {"CHIMEv1", "EvenOddPosDef"}) {
        AccumPipeline ref("bits_ref", true, mode), test("bits", true, mode);
        ref.create();
        test.create();
        ref.stage->start();
        test.stage->start();
        // bin c: the bits of the first pair on frequency 10 are the RFI frame mask of samples 0
        // and 1 and the gate of samples 0 and 1, from bits 0 to 3 of c. The reference drops the
        // pair with the RFI frame mask unless all four bits are 1.
        for (int c = 0; c < 16; ++c) {
            const bool rfi_keep = (c & 3) == 3, gate_keep = (c & 12) == 12;
            std::vector<uint8_t> mask = all_one, gate = all_one, ref_mask = all_one;
            mask[0] = c & 1;
            mask[F] = (c >> 1) & 1;
            gate[0] = (c >> 2) & 1;
            gate[F] = (c >> 3) & 1;
            ref_mask[0] = rfi_keep && gate_keep;
            const int k = 2 * c;
            test.fill(k, mask, gate);
            ref.fill(k, ref_mask, all_one);
            test.fill(k + 1, all_one, all_one);
            ref.fill(k + 1, all_one, all_one);
            for (int f = 0; f < F; ++f) {
                const int i = (c * F + f) % 8;
                const auto a = ref.read(i), b = test.read(i);
                // same visibilities, weights, valid ticks, packet loss and k; frequency 11 and
                // the second pair are untouched
                check_same_data(a, b);
                const uint64_t lost =
                    AccumPipeline::pl_count(k, 0, f) + AccumPipeline::pl_count(k, 1, f);
                // a pair the gate alone skips moves its received ticks out of the RFI counts
                const uint64_t dtv = f == 0 && rfi_keep && !gate_keep ? 2 * sub - lost : 0;
                BOOST_CHECK_EQUAL(b.meta.n_rfi_only_fpga_ticks + dtv, a.meta.n_rfi_only_fpga_ticks);
                BOOST_CHECK_EQUAL(b.meta.n_rfi_fpga_ticks + (dtv ? 2 * sub : 0),
                                  a.meta.n_rfi_fpga_ticks);
                BOOST_CHECK_EQUAL(unaccounted(a), 0);
                BOOST_CHECK_EQUAL(unaccounted(b), dtv);
                BOOST_CHECK_EQUAL(b.meta.n_usable_variance_pairs,
                                  f == 0 && !(rfi_keep && gate_keep) ? 1 : 2);
            }
        }
    }
}

namespace {

/// Give frame k of known data: every product of sample t at frequency f is the real
/// amp[t][f] * count[t][f], from count[t][f] samples; the rest of the sample is lost to
/// packet loss.
void fill_known(AccumPipeline& p, int k, const int32_t (&amp)[2][2], const int32_t (&count)[2][2],
                const std::vector<uint8_t>& gate_bytes) {
    constexpr int nt = AccumPipeline::nt, F = AccumPipeline::F;
    const int64_t seq = k * nt * sub;
    const int slot = k % AccumPipeline::frames;
    for (auto* b : {p.corr, p.counts, p.rficounts, p.plcounts})
        start_frame(b, slot, seq, sub, p.freq);
    auto* c = reinterpret_cast<int32_t*>(p.corr->frames[slot]);
    auto* n = reinterpret_cast<int32_t*>(p.counts->frames[slot]);
    auto* r = reinterpret_cast<int32_t*>(p.rficounts->frames[slot]);
    auto* l = reinterpret_cast<int32_t*>(p.plcounts->frames[slot]);
    const int per_tf = AccumPipeline::corr_size / (nt * F);
    for (int t = 0; t < nt; ++t)
        for (int f = 0; f < F; ++f) {
            for (int j = 0; j < per_tf; j += 2) {
                c[(t * F + f) * per_tf + j] = amp[t][f] * count[t][f];
                c[(t * F + f) * per_tf + j + 1] = 0;
            }
            for (int j = 0; j < 64; ++j)
                n[(t * F + f) * 64 + j] = count[t][f];
            r[t * F + f] = 0;
            l[t * F + f] = sub - count[t][f];
        }
    auto mm = start_frame(p.framemask, slot, seq, sub, p.freq);
    mm->set_rfi_frame_excision_enabled(true);
    mm->set_rfi_frame_excision_thresholds({{3.0f, 0.1f}});
    std::memcpy(p.framemask->frames[slot], all_one.data(), nt * F);
    for (auto* b : {p.corr, p.counts, p.rficounts, p.plcounts, p.framemask})
        b->mark_frame_full("test", slot);
    p.fill_gate(k, gate_bytes);
}

} // namespace

BOOST_AUTO_TEST_CASE(gate_gives_the_analytic_mean_and_weight) {
    // Frequency 10: samples of amplitude 1, 2, 1, 4 from 1024, 2048, 1024, 1024 samples, so
    // the mean is 2 with both pairs and 2.5 without the first. Frequency 11 is ten times
    // frequency 10 and is never gated.
    const int32_t amp0[2][2] = {{1, 10}, {2, 20}}, amp1[2][2] = {{1, 10}, {4, 40}};
    const int32_t count0[2][2] = {{1024, 1024}, {2048, 2048}};
    const int32_t count1[2][2] = {{1024, 1024}, {1024, 1024}};
    // Weights. EvenOddPosDef: N k / sum over pairs of n0 n1 / (n0 + n1) |a1 - a0|^2.
    // CHIMEv1: N^2 / (sum |c1 - c0|^2 - |sum c|^2 sum (n1 - n0)^2 / N^2), c = a n.
    const double kept_weight[2] = {5120.0 * 5120 / (2 * 3072.0 * 3072 - 4 * 1048576.0),
                                   5120.0 * 2 / (1024.0 * 2048 / 3072 + 512.0 * 9)};
    const double gated_weight[2] = {2048.0 * 2048 / (3072.0 * 3072), 2048.0 / (512.0 * 9)};
    const std::string modes[2] = {"CHIMEv1", "EvenOddPosDef"};
    for (int m = 0; m < 2; ++m) {
        for (const bool gated : {false, true}) {
            AccumPipeline p("known", true, modes[m]);
            p.create();
            p.stage->start();
            std::vector<uint8_t> first = all_one;
            first[0] = gated ? 0 : 1;
            fill_known(p, 0, amp0, count0, first);
            fill_known(p, 1, amp1, count1, all_one);
            for (int f = 0; f < AccumPipeline::F; ++f) {
                const auto out = p.read(f);
                const bool drop = gated && f == 0;
                const double scale = f == 0 ? 1 : 10;
                const double mean = (drop ? 2.5 : 2.0) * scale;
                const double weight = (drop ? gated_weight[m] : kept_weight[m]) / (scale * scale);
                BOOST_CHECK_EQUAL(out.meta.n_valid_fpga_ticks, drop ? 2048 : 5120);
                BOOST_CHECK_EQUAL(out.meta.n_usable_variance_pairs, drop ? 1 : 2);
                BOOST_REQUIRE_EQUAL(out.vis.size(), 2080u);
                for (size_t i = 0; i < out.vis.size(); ++i) {
                    BOOST_REQUIRE_CLOSE(out.vis[i].real(), mean, 1e-5);
                    BOOST_REQUIRE_EQUAL(out.vis[i].imag(), 0);
                    BOOST_REQUIRE_CLOSE(out.weight[i], weight, 1e-4);
                }
            }
        }
    }
}
