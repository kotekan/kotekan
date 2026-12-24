#define BOOST_TEST_MODULE "test_eigen_stages"

#include "CHORDTelescope.hpp"
#include "Config.hpp"
#include "EigenN2Iter.hpp"
#include "FakeN2.hpp"
#include "FakeVisPattern.hpp"
#include "N2FrameDesc.hpp"
#include "N2FrameView.hpp"
#include "N2Metadata.hpp"
#include "Telescope.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "configUpdater.hpp"
#include "datasetManager.hpp"
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "restServer.hpp"
#include "test_logging.hpp"
#include "test_utils.hpp"

#include "fmt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <boost/test/included/unit_test.hpp>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace std::chrono_literals;
using std::string;

// Ensure FakeVisPattern.cpp is linked so the factory registrations are available.
static void ensure_fakevis_patterns_registered() {
    static const bool registered = []() {
        FACTORY(FakeVisPattern)::register_type<PhaseIJVisPattern>("phase_ij");
        return true;
    }();
    (void)registered;
}

// Ensure N2Metadata.cpp is linked so the factory registration is available.
static void ensure_n2metadata_registered() {
    static const bool registered = []() {
        // Creating an instance forces the linker to include N2Metadata.o
        N2Metadata dummy;
        (void)dummy;
        return true;
    }();
    (void)registered;
}

// Reuse the small fixtures used elsewhere to bootstrap REST/config for tests.
struct RestServerFixture {
    RestServerFixture() {
        try {
            kotekan::restServer::instance().start("127.0.0.1", 0);
        } catch (...) {
        }
    }
};

struct EigenStageTestParams {
    size_t num_elements = 64;
    size_t num_ev = 2;
    // The `phase_ij` pattern is the rank-1 matrix `v v^H` with `v_i = exp(i*I)`, so only its
    // dominant eigenpair is well determined; the others are numerical noise. Convergence is
    // measured as the fractional change in each tested eigenvalue, which for a near-zero
    // eigenvalue is noise divided by noise -- so asking the iterative solver to converge more
    // than one eigenpair here cannot succeed.
    size_t num_ev_conv = 1;
    // Frames are produced for each of these frequencies in turn at every time step;
    // total_frames counts them all.
    std::vector<uint32_t> freq_ids = {0};
    size_t total_frames = 6;
    size_t check_start_frame = 0;
    std::vector<std::pair<size_t, size_t>> diagonal_bands_filled;
    std::vector<uint32_t> exclude_inputs;
    // Elements the source reports as bad in the frames' flags, from flag_start_frame onwards.
    std::vector<uint32_t> flagged_inputs;
    int64_t flag_start_frame = 0;
    // Whether the eigen stage honours those flags.
    bool mask_flagged_inputs = true;
    string mode = "phase_ij";
    // For the concurrent-pipeline test. The default settings are equivalent
    // to the original single-pipeline behaviour.
    std::vector<int> cpu_affinity = {0};
    int num_blaze_workers = 0; // 0 leaves blaze::setNumThreads untouched
};

template<typename Cfloat>
static void check_phase_vector(const std::vector<Cfloat>& evec,
                               const std::vector<uint32_t>& exclude_inputs, size_t num_elements,
                               double phase_tol, double amp_tol) {
    // The stage phases each eigenvector so that its element for the first unmasked
    // input is real and positive.
    size_t ref = 0;
    while (std::find(exclude_inputs.begin(), exclude_inputs.end(), ref) != exclude_inputs.end())
        ref++;
    const auto base = evec[ref];
    BOOST_CHECK_GT(static_cast<double>(base.real()), 1e-6);
    BOOST_CHECK_SMALL(static_cast<double>(base.imag()), 1e-6);
    const double expected_amp = 1.0 / std::sqrt((double)(num_elements - exclude_inputs.size()));
    for (size_t i = 0; i < num_elements; ++i) {
        if (std::find(exclude_inputs.begin(), exclude_inputs.end(), i) != exclude_inputs.end()) {
            BOOST_CHECK_SMALL(static_cast<double>(std::abs(evec[i])), 1e-4);
            continue;
        }
        auto ratio = evec[i] / base;
        auto expected = std::polar(1.0f, (float)i - (float)ref);
        BOOST_CHECK_SMALL(static_cast<double>(std::abs(evec[i]) - expected_amp), amp_tol);
        BOOST_CHECK_SMALL(static_cast<double>(std::abs(ratio - expected)), phase_tol);
    }
}

struct EigenResults {
    std::vector<float> eval0;
    std::vector<float> eval1;
    std::vector<std::vector<std::complex<float>>> evec0;
    std::vector<float> erms;
};

// Run FakeN2 -> EigenN2Iter and collect output frames.
static EigenResults run_pipeline(const EigenStageTestParams& p) {
    ensure_fakevis_patterns_registered();
    ensure_n2metadata_registered();

    static std::atomic<int> run_counter{0};
    int rc = run_counter++;
    const std::string eigen_name = "eigen_" + std::to_string(rc);
    const std::string fake_name = "fake_" + std::to_string(rc);

    nlohmann::json cfg;
    cfg["log_level"] = "ERROR";
    cfg["cpu_affinity"] = std::vector<int>{0};
    cfg["num_ev"] = p.num_ev;
    cfg["num_polarizations"] = 2;

    cfg[fake_name]["kotekan_stage"] = "FakeN2";
    cfg[fake_name]["freq_ids"] = p.freq_ids;
    cfg[fake_name]["num_elements"] = p.num_elements;
    // FakeN2 counts its frame limit in time steps, one frame per frequency each
    BOOST_REQUIRE_EQUAL(p.total_frames % p.freq_ids.size(), 0u);
    cfg[fake_name]["num_frames"] = p.total_frames / p.freq_ids.size();
    cfg[fake_name]["cadence"] = 1.0;
    cfg[fake_name]["wait"] = false;
    cfg[fake_name]["out_buf"] = "in_buf";
    cfg[fake_name]["mode"] = p.mode;
    cfg[fake_name]["kill_on_complete"] = false;
    cfg[fake_name]["sleep_after"] = 0.0;
    if (!p.flagged_inputs.empty()) {
        cfg[fake_name]["flagged_inputs"] = p.flagged_inputs;
        cfg[fake_name]["flag_start_frame"] = p.flag_start_frame;
    }

    cfg[eigen_name]["kotekan_stage"] = "EigenN2Iter";
    cfg[eigen_name]["in_buf"] = "in_buf";
    cfg[eigen_name]["out_buf"] = "out_buf";
    cfg[eigen_name]["diagonal_bands_filled"] = p.diagonal_bands_filled;
    cfg[eigen_name]["num_ev_conv"] = p.num_ev_conv;
    cfg[eigen_name]["mask_flagged_inputs"] = p.mask_flagged_inputs;
    if (!p.exclude_inputs.empty())
        cfg[eigen_name]["exclude_inputs"] = p.exclude_inputs;

    cfg["dataset_manager"]["enable_state_caching"] = false;
    cfg["dataset_manager"]["use_dataset_broker"] = false;

    // Add telescope config, initialize telescope and dataset manager singletons.
    add_test_telescope_config(cfg);
    kotekan::Config conf;
    conf.update_config(cfg);
    kotekan::configUpdater::instance().apply_config(conf);
    Telescope::instance(conf);
    datasetManager::instance(conf);

    // Create and add buffers
    const size_t num_prod =
        kotekan::N2FrameDesc::get_num_prod(p.num_elements, N2Layout::FullUpperTri);
    const size_t frame_size =
        kotekan::N2FrameDesc::calculate_frame_size(p.num_elements, p.num_ev, num_prod);
    auto pool = metadataPool::create(p.total_frames, sizeof(N2Metadata), "n2_pool", "N2Metadata");
    auto n2_desc = std::make_shared<kotekan::N2FrameDesc>(p.num_elements, p.num_ev, num_prod,
                                                          N2Layout::FullUpperTri);
    Buffer in_buf(p.total_frames, frame_size, pool, "in_buf", "N2", 0, false, false,
                  std::vector<int>{}, true);
    Buffer out_buf(p.total_frames, frame_size, pool, "out_buf", "N2", 0, false, false,
                   std::vector<int>{}, true);
    in_buf.ensure_frame_desc(n2_desc);
    out_buf.ensure_frame_desc(n2_desc);

    kotekan::bufferContainer bc;
    bc.add_buffer("in_buf", &in_buf);
    bc.add_buffer("out_buf", &out_buf);

    // Register a "sink" consumer to the output buffer to prevent it from being
    // automatically marked as free when the eigen stage writes to it.
    out_buf.register_consumer("test_sink");

    // Create and start stages
    auto eigen_stage = std::make_unique<EigenN2Iter>(conf, "/" + eigen_name, bc);
    auto fake_stage = std::make_unique<FakeN2>(conf, "/" + fake_name, bc);
    eigen_stage->start();
    fake_stage->start();

    // Wait for output frames
    // Generous enough that a loaded machine does not trip it: the pipelines
    // here take about a second each, and failing this way aborts the module.
    const auto timeout = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    bool timed_out = false;
    while (out_buf.get_num_full_frames() < (int)p.total_frames) {
        if (std::chrono::steady_clock::now() > timeout) {
            timed_out = true;
            break;
        }
        std::this_thread::sleep_for(10ms);
    }

    if (timed_out) {
        BOOST_FAIL("Timed out waiting for eigen output frames.");
        return EigenResults();
    }

    // Shutdown stages
    in_buf.send_shutdown_signal();
    out_buf.send_shutdown_signal();
    fake_stage->stop();
    eigen_stage->stop();
    fake_stage->join();
    eigen_stage->join();

    // Collect results
    EigenResults results;
    for (size_t f = 0; f < p.total_frames; ++f) {
        N2FrameView fv(&out_buf, f);
        results.eval0.push_back(fv.eval[0]);
        if (p.num_ev > 1)
            results.eval1.push_back(fv.eval[1]);
        results.erms.push_back(fv.erms);
        std::vector<std::complex<float>> evec(fv.num_elements);
        for (size_t i = 0; i < fv.num_elements; ++i) {
            evec[i] = fv.evec[i];
        }
        results.evec0.emplace_back(std::move(evec));
    }
    return results;
}

// The elements expected to be masked out of the decomposition: those the config
// excludes, plus those the frames flag as bad when the stage is honouring flags.
// Only valid where the flags do not change over the frames being checked.
static std::vector<uint32_t> expected_masked_inputs(const EigenStageTestParams& p) {
    std::vector<uint32_t> masked = p.exclude_inputs;
    if (p.mask_flagged_inputs && p.flag_start_frame <= (int64_t)p.check_start_frame) {
        for (uint32_t i : p.flagged_inputs) {
            if (std::find(masked.begin(), masked.end(), i) == masked.end())
                masked.push_back(i);
        }
    }
    return masked;
}

// Verify eigen results against expected values.
// Tolerances are relative for eval, absolute for others.
// Expected values are based on the FakeN2 pattern, with masked inputs removed.
// eval0 should be close to num_elements - num_masked, eval1 close to 0.
// evec0 should have phase increasing by 1 radian per input, and amplitude 1/sqrt(num_good_inputs).
// erms should be small.
static void verify_results(const EigenResults& res, const EigenStageTestParams& p, double eval_tol,
                           double phase_tol, double amp_tol, float rms_limit) {
    const std::vector<uint32_t> masked = expected_masked_inputs(p);
    const float expected_eval0 = (float)(p.num_elements - static_cast<long>(masked.size()));
    for (size_t idx = p.check_start_frame; idx < res.eval0.size(); ++idx) {
        BOOST_CHECK_SMALL(static_cast<double>(std::abs(res.eval0[idx] - expected_eval0))
                              / (double)p.num_elements,
                          eval_tol);
        if (p.num_ev > 1)
            BOOST_CHECK_SMALL(static_cast<double>(res.eval1[idx]) / (double)p.num_elements,
                              eval_tol);
        check_phase_vector(res.evec0[idx], masked, p.num_elements, phase_tol, amp_tol);
        // The iterative stages write the residual RMS to `erms` when the solver converged,
        // and minus the eigenvalue-convergence metric when it hit `max_iterations` first
        // (see EigenN2Iter::main_thread). A negative value
        // therefore means "did not converge", which is a failure, not a small residual.
        BOOST_CHECK_GE(res.erms[idx], 0.0f);
        BOOST_CHECK_LT(static_cast<double>(res.erms[idx]), (double)rms_limit);
    }
}


BOOST_TEST_GLOBAL_FIXTURE(RestServerFixture);
BOOST_TEST_GLOBAL_FIXTURE(GlobalFixture_Locale);

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

BOOST_AUTO_TEST_CASE(eigenN2Iter_iterative) {
    EigenStageTestParams params;
    params.total_frames = 4;
    params.num_elements = 16;
    auto res = run_pipeline(params);
    verify_results(res, params, 1e-4, 1e-4, 1e-4, 1e-5f);
}

// The two frequencies give an indefinite matrix and the zero matrix. Both
// decompose exactly in the four-dimensional Krylov space.
struct IndefiniteVisPattern : PhaseIJVisPattern {
    using PhaseIJVisPattern::fill;
    using PhaseIJVisPattern::PhaseIJVisPattern;

    void fill(N2FrameView& frame) override {
        // The leading block has eigenvalues 3 and -1, followed by -2 and -3.
        const std::array<float, 10> upper = {1, 2, 0, 0, 1, 0, 0, -2, 0, -3};
        for (size_t i = 0; i < frame.vis.size(); i++)
            frame.vis[i] = frame.freq_id == 0 ? upper.at(i) : 0.0f;
    }
};

BOOST_AUTO_TEST_CASE(eigenN2Iter_requires_positive_eigenvalues) {
    FACTORY(FakeVisPattern)::register_type<IndefiniteVisPattern>("indefinite");
    EigenStageTestParams params;
    params.mode = "indefinite";
    params.num_elements = 4;
    params.freq_ids = {0, 1};
    params.total_frames = 2;
    for (size_t count : {0, 1, 2}) {
        params.num_ev_conv = count;
        const auto res = run_pipeline(params);
        BOOST_CHECK_CLOSE(res.eval0[0], 3.0f, 1e-3);
        BOOST_CHECK_CLOSE(res.eval1[0], -1.0f, 1e-3);
        if (count == 1)
            BOOST_CHECK_GT(res.erms[0], 0.0f);
        else
            BOOST_CHECK_LT(res.erms[0], 0.0f);
        BOOST_CHECK_EQUAL(res.eval0[1], 0.0f);
        BOOST_CHECK_LT(res.erms[1], 0.0f);
        BOOST_CHECK_GT(res.erms[1], -std::numeric_limits<float>::max());
    }
}

// Elements the incoming frames flag as bad are masked out of the
// decomposition, exactly as the configured exclude_inputs are.
BOOST_AUTO_TEST_CASE(eigenN2Iter_flagged_inputs) {
    EigenStageTestParams params;
    params.total_frames = 4;
    params.num_elements = 16;
    params.flagged_inputs = {5, 10, 6};
    // The pattern is rank 1, so ask for one eigenpair: a second, ~zero
    // eigenvalue would never satisfy the fractional convergence test and erms
    // would report -eps_eval instead of the residual checked here.
    params.num_ev = 1;
    params.num_ev_conv = 1;
    auto res = run_pipeline(params);
    verify_results(res, params, 1e-4, 1e-4, 1e-4, 1e-4f);
}

// With the first inputs flagged, the phase reference moves to the first unmasked input.
BOOST_AUTO_TEST_CASE(eigenN2Iter_flagged_first_inputs) {
    EigenStageTestParams params;
    params.total_frames = 4;
    params.num_elements = 16;
    params.flagged_inputs = {0, 1};
    params.num_ev = 1;
    params.num_ev_conv = 1;
    auto res = run_pipeline(params);
    verify_results(res, params, 1e-4, 1e-4, 1e-4, 1e-4f);
}

// The config and the frames' flags mask elements together, not one or the other.
BOOST_AUTO_TEST_CASE(eigenN2Iter_flagged_and_excluded_inputs) {
    EigenStageTestParams params;
    params.total_frames = 4;
    params.num_elements = 16;
    params.exclude_inputs = {2};
    params.flagged_inputs = {5, 10};
    params.num_ev = 1;
    params.num_ev_conv = 1;
    auto res = run_pipeline(params);
    verify_results(res, params, 1e-4, 1e-4, 1e-4, 1e-4f);
}

// Frames of several frequencies arrive interleaved and are decomposed by one stage
// with one solver, whose workspace is reused from one to the next. Each frame must
// still come out as if decomposed on its own, masking and flags included.
BOOST_AUTO_TEST_CASE(eigenN2Iter_interleaved_frequencies) {
    EigenStageTestParams params;
    params.freq_ids = {0, 1, 2};
    params.total_frames = 6;
    params.num_elements = 16;
    params.exclude_inputs = {2};
    params.flagged_inputs = {5, 10};
    params.num_ev = 1;
    params.num_ev_conv = 1;
    auto res = run_pipeline(params);
    BOOST_REQUIRE_EQUAL(res.eval0.size(), params.total_frames);
    verify_results(res, params, 1e-4, 1e-4, 1e-4, 1e-4f);
}

// With flag masking turned off the frames' flags are ignored. This is what
// protects a pipeline whose source does not populate the flags at all: an
// unpopulated flag array reads as every element being bad.
BOOST_AUTO_TEST_CASE(eigenN2Iter_flagged_inputs_ignored_when_disabled) {
    EigenStageTestParams params;
    params.total_frames = 4;
    params.num_elements = 16;
    params.flagged_inputs = {5, 10, 6};
    params.mask_flagged_inputs = false;
    params.num_ev = 1;
    params.num_ev_conv = 1;
    auto res = run_pipeline(params);
    // expected_masked_inputs() drops the flagged elements, so this expects an
    // unmasked decomposition over all 16 elements.
    verify_results(res, params, 1e-4, 1e-4, 1e-4, 1e-4f);
}

// A flagging change part way through the stream is picked up: the mask is
// rebuilt and the eigenvalue steps down by the element that went bad.
BOOST_AUTO_TEST_CASE(eigenN2Iter_flags_change_midstream) {
    EigenStageTestParams params;
    params.total_frames = 6;
    params.num_elements = 16;
    params.flagged_inputs = {3};
    params.flag_start_frame = 3;
    params.num_ev = 1;
    params.num_ev_conv = 1;
    auto res = run_pipeline(params);

    BOOST_REQUIRE_EQUAL(res.eval0.size(), params.total_frames);
    for (size_t idx = 0; idx < res.eval0.size(); ++idx) {
        const float expected = (float)params.num_elements - (idx >= 3 ? 1.0f : 0.0f);
        BOOST_CHECK_SMALL(static_cast<double>(std::abs(res.eval0[idx] - expected))
                              / (double)params.num_elements,
                          1e-4);
        // The flagged element drops out of the eigenvector only once flagged.
        const double amp = std::abs(res.evec0[idx][3]);
        if (idx >= 3) {
            BOOST_CHECK_SMALL(amp, 1e-4);
        } else {
            BOOST_CHECK_GT(amp, 1e-2);
        }
        // Rebuilding the mask mid-stream must not cost convergence.
        BOOST_CHECK_GE(res.erms[idx], 0.0f);
        BOOST_CHECK_LT(static_cast<double>(res.erms[idx]), 1e-4);
    }
}

// Flagging everything leaves too few elements to ask for num_ev eigenpairs, so
// the frame is reported as failed rather than decomposed. Without a failed_buf
// configured it falls through to out_buf with zeroed eigenpairs.
BOOST_AUTO_TEST_CASE(eigenN2Iter_all_inputs_flagged) {
    EigenStageTestParams params;
    params.total_frames = 2;
    params.num_elements = 16;
    params.num_ev = 1;
    params.num_ev_conv = 1;
    for (uint32_t i = 0; i < params.num_elements; ++i)
        params.flagged_inputs.push_back(i);
    auto res = run_pipeline(params);

    BOOST_REQUIRE_EQUAL(res.eval0.size(), params.total_frames);
    for (size_t idx = 0; idx < res.eval0.size(); ++idx) {
        BOOST_CHECK_EQUAL(res.eval0[idx], 0.0f);
        // Negative RMS marks a failed calculation.
        BOOST_CHECK_LT(res.erms[idx], 0.0f);
        for (const auto& v : res.evec0[idx])
            BOOST_CHECK_EQUAL(std::abs(v), 0.0f);
    }
}

// The diagonal bands can mask every product even when every input is good.
BOOST_AUTO_TEST_CASE(eigenN2Iter_all_products_masked) {
    EigenStageTestParams params;
    params.total_frames = 2;
    params.num_elements = 16;
    params.diagonal_bands_filled = {{0, params.num_elements}};
    const auto res = run_pipeline(params);
    BOOST_REQUIRE_EQUAL(res.erms.size(), params.total_frames);
    for (size_t i = 0; i < params.total_frames; i++) {
        BOOST_CHECK_EQUAL(res.erms[i], -std::numeric_limits<float>::max());
        BOOST_CHECK_EQUAL(res.eval0[i], 0.0f);
        BOOST_CHECK_EQUAL(res.eval1[i], 0.0f);
    }
}

// Run two independent EigenN2Iter pipelines concurrently within one process,
// each with its own buffers, stages, and CPU affinity. This exercises the
// path where two stage threads enter Blaze's shared-memory parallel code at
// the same time. The Blaze headers are patched (see
// cmake/Features/FeatureMath.cmake) to make the parallel-section guard
// per-thread; without that patch the static flag is shared process-wide
// and the concurrent calls throw "Nested parallel sections detected".
//
// The test verifies that both pipelines complete and that each one's
// eigendecomposition results match the single-pipeline tolerances.
static std::pair<EigenResults, EigenResults>
run_n2_pipeline_pair(const EigenStageTestParams& params_a, const EigenStageTestParams& params_b) {
    ensure_fakevis_patterns_registered();
    ensure_n2metadata_registered();
    BOOST_REQUIRE_EQUAL(params_a.num_elements, params_b.num_elements);
    BOOST_REQUIRE_EQUAL(params_a.num_ev, params_b.num_ev);

    static std::atomic<int> run_counter{0};
    const int rc = run_counter++;
    const std::string suffix = "_" + std::to_string(rc);
    struct Side {
        std::string label;
        EigenStageTestParams params;
        std::string eigen_name;
        std::string fake_name;
        std::string in_buf_name;
        std::string out_buf_name;
        std::unique_ptr<Buffer> in_buf;
        std::unique_ptr<Buffer> out_buf;
        std::unique_ptr<kotekan::Stage> eigen_stage;
        std::unique_ptr<kotekan::Stage> fake_stage;
    };
    std::array<Side, 2> sides;
    sides[0].label = "a";
    sides[0].params = params_a;
    sides[1].label = "b";
    sides[1].params = params_b;
    for (auto& s : sides) {
        s.eigen_name = "eigen_" + s.label + suffix;
        s.fake_name = "fake_" + s.label + suffix;
        s.in_buf_name = "in_buf_" + s.label + suffix;
        s.out_buf_name = "out_buf_" + s.label + suffix;
    }

    // Build one combined config with both pipelines so the global config
    // updater is applied exactly once.
    nlohmann::json cfg;
    cfg["log_level"] = "ERROR";
    cfg["num_ev"] = params_a.num_ev;
    cfg["dataset_manager"]["enable_state_caching"] = false;
    cfg["dataset_manager"]["use_dataset_broker"] = false;
    // Top-level cpu_affinity acts as a fallback for any stage that does not
    // override it (here, the FakeN2 producers).
    cfg["cpu_affinity"] = std::vector<int>{0};
    cfg["num_polarizations"] = 2;
    for (const auto& s : sides) {
        cfg[s.fake_name]["kotekan_stage"] = "FakeN2";
        cfg[s.fake_name]["freq_ids"] = std::vector<uint32_t>{0};
        cfg[s.fake_name]["num_elements"] = s.params.num_elements;
        cfg[s.fake_name]["num_frames"] = s.params.total_frames;
        cfg[s.fake_name]["cadence"] = 1.0;
        cfg[s.fake_name]["wait"] = false;
        cfg[s.fake_name]["out_buf"] = s.in_buf_name;
        cfg[s.fake_name]["mode"] = s.params.mode;
        cfg[s.fake_name]["kill_on_complete"] = false;
        cfg[s.fake_name]["sleep_after"] = 0.0;

        cfg[s.eigen_name]["kotekan_stage"] = "EigenN2Iter";
        cfg[s.eigen_name]["in_buf"] = s.in_buf_name;
        cfg[s.eigen_name]["out_buf"] = s.out_buf_name;
        cfg[s.eigen_name]["num_ev"] = s.params.num_ev;
        cfg[s.eigen_name]["diagonal_bands_filled"] = s.params.diagonal_bands_filled;
        cfg[s.eigen_name]["num_ev_conv"] = s.params.num_ev_conv;
        cfg[s.eigen_name]["cpu_affinity"] = s.params.cpu_affinity;
        if (s.params.num_blaze_workers > 0)
            cfg[s.eigen_name]["num_blaze_workers"] = s.params.num_blaze_workers;
        if (!s.params.exclude_inputs.empty())
            cfg[s.eigen_name]["exclude_inputs"] = s.params.exclude_inputs;
    }
    add_test_telescope_config(cfg);
    kotekan::Config conf;
    conf.update_config(cfg);
    kotekan::configUpdater::instance().apply_config(conf);
    Telescope::instance(conf);
    datasetManager::instance(conf);

    // Shared buffer metadata; both pipelines have the same shape.
    const size_t num_prod =
        kotekan::N2FrameDesc::get_num_prod(params_a.num_elements, N2Layout::FullUpperTri);
    const size_t frame_size = kotekan::N2FrameDesc::calculate_frame_size(params_a.num_elements,
                                                                         params_a.num_ev, num_prod);
    auto pool = metadataPool::create(2 * params_a.total_frames + 8, sizeof(N2Metadata), "n2_pool",
                                     "N2Metadata");
    auto n2_desc = std::make_shared<kotekan::N2FrameDesc>(params_a.num_elements, params_a.num_ev,
                                                          num_prod, N2Layout::FullUpperTri);

    kotekan::bufferContainer bc;
    for (auto& s : sides) {
        s.in_buf = std::make_unique<Buffer>(s.params.total_frames, frame_size, pool, s.in_buf_name,
                                            "N2", 0, false, false, std::vector<int>{}, true);
        s.out_buf =
            std::make_unique<Buffer>(s.params.total_frames, frame_size, pool, s.out_buf_name, "N2",
                                     0, false, false, std::vector<int>{}, true);
        s.in_buf->ensure_frame_desc(n2_desc);
        s.out_buf->ensure_frame_desc(n2_desc);
        bc.add_buffer(s.in_buf_name, s.in_buf.get());
        bc.add_buffer(s.out_buf_name, s.out_buf.get());
        // Hold the output frames so we can inspect them after the stage exits.
        s.out_buf->register_consumer("test_sink");
    }

    for (auto& s : sides) {
        s.eigen_stage = std::make_unique<EigenN2Iter>(conf, "/" + s.eigen_name, bc);
        s.fake_stage = std::make_unique<FakeN2>(conf, "/" + s.fake_name, bc);
    }

    // Start everything before waiting so both eigen stages spin up before
    // either has finished its frames — this is what reliably causes both
    // stages to be inside Blaze SMP code at the same time.
    for (auto& s : sides)
        s.eigen_stage->start();
    for (auto& s : sides)
        s.fake_stage->start();

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    auto done = [&]() {
        for (const auto& s : sides) {
            if (s.out_buf->get_num_full_frames() < (int)s.params.total_frames)
                return false;
        }
        return true;
    };
    bool timed_out = false;
    while (!done()) {
        if (std::chrono::steady_clock::now() > deadline) {
            timed_out = true;
            break;
        }
        std::this_thread::sleep_for(10ms);
    }

    for (auto& s : sides) {
        s.in_buf->send_shutdown_signal();
        s.out_buf->send_shutdown_signal();
    }
    for (auto& s : sides) {
        s.fake_stage->stop();
        s.eigen_stage->stop();
    }
    for (auto& s : sides) {
        s.fake_stage->join();
        s.eigen_stage->join();
    }

    if (timed_out)
        BOOST_FAIL("Timed out waiting for concurrent eigen pipelines.");

    auto collect = [](Buffer& out, const EigenStageTestParams& p) {
        EigenResults r;
        for (size_t f = 0; f < p.total_frames; ++f) {
            N2FrameView fv(&out, f);
            r.eval0.push_back(fv.eval[0]);
            if (p.num_ev > 1)
                r.eval1.push_back(fv.eval[1]);
            r.erms.push_back(fv.erms);
            std::vector<std::complex<float>> evec(fv.num_elements);
            for (size_t i = 0; i < fv.num_elements; ++i)
                evec[i] = fv.evec[i];
            r.evec0.emplace_back(std::move(evec));
        }
        return r;
    };
    return {collect(*sides[0].out_buf, params_a), collect(*sides[1].out_buf, params_b)};
}

BOOST_AUTO_TEST_CASE(eigenN2Iter_concurrent_pipelines) {
    // Matrix size matches the eigenN2Iter_iterative single-pipeline test so we
    // can reuse its tolerances; what this case adds is concurrent execution.
    //
    // Per-pipeline CPU affinity is kept to a single distinct core so the test
    // runs on minimal CI hosts (e.g. 2-core GitHub runners) as well as larger
    // machines. The race the patch guards against fires whenever two stages
    // are inside Blaze's parallel section at the same time, which is reliably
    // produced by kernel time-slicing even when the threads share a CPU.
    EigenStageTestParams params_a;
    params_a.total_frames = 6;
    params_a.num_elements = 16;
    params_a.cpu_affinity = {0};
    params_a.num_blaze_workers = 2;

    EigenStageTestParams params_b = params_a;
    params_b.cpu_affinity = {1};

    auto results = run_n2_pipeline_pair(params_a, params_b);
    verify_results(results.first, params_a, 1e-4, 1e-4, 1e-4, 1e-5f);
    verify_results(results.second, params_b, 1e-4, 1e-4, 1e-4, 1e-5f);
}

// A compact DishInputs frame holds the dense triangle over its own element axis, so the
// solver runs on it as on a FullUpperTri frame of the same size.
BOOST_AUTO_TEST_CASE(eigenN2Iter_dish_inputs) {
    ensure_n2metadata_registered();

    nlohmann::json cfg;
    cfg["log_level"] = "ERROR";
    cfg["cpu_affinity"] = std::vector<int>{0};
    cfg["num_polarizations"] = 2;
    cfg["num_ev"] = 1;

    cfg["n2buf"]["num_elements"] = 8;
    cfg["n2buf"]["num_ev"] = 1;
    cfg["n2buf"]["n2_layout"] = "DishInputs";

    cfg["eigen_di"]["kotekan_stage"] = "EigenN2Iter";
    cfg["eigen_di"]["in_buf"] = "in_buf";
    cfg["eigen_di"]["out_buf"] = "out_buf";
    cfg["eigen_di"]["num_ev_conv"] = 1;

    cfg["dataset_manager"]["enable_state_caching"] = false;
    cfg["dataset_manager"]["use_dataset_broker"] = false;

    // Four dishes, two of them Missing: DishInputs keeps the array dish and the RFI
    // antenna, elements {0, 1, 4, 5} of the eight-element full order.
    add_test_telescope_config(cfg);
    cfg["telescope"]["num_dishes"] = 4;
    cfg["telescope"]["dish_inputs"] = nlohmann::json::array({{{"dish_idx", 0},
                                                              {"grid_x_idx", 0},
                                                              {"grid_y_idx", 0},
                                                              {"feed_pos_disp_m", {0.0, 0.0, 0.0}},
                                                              {"coelev_disp_deg", 0.0},
                                                              {"type", "ArrayDish"},
                                                              {"label", "D00"}},
                                                             {{"dish_idx", 1},
                                                              {"grid_x_idx", 1},
                                                              {"grid_y_idx", 0},
                                                              {"feed_pos_disp_m", {0.0, 0.0, 0.0}},
                                                              {"coelev_disp_deg", 0.0},
                                                              {"type", "RFIDish"},
                                                              {"label", "R01"}},
                                                             {{"dish_idx", 2},
                                                              {"grid_x_idx", 2},
                                                              {"grid_y_idx", 0},
                                                              {"feed_pos_disp_m", {0.0, 0.0, 0.0}},
                                                              {"coelev_disp_deg", 0.0},
                                                              {"type", "Missing"},
                                                              {"label", "M02"}},
                                                             {{"dish_idx", 3},
                                                              {"grid_x_idx", 3},
                                                              {"grid_y_idx", 0},
                                                              {"feed_pos_disp_m", {0.0, 0.0, 0.0}},
                                                              {"coelev_disp_deg", 0.0},
                                                              {"type", "Missing"},
                                                              {"label", "M03"}}});

    kotekan::Config conf;
    conf.update_config(cfg);
    kotekan::configUpdater::instance().apply_config(conf);
    Telescope::instance(conf);
    datasetManager::instance(conf);

    // The compact frame: four elements standing for the connected {0, 1, 4, 5}, with a
    // dense triangle over its own element axis.
    const auto* tel = dynamic_cast<const CHORDTelescope*>(&Telescope::instance());
    BOOST_REQUIRE(tel != nullptr);
    const std::vector<uint64_t> expected_ids = {0, 1, 4, 5};
    BOOST_CHECK(tel->get_connected_elements(tel->fiducial_element_order()) == expected_ids);
    auto desc = std::make_shared<kotekan::N2FrameDesc>(conf, "/n2buf");
    BOOST_REQUIRE_EQUAL(desc->get_num_elements(), 4u);
    BOOST_REQUIRE_EQUAL(desc->get_product_list().size(), 10u);
    for (const auto& p : desc->get_product_list()) {
        BOOST_CHECK(p.input_a <= p.input_b);
        BOOST_CHECK(p.input_b < 4);
    }

    const size_t frame_size = desc->get_byte_size();
    auto pool = metadataPool::create(4, sizeof(N2Metadata), "n2_pool_di", "N2Metadata");
    Buffer in_buf(2, frame_size, pool, "in_buf", "N2", 0, false, false, std::vector<int>{}, true);
    Buffer out_buf(2, frame_size, pool, "out_buf", "N2", 0, false, false, std::vector<int>{}, true);
    in_buf.ensure_frame_desc(desc);
    out_buf.ensure_frame_desc(desc);
    in_buf.register_producer("test-producer");
    out_buf.register_consumer("test_sink");
    kotekan::bufferContainer bc;
    bc.add_buffer("in_buf", &in_buf);
    bc.add_buffer("out_buf", &out_buf);

    EigenN2Iter stage(conf, "/eigen_di", bc);
    stage.start();

    // One frame: rank-1 vis(a, b) = e^{i(a-b)} over the compact element axis, flags
    // all good -- the Missing elements are simply not in the frame.
    BOOST_REQUIRE(in_buf.wait_for_empty_frame("test-producer", 0) != nullptr);
    in_buf.allocate_new_metadata_object(0);
    auto meta = get_N2_metadata(&in_buf, 0);
    meta->freq_id = 0;
    meta->fpga_start_tick = 100;
    meta->frame_length_fpga_ticks = 100;
    {
        N2FrameView fv(&in_buf, 0);
        fv.zero_frame();
        const auto& prods = desc->get_product_list();
        for (size_t p = 0; p < prods.size(); ++p) {
            fv.vis[p] = std::polar(1.0f, float(prods[p].input_a) - float(prods[p].input_b));
            fv.weight[p] = 1.0f;
        }
        for (size_t i = 0; i < 4; ++i) {
            fv.flags[i] = 1.0f;
            fv.gain[i] = 1.0f;
        }
    }
    in_buf.mark_frame_full("test-producer", 0);

    const auto timeout = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (out_buf.get_num_full_frames() < 1) {
        BOOST_REQUIRE(std::chrono::steady_clock::now() < timeout);
        std::this_thread::sleep_for(10ms);
    }

    in_buf.send_shutdown_signal();
    out_buf.send_shutdown_signal();
    stage.stop();
    stage.join();

    N2FrameView out(&out_buf, 0);
    BOOST_CHECK_GT(out.erms, 0.0f); // converged
    BOOST_CHECK_CLOSE(out.eval[0], 4.0f, 1.0);
    std::vector<std::complex<float>> evec(4);
    for (size_t i = 0; i < 4; ++i)
        evec[i] = out.evec[i];
    check_phase_vector(evec, {}, 4, 1e-3, 1e-3);
}

struct MinBaselineResult {
    size_t num_short;
    float eval;
    float erms;
    std::vector<std::complex<float>> evec;
};

// Run EigenN2Iter with min_baseline_m on one DishInputs frame of a row of 8 dishes, one of
// them Missing, with the elements in input_order: rank-1 vis(a, b) = e^{i(a-b)}, with power
// added to every product of feeds closer than the minimum baseline.
static MinBaselineResult run_min_baseline(double min_baseline_m, ElementOrder input_order) {
    ensure_n2metadata_registered();

    const size_t num_dishes = 8;
    const size_t missing_dish = 2;
    const size_t n = 2 * (num_dishes - 1);

    nlohmann::json cfg;
    cfg["log_level"] = "ERROR";
    cfg["cpu_affinity"] = std::vector<int>{0};
    cfg["num_polarizations"] = 2;
    cfg["num_ev"] = 1;

    cfg["n2buf"]["num_elements"] = 2 * num_dishes;
    cfg["n2buf"]["num_ev"] = 1;
    cfg["n2buf"]["n2_layout"] = "DishInputs";

    // A name of its own for each run: the stage's metrics are registered under it
    static std::atomic<int> run_counter{0};
    const std::string eigen_name = "eigen_mb_" + std::to_string(run_counter++);
    cfg[eigen_name]["kotekan_stage"] = "EigenN2Iter";
    cfg[eigen_name]["in_buf"] = "in_buf";
    cfg[eigen_name]["out_buf"] = "out_buf";
    cfg[eigen_name]["num_ev_conv"] = 1;
    cfg[eigen_name]["max_iterations"] = 200;
    cfg[eigen_name]["min_baseline_m"] = min_baseline_m;
    cfg[eigen_name]["input_order"] = input_order;

    cfg["dataset_manager"]["enable_state_caching"] = false;
    cfg["dataset_manager"]["use_dataset_broker"] = false;

    // One row of dishes, one of them Missing
    add_test_telescope_config(cfg);
    cfg["telescope"]["num_dishes"] = num_dishes;
    nlohmann::json dishes = nlohmann::json::array();
    for (size_t d = 0; d < num_dishes; d++)
        dishes.push_back({{"dish_idx", d},
                          {"grid_x_idx", d},
                          {"grid_y_idx", 0},
                          {"feed_pos_disp_m", {0.0, 0.0, 0.0}},
                          {"coelev_disp_deg", 0.0},
                          {"type", d == missing_dish ? "Missing" : "ArrayDish"},
                          {"label", fmt::format("D{:02d}", d)}});
    cfg["telescope"]["dish_inputs"] = dishes;

    kotekan::Config conf;
    conf.update_config(cfg);
    kotekan::configUpdater::instance().apply_config(conf);
    Telescope::instance(conf);
    datasetManager::instance(conf);

    const auto* tel = dynamic_cast<const CHORDTelescope*>(&Telescope::instance());
    BOOST_REQUIRE(tel != nullptr);
    const std::vector<uint64_t> connected = tel->get_connected_elements(input_order);
    BOOST_REQUIRE_EQUAL(connected.size(), n);
    auto desc = std::make_shared<kotekan::N2FrameDesc>(conf, "/n2buf");
    BOOST_REQUIRE_EQUAL(desc->get_num_elements(), n);

    const size_t frame_size = desc->get_byte_size();
    auto pool = metadataPool::create(4, sizeof(N2Metadata), "n2_pool_mb", "N2Metadata");
    Buffer in_buf(2, frame_size, pool, "in_buf", "N2", 0, false, false, std::vector<int>{}, true);
    Buffer out_buf(2, frame_size, pool, "out_buf", "N2", 0, false, false, std::vector<int>{}, true);
    in_buf.ensure_frame_desc(desc);
    out_buf.ensure_frame_desc(desc);
    in_buf.register_producer("test-producer");
    out_buf.register_consumer("test_sink");
    kotekan::bufferContainer bc;
    bc.add_buffer("in_buf", &in_buf);
    bc.add_buffer("out_buf", &out_buf);

    EigenN2Iter stage(conf, "/" + eigen_name, bc);
    stage.start();

    BOOST_REQUIRE(in_buf.wait_for_empty_frame("test-producer", 0) != nullptr);
    in_buf.allocate_new_metadata_object(0);
    auto meta = get_N2_metadata(&in_buf, 0);
    meta->freq_id = 0;
    meta->fpga_start_tick = 100;
    meta->frame_length_fpga_ticks = 100;
    MinBaselineResult res{0, 0.0f, 0.0f, std::vector<std::complex<float>>(n)};
    {
        N2FrameView fv(&in_buf, 0);
        fv.zero_frame();
        const auto& prods = desc->get_product_list();
        // The element index is dish + num_dishes * polarization in CHORDBeamformer order
        // and polarization + 2 * dish in CHORDEarly order. Dishes are 6.3 m apart.
        const bool early = input_order == ElementOrder::CHORDEarly;
        for (size_t p = 0; p < prods.size(); ++p) {
            const size_t a = prods[p].input_a, b = prods[p].input_b;
            fv.vis[p] = std::polar(1.0f, float(a) - float(b));
            fv.weight[p] = 1.0f;
            const int64_t dish_a = early ? connected[a] / 2 : connected[a] % num_dishes;
            const int64_t dish_b = early ? connected[b] / 2 : connected[b] % num_dishes;
            if (std::abs(dish_a - dish_b) * 6.3 < min_baseline_m) {
                fv.vis[p] += 5.0f;
                res.num_short++;
            }
        }
        for (size_t i = 0; i < n; ++i) {
            fv.flags[i] = 1.0f;
            fv.gain[i] = 1.0f;
        }
    }
    in_buf.mark_frame_full("test-producer", 0);

    const auto timeout = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (out_buf.get_num_full_frames() < 1) {
        BOOST_REQUIRE(std::chrono::steady_clock::now() < timeout);
        std::this_thread::sleep_for(10ms);
    }

    in_buf.send_shutdown_signal();
    out_buf.send_shutdown_signal();
    stage.stop();
    stage.join();

    N2FrameView out(&out_buf, 0);
    res.eval = out.eval[0];
    res.erms = out.erms;
    for (size_t i = 0; i < n; ++i)
        res.evec[i] = out.evec[i];
    return res;
}

// With min_baseline_m, the products of feeds closer than that do not reach the
// decomposition. The feed positions must be those of the telescope's connected elements,
// which for a compact DishInputs frame are not the frame's own indices, in the frames'
// element order.
BOOST_AUTO_TEST_CASE(eigenN2Iter_min_baseline) {
    for (const ElementOrder order : {ElementOrder::CHORDBeamformer, ElementOrder::CHORDEarly}) {
        // 7 m masks each dish with itself and with its neighbours
        const MinBaselineResult res = run_min_baseline(7.0, order);
        const size_t n = res.evec.size();
        // Each element with itself, 7 dishes across polarizations, 5 pairs of neighbours
        BOOST_REQUIRE_EQUAL(res.num_short, n + 7 + 4 * 5);
        BOOST_CHECK_GT(res.erms, 0.0f); // converged
        BOOST_CHECK_CLOSE(res.eval, float(n), 1.0);
        check_phase_vector(res.evec, {}, n, 1e-3, 1e-3);
    }
}

// A min_baseline_m longer than every baseline leaves no product to decompose, so the frame
// is reported as failed.
BOOST_AUTO_TEST_CASE(eigenN2Iter_min_baseline_masks_everything) {
    const MinBaselineResult res = run_min_baseline(100.0, ElementOrder::CHORDBeamformer);
    const size_t n = res.evec.size();
    BOOST_REQUIRE_EQUAL(res.num_short, n * (n + 1) / 2);
    BOOST_CHECK_EQUAL(res.eval, 0.0f);
    BOOST_CHECK_LT(res.erms, 0.0f);
}
