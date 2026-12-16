#include "EigenN2Iter.hpp"

#include "CHORDTelescope.hpp" // for CHORDTelescope
#include "Config.hpp"         // for Config
#include "Hash.hpp"           // for operator!=, operator<
#include "LinearAlgebra.hpp" // for EigConvergenceStats, EigenMaskedSubspaceSolver, fill_mask, to_blaze_herm
#include "N2FrameDesc.hpp"       // for N2FrameDesc
#include "N2FrameView.hpp"       // for N2FrameView
#include "N2Util.hpp"            // for cfloat, frameID
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE, StageMakerTemplate
#include "Telescope.hpp"         // for Telescope, ElementOrder
#include "buffer.hpp"            // for allocate_new_metadata_object, mark_frame_empty, mark_fr...
#include "kotekanLogging.hpp"    // for DEBUG
#include "prometheusMetrics.hpp" // for Counter, Gauge, Metrics, MetricFamily

#include "fmt.hpp"      // for format, fmt
#include "gsl-lite.hpp" // for span

#include <atomic>        // for atomic_bool
#include <blaze/Blaze.h> // for setNumThreads
#include <cblas.h>       // for openblas_set_num_threads
#include <cmath>         // for fmax, isfinite
#include <complex>       // for complex
#include <cstdint>       // for uint32_t, int32_t
#include <deque>         // for deque
#include <exception>     // for exception
#include <functional>    // for _Bind_helper<>::type, bind, function
#include <limits>        // for numeric_limits
#include <memory>        // for make_unique
#include <regex>         // for match_results<>::_Base_type
#include <stdexcept>     // for runtime_error, out_of_range

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(EigenN2Iter);

EigenN2Iter::EigenN2Iter(Config& config, const std::string& unique_name,
                         bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&EigenN2Iter::main_thread, this)),

    in_buf(get_buffer("in_buf")), out_buf(get_buffer("out_buf")),
    failed_buf(config.exists(unique_name, "failed_buf") ? get_buffer("failed_buf") : nullptr),

    _num_eigenvectors(config.get<size_t>(unique_name, "num_ev")),

    // Convergence params
    _tol_eval(config.get_default<double>(unique_name, "tol_eval", 1e-6)),
    _tol_evec(config.get_default<double>(unique_name, "tol_evec", 1e-5)),
    _num_ev_conv(config.get_default<size_t>(unique_name, "num_ev_conv", 0)),
    _max_iterations(config.get_default<size_t>(unique_name, "max_iterations", 15)),
    _krylov(config.get_default<size_t>(unique_name, "krylov", 2)),
    _subspace(config.get_default<size_t>(unique_name, "subspace", 3)),

    // Blaze SMP thread count
    _num_blaze_workers(config.get_default<uint32_t>(unique_name, "num_blaze_workers", 1)),

    // Masking params
    _exclude_inputs(config.get_default<std::vector<size_t>>(unique_name, "exclude_inputs", {})),
    _block_fill_size(config.get_default<size_t>(unique_name, "block_fill_size", 0)),
    _diagonal_bands_filled(config.get_default<std::vector<std::pair<size_t, size_t>>>(
        unique_name, "diagonal_bands_filled", {})),
    _min_baseline_m(config.get_default<double>(unique_name, "min_baseline_m", 0.0)),
    _mask_flagged_inputs(config.get_default<bool>(unique_name, "mask_flagged_inputs", false)),

    comp_time_seconds_metric(
        Metrics::instance().add_gauge("kotekan_eigenN2iter_comp_time_seconds", unique_name)),
    eigenvalue_metric(Metrics::instance().add_gauge("kotekan_eigenN2iter_eigenvalue", unique_name,
                                                    {"eigenvalue", "freq_id"})),
    iterations_metric(
        Metrics::instance().add_gauge("kotekan_eigenN2iter_iterations", unique_name, {"freq_id"})),
    eigenvalue_convergence_metric(Metrics::instance().add_gauge(
        "kotekan_eigenN2iter_eigenvalue_convergence", unique_name, {"freq_id"})),
    eigenvector_convergence_metric(Metrics::instance().add_gauge(
        "kotekan_eigenN2iter_eigenvector_convergence", unique_name, {"freq_id"})),
    num_failed_eigencalc(
        Metrics::instance().add_counter("kotekan_eigenN2iter_num_failed_eigencalc", unique_name)),
    num_nonpositive_eigenvalues(Metrics::instance().add_counter(
        "kotekan_eigenN2iter_num_nonpositive_eigenvalues", unique_name)),
    masked_elements_metric(
        Metrics::instance().add_gauge("kotekan_eigenN2iter_masked_elements", unique_name)),
    num_mask_updates(
        Metrics::instance().add_counter("kotekan_eigenN2iter_num_mask_updates", unique_name)),
    num_insufficient_elements(Metrics::instance().add_counter(
        "kotekan_eigenN2iter_num_insufficient_elements", unique_name)) {

    in_buf->register_consumer(unique_name);
    out_buf->register_producer(unique_name);

    if (in_buf->buffer_type != "N2" || out_buf->buffer_type != "N2")
        FATAL_ERROR("EigenN2Iter stage requires an 'N2' buffer type for in_buf and out_buf.");

    // Validate that input and output buffers have N2 frame descriptors set
    auto in_desc = in_buf->require_frame_desc<kotekan::N2FrameDesc>();
    auto out_desc = out_buf->require_frame_desc<kotekan::N2FrameDesc>();
    // Validate num_elements and layout match
    if (in_desc->get_num_elements() != out_desc->get_num_elements()) {
        FATAL_ERROR("EigenN2Iter: Input and output buffer num_elements must match");
    }
    if (in_desc->get_n2_layout() != out_desc->get_n2_layout()) {
        FATAL_ERROR("EigenN2Iter: Input and output buffer n2_layout must match");
    }
    // Validate output buffer has correct num_ev for this stage
    if (out_desc->get_num_ev() != _num_eigenvectors) {
        FATAL_ERROR("EigenN2Iter: Output buffer num_ev ({:d}) does not match stage config ({:d})",
                    out_desc->get_num_ev(), _num_eigenvectors);
    }

    if (failed_buf) {
        failed_buf->register_producer(unique_name);
        // this replicates some of the tests on in_buf to not rely on previous tests
        if (failed_buf->buffer_type != "N2")
            FATAL_ERROR("EigenN2Iter stage requires 'N2' buffer type for failed_buf.");

        // Validate that input and failed buffers have N2 frame descriptors set
        auto failed_desc = failed_buf->require_frame_desc<kotekan::N2FrameDesc>();
        // Validate num_elements and layout match
        if (in_desc->get_num_elements() != failed_desc->get_num_elements()) {
            FATAL_ERROR("EigenN2Iter: Input and failed buffer num_elements must match");
        }
        if (in_desc->get_n2_layout() != failed_desc->get_n2_layout()) {
            FATAL_ERROR("EigenN2Iter: Input and failed buffer n2_layout must match");
        }
        // Validate failed buffer has correct num_ev for this stage
        if (failed_desc->get_num_ev() != 0) {
            FATAL_ERROR("EigenN2Iter: Failed buffer num_ev ({:d}) not 0",
                        failed_desc->get_num_ev());
        }
    }

    if (_min_baseline_m > 0.0) {
        // Frame element i is the telescope's i-th connected element for the compact
        // DishInputs layout, and array element i otherwise.
        const Telescope& tel = Telescope::instance();
        const ElementOrder order = config.get_default<ElementOrder>(unique_name, "input_order",
                                                                    tel.fiducial_element_order());
        std::vector<uint64_t> elements;
        if (in_desc->get_n2_layout() == N2Layout::DishInputs) {
            const CHORDTelescope* const chord_tel = dynamic_cast<const CHORDTelescope*>(&tel);
            if (chord_tel == nullptr)
                FATAL_ERROR("EigenN2Iter: n2_layout DishInputs requires a CHORDTelescope");
            elements = chord_tel->get_connected_elements(order);
            if (elements.size() != in_desc->get_num_elements())
                FATAL_ERROR("EigenN2Iter: DishInputs frames have {:d} elements but the "
                            "telescope has {:d} connected",
                            in_desc->get_num_elements(), elements.size());
        } else {
            for (uint64_t el = 0; el < in_desc->get_num_elements(); el++)
                elements.push_back(el);
        }
        for (const uint64_t el : elements)
            _feed_positions_m.push_back(tel.element_index_to_feed_position_m(el, order));
    } else if (_min_baseline_m < 0.0) {
        FATAL_ERROR("The `min_baseline_m` config parameter must not be negative.");
    }

    if (_num_ev_conv > _num_eigenvectors)
        FATAL_ERROR("The `num_ev_conv` config parameter ({:d}) must be less than or equal to "
                    "`num_ev` ({:d}).",
                    _num_ev_conv, _num_eigenvectors);
    if (_num_eigenvectors <= 0)
        FATAL_ERROR("The `num_ev` config parameter must be greater than zero.");
    if (_tol_eval <= 0)
        FATAL_ERROR("The `tol_eval` config parameter must be greater than zero.");
    if (_tol_evec <= 0)
        FATAL_ERROR("The `tol_evec` config parameter must be greater than zero.");
    if (_max_iterations == 0)
        FATAL_ERROR("The `max_iterations` config parameter must be greater than zero.");
    if (_krylov == 0)
        FATAL_ERROR("The `krylov` config parameter must be greater than zero.");
    if (_num_eigenvectors * _krylov > in_desc->get_num_elements())
        FATAL_ERROR("The Krylov subspace of `num_ev` * `krylov` = {:d} vectors cannot exceed the "
                    "{:d} elements of the input frames.",
                    _num_eigenvectors * _krylov, in_desc->get_num_elements());
}

// Whether a frame's flags match the binarized flags the cached mask was built
// from. The mask only depends on which flags are zero, so comparing binarized
// values keeps a fractional or NaN flag from forcing a rebuild of an identical
// mask every frame.
static bool flags_match(const std::vector<float>& applied, const gsl_lite::span<float>& flags) {
    if (applied.size() != flags.size())
        return false;
    for (size_t i = 0; i < applied.size(); i++) {
        if (applied[i] != (flags[i] != 0.0f ? 1.0f : 0.0f))
            return false;
    }
    return true;
}

void EigenN2Iter::main_thread() {

    frameID input_frame_id(in_buf);
    frameID output_frame_id(out_buf);
    // need to pass a valid buffer to avoid a segfault, even if failed_frame_id
    // is not used afterwards
    frameID failed_frame_id(failed_buf != nullptr ? failed_buf : out_buf);

    // The solver keeps every matrix it works on between frames, and each frame's
    // visibilities are unpacked into the same container, so after the first frame
    // nothing of the size of the visibility matrix is allocated per frame.
    EigenMaskedSubspaceSolver<cfloat> solver;
    const size_t num_ev_conv = _num_ev_conv == 0 ? _num_eigenvectors : _num_ev_conv;
    DynamicHermitian<cfloat> vis;
    DynamicHermitian<float> mask;
    uint32_t num_elements = 0;
    // Binarized per-element flags the cached mask was built from (any non-zero
    // incoming flag counts as good). Empty until the first frame forces a build.
    std::vector<float> applied_flags;
    size_t num_good_elements = 0;
    // When a degenerate-mask warning was last logged
    double last_degenerate_warn = 0.0;

    // Force serial BLAS so Blaze owns intra-op parallelism via its own OpenMP
    // path (per-stage team, inherits this stage's cpu_affinity). With a
    // multithreaded OpenBLAS we'd otherwise hit its process-global pool whose
    // affinity is fixed at first-call time and bleeds between concurrent
    // eigen stages.
    openblas_set_num_threads(1);
    if (_num_blaze_workers > 0)
        blaze::setNumThreads(_num_blaze_workers);

    while (!stop_thread) {

        // How this frame's decomposition converged; the eigenpairs stay in the solver
        EigConvergenceStats stats;
        bool failed = false;

        // Get input visibilities. We assume the shape of these doesn't change.
        DEBUG("EigenN2Iter waiting for input frame...");
        if (in_buf->wait_for_full_frame(unique_name, input_frame_id) == nullptr) {
            break;
        }
        DEBUG("EigenN2Iter got input frame.");
        N2FrameView input_frame(in_buf, input_frame_id);

        // The full correlation triangle over the frame's own elements: n(n+1)/2 products.
        // Necessary but not sufficient; FullUpperTri and compact subsets like DishInputs pass.
        const size_t num_prod_full =
            (size_t)input_frame.num_elements * (input_frame.num_elements + 1) / 2;
        if (input_frame.num_prod != num_prod_full) {
            FATAL_ERROR("Eigenvector calculations require a full correlation triangle: "
                        "{:d} elements need {:d} products, got {:d} (layout {}).",
                        input_frame.num_elements, num_prod_full, input_frame.num_prod,
                        N2Layout_to_string(input_frame.n2_layout));
        }

        // Start the calculation clock.
        double start_time = current_time();

        // (Re)build the mask when the element count changes or when the flags
        // differ from the cached mask. Flags change infrequently in normal operation,
        // so this should not happen often.
        const bool flags_changed =
            _mask_flagged_inputs && !flags_match(applied_flags, input_frame.flags);
        if (num_elements != input_frame.num_elements || flags_changed) {
            num_elements = input_frame.num_elements;
            applied_flags.assign(num_elements, 1.0f);
            if (_mask_flagged_inputs) {
                for (uint32_t i = 0; i < num_elements; i++)
                    applied_flags[i] = input_frame.flags[i] != 0.0f ? 1.0f : 0.0f;
            }

            calculate_mask(num_elements, applied_flags, mask);

            // Count the elements the mask leaves a product for.
            num_good_elements = 0;
            for (uint32_t i = 0; i < num_elements; i++) {
                if (blaze::sum(blaze::column(mask, i)) > 0.0f)
                    num_good_elements++;
            }

            masked_elements_metric.set(num_elements - num_good_elements);
            num_mask_updates.inc(1);
            INFO("Mask updated: {:d} of {:d} elements masked out.",
                 num_elements - num_good_elements, num_elements);
            if (num_good_elements <= _num_eigenvectors) {
                WARN("Only {:d} of {:d} elements are unmasked; solving for {:d} eigenpairs "
                     "needs more than that. Frames will be reported as failed until this "
                     "changes.",
                     num_good_elements, num_elements, _num_eigenvectors);
                last_degenerate_warn = current_time();
            }
        }

        // Perform the actual eigen-decomposition
        if (num_good_elements <= _num_eigenvectors) {
            // A decomposition needs more unmasked elements than the eigenpairs
            // requested. The mask update above warns once; re-warn every ten
            // minutes so a stream failing every frame stays visible in the logs.
            num_insufficient_elements.inc(1);
            failed = true;
            if (current_time() - last_degenerate_warn > 600.0) {
                WARN("Only {:d} of {:d} elements are unmasked; frames are still being "
                     "reported as failed.",
                     num_good_elements, num_elements);
                last_degenerate_warn = current_time();
            }
        } else {
            // A failure of LAPACK (runtime_error) or of blaze's checks on the frame's
            // data (invalid_argument: an autocorrelation with an imaginary part, say) is
            // a property of the frame data, which is then reported as failed. Anything
            // else, such as running out of memory, is a fault of the stage, not of the
            // frame, and stops kotekan.
            auto frame_failed = [&](const std::exception& e) {
                ERROR("Could not find eigenvalues after {:d} for frame fpga_seq {:d}: {:s}",
                      _max_iterations, input_frame.fpga_start_tick, e.what());
                num_failed_eigencalc.inc(1);
                failed = true;
            };
            try {
                // Copy the visibilities into the blaze container
                to_blaze_herm(input_frame.vis, vis);
                stats = solver.solve(vis, mask, _num_eigenvectors, _tol_eval, _tol_evec,
                                     _max_iterations, num_ev_conv, _krylov, _subspace);
            } catch (const std::runtime_error& e) {
                frame_failed(e);
            } catch (const std::invalid_argument& e) {
                frame_failed(e);
            } catch (const std::exception& e) {
                FATAL_ERROR("Eigendecomposition of frame fpga_seq {:d} failed with an error "
                            "that is not a property of its data: {:s}",
                            input_frame.fpga_start_tick, e.what());
            }
        }

        // Failed frames are routed to failed_buf when configured; otherwise they fall
        // through to out_buf with zero-filled eigenpairs.
        const bool route_to_failed = failed && failed_buf != nullptr;
        Buffer* const dest_buf = route_to_failed ? failed_buf : out_buf;
        frameID& dest_frame_id = route_to_failed ? failed_frame_id : output_frame_id;

        if (dest_buf->wait_for_empty_frame(unique_name, dest_frame_id) == nullptr) {
            break;
        }

        in_buf->pass_metadata(input_frame_id, dest_buf, dest_frame_id);

        N2FrameView dest_frame(dest_buf, dest_frame_id);
        // Copy over data, but skip all ev members which we'll set explicitly below
        dest_frame.copy_data(input_frame, {N2Field::eval, N2Field::evec, N2Field::erms});

        if (failed) {
            // HACK: negative RMS indicates a failed/non-converged calculation.
            dest_frame.erms = -std::numeric_limits<float>::max();
            dest_frame.emethod =
                N2EigenMethod::failed_iterative; // Specific type indicates code failure
            // failed_buf has num_ev == 0 (validated in the constructor) and so has no
            // eval/evec storage; only zero them when falling through to out_buf.
            if (!route_to_failed) {
                for (uint32_t i = 0; i < _num_eigenvectors; i++) {
                    dest_frame.eval[i] = 0.0f;
                    for (uint32_t j = 0; j < num_elements; j++) {
                        dest_frame.evec[i * num_elements + j] = {0.0f, 0.0f};
                    }
                }
            }
        } else {
            // Stop the calculation clock. This doesn't include time to copy stuff into
            // output buffers.
            double elapsed_time = current_time() - start_time;

            const auto& evals = solver.evals();
            const auto& evecs = solver.evecs();

            // Report eigenvalues to stdout.
            std::string str_evals = "";
            for (uint32_t i = 0; i < _num_eigenvectors; i++) {
                str_evals = fmt::format("{} {}", str_evals, evals[i]);
            }
            DEBUG("Found eigenvalues: {:s}, with RMS residuals: {:e}, in {:.3f} s. Took {:d}/{:d} "
                  "iterations.",
                  str_evals, stats.rms, elapsed_time, stats.iterations, _max_iterations);

            // Update Prometheus metrics
            update_metrics(input_frame.freq_id, elapsed_time, evals, stats);

            // A stable eigenpair of the masked matrix can have non-positive power.
            bool converged = stats.converged;
            for (uint32_t i = 0; i < _num_eigenvectors; i++) {
                int indr = _num_eigenvectors - 1 - i;
                dest_frame.eval[i] = evals[indr];
                if (i < num_ev_conv && (!std::isfinite(evals[indr]) || evals[indr] <= 0.0f))
                    converged = false;

                for (uint32_t j = 0; j < num_elements; j++) {
                    dest_frame.evec[i * num_elements + j] = evecs(j, indr);
                }
            }
            if (stats.converged && !converged)
                num_nonpositive_eigenvalues.inc(1);
            // Keep erms strictly negative on nonconvergence even for zero change.
            const float eps_eval = stats.eps_eval;
            dest_frame.erms =
                converged ? stats.rms : -std::fmax(eps_eval, std::numeric_limits<float>::min());
            dest_frame.emethod = N2EigenMethod::iterative;
        }

        // Finish up iteration.
        dest_buf->mark_frame_full(unique_name, dest_frame_id++);
        in_buf->mark_frame_empty(unique_name, input_frame_id++);
    }
}


void EigenN2Iter::update_metrics(int freq_id, double elapsed_time,
                                 const blaze::DynamicVector<float>& evals,
                                 const EigConvergenceStats& stats) {
    // Update average write time in prometheus
    auto& calc_time = calc_time_map[freq_id];
    calc_time.add_sample(elapsed_time);
    comp_time_seconds_metric.set(calc_time.average());

    // Output eigenvalues to prometheus
    for (uint32_t i = 0; i < _num_eigenvectors; i++) {
        eigenvalue_metric.labels({std::to_string(i), std::to_string(freq_id)})
            .set(evals[_num_eigenvectors - 1 - i]);
    }

    // Output RMS to prometheus
    eigenvalue_metric.labels({"rms", std::to_string(freq_id)}).set(stats.rms);

    // Output convergence stats
    std::vector<std::string> labels = {std::to_string(freq_id)};
    iterations_metric.labels(labels).set(stats.iterations);
    eigenvalue_convergence_metric.labels(labels).set(stats.eps_eval);
    eigenvector_convergence_metric.labels(labels).set(stats.eps_evec);
}


void EigenN2Iter::calculate_mask(size_t num_elements, const std::vector<float>& flags,
                                 DynamicHermitian<float>& mask) const {
    // Blaze does not bounds check element access in a release build, so a
    // config containing an out of bounds element would corrupt memory.
    for (auto iexclude : _exclude_inputs) {
        if (iexclude >= num_elements)
            FATAL_ERROR("The `exclude_inputs` entry {:d} is out of range for frames with {:d} "
                        "elements. These are indices into the incoming frame's elements, which "
                        "for a subsetted buffer are the subset's own indices.",
                        iexclude, num_elements);
    }
    for (const auto& br : _diagonal_bands_filled) {
        if (br.first > br.second || br.second > num_elements)
            FATAL_ERROR("The `diagonal_bands_filled` range [{:d}, {:d}) is not a valid band range "
                        "for frames with {:d} elements.",
                        br.first, br.second, num_elements);
        DEBUG("Masking diagonal bands [{:d}, {:d}).", br.first, br.second);
    }

    if (_min_baseline_m > 0.0 && _feed_positions_m.size() != num_elements)
        FATAL_ERROR("The `min_baseline_m` mask has the positions of {:d} elements, but the "
                    "frames have {:d}.",
                    _feed_positions_m.size(), num_elements);

    // The flags here are already binarized, as the solver's mask must be strictly binary.
    fill_mask(mask, num_elements, _exclude_inputs, flags, _diagonal_bands_filled, _block_fill_size,
              _feed_positions_m, _min_baseline_m);
}
