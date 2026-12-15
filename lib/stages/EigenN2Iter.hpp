/*****************************************
@file
@brief Stage for eigen-factoring the visibilities using an iterative method
- EigenN2Iter : public kotekan::Stage
*****************************************/
#ifndef EIGENN2ITER_HPP
#define EIGENN2ITER_HPP

#include "Config.hpp"            // for Config
#include "LinearAlgebra.hpp"     // for EigConvergenceStats
#include "N2Util.hpp"            // for movingAverage, cfloat
#include "Stage.hpp"             // for Stage
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "geoUtil.hpp"           // for vec3d_t
#include "prometheusMetrics.hpp" // for Gauge, MetricFamily

#include <blaze/Blaze.h> // for DynamicVector
#include <map>           // for map
#include <stdint.h>      // for uint32_t, int32_t
#include <string>        // for string
#include <utility>       // for pair
#include <vector>        // for vector


/**
 * @class EigenN2Iter
 * @brief Perform eigen factorization of the visibilities
 *
 * This task performs the factorization of the visibility matrix into
 * ``num_ev`` eigenvectors and eigenvalues and stores them in reserve space
 * in the ``N2Buffer``. They are stored in descending order of the eigenvalue.
 * Each eigenvector is phased so that its element for the first input with an
 * unmasked product is real and non-negative.
 *
 * This is performed by using a subspace iteration method with an augmented
 * Rayleigh-Ritz step and a progressive matrix completion of masked values.
 *
 * This stage is similar to EigenVisIter, but works on N2Buffer inputs/outputs,
 * and without the dataset tracking functionality.
 *
 * @par Buffers
 * @buffer in_buf The stream to eigen decompose. Must hold the full correlation
 *         triangle over the frame's own elements in the canonical order, i.e.
 *         n(n+1)/2 products (FullUpperTri, or a compact subset like DishInputs);
 *         the solver is otherwise blind to where the elements came from.
 *         @buffer_format N2Buffer structured
 *         @buffer_metadata N2Metadata
 * @buffer out_buf Output stream with the calculated eigen-pairs.
 *         @buffer_format N2Buffer structured
 *         @buffer_metadata N2Metadata
 * @buffer failed_buf Output stream to which buffers for which eigenvalues
 *         cannot be computed are sent. Leave empty to drop these frames.
 *         @buffer_format N2Buffer structured
 *         @buffer_metadata N2Metadata
 *
 * @conf  num_elements     Int. The number of elements (i.e. inputs) in the
 *                         correlator data.
 * @conf  block_size       Int. The block size of the packed data.
 * @conf  num_ev           UInt. The number of eigenvectors to be calculated as
 *                         an approximation to the visibilities.
 * @conf  diagonal_bands_filled     List of pairs of UInts, default empty. Ranges of diagonal
 *                         bands to mask out before the factorization. These are
 *                         iteratively filled within the eigen decomposition code.
 *                         Each pair is [start, end) indices of the band to be masked,
 *                         where 0 is the main diagonal, 1 is the first super-diagonal, etc.
 *                         Positive values should be provided as parameters, but both
 *                         super- and sub-diagonals are masked symmetrically.
 * @conf  block_fill_size  UInt, default 0. Mask out blocks of this size on the diagonal.
 * @conf  min_baseline_m   Float, default 0. If greater than zero, mask out the pairs of
 *                         elements whose feeds are closer than this many meters, each
 *                         element with itself included. These are filled like the
 *                         diagonal bands. The feed positions are the telescope's: a frame
 *                         element is the telescope's connected element of the same index
 *                         for a DishInputs buffer, and the array element of the same index
 *                         otherwise, both in `input_order`.
 * @conf  input_order      String, default Telescope::fiducial_element_order(). The
 *                         element order of the incoming frames. Only `min_baseline_m`
 *                         uses it.
 * @conf  exclude_inputs   List of UInts, optional. Inputs to exclude (rows and
 *                         columns to set to zero) in visibilities prior to
 *                         factorization. These are indices into the incoming
 *                         frame's elements, which for a compact subset buffer are
 *                         the subset's own indices, not the full array's.
 * @conf  mask_flagged_inputs  Bool, default false. Also mask the inputs the
 *                         incoming frame flags as bad, i.e. those whose entry in
 *                         the frame's per-element `flags` is zero (1.0 == good), on
 *                         top of what `exclude_inputs` names. Off by default so a
 *                         source that does not populate flags (every N2 producer
 *                         predating this option) keeps its old unmasked behaviour;
 *                         CHORD pipelines turn it on explicitly. The mask is rebuilt
 *                         when the set of zero flags changes.
 * @conf  tol_eval         Float, default 1e-6. Fractional change in evals must be less
 *                         than this for convergence.
 * @conf  tol_evec         Float, default 1e-5. Total eigenvector overlap must be less
 *                         than this.
 * @conf  max_iterations   UInt. Maximum number of iterations to compute.
 * @conf  num_ev_conv      UInt, default 0. Test the top `num_ev_conv` eigenpairs for
 *                         convergence, or all of them if zero. Each tested eigenvalue
 *                         must be finite and positive. On nonconvergence the stage
 *                         keeps the eigenpairs and writes a negative `erms`.
 * @conf  krylov           UInt, default 2. Size of the Krylov basis to use.
 * @conf  subspace         UInt, default 3. Number of subspace iteration substeps.
 * @conf  num_blaze_workers UInt, default 1. If greater than 0, set the number of
 *                          Blaze SMP worker threads used by this stage's
 *                          intra-op parallelization (per-stage with the OpenMP
 *                          backend; should match the size of cpu_affinity). 0 leaves
 *                          the OpenMP default, one thread per core of the process.
 *
 * @par Metrics
 * @metric kotekan_eigenN2iter_comp_time_seconds
 *         Time required to find eigenvectors. An exponential moving average over
 *         ~10 samples.
 * @metric kotekan_eigenN2iter_eigenvalue
 *         The value of each eigenvalue calculated, or the RMS.
 * @metric kotekan_eigenN2iter_iterations
 *         Number of iterations required to compute the last sample.
 * @metric kotekan_eigenN2iter_eigenvalue_convergence
 *         Eigenvalue convergence parameter of the last sample.
 * @metric kotekan_eigenN2iter_eigenvector_convergence
 *         Eigenvector convergence parameter of the last sample.
 * @metric kotekan_eigenN2iter_num_failed_eigencalc
 *         The number of failed eigenvector decompositions.
 * @metric kotekan_eigenN2iter_num_nonpositive_eigenvalues
 *         The number of frames reported as not converged only because a tested
 *         eigenvalue was not positive.
 * @metric kotekan_eigenN2iter_masked_elements
 *         The number of elements the current mask leaves no product for, from the
 *         config and from the incoming frames' flags together.
 * @metric kotekan_eigenN2iter_num_mask_updates
 *         The number of times the mask has been rebuilt. Rebuilds happen when
 *         the flags change, so a steadily climbing count means the flagging
 *         upstream is unstable.
 * @metric kotekan_eigenN2iter_num_insufficient_elements
 *         The number of frames not decomposed because no more elements were
 *         left unmasked than the `num_ev` eigenpairs requested.
 *
 *
 * @author Richard Shaw, Kiyoshi Masui
 */
class EigenN2Iter : public kotekan::Stage {

public:
    EigenN2Iter(kotekan::Config& config, const std::string& unique_name,
                kotekan::bufferContainer& buffer_container);
    virtual ~EigenN2Iter() = default;
    void main_thread() override;

private:
    // Update the prometheus metrics
    void update_metrics(int freq_id, double elapsed_time, const blaze::DynamicVector<float>& evals,
                        const EigConvergenceStats& stats);

    /**
     * @brief Calculate the mask to apply from the object parameters and the
     *        per-element flags in effect.
     *
     * @param num_elements  Number of elements in the frames being decomposed.
     * @param flags         Binarized per-element flags, zero for an element to
     *                      mask and one otherwise. All ones when
     *                      @c mask_flagged_inputs is off.
     * @param mask          The mask, built in place so that a rebuild does not
     *                      allocate.
     */
    void calculate_mask(size_t num_elements, const std::vector<float>& flags,
                        DynamicHermitian<float>& mask) const;

    Buffer* in_buf;
    Buffer* out_buf;
    Buffer* failed_buf;

    const size_t _num_eigenvectors;

    // Parameters for convergence
    const double _tol_eval;
    const double _tol_evec;
    const size_t _num_ev_conv;
    const size_t _max_iterations;
    const size_t _krylov;
    const size_t _subspace;

    /// Blaze SMP worker thread count for this stage
    uint32_t _num_blaze_workers;

    /// Parameters for masking the matrix
    std::vector<size_t> _exclude_inputs;
    const size_t _block_fill_size;
    std::vector<std::pair<size_t, size_t>> _diagonal_bands_filled;
    const double _min_baseline_m;
    /// Feed position of each frame element; empty unless `min_baseline_m` is set
    std::vector<vec3d_t> _feed_positions_m;

    /// Whether to also mask the inputs the incoming frames flag as bad
    const bool _mask_flagged_inputs;

    /// Keep track of the average write time, per frequency
    std::map<int, N2::movingAverage> calc_time_map;

    kotekan::prometheus::Gauge& comp_time_seconds_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& eigenvalue_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& iterations_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& eigenvalue_convergence_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& eigenvector_convergence_metric;
    kotekan::prometheus::Counter& num_failed_eigencalc;
    kotekan::prometheus::Counter& num_nonpositive_eigenvalues;
    kotekan::prometheus::Gauge& masked_elements_metric;
    kotekan::prometheus::Counter& num_mask_updates;
    kotekan::prometheus::Counter& num_insufficient_elements;
};

#endif
