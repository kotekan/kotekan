/*****************************************
@file
@brief Accumulation and gating of visibility data.
- N2Accumulate : public kotekan::Stage
*****************************************/
#ifndef N2_ACCUMULATE_HPP
#define N2_ACCUMULATE_HPP

#include "Config.hpp"            // for Config
#include "N2Util.hpp"            // for frameID
#include "Stage.hpp"             // for Stage
#include "Telescope.hpp"         // for Telescope
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "bufferGains.hpp"       // for gainsReader
#include "prometheusMetrics.hpp" // for Counter, MetricFamily
#include "timeUtil.hpp"          // for EOP

#include <complex>  // for complex
#include <cstdint>  // for int64_t, int32_t, uint64_t, uint32_t
#include <iosfwd>   // for ostream
#include <json.hpp> // for json
#include <mutex>    // for mutex
#include <optional> // for optional
#include <string>   // for string
#include <time.h>   // for timespec
#include <vector>   // for vector

using N2::frameID;

enum class N2VarianceMode : uint32_t { CHIMEv1 = 0, EvenOddPosDef = 1 };

std::string N2VarianceMode_to_string(const N2VarianceMode& m);
N2VarianceMode N2VarianceMode_from_string(const std::string& s);
std::ostream& operator<<(std::ostream& os, const N2VarianceMode& m);
std::string format_as(const N2VarianceMode& m);
void to_json(nlohmann::json& j, const N2VarianceMode& m);
void from_json(const nlohmann::json& j, N2VarianceMode& m);


/**
 * @class N2Accumulate
 * @brief Accumulate the high rate GPU output into integrated N2Buffers.
 *
 * This stage accumulates output from the N2k GPU correlator into integrated
 * visibility buffers.
 *
 * ACCUMULATION BINNING STRATEGY
 *
 * The GPU correlation frames are accumulated into bins. The binning strategy is
 * either by "fixed number of frames" (bin_in_ERA false) or by Earth Rotation Angle (ERA, bin_in_ERA
 * true). Both binning strategies ingest frames two at a time, so bins will always contain an even
 * number of frames, and bin boundaries will always occur at an even frame count. If second-stage
 * RFI excision (via the input RFIFrameMask) signals a frame should be dropped, both frames in the
 * pair are dropped.
 *
 * In "fixed number of frames" the beginning of bin 0 is at instrument start (seq = 0),
 * and each bin covers exactly sub_integration_ntime * num_subintegrations_per_bin fpga seq
 * numbers.
 *
 * In "ERA" binning the beginning of bin 0 is when ERA = 0 just before 2000 Jan 1 Noon. Every Earth
 * rotation (sidereal day) is divided into num_bins_per_rotation bins equally sized in ERA, with a
 * bin edge at ERA = 0.
 *
 * This stage will often come online after there is data in the pipeline (because of a node restart,
 * an X-engine restart, or simply a delay between F-engine activation and X-engine).  When started,
 * it will check if the first frame it sees is the start of a bin. If so it will immediately begin
 * accumulating. If not, it will drop frames until it sees the start of a bin, and then begin
 * accumulating. An accumulation ends when the stage sees that the next frame will be in a new bin.
 * At this point the accumulated visibility matrix is output, internal buffers and counters are
 * reset, and a new accumulation begins.
 *
 * The stage output is single-frequency N2FrameViews. At the end of an accumulation the stage loops
 * through the input frequencies, for each one produces an N2FrameView with associated metadata. The
 * frequencies are always released into the output buffer in the order they appear in the input
 * arrays (ie. round robin).  The output stream will see frames in the order: [T0F0 T0F1 T0F2 T1F0
 * T1F1 T1F2 ...]
 *
 * VARIANCE ESTIMATION
 *
 * The output N2FrameViews include the visibility matrix (normalized by the number of good fpga
 * samples in the accumulation) and the `weights`: the reciprocal of the estimated variance of the
 * visibilities.  Because the visibilities may have a linear drift (due to fringes, etc) we cannot
 * use the standard estimator, we want to measure the variance of the visibility apart from linear
 * drift. To accomplish this, both variance estimators currently implemented follow an "even-odd"
 * pattern, building up an estimate of the variance by differencing adjacent samples.  Schematically
 * for a data stream [x0 x1 x2 x3 x4...] both estimators build up a sum like:
 *
 *   S2 = (x1 - x0)^2 + (x3 - x2)^2 + (x5 - x4)^2 + ...
 *
 * Only using even-odd pairs in this manner produces a noisier estimate of the variance, but allows
 * for relatively simple normalization and improves memory bandwidth as frames can be loaded in
 * chunks of 2 and then dropped.
 *
 * The implemented estimators are "CHIMEv1" and "EvenOddPosDef".
 *
 * The "CHIMEv1" estimator is the original estimator used in CHIME. It differences the unnormalized
 * correlations directly, which produces a biased estimate if the number of samples in each frame
 * changes. A bias correction is applied, however, it is not guaranteed the resulting variance value
 * is positive definite.
 *
 * The "EvenOddPosDef" estimator sums Q_pair = n0*n1/(n0+n1) * |corr1/n1-corr0/n0|^2
 * over accepted pairs with samples in both frames. With k such pairs and N accepted samples,
 * the weight is N*k/Q. A pair with samples in only one frame contributes to the mean, but
 * not Q or k. The weight is zero if N, k or Q is zero, or if Q or the weight is nonfinite.
 * Q/(k*N) estimates the variance of the mean for independent sample errors with a common
 * variance and equal expected visibility within each pair after fringestopping. Masking
 * based on the data can break these assumptions. Taking its reciprocal does not give an
 * unbiased estimate of inverse variance. For Gaussian errors the weight's mean is
 * k/(k-1) times the inverse variance for cross-correlations and k/(k-2) for
 * autocorrelations, so it is infinite at k = 1 (k <= 2 for autocorrelations). Weights
 * from fewer than about 4 pairs are heavy-tailed and should be cut on k. Masking that
 * leaves single-frame pairs makes small k common.
 * The mean is V = sum_accepted corr / N, and the output conjugates the lower-triangular
 * input into upper-triangular order.
 *
 * The input streams must agree on coarse frequencies and on the correlation period, which
 * must equal sub_integration_ntime; correlation frames must be consecutive and start on a frame
 * boundary; the valid count plus packet loss, and the RFI count, must not exceed
 * sub_integration_ntime.
 *
 * TODO:    - radiometer_chi2
 *
 * num_integrations := samples_per_dataset / sub_integration_ntime
 * num_freq := num_freq_per_n2k_frame
 *
 * num_corr_blocks_lin := num_elements / 16
 * num_corr_blocks := num_corr_blocks_lin * (num_corr_blocks_lin + 1) / 2
 *
 * num_count_blocks_lin := num_elements / 8 / 8     # 8 for blocksize,
 *                                                  # 8 for downsampling
 * num_count_blocks := num_count_blocks_lin * (num_count_blocks_lin + 1) / 2
 *
 * @par Buffers
 * @buffer  in_buf          Correlation buffer from n2k. Blocked Lower Triangular.
 *      @buffer_format      NDArray int32 [num_integrations, num_freq, num_corr_blocks, 16, 16, 2]
 *      @buffer_metadata    chordMetadata
 * @buffer  in_counts_buf   Counts buffer from n2k. Blocked Lower Triangular
 *      @buffer_format      NDArray int32 [num_integrations, num_freq, num_count_blocks, 8, 8]
 *      @buffer_metadata    chordMetadata
 * @buffer  in_rficounts_buf  RFIcounts buffer, the count of bad (rfimask=0) samples in the RFI mask
 * in each n2k correlation.
 *         @buffer_format   NDArray int32 [num_integrations, num_freq]
 *         @buffer_metadata chordMetadata
 * @buffer  in_plcounts_buf  PLcounts buffer, the count of bad (plmask=0) samples in the PL mask
 * in each n2k correlation.
 *         @buffer_format   NDArray uint64 [num_integrations, num_freq]
 *         @buffer_metadata chordMetadata
 * @buffer  in_rfiframemask_buf  RFIFrameMask buffer, a mask marking specific correlator samples to
 * excise.
 *         @buffer_format   NDArray uint8 [num_integrations, num_freq]
 *         @buffer_metadata chordMetadata
 * @buffer  in_bad_feed_mask_buf  Optional bad feed mask (1 == good) in the input order, as
 * produced by bufferBadInputs and fed to the GPU, folded (AND) over each accumulation
 * bin into the output frames' per-element flags. Consumed 1:1 with the correlation
 * frames and checked against them by FPGA sequence number, so the recorded flags are
 * exactly the masks the GPU applied to the accumulated data. Each mask frame must be one
 * mask sample covering exactly one correlation frame. Without this input the flags are
 * all good.
 *         @buffer_format   NDArray int8 [1, num_polarizations, num_dishes]
 *         @buffer_metadata chordMetadata
 * @buffer  in_dtv_gate_buf  Optional DTV gate, 1 to keep and 0 to skip each correlation
 * sample of a frequency. Any other byte is malformed: it skips like 0, is counted in
 * kotekan_N2accumulate_dtv_gate_invalid_bytes_total, and does not stop the stage. Consumed
 * 1:1 with the correlation frames and checked against them like the RFI frame mask, and
 * against their upchannelization factor and index. The previous frame is held while the
 * next is read, so the buffer needs at least 2 frames. A pair is skipped when either sample is
 * not 1: it adds nothing to the visibilities, the variance or the valid count. Its received ticks
 * are left out of n_rfi_only_fpga_ticks and reported only in the metrics below. A pair the RFI
 * frame mask also skips is counted as RFI. Without this input every pair is kept.
 *         @buffer_format   NDArray uint8 [num_integrations, num_freq]
 *         @buffer_metadata chordMetadata
 * @buffer  in_gains_buf  Optional per-input complex gains, as produced by bufferGains: one
 * frame per posted update in the telescope's fiducial [P][D] order, independent of
 * @c input_order. The stage waits for the first frame, then polls at each correlation frame.
 * It records the newest gains in @c output_order when it writes a bin. It does not apply them
 * to the visibilities.
 * Without this input `gain` holds the sentinel -1+0j.
 *         @buffer_format   NDArray float32 [num_freq_per_n2k_frame, num_polarizations,
 *                          num_dishes, 2]
 *         @buffer_metadata chordMetadata, with the correlation frames' coarse_freq
 * @buffer  out_buf         The accumulated and tagged data. The metadata carries k, in either
 * variance mode, as n_usable_variance_pairs.
 *      @buffer_format N2Buffer. layout=FullUpperTri, num_ev=0
 *      @buffer_metadata N2Metadata
 *
 * @conf    num_freq_per_n2k_frame          int64_t Number of frequencies in
 *                                          buffers, required.
 * @conf    num_subintegrations_per_bin   int64_t Number of samples (subintegrations)
 *                                          to accumulate in each output frame. Default: 0.
 * @conf    packet_loss_is_scalar           bool    Whether the packet loss (ie. the counts
 *                                          matrix) is a scalar in dish element or not.  If so,
 *                                          all baselines use the same value from `counts`, the
 *                                          first element in the buffer. The `false` case has
 *                                          not been implemented.
 * @conf    samples_per_data_set            int64_t Total number of time samples covered by each
 *                                          input frame. nt_outer in n2k.
 * @conf    sub_integration_ntime           int64_t Number of time samples integrated in each
 *                                          entry in correlation and counts buffers.  n2_inner
 *                                          in n2k.
 * @conf    num_elements                    int64_t Number of elements (num_dish x num_pol) in
 *                                          the buffers.
 * @conf    do_fringestop                   bool    Whether to fringestop incoming correlations.
 *                                          Only stations the telescope fringestops (ArrayDish
 *                                          for CHORD) get phases, and the telescope phase
 *                                          center must be set. Default: False
 * @conf    fringestop_updatable_config     String  Optional path to an updatable config block
 *                                          with fields `enabled` (bool) and `valid_at_time_ns`
 *                                          (int64, instrument time). A change overrides
 *                                          do_fringestop from the first bin starting at or
 *                                          after valid_at_time_ns (0 means startup). Only one
 *                                          change can be pending at a time. A new post replaces
 *                                          a pending one. An update that enables
 *                                          fringestopping while the telescope phase center is
 *                                          not set stops kotekan.
 * @conf    input_order                     String. Ordering of data in input correlation matrix.
 *                                          Default: Telescope::fiducial_element_order()
 * @conf    output_order                    String. Ordering of data in ouput correlation matrix.
 *                                          Default: Telescope::fiducial_element_order()
 * @conf    rfi_first_stage_enabled_updatable_config  String. Optional path to the updatable
 *                                          config block that switches first-stage (GPU) RFI
 *                                          excision, the block cudaRFISKtilde subscribes to.
 *                                          Used to count the FPGA ticks of each output frame
 *                                          during which excision was on. Without this key the
 *                                          count is the whole frame.
 * @conf    dtv_mask_enabled_updatable_config  String. Optional path to the updatable config
 *                                          block that switches the DTV mask, the block
 *                                          DtvRfiMask subscribes to. Used to count the FPGA
 *                                          ticks of each output frame during which the mask
 *                                          was applied. Without this key the count is zero.
 *                                          The config value applies from startup. A POST
 *                                          applies from the first frame starting at or after
 *                                          valid_at_time_ns in the node's system time; 0, or
 *                                          a time already passed, applies from the next whole
 *                                          5 s at least 1 s ahead, as in DtvRfiMask. Every
 *                                          POST is kept until it applies (N2::SwitchSchedule).
 *
 * @par Metrics
 * The DTV metrics and the dtv reason exist only with in_dtv_gate_buf.
 * @metric  kotekan_N2accumulate_frac_flagged_fpga_ticks_dtv
 *      Fraction of each output frame's ticks received but skipped by the DTV gate, by freq_id.
 * @metric  kotekan_N2accumulate_skipped_frames
 *      Fraction of the sample pairs skipped in the last output frame, by freq_id and reason
 *      (rfi, dtv).
 * @metric  kotekan_N2accumulate_dtv_gate_full_frames
 *      Full DTV gate frames when a correlation frame is taken.
 * @metric  kotekan_N2accumulate_dtv_gate_correlation_buffer_full_total
 *      Correlation frames for which the correlation buffer was full after the wait for the
 *      DTV gate. The buffer can be full with no wait at all, so this alone does not show
 *      that the gate held back the GPU; read it with the wait time below.
 * @metric  kotekan_N2accumulate_dtv_gate_wait_microseconds_total
 *      Time spent waiting for DTV gate frames.
 * @metric  kotekan_N2accumulate_dtv_gate_invalid_bytes_total
 *      DTV gate bytes other than 0 and 1, each of which skipped its sample.
 */
class N2Accumulate : public kotekan::Stage {
public:
    N2Accumulate(kotekan::Config& config, const std::string& unique_name,
                 kotekan::bufferContainer& buffer_container);
    ~N2Accumulate() = default;

    /**
     * @brief The main thread function for N2Accumulate.
     *
     * This function is responsible for the main logic of the N2Accumulate class.
     */
    void main_thread() override;

    /**
     * @brief   Return a montonic index (counter) for the accumulation bin including seq.
     * Will increase by 1 for each accumulation bin. If bins are smaller than input frames, bins
     * will be skipped on output. The index may or may not begin at 0. Restart-safe.
     *
     * @param   seq   Sequence tick for the moment in question
     *
     * @return  The index value for this accumulation bin.
     */
    int64_t get_accum_abs_bin_idx(uint64_t seq);

    /**
     * @brief   Calculate the accumulation bin index at a given time for ERA-binning.
     * @param   t_inst  Instrument time to calculate the bin index.
     *
     * @return  The index value for this accumulation bin.
     */
    int64_t calculate_ERA_bin_idx_from_time(const timespec& t_inst);

    /**
     * @brief   Return the Earth Orientation Parameters (EOP) for this
     *          accumulation bin. This will be the EOP at the center of the bin.
     *
     * @param   accum_bin_idx   Index for the accumulation bin.
     *
     * @return  The EOP for the center of the bin.
     */
    EOP get_accum_bin_EOP(int64_t accum_bin_idx);

    /**
     * @brief   Check if the given sequence number is the beginning of the given accumulation bin.
     *
     * @param   seq     Sequence number of a visibility sample
     * @param   bin_idx Index of the accumulation bin to check.
     *
     * @return  true if seq is the start of the bin.
     */
    bool is_seq_start_of_bin(uint64_t seq, int64_t bin_idx);

    void accum_corr_and_var(int32_t* vis_f, float* weight_f, const int32_t* corr_t0_f,
                            const int32_t* corr_t1_f, double freq_MHz, EOP& target_eop, EOP& eop_t0,
                            EOP& eop_t1, int32_t count_t0, int32_t count_t1,
                            std::vector<std::complex<float>>& fringe_phase_t0,
                            std::vector<std::complex<float>>& fringe_phase_t1);

    /**
     * @brief Copy accumulated visibility matrix and weights to the output buffer,
     * reset the visibility and weights matrices.
     *
     * Helper function to keep code a bit more readable.
     *
     * @param in_frame_id The input frame ID.
     * @param in_rfiframemask_frame_id The input RFI frame mask ID.
     * @param out_frame_id The output frame ID.
     * @return bool True if successful, false otherwise.
     */
    bool output_and_reset(frameID& in_frame_id, frameID& in_rfiframemask_frame_id,
                          frameID& out_frame_id);

private:
    /// Queue an update from the `rfi_first_stage_enabled_updatable_config` block
    bool receive_rfi_first_stage_enabled(nlohmann::json& update);
    /// Queue an update from the `dtv_mask_enabled_updatable_config` block
    bool receive_dtv_mask_enabled(nlohmann::json& update);

    // Buffers to read/write
    Buffer* in_buf;               /// Buffer containing input correlations
    Buffer* in_counts_buf;        /// Buffer containing input counts
    Buffer* in_rficounts_buf;     /// Buffer containing input rficounts
    Buffer* in_plcounts_buf;      /// Buffer containing input plcounts
    Buffer* in_rfiframemask_buf;  /// Buffer containing input rfiframemask
    Buffer* in_bad_feed_mask_buf; /// Optional buffer containing the bad feed mask; may be null
    Buffer* in_dtv_gate_buf;      /// Optional buffer containing the DTV gate; may be null
    Buffer* in_gains_buf;         /// Optional buffer containing the gains to record; may be null
    Buffer* out_buf;              /// Output for the main vis dataset only

    // Parameters saved from the config files
    const int64_t _num_freq_per_n2k_frame;
    const bool _bin_in_ERA;
    const int64_t _num_subintegrations_per_bin;
    const uint32_t _num_bins_per_rotation;

    const bool _packet_loss_is_scalar;

    const int64_t _n_fpga_samples_per_n2k_frame;
    const int64_t _n_fpga_samples_per_n2k_correlation;
    int64_t _n_integrations_per_n2k_frame;

    const int64_t _num_polarizations; ///< Total number of telescope elements (~2 * num dishes)
    const int64_t _num_dishes;        ///< Total number of telescope elements (~2 * num dishes)
    const int64_t _num_elements;      ///< Total number of telescope elements (~2 * num dishes)

    const int _num_workers; ///< number of OpenMP threads to use to process data

    bool _do_fringestop; ///< Whether to fringestop the current accumulation bin
    /// Updatable config path for the fringestop setting; empty if not set
    const std::string _fringestop_config_path;
    /// Pending fringestop setting from updatable config; applied at a bin start
    std::mutex _fringestop_mutex;
    bool _next_do_fringestop;
    int64_t _next_fringestop_valid_at_seq;
    /// configUpdater callback: store the next fringestop setting and its valid-at seq
    bool receive_fringestop_enabled(nlohmann::json& json);
    /// Apply a pending fringestop setting to the bin starting at @c bin_start_seq
    void update_fringestop(int64_t bin_start_seq);
    const N2VarianceMode _variance_mode;
    const bool _debug_accum_mode;
    const bool _profile_info;
    const std::string _rfi_first_stage_config_path;
    /// First-stage RFI excision state, tracked in step with cudaRFISKtilde; `_next_*` hold a
    /// pending update
    std::mutex _rfi_first_stage_mutex;
    bool _rfi_first_stage_enabled;
    bool _next_rfi_first_stage_enabled;
    int64_t _next_rfi_first_stage_valid_at_seq;
    const std::string _dtv_mask_config_path;
    /// DTV mask state of the current frame, tracked in step with DtvRfiMask
    bool _dtv_mask_enabled;
    N2::SwitchSchedule _dtv_mask_switch;
    /// Whether receive_dtv_mask_enabled has had the config value, so later calls are POSTs
    bool _dtv_mask_config_read = false;


    // Some derived parameters

    int64_t _N2_num_products; ///< Number of products produced by the N2 correlator

    /// The correlation and counts matrices are "block" triangular matrices.
    /// The size of the blocks in the matrices are fixed.

    static constexpr int64_t _n2k_correlation_blocksize = 16; // THIS IS ALWAYS 16
    int64_t
        _n2k_correlation_lin_blocks; ///< Number blocks in the blocked correlation matrix from n2k
    int64_t _n2k_correlation_num_blocks;   ///< Total number of blocks in n2k's correlation matrix
    int64_t _n2k_correlation_num_products; ///< Total number of products in n2k's correlation matrix

    static constexpr int64_t _n2k_counts_blocksize = 8; // THIS IS ALWAYS 8
    int64_t _n2k_counts_lin_blocks;   ///< Linear number of blocks in the counts matrix
    int64_t _n2k_counts_num_blocks;   ///< Total number of blocks in the counts matrix
    int64_t _n2k_counts_num_products; ///< Total number of products in n2k's counts matrix

    // The below vectors are initialized in the constructor after _num_vis_products
    // and _num_freq_in_frame are known.
    std::vector<int32_t> _vis;
    std::vector<float> _var;
    // number of fpga samples, per frequency, in frame
    std::vector<int32_t> _n_valid_fpga_samples_in_vis;
    std::vector<float> _n_valid_sample_diff_sq_sum;
    std::vector<int32_t> _n_usable_variance_pairs; ///< Accepted pairs with samples in both frames
    std::vector<uint64_t> _n_rfi_samples_in_vis;
    std::vector<uint64_t> _n_pl_samples_in_vis;
    /// Received ticks of the pairs skipped by the DTV gate
    std::vector<uint64_t> _n_dtv_samples_in_vis;
    /// Bad feed mask folded (AND) over the current accumulation bin (1 == good), input order
    std::vector<uint8_t> _accum_bad_feed_mask;
    /// AND a bad feed mask frame (@c _num_elements bytes, input order) into @c _accum_bad_feed_mask
    void fold_bad_feed_mask_into_accum(const uint8_t* bad_feed_mask);
    /// Map the gains buffer's fiducial [P][D] order to the output element order.
    std::vector<int> _gain_reorder;
    /// The newest gains frame taken from @c in_gains_buf, [freq][element], fiducial order
    std::vector<N2::cfloat> _gains;
    /// Takes the newest frame of @c in_gains_buf; set when it is wired
    std::optional<gainsReader> _gains_reader;
    int64_t _vis_samples_in_out_frame;
    /// FPGA ticks of the current bin during which first-stage RFI excision was enabled
    uint64_t _n_rfi_first_stage_enabled_ticks;
    /// FPGA ticks of the current bin during which the DTV mask was applied
    uint64_t _n_dtv_mask_enabled_ticks;
    uint64_t _accum_fpga_start_tick;
    int64_t _accum_bin_idx;


    // The telescope
    const Telescope& _tel;

    // these must bye after _tel sine their initialization requires _tel
    const ElementOrder _input_order;  ///< ordering of data in input matrix
    const ElementOrder _output_order; ///< ordering of data in output matrix
    const std::vector<int> _reorder;  // cache of mapping input_order_index -> output_order_index

    const std::vector<vec3d_t>
        _feed_positions_m; ///< The position of each element in the telescope grid frame
    const std::vector<bool> _fringestop_mask; ///< Whether each element is fringestopped
    static constexpr std::complex<float> _sentinel_phase =
        std::complex<float>(2.0f, 2.0f); //  fringestop phases have |z| = 1.0

    // Prometheus metric for tracking valid and flagged sample counts
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& n_valid_gauge;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& n_pl_gauge;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& n_rfi_gauge;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& n_rfi_only_gauge;
    /// Fraction of ticks received but skipped by the DTV gate; only with in_dtv_gate_buf
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* n_dtv_gauge = nullptr;
};

#endif
