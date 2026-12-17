#ifndef KOTEKAN_STAGES_HDF5_N2_WRITE_HPP
#define KOTEKAN_STAGES_HDF5_N2_WRITE_HPP

#include "Config.hpp"            // for Config
#include "N2Layout.hpp"          // for N2Layout
#include "Stage.hpp"             // for Stage
#include "Telescope.hpp"         // for ElementOrder, freq_id_t
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "prometheusMetrics.hpp" // for Gauge, MetricFamily, Counter

#include <H5public.h>                  // for hsize_t
#include <N2FrameView.hpp>             // for N2FrameView
#include <N2Util.hpp>                  // for cfloat
#include <atomic>                      // for atomic
#include <cstdint>                     // for uint64_t, int64_t, int32_t, uint16_t, uint8_t
#include <highfive/H5DataType.hpp>     // for DataType
#include <highfive/H5File.hpp>         // for File
#include <highfive/H5PropertyList.hpp> // for DataSetCreateProps
#include <map>                         // for map
#include <memory>                      // for unique_ptr
#include <mutex>                       // for mutex
#include <optional>                    // for optional, nullopt
#include <stddef.h>                    // for size_t
#include <string>                      // for string, basic_string
#include <thread>                      // for thread
#include <utility>                     // for pair
#include <vector>                      // for vector

/**
 * @class N2FileData
 * @brief Buffer a full file worth of arrays in memory, then flush to disk
 * all at once.
 *
 * A file contains `num_file_t` time frames across `num_file_f` freqs. This class
 * holds all relevant arrays in their target on-disk layout, "transposed" so the
 * time-axis is fastest-varying, to facilitate large contiguous writes, rather
 * than writing as individual frames arrive. Additional bookkeeping regarding
 * the file (HDF5 handle, paths, open time) is also stored here. The file start
 * time (and therefore final file name) is determined by the timestamp of the
 * earliest frame in the file, so it cannot be set until all frames have arrived,
 * since frames of different frequencies may arrive out of temporal order.
 *
 * @par File layout
 * - Attributes: version, file_mode (CHORD/CHIME), abs_file_idx,
 *   num_file_t, num_elements, num_prod, num_ev, num_freq, n2_layout, err_sq_lim,
 *   weight_fixed_precision, telescope geometry (origin, orientations, dish maps), EOP
 *   tables, num_file_f.
 * - Index maps: /index_map/freq (MHz + width per file frequency), /index_map/freq_id and
 *   /index_map/freq_upchan_index (coarse channel and fine channel of each), /index_map/prod,
 *   per-element input tables over the frame's elements (/index_map/dish_idx, pol,
 *   grid_x_idx, grid_y_idx, feed_pos_disp_m, coelev_disp_deg, type, label), and
 *   /index_map/dish_positions_in_grid_coords per dish.
 * - Per-(f, p, t)/(f, t) datasets: /vis, /eval, /evec, /erms, /gain, /radiometer_chi2,
 * /frames_added, /frac_rfi_first_stage_enabled, /frac_dtv_mask_enabled,
 * /rfi_frame_excision_enabled, /rfi_frame_excision_num, /rfi_frame_excision_threshold,
 * /rfi_frame_excision_fraction, /fringestop_enabled; vis_weight, flags,
 *   valid_fpga_count, rfi_fpga_count, rfi_only_fpga_count, pl_fpga_count,
 *   variance_pair_count, frac_lost, frac_rfi, frac_rfi_only, and frac_pl live at the root
 *   (CHORD) or under /flags when file_mode == CHIME.
 * - Per-time metadata: /fpga_start_tick, /frame_length_fpga_ticks,
 *   /time_center_ut1_ns, /bin_ut1_ns, /bin_start_ERA_deg, /bin_end_ERA_deg,
 *   /bin_start_ERAL, /bin_end_ERAL.
 * - /config_json grows on flush with snapshots from configTracker.
 *
 * @par Chunking and compression
 * - Chunk caps: blocksize_f (frequency), blocksize_p (product/element),
 *   blocksize_t (time). A value of 0 leaves the dimension size unchanged.
 * - Compression: compression="none" (default) or "deflate" (zlib; default level 4
 *   when compression_level=0).
 * - use_bitshuffle=true adds the bitshuffle filter and uses compression as the
 *   backend ("none", "zstd", "lz4"); compression_level=0 maps to level 9.
 *   Required HDF5 plugins must be available at runtime.
 * - err_sq_lim > 0 rounds each visibility to a precision set by its weight, and
 *   weight_fixed_precision > 0 rounds each weight to that relative precision, so the
 *   compressor can drop the cleared low mantissa bits. Products with a weight that is
 *   zero, negative or nonfinite are stored unchanged.
 */
class N2FileData {
public:
    enum FileMode { CHORD, CHIME };

    // Structural information and fixed sizes
    const size_t num_elements;        // number of inputs / elements
    const size_t num_prod;            // number of products
    const size_t num_ev;              // number of eigenvectors/values
    const ElementOrder input_order;   // element ordering on input frameviews.
    const freq_id_t min_file_freq_id; // coarse freq_id of the first file frequency
    const size_t freq_upchan_factor;  // fine channels per coarse channel
    const size_t num_file_f;          // number of (fine) frequencies
    const size_t num_file_t;          // frames ("time" dimension)

    // file bookkeeping owned by this object
    const FileMode file_mode;           // CHORD or CHIME (or other?)-type file
    const size_t blocksize_f;           // frequency block size for chunking
    const size_t blocksize_p;           // product/element block size for chunking
    const size_t blocksize_t;           // time block size for chunking
    const std::string compression;      // compression type
    const size_t compression_level;     // gzip compression level
    const bool use_bitshuffle;          // whether to use bitshuffle filter
    const float err_sq_lim;             // vis truncation limit (0 = off)
    const float weight_fixed_precision; // relative weight truncation precision (0 = off)
    const double open_wall_s;           // time opened
    const uint64_t abs_file_idx;        // absolute file index (abs_time_idx / num_file_t)
    const std::string base_dir;         // base output directory (without /.partial)
    const std::string
        baseband_gain_file;             // Path to gains HDF5 file. If empty, gains are not written.
    const int baseband_gain_update_idx; // update_time index (-1 = latest)
    const std::string partial_filepath; // working on-disk location
    const N2Layout n2_layout;           // visibility (N2) layout

    double last_update_wall_s;               // last frame receipt
    std::unique_ptr<HighFive::File> h5_file; // Working on-disk HDF5 file handle
    std::optional<size_t> gains_file_hash =
        std::nullopt; // hash of gains file contents at copy time

protected:
    // Datasets to be stored until ready to write
    // f = freq, p = prod, e = eigen, i = input, t = time, k = threshold, pp = pol_prod
    std::vector<N2::cfloat> vis;               // (f, p, t)
    std::vector<float> vis_weight;             // (f, p, t)
    std::vector<float> eval;                   // (f, e, t)
    std::vector<N2::cfloat> evec;              // (f, e, i, t)
    std::vector<float> erms;                   // (f, t)
    std::vector<N2::cfloat> gain;              // (f, i, t)
    std::vector<uint64_t> valid_fpga_count;    // (f, t)
    std::vector<uint64_t> rfi_fpga_count;      // (f, t)
    std::vector<uint64_t> rfi_only_fpga_count; // (f, t)
    std::vector<uint64_t> pl_fpga_count;       // (f, t)
    std::vector<uint64_t> variance_pair_count; // (f, t) ; uses n_usable_variance_pairs
    std::vector<float> frac_lost;              // (f, t) ; uses n_valid_fpga_ticks
    std::vector<float> frac_rfi;               // (f, t) ; uses n_rfi_fpga_ticks
    std::vector<float> frac_rfi_only;          // (f, t) ; uses n_rfi_only_fpga_ticks
    std::vector<float> frac_pl;                // (f, t) ; uses n_pl_fpga_ticks
    std::vector<float> flags;                  // (f, i, t)
    std::vector<float> radiometer_chi2;        // (f, t, pp)
    // (f, t) ; uses n_rfi_first_stage_enabled_fpga_ticks
    std::vector<float> frac_rfi_first_stage_enabled;
    // (f, t) ; uses n_dtv_mask_enabled_fpga_ticks
    std::vector<float> frac_dtv_mask_enabled;
    // (f, t) ; 0 or 1, written as bool (std::vector<bool> has no 2-D write)
    std::vector<uint8_t> rfi_frame_excision_enabled;
    std::vector<uint8_t> fringestop_enabled;
    std::vector<int32_t> rfi_frame_excision_num;     // (f, t)
    std::vector<float> rfi_frame_excision_threshold; // (f, t, k)
    std::vector<float> rfi_frame_excision_fraction;  // (f, t, k)

    // t-dependent metadata
    std::vector<uint64_t> fpga_start_tick;         // (t)
    std::vector<uint64_t> frame_length_fpga_ticks; // (t)
    std::vector<uint64_t> bin_abs_index;           // (t)
    std::vector<int64_t> time_center_t_inst_ns;    // (t)
    std::vector<int64_t> time_center_ut1_ns;       // (t)
    std::vector<int64_t> bin_t_inst_ns;            // (t)
    std::vector<int64_t> bin_ut1_ns;               // (t)
    std::vector<double> bin_delta_ut1_inst;        // (t)
    std::vector<double> bin_era_deg;               // (t)
    std::vector<double> bin_xp_as;                 // (t)
    std::vector<double> bin_yp_as;                 // (t)
    std::vector<double> bin_start_ERA_deg;         // (t)
    std::vector<double> bin_end_ERA_deg;           // (t)
    std::vector<double> bin_start_ERAL_deg;        // (t)
    std::vector<double> bin_end_ERAL_deg;          // (t)

    // Tracking what (f, t) pairs have been added
    std::vector<uint8_t> added_ft; // size = num_file_f * num_file_t
    size_t added_count = 0;        // number of (f, t) frames added

private:
    /// Create (or check existence of) an attribute
    template<typename T>
    void _check_create_attribute(HighFive::File& file, const std::string& name,
                                 const T& value) const;

    /// Create (or check existence of) a dataset
    void _check_create_dataset(HighFive::File& file, const std::string& name,
                               const std::vector<hsize_t>& dims,
                               const std::vector<std::string>& dim_names,
                               const HighFive::DataType& dtype,
                               HighFive::DataSetCreateProps props) const;
    /// Dataset creation properties carrying this file's compression filters.
    HighFive::DataSetCreateProps _compressed_props() const;

    /// Open/create/init datasets in h5 file
    std::unique_ptr<HighFive::File> _open_or_create_file(const std::string& filepath,
                                                         const uint64_t num_file_t_,
                                                         const N2FrameView& fv,
                                                         const FileMode file_mode) const;

public:
    enum class AddFrameStatus { Success, OutOfBounds, Duplicate, MetadataMismatch };

    N2FileData(FileMode file_mode_, uint64_t num_file_t_, const N2FrameView& fv,
               const double open_wall_s_, const uint64_t abs_file_idx_,
               const ElementOrder input_order_, const freq_id_t min_file_freq_id_,
               const size_t num_file_coarse_f_, const size_t freq_upchan_factor_,
               const size_t blocksize_f_, const size_t blocksize_p_, const size_t blocksize_t_,
               const std::string compression_, const size_t compression_level_,
               const bool use_bitshuffle_, const float err_sq_lim_,
               const float weight_fixed_precision_, const std::string base_dir_,
               const std::string baseband_gain_file_, const int baseband_gain_update_idx_ = -1);

    /**
     * @brief Add a frame of data at the computed time index.
     * @param fv      Frame view containing data.
     * @param t_index Time index within this file block (0..num_file_t-1).
     *
     * @returns status describing whether the frame was accepted.
     */
    AddFrameStatus add_frame(const N2FrameView& fv, size_t t_index);

    /// Get the final filename for this file based on earliest fpga tick in the frame.
    /// May return std::nullopt if no frames have been added yet,
    /// so earliest time is unknown. If earlier frames are later added,
    /// this method may return a different filename.
    std::optional<std::string> _get_final_filename();

    /// Flush buffered data to the associated dataset, always writing the
    /// entire time range [0 .. num_file_t-1] regardless of which frames were
    /// populated. Returns true if a write occurred, false on error.
    /// Although errors are logged, no further action is taken by this class, and
    /// an attempt is made to write data regardless.
    bool flush_to_disk();

    /// The [start, end) FPGA tick span of the frames added so far; {0, 0} when none.
    std::pair<std::uint64_t, std::uint64_t> fpga_tick_span() const;

    /// The /bad_feed_mask group, see hdf5N2Write's in_bad_feed_mask_buf. It has one column per
    /// mask stream; mask rows are appended as the file's time bins arrive.
    bool bad_feed_mask_started = false;
    std::uint64_t bad_feed_mask_next_seq = 0; // first grid sample not yet appended
    /// Create /bad_feed_mask for `num_stream` streams of at most `num_freq` frequencies each,
    /// masks being `num_pol` x `num_dish` elements.
    void create_bad_feed_mask(std::size_t num_stream, std::size_t num_freq, std::size_t num_pol,
                              std::size_t num_dish);
    /// Append mask rows: one FPGA seq per row, masks flattened as (row, stream, pol, dish).
    void append_bad_feed_mask(const std::vector<std::uint64_t>& seqs,
                              const std::vector<std::int8_t>& masks);
    /// Write each stream's coarse frequencies, flattened as (stream, freq_in_stream), -1 padded.
    void write_bad_feed_mask_freqs(const std::vector<std::int32_t>& table);
    /// The science frequency ids with at least one frame in this file.
    std::vector<std::int32_t> freq_ids_with_frames() const;

    /// Close the associated dataset handle if open.
    void close();

    /// Check if all (f, t) pairs have been added
    bool full() const {
        return added_count == num_file_f * num_file_t;
    }

    double completion_fraction() const {
        const size_t expected = num_file_f * num_file_t;
        return expected > 0 ? static_cast<double>(added_count) / static_cast<double>(expected)
                            : 0.0;
    }

    // Accessors for internal storage (index calculation)
    /// Get the index for a (f, p, t) triplet
    inline size_t idx_fpt(size_t f, size_t p, size_t t) const {
        return num_file_t * (num_prod * f + p) + t; // (f, p, t)
    }
    /// Get the index for a (f, e, t) triplet
    inline size_t idx_fet(size_t f, size_t e, size_t t) const {
        return num_file_t * (num_ev * f + e) + t; // (f, e, t)
    }
    /// Get the index for a (f, e, i, t) quadruplet
    inline size_t idx_feit(size_t f, size_t e, size_t i, size_t t) const {
        return num_file_t * (num_elements * (num_ev * f + e) + i) + t; // (f, e, i, t)
    }
    /// Get the index for a (f, i, t) triplet
    inline size_t idx_fit(size_t f, size_t i, size_t t) const {
        return num_file_t * (num_elements * f + i) + t; // (f, i, t)
    }
    /// Get the index for a (f, t) pair
    inline size_t idx_ft(size_t f, size_t t) const {
        return num_file_t * f + t; // (f, t)
    }

    /// Get the number of added frames (ie. (f, t) pairs)
    inline size_t get_added_count() const {
        return added_count;
    }

    /// Get the number of added frames (ie. (f, t) pairs)
    inline size_t get_expected_count() const {
        return num_file_t * num_file_f;
    }
};

/**
 * @class hdf5N2Write
 * @brief Buffered-transpose writer: buffers sequential time frames and writes HDF5 files.
 *
 * This stage groups frames into windows of fixed-number-of-frames `num_file_t`
 * based on their absolute time index, buffers a complete (num_file_f *
 * num_file_t) block per output file in memory (via N2FileData), and writes all
 * arrays to disk in large contiguous slabs. Missing frames stay zero-filled in
 * the output; /frames_added records which (f, t) pairs were present and
 * frac_lost remains 1.0 where frames were absent. Files are first written to
 * `<base_dir>/.partial/vis_<abs_idx>.h5` and renamed to
 * `vis_<abs_idx>_<YYYYMMDDThhmmss>_<nsec>.h5` based on the earliest
 * fpga_start_tick in the file; if that finalized name already exists when a new
 * window is opened, late frames are dropped. Partial files are finalized when
 * full, after `late_frame_grace_seconds` of inactivity once later windows
 * arrive, or during shutdown.
 *
 * @par Buffers
 * @buffer in_buf  Input visibility buffer
 *     @buffer_format VisBuffer
 *     @buffer_metadata N2Metadata
 * @buffer in_bad_feed_mask_buf  Optional bad feed mask streams as applied by the X-engine: one
 *     frame per correlation frame per X-engine half, stamped with the FPGA seq of the
 *     first sample it was applied to, the samples per frame (time_downsampling_fpga) and
 *     the coarse frequencies of the half that applied it. Stream k owns the frequency ids
 *     with (freq_id - min_science_freq_id) % num_bad_feed_mask_streams == k; a frame with a
 *     frequency outside the band, frequencies of more than one stream, a stream's frequency
 *     list changing, or a second frame for a seq already held stops the stage.
 *     Taken in on a dedicated thread. Each output file gets a /bad_feed_mask group: one row per
 *     mask frame over the file's FPGA tick span, one column per stream, -1 where a
 *     stream's frame did not arrive, and the streams' frequency lists. A frequency with
 *     data whose stream has not registered is recorded as -1 rows and logged; one whose
 *     registered stream does not list it stops the stage. Without this input no
 *     /bad_feed_mask group is written.
 *     @buffer_format NDArray int8 [1, num_polarizations, num_dishes]
 *     @buffer_metadata chordMetadata
 *
 * @par Configuration
 * @conf in_buf                   String. N2 buffer supplying frames (`buffer_type` must be "N2").
 * @conf in_bad_feed_mask_buf           String. Optional; see the buffer description above.
 * @conf num_bad_feed_mask_streams UInt. Number of X-engine mask streams, one per X-engine half;
 *                                required with in_bad_feed_mask_buf.
 * @conf base_dir                 String. Output directory (absolute or relative to the process
 *                                working directory where kotekan was invoked). An acquisition
 *                                subdirectory `acq_YYYYMMDD_HHMMSS_NNNNNNNNN` is appended
 *                                automatically at startup; `<base_dir>/<acq>/` and
 *                                `<base_dir>/<acq>/.partial` are created.
 * @conf num_file_t               UInt. Number of time frames per file (`t_index = abs_time_idx %
 *num_file_t`).
 * @conf blocksize_f              UInt. Chunk cap for the frequency dimension (default: 16).
 * @conf blocksize_p              UInt. Chunk cap for product/element dimensions (default: 16).
 * @conf blocksize_t              UInt. Chunk cap for the time dimension (default: num_file_t).
 * @conf compression              String. "none" (default) or "deflate" for zlib; also "zstd" or
 *                                "lz4" when paired with bitshuffle.
 * @conf compression_level        UInt. Codec level (0 picks 4 for deflate, 9 for bitshuffle).
 * @conf use_bitshuffle           Bool. Enable bitshuffle with the selected backend codec (default:
 *                                false).
 * @conf err_sq_lim               Float. Truncate each visibility component with an error of at
 *                                most `sqrt(0.5 * err_sq_lim / weight)`, as VisTruncate does
 *                                (default: 0, off). Must be finite. Requires a compressor:
 *                                deflate, or bitshuffle with zstd or lz4.
 * @conf weight_fixed_precision   Float. Truncate each weight with a relative error of at most
 *                                this, in [0, 1) (default: 0, off). The visibility error
 *                                above uses the truncated weight. Requires a compressor, as
 *                                for err_sq_lim.
 * @conf baseband_gain_file       String. Path to the digital gains HDF5 file. If empty (default),
 *                                gains are not written. Mutually exclusive with
 *                                `baseband_gain_host_info`.
 * @conf baseband_gain_host_info  String. Absolute config path (e.g. `/fpga_controller`) to a block
 *                                that exposes `host`, `port`, and an optional `gains_endpoint`
 *                                (default `/get-current-gain-file`). At startup the gains HDF5
 *                                file is fetched once over plain HTTP from
 *                                `http://<host>:<port><gains_endpoint>` into
 *                                `<base_dir>/.partial/baseband_gains.h5` and then used as if it
 *                                had been provided via `baseband_gain_file`. Mutually exclusive
 *                                with `baseband_gain_file`.
 * @conf baseband_gain_update_idx Int. Index along the update_time axis to read from the gains
 *                                file (-1 = latest, default: -1).
 * @conf late_frame_grace_seconds UInt. Grace period in seconds for late frames (default: 60).
 * @conf max_frames               Int. Stop writing after this many frames (-1 = unlimited).
 * @conf input_order              ElementOrder. The element order of input buffer.
 * @conf input_upchannelization_factor UInt. Fine channels U per coarse channel in the input
 *                                (default 1). Every frame must carry freq_upchan_factor U; its
 *                                file frequency is (freq_id - min_freq_id) * U + freq_upchan_index.
 * @conf min_freq_id              UInt. Coarse freq_id of the first file frequency (default: the
 *                                telescope's min_science_freq_id).
 * @conf max_freq_id              UInt. Coarse freq_id of the last file frequency (default: the
 *                                telescope's max_science_freq_id).
 *
 * @par Metrics
 * @metric kotekan_hdf5N2Write_write_time_seconds        Duration to write the last flush
 * @metric kotekan_hdf5N2Write_n_datasets                Number of datasets currently open
 * @metric kotekan_hdf5N2Write_open_file_info            Gauge=1 for each open file {abs_file_idx,
 *                                partial_path, file_mode}
 * @metric kotekan_hdf5N2Write_open_file_age_seconds     Wall time since file open {abs_file_idx}
 * @metric kotekan_hdf5N2Write_file_completion_fraction  Added (f,t) pairs / expected per file
 *                                {abs_file_idx}
 * @metric kotekan_hdf5N2Write_add_frame_errors_total    Counter of add_frame failures {reason}
 * @metric kotekan_hdf5N2Write_last_add_frame_error_seconds Timestamp of last add_frame failure
 *                                {reason, abs_file_idx, freq_id, t_index}
 * @metric kotekan_hdf5N2Write_finalize_failures_total   Counter of finalize failures {reason}
 * @metric kotekan_hdf5N2Write_unfinalized_file          Gauge=1 for files left partial/quarantined
 *                                {abs_file_idx, partial_path}
 * @metric kotekan_hdf5N2Write_bad_feed_mask_frames_total      Bad feed mask frames received
 *{stream}
 * @metric kotekan_hdf5N2Write_bad_feed_mask_missing_frames_total Gaps in a mask stream's seqs
 *{stream}
 * @metric kotekan_hdf5N2Write_bad_feed_mask_late_frames_total Mask frames that arrived after their
 *                                row was written, recorded as not received {stream}
 * @metric kotekan_hdf5N2Write_bad_feed_mask_unmasked_freqs_total Frequencies with data in a
 *                                closed file whose stream had not registered {stream}
 *
 * @par Example
 * @code{.yaml}
 * hdf5_vis_write:
 *     kotekan_stage: hdf5N2Write
 *     in_buf: n2_merge_buffer      # Input N2-type buffer
 *     base_dir: ./vis_data         # Output directory root
 *     num_file_t: 10               # Frames per file window
 *     blocksize_f: 4               # Chunk cap (frequency)
 *     blocksize_p: 8               # Chunk cap (products/elements)
 *     blocksize_t: 5               # Chunk cap (time)
 *     compression: deflate         # none|deflate|zstd|lz4 (with bitshuffle)
 *     compression_level: 4         # Codec level (0=stage default)
 *     use_bitshuffle: true         # Enable bitshuffle filter
 *     late_frame_grace_seconds: 30 # Grace before finalizing partials
 *     max_frames: -1               # Stop after N frames (-1 disables)
 * @endcode
 *
 * @note N2FileData documents the per-file layout, chunking, and compression details.
 * @note User-level documentation lives in docs/sphinx/user/processes/hdf5N2Write.rst.
 * @note The on-disk file format is documented in detail in
 *       docs/sphinx/user/file_formats/n2_vis_hdf5.rst. Any change to the datasets
 *       or attributes written by this stage should be reflected there.
 **/
class hdf5N2Write : public kotekan::Stage {

public:
    hdf5N2Write(kotekan::Config& config, const std::string& unique_name,
                kotekan::bufferContainer& buffer_container);
    virtual ~hdf5N2Write();

    void main_thread() override;

private:
    // Config settings (initialized from Config in constructor)
    const std::string _base_dir; /// Base directory to write files into
    /// Path to digital gains HDF5 file. Set either directly from config or, if
    /// `baseband_gain_host_info` is configured, populated at startup after the
    /// file is fetched into `<base_dir>/.partial/baseband_gains.h5`.
    std::string _baseband_gain_file;
    /// Resolved host/port/path for the gains-file HTTP fetch. All empty / 0 when
    /// `baseband_gain_host_info` was not set. Filled in by the constructor body
    /// from the referenced fpga-controller block.
    std::string _baseband_gain_host;
    std::uint16_t _baseband_gain_port = 0;
    std::string _baseband_gain_endpoint;
    const int _baseband_gain_update_idx; /// update_time index (-1 = latest)
    const std::uint64_t _num_file_t; /// Number of incoming time frames per file, as indexed by the
                                     /// absolute frame index
    const std::string _compression;
    const std::uint64_t _compression_level;
    const bool _use_bitshuffle;
    const float _err_sq_lim;
    const float _weight_fixed_precision;
    const std::uint64_t _blocksize_f;
    const std::uint64_t _blocksize_p;
    const std::uint64_t _blocksize_t;
    const std::uint64_t
        _late_frame_grace_seconds;   /// Grace period in seconds for late frames (default: 60)
    const int _max_frames;           /// Stop writing after this many frames (-1 = unlimited)
    const ElementOrder _input_order; /// The element ordering in input buffers.
    const std::uint32_t _freq_upchan_factor; /// Fine channels per coarse channel
    const freq_id_t _min_file_freq_id;       /// Coarse freq_id of the first file frequency
    const freq_id_t _max_file_freq_id;       /// Coarse freq_id of the last file frequency

    Buffer* const _buffer;
    /// Optional bad feed mask stream; null when unwired.
    Buffer* const _bad_feed_mask_buf;
    /// Mask frame shape: [1, num_pol, num_dish] elements.
    std::size_t _bad_feed_mask_row_len = 0;
    std::size_t _bad_feed_mask_num_pol = 0;
    std::size_t _bad_feed_mask_num_dish = 0;

    /// Number of mask streams, and the most frequencies one can own.
    std::size_t _bad_feed_mask_num_stream = 0;
    std::size_t _bad_feed_mask_num_freq = 0;

    /// One X-engine mask stream (a NUMA half). Its coarse frequencies are empty until its
    /// first frame arrives.
    struct BfMaskStream {
        std::vector<std::int32_t> coarse_freq;
        /// Masks (1 == good) by the FPGA seq of the first sample they were applied to, kept
        /// until every open file that needs them has taken them.
        std::map<std::uint64_t, std::vector<std::int8_t>> samples;
        std::uint64_t last_seq = 0;
        bool has_last = false;
        /// Grid samples below this have been written by some file; later arrivals are late.
        std::uint64_t written_upto = 0;
    };
    /// Most samples held per stream while no file takes them (about three minutes of
    /// 21 ms frames); older ones are recorded as not received.
    static constexpr std::size_t bad_feed_mask_max_samples = 8192;
    /// Streams by index. Guarded by _bad_feed_mask_lock, as is _bad_feed_mask_step.
    std::vector<BfMaskStream> _bad_feed_mask_streams;
    /// FPGA samples per mask frame, from the first frame seen; 0 until then.
    std::int64_t _bad_feed_mask_step = 0;
    std::mutex _bad_feed_mask_lock;
    std::thread _bad_feed_mask_thread;
    std::atomic<bool> _bad_feed_mask_stop{false};

    /// Ingest thread: take mask frames as they arrive and file them by stream.
    void _bad_feed_mask_ingest();
    void _bad_feed_mask_ingest_loop();
    /// Append `filedata`'s mask rows for the grid samples before `upto_seq`.
    void _bad_feed_mask_append(N2FileData& filedata, std::uint64_t upto_seq);
    /// Drop the samples no open file still needs.
    void _bad_feed_mask_prune(const std::map<size_t, std::unique_ptr<N2FileData>>& files);
    /// The stream that owns `freq_id`, a science frequency id.
    std::size_t _bad_feed_mask_stream(std::int32_t freq_id) const;
    /// Append the rows through the file's span end and write the streams' frequencies; stop if
    /// a frequency with data is not listed by its registered stream.
    void _bad_feed_mask_finish(N2FileData& filedata);

    kotekan::prometheus::Gauge& _write_time_metric;
    kotekan::prometheus::Gauge& _n_datasets_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& _open_file_info_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& _open_file_age_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& _file_completion_fraction_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& _add_frame_errors_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& _last_add_frame_error_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& _finalize_failures_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& _unfinalized_file_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& _bad_feed_mask_frames_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& _bad_feed_mask_missing_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& _bad_feed_mask_late_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& _bad_feed_mask_unmasked_metric;

    /**
     * @brief Get an absolute file number (index) for a frame.
     * @param fv    Frame view containing the timing metadata
     * @return      Absolute file index
     * This method computes which file a given frame belongs to,
     * based on its absolute frame index and the configured
     * number of time frames per file.
     */
    size_t _get_abs_file_idx(const N2FrameView& fv) const;

    /**
     * @brief Finalize a file: close and rename from .partial to final name.
     * @param filedata  File to finalize
     */
    bool _finalize_file(N2FileData& filedata);

    /**
     * @brief Finalize N2FileData objects that have been inactive for too long.
     * @param files  Map of abs_idx-N2FileData objects to finalize
     * @param exclude_abs_file_idx  Optional file index to skip while finalizing
     */
    void _grace_finalize_files(std::map<size_t, std::unique_ptr<N2FileData>>& files,
                               const size_t* exclude_abs_file_idx = nullptr);

    /**
     * @brief Check if the final file (of the form vis_<abs_file_idx>_*.h5) already exists on disk.
     * @param abs_file_idx  Absolute file index to check
     * @param search_dir    Directory to search in
     * @return              True if the final file exists, false otherwise
     */
    bool _finalfile_exists(std::uint64_t abs_file_idx, const std::string& search_dir) const;

    void _record_file_open(const N2FileData& filedata) const;
    void _update_file_metrics(const N2FileData& filedata) const;
    void _clear_open_file_metrics(const N2FileData& filedata) const;
    void _mark_unfinalized(const N2FileData& filedata) const;
    void _record_add_frame_error(const std::string& reason, std::uint64_t abs_file_idx,
                                 int32_t freq_id, std::uint64_t t_index) const;
};

#endif // KOTEKAN_STAGES_HDF5_N2_WRITE_HPP
