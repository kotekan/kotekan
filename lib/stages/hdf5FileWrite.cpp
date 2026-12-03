#include "CHORDTelescope.hpp"      // for CHORDTelescope
#include "Config.hpp"              // for Config
#include "DataType.hpp"            // for DataType, type_to_string
#include "ICETelescope.hpp"        // for ICETelescope
#include "N2FrameView.hpp"         // for N2FrameView
#include "N2Metadata.hpp"          // for metadata_is_N2
#include "NDArray.hpp"             // for GenericNDArray
#include "Stage.hpp"               // for Stage
#include "StageFactory.hpp"        // for REGISTER_KOTEKAN_STAGE
#include "Symbol.hpp"              // for Symbol
#include "Telescope.hpp"           // for Telescope
#include "buffer.hpp"              // for Buffer
#include "bufferContainer.hpp"     // for bufferContainer
#include "chordMetadata.hpp"       // for chordMetadata, metadata_is_chord, get_c...
#include "errors.h"                // for exit_kotekan, ReturnCode
#include "hdf5Files.hpp"           // for chord2hdf5, BITSHUFFLE_BLOCKSIZE_AUTO
#include "kotekanLogging.hpp"      // for DEBUG, FATAL_ERROR, WARN, INFO
#include "metadata.hpp"            // for metadataObject
#include "prometheusMetrics.hpp"   // for Metrics, Gauge
#include "timeUtil.hpp"            // for EOP
#include "visUtil.hpp"             // for current_time
#include "waitingForMaxFrames.hpp" // for waiting_for_max_frames

#include "fmt.hpp"  // for compile_string_to_view
#include "json.hpp" // for json

#include <algorithm>                             // for max, min
#include <array>                                 // for array
#include <atomic>                                // for __atomic_base, atomic
#include <cassert>                               // for assert
#include <chrono>                                // for system_clock
#include <cstddef>                               // for size_t
#include <cstdint>                               // for int64_t, uint8_t, uint32_t
#include <ctime>                                 // for gmtime_r, time_t, tm
#include <filesystem>                            // for create_directories
#include <functional>                            // for function
#include <gsl-lite.hpp>                          // for span
#include <highfive/H5DataSet.hpp>                // for DataSet, AnnotateTraits::createAttribute
#include <highfive/H5DataSpace.hpp>              // for DataSpace, DataSpace::DataSpace, DataSp...
#include <highfive/H5DataType.hpp>               // for DataType
#include <highfive/H5File.hpp>                   // for File, NodeTraits::createDataSet, File::...
#include <highfive/H5Object.hpp>                 // for hsize_t, H5Z_FLAG_MANDATORY
#include <highfive/H5PropertyList.hpp>           // for PropertyType, RawPropertyList, Chunking
#include <highfive/H5Selection.hpp>              // for SliceTraits::write_raw, Selection, Slic...
#include <highfive/bits/H5PropertyList_misc.hpp> // for PropertyList::_initializeIfNeeded, Prop...
#include <highfive/bits/H5Selection_misc.hpp>    // for Selection::getSpace
#include <iomanip>                               // for operator<<, setfill, setw
#include <memory>                                // for allocator, shared_ptr, __shared_ptr_access
#include <sstream>                               // for basic_ostream, operator<<, basic_ostrin...
#include <stdexcept>                             // for runtime_error
#include <string>                                // for basic_string, char_traits, string, oper...
#include <vector>                                // for vector


using namespace hdf5;
using namespace HighFive;

/**
 * @class hdf5FileWrite
 * @brief Stream a buffer to disk.
 *
 * @par Buffers:
 * @buffer in_buf Buffer to write to disk.
 *     @buffer_format Any
 *     @buffer_metadata chord or N2
 *
 * @conf base_dir  String. Directory to write into.
 * @conf acq_dir   Bool. Default: false. Write into "<base_dir>/acq_YYYYMMDD_HHMMSS_NNNNNNNNN",
 *       named for the time the pipeline started, so a restart does not overwrite the previous
 *       run. Every hdf5FileWrite with the same base_dir in one pipeline shares the directory.
 * @conf file_name String. Base filename to write.
 * @conf time_in_file_name  Bool. Default: false. Put the UTC time of the file's first frame,
 *       "YYYYMMDDTHHMMSS" from its fpga_seq_num, before the frame counter in the file name:
 *       for frames that come now and then, such as one per event. Only for chord metadata
 *       with fpga_seq_num, and not with @c create_single_file. hdf5FileRead does not read
 *       files with such names.
 * @conf prefix_hostname  Bool. Prepend hostname to output file names. Default:
 *       true.
 * @conf prefix_host_rank  Bool. Prepend rank to output file names. Default: false.
 * @conf frequency_pool_rank    Int. This stage's rank in the frequency pool.
 * @conf frequency_pool_size    Int. Number of stages in the frequency pool.
 * @conf max_frames  Int. Default: -1. Values <= 0 mean unlimited; N > 0 stops after N
 *       frames and shuts kotekan down.
 * @conf skip_writing  Bool. Do not actually write anything. Default:
 *       false.
 * @conf use_compression  Bool. Default: true. bitshuffle+zstd (filter 32008).
 * @conf compression_level  Int. Default: 9. The zstd level, 1 to 22.
 * @conf create_single_file Bool. Default: false. Write all data to one single file,
 *       concatenating the frames along axis 0. Only supported for chord metadata. The
 *       metadata attributes are stored only once (from the first frame), so neither the
 *       per-frame metadata nor the frame boundary is on disk; see hdf5FileRead for how
 *       they are reconstructed when replaying. Because of that a single file must hold a
 *       contiguous, uniformly sampled stream, which is enforced here (fatal otherwise):
 *       - dimension 0 must be a time axis (its name starts with "T");
 *       - `dim_scaling[0]` must equal `time_downsampling_fpga` (1 if that is not set);
 *       - consecutive frames must advance `fpga_seq_num` by exactly
 *         `dim[0] * time_downsampling_fpga`, and must not change the frame shape;
 *       - frame decimation (@c write_x_frames / @c per_y_frames) must not be used.
 *       A writer whose buffer violates one of these has to use per-frame files
 *       (`create_single_file: false`), which have no such constraints.
 * @conf frames_per_file  Int. Default: 1. The number of frames in each file, appended along
 *       axis 0. More than one frame per file has the constraints of @c create_single_file,
 *       except that a frame that does not continue `fpga_seq_num` starts a new file. With
 *       @c record_per_frame_metadata there are no constraints.
 * @conf record_per_frame_metadata  Bool. Default: false. Also store the metadata of every
 *       frame, as one row per frame of the datasets in the group `frame_metadata`. The frames
 *       of a file then need not be contiguous or in time order, as when several senders share
 *       the buffer. A frame whose metadata does not fit the datasets of the current file
 *       starts a new file, or is fatal with @c create_single_file.
 * @conf frames_per_flush  Int. Default: 1. With several frames in a file, flush the file after
 *       at most this many frames, or as soon as no further frame is waiting in @c in_buf.
 *       Frames that are not flushed yet cannot be read, and are lost if kotekan crashes.
 * @conf write_x_frames  Int. Write the first X out of every Y frames (see per_y_frames).
 *       Default: -1 (disabled). Cannot be combined with @c create_single_file.
 * @conf per_y_frames  Int. Period Y for frame decimation (see write_x_frames).
 *       Default: -1 (disabled). Cannot be combined with @c create_single_file.
 *
 * @par Metrics
 * @metric kotekan_hdf5filewrite_write_time_seconds
 *         The write time to write out the last frame.
 *
 * @note The on-disk file format is documented in
 *       docs/sphinx/user/file_formats/hdf5_frames.rst. Any change to the
 *       datasets or attributes written by this stage should be reflected there.
 *
 * @author Erik Schnetter
 **/
class hdf5FileWrite : public kotekan::Stage {

    const bool acq_dir = config.get_default<bool>(unique_name, "acq_dir", false);
    // held for the life of the stage, so the pipeline's writers share one time
    const std::shared_ptr<const std::chrono::system_clock::time_point> run_time =
        acq_dir ? acq_run_time() : nullptr;
    const std::string base_dir =
        acq_dir ? acq_dir_path(config.get<std::string>(unique_name, "base_dir"), *run_time)
                : config.get<std::string>(unique_name, "base_dir");
    const std::string file_name = config.get<std::string>(unique_name, "file_name");
    const bool time_in_file_name =
        config.get_default<bool>(unique_name, "time_in_file_name", false);
    const bool prefix_hostname = config.get_default<bool>(unique_name, "prefix_hostname", true);
    const bool prefix_host_rank = config.get_default<bool>(unique_name, "prefix_host_rank", false);
    const int host_pool_rank = config.get_default<int>(unique_name, "frequency_pool_rank", 0);
    const int host_pool_size = config.get_default<int>(unique_name, "frequency_pool_size", 1);

    const int max_frames = config.get_default<int>(unique_name, "max_frames", -1);
    const bool use_compression = config.get_default<bool>(unique_name, "use_compression", true);
    const int compression_level = config.get_default<int>(unique_name, "compression_level", 9);
    const bool skip_writing = config.get_default<bool>(unique_name, "skip_writing", false);
    const bool create_single_file =
        config.get_default<bool>(unique_name, "create_single_file", false);
    const int64_t write_x_frames = config.get_default<int64_t>(unique_name, "write_x_frames", -1);
    const int64_t per_y_frames = config.get_default<int64_t>(unique_name, "per_y_frames", -1);
    const uint64_t frames_per_file =
        config.get_default<uint64_t>(unique_name, "frames_per_file", 1);
    const bool record_per_frame_metadata =
        config.get_default<bool>(unique_name, "record_per_frame_metadata", false);
    const int frames_per_flush = config.get_default<int>(unique_name, "frames_per_flush", 1);

    const uint64_t num_polarizations = config.get<uint64_t>(unique_name, "num_polarizations");
    const uint64_t num_dishes = config.get<uint64_t>(unique_name, "num_dishes");

    Buffer* const buffer;

    std::shared_ptr<File> the_current_file_pointer;

    // The state of the single-file stream: the shape and time downsampling of the first frame,
    // and the fpga_seq_num the next frame has to start at. See the checks in write_chord.
    std::size_t multi_frame_file_dim0 = 0;
    std::int64_t multi_frame_file_tds = 0;
    bool multi_frame_file_has_seq = false;
    std::int64_t multi_frame_file_next_seq = 0;
    // track the first frame sequence number in the current file, if we are writing multiple
    // frames per file with a fixed number per file (i.e., not just a single file)
    int64_t current_file_start_frame = 0;
    // track whether a new file should be started on the next frame
    bool start_new_file = true;
    // The frames written since the current file was last flushed
    int frames_since_flush = 0;
    // The per-frame metadata datasets of the current file (record_per_frame_metadata).
    FrameMetadataColumns frame_metadata_file_columns;

    kotekan::prometheus::Gauge& write_time_metric =
        kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_hdf5filewrite_write_time_seconds", unique_name);

public:
    hdf5FileWrite(kotekan::Config& config, const std::string& unique_name,
                  kotekan::bufferContainer& buffer_container) :
        Stage(config, unique_name, buffer_container,
              [](const kotekan::Stage& stage) {
                  return const_cast<kotekan::Stage&>(stage).main_thread();
              }),
        buffer(get_buffer("in_buf")) {

        if (frames_per_file == 0)
            FATAL_ERROR("hdf5FileWrite {:s}: frames_per_file must be greater than zero",
                        unique_name);

        if (compression_level < 1 || compression_level > 22)
            FATAL_ERROR("hdf5FileWrite {:s}: compression_level is {:d}, but must be 1 to 22",
                        unique_name, compression_level);

        if (frames_per_flush < 1)
            FATAL_ERROR("hdf5FileWrite {:s}: frames_per_flush is {:d}, but must be at least 1",
                        unique_name, frames_per_flush);

        if ((create_single_file || frames_per_file > 1) && write_x_frames >= 0 && per_y_frames > 0)
            FATAL_ERROR("hdf5FileWrite {:s}: write_x_frames/per_y_frames (frame decimation) cannot "
                        "be combined with create_single_file or multiple frames per file; a single "
                        "file must hold a contiguous stream",
                        unique_name);

        if (create_single_file && time_in_file_name)
            FATAL_ERROR("hdf5FileWrite {:s}: time_in_file_name cannot be combined with "
                        "create_single_file",
                        unique_name);

        if (record_per_frame_metadata && file_name == frame_metadata_group)
            FATAL_ERROR("hdf5FileWrite {:s}: file_name \"{:s}\" is the name of the per-frame "
                        "metadata group",
                        unique_name, file_name);

        if (create_single_file && frames_per_file > 1)
            INFO("single file mode requested - ignoring `frames_per_file` config parameter (={:d})",
                 frames_per_file);

        if (max_frames > 0)
            ++waiting_for_max_frames;

        buffer->register_consumer(unique_name);
    }

    virtual ~hdf5FileWrite() {}

    // Create the HDF5 file.
    // Determine the file name, and create the containing directory if necessary. A time_tag
    // goes before the frame counter.
    std::shared_ptr<File> create_file(const std::int64_t frame_counter,
                                      const std::string& time_tag = "") const {
        // Define file name
        std::ostringstream buf;
        buf << hdf5::file_path_prefix(base_dir, file_name, prefix_hostname, prefix_host_rank,
                                      host_pool_rank);
        if (create_single_file) {
            // Do not include the frame counter when all output is written to a single file
            if (frame_counter >= 0)
                FATAL_ERROR("Internal error -- cannot handle a non-negative frame_counter when "
                            "creating a single_file HDF5 file with base name \"{:s}\"",
                            file_name);
        } else {
            if (frame_counter < 0)
                FATAL_ERROR("Internal error -- cannot handle a negative frame_counter when a "
                            "regular (non single_file) HDF5 file with base name \"{:s}\"",
                            file_name);
            if (!time_tag.empty())
                buf << "." << time_tag;
            buf << "." << std::setw(8) << std::setfill('0') << frame_counter;
        }
        buf << ".h5";
        const std::string full_path = buf.str();

        // Create directory if necessary
        std::error_code ec;
        std::filesystem::create_directories(base_dir, ec);
        if (ec)
            FATAL_ERROR("Could not create directory \"{:s}\":\n{:s}", base_dir, ec.message());

        // Create HDF5 file
        FileAccessProps fapl;
        // We need at least version 1.10 version for SWMR.
        // (That's the file format version, not the library version.)
        fapl.add(FileVersionBounds(H5F_LIBVER_V110, H5F_LIBVER_V110));
        HighFive::FileCreateProps fprops;
        // Use SWMR. This keeps HDF5 files readable even if they were not properly closed.
        // You may have to use `h5clear -s FILENAME.h5` to "tell" the file that the writer does not
        // exist any more.
        return std::make_unique<File>(full_path, File::Truncate | File::WriteSWMR, fprops, fapl);
    }

    /**
     * @brief Write the telescope metadata
     *
     * @param node   The HDF5 object (file, group, dataset, etc.) where the metadata should be
     *               attached
     */
    template<typename Node>
    void write_telescope_metadata(Node& node) {
        const auto& telescope = Telescope::instance();

        node.createAttribute("telescope_name", telescope.get_name());
        node.createAttribute("seq_length_nsec", telescope.seq_length_nsec());
        node.createAttribute("gps_time_enabled", telescope.gps_time_enabled());
        node.createAttribute("num_polarizations", num_polarizations);
        node.createAttribute("num_dishes", num_dishes);
        node.createAttribute("itrs_lat_deg", telescope.get_itrs_lat_deg());
        node.createAttribute("itrs_lon_deg", telescope.get_itrs_lon_deg());
        node.createAttribute("grid_orientation", telescope.get_grid_orientation());
        node.createAttribute("grid_size_x", telescope.get_grid_size_x());
        node.createAttribute("grid_size_y", telescope.get_grid_size_y());
        node.createAttribute("feed_separation_x_m", telescope.get_feed_separation_x_m());
        node.createAttribute("feed_separation_y_m", telescope.get_feed_separation_y_m());

        // Flatten to proper HDF5 multi-dimensional arrays
        const auto& dish_grid_indices =
            telescope.get_main_array_grid_indices(num_dishes, telescope.fiducial_element_order());
        node.createAttribute("dish_grid_indices", DataSpace({dish_grid_indices.size(), 2}),
                             create_datatype<std::int64_t>())
            .write_raw(reinterpret_cast<const std::int64_t*>(dish_grid_indices.data()));
        const auto& feed_positions_m =
            telescope.get_feed_positions_m(num_dishes, telescope.fiducial_element_order());
        node.createAttribute("feed_positions_m", DataSpace({feed_positions_m.size(), 3}),
                             create_datatype<double>())
            .write_raw(reinterpret_cast<const double*>(feed_positions_m.data()));
    }

    /**
     * @brief Create and write a file for a frame with chordMetadata
     *
     * @param frame_counter Frame number used to choose the output file.
     * @param frame uint8_t pointer to the frame data
     * @param meta shared pointer to the chordMetadata object for this frame.
     * @param frame_desc shared pointer to the NDarray description for this frame.
     */
    void write_chord(const std::uint8_t* const frame,
                     const std::shared_ptr<const chordMetadata>& meta,
                     const std::shared_ptr<const kotekan::GenericNDArray>& frame_desc,
                     const std::int64_t frame_counter) {
        const auto& telescope = Telescope::instance();

        bool do_create_dataset = false; // Whether to create the dataset and write the attributes

        FrameMetadataColumns frame_metadata;
        if (record_per_frame_metadata) {
            nlohmann::json metadata_json;
            ::to_json(metadata_json, *meta);
            try {
                frame_metadata = frame_metadata_columns(metadata_json);
            } catch (const std::runtime_error& ex) {
                FATAL_ERROR("Buffer \"{:s}\" frame {:d}: {:s}", buffer->buffer_name, frame_counter,
                            ex.what());
            }
            if (the_current_file_pointer
                && !frame_metadata_fits(frame_metadata_file_columns, frame_metadata)) {
                if (create_single_file)
                    FATAL_ERROR("Buffer \"{:s}\": the metadata of frame {:d} does not fit the "
                                "per-frame metadata datasets of the single file",
                                buffer->buffer_name, frame_counter);
                start_new_file = true;
            }
        }

        if (create_single_file) {
            // Create only a single file
            if (!the_current_file_pointer) {
                the_current_file_pointer = create_file(-1);
                do_create_dataset = true;
                start_new_file = false;
            }
        } else {
            // Create a new file for every frame or batch, accounting for
            // an offset if any frames were dropped
            int64_t frame_offset = frame_counter - current_file_start_frame;
            if (frame_offset < 0)
                FATAL_ERROR(
                    "Received a frame number {:d} earlier than the start of the current file {:d}",
                    frame_counter, current_file_start_frame);

            // either start after a fixed number of frames, or if the start
            // flag is explicitly set
            if ((frame_offset % frames_per_file == 0) || start_new_file) {
                // NB: `HighFive` flushes and closes a file once it goes out of scope,
                // so the last file is automatically closed here
                std::string time_tag;
                if (time_in_file_name) {
                    if (!meta->has_fpga_seq_num())
                        FATAL_ERROR("Buffer \"{:s}\": time_in_file_name needs fpga_seq_num in "
                                    "the frame's metadata",
                                    buffer->buffer_name);
                    const std::time_t seconds =
                        telescope.to_time_ns(meta->get_fpga_seq_num()) / 1'000'000'000LL;
                    std::tm utc{};
                    gmtime_r(&seconds, &utc);
                    std::ostringstream tag;
                    tag << std::put_time(&utc, "%Y%m%dT%H%M%S");
                    time_tag = tag.str();
                }
                the_current_file_pointer = create_file(frame_counter, time_tag);
                current_file_start_frame = frame_counter;
                do_create_dataset = true;
                start_new_file = false;
            }
        }
        // somehow we've gotten here without creating a file handler
        if (the_current_file_pointer == nullptr)
            FATAL_ERROR("Something went wrong creating the file");

        auto& file = *the_current_file_pointer;

        if ((create_single_file || frames_per_file > 1) && !record_per_frame_metadata) {
            // A file with multiple frames concatenates frames along axis 0 and stores the metadata
            // only once, so hdf5FileRead can only reconstruct the per-frame fpga_seq_num if axis 0
            // is a contiguous, uniformly sampled time axis.
            const std::string dim0_name = meta->get_dimension_name(0);
            if (!is_time_axis(dim0_name))
                FATAL_ERROR(
                    "Buffer \"{:s}\": storing multiple frames per file requires a time axis "
                    "as dimension 0, but dimension 0 is \"{:s}\"; set create_single_file: "
                    "false and frames_per_file: 1 for this writer",
                    buffer->buffer_name, dim0_name);

            const std::int64_t tds =
                meta->has_time_downsampling_fpga() ? meta->get_time_downsampling_fpga() : 1;

            if (meta->dim_scaling[0] != tds)
                FATAL_ERROR(
                    "Buffer \"{:s}\": storing multiple frames per file requires dim_scaling[0] "
                    "({:d}) == time_downsampling_fpga ({:d}); set create_single_file: false "
                    "and frames_per_file: 1 for this writer",
                    buffer->buffer_name, meta->dim_scaling[0], tds);

            if (do_create_dataset) {
                multi_frame_file_dim0 = meta->dim[0];
                multi_frame_file_tds = tds;
                // use the fpga sequence number to track sample contiguity
                multi_frame_file_has_seq = meta->has_fpga_seq_num();
            } else {
                if (std::size_t(meta->dim[0]) != multi_frame_file_dim0
                    || tds != multi_frame_file_tds)
                    FATAL_ERROR("Buffer \"{:s}\": frame {:d} changes the frame shape/downsampling "
                                "(dim[0] {:d}->{:d}, time_downsampling_fpga {:d}->{:d}) within a "
                                "single file",
                                buffer->buffer_name, frame_counter, multi_frame_file_dim0,
                                meta->dim[0], multi_frame_file_tds, tds);

                if (meta->has_fpga_seq_num() != multi_frame_file_has_seq)
                    FATAL_ERROR("Buffer \"{:s}\": fpga_seq_num is present in some frames but not "
                                "in others; cannot write a single file",
                                buffer->buffer_name);

                if (multi_frame_file_has_seq
                    && meta->get_fpga_seq_num() != multi_frame_file_next_seq) {
                    if (create_single_file) {
                        FATAL_ERROR(
                            "Buffer \"{:s}\": `create_single_file` requires a contiguous "
                            "stream, but frame {:d} starts at fpga_seq_num {:d}, expected {:d}",
                            buffer->buffer_name, frame_counter, meta->get_fpga_seq_num(),
                            multi_frame_file_next_seq);
                    } else {
                        WARN("Buffer \"{:s}\": received a non-contiguous frame {:d} starting at "
                             "fpga_seq_num {:d} - starting a new file",
                             buffer->buffer_name, frame_counter, meta->get_fpga_seq_num());
                        // Start a new file and write out this frame
                        start_new_file = true;
                        // flush the last file, then start a new one
                        file.flush();
                        // ensure that this file goes out of scope and closes
                        the_current_file_pointer.reset();
                        return write_chord(frame, meta, frame_desc, frame_counter);
                    }
                }
            }

            if (multi_frame_file_has_seq)
                multi_frame_file_next_seq =
                    meta->get_fpga_seq_num() + std::int64_t(meta->dim[0]) * tds;
        }

        if (do_create_dataset) {

            // Choose dataspace
            const auto extents = frame_desc->get_extents();
            std::vector<std::size_t> initial_shape(extents.begin(), extents.end());
            std::vector<std::size_t> maximum_shape(extents.begin(), extents.end());
            initial_shape.at(0) = 0;
            maximum_shape.at(0) = DataSpace::UNLIMITED;
            const DataSpace space(initial_shape, maximum_shape);
            assert(meta->offset == 0);
            assert(space.getNumberDimensions() == frame_desc->get_rank());

            // Choose datatype
            const DataType type = chord2hdf5(frame_desc->get_value_datatype());

            RawPropertyList<PropertyType::DATASET_CREATE> props;

            // Enable chunking
            std::vector<hsize_t> chunk_dims(extents.begin(), extents.end());
            if (!chunk_dims.empty()) {
                // Choose chunk size
                std::size_t npoints_lo = 1;
                for (std::size_t d = 1; d < chunk_dims.size(); ++d)
                    npoints_lo *= chunk_dims.at(d);
                std::size_t npoints_hi = 8 * 1024 * 1024 / npoints_lo;
                using std::max, std::min;
                npoints_hi = min(std::size_t(chunk_dims.at(0)), max(std::size_t(1), npoints_hi));
                chunk_dims.at(0) = npoints_hi;
            }
            (*(DataSetCreateProps*)&props).add(Chunking(chunk_dims));

            if (use_compression) {
                // // Enable compression
                // constexpr int blosc_compression_level = 9;
                // const std::vector<unsigned int> blosc_flags{
                //     blosc_compression_level,
                //     BLOSC_SHUFFLE_BIT,
                //     BLOSC_COMPRESS_ZSTD,
                // };
                // props.add(H5Pset_filter, H5Z_BLOSC, H5Z_FLAG_MANDATORY, blosc_flags.size(),
                //           blosc_flags.data());
                const std::vector<unsigned int> bitshuffle_flags{
                    BITSHUFFLE_BLOCKSIZE_AUTO,
                    BITSHUFFLE_COMPRESS_ZSTD,
                    static_cast<unsigned int>(compression_level),
                };
                props.add(H5Pset_filter, H5Z_BITSHUFFLE, H5Z_FLAG_MANDATORY,
                          bitshuffle_flags.size(), bitshuffle_flags.data());
            }

            // Create dataset
            auto dataset = file.createDataSet(file_name, space, type, props);

            // Write metadata (attributes)

            dataset.createAttribute("chord_metadata_version", chord_metadata_version);
            dataset.createAttribute("name", meta->get_name());
            dataset.createAttribute("type",
                                    kotekan::type_to_string(frame_desc->get_value_datatype()));
            const auto dimnames = frame_desc->get_dimnames();
            std::vector<std::string> dim_names(dimnames.begin(), dimnames.end());
            dataset.createAttribute("dim_names", dim_names);
            const auto dimscalings = frame_desc->get_dimscalings();
            std::vector<std::ptrdiff_t> dim_scalings(dimscalings.begin(), dimscalings.end());
            dataset.createAttribute("dim_scalings", dim_scalings);

            if (meta->has_fpga_seq_num()) {
                dataset.createAttribute("fpga_seq_num", meta->get_fpga_seq_num());
                dataset.createAttribute("fpga_seq_time_nsec",
                                        telescope.to_time_ns(meta->get_fpga_seq_num()));
            }

            if (meta->has_time_downsampling_fpga())
                dataset.createAttribute("time_downsampling_fpga",
                                        meta->get_time_downsampling_fpga());

            if (meta->has_coarse_freq())
                dataset.createAttribute("coarse_freq", meta->get_coarse_freq());

            if (meta->has_freq_upchan_factor())
                dataset.createAttribute("freq_upchan_factor", meta->get_freq_upchan_factor());

            if (meta->has_freq_upchan_index())
                dataset.createAttribute("freq_upchan_index", meta->get_freq_upchan_index());

            if (meta->has_rfi_frame_excision_enabled())
                dataset.createAttribute("rfi_frame_excision_enabled",
                                        meta->get_rfi_frame_excision_enabled());

            if (meta->has_rfi_frame_excision_thresholds())
                dataset.createAttribute("rfi_frame_excision_thresholds",
                                        meta->get_rfi_frame_excision_thresholds());

            write_telescope_metadata(dataset);

            if (record_per_frame_metadata)
                frame_metadata_file_columns =
                    create_frame_metadata(file, frame_metadata, use_compression);

            // only true when a new file is being started
            if (create_single_file || frames_per_file > 1) {
                // Start SWMR mode
                // (Can only do that after creating the dataset and writing all attributes.)
                file.flush(); // for good measure
                file.startSWMRWrite();
                frames_since_flush = 0;
            }

        } // if do_create_dataset

        // Get datatype
        const DataType type = chord2hdf5(frame_desc->get_value_datatype());

        // Get the dataset
        auto dataset = file.getDataSet(file_name);

        // Extend the dataset
        const auto dataspace = dataset.getSpace();
        const auto old_dims = dataspace.getDimensions();
        std::vector<std::size_t> new_dims(old_dims);
        assert(meta->dims > 0);
        new_dims.at(0) = old_dims.at(0) + meta->dim[0];
        dataset.resize(new_dims);

        // Choose hpyerslab
        std::vector<std::size_t> offset(new_dims.size(), 0);
        std::vector<std::size_t> count(new_dims);
        offset.at(0) = old_dims.at(0);
        count.at(0) = meta->dim[0];
        auto hyperslab = dataset.select(offset, count);

        // Write data
        hyperslab.write_raw(frame, type);

        if (record_per_frame_metadata)
            append_frame_metadata(file, frame_metadata_file_columns, frame_metadata);

        // Only flush when writing multiple frames to a single file.
        // Otherwise we'll close the file anyway so we don't need to flush.
        if (create_single_file || (frames_per_file > 1 && !start_new_file)) {
            const int next_frame_id = (frame_counter + 1) % buffer->num_frames;
            if (++frames_since_flush >= frames_per_flush || buffer->is_frame_empty(next_frame_id)) {
                file.flush();
                frames_since_flush = 0;
            }
        } else {
            // explicitly close the file
            the_current_file_pointer.reset();
        }
    }

    /**
     * @brief Create and write a file for an N2FrameView
     *
     * @param frame_counter Frame number used to choose the output file.
     * @param frame An N2FrameView object for the frame to output.
     */
    void write_n2(const N2FrameView& frame, const std::int64_t frame_counter) {
        DEBUG("Writing N2 frame seq: {:d}", frame.fpga_start_tick);
        if (time_in_file_name)
            FATAL_ERROR("hdf5FileWrite {:s}: time_in_file_name is only for chord metadata",
                        unique_name);

        std::shared_ptr<File> fileptr = create_file(frame_counter);
        auto& file = *fileptr;

        const std::vector<size_t> vis_dims({frame.num_prod, 2});
        const std::vector<size_t> weight_dims({frame.num_prod});
        const std::vector<size_t> flags_dims({frame.num_elements});
        const std::vector<size_t> eval_dims({frame.num_ev});
        const std::vector<size_t> evec_dims({frame.num_ev, frame.num_elements, 2});
        const std::vector<size_t> emethod_dims({1});
        const std::vector<size_t> erms_dims({1});
        const std::vector<size_t> gain_dims({frame.num_elements, 2});
        const std::vector<size_t> radiometer_chi2_dims({3}); // 3 pol pairs XX, XY, YY

        // Create dataspaces
        const DataSpace vis_space(vis_dims);
        const DataSpace weight_space(weight_dims);
        const DataSpace flags_space(flags_dims);
        const DataSpace eval_space(eval_dims);
        const DataSpace evec_space(evec_dims);
        const DataSpace emethod_space(emethod_dims);
        const DataSpace erms_space(erms_dims);
        const DataSpace gain_space(gain_dims);
        const DataSpace radiometer_chi2_space(radiometer_chi2_dims);

        // Create datatypes
        const DataType float_type = chord2hdf5(kotekan::float32);
        const DataType int_type = chord2hdf5(kotekan::int32);

        // Make props
        auto vis_props = make_chunked_props(vis_dims);
        auto weight_props = make_chunked_props(weight_dims);
        auto flags_props = make_chunked_props(flags_dims);
        auto eval_props = make_chunked_props(eval_dims);
        auto evec_props = make_chunked_props(evec_dims);
        auto emethod_props = make_chunked_props(emethod_dims);
        auto erms_props = make_chunked_props(erms_dims);
        auto gain_props = make_chunked_props(gain_dims);
        auto radiometer_chi2_props = make_chunked_props(radiometer_chi2_dims);

        // Create dataset
        auto vis_dset = file.createDataSet("vis", vis_space, float_type, vis_props);
        auto weight_dset = file.createDataSet("weight", weight_space, float_type, weight_props);
        auto flags_dset = file.createDataSet("flags", flags_space, float_type, flags_props);
        auto eval_dset = file.createDataSet("eval", eval_space, float_type, eval_props);
        auto evec_dset = file.createDataSet("evec", evec_space, float_type, evec_props);
        auto emethod_dset = file.createDataSet("emethod", emethod_space, int_type, emethod_props);
        auto erms_dset = file.createDataSet("erms", erms_space, float_type, erms_props);
        auto gain_dset = file.createDataSet("gain", gain_space, float_type, gain_props);
        auto radiometer_chi2_dset = file.createDataSet("radiometer_chi2", radiometer_chi2_space,
                                                       float_type, radiometer_chi2_props);

        vis_dset.write_raw(frame.vis.data(), float_type);
        weight_dset.write_raw(frame.weight.data(), float_type);
        flags_dset.write_raw(frame.flags.data(), float_type);
        eval_dset.write_raw(frame.eval.data(), float_type);
        evec_dset.write_raw(frame.evec.data(), float_type);
        emethod_dset.write_raw(&frame.emethod, int_type);
        erms_dset.write_raw(&frame.erms, float_type);
        gain_dset.write_raw(frame.gain.data(), float_type);
        radiometer_chi2_dset.write_raw(frame.radiometer_chi2.data(), float_type);

        // Set metadata as file-level attributes
        file.createAttribute("num_prod", frame.num_prod);
        file.createAttribute("num_ev", frame.num_ev);
        file.createAttribute("freq_id", frame.freq_id);
        file.createAttribute("freq_MHz", frame.freq_MHz);
        file.createAttribute("freq_upchan_factor", frame.freq_upchan_factor);
        file.createAttribute("freq_upchan_index", frame.freq_upchan_index);
        file.createAttribute("abs_time_idx", frame.abs_time_idx);
        file.createAttribute("time_center_eop.t_inst_ns", frame.time_center_eop.t_inst_ns);
        file.createAttribute("time_center_eop.t_ut1_ns", frame.time_center_eop.t_ut1_ns);
        file.createAttribute("time_center_eop.delta_UT1_inst",
                             frame.time_center_eop.delta_UT1_inst);
        file.createAttribute("time_center_eop.ERA_deg", frame.time_center_eop.ERA_deg);
        file.createAttribute("time_center_eop.xp_as", frame.time_center_eop.xp_as);
        file.createAttribute("time_center_eop.yp_as", frame.time_center_eop.yp_as);
        file.createAttribute("bin_eop.t_inst_ns", frame.bin_eop.t_inst_ns);
        file.createAttribute("bin_eop.t_ut1_ns", frame.bin_eop.t_ut1_ns);
        file.createAttribute("bin_eop.delta_UT1_inst", frame.bin_eop.delta_UT1_inst);
        file.createAttribute("bin_eop.ERA_deg", frame.bin_eop.ERA_deg);
        file.createAttribute("bin_eop.xp_as", frame.bin_eop.xp_as);
        file.createAttribute("bin_eop.yp_as", frame.bin_eop.yp_as);
        file.createAttribute("bin_start_ERA_deg", frame.bin_start_ERA_deg);
        file.createAttribute("bin_end_ERA_deg", frame.bin_end_ERA_deg);
        file.createAttribute("bin_start_ERAL_deg", frame.bin_start_ERAL_deg);
        file.createAttribute("bin_end_ERAL_deg", frame.bin_end_ERAL_deg);
        file.createAttribute("fpga_start_tick", frame.fpga_start_tick);
        file.createAttribute("frame_start_time_ns", frame.frame_start_time_ns);
        file.createAttribute("frame_length_fpga_ticks", frame.frame_length_fpga_ticks);
        file.createAttribute("n_valid_fpga_ticks", frame.n_valid_fpga_ticks);
        file.createAttribute("n_rfi_fpga_ticks", frame.n_rfi_fpga_ticks);
        file.createAttribute("n_rfi_only_fpga_ticks", frame.n_rfi_only_fpga_ticks);
        file.createAttribute("n_pl_fpga_ticks", frame.n_pl_fpga_ticks);
        file.createAttribute("n_rfi_first_stage_enabled_fpga_ticks",
                             frame.n_rfi_first_stage_enabled_fpga_ticks);
        file.createAttribute("n_dtv_mask_enabled_fpga_ticks", frame.n_dtv_mask_enabled_fpga_ticks);
        file.createAttribute("n_usable_variance_pairs", frame.n_usable_variance_pairs);
        file.createAttribute("rfi_frame_excision_enabled", frame.rfi_frame_excision_enabled);
        file.createAttribute("fringestop_enabled", frame.fringestop_enabled);
        file.createAttribute("rfi_frame_excision_num", frame.rfi_frame_excision_num);
        file.createAttribute("rfi_frame_excision_threshold", frame.rfi_frame_excision_threshold);
        file.createAttribute("rfi_frame_excision_fraction", frame.rfi_frame_excision_fraction);

        write_telescope_metadata(file);
    }

    /**
     * @brief Build a property list for dataset creation that enables compression
     * and chunking.
     *
     * @param dims The dataset dimensions.
     * @return RawPropertyList<PropertyType::DATASET_CREATE> The property list.
     */
    RawPropertyList<PropertyType::DATASET_CREATE>
    make_chunked_props(const std::vector<size_t>& dims) {

        RawPropertyList<PropertyType::DATASET_CREATE> props;

        std::vector<hsize_t> chunk_dims;

        bool dims_nonzero = true;
        for (size_t d = 0; d < dims.size(); d++) {
            chunk_dims.push_back((hsize_t)dims[d]);
            if (dims[d] == 0)
                dims_nonzero = false;
        }

        if (dims_nonzero) {
            // Enable chunking
            if (!chunk_dims.empty()) {
                // Choose chunk size
                std::size_t npoints_lo = 1;
                for (std::size_t d = 1; d < chunk_dims.size(); ++d)
                    npoints_lo *= chunk_dims.at(d);
                std::size_t npoints_hi = 10 * 1000 * 1000 / npoints_lo;
                using std::max, std::min;
                npoints_hi = min(std::size_t(chunk_dims.at(0)), max(std::size_t(1), npoints_hi));
                chunk_dims.at(0) = npoints_hi;
            }
            (*(DataSetCreateProps*)&props).add(Chunking(chunk_dims));

            const std::vector<unsigned int> bitshuffle_flags{
                BITSHUFFLE_BLOCKSIZE_AUTO,
                BITSHUFFLE_COMPRESS_ZSTD,
                static_cast<unsigned int>(compression_level),
            };
            props.add(H5Pset_filter, H5Z_BITSHUFFLE, H5Z_FLAG_MANDATORY, bitshuffle_flags.size(),
                      bitshuffle_flags.data());
        }

        return props;
    }

    /**
     * @brief The main thread function for hdf5FileWrite.
     *
     * This function is responsible for the main logic of the hdf5FileWrite class.
     */
    void main_thread() override {
        const double start_time = current_time();

        for (std::int64_t frame_counter = 0;; ++frame_counter) {
            const std::uint32_t frame_id = frame_counter % buffer->num_frames;

            if (stop_thread)
                break;

            // Wait for the next frame
            DEBUG("wait_for_full_frame: frame_id={}", frame_id);
            const std::uint8_t* const frame = buffer->wait_for_full_frame(unique_name, frame_id);
            if (!frame)
                break;
            DEBUG("got frame: frame_id={}", frame_id);

            // Start timer
            const double t0 = current_time();

            const double this_time = current_time();
            const double elapsed_time = this_time - start_time;

            INFO("Received buffer {} frame {} (duration {} sec)", unique_name, frame_counter,
                 elapsed_time);

            // Optionally, only write every X out of Y frames.
            bool do_write = true;
            if (write_x_frames >= 0 && per_y_frames > 0) {
                if (frame_counter % per_y_frames >= write_x_frames) {
                    do_write = false;
                }
            }

            if (!skip_writing && do_write) {
                // Fetch metadata
                const std::shared_ptr<const metadataObject> mc = buffer->get_metadata(frame_id);
                if (!mc)
                    FATAL_ERROR("Buffer \"{:s}\" frame {:d} does not have metadata",
                                buffer->buffer_name, frame_id);
                assert(mc);

                // Call one of the writers, depending if metadata is chord or N2
                if (metadata_is_chord(mc)) {
                    assert(metadata_is_chord(mc));
                    const std::shared_ptr<const chordMetadata> meta = get_chord_metadata(mc);
                    const std::shared_ptr<const kotekan::GenericNDArray> frame_desc =
                        buffer->get_frame_desc<kotekan::GenericNDArray>();
                    if (!frame_desc)
                        FATAL_ERROR(
                            "Buffer \"{:s}\" has no NDArray frame descriptor; hdf5FileWrite "
                            "needs one to write CHORD-metadata frames",
                            buffer->buffer_name);
                    if (frame_desc->get_byte_size() != buffer->frame_size)
                        FATAL_ERROR(
                            "Buffer \"{:s}\" has inconsistent size in NDArray "
                            "frame descriptor ({:d}) and buffer ({:d}); hdf5FileWrite needs "
                            "consistent frame sizes",
                            buffer->buffer_name, frame_desc->get_byte_size(), buffer->frame_size);
                    write_chord(frame, meta, frame_desc, frame_counter);
                } else if (metadata_is_N2(mc)) {
                    assert(metadata_is_N2(mc));
                    N2FrameView frame(buffer, frame_id);
                    write_n2(frame, frame_counter);
                } else {
                    FATAL_ERROR("Metadata of buffer \"{:s}\" frame {:d} is not of type CHORD or N2",
                                buffer->buffer_name, frame_id);
                }
            } // if !skip_writing

            // Stop timer
            const double t1 = current_time();
            const double elapsed = t1 - t0;
            write_time_metric.set(elapsed);

            // Mark frame as done
            DEBUG("mark_frame_empty: frame_id={}", frame_id);
            buffer->mark_frame_empty(unique_name, frame_id);

            if (max_frames > 0 && frame_counter + 1 >= max_frames) {
                WARN("Processed {} frames", frame_counter + 1);
                break;
            }
        } // for

        // Close file if necessary
        the_current_file_pointer.reset();

        if (max_frames > 0) {
            // Unregister to allow the pipeline to continue, unless I'm the last
            // consumer on this buffer.
            buffer->unregister_consumer(unique_name, true);

            if (--waiting_for_max_frames == 0) {
                WARN("Shutting down Kotekan");
                exit_kotekan(CLEAN_EXIT);
            }
        }

        DEBUG("exiting");
    }
};

REGISTER_KOTEKAN_STAGE(hdf5FileWrite);
