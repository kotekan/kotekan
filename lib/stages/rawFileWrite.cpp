#include "rawFileWrite.hpp"

#include "Config.hpp"              // for Config
#include "NDArray.hpp"             // for GenericNDArray, Config
#include "StageFactory.hpp"        // for REGISTER_KOTEKAN_STAGE
#include "SystemInterface.hpp"     // for get_hostname, get_short_hostname
#include "buffer.hpp"              // for Buffer
#include "bufferContainer.hpp"     // for bufferContainer
#include "errors.h"                // for ReturnCode, exit_kotekan
#include "gnssFrameWindow.hpp"     // for gnss::FrameWindowBoard
#include "kotekanLogging.hpp"      // for ERROR, DEBUG, FATAL_ERROR, INFO
#include "metadata.hpp"            // for metadataObject
#include "prometheusMetrics.hpp"   // for Metrics, Gauge
#include "util.h"                  // for mkdir_p
#include "visUtil.hpp"             // for current_time
#include "waitingForMaxFrames.hpp" // for waiting_for_max_frames

#include "fmt.hpp" // for compile_string_to_view

#include <algorithm>  // for max
#include <atomic>     // for __atomic_base, atomic
#include <errno.h>    // for errno
#include <fcntl.h>    // for open, O_CREAT, O_WRONLY
#include <filesystem> // for directory_iterator, error_code
#include <functional> // for bind, function
#include <memory>     // for shared_ptr, __shared_ptr_access
#include <stdint.h>   // for uint32_t, uint64_t, UINT32_MAX, int32_t, uint8_t
#include <stdio.h>    // for snprintf, size_t
#include <stdlib.h>   // for exit
#include <string.h>   // for strerror
#include <string>     // for string, stoull
#include <unistd.h>   // for write, close, ssize_t


using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(rawFileWrite);

rawFileWrite::rawFileWrite(Config& config, const std::string& unique_name,
                           bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&rawFileWrite::main_thread, this)) {

    buf = get_buffer("in_buf");
    buf->register_consumer(unique_name);

    _base_dir = config.get<std::string>(unique_name, "base_dir");
    _file_name = config.get<std::string>(unique_name, "file_name");
    _file_ext = config.get<std::string>(unique_name, "file_ext");
    _num_frames_per_file = config.get_default<uint32_t>(unique_name, "num_frames_per_file", 1);
    _prefix_hostname = config.get_default<bool>(unique_name, "prefix_hostname", true);
    _short_hostname = config.get_default<bool>(unique_name, "short_hostname", false);
    _exit_after_n_files = config.get_default<uint32_t>(unique_name, "exit_after_n_files", 0);
    _continue_numbering = config.get_default<bool>(unique_name, "continue_numbering", false);
    // Opt-in escape from the NDArray refusal below. The refusal exists because the frame
    // descriptor is set dynamically and is not written to the file, so a reader cannot
    // recover the shape from the file alone. That is no hazard when the shape is fixed and
    // known out of band (a flat sample stream whose only "shape" is samples_per_data_set,
    // pinned in both the capture and the replay config). Default false: you must say you know.
    _allow_ndarray = config.get_default<bool>(unique_name, "allow_ndarray", false);

    if (config.get_default<bool>(unique_name, "create_base_dir", false)
        && mkdir_p(_base_dir.c_str(), 0777) != 0) {
        const char* const msg = strerror(errno);
        FATAL_ERROR("Could not create base_dir {:s}: {:s}", _base_dir, msg);
    }

    if (_exit_after_n_files > 0)
        waiting_for_max_frames++;
}

rawFileWrite::~rawFileWrite() {}

void rawFileWrite::main_thread() {

    int fd;
    uint32_t file_num = 0;
    uint32_t frame_id = 0;
    uint32_t frame_ctr = 0;
    uint8_t* frame = nullptr;
    const std::string hostname = _short_hostname ? get_short_hostname() : get_hostname();
    bool isFileOpen = false;
    // The FrameWindowGate window of the open file's frames, when a gate feeds in_buf.
    uint64_t file_window = 0;

    const int full_path_len = 200;
    char full_path[full_path_len];

    if (_continue_numbering) {
        // Start one past the highest file number in base_dir. Only the names this stage writes,
        // "<prefix><file number as %07u>.<file_ext>", count. Other names are ignored, so writers
        // with different file names can share a base_dir.
        const std::string prefix = _prefix_hostname
                                       ? fmt::format(fmt("{:s}_{:s}_"), hostname, _file_name)
                                       : fmt::format(fmt("{:s}_"), _file_name);
        const std::string suffix = "." + _file_ext;
        uint64_t next_file_num = 0;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(_base_dir, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.size() < prefix.size() + 7 + suffix.size()
                || name.compare(0, prefix.size(), prefix) != 0
                || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
                continue;
            const std::string digits =
                name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
            if (digits.size() > 10 || digits.find_first_not_of("0123456789") != std::string::npos)
                continue;
            const uint64_t num = std::stoull(digits);
            if (num > UINT32_MAX || fmt::format(fmt("{:07d}"), num) != digits)
                continue;
            next_file_num = std::max(next_file_num, num + 1);
        }
        if (ec)
            FATAL_ERROR("Cannot list base_dir {:s} for continue_numbering: {:s}", _base_dir,
                        ec.message());
        if (next_file_num > UINT32_MAX)
            FATAL_ERROR("continue_numbering: the file numbers in {:s} are exhausted", _base_dir);
        file_num = next_file_num;
        INFO("continue_numbering: the first file number is {:07d}", file_num);
    }
    const uint32_t first_file_num = file_num;

    auto& write_time_metric =
        Metrics::instance().add_gauge("kotekan_rawfilewrite_write_time_seconds", unique_name);
    while (!stop_thread) {

        // Check if we should exit after writing out a fixed number of files.
        // Useful for some tests and burst modes.  Uses the atomic "waiting_for_max_frames",
        // may be replaced by frames which can contain a "final" signal or some other
        // mechanism.
        if (_exit_after_n_files > 0 && file_num - first_file_num >= _exit_after_n_files) {

            // Unregister to allow the pipeline to continue, unless I'm the last
            // consumer on this buffer.
            buf->unregister_consumer(unique_name, true);

            if (--waiting_for_max_frames == 0)
                exit_kotekan(ReturnCode::CLEAN_EXIT);
            break;
        }

        // This call is blocking.
        frame = buf->wait_for_full_frame(unique_name, frame_id);
        if (frame == nullptr)
            break;

        // Check for NDArray on first frame (after producer may have set the descriptor)
        if (buf->get_frame_desc<kotekan::GenericNDArray>() && !_allow_ndarray) {
            FATAL_ERROR(
                "rawFileWrite does not support NDArray buffers. The NDArray frame descriptor "
                "is set dynamically and will not be written to the file. Set "
                "allow_ndarray: true to write the raw bytes anyway (the descriptor is then "
                "the READER's responsibility -- see the note on the option).");
        }

        // A frame from a new FrameWindowGate window closes the file, so the window starts at
        // the next file number. The frame is taken again for that file.
        uint64_t window = 0;
        const bool gated =
            gnss::FrameWindowBoard::instance().frame_window(buf->buffer_name, frame_id, window);
        if (isFileOpen && gated && window != file_window) {
            if (close(fd) == -1) {
                ERROR("Cannot close file {:s}", full_path);
            }
            isFileOpen = false;
            frame_ctr = 0;
            file_num++;
            continue;
        }

        // Start timing the write time
        double st = current_time();

        if (!isFileOpen) {

            // The number comes back to 0 only by wrapping past UINT32_MAX, and with
            // continue_numbering file 0 is then an earlier run's file.
            if (_continue_numbering && file_num == 0 && first_file_num != 0)
                FATAL_ERROR("continue_numbering: the file numbers in {:s} are exhausted",
                            _base_dir);

            if (_prefix_hostname) {
                snprintf(full_path, full_path_len, "%s/%s_%s_%07u.%s", _base_dir.c_str(),
                         hostname.c_str(), _file_name.c_str(), file_num, _file_ext.c_str());
            } else {
                snprintf(full_path, full_path_len, "%s/%s_%07u.%s", _base_dir.c_str(),
                         _file_name.c_str(), file_num, _file_ext.c_str());
            }

            fd = open(full_path, O_WRONLY | O_CREAT, 0666);

            if (fd == -1) {
                ERROR("Cannot open file");
                ERROR("File name was: {:s}", full_path);
                exit(errno);
            }

            isFileOpen = true;
            file_window = window;
        }

        // Write the meta data to disk
        uint32_t metadata_size = 0;
        std::shared_ptr<metadataObject> mc = buf->get_metadata(frame_id);
        if (mc)
            metadata_size = mc->get_serialized_size();
        // Write metadata size to disk, if there is no metadata in the frame, then
        // just save 0 to the first word.
        if (write(fd, (void*)&metadata_size, sizeof(metadata_size))
            != (int32_t)sizeof(metadata_size)) {
            ERROR("Failed to write metadata_size to disk for file {:s}", full_path);
            exit(-1);
        }
        if (mc) {
            char metabuf[metadata_size];
            mc->serialize(metabuf);
            if (write(fd, metabuf, metadata_size) != (int32_t)metadata_size) {
                ERROR("Failed to write metadata to disk for file {:s}", full_path);
                exit(-1);
            }
        }
        DEBUG("Wrote {:d} metadata bytes to {:s}.", metadata_size, full_path);

        // Write the contents of the buffer frame to disk.
        ssize_t bytes_writen = write(fd, frame, buf->frame_size);

        if ((size_t)bytes_writen != buf->frame_size) {
            ERROR("Failed to write buffer to disk for file {:s}", full_path);
            exit(-1);
        }
        DEBUG("Wrote {:d} data bytes to {:s}.", bytes_writen, full_path);

        INFO("Data file write done for {:s}", full_path);

        frame_ctr++;

        if (frame_ctr == _num_frames_per_file) {
            if (close(fd) == -1) {
                ERROR("Cannot close file {:s}", full_path);
            }
            isFileOpen = false;
            frame_ctr = 0;
            file_num++;
        }

        double elapsed = current_time() - st;
        write_time_metric.set(elapsed);

        buf->mark_frame_empty(unique_name, frame_id);

        frame_id = (frame_id + 1) % buf->num_frames;
    }

    DEBUG("Exiting");
}
