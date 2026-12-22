#ifndef RAW_FILE_WRITE_H
#define RAW_FILE_WRITE_H

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer

#include <stdint.h> // for uint32_t
#include <string>   // for string, basic_string

/**
 * @class rawFileWrite
 * @brief Stream a buffer to disk.
 *
 * When a FrameWindowGate produces in_buf, the first frame of each new gate window closes the
 * open file and starts the next file number, so no file holds frames of two windows. The last
 * file of a window can then hold fewer than num_frames_per_file frames.
 *
 * @par Buffers:
 * @buffer in_buf Buffer to write to disk.
 *     @buffer_format Any
 *     @buffer_metadata Any
 *
 * @conf base_dir  String. Directory to write into.
 * @conf file_name String. Base filename to write.
 * @conf file_ext  String. File extension.
 * @conf num_frames_per_file Int. No of frames to write into a single file.
 * @conf exit_after_n_files  Int. Stop writing after this many files, Default 0 = unlimited files.
 * @conf prefix_hostname    Bool. Prefix the filename with the hostname. Default true.
 * @conf short_hostname     Bool. Use the hostname up to its first dot as the prefix. Default
 *                          false.
 * @conf allow_ndarray      Bool. Write an NDArray buffer's raw bytes instead of failing.
 *                          Default false. The frame descriptor is NOT written, so the
 *                          reader has to know the shape out of band.
 * @conf continue_numbering Bool. Number files from one past the highest existing
 *                          file of the same name in base_dir, instead of from 0.
 *                          Default false. Files are opened without O_TRUNC, so numbering
 *                          from 0 overwrites existing files in place.
 * @conf create_base_dir    Bool. Create base_dir and its parents at construction. Default
 *                          false, in which case a missing base_dir fails at the first write,
 *                          or at start with continue_numbering.
 *
 * @par Metrics
 * @metric kotekan_rawfilewrite_write_time_seconds
 *         The write time to write out the last frame.
 *
 * @note The on-disk file format is documented in
 *       docs/sphinx/user/file_formats/raw_frames.rst. Any change to the byte
 *       layout written by this stage should be reflected there.
 *
 * @author Andre Renard
 **/
class rawFileWrite : public kotekan::Stage {
public:
    rawFileWrite(kotekan::Config& config, const std::string& unique_name,
                 kotekan::bufferContainer& buffer_container);
    virtual ~rawFileWrite();
    void main_thread() override;

private:
    Buffer* buf;
    std::string _base_dir;
    std::string _file_name;
    std::string _file_ext;
    uint32_t _num_frames_per_file;
    uint32_t _exit_after_n_files;
    /// Write NDArray-descriptor buffers anyway (shape known out of band; see the .cpp note).
    bool _allow_ndarray = false;
    bool _continue_numbering = false;
    // Prefix file name with hostname or not
    bool _prefix_hostname;
    bool _short_hostname;
};

#endif
