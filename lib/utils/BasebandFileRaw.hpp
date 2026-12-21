/*****************************************
@file
@brief Raw baseband dump output files
- BasebandFileRaw
*****************************************/
#ifndef BASEBAND_FILE_RAW_HPP
#define BASEBAND_FILE_RAW_HPP

#include "BasebandFrameView.hpp" // for BasebandFrameView
#include "kotekanLogging.hpp"    // for kotekanLogging

#include <stddef.h> // for size_t
#include <stdint.h> // for uint32_t, uint64_t, int32_t
#include <string>   // for string, basic_string
#include <vector>   // for vector

/** @brief A CHIME baseband file in raw format
 *
 * The class creates and manages writes to a baseband dump file, usually for a single
 * frequency: each frame carries its frequency in its metadata. It also
 * manages the lock file. Frames are written to the file in groups of up to `write_bytes`, since
 * each write to a network file system costs a round trip to the server; a frame that is more
 * than half of that is written by itself. The file is complete once it is closed, and the
 * lock file is removed then.
 *
 * Each frame in the file is:
 *  - BasebandMetadata struct dump
 *  - baseband buffer frame contents
 *
 * @author Davor Cubranic
 */
class BasebandFileRaw : public kotekan::kotekanLogging {
public:
    BasebandFileRaw(const std::string& name, const uint32_t frame_size);
    BasebandFileRaw() = delete;

    /// Closes the file if `close` has not; a failure is only logged
    ~BasebandFileRaw();

    /**
     * @brief Add a frame to the file.
     *
     * @return 1 if the frame is taken, 0 if a write to the file failed, -1 if the file was
     *         corrupt when it was opened.
     **/
    int32_t write_frame(const BasebandFrameView& frame);

    /**
     * @brief Write the frames not yet in the file, wait for the data to reach the disk and
     *        close the file. No frame can be added after this.
     *
     * @return false if a write to the file failed. The lock file is then left in place, so
     *         that the file does not pass for a complete one, and also when frames were
     *         dropped because the file was corrupt.
     **/
    bool close();

    /// The most bytes written to the file at a time, unless a frame is larger
    static constexpr uint64_t write_bytes = 512 * 1024;

    // File name (used for debugging)
    const std::string name;

private:
    // The size of each frame in the file (metadata + data).
    uint64_t frame_size;
    bool file_corrupt;

    // File descriptors and related
    int fd;
    std::string lock_filename;

    uint64_t write_index;
    uint32_t metadata_size;

    /// A write to the file failed
    bool write_failed = false;
    /// Frames were dropped because the file was corrupt
    bool frames_dropped = false;

    /// Write `size` bytes at `offset` of the file
    bool write_at(const char* bytes, size_t size, uint64_t offset);

    /// Write the frames in `pending` to the file
    int32_t flush();

    /// Start to write `size` bytes at `offset` out to the disk, without a wait
    bool start_writeout(uint64_t offset, uint64_t size);

    /// Frames not written to the file yet, at most `frames_per_write`. Not used when a
    /// frame is written by itself.
    const uint64_t frames_per_write;
    std::vector<char> pending;
};

#endif // BASEBAND_FILE_RAW_HPP
