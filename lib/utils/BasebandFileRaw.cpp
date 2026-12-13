#include "BasebandFileRaw.hpp"

#include "BasebandMetadata.hpp" // for BasebandMetadata
#include "visFile.hpp"          // for create_lockfile

#include "fmt.hpp" // for compile_string_to_view, format, fmt

#include <algorithm>  // for max
#include <assert.h>   // for assert
#include <cstdio>     // for remove, SEEK_END, size_t
#include <errno.h>    // for errno
#include <fcntl.h>    // for open, posix_fadvise, sync_file_range, O_CREAT, O_WRONLY
#include <memory>     // for __shared_ptr_access, shared_ptr
#include <stdexcept>  // for runtime_error
#include <string.h>   // for memcpy, strerror
#include <sys/stat.h> // for S_IRGRP, S_IROTH, S_IRUSR, S_IWGRP, S_IWUSR
#include <unistd.h>   // for TEMP_FAILURE_RETRY, close, fsync, lseek, off_t, pwrite, ssize_t


BasebandFileRaw::BasebandFileRaw(const std::string& name, const uint32_t frame_size) :
    name(name), frame_size(frame_size),
    frames_per_write(std::max<uint64_t>(1, write_bytes / frame_size)) {

    metadata_size = BasebandMetadata().get_serialized_size();

    write_index = 0;

    // Create the lock file and then open other files
    DEBUG("Opening baseband file {:s}", name);
    lock_filename = create_lockfile(name);
    if ((fd = open((name + ".data").c_str(), O_CREAT | O_WRONLY,
                   S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP | S_IROTH))
        == -1) {
        throw std::runtime_error(
            fmt::format(fmt("Failed to open file {:s}.data: {:s}."), name, strerror(errno)));
    }

    // Get the current file size
    off_t file_size = lseek(fd, 0, SEEK_END);

    if (file_size < 0 || file_size % frame_size != 0) {
        // TODO Better error handling here, e.g. open a new file
        ERROR("The current file is likely corrupt size {:d}, writes to it will be dropped.  "
              "Expected multiple of the frame size {:d}",
              file_size, frame_size);
        file_corrupt = true;
    } else {
        file_corrupt = false;
        write_index = file_size / frame_size;
    }
}

BasebandFileRaw::~BasebandFileRaw() {
    DEBUG("Closing baseband file {}: {}", name, fd);
    // write_frame does not wait for the data to reach the disk
    if (flush() == 1 && fsync(fd) < 0)
        ERROR("Failed to sync file {:s}.data: {:s}", name, strerror(errno));
    close(fd);

    std::remove(lock_filename.c_str());
}


int32_t BasebandFileRaw::write_frame(const BasebandFrameView& frame) {

    assert(metadata_size + frame.data_size() == frame_size);
    if (file_corrupt) {
        return -1;
    }

    auto meta = frame.metadata();
    assert(meta->get_serialized_size() == metadata_size);
    if (pending.empty())
        pending.reserve(frames_per_write * frame_size);
    const size_t at = pending.size();
    pending.resize(at + frame_size);
    meta->serialize(pending.data() + at);
    memcpy(pending.data() + at + metadata_size, frame.data(), frame.data_size());

    if (pending.size() < frames_per_write * frame_size)
        return 1;
    return flush();
}


int32_t BasebandFileRaw::flush() {
    if (pending.empty())
        return 1;

    // Write in a retry loop in case a signal interrupts the write
    const off_t offset = write_index * frame_size;
    size_t written = 0;
    while (written < pending.size()) {
        const ssize_t nbytes = TEMP_FAILURE_RETRY(
            pwrite(fd, pending.data() + written, pending.size() - written, offset + written));
        if (nbytes < 0) {
            ERROR("Write error attempting to write {:d} bytes into file {:s}: {:s}", pending.size(),
                  name, strerror(errno));
            return 0;
        }
        written += nbytes;
    }

#ifdef __linux__
    // Start to write the frames out and do not wait for them: on a network file system the
    // wait is a round trip to the server for each write. Then drop the pages of the file
    // that are written out, so that a dump does not fill the page cache.
    sync_file_range(fd, offset, pending.size(), SYNC_FILE_RANGE_WRITE);
    posix_fadvise(fd, 0, offset, POSIX_FADV_DONTNEED);
#endif

    write_index += pending.size() / frame_size;
    pending.clear();
    return 1;
}
