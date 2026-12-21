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
    close();
}


bool BasebandFileRaw::close() {
    if (fd < 0)
        return true;
    DEBUG("Closing baseband file {}: {}", name, fd);

    // write_frame does not wait for the data to reach the disk
    bool complete = flush() == 1 && !write_failed;
    if (complete && fsync(fd) < 0) {
        ERROR("Failed to sync file {:s}.data: {:s}", name, strerror(errno));
        complete = false;
    }
#ifdef __linux__
    // A dump is not read back here: do not keep it in the page cache
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    if (::close(fd) < 0) {
        ERROR("Failed to close file {:s}.data: {:s}", name, strerror(errno));
        complete = false;
    }
    fd = -1;

    if (complete && !frames_dropped)
        std::remove(lock_filename.c_str());
    else
        ERROR("File {:s}.data lacks frames, its lock file {:s} is left in place", name,
              lock_filename);
    return complete;
}


int32_t BasebandFileRaw::write_frame(const BasebandFrameView& frame) {

    assert(fd >= 0);
    assert(metadata_size + frame.data_size() == frame_size);
    if (file_corrupt) {
        frames_dropped = true;
        return -1;
    }

    auto meta = frame.metadata();
    assert(meta->get_serialized_size() == metadata_size);

    if (frames_per_write == 1) {
        // The frame fills a write by itself: it goes to the file without a copy
        char metabuf[metadata_size];
        meta->serialize(metabuf);
        const uint64_t offset = write_index * frame_size;
        if (!write_at(metabuf, metadata_size, offset)
            || !write_at((const char*)frame.data(), frame.data_size(), offset + metadata_size)
            || !start_writeout(offset, frame_size))
            return 0;
        write_index++;
        return 1;
    }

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

    const uint64_t offset = write_index * frame_size;
    if (!write_at(pending.data(), pending.size(), offset)
        || !start_writeout(offset, pending.size()))
        return 0;

    write_index += pending.size() / frame_size;
    // Give the memory back: a dump has a file per frequency, open long after its last frame
    std::vector<char>().swap(pending);
    return 1;
}


bool BasebandFileRaw::write_at(const char* bytes, const size_t size, const uint64_t offset) {
    // Write in a retry loop in case a signal interrupts the write
    size_t written = 0;
    while (written < size) {
        const ssize_t nbytes =
            TEMP_FAILURE_RETRY(pwrite(fd, bytes + written, size - written, offset + written));
        if (nbytes < 0) {
            ERROR("Write error attempting to write {:d} bytes into file {:s}: {:s}", size, name,
                  strerror(errno));
            write_failed = true;
            return false;
        }
        written += nbytes;
    }
    return true;
}


bool BasebandFileRaw::start_writeout(const uint64_t offset, const uint64_t size) {
#ifdef __linux__
    // Start to write the frames out and do not wait for them: on a network file system the
    // wait is a round trip to the server for each write. Only whole pages: the next write
    // fills the rest of the last one, and on NFS a write to a page in flight waits for the
    // server's COMMIT. The pages are dropped at close, for the same reason.
    const uint64_t page = sysconf(_SC_PAGESIZE);
    const uint64_t begin = offset / page * page;
    const uint64_t end = (offset + size) / page * page;
    if (end > begin && sync_file_range(fd, begin, end - begin, SYNC_FILE_RANGE_WRITE) < 0) {
        ERROR("Failed to start the write-out of file {:s}.data: {:s}", name, strerror(errno));
        write_failed = true;
        return false;
    }
#else
    (void)offset;
    (void)size;
#endif
    return true;
}
