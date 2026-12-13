#include "BasebandFileRaw.hpp"

#include "BasebandMetadata.hpp" // for BasebandMetadata
#include "visFile.hpp"          // for create_lockfile

#include "fmt.hpp" // for compile_string_to_view, format, fmt

#include <assert.h>   // for assert
#include <cstdio>     // for remove, SEEK_END, size_t
#include <errno.h>    // for errno
#include <fcntl.h>    // for open, posix_fadvise, sync_file_range, O_CREAT, O_WRONLY
#include <memory>     // for __shared_ptr_access, shared_ptr
#include <stdexcept>  // for runtime_error
#include <string.h>   // for strerror
#include <sys/stat.h> // for S_IRGRP, S_IROTH, S_IRUSR, S_IWGRP, S_IWUSR
#include <sys/uio.h>  // for iovec, pwritev
#include <unistd.h>   // for TEMP_FAILURE_RETRY, close, fsync, lseek, off_t, ssize_t


BasebandFileRaw::BasebandFileRaw(const std::string& name, const uint32_t frame_size) :
    name(name), frame_size(frame_size) {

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
    if (fsync(fd) < 0)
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
    char metabuf[metadata_size];
    meta->serialize(metabuf);

    // One write for the metadata and the data, in a retry loop in case a signal interrupts it
    const off_t offset = write_index * frame_size;
    size_t written = 0;
    while (written < frame_size) {
        iovec iov[2];
        int iovcnt = 0;
        if (written < metadata_size)
            iov[iovcnt++] = {metabuf + written, metadata_size - written};
        const size_t data_written = written < metadata_size ? 0 : written - metadata_size;
        iov[iovcnt++] = {(char*)frame.data() + data_written, frame.data_size() - data_written};
        const ssize_t nbytes = TEMP_FAILURE_RETRY(pwritev(fd, iov, iovcnt, offset + written));
        if (nbytes < 0) {
            ERROR("Write error attempting to write {:d} bytes into file {:s}: {:s}", frame_size,
                  name, strerror(errno));
            return 0;
        }
        written += nbytes;
    }

#ifdef __linux__
    // Start to write the frame out and do not wait for it: on a network file system the
    // wait is a round trip to the server for each frame. Then drop the pages of the file
    // that are written out, so that a dump does not fill the page cache.
    sync_file_range(fd, offset, frame_size, SYNC_FILE_RANGE_WRITE);
    posix_fadvise(fd, 0, offset, POSIX_FADV_DONTNEED);
#endif

    write_index++;
    return 1;
}
