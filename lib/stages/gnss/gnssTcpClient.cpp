#include "gnssTcpClient.hpp"

#include <arpa/inet.h>  // for inet_pton, htons
#include <cerrno>       // for errno, EINPROGRESS, EINTR, EINVAL, ETIMEDOUT
#include <fcntl.h>      // for fcntl, F_GETFL, F_SETFL, O_NONBLOCK
#include <netinet/in.h> // for sockaddr_in
#include <poll.h>       // for poll, pollfd, POLLOUT
#include <sys/socket.h> // for socket, connect, send, setsockopt, getsockopt
#include <sys/time.h>   // for timeval
#include <unistd.h>     // for close

namespace gnss {

int tcp_connect(const std::string& ip, int port, double timeout_s) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) != 1) {
        errno = EINVAL;
        return -1;
    }
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
        return -1;
    // A non-blocking connect, so that an unreachable server holds the caller for at most the
    // timeout.
    const int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    int rc = connect(fd, (sockaddr*)&addr, sizeof(addr));
    if (rc < 0 && errno == EINPROGRESS) {
        pollfd pfd{fd, POLLOUT, 0};
        int err = ETIMEDOUT;
        socklen_t len = sizeof(err);
        if (poll(&pfd, 1, (int)(timeout_s * 1000.0)) == 1)
            getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
        rc = err == 0 ? 0 : -1;
        errno = err;
    }
    if (rc < 0) {
        const int e = errno;
        close(fd);
        errno = e;
        return -1;
    }
    fcntl(fd, F_SETFL, flags);
    timeval tv{(time_t)timeout_s, (suseconds_t)((timeout_s - (double)(time_t)timeout_s) * 1e6)};
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    return fd;
}

bool tcp_send_all(int fd, const uint8_t* data, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        const ssize_t k = send(fd, data + sent, n - sent, MSG_NOSIGNAL);
        if (k < 0 && errno == EINTR)
            continue;
        if (k <= 0)
            return false;
        sent += (size_t)k;
    }
    return true;
}

} // namespace gnss
