/**
 * @file
 * @brief A TCP client's connect and send for the record streams (GnssPwDespread).
 */

#ifndef GNSS_TCP_CLIENT_HPP
#define GNSS_TCP_CLIENT_HPP

#include <cstddef> // for size_t
#include <cstdint> // for uint8_t
#include <string>  // for string

namespace gnss {

/**
 * Connect to IPv4 @p ip, port @p port, waiting at most @p timeout_s, with sends on the socket
 * timing out after @p timeout_s too. Returns the socket, or -1 with errno set (EINVAL for an
 * address that is not IPv4).
 */
int tcp_connect(const std::string& ip, int port, double timeout_s);

/// Send all @p n bytes at @p data on @p fd: false on an error or a timed-out send.
bool tcp_send_all(int fd, const uint8_t* data, size_t n);

} // namespace gnss

#endif // GNSS_TCP_CLIENT_HPP
