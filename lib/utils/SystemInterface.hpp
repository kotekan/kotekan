#ifndef SYSTEM_INTERFACE_HPP
#define SYSTEM_INTERFACE_HPP

#include <string> // for string, operator+


/**
 * @brief Contains wrappers for system calls.
 *
 **/

/**
 * @brief Get the username from the system.
 *
 * @returns Username as a string.
 **/
const std::string get_username();

/**
 * @brief Get the hostname of the system.
 *
 * @returns Host name as a string.
 **/
const std::string get_hostname();

/**
 * @brief Get the hostname up to its first dot.
 *
 * @returns Short host name as a string.
 **/
const std::string get_short_hostname();

#endif // SYSTEM_INTERFACE_HPP
