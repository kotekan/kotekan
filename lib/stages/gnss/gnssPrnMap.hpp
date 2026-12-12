/**
 * @file
 * @brief The slot -> PRN map a GNSS chain takes on POST set_prns or from its slots_config block.
 *  - gnss::parse_track_prn_map
 *  - gnss::parse_search_prn_map
 */

#ifndef GNSS_PRN_MAP_HPP
#define GNSS_PRN_MAP_HPP

#include "gnssSignal.hpp" // for SignalDescriptor, prn_map_error

#include "json.hpp" // for json

#include <cstdint>   // for int64_t
#include <exception> // for exception
#include <stdexcept> // for runtime_error
#include <string>    // for string, to_string
#include <vector>    // for vector

namespace gnss {

/// The map in @p request, {"prns": [...], "at_hop": h}, for a tracker of @p n_prn slots on
/// signal @p sig, into @p want and @p at_hop, or why it is refused. at_hop is optional; absent or
/// null it is -1, the next frame boundary.
inline std::string parse_track_prn_map(const nlohmann::json& request, int n_prn,
                                       const SignalDescriptor& sig, std::vector<int>& want,
                                       int64_t& at_hop) {
    want.clear();
    at_hop = -1;
    try {
        if (!request.is_object())
            throw std::runtime_error("expected {\"prns\": [...]}");
        if (request.contains("at_hop") && !request.at("at_hop").is_null())
            at_hop = request.at("at_hop").get<int64_t>();
        const nlohmann::json& arr = request.at("prns");
        if (!arr.is_array())
            throw std::runtime_error("expected {\"prns\": [...]}");
        want.reserve(arr.size());
        for (const auto& v : arr)
            want.push_back(v.get<int>());
    } catch (const std::exception& e) {
        return std::string("bad prns payload: ") + e.what();
    }
    if ((int)want.size() != n_prn)
        return "prns has " + std::to_string(want.size()) + " entries but this chain has "
               + std::to_string(n_prn)
               + " slots. The slot count is not live: it sizes every buffer, GPU allocation and "
                 "wire frame in the pipeline, so a resize is a fleet-wide re-plumb and a node "
                 "restart, not a swap. Send exactly one PRN per slot.";
    return prn_map_error(sig, want);
}

/// The map in @p request, {"prns": [...]} or a bare array, for a search of @p n_slots slots,
/// into @p want, or why it is refused. PRNs must be distinct; any at_hop is ignored.
inline std::string parse_search_prn_map(const nlohmann::json& request, size_t n_slots,
                                        std::vector<int>& want) {
    want.clear();
    try {
        const nlohmann::json& arr = request.is_object() ? request.at("prns") : request;
        if (!arr.is_array())
            throw std::runtime_error("expected an array of PRNs, or {\"prns\": [...]}");
        for (const auto& v : arr)
            want.push_back(v.get<int>());
    } catch (const std::exception& e) {
        return std::string("bad prns payload: ") + e.what();
    }
    // Same length rule as the tracker: per-slot tables are sized once, so a resize needs a
    // restart.
    if (want.size() != n_slots)
        return "prns has " + std::to_string(want.size()) + " entries but this search has "
               + std::to_string(n_slots) + " slots; the count is not live";
    for (size_t i = 0; i < want.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            if (want[j] == want[i])
                return "PRN " + std::to_string(want[i]) + " appears twice";
    return "";
}

} // namespace gnss

#endif // GNSS_PRN_MAP_HPP
