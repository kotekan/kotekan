/**
 * @file
 * @brief A node's bad-input list (/updatable_config/bad_inputs) as a GNSS stage follows it.
 *  - gnss::BadInputs
 *  - gnss::parse_bad_inputs
 *  - gnss::BadInputsQueue
 */

#ifndef GNSS_BAD_INPUTS_HPP
#define GNSS_BAD_INPUTS_HPP

#include "json.hpp" // for json

#include <algorithm> // for sort, unique
#include <deque>     // for deque
#include <exception> // for exception
#include <mutex>     // for mutex, lock_guard
#include <string>    // for string
#include <utility>   // for move
#include <vector>    // for vector

namespace gnss {

/// One update of the block bufferBadInputs reads: the flagged frame inputs, sorted, which apply
/// from UTC @c start_time (0: from the next frame).
struct BadInputs {
    std::vector<int> inputs;
    double start_time = 0.0;
    std::string update_id;
};

/// The update in @p j into @p u, or why it is not one. start_time and update_id are optional.
inline std::string parse_bad_inputs(const nlohmann::json& j, BadInputs& u) {
    u = BadInputs();
    try {
        u.inputs = j.at("bad_inputs").get<std::vector<int>>();
        if (j.contains("start_time"))
            u.start_time = j.at("start_time").get<double>();
        if (j.contains("update_id"))
            u.update_id = j.at("update_id").get<std::string>();
    } catch (const std::exception& e) {
        return e.what();
    }
    std::sort(u.inputs.begin(), u.inputs.end());
    u.inputs.erase(std::unique(u.inputs.begin(), u.inputs.end()), u.inputs.end());
    return "";
}

/// Updates staged by the REST thread and taken at frame boundaries: each applies from the first
/// frame that starts at or after its start_time. As in bufferBadInputs, an update that starts
/// before one still queued is dropped.
class BadInputsQueue {
public:
    /// False if @p u was dropped.
    bool stage(BadInputs u) {
        std::lock_guard<std::mutex> lk(_m);
        if (!_q.empty() && u.start_time < _q.back().start_time)
            return false;
        _q.push_back(std::move(u));
        return true;
    }
    /// The newest update due at UTC @p t into @p u, with every older one removed; false if none
    /// is due.
    bool take_due(double t, BadInputs& u) {
        std::lock_guard<std::mutex> lk(_m);
        bool due = false;
        while (!_q.empty() && _q.front().start_time <= t) {
            u = std::move(_q.front());
            _q.pop_front();
            due = true;
        }
        return due;
    }

private:
    std::mutex _m;
    std::deque<BadInputs> _q;
};

} // namespace gnss

#endif // GNSS_BAD_INPUTS_HPP
