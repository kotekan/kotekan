/**
 * @file
 * @brief The armed windows of the FrameWindowGate stages, for the stages upstream of a gate.
 *  - gnss::FrameWindowBoard
 */
#ifndef GNSS_FRAME_WINDOW_HPP
#define GNSS_FRAME_WINDOW_HPP

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace gnss {

/**
 * @class FrameWindowBoard
 * @brief Process-wide board of the FrameWindowGate windows, by gate unique_name.
 *
 * A gate publishes its window whenever it changes (under its own lock, so the board follows
 * the gate's order of changes). A stage upstream of the gate (cudaGnssBeamDump) asks whether
 * the frame it is about to produce would pass, and skips the work the gate would drop.
 *
 * A gate also tags each frame it passes with the number of the window it passed it in, by
 * output buffer name and frame_id, before marking the frame full. The sink (rawFileWrite) reads
 * the tag after it gets the frame, and starts a new file when the window changes.
 */
class FrameWindowBoard {
public:
    static FrameWindowBoard& instance() {
        static FrameWindowBoard board;
        return board;
    }

    /// The gate's window now: it passes a frame with clock seq when armed and
    /// start_seq <= seq < end_seq (end_seq <= 0: open-ended).
    void publish(const std::string& gate, bool armed, int64_t start_seq, int64_t end_seq) {
        std::lock_guard<std::mutex> lk(_mtx);
        _windows[gate] = Window{armed, start_seq, end_seq};
    }

    void remove(const std::string& gate) {
        std::lock_guard<std::mutex> lk(_mtx);
        _windows.erase(gate);
    }

    /// Whether @p gate passes a frame whose clock reads @p seq. False when no such gate has
    /// published, which @p found reports.
    bool in_window(const std::string& gate, int64_t seq, bool& found) const {
        std::lock_guard<std::mutex> lk(_mtx);
        const auto it = _windows.find(gate);
        found = it != _windows.end();
        if (!found)
            return false;
        const Window& w = it->second;
        return w.armed && seq >= w.start_seq && (w.end_seq <= 0 || seq < w.end_seq);
    }

    /// Tag frame @p frame_id of the gate output buffer @p buf with the window it was passed in.
    void tag_frame(const std::string& buf, int frame_id, uint64_t window) {
        std::lock_guard<std::mutex> lk(_mtx);
        std::vector<uint64_t>& tags = _frame_windows[buf];
        if ((size_t)frame_id >= tags.size())
            tags.resize(frame_id + 1);
        tags[frame_id] = window;
    }

    /// The window frame @p frame_id of @p buf was passed in. False when no gate has tagged it.
    bool frame_window(const std::string& buf, int frame_id, uint64_t& window) const {
        std::lock_guard<std::mutex> lk(_mtx);
        const auto it = _frame_windows.find(buf);
        if (it == _frame_windows.end() || (size_t)frame_id >= it->second.size())
            return false;
        window = it->second[frame_id];
        return true;
    }

    void remove_tags(const std::string& buf) {
        std::lock_guard<std::mutex> lk(_mtx);
        _frame_windows.erase(buf);
    }

private:
    struct Window {
        bool armed;
        int64_t start_seq;
        int64_t end_seq;
    };
    mutable std::mutex _mtx;
    std::map<std::string, Window> _windows;
    std::map<std::string, std::vector<uint64_t>> _frame_windows;
};

} // namespace gnss

#endif // GNSS_FRAME_WINDOW_HPP
