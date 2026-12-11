#include "gnssInputGap.hpp"

#include <mutex> // for mutex, lock_guard

namespace gnss {

namespace {
std::mutex gap_mutex;
InputGap gap;
} // namespace

void note_input_gap(long long start, long long len) {
    std::lock_guard<std::mutex> lk(gap_mutex);
    gap.seq += 1;
    gap.start = start;
    gap.len = len;
}

InputGap last_input_gap() {
    std::lock_guard<std::mutex> lk(gap_mutex);
    return gap;
}

} // namespace gnss
