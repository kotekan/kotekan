#ifndef GNSS_INPUT_GAP_HPP
#define GNSS_INPUT_GAP_HPP
/**
 * @file gnssInputGap.hpp
 * @brief The newest run of zeros an input stage wrote in place of lost samples.
 *
 * bladeRFInput keeps the stream's timeline across a dropout by writing zeros, so downstream
 * stages see no break in sample_seq. It notes each such run here, and a downstream stage that
 * wants to look at what a dropout did (GnssCoherentCombiner's ADR capture) reads it back.
 */

namespace gnss {

/// A zero-filled run [start, start + len) in stream samples (gnss_chan sample_seq). seq counts
/// the runs noted since the process started (0: none yet).
struct InputGap {
    long long seq = 0;
    long long start = -1;
    long long len = 0;
};

/// Note a zero-filled run. Thread-safe.
void note_input_gap(long long start, long long len);

/// The newest run noted. Thread-safe.
InputGap last_input_gap();

} // namespace gnss

#endif // GNSS_INPUT_GAP_HPP
