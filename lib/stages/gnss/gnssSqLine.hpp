/**
 * @file
 * @brief Codeless squaring of a BPSK-type signal: the line at twice its carrier, dumped
 *        coherently against a posted carrier model (GnssSqLine).
 */

#ifndef GNSS_SQ_LINE_HPP
#define GNSS_SQ_LINE_HPP

#include <complex> // for complex
#include <cstddef> // for size_t
#include <cstdint> // for int64_t, int8_t, int16_t
#include <map>     // for map
#include <vector>  // for vector

namespace gnss {

/**
 * One line's carrier model at input sample @c sample: the carrier phase left after the input's
 * mix to the nominal carrier (@c carrier_cycles), its rate and acceleration. The wipe is twice
 * it. @c id names the line (a PRN, or any id the poster chooses).
 */
struct SqModel {
    int id = 0;
    int64_t sample = 0;
    double carrier_cycles = 0.0;
    double doppler_hz = 0.0;
    double doppler_hz_per_s = 0.0;
};

/**
 * One line's dump: sum of y^2 exp(-i 2 pi w) over the dump's quads, y the band's chip-matched
 * samples (one every four input samples) and w the wipe, twice the model's carrier. @c wipe_cycles
 * is w at the dump's middle, mod 1: the line's phase there is wipe_cycles + arg(z) / 2 pi.
 * @c sigma is sqrt(sum |y|^4), z's scale for noise alone; @c power is mean |y|^2.
 */
struct SqDump {
    int id = 0;
    int64_t sample0 = 0; ///< the dump's first input sample
    std::complex<double> z;
    double wipe_cycles = 0.0;
    double sigma = 0.0;
    double power = 0.0;
};

/**
 * The input mixed to the nominal carrier with a phase-continuous table, summed over four
 * samples (a quad), and over @c box_quads quads (y: about a chip's matched filter), squared,
 * and dumped per line over @c dump_quads quads aligned to whole multiples of the dump from
 * sample 0. New models apply from the next dump; a gap drops the dumps it touches. The input
 * must come in whole quads from a multiple of four samples.
 */
class SqLine {
public:
    SqLine(double sample_rate, double lo_hz, double carrier_hz, int box_quads, int dump_quads,
           double model_max_age_s);

    void set_models(const std::vector<SqModel>& models);
    /// @p n complex int8 samples from sample @p seq; complete dumps to @p out.
    void process(const int8_t* iq, size_t n, int64_t seq, std::vector<SqDump>& out);
    std::vector<SqModel> models() const;

private:
    struct Line {
        SqModel model;
        std::complex<double> z;
    };
    double carrier_at(const SqModel& m, double sample) const;
    void start_dump(int64_t q);
    void end_dump(std::vector<SqDump>& out);
    void run(int64_t q, size_t n);

    double _fs;
    int _box, _dump;
    double _max_age;
    int64_t _mix_den = 1;
    std::vector<int16_t> _mix; ///< exp(-i 2 pi off n / fs) for n mod _mix_den, interleaved

    std::map<int, Line> _lines;
    std::vector<SqModel> _pending;
    bool _have_pending = false;

    int64_t _end = -1;                       ///< the next input sample expected
    std::vector<std::complex<float>> _quads; ///< quads from quad _q0 on
    int64_t _q0 = 0;
    int64_t _dump_q = -1;       ///< the current dump's first quad; -1 before the first
    int64_t _next_q = 0;        ///< the next quad to box
    int _n_in_dump = 0;
    double _sum_y2 = 0.0, _sum_y4 = 0.0;
    std::vector<std::complex<double>> _y2, _rot;
};

} // namespace gnss

#endif // GNSS_SQ_LINE_HPP
