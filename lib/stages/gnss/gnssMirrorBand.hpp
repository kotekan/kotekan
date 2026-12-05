/**
 * @file
 * @brief A band's channels and their mirror images about a carrier, on a fixed channel grid.
 *  - gnss::MirrorBand
 */

#ifndef GNSS_MIRROR_BAND_HPP
#define GNSS_MIRROR_BAND_HPP

#include <complex> // for complex
#include <cstddef> // for size_t
#include <cstdint> // for int8_t, int64_t
#include <fftw3.h> // for fftwf_complex, fftwf_plan
#include <string>  // for string
#include <vector>  // for vector

namespace gnss {

/**
 * @class MirrorBand
 * @brief Channels of a band, and their mirror images about a carrier, from int8 I/Q samples.
 *
 * A signal on a real-valued code (GPS P(Y), M) has a spectrum symmetric about its carrier, so
 * the conjugate of the band at carrier - d carries the same code as the band at carrier + d,
 * with the noise of the other sideband. Mirror channel c is that conjugate, reflected onto
 * channel c's frequencies. Rotated by exp(+i 2 pi rotation_cycles()) for one satellite, it
 * correlates with channel c as a code replica of that satellite would: in-phase components add
 * and quadrature components subtract, so a balanced I/Q pair gives nothing.
 *
 * The samples (sample_rate, centred on lo_hz) are cut into blocks of block_samples(), whose
 * transform has bins of channel_hz / out_per_block(). Channel c (min_freq_id to max_freq_id,
 * centred on c * channel_hz) takes its out_per_block() bins and is transformed back to as many
 * samples, one every 1 / channel_hz, so block k gives channel samples at input samples
 * (k + m / out_per_block()) * block_samples(), m = 0 ... out_per_block() - 1. Each block is a
 * circular transform of its own samples. The mirror channel's bins are the conjugates of the
 * bins reflected about carrier_hz. White input keeps its rms in every channel. set_shift() moves
 * every output sample later by a fraction of a channel sample, to put it on another grid.
 *
 * The geometry must be exact: channel_hz a rational multiple of sample_rate, every channel
 * centre and 2 (carrier_hz - lo_hz) whole bins from lo_hz, and every channel and its mirror
 * inside the sampled band. The constructor throws std::invalid_argument otherwise.
 */
class MirrorBand {
public:
    /**
     * @param wisdom_file  FFTW wisdom holding the block transform, or empty. With a file the
     *                     forward plan must come from it (std::runtime_error if it cannot);
     *                     without one it is estimated, which can be much slower.
     */
    MirrorBand(double sample_rate, double lo_hz, double carrier_hz, double channel_hz,
               int min_freq_id, int max_freq_id, const std::string& wisdom_file);
    ~MirrorBand();
    MirrorBand(const MirrorBand&) = delete;
    MirrorBand& operator=(const MirrorBand&) = delete;

    /// Input samples per block.
    size_t block_samples() const {
        return _n;
    }
    /// Output samples per channel per block.
    size_t out_per_block() const {
        return _m;
    }
    size_t num_channels() const {
        return _n_chan;
    }

    /**
     * One block: @p iq holds block_samples() int8 I/Q pairs. Channel i's out_per_block()
     * samples go to mirror + i * stride, and to direct + i * stride when @p direct is given.
     */
    void process(const int8_t* iq, std::complex<float>* mirror, std::complex<float>* direct,
                 size_t stride);

    /**
     * Output sample m of a block starting at input sample s0 is taken at input sample
     * s0 + @p samples + m * block_samples() / out_per_block(), each channel still mixed down
     * from its centre at that sample's time. @p samples is in [0, block_samples() /
     * out_per_block()); the block's last @p samples wrap round from its start.
     */
    void set_shift(double samples);
    double shift() const {
        return _shift;
    }

    /**
     * The rotation, in cycles, that turns mirror output sample @p m of a block starting at
     * absolute input sample @p block_start into a replica of a satellite whose carrier phase
     * at that sample's time is @p phase_cycles (relative to lo_hz, as a tracker on these
     * samples measures it): 2 * phase_cycles less the reflection's own advance, which is
     * 2 (carrier_hz - lo_hz) times the sample's time from sample 0. So the rotation is twice the
     * carrier's phase relative to carrier_hz. block_start must be a multiple of block_samples()
     * for the result to be absolute.
     */
    double rotation_cycles(int64_t block_start, size_t m, double phase_cycles) const;

private:
    size_t _n, _m, _n_chan;
    int64_t _refl;                             ///< 2 (carrier_hz - lo_hz) in bins
    std::vector<int> _direct_src, _mirror_src; ///< per channel, the source bin of each output bin
    float _scale;
    double _shift = 0;
    std::vector<std::complex<float>> _ramp; ///< per output bin, the shift's phase; empty at 0
    fftwf_complex* _in = nullptr;
    fftwf_complex* _spec = nullptr;
    fftwf_complex* _bins = nullptr;
    fftwf_complex* _out = nullptr;
    fftwf_plan _fwd = nullptr;
    fftwf_plan _inv = nullptr;

    void transform(const std::vector<int>& src, bool conj, std::complex<float>* dst, size_t stride);
    /// Destroy the plans and free the arrays; the caller holds the FFTW planner lock.
    void release();
};

} // namespace gnss

#endif // GNSS_MIRROR_BAND_HPP
