#ifndef GNSS_ELEM_PHASORS_HPP
#define GNSS_ELEM_PHASORS_HPP
/**
 * @file gnssElemPhasors.hpp
 * @brief One satellite's per-element phasors along the channels, for the beam cube's fringestop.
 *  - gnss::ElemPhasors
 *
 * Within a cube window (~1 s) a satellite crosses the array's fringes: a GuoWang LEO satellite
 * near zenith turns a 74 m baseline by 2 cycles at 1202 MHz, a GPS satellite by 0.06. The cube
 * keeps every element, so the assembler takes that motion out record by record, before the
 * window's coherent sum, by exp(2 pi i f tau_e) with tau_e the change of element e's delay
 * between the window's middle and the record's (gnss::ElemSteer::displacement, turns_per_hz).
 *
 * This runs for every record of every satellite, so it takes one sine and cosine per element for
 * the first channel and one per element for each new channel spacing; a channel at the spacing of
 * the one before costs a complex multiply per element. The loops are written for the compiler's
 * vectoriser: a libm sincos per element would cost more than the cube's own sums.
 */

#include <cmath>
#include <complex>
#include <vector>

namespace gnss {

class ElemPhasors {
public:
    /// Channel spacing of the freq_ids, Hz (3200 MHz / 16384).
    static constexpr double DF_HZ = 0.1953125e6;

    /// A new record: @p tau holds each of @p n_elem elements' phase per Hz, in turns. It must
    /// stay valid while at() is called.
    void start(const double* tau, int n_elem) {
        _tau = tau;
        _n = n_elem;
        _have = false;
        _step = 0;
        _re.resize((size_t)n_elem);
        _im.resize((size_t)n_elem);
        _step_re.resize((size_t)n_elem);
        _step_im.resize((size_t)n_elem);
    }

    /// Move to the channel @p freq_id (RF freq_id x DF_HZ): re() and im() hold its phasors.
    void at(int freq_id) {
        if (!_have) {
            cis(_tau, freq_id * DF_HZ, _n, _re.data(), _im.data());
            _have = true;
        } else if (freq_id != _fid) {
            if (freq_id - _fid != _step) {
                _step = freq_id - _fid;
                cis(_tau, _step * DF_HZ, _n, _step_re.data(), _step_im.data());
            }
            multiply(_step_re.data(), _step_im.data(), _n, _re.data(), _im.data());
        }
        _fid = freq_id;
    }

    const double* re() const {
        return _re.data();
    }
    const double* im() const {
        return _im.data();
    }

    /// One channel of one record into a cube window's sums: each element's amplitude is
    /// @p corr (interleaved re, im) x @p inv x @p rot; coh_re/coh_im take it times this
    /// channel's phasor, @p incoh its power. The power is that of the amplitude before the
    /// phasor, in the operations of the plain sum, so it is the same to the last bit.
    void add(const double* __restrict__ corr, double inv, std::complex<double> rot,
             double* __restrict__ coh_re, double* __restrict__ coh_im,
             double* __restrict__ incoh) const {
        const double* __restrict__ pr = _re.data();
        const double* __restrict__ pi = _im.data();
        for (int el = 0; el < _n; ++el) {
            const std::complex<double> v =
                std::complex<double>(corr[2 * el] * inv, corr[2 * el + 1] * inv) * rot;
            coh_re[el] += v.real() * pr[el] - v.imag() * pi[el];
            coh_im[el] += v.real() * pi[el] + v.imag() * pr[el];
            incoh[el] += std::norm(v);
        }
    }

    /// re + i im = exp(2 pi i t[k] scale), to 1e-9. The polynomials take half the angle, inside
    /// +-pi/2, and one squaring doubles it.
    static void cis(const double* __restrict__ t, double scale, int n, double* __restrict__ re,
                    double* __restrict__ im) {
        for (int k = 0; k < n; ++k) {
            const double x = t[k] * scale;
            const double u = M_PI * (x - std::nearbyint(x));
            const double q = u * u;
            // sin(u) / u to u^12 and cos(u) to u^14
            double s = 1.0 / 6227020800.0;
            s = s * q - 1.0 / 39916800.0;
            s = s * q + 1.0 / 362880.0;
            s = s * q - 1.0 / 5040.0;
            s = s * q + 1.0 / 120.0;
            s = s * q - 1.0 / 6.0;
            s = (s * q + 1.0) * u;
            double c = -1.0 / 87178291200.0;
            c = c * q + 1.0 / 479001600.0;
            c = c * q - 1.0 / 3628800.0;
            c = c * q + 1.0 / 40320.0;
            c = c * q - 1.0 / 720.0;
            c = c * q + 1.0 / 24.0;
            c = c * q - 1.0 / 2.0;
            c = c * q + 1.0;
            re[k] = c * c - s * s;
            im[k] = 2.0 * s * c;
        }
    }

private:
    static void multiply(const double* __restrict__ sr, const double* __restrict__ si, int n,
                         double* __restrict__ re, double* __restrict__ im) {
        for (int k = 0; k < n; ++k) {
            const double r = re[k] * sr[k] - im[k] * si[k];
            im[k] = re[k] * si[k] + im[k] * sr[k];
            re[k] = r;
        }
    }

    const double* _tau = nullptr;
    int _n = 0;
    int _fid = 0;       ///< the channel re() and im() are at
    int _step = 0;      ///< the spacing _step_* hold, freq_ids; 0 = none yet
    bool _have = false; ///< at() has been called for this record
    std::vector<double> _re, _im, _step_re, _step_im;
};

} // namespace gnss

#endif
