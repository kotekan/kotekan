/**
 * @file
 * @brief A carrier loop on a prompt with an unknown data sign.
 *  - gnss::SignLoop
 */

#ifndef GNSS_SIGN_LOOP_HPP
#define GNSS_SIGN_LOOP_HPP

#include <algorithm> // for clamp, max
#include <cmath>     // for abs, arg, polar, norm, M_PI
#include <complex>   // for complex

namespace gnss {

/// A second-order PLL on one satellite's prompt, each piece of it turned by the sign that puts it
/// along the loop's phase. The phase is so open by half a cycle. python's gnss_broker/fleetadr.py
/// holds the same loop, step for step.
struct SignLoop {
    /// 10 Hz noise bandwidth at damping 1/sqrt(2). On the DRAO site's records with noise added it
    /// holds 1 ms symbols to 26 dB-Hz.
    static constexpr double ZETA = 0.707;
    static constexpr double WN = 10.0 / 0.53; // rad/s
    /// Weights of each record in the running amplitude and in the lock measure's powers.
    static constexpr double W_AMP = 0.01;
    static constexpr double W_POW = 0.005;
    /// Unlocked: the lock measure below which the loop may be moved to a measured rate, the
    /// records between checks, how far the rate sum must stand out of its noise (sigma^2), and
    /// the smallest move (nearer than that the loop pulls in alone).
    static constexpr double LOCK_MIN = 0.2;
    static constexpr int RATE_RECORDS = 128;
    static constexpr double RATE_SIG2 = 25.0;
    static constexpr double RATE_MIN_HZ = 3.0;

    double th = 0.0;  ///< carrier phase of the prompt (rad)
    double om = 0.0;  ///< its rate (rad/s)
    double amp = 0.0; ///< running mean of the wiped prompt along the phase
    /// Running mean powers along and across the phase: both hold the noise, and only the first
    /// holds a locked signal.
    double pow_i = 0.0, pow_q = 0.0;
    /// Sum of the squared products of records @c rate_lag apart since the last check and of their
    /// powers, which give the rate of a signal the loop has not locked to, up to
    /// +-1 / (4 rate_lag dt).
    std::complex<double> rate_sum;
    double rate_pow = 0.0;
    std::complex<double> prev1, prev2; ///< the last two wiped records
    long long n = 0;                   ///< records in the loop
    int rate_lag;                      ///< 1, or 2 where only every other record is filled

    explicit SignLoop(int lag = 1) : rate_lag(lag) {}

    /// Lock measure: signal over signal plus noise power in one record, ~0 unlocked.
    double lock() const {
        return pow_i + pow_q > 0.0 ? (pow_i - pow_q) / (pow_i + pow_q) : 0.0;
    }

    /// The loop's phase for a record @p dt seconds after the last, before that record moves it.
    double predict(double dt) const {
        return th + om * dt;
    }

    /// Fold a record, @p dt seconds after the last one: its head @p h and tail @p t, which may
    /// differ in sign (un-normalized, so each weighs by its replica energy). Returns the record
    /// with both turned by the signs that put them along the loop's phase.
    std::complex<double> wipe(std::complex<double> h, std::complex<double> t, double dt) {
        th += om * dt;
        if (std::norm(h + t) == 0.0)
            return 0.0; // a record of zeros has no phase: the loop coasts
        if (n == 0)
            th = std::arg(h + t);
        ++n;
        const std::complex<double> rot = std::polar(1.0, -th);
        h *= rot;
        t *= rot;
        const std::complex<double> z = (h.real() < 0.0 ? -h : h) + (t.real() < 0.0 ? -t : t);
        const std::complex<double> v = z * std::conj(rot);

        amp += std::max(W_AMP, 1.0 / (double)n) * (z.real() - amp);
        const double w = std::max(W_POW, 1.0 / (double)n);
        pow_i += w * (z.real() * z.real() - pow_i);
        pow_q += w * (z.imag() * z.imag() - pow_q);
        if (amp > 0.0) {
            const double e = std::clamp(z.imag() / amp, -1.0, 1.0);
            th += 2.0 * ZETA * WN * dt * e;
            om += WN * WN * dt * e;
        }

        // Alone the loop pulls in a few Hz. While it is not locked, the squared products, summed
        // until they stand out of the noise, measure a larger rate, and the loop moves there
        // once. The wiped records' phase never reads them.
        if (n > rate_lag) {
            const std::complex<double> d = v * std::conj(rate_lag == 1 ? prev1 : prev2);
            rate_sum += d * d;
            rate_pow += std::norm(d) * std::norm(d);
        }
        prev2 = prev1;
        prev1 = v;
        if (dt > 0.0 && n % RATE_RECORDS == 0) {
            const double rate = std::arg(rate_sum) / (2.0 * rate_lag * dt);
            const bool unlocked = lock() < LOCK_MIN;
            const bool move = unlocked && std::norm(rate_sum) > RATE_SIG2 * rate_pow
                              && std::abs(rate - om) > 2.0 * M_PI * RATE_MIN_HZ;
            if (move) {
                om = rate;
                pow_i = pow_q = 0.0;
            }
            if (move || !unlocked || n % (8 * RATE_RECORDS) == 0) {
                rate_sum = 0.0;
                rate_pow = 0.0;
            }
        }
        return v;
    }
};

} // namespace gnss

#endif // GNSS_SIGN_LOOP_HPP
