#ifndef GNSS_POL_COMBINE_HPP
#define GNSS_POL_COMBINE_HPP

/// @file gnssPolCombine.hpp
/// @brief The per-PRN weights that combine the two polarisations' sub-beams.
///
/// With the shared element model a PRN's prompt is two sub-beams, B0 (the pol-0 half's weights
/// on the prompt) and B1, combined as conj(w0) B0 + conj(w1) B1. The signal reaches them as
/// s (J0, J1): one carrier through the two feeds' responses in the satellite's direction, which
/// differ between the feeds and change with direction. The maximum-ratio weights are J / |J|,
/// the principal eigenvector of R = <B B^H>, which fixes them up to a phase, and that phase is
/// the convention of the record's carrier phase (the ADR observable).
///
/// The convention here is continuity. Each update is one power step from the weights in force,
/// w <- R w / |R w|, so <w_old, w_new> is real and positive: the combined carrier turns at the
/// power-weighted mean of the two sub-beams' rates, and a sub-beam that fades takes its phase
/// out of the combine with its power. Tying the convention to one sub-beam instead (w0 real, so
/// the combined phase is B0's) fails where that sub-beam passes a null in the satellite's
/// direction: its phase swings by up to half a turn in seconds while the other sub-beam still
/// holds the signal, which is a carrier step in this band that no other band shares. The states
/// the two feeds see cover the whole Poincare sphere, so no fixed reference avoids this.
///
/// Continuity depends on the path, so two instances that started at different times disagree by
/// a constant, and a coherent sum over instances needs a convention that does not. Both are
/// kept: the weights are installed in the pol-0 convention (w0 real, as before), and gauge(),
/// the phasor between the two, goes into the record's rotation and its published phase
/// (gnss::REC_PHI0). A consumer that takes the record as exported, record after record, follows
/// the continuous carrier; one that first rotates by exp(+i*REC_PHI0) to put instances on one
/// reference gets the pol-0 convention.

#include <cmath>   // for sqrt
#include <complex> // for complex, conj, norm, abs
#include <limits>  // for numeric_limits

namespace gnss {

struct PolCombine {
    using cd = std::complex<double>;

    double r00 = 0.0;    ///< EMA of |B0|^2
    double r11 = 0.0;    ///< EMA of |B1|^2
    cd r10{0.0, 0.0};    ///< EMA of B1 conj(B0)
    double warmth = 0.0; ///< -> 1 with the EMA
    cd w0{1.0, 0.0};     ///< pol-0 weight in force
    cd w1{0.0, 0.0};     ///< pol-1 weight in force (0: pol 0 alone, until warm)

    /// True once the EMA has integrated ~3 time constants; until then the weights stay (1, 0).
    bool warm() const {
        return warmth > 0.95;
    }

    /// w0 / |w0|: the weights in force are gauge() times the pol-0 convention's (|w0|, w1
    /// conj(gauge())). 1 where pol 0 has no weight, where the pol-0 convention is undefined.
    cd gauge() const {
        const double a = std::abs(w0);
        return (a > 0.0) ? w0 / a : cd(1.0, 0.0);
    }

    /// Fold in one record's sub-beams with EMA fraction @p alpha, then take one power step.
    void update(cd b0, cd b1, double alpha) {
        r00 += alpha * (std::norm(b0) - r00);
        r11 += alpha * (std::norm(b1) - r11);
        r10 += alpha * (b1 * std::conj(b0) - r10);
        warmth += alpha * (1.0 - warmth);
        if (!warm())
            return;
        const cd n0 = r00 * w0 + std::conj(r10) * w1;
        const cd n1 = r10 * w0 + r11 * w1;
        // No power (zeroed records): the EMAs run down into denormals, which no longer carry a
        // direction. The weights stay.
        const double m2 = std::norm(n0) + std::norm(n1);
        if (!(m2 > std::numeric_limits<double>::min() / std::numeric_limits<double>::epsilon()))
            return;
        const double m = std::sqrt(m2);
        w0 = n0 / m;
        w1 = n1 / m;
    }
};

} // namespace gnss

#endif // GNSS_POL_COMBINE_HPP
