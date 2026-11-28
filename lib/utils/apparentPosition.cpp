#include "apparentPosition.hpp"

#include <algorithm> // for max, min
#include <cmath>     // for sin, cos, atan2, asin, fmod, sqrt, M_PI

namespace apparent_position {

namespace {

constexpr double DEG = M_PI / 180.0;
constexpr double ARCSEC = DEG / 3600.0;
constexpr double JD_UNIX_EPOCH = 2440587.5;
constexpr double JD_J2000 = 2451545.0;
// TT - UTC = (TAI - UTC) + 32.184 s; TAI - UTC has been 37 s since 2017-01-01.
constexpr double TT_MINUS_UTC = 37.0 + 32.184;

struct Vec {
    double x, y, z;
};

// Frame rotations about the x and z axes (as SOFA's iauRx / iauRz applied to a vector).
Vec rot_x(double a, const Vec& v) {
    const double c = std::cos(a), s = std::sin(a);
    return {v.x, c * v.y + s * v.z, -s * v.y + c * v.z};
}
Vec rot_y(double a, const Vec& v) {
    const double c = std::cos(a), s = std::sin(a);
    return {c * v.x - s * v.z, v.y, s * v.x + c * v.z};
}
Vec rot_z(double a, const Vec& v) {
    const double c = std::cos(a), s = std::sin(a);
    return {c * v.x + s * v.y, -s * v.x + c * v.y, v.z};
}

double wrap_2pi(double a) {
    a = std::fmod(a, 2 * M_PI);
    return a < 0 ? a + 2 * M_PI : a;
}

} // namespace


RaDec cirs_from_j2000(double ra_j2000_deg, double dec_j2000_deg, double unix_time) {
    const double jd_tt = unix_time / 86400.0 + JD_UNIX_EPOCH + TT_MINUS_UTC / 86400.0;
    const double T = (jd_tt - JD_J2000) / 36525.0; // Julian centuries of TT since J2000

    const double a0 = ra_j2000_deg * DEG, d0 = dec_j2000_deg * DEG;
    Vec p{std::cos(d0) * std::cos(a0), std::cos(d0) * std::sin(a0), std::sin(d0)};

    // Annual aberration (Meeus, Astronomical Algorithms, ch. 23): add the Earth's
    // velocity / c, computed from the Sun's true longitude and the Earth's orbit.
    {
        const double L0 = (280.46646 + 36000.76983 * T) * DEG;     // Sun's mean longitude
        const double M = (357.52911 + 35999.05029 * T) * DEG;      // Sun's mean anomaly
        const double e = 0.016708634 - 0.000042037 * T;            // eccentricity
        const double perihelion = (102.93735 + 1.71946 * T) * DEG; // Earth's perihelion
        const double C =
            ((1.914602 - 0.004817 * T) * std::sin(M) + (0.019993 - 0.000101 * T) * std::sin(2 * M)
             + 0.000289 * std::sin(3 * M))
            * DEG;
        const double sun = L0 + C;              // Sun's true longitude
        const double kappa = 20.49552 * ARCSEC; // constant of aberration, v / c
        // Earth's velocity / c in ecliptic coordinates of J2000
        const double vx = kappa * (std::sin(sun) - e * std::sin(perihelion));
        const double vy = -kappa * (std::cos(sun) - e * std::cos(perihelion));
        const double eps0 = 23.4392911 * DEG;
        const Vec v{vx, vy * std::cos(eps0), vy * std::sin(eps0)};
        const double pv = p.x * v.x + p.y * v.y + p.z * v.z;
        p = {p.x + v.x - pv * p.x, p.y + v.y - pv * p.y, p.z + v.z - pv * p.z};
        const double n = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
        p = {p.x / n, p.y / n, p.z / n};
    }

    // Precession from J2000 to the mean equator and equinox of date (IAU 1976).
    const double zeta = (2306.2181 * T + 0.30188 * T * T + 0.017998 * T * T * T) * ARCSEC;
    const double z = (2306.2181 * T + 1.09468 * T * T + 0.018203 * T * T * T) * ARCSEC;
    const double theta = (2004.3109 * T - 0.42665 * T * T - 0.041833 * T * T * T) * ARCSEC;
    p = rot_z(-z, rot_y(theta, rot_z(-zeta, p)));

    // Nutation, largest terms (Meeus ch. 22; about 0.5 arcsec in longitude).
    const double omega = (125.04452 - 1934.136261 * T) * DEG;
    const double Ls = (280.4665 + 36000.7698 * T) * DEG;
    const double Lm = (218.3165 + 481267.8813 * T) * DEG;
    const double dpsi = (-17.20 * std::sin(omega) - 1.32 * std::sin(2 * Ls)
                         - 0.23 * std::sin(2 * Lm) + 0.21 * std::sin(2 * omega))
                        * ARCSEC;
    const double deps = (9.20 * std::cos(omega) + 0.57 * std::cos(2 * Ls) + 0.10 * std::cos(2 * Lm)
                         - 0.09 * std::cos(2 * omega))
                        * ARCSEC;
    const double eps_mean =
        (84381.448 - 46.8150 * T - 0.00059 * T * T + 0.001813 * T * T * T) * ARCSEC;
    p = rot_x(-(eps_mean + deps), rot_z(-dpsi, rot_x(eps_mean, p)));

    // Right ascension from the true equinox, moved to the CIO: subtract the equation
    // of the origins, GAST - ERA = (GMST - ERA) + equation of the equinoxes (IAU 2006).
    const double ra_equinox = std::atan2(p.y, p.x);
    const double gmst_minus_era =
        (0.014506 + 4612.156534 * T + 1.3915817 * T * T - 0.00000044 * T * T * T) * ARCSEC;
    const double equation_of_equinoxes = dpsi * std::cos(eps_mean + deps);
    const double ra_cio = wrap_2pi(ra_equinox - (gmst_minus_era + equation_of_equinoxes));
    const double dec = std::asin(std::max(-1.0, std::min(1.0, p.z)));
    return {ra_cio, dec};
}


double local_earth_rotation_angle(double unix_time, double longitude_deg, double ut1_minus_utc) {
    const double du = (unix_time + ut1_minus_utc) / 86400.0 + JD_UNIX_EPOCH - JD_J2000;
    // IAU 2000 Earth rotation angle (SOFA iauEra00), split to keep precision
    const double frac = std::fmod(du, 1.0);
    const double era = 2 * M_PI * (frac + 0.7790572732640 + 0.00273781191135448 * du);
    return wrap_2pi(era + longitude_deg * DEG);
}

} // namespace apparent_position
