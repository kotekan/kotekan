/*****************************************
@file
@brief Apparent (CIRS) position of a J2000 source and the local Earth rotation angle.

Enough astronomy to fringestop a tied-array beam: the source's CIRS right
ascension and declination at a given time (precession, the largest nutation
terms and annual aberration, about 1 arcsecond), and the local Earth rotation
angle (the CIO-based equivalent of local sidereal time), so that the hour angle
is `local_earth_rotation_angle - cirs_ra`. This is the convention of caput's
`Observer.unix_to_lsa` and ch_util's `object_coords`.
*****************************************/
#ifndef APPARENT_POSITION_HPP
#define APPARENT_POSITION_HPP

namespace apparent_position {

/// CIRS position: right ascension and declination in radians.
struct RaDec {
    double ra;
    double dec;
};

/**
 * @brief CIRS right ascension and declination of a J2000 (ICRS) position at a time.
 * @param ra_j2000_deg   J2000 right ascension in degrees.
 * @param dec_j2000_deg  J2000 declination in degrees.
 * @param unix_time      UTC as seconds since 1970-01-01.
 */
RaDec cirs_from_j2000(double ra_j2000_deg, double dec_j2000_deg, double unix_time);

/**
 * @brief Local Earth rotation angle in radians, in [0, 2 pi).
 * @param unix_time      UTC as seconds since 1970-01-01.
 * @param longitude_deg  East longitude of the site in degrees.
 * @param ut1_minus_utc  UT1 - UTC in seconds (|value| < 0.9 s; 0 is fine to ~15 arcsec).
 */
double local_earth_rotation_angle(double unix_time, double longitude_deg,
                                  double ut1_minus_utc = 0.0);

} // namespace apparent_position

#endif // APPARENT_POSITION_HPP
