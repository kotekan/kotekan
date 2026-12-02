/*****************************************
@file
@brief Small numeric helpers: medians and robust noise estimates.
*****************************************/
#ifndef MATH_UTIL_HPP
#define MATH_UTIL_HPP

#include <algorithm> // for nth_element, max_element, remove_if
#include <cmath>     // for isfinite, fabs, NAN
#include <vector>    // for vector

/// Scale from the median absolute deviation to the standard deviation of Gaussian noise.
constexpr double MAD_TO_STD = 1.4826;

/**
 * @brief Median of the finite values of `v`; NaN if there are none.
 *
 * Takes `v` by value and reorders its copy, so the caller's data is untouched.
 **/
template<typename T>
double median(std::vector<T> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](T x) { return !std::isfinite(x); }), v.end());
    if (v.empty())
        return NAN;
    const size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    const double hi = v[m];
    if (v.size() % 2)
        return hi;
    return 0.5 * (*std::max_element(v.begin(), v.begin() + m) + hi);
}

/**
 * @brief Median and noise (MAD scaled to a standard deviation) of the finite values of `v`.
 **/
template<typename T>
void median_and_noise(const std::vector<T>& v, double& med, double& noise) {
    med = median(v);
    std::vector<double> dev(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        dev[i] = std::fabs(v[i] - med);
    noise = MAD_TO_STD * median(dev);
}

#endif // MATH_UTIL_HPP
