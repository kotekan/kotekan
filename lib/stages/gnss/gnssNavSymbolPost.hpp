/**
 * @file
 * @brief The payloads of a GNSS chain's POST set_nav_symbols and set_nav_mask
 *        (gnssTrackChain.hpp).
 *  - gnss::NavSymbolRow
 *  - gnss::parse_nav_symbols
 *  - gnss::parse_nav_mask
 */
#ifndef GNSS_NAV_SYMBOL_POST_HPP
#define GNSS_NAV_SYMBOL_POST_HPP

#include "gnssNavMask.hpp" // for NavMask, nav_conf_code, nav_mask_error

#include "json.hpp" // for json

#include <cmath>     // for isfinite
#include <cstdint>   // for int8_t, uint8_t, uint32_t
#include <exception> // for exception
#include <stdexcept> // for runtime_error
#include <string>    // for string
#include <utility>   // for move
#include <vector>    // for vector

namespace gnss {

/// One row of a set_nav_symbols post: one PRN's symbols from index sym0.
struct NavSymbolRow {
    int prn = 0;
    long long sym0 = 0;
    std::vector<int8_t> signs;   ///< +-1 each, on a sign keyed signal
    std::vector<uint8_t> values; ///< code shifts 0..255, on a code shift keyed signal
    std::vector<uint8_t> conf;   ///< confidence code per symbol (nav_conf_code); empty: full
    uint32_t stream_id = 0;
};

/**
 * @brief The rows of a set_nav_symbols @p request into @p rows, or why it is refused.
 *
 * The request is a JSON array of {prn, sym0, signs, stream_id, conf}: signs a string of '+' and
 * '-', or on a code shift keyed signal (@p csk) values, a list of code shifts 0..255; at most
 * @p max_n symbols. stream_id defaults to 0. conf is optional: one number per symbol, its
 * confidence in sigma (>= 0, coded by nav_conf_code); absent or null, every symbol has full
 * confidence. Any row refused refuses the whole request.
 */
inline std::string parse_nav_symbols(const nlohmann::json& request, bool csk, int max_n,
                                     std::vector<NavSymbolRow>& rows) {
    rows.clear();
    try {
        if (!request.is_array())
            throw std::runtime_error("expected an array");
        rows.reserve(request.size());
        for (const auto& r : request) {
            NavSymbolRow row;
            row.prn = r.at("prn").get<int>();
            row.sym0 = r.at("sym0").get<long long>();
            row.stream_id = r.value("stream_id", (uint32_t)0);
            size_t n = 0;
            if (csk) {
                const auto& v = r.at("values");
                if (!v.is_array() || v.size() > (size_t)max_n)
                    throw std::runtime_error("values: an array of at most a ring's symbols");
                row.values.reserve(v.size());
                for (const auto& x : v) {
                    const int s = x.get<int>();
                    if (s < 0 || s > 255)
                        throw std::runtime_error("values: code shifts 0..255");
                    row.values.push_back((uint8_t)s);
                }
                n = row.values.size();
            } else {
                const std::string s = r.at("signs").get<std::string>();
                if (s.size() > (size_t)max_n)
                    throw std::runtime_error("more signs than a ring holds");
                row.signs.reserve(s.size());
                for (char c : s) {
                    if (c != '+' && c != '-')
                        throw std::runtime_error("signs: only '+' and '-'");
                    row.signs.push_back(c == '+' ? 1 : -1);
                }
                n = row.signs.size();
            }
            if (r.contains("conf") && !r.at("conf").is_null()) {
                const auto& c = r.at("conf");
                if (!c.is_array() || c.size() != n)
                    throw std::runtime_error("conf: an array of one number per symbol");
                row.conf.reserve(n);
                for (const auto& x : c) {
                    if (!x.is_number() || !std::isfinite(x.get<double>()) || x.get<double>() < 0.0)
                        throw std::runtime_error("conf: numbers of sigma >= 0");
                    row.conf.push_back(nav_conf_code(x.get<double>()));
                }
            }
            rows.push_back(std::move(row));
        }
    } catch (const std::exception& e) {
        rows.clear();
        return std::string("bad nav symbols payload: ") + e.what();
    }
    return "";
}

/// The masking a set_nav_mask @p request sets, {"conf_min": sigma, "mask_max_frac": share},
/// into @p m, which holds the current one: a key left out keeps its value. Or why it is
/// refused (nav_mask_error), and then @p m is unchanged.
inline std::string parse_nav_mask(const nlohmann::json& request, NavMask& m) {
    NavMask want = m;
    try {
        if (!request.is_object()
            || (!request.contains("conf_min") && !request.contains("mask_max_frac")))
            throw std::runtime_error("expected {\"conf_min\": sigma, \"mask_max_frac\": share}");
        if (request.contains("conf_min")) {
            if (!request.at("conf_min").is_number())
                throw std::runtime_error("conf_min: a number");
            want.conf_min = request.at("conf_min").get<double>();
        }
        if (request.contains("mask_max_frac")) {
            if (!request.at("mask_max_frac").is_number())
                throw std::runtime_error("mask_max_frac: a number");
            want.max_frac = request.at("mask_max_frac").get<double>();
        }
    } catch (const std::exception& e) {
        return std::string("bad nav mask payload: ") + e.what();
    }
    const std::string err = nav_mask_error(want);
    if (!err.empty())
        return "bad nav mask payload: " + err;
    m = want;
    return "";
}

} // namespace gnss

#endif // GNSS_NAV_SYMBOL_POST_HPP
