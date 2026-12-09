#ifndef GNSS_PW_BOARD_HPP
#define GNSS_PW_BOARD_HPP

#include "gnssPwCode.hpp" // for WRing, on_axis
#include "gpsPCode.hpp"   // for Tables

#include <array>
#include <cmath>
#include <memory>
#include <mutex>
#include <stdint.h>

/**
 * @file
 * @brief The process's W dumps per GPS satellite, between the stage that receives them
 *        (GnssPwRecv) and the injectors that build the P(Y) replica (cudaGnssInject's GPS_L2PW
 *        rows), and the P code tables they share.
 */
namespace gnss {
namespace pw {

class Board {
public:
    static constexpr int MAX_PRN = 37;

    static Board& instance() {
        static Board b;
        return b;
    }

    /// X1 and X2, built at the first call (about 30 MB).
    const gps_p::Tables& tables() {
        std::call_once(_tables_once, [this] { _tables = std::make_unique<gps_p::Tables>(); });
        return *_tables;
    }

    /// Dumps @p j0 ... of @p prn (1..MAX_PRN) with the sender's axis for them.
    void push(int prn, int64_t j0, const int8_t* i, const int8_t* q, size_t n, float axis_cycles) {
        if (prn < 1 || prn > MAX_PRN)
            return;
        std::lock_guard<std::mutex> lk(_m);
        Sat& s = _sat[(size_t)prn];
        if (!s.ring)
            s.ring = std::make_unique<WRing>(size_t(1) << 20); // 2.2 s of dumps
        // A sender that starts its count again (a new week, a restart) must not leave old dumps
        // under new indices' neighbours.
        if (s.ring->newest() >= 0 && j0 + (int64_t)n < s.ring->newest() - (int64_t)(1 << 19))
            s.ring->clear();
        s.ring->push(j0, i, q, n);
        s.axis_cycles = axis_cycles;
        ++s.records;
    }

    /**
     * The levels of @p prn's dumps @p j0 ... @p j0 + n - 1 along its newest axis into @p out
     * (on_axis; 0 for a dump not held). Returns how many are held.
     */
    int levels(int prn, int64_t j0, int n, int8_t* out) {
        std::lock_guard<std::mutex> lk(_m);
        const Sat* s = prn >= 1 && prn <= MAX_PRN ? &_sat[(size_t)prn] : nullptr;
        if (s == nullptr || !s->ring) {
            std::fill(out, out + n, int8_t(0));
            return 0;
        }
        const float c = std::cos(2.0f * (float)M_PI * s->axis_cycles);
        const float sn = std::sin(2.0f * (float)M_PI * s->axis_cycles);
        int held = 0;
        for (int k = 0; k < n; ++k) {
            int8_t wi, wq;
            if (s->ring->get(j0 + k, wi, wq)) {
                out[k] = on_axis(wi, wq, c, sn);
                ++held;
            } else {
                out[k] = 0;
            }
        }
        return held;
    }

    /// @p prn's newest dump index (-1: none), records taken and axis, for a status report.
    void status(int prn, int64_t& newest, uint64_t& records, float& axis_cycles) {
        std::lock_guard<std::mutex> lk(_m);
        const Sat& s = _sat[(size_t)prn];
        newest = s.ring ? s.ring->newest() : -1;
        records = s.records;
        axis_cycles = s.axis_cycles;
    }

private:
    struct Sat {
        std::unique_ptr<WRing> ring;
        float axis_cycles = 0.0f;
        uint64_t records = 0;
    };
    std::mutex _m;
    std::array<Sat, MAX_PRN + 1> _sat;
    std::once_flag _tables_once;
    std::unique_ptr<gps_p::Tables> _tables;
};

} // namespace pw
} // namespace gnss

#endif
