#define BOOST_TEST_MODULE "test_gnss_rec_dirs"

#include "gnssRecDirs.hpp"

#include <boost/test/included/unit_test.hpp>
#include <cstdio>
#include <limits>
#include <unistd.h>

using gnss::RecDirection;
using gnss::RecDirFile;
using gnss::RecDirHead;
using gnss::RecDirPoint;
using gnss::RecDirTable;
using gnss::RecDirTrack;

namespace {

const double T0 = 1.8e9;

/// A satellite 1100 km up that passes @p tilt rad from the zenith at T0: the fastest there is.
void pass(double t, double tilt, double* u, double* du) {
    const double r = 7.471e6, re = 6.371e6, w = std::sqrt(3.986e14 / (r * r * r));
    const auto dir = [&](double s, double* e) {
        const double p[3] = {r * std::sin(w * s), r * std::sin(tilt) * std::cos(w * s),
                             r * std::cos(tilt) * std::cos(w * s) - re};
        const double n = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        for (int c = 0; c < 3; ++c)
            e[c] = p[c] / n;
    };
    double a[3], b[3];
    dir(t - T0, u);
    dir(t - T0 - 0.05, a);
    dir(t - T0 + 0.05, b);
    for (int c = 0; c < 3; ++c)
        du[c] = (b[c] - a[c]) / 0.1;
}

struct Made {
    std::vector<RecDirTrack> tracks;
    std::vector<RecDirPoint> points;
    int64_t id = 1;

    void add(char sys, int prn, int catnum, double t0, double dt, int n, double tilt,
             uint32_t src = 1) {
        tracks.push_back({t0, dt, prn, catnum, (uint32_t)points.size(), (uint32_t)n, sys, {0}});
        for (int i = 0; i < n; ++i) {
            double du[3];
            RecDirPoint p;
            pass(t0 + i * dt, tilt, p.u, du);
            for (int c = 0; c < 3; ++c)
                p.rate[c] = (float)du[c];
            p.src = src;
            points.push_back(p);
        }
    }

    std::string bytes() const {
        const std::string text = "{}";
        RecDirHead h = {{'G', 'N', 'S', 'S', 'D', 'I', 'R', 'S'},
                        1,
                        sizeof(RecDirHead),
                        id,
                        49.0,
                        -119.0,
                        500.0,
                        (uint32_t)tracks.size(),
                        (uint32_t)points.size(),
                        (uint32_t)text.size(),
                        0};
        std::string b((const char*)&h, sizeof(h));
        b.append((const char*)tracks.data(), tracks.size() * sizeof(RecDirTrack));
        b.append((const char*)points.data(), points.size() * sizeof(RecDirPoint));
        return b + text;
    }
};

struct TempFile {
    std::string path = "/tmp/test_gnss_rec_dirs." + std::to_string(::getpid());
    ~TempFile() {
        ::unlink(path.c_str());
    }
    /// As the writer does it: a new file, then rename.
    void put(const std::string& bytes) const {
        const std::string tmp = path + ".tmp";
        std::ofstream(tmp, std::ios::binary) << bytes;
        BOOST_REQUIRE(std::rename(tmp.c_str(), path.c_str()) == 0);
    }
};

double apart(const double* a, const double* b) {
    return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

} // namespace

BOOST_AUTO_TEST_CASE(between_points) {
    TempFile f;
    Made m;
    m.add('W', 600, 67244, T0 - 100, 1.0, 201, 0.02);
    f.put(m.bytes());
    std::string why;
    const auto t = RecDirTable::read(f.path, why);
    BOOST_REQUIRE_MESSAGE(t, why);
    double worst = 0.0, worst_rate = 0.0;
    for (double s = T0 - 100; s <= T0 + 100; s += 0.0137) {
        RecDirection d;
        double u[3], du[3];
        BOOST_REQUIRE(t->at('W', 600, s, d));
        pass(s, 0.02, u, du);
        worst = std::max(worst, apart(d.u, u));
        worst_rate = std::max(worst_rate, apart(d.rate, du));
        BOOST_REQUIRE_SMALL(d.u[0] * d.u[0] + d.u[1] * d.u[1] + d.u[2] * d.u[2] - 1.0, 1e-14);
    }
    BOOST_TEST_MESSAGE("straight line over 1 s: " << worst << " rad, rate " << worst_rate);
    // 0.001 cycle at 1202 MHz over 74 m is 3.4e-6 rad; the rate turns by 4e-5 per second.
    BOOST_CHECK_LT(worst, 3.4e-6);
    BOOST_CHECK_LT(worst_rate, 1e-5);
}

BOOST_AUTO_TEST_CASE(no_direction) {
    TempFile f;
    Made m;
    m.add('G', 5, 0, T0, 10.0, 3, 0.3);
    m.add('G', 5, 0, T0 + 50, 10.0, 2, 0.3);
    f.put(m.bytes());
    std::string why;
    const auto t = RecDirTable::read(f.path, why);
    BOOST_REQUIRE(t);
    RecDirection d;
    BOOST_CHECK(t->at('G', 5, T0, d));
    BOOST_CHECK(t->at('G', 5, T0 + 20, d));      // the last point itself
    BOOST_CHECK(!t->at('G', 5, T0 + 20.001, d)); // between two stretches
    BOOST_CHECK(t->at('G', 5, T0 + 50, d));
    BOOST_CHECK(!t->at('G', 5, T0 - 0.001, d));
    BOOST_CHECK(!t->at('G', 5, T0 + 60.001, d));
    BOOST_CHECK(!t->at('G', 6, T0, d));
    BOOST_CHECK(!t->at('E', 5, T0, d));
    BOOST_CHECK(!t->at('G', 5, std::numeric_limits<double>::quiet_NaN(), d));
}

BOOST_AUTO_TEST_CASE(two_satellites_on_one_code) {
    TempFile f;
    Made m;
    m.add('W', 7, 111, T0 - 50, 1.0, 101, 0.10, 4);
    m.add('W', 7, 222, T0 - 50, 1.0, 101, 0.02, 1);
    m.add('W', 7, 333, T0 + 50, 1.0, 101, 0.10, 4);
    f.put(m.bytes());
    std::string why;
    const auto t = RecDirTable::read(f.path, why);
    BOOST_REQUIRE(t);
    RecDirection d;
    BOOST_REQUIRE(t->at('W', 7, T0, d));
    BOOST_CHECK_EQUAL(d.catnum, 222);
    BOOST_CHECK_EQUAL(d.src, 1u);
    BOOST_REQUIRE(t->at('W', 7, T0 + 100, d));
    BOOST_CHECK_EQUAL(d.catnum, 333);
    BOOST_CHECK_EQUAL(d.src, 4u);
}

BOOST_AUTO_TEST_CASE(a_bad_file_leaves_the_last_table) {
    TempFile f;
    RecDirFile file(f.path);
    BOOST_CHECK(!file.get());
    BOOST_CHECK(!file.problem().empty());

    Made m;
    m.add('E', 11, 0, T0, 10.0, 60, 0.3);
    f.put(m.bytes());
    BOOST_REQUIRE(file.get());
    BOOST_CHECK_EQUAL(file.get()->head().id, 1);
    BOOST_CHECK(file.problem().empty());

    m.id = 2;
    const std::string good = m.bytes();
    std::string short_file = good.substr(0, good.size() - 100), other = good, version = good;
    other[0] = 'X';
    version[8] = 2;
    Made beyond = m, single = m;
    beyond.tracks[0].first = 0xfffffff0u;
    single.tracks[0].n = 1;
    for (const std::string& bad : {std::string(), std::string("GNSS"), short_file, good + "x",
                                   other, version, beyond.bytes(), single.bytes()}) {
        f.put(bad);
        BOOST_REQUIRE(file.get());
        BOOST_CHECK_EQUAL(file.get()->head().id, 1);
        BOOST_CHECK(!file.problem().empty());
    }
    ::unlink(f.path.c_str());
    BOOST_REQUIRE(file.get());
    BOOST_CHECK(!file.problem().empty());

    f.put(good);
    BOOST_CHECK_EQUAL(file.get()->head().id, 2);
    BOOST_CHECK(file.problem().empty());
}

BOOST_AUTO_TEST_CASE(a_table_in_hand_stays) {
    TempFile f;
    RecDirFile file(f.path);
    Made m;
    m.add('R', 3, 0, T0, 10.0, 60, 0.3);
    f.put(m.bytes());
    const auto held = file.get();
    m.id = 2;
    f.put(m.bytes());
    BOOST_CHECK_EQUAL(file.get()->head().id, 2);
    BOOST_CHECK_EQUAL(held->head().id, 1);
}

BOOST_AUTO_TEST_CASE(system_letters) {
    const std::pair<const char*, char> want[] = {
        {"gps_l5", 'G'},  {"gal_e1c", 'E'}, {"bds_b3i", 'C'}, {"glo_l1of", 'R'}, {"qzss_l6e", 'J'},
        {"sbas_l5", 'S'}, {"gw_1202", 'W'}, {"cs_1176", 'X'}, {"other_x", 0},    {"", 0}};
    for (const auto& w : want)
        BOOST_CHECK_EQUAL((int)gnss::rec_dir_system(w.first), (int)w.second);
}
