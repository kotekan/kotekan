#ifndef GNSS_REC_DIRS_HPP
#define GNSS_REC_DIRS_HPP
/**
 * @file gnssRecDirs.hpp
 * @brief Reads the table of satellite directions that steers the 10-ms record stream.
 *  - gnss::RecDirTable
 *  - gnss::RecDirFile
 *
 * gnss-broker's python/scripts/gnss/gnss_rec_dirs.py writes the table and describes the file: per
 * satellite the unit vector (east, north, up) from the dishes and its rate, on an even time grid
 * from 5 min before to 5 min after the table was made, a new file every 10 s, by rename.
 *
 * "No direction" is an ordinary answer: the satellite is not in the table, or the time is outside
 * it (the program that writes it stopped more than 5 min ago). The caller then makes no complex
 * sum. Nothing here throws.
 *
 * Header-only and independent of the framework.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace gnss {

/// The file's header; the tracks, the points and a text (JSON, for people) follow it.
struct RecDirHead {
    char magic[8];         ///< "GNSSDIRS"
    uint32_t version;      ///< 1
    uint32_t header_bytes; ///< sizeof(RecDirHead)
    int64_t id;            ///< the table's id: unix time it was made, ms
    double lat_deg, lon_deg, height_m;
    uint32_t n_track, n_point, text_bytes, zero;
};
/// One satellite over one unbroken stretch of time: point i is at t0 + i dt (unix s, UTC).
struct RecDirTrack {
    double t0, dt;
    int32_t prn;
    int32_t catnum;    ///< catalogue number of W and X satellites, which share codes; else 0
    uint32_t first, n; ///< its points
    char sys;          ///< G E C R J S W X, as the broker
    char pad[7];
};
struct RecDirPoint {
    double u[3];   ///< unit vector, east north up
    float rate[3]; ///< du/dt, 1/s
    uint32_t src;  ///< see RecDirection::src
};
static_assert(sizeof(RecDirHead) == 64 && sizeof(RecDirTrack) == 40 && sizeof(RecDirPoint) == 40,
              "the direction table's layout");

/// A direction at one instant.
struct RecDirection {
    double u[3];
    double rate[3];
    int32_t catnum;
    /// 1 the satellite's own broadcast orbit, 2 the same, marked unhealthy, 3 predicted from
    /// earlier broadcasts, 4 elements (TLE)
    uint32_t src;
};

/// The table's system letter of a chain ("gps_l5" -> 'G'), 0 if it has none.
inline char rec_dir_system(const std::string& chain) {
    static const std::pair<const char*, char> names[] = {{"gps", 'G'}, {"gal", 'E'},  {"bds", 'C'},
                                                         {"glo", 'R'}, {"qzss", 'J'}, {"sbas", 'S'},
                                                         {"gw", 'W'},  {"cs", 'X'}};
    const std::string head = chain.substr(0, chain.find('_'));
    for (const auto& n : names)
        if (head == n.first)
            return n.second;
    return 0;
}

/// One table, read whole and never changed.
class RecDirTable {
public:
    /// The table in @p path, or null with the reason in @p why.
    static std::shared_ptr<const RecDirTable> read(const std::string& path, std::string& why) {
        try {
            auto t = std::make_shared<RecDirTable>();
            why = t->load(path);
            return why.empty() ? t : nullptr;
        } catch (const std::exception& e) {
            why = e.what();
            return nullptr;
        }
    }

    const RecDirHead& head() const {
        return _head;
    }

    /// The direction of satellite @p prn of @p sys at unix time @p t; false if there is none. A
    /// straight line between two points, made unit length again. If two satellites with this
    /// code are up together, the higher one, as the broker takes it.
    bool at(char sys, int prn, double t, RecDirection& out) const {
        const auto it = _index.find({sys, prn});
        if (it == _index.end())
            return false;
        bool found = false;
        for (const uint32_t i : it->second) {
            const RecDirTrack& k = _tracks[i];
            const double x = (t - k.t0) / k.dt;
            if (!(x >= 0.0 && x <= (double)(k.n - 1)))
                continue;
            const uint32_t j = std::min((uint32_t)x, k.n - 2);
            const double f = x - j;
            const RecDirPoint* p = &_points[(size_t)k.first + j];
            RecDirection d;
            double nn = 0.0;
            for (int c = 0; c < 3; ++c) {
                d.u[c] = (1.0 - f) * p[0].u[c] + f * p[1].u[c];
                d.rate[c] = (1.0 - f) * p[0].rate[c] + f * p[1].rate[c];
                nn += d.u[c] * d.u[c];
            }
            if (!(nn > 0.0))
                continue;
            for (double& u : d.u)
                u /= std::sqrt(nn);
            d.catnum = k.catnum;
            d.src = std::max(p[0].src, p[1].src);
            if (!found || d.u[2] > out.u[2])
                out = d;
            found = true;
        }
        return found;
    }

private:
    /// Reads and checks the file; the reason if it is not a whole table.
    std::string load(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f)
            return "cannot open " + path;
        const uint64_t size = (uint64_t)f.tellg();
        f.seekg(0);
        if (size < sizeof(_head) || !f.read((char*)&_head, sizeof(_head)))
            return path + " is too short";
        if (std::memcmp(_head.magic, "GNSSDIRS", 8) != 0 || _head.version != 1
            || _head.header_bytes != sizeof(_head))
            return path + " is not a direction table of version 1";
        const uint64_t b_tracks = (uint64_t)_head.n_track * sizeof(RecDirTrack);
        const uint64_t b_points = (uint64_t)_head.n_point * sizeof(RecDirPoint);
        if (sizeof(_head) + b_tracks + b_points + _head.text_bytes != size)
            return path + " has the wrong size";
        _tracks.resize(_head.n_track);
        _points.resize(_head.n_point);
        if (!f.read((char*)_tracks.data(), b_tracks) || !f.read((char*)_points.data(), b_points))
            return path + " cannot be read";
        for (uint32_t i = 0; i < _head.n_track; ++i) {
            const RecDirTrack& k = _tracks[i];
            if (k.n < 2 || (uint64_t)k.first + k.n > _head.n_point || !(k.dt > 0.0))
                return path + " has a bad track";
            _index[{k.sys, k.prn}].push_back(i);
        }
        return "";
    }

    RecDirHead _head;
    std::vector<RecDirTrack> _tracks;
    std::vector<RecDirPoint> _points;
    std::map<std::pair<char, int>, std::vector<uint32_t>> _index;
};

/// The newest table at a path. Threads may share one.
class RecDirFile {
public:
    explicit RecDirFile(std::string path) : _path(std::move(path)) {}

    /// The newest table that could be read; null if there never was one. Each call looks whether
    /// the file was replaced (one stat) and reads it if so. A file that is gone or damaged
    /// leaves the last table in use: it runs out by itself. Take it once per window and keep it
    /// for the whole window, so that one window is steered with one table.
    std::shared_ptr<const RecDirTable> get() {
        std::lock_guard<std::mutex> lk(_mtx);
        struct stat st;
        if (::stat(_path.c_str(), &st) != 0) {
            _problem = "cannot find " + _path;
            _seen = false;
            return _table;
        }
        if (_seen && st.st_ino == _ino && st.st_mtim.tv_sec == _mtime.tv_sec
            && st.st_mtim.tv_nsec == _mtime.tv_nsec)
            return _table;
        _seen = true;
        _ino = st.st_ino;
        _mtime = st.st_mtim;
        std::string why;
        if (auto t = RecDirTable::read(_path, why))
            _table = std::move(t);
        _problem = std::move(why);
        return _table;
    }

    /// What was wrong at the last look at the file; empty if nothing.
    std::string problem() {
        std::lock_guard<std::mutex> lk(_mtx);
        return _problem;
    }

private:
    std::mutex _mtx;
    const std::string _path;
    std::shared_ptr<const RecDirTable> _table;
    std::string _problem;
    bool _seen = false;
    ino_t _ino = 0;
    struct timespec _mtime = {0, 0};
};

} // namespace gnss

#endif // GNSS_REC_DIRS_HPP
