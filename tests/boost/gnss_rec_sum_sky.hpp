#ifndef GNSS_REC_SUM_SKY_HPP
#define GNSS_REC_SUM_SKY_HPP

/// @file gnss_rec_sum_sky.hpp
/// @brief A made-up sky for test_gnss_rec_sum: satellites with known amplitudes, phases and
/// directions, the record stream frames a node would send of them, the files the sums need, and a
/// reader of the files they write that knows the layout by its byte offsets alone.

#include "gnssRecDirs.hpp"
#include "gnssRecStream.hpp"

#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace gnss_rec_sky {

using cd = std::complex<double>;

constexpr double FS = 3.2e9, LIGHT = 299792458.0;
constexpr int64_t L = 2048LL * 16384;  ///< samples of a record
constexpr int64_t W = 96 * L;          ///< of a window
constexpr int64_t FIRST = 12000 * W;   ///< where the frames begin: a multiple of 12 windows
constexpr double UTC0 = 1797634786.25; ///< of sample 0
constexpr double T_FIRST = UTC0 + FIRST / FS;

/// The dishes of pointing p5_taua_20261024, wired as of 2026-12-15; east, north, up in m.
constexpr double POS[64][3] = {
    {0.01, -0.568, -0.166},      {6.317, -0.591, -0.205},     {12.612, -0.577, -0.249},
    {18.914, -0.567, -0.303},    {0.022, 7.928, -0.131},      {6.322, 7.928, -0.179},
    {12.631, 7.928, -0.241},     {18.914, 7.932, -0.269},     {25.212, -0.572, -0.35},
    {31.512, -0.569, -0.386},    {37.812, -0.576, -0.435},    {44.11, -0.574, -0.475},
    {25.212, 7.926, -0.318},     {31.517, 7.926, -0.365},     {37.816, 7.928, -0.407},
    {44.113, 7.923, -0.455},     {0.014, 16.418, -0.101},     {6.313, 16.426, -0.143},
    {12.615, 16.428, -0.189},    {18.915, 16.434, -0.239},    {0.017, 24.932, -0.075},
    {6.312, 24.928, -0.119},     {12.614, 24.932, -0.159},    {18.914, 24.94, -0.207},
    {25.2088, 16.4263, -0.281},  {31.516, 16.43, -0.327},     {37.812, 16.424, -0.373},
    {44.11, 16.432, -0.419},     {25.216, 24.929, -0.256},    {31.515, 24.923, -0.296},
    {37.8162, 24.9277, -0.344},  {44.117, 24.921, -0.39},     {0.0158, 33.4558, -0.042},
    {6.317, 33.425, -0.08},      {12.617, 33.427, -0.132},    {18.919, 33.431, -0.176},
    {0.021, 41.945, -0.014},     {6.318, 41.923, -0.053},     {12.614, 41.929, -0.095},
    {18.908, 41.923, -0.133},    {25.2137, 33.4263, -0.214},  {31.516, 33.429, -0.264},
    {37.816, 33.433, -0.318},    {44.116, 33.423, -0.357},    {25.214, 41.933, -0.191},
    {31.509, 41.921, -0.229},    {37.817, 41.927, -0.275},    {44.113, 41.927, -0.317},
    {0.0222, 50.4439, 0.0133},   {6.322, 50.4419, -0.0328},   {12.6317, 50.4238, -0.0549},
    {18.9315, 50.4298, -0.117},  {0.0369, 58.9314, 0.0627},   {6.3327, 58.9274, 0.0046},
    {12.6345, 58.9273, -0.0355}, {18.9342, 58.9293, -0.0796}, {25.2313, 50.4318, -0.1611},
    {31.531, 50.4197, -0.1893},  {37.8328, 50.4197, -0.2414}, {44.1345, 50.4257, -0.2915},
    {25.238, 58.9333, -0.1257},  {31.5318, 58.9212, -0.1598}, {37.8415, 58.9292, -0.2239},
    {44.1353, 58.9232, -0.2581},
};

/// splitmix64, seeded by what the numbers are for, so that a frame is the same however often and
/// in whatever company it is made.
struct Rng {
    uint64_t x;
    Rng(uint64_t a, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) : x(a) {
        for (uint64_t v : {b, c, d})
            x = next() ^ v;
    }
    uint64_t next() {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform(double a = 0, double b = 1) {
        return a + (b - a) * (double)(next() >> 11) * 0x1p-53;
    }
    /// A complex number of variance 1.
    cd normal() {
        return std::polar(std::sqrt(-std::log(1 - uniform())), 2 * M_PI * uniform());
    }
};

/// A satellite 80 deg high that moves 0.012 rad/s.
struct Satellite {
    int prn = 0, catnum = 0;
    char sys = 'W';
    double az = 0.7;                   ///< at T_FIRST, as are the next two
    double phi0 = 0.37;                ///< of the signal's carrier at sample FIRST, cycles
    double t0 = -400, t1 = 400;        ///< in the table, from T_FIRST
    double offset = 0.7, rate = -60.0; ///< of its frequency, Hz and Hz/s
    cd gain{1, 0};

    void direction(double t, double* u, double* du) const {
        const double el = 80 * M_PI / 180, w = 0.012, s = std::sin(w * (t - T_FIRST)),
                     c = std::cos(w * (t - T_FIRST));
        const double a[3] = {std::cos(el) * std::sin(az), std::cos(el) * std::cos(az),
                             std::sin(el)};
        const double b[3] = {std::cos(az), -std::sin(az), 0};
        for (int k = 0; k < 3; ++k) {
            u[k] = a[k] * c + b[k] * s;
            du[k] = w * (b[k] * c - a[k] * s);
        }
    }
    /// The signal's carrier phase at sample @p n, cycles, less a whole number.
    double phase(double carrier, int64_t n) const {
        const double t = (double)(n - FIRST) / FS;
        const double whole = carrier * t; // 1e9 Hz x a few s: good to 1e-6 cycle
        return phi0 + (whole - std::floor(whole)) + offset * t + rate * t * t / 2;
    }
};

struct Chain {
    std::string name, model_key;
    std::vector<int> freq_id;
    uint64_t conj_mask = 0;
    double carrier = 0;
    std::vector<Satellite> slots;
    std::vector<cd> g; ///< the inputs' response, [128]; a satellite's gain multiplies it

    double f_hz(int c) const {
        return freq_id[(size_t)c] * FS / 16384;
    }
};

inline std::vector<cd> response(uint64_t seed) {
    std::vector<cd> g;
    Rng r(seed);
    for (int e = 0; e < 128; ++e)
        g.push_back(std::polar(1 + 0.2 * r.normal().real(), 2 * M_PI * r.uniform()));
    return g;
}

/// The frames of one half of a node.
struct Sender {
    std::string node = "cx19";
    int half = 0;
    double start_utc = 1797646000.5, utc0 = UTC0;
    std::vector<Chain> chains;
    double noise = 0;    ///< rms of A's noise
    double count = 3000; ///< the integers of an amplitude of 1
    uint64_t seed = 1;
    int64_t sky_shift = 0; ///< the sky at sample n is that of n + sky_shift
    /// PrnCtl::run of a record; by chain, slot and record since FIRST.
    std::function<int(int, int, int64_t)> run = [](int, int, int64_t) { return 3; };
    std::function<double(int, int, int64_t)> sign = [](int, int, int64_t) { return 1.0; };
    std::function<void(gnss_gpu::PrnCtl&, int, int, int64_t)> touch;

    /// Frame @p frame_no with the four records from @p rec on, counted from FIRST.
    std::vector<uint8_t> frame(uint64_t frame_no, int64_t rec) const {
        using namespace gnss_rec;
        std::vector<StreamChain> table;
        std::vector<int32_t> freq;
        std::vector<StreamRow> rows;
        std::vector<StreamCell> cells;
        std::vector<int16_t> values;
        for (int i = 0; i < (int)chains.size(); ++i) {
            const Chain& c = chains[(size_t)i];
            StreamChain t{};
            std::strncpy(t.name, c.name.c_str(), STREAM_NAME - 1);
            t.chain_id = i + 5;
            t.n_prn = (int)c.slots.size();
            t.sent = 1;
            t.n_chan = (int)c.freq_id.size();
            t.first_freq = (uint32_t)freq.size();
            t.first_row = (uint32_t)rows.size();
            t.conj_mask = c.conj_mask;
            freq.insert(freq.end(), c.freq_id.begin(), c.freq_id.end());
            for (int s = 0; s < t.n_prn; ++s)
                for (int r = 0; r < 4; ++r) {
                    const int on = run(i, s, rec + r);
                    if (on)
                        add(c, i, s, r, rec + r, on, rows, cells, values);
                }
            t.n_row = t.n_row_live = (uint32_t)rows.size() - t.first_row;
            table.push_back(t);
        }
        StreamHeader h{};
        h.n_chain = (uint32_t)table.size();
        h.n_freq = (uint32_t)freq.size();
        h.n_row = (uint32_t)rows.size();
        h.n_cell = (uint32_t)cells.size();
        h.n_input = 128;
        h.n_rec = 4;
        h.hops_per_record = 2048;
        h.fft_len = 16384;
        h.lanes = LANE_PROMPT;
        h.half = half;
        std::strncpy(h.node, node.c_str(), STREAM_NAME - 1);
        std::strncpy(h.code, "testcode", STREAM_NAME - 1);
        h.start_utc = start_utc;
        h.sample_rate = FS;
        h.utc0 = utc0;
        h.seq0 = FIRST + rec * L;
        h.frame_no = frame_no;
        // Counters that differ.
        h.n_packed = frame_no;
        h.n_off = 2 * frame_no;
        h.n_late = 3 * frame_no;
        h.n_full = 5 * frame_no;
        h.n_mismatch = 7 * frame_no;
        h.n_error = 11 * frame_no;
        h.n_row_cut = 13 * frame_no;
        h.n_cell_shifted = 17 * frame_no;
        lay_out(h);
        std::vector<uint8_t> f(h.bytes);
        std::memcpy(f.data(), &h, sizeof(h));
        const auto put = [&](size_t at, const auto& v) {
            if (!v.empty())
                std::memcpy(f.data() + at, v.data(), v.size() * sizeof(v[0]));
        };
        put(h.off_chain, table);
        put(h.off_freq, freq);
        put(h.off_row, rows);
        put(h.off_cell, cells);
        put(h.off_value, values);
        return f;
    }

private:
    void add(const Chain& c, int i, int s, int r, int64_t rec, int on,
             std::vector<gnss_rec::StreamRow>& rows, std::vector<gnss_rec::StreamCell>& cells,
             std::vector<int16_t>& values) const {
        const Satellite& sat = c.slots[(size_t)s];
        Rng rng(seed, (uint64_t)i * 100 + (uint64_t)s, (uint64_t)rec, (uint64_t)half);
        const int64_t middle = FIRST + rec * L + L / 2, sky = middle + sky_shift;
        const double t = UTC0 + (double)sky / FS;
        gnss_rec::StreamRow row{};
        row.window_start = FIRST + rec * L;
        row.chain = (uint16_t)i;
        row.slot = (uint16_t)s;
        row.rec = (uint16_t)r;
        row.first_cell = (uint32_t)cells.size();
        gnss_gpu::PrnCtl& k = row.ctl;
        k.run = (uint8_t)on;
        k.prn = (uint16_t)sat.prn;
        k.reanchored = (uint8_t)(rec % 50 == 0 ? 1 : rec % 2 ? 3 : 0);
        k.fcar_report = (float)(1000 + rec % 7);
        k.cp_seed = 1234.5 + (double)rec;
        // The replica follows to 0.1 Hz, with a carrier, a trim and a phase of its own in every
        // record.
        const double since = (double)(sky - FIRST) / FS;
        const double applied = c.carrier + sat.offset + sat.rate * since + rng.uniform(-0.1, 0.1);
        k.ctrim_hz = rng.uniform(-5, 5);
        k.fcar = applied - k.ctrim_hz;
        k.ang0 = rng.uniform(-40, 40);
        if (touch)
            touch(k, i, s, rec);
        const double replica =
            k.ang0 / (2 * M_PI) + (k.fcar + k.ctrim_hz) * ((double)(L / 2 - 16383) / FS);
        double u[3], du[3];
        sat.direction(t, u, du);
        const double turn = replica - sat.phase(c.carrier, sky);
        const double sgn = sign(i, s, rec);
        for (int ch = 0; ch < (int)c.freq_id.size(); ++ch) {
            const double energy = 2048 * rng.uniform(0.9, 1.1), scale = count / 2048;
            // Every fifth cell in units of 4.
            const int shift = (rec + ch) % 5 == 0 ? 2 : 0;
            cells.push_back({scale, energy, ch, shift});
            for (int e = 0; e < 128; ++e) {
                const double* p = POS[e % 64];
                const double path = (p[0] * u[0] + p[1] * u[1] + p[2] * u[2]) / LIGHT;
                const double x = turn - c.f_hz(ch) * path;
                cd a = sgn * sat.gain * c.g[(size_t)e]
                       * std::polar(1.0, 2 * M_PI * (x - std::nearbyint(x)));
                if (noise > 0)
                    a += noise * rng.normal();
                a *= scale * energy / (1 << shift);
                if ((c.conj_mask >> ch) & 1)
                    a = std::conj(a);
                values.push_back((int16_t)std::lrint(a.real()));
                values.push_back((int16_t)std::lrint(a.imag()));
            }
        }
        row.n_cell = (uint16_t)(cells.size() - row.first_cell);
        rows.push_back(row);
    }
};

/// A directory that goes with the object.
struct TempDir {
    std::string path;
    TempDir() {
        char name[] = "/tmp/test_gnss_rec_sum.XXXXXX";
        if (!mkdtemp(name))
            throw std::runtime_error("mkdtemp");
        path = name;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

inline void replace_file(const std::string& path, const std::string& bytes) {
    std::ofstream(path + ".tmp", std::ios::binary) << bytes;
    std::filesystem::rename(path + ".tmp", path);
}

/// The direction table of the chains' satellites, every second, with id @p id.
inline std::string direction_table(const std::vector<Chain>& chains, int64_t id) {
    std::vector<gnss::RecDirTrack> tracks;
    std::vector<gnss::RecDirPoint> points;
    for (const Chain& c : chains)
        for (const Satellite& s : c.slots) {
            const int n = (int)(s.t1 - s.t0) + 1;
            tracks.push_back({T_FIRST + s.t0,
                              1.0,
                              s.prn,
                              s.catnum,
                              (uint32_t)points.size(),
                              (uint32_t)n,
                              s.sys,
                              {0}});
            for (int k = 0; k < n; ++k) {
                gnss::RecDirPoint p;
                double du[3];
                s.direction(T_FIRST + s.t0 + k, p.u, du);
                for (int q = 0; q < 3; ++q)
                    p.rate[q] = (float)du[q];
                p.src = 4;
                points.push_back(p);
            }
        }
    gnss::RecDirHead h{};
    std::memcpy(h.magic, "GNSSDIRS", 8);
    h.version = 1;
    h.header_bytes = sizeof(h);
    h.id = id;
    h.n_track = (uint32_t)tracks.size();
    h.n_point = (uint32_t)points.size();
    std::string b((const char*)&h, sizeof(h));
    b.append((const char*)tracks.data(), tracks.size() * sizeof(tracks[0]));
    b.append((const char*)points.data(), points.size() * sizeof(points[0]));
    return b;
}

/// The model file: the phases of the chains' responses, with lengths that must not matter.
inline nlohmann::json model(const std::vector<Chain>& chains, double turn = 0) {
    nlohmann::json bands;
    for (const Chain& c : chains) {
        nlohmann::json g = nlohmann::json::array();
        for (size_t e = 0; e < c.g.size(); ++e) {
            const cd v = c.g[e] * std::polar(0.3 + (double)(e % 5), turn);
            g.push_back({v.real(), v.imag()});
        }
        bands[c.model_key] = g;
    }
    return {{"bands", bands}};
}

inline nlohmann::json positions() {
    nlohmann::json p;
    for (int d = 0; d < 64; ++d)
        p[std::to_string(d)] = {POS[d][0], POS[d][1], POS[d][2]};
    return {{"what", "for the test"}, {"positions_by_dish", p}};
}

// ---------------------------------------------------------------------------------------------
// The reader. Offsets as written down in SPEC.md section 4, not taken from the structs.

template<typename T>
T at(const uint8_t* p, size_t off) {
    T v;
    std::memcpy(&v, p + off, sizeof(v));
    return v;
}
inline std::string text_at(const uint8_t* p, size_t off, size_t n) {
    return std::string((const char*)p + off, strnlen((const char*)p + off, n));
}

struct GotSource {
    std::string node, code, chain;
    int32_t half, chain_id;
    uint32_t n_chan, n_win, flags;
    double start_utc, utc0;
    int64_t first_sample;
    std::vector<int32_t> freq_id;
};
struct GotRef {
    std::string key;
    std::vector<std::complex<float>> g;
};
struct GotRow {
    GotSource src;
    uint32_t parts;
    int64_t start, tone_sample;
    double tone_phase, tone_freq, cp_seed, u[3];
    float u_rate[3], fcar_report;
    int64_t table_id;
    uint32_t ref_id, pos_id;
    int32_t prn, catnum;
    int slot, dir_rec, n_wiped, n_unwiped, n_fresh, n_repin, dir_src, sign_state, flags;
    std::vector<uint8_t> rec;
    std::vector<double> energy, q, z_scale;
    std::vector<int64_t> n;
    std::vector<float> power;
    std::vector<std::complex<float>> d;
    std::vector<cd> z; ///< scaled

    int n_rec() const {
        return n_wiped + n_unwiped;
    }
};
struct GotHalf {
    GotSource src;
    int64_t start;
    uint64_t frame_first, frame_last, count[8];
    float lag_s;
    int n_expected, n_received;
    uint32_t flags;
};
struct Got {
    uint32_t pos_id = 0, head_bytes = 0;
    double t_open = 0;
    nlohmann::json text;
    std::vector<GotRow> rows;
    std::vector<GotHalf> halves;
    std::map<uint32_t, GotRef> refs;
    int n_block = 0;
    bool cut = false;
    std::vector<size_t> ends; ///< of the blocks
};

/// Adds what is in the @p size bytes at @p b to @p got.
inline void read_blocks(const uint8_t* b, size_t size, Got& got) {
    const auto want = [](bool ok, const char* what) {
        if (!ok)
            throw std::runtime_error(what);
    };
    if (size < 1592 || size < at<uint32_t>(b, 12)) {
        got.cut = true;
        return;
    }
    want(std::memcmp(b, "GNSSRECD", 8) == 0 && at<uint32_t>(b, 8) == 1, "magic or version");
    want(at<uint32_t>(b, 44) == 64 && at<uint32_t>(b, 48) == 96, "head");
    got.head_bytes = at<uint32_t>(b, 12);
    want(got.head_bytes == 1592 + at<uint32_t>(b, 52) && got.head_bytes % 8 == 0, "head length");
    got.t_open = at<double>(b, 16);
    got.pos_id = at<uint32_t>(b, 40);
    want(at<double>(b, 56 + 8 * (3 * 63 + 1)) == POS[63][1], "positions");
    got.text = nlohmann::json::parse(b + 1592, b + got.head_bytes);
    std::vector<GotSource> sources;
    size_t p = got.head_bytes;
    for (; p + 32 <= size; ++got.n_block) {
        const uint8_t* h = b + p;
        want(at<uint32_t>(h, 0) == 0x31425247, "block magic");
        const uint32_t type = at<uint32_t>(h, 4), bytes = at<uint32_t>(h, 8),
                       source = at<uint32_t>(h, 12), n_row = at<uint32_t>(h, 16),
                       row_bytes = at<uint32_t>(h, 20), parts = at<uint32_t>(h, 24);
        want(bytes == 32 + n_row * row_bytes && bytes % 8 == 0 && at<uint32_t>(h, 28) == 0,
             "block length");
        if (p + bytes > size)
            break;
        const uint8_t* r = h + 32;
        if (type == 1) {
            want(row_bytes == 368 && n_row == 1 && source == sources.size(), "source");
            GotSource s;
            s.node = text_at(r, 0, 16);
            s.code = text_at(r, 16, 16);
            s.chain = text_at(r, 32, 16);
            s.half = at<int32_t>(r, 48);
            s.chain_id = at<int32_t>(r, 52);
            s.n_chan = at<uint32_t>(r, 56);
            s.n_win = at<uint32_t>(r, 60);
            s.start_utc = at<double>(r, 64);
            s.utc0 = at<double>(r, 72);
            want(at<double>(r, 80) == FS && at<uint32_t>(r, 96) == 16384
                     && at<uint32_t>(r, 100) == 2048 && at<uint32_t>(r, 104) == 128,
                 "source constants");
            s.first_sample = at<int64_t>(r, 88);
            s.flags = at<uint32_t>(r, 108);
            for (uint32_t c = 0; c < s.n_chan; ++c)
                s.freq_id.push_back(at<int32_t>(r, 112 + 4 * c));
            sources.push_back(s);
        } else if (type == 2) {
            want(row_bytes == 1048 && n_row == 1 && at<uint32_t>(r, 4) == 128, "ref");
            GotRef g;
            g.key = text_at(r, 8, 16);
            for (int e = 0; e < 128; ++e)
                g.g.emplace_back(at<float>(r, 24 + 8 * e), at<float>(r, 28 + 8 * e));
            got.refs[at<uint32_t>(r, 0)] = g;
        } else if (type == 3) {
            const GotSource& s = sources.at(source);
            const size_t K = 96 * s.n_win, nc = s.n_chan;
            const bool cplx = parts & 1, phase = parts & 2;
            want(row_bytes
                     == 120 + K + 16 * nc + 8 * nc * cplx + 8 * nc * phase + 512 * nc
                            + 1024 * nc * cplx + 4 * K * nc * phase,
                 "row length");
            for (uint32_t i = 0; i < n_row; ++i, r += row_bytes) {
                GotRow g;
                g.src = s;
                g.parts = parts;
                g.start = at<int64_t>(r, 0);
                g.tone_sample = at<int64_t>(r, 8);
                g.tone_phase = at<double>(r, 16);
                g.tone_freq = at<double>(r, 24);
                g.cp_seed = at<double>(r, 32);
                for (int k = 0; k < 3; ++k) {
                    g.u[k] = at<double>(r, 40 + 8 * k);
                    g.u_rate[k] = at<float>(r, 64 + 4 * k);
                }
                g.fcar_report = at<float>(r, 76);
                g.table_id = at<int64_t>(r, 80);
                g.ref_id = at<uint32_t>(r, 88);
                g.pos_id = at<uint32_t>(r, 92);
                g.prn = at<int32_t>(r, 96);
                g.catnum = at<int32_t>(r, 100);
                g.slot = at<uint16_t>(r, 104);
                g.dir_rec = at<uint16_t>(r, 106);
                g.n_wiped = at<uint16_t>(r, 108);
                g.n_unwiped = at<uint16_t>(r, 110);
                g.n_fresh = at<uint16_t>(r, 112);
                g.n_repin = at<uint16_t>(r, 114);
                g.dir_src = at<uint8_t>(r, 116);
                g.sign_state = at<int8_t>(r, 117);
                g.flags = at<uint8_t>(r, 118);
                size_t o = 120;
                const auto take = [&](auto& to, size_t n) {
                    to.resize(n);
                    if (n > 0)
                        std::memcpy(to.data(), r + o, n * sizeof(to[0]));
                    o += n * sizeof(to[0]);
                };
                take(g.rec, K);
                take(g.energy, nc);
                take(g.n, nc);
                take(g.q, cplx ? nc : 0);
                take(g.z_scale, phase ? nc : 0);
                take(g.power, nc * 128);
                take(g.d, cplx ? nc * 128 : 0);
                std::vector<int16_t> z;
                take(z, phase ? 2 * K * nc : 0);
                for (size_t k = 0; k < z.size() / 2; ++k)
                    g.z.push_back(g.z_scale[k % nc] * cd(z[2 * k], z[2 * k + 1]));
                want(o == row_bytes, "row arrays");
                got.rows.push_back(std::move(g));
            }
        } else {
            want(type == 4 && row_bytes == 104, "half");
            for (uint32_t i = 0; i < n_row; ++i, r += row_bytes) {
                GotHalf g;
                g.src = sources.at(source);
                want(g.src.chain.empty() && g.src.n_chan == 0 && g.src.n_win == 1, "half source");
                g.start = at<int64_t>(r, 0);
                g.frame_first = at<uint64_t>(r, 8);
                g.frame_last = at<uint64_t>(r, 16);
                for (int k = 0; k < 8; ++k)
                    g.count[k] = at<uint64_t>(r, 24 + 8 * k);
                g.lag_s = at<float>(r, 88);
                g.n_expected = at<uint16_t>(r, 92);
                g.n_received = at<uint16_t>(r, 94);
                g.flags = at<uint32_t>(r, 96);
                got.halves.push_back(g);
            }
        }
        p += bytes;
        got.ends.push_back(p);
    }
    got.cut |= p != size;
}

inline std::vector<uint8_t> file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}
/// The files below @p dir that end in @p tail, by name.
inline std::vector<std::string> files(const std::string& dir, const std::string& tail = ".grd") {
    std::vector<std::string> all;
    std::error_code ec;
    for (const auto& e : std::filesystem::recursive_directory_iterator(dir, ec)) {
        const std::string p = e.path().string();
        if (e.is_regular_file() && p.size() > tail.size()
            && p.compare(p.size() - tail.size(), tail.size(), tail) == 0)
            all.push_back(p);
    }
    std::sort(all.begin(), all.end());
    return all;
}
inline Got read_all(const std::string& dir, const std::string& tail = ".grd") {
    Got g;
    for (const std::string& p : files(dir, tail)) {
        const std::vector<uint8_t> b = file_bytes(p);
        read_blocks(b.data(), b.size(), g);
    }
    return g;
}

} // namespace gnss_rec_sky

#endif // GNSS_REC_SUM_SKY_HPP
