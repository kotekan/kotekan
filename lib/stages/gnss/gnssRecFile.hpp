#ifndef GNSS_REC_FILE_HPP
#define GNSS_REC_FILE_HPP
/**
 * @file gnssRecFile.hpp
 * @brief The files of the record stream's sums (GnssRecSum): their layout and their writer.
 *  - gnss_rec::FileHead, BlockHead, SourceBlock, RefBlock, SumRow, HalfRow
 *  - gnss_rec::sum_row_bytes
 *  - gnss_rec::crc32
 *  - gnss_rec::RecFile
 *
 * A file is a FileHead, its JSON text, and then blocks, each a BlockHead and n_row rows of
 * row_bytes. A block of type
 *   BLOCK_SOURCE  says what the source number of later blocks means: one half of a node, one
 *                 epoch of it, one chain with its channels (for HalfRows: no chain),
 *   BLOCK_REF     holds the reference phasors that later rows name by ref_id,
 *   BLOCK_SUM     holds the rows of one source and start that have the same parts: a SumRow and
 *                 behind it these arrays, C order, K = 96 n_win record places:
 *                   u8  rec[K]                 REC_* bits
 *                   f64 energy[n_chan]         sum of the replica energy
 *                   i64 n[n_chan]              records with this channel
 *                   f64 q[n_chan]              PART_COMPLEX
 *                   f64 z_scale[n_chan]        PART_PHASE
 *                   f32 power[n_chan][128]     sum of |A|^2
 *                   f32 d[n_chan][128][2]      PART_COMPLEX: the steered, carrier-free sum
 *                   i16 z[K][n_chan][2]        PART_PHASE: Z = z_scale (re + i im)
 *   BLOCK_HALF    holds HalfRows.
 * gnss-broker's python/scripts/gnss/gnss_rec_read.py reads the files and says what the numbers
 * mean. Little endian; every length is a multiple of 8. A change of a struct needs a new
 * FILE_VERSION.
 *
 * No kotekan dependencies. Times are UTC, as unix seconds.
 */

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <sys/file.h>
#include <sys/statvfs.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace gnss_rec {

constexpr uint32_t FILE_VERSION = 1;
constexpr uint32_t BLOCK_MAGIC = 0x31425247u; ///< "GRB1"
constexpr int N_DISH = 64;
constexpr int N_INPUT = 2 * N_DISH; ///< X of every dish, then Y
constexpr int WINDOW_RECORDS = 96;

enum BlockType : uint32_t { BLOCK_SOURCE = 1, BLOCK_REF = 2, BLOCK_SUM = 3, BLOCK_HALF = 4 };

/// BlockHead::parts: the arrays that only some rows have.
constexpr uint32_t PART_COMPLEX = 1, PART_PHASE = 2;

/// SumRow::flags: why a row has power only. 0: it has the complex sums.
constexpr uint8_t ROW_TIME = 1;         ///< its time is doubtful, no direction was looked up
constexpr uint8_t ROW_NO_DIRECTION = 2; ///< the table has none
constexpr uint8_t ROW_NO_REFERENCE = 4; ///< no phasors g for the chain
constexpr uint8_t ROW_NO_SIGNS = 8;     ///< symbols shorter than a record were not removed

/// Bits of a row's rec[].
constexpr uint8_t REC_IN = 1, REC_WIPED = 2, REC_FRESH = 4, REC_REPIN = 8;

struct FileHead {
    char magic[8]; ///< "GNSSRECD"
    uint32_t version;
    uint32_t head_bytes; ///< offset of the first block
    double t_open;
    char code[16]; ///< the writer's git commit, cut short
    uint32_t pos_id;
    uint32_t n_dish;
    uint32_t window_records;
    uint32_t text_bytes;
    double pos[N_DISH][3]; ///< east north up, m
};

struct BlockHead {
    uint32_t magic;
    uint32_t type;
    uint32_t bytes; ///< of the block, this head included
    uint32_t source;
    uint32_t n_row;
    uint32_t row_bytes;
    uint32_t parts;
    uint32_t zero;
};

struct SourceBlock {
    static constexpr uint32_t NEEDS_SIGNS = 1, STEPPED_BACK = 2;
    char node[16];
    char code[16]; ///< the node's git commit
    char chain[16];
    int32_t half;
    int32_t chain_id;
    uint32_t n_chan;
    uint32_t n_win;
    double start_utc;
    double utc0;
    double sample_rate;
    int64_t first_sample; ///< seq0 of the epoch's first frame
    uint32_t fft_len;
    uint32_t hops_per_record;
    uint32_t n_input;
    uint32_t flags; ///< NEEDS_SIGNS, STEPPED_BACK: the epoch began with a step back
    int32_t freq_id[64];
};

struct RefBlock {
    uint32_t ref_id; ///< crc32 of g
    uint32_t n_input;
    char model_key[16];
    float g[N_INPUT][2];
};

struct SumRow {
    int64_t start;       ///< sample
    int64_t tone_sample; ///< the middle of the first record added; the tone_* are its replica's
    double tone_phase;   ///< cycles, 0..1
    double tone_freq;    ///< Hz
    double cp_seed;      ///< chips
    double u[3];         ///< east north up, at the middle of record dir_rec
    float u_rate[3];     ///< 1/s
    float fcar_report;   ///< Hz
    int64_t table_id;    ///< the direction table's, 0: no direction
    uint32_t ref_id;     ///< 0: no complex sums
    uint32_t pos_id;
    int32_t prn;
    int32_t catnum;
    uint16_t slot;
    uint16_t dir_rec;
    uint16_t n_wiped;
    uint16_t n_unwiped;
    uint16_t n_fresh;
    uint16_t n_repin;
    uint8_t dir_src; ///< gnss::RecDir::src, 0: no direction
    int8_t sign_state;
    uint8_t flags;
    uint8_t zero;
};

struct HalfRow {
    static constexpr uint32_t TIME_DOUBTFUL = 1;
    int64_t start;
    uint64_t frame_first;
    uint64_t frame_last;
    /// The counters of StreamHeader in the window's last frame, since start_utc.
    uint64_t n_packed, n_off, n_late, n_full, n_mismatch, n_error, n_row_cut, n_cell_shifted;
    float lag_s; ///< of the last frame: this host's clock minus the UTC of the frame's end
    uint16_t n_expected;
    uint16_t n_received; ///< records
    uint32_t flags;
    uint32_t zero;
};

#define GNSS_REC_AT(type, field, offset)                                                           \
    static_assert(offsetof(type, field) == (offset), #type "::" #field)
static_assert(sizeof(FileHead) == 1592 && sizeof(BlockHead) == 32 && sizeof(SourceBlock) == 368
                  && sizeof(RefBlock) == 1048 && sizeof(SumRow) == 120 && sizeof(HalfRow) == 104,
              "the file's layout");
GNSS_REC_AT(FileHead, t_open, 16);
GNSS_REC_AT(FileHead, code, 24);
GNSS_REC_AT(FileHead, pos_id, 40);
GNSS_REC_AT(FileHead, text_bytes, 52);
GNSS_REC_AT(FileHead, pos, 56);
GNSS_REC_AT(SourceBlock, half, 48);
GNSS_REC_AT(SourceBlock, start_utc, 64);
GNSS_REC_AT(SourceBlock, first_sample, 88);
GNSS_REC_AT(SourceBlock, flags, 108);
GNSS_REC_AT(SourceBlock, freq_id, 112);
GNSS_REC_AT(RefBlock, g, 24);
GNSS_REC_AT(SumRow, cp_seed, 32);
GNSS_REC_AT(SumRow, u, 40);
GNSS_REC_AT(SumRow, u_rate, 64);
GNSS_REC_AT(SumRow, table_id, 80);
GNSS_REC_AT(SumRow, prn, 96);
GNSS_REC_AT(SumRow, slot, 104);
GNSS_REC_AT(SumRow, dir_src, 116);
GNSS_REC_AT(SumRow, flags, 118);
GNSS_REC_AT(HalfRow, n_packed, 24);
GNSS_REC_AT(HalfRow, n_cell_shifted, 80);
GNSS_REC_AT(HalfRow, lag_s, 88);
GNSS_REC_AT(HalfRow, n_received, 94);
GNSS_REC_AT(HalfRow, flags, 96);
#undef GNSS_REC_AT

/// Bytes of a SumRow with its arrays: @p n_place record places, @p n_chan channels.
constexpr size_t sum_row_bytes(size_t n_place, size_t n_chan, uint32_t parts) {
    size_t n = sizeof(SumRow) + n_place
               + n_chan * (sizeof(double) + sizeof(int64_t) + N_INPUT * sizeof(float));
    if (parts & PART_COMPLEX)
        n += n_chan * (sizeof(double) + N_INPUT * 2 * sizeof(float));
    if (parts & PART_PHASE)
        n += n_chan * (sizeof(double) + n_place * 2 * sizeof(int16_t));
    return n;
}

/// The CRC-32 of zlib and Python's zlib.crc32.
inline uint32_t crc32(const void* data, size_t n) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (const uint8_t* p = (const uint8_t*)data; n > 0; --n, ++p)
        c = table[(c ^ *p) & 0xFF] ^ (c >> 8);
    return ~c;
}

/// Appends @p n zeroed bytes to @p out and returns where they start.
inline uint8_t* extend(std::vector<uint8_t>& out, size_t n) {
    const size_t at = out.size();
    out.resize(at + n);
    return out.data() + at;
}
/// Appends the head of a block of @p n_row rows; the rows follow with extend().
inline void begin_block(std::vector<uint8_t>& out, BlockType type, uint32_t source, uint32_t n_row,
                        size_t row_bytes, uint32_t parts = 0) {
    const BlockHead b = {BLOCK_MAGIC, type,  (uint32_t)(sizeof(BlockHead) + n_row * row_bytes),
                         source,      n_row, (uint32_t)row_bytes,
                         parts,       0};
    std::memcpy(extend(out, sizeof(b)), &b, sizeof(b));
}

/**
 * Writes the files <base_dir>/<YYYYMMDD>/rec_<YYYYMMDD>T<HHMMSS>Z.grd, named by the time they were
 * opened, one after the other. An open file ends in .grd.part. A new one is begun when a multiple
 * of file_s has passed, and after an error. Each call of write() puts whole blocks into the file at
 * once, so what was written survives the end of this process.
 *
 * Nothing here throws or is fatal. After a failed write, and with less than min_free_gb free, the
 * file is closed and nothing is written until the next look, a minute later. The caller gives the
 * clock, and counts the rows it could not write.
 */
class RecFile {
public:
    struct Setup {
        std::string base_dir;
        double file_s = 3600;
        double min_free_gb = 0;
        std::string code;
        uint32_t pos_id = 0;
        std::array<std::array<double, 3>, N_DISH> pos{};
        std::string text; ///< JSON
    };

    explicit RecFile(Setup setup) : _s(std::move(setup)) {
        _s.text.resize((_s.text.size() + 7) / 8 * 8, ' ');
    }
    virtual ~RecFile() {
        close();
        if (_lock >= 0)
            ::close(_lock);
    }
    RecFile(const RecFile&) = delete;
    RecFile& operator=(const RecFile&) = delete;

    /// Keeps base_dir for this object until it or its process ends. False if another one has it.
    /// A directory that cannot be used now belongs to nobody, and is no reason to stop.
    bool lock() {
        std::error_code ec;
        std::filesystem::create_directories(_s.base_dir, ec);
        _lock = ::open((_s.base_dir + "/.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        return _lock < 0 || ::flock(_lock, LOCK_EX | LOCK_NB) == 0 || errno != EWOULDBLOCK;
    }

    /// Gives every file left open by a process that died its final name; returns how many. Only
    /// after lock(): the open file of a process that lives looks the same.
    int recover() {
        namespace fs = std::filesystem;
        std::vector<fs::path> left;
        std::error_code ec;
        for (fs::recursive_directory_iterator
                 it(_s.base_dir, fs::directory_options::skip_permission_denied, ec),
             end;
             !ec && it != end; it.increment(ec))
            if (ends_with(it->path().native(), ".grd.part"))
                left.push_back(it->path());
        int n = 0;
        for (const fs::path& p : left) {
            const std::string stem = p.native().substr(0, p.native().size() - 9);
            std::string to = stem + ".grd";
            for (int k = 1; exists(to); ++k)
                to = stem + "_" + std::to_string(k) + ".grd";
            n += ::rename(p.c_str(), to.c_str()) == 0;
        }
        return n;
    }

    /// The work that hangs on the clock: ends the file when its time is over or the disk is full.
    void tick(double clock) {
        if (_fd < 0)
            return;
        const double part = std::floor(clock / _s.file_s);
        // A clock that was put back a little does not cut the file again.
        if (part > _part || part < _part - 1)
            close();
        else if (clock >= _look_at || clock < _look_at - 60)
            look_at_disk(clock);
    }

    /// Makes sure that a file is open. False if nothing can be written now.
    bool open(double clock) {
        tick(clock);
        if (_fd >= 0)
            return true;
        if (!_problem.empty() && clock < _look_at && clock >= _look_at - 60)
            return false;
        std::error_code ec;
        std::filesystem::create_directories(_s.base_dir, ec);
        if (!look_at_disk(clock))
            return false;
        const std::string why = begin(clock);
        if (!why.empty()) {
            fail(why, clock);
            return false;
        }
        _problem.clear();
        _part = std::floor(clock / _s.file_s);
        return true;
    }

    /// The number of source @p serial in the open file; its block is appended to @p out if the file
    /// has none yet.
    uint32_t source(std::vector<uint8_t>& out, uint64_t serial, const SourceBlock& s) {
        const auto it = _sources.find(serial);
        if (it != _sources.end())
            return it->second;
        const uint32_t n = (uint32_t)_sources.size();
        _sources[serial] = n;
        begin_block(out, BLOCK_SOURCE, n, 1, sizeof(s));
        std::memcpy(extend(out, sizeof(s)), &s, sizeof(s));
        return n;
    }

    /// Appends the block of @p r to @p out if the open file has none yet.
    void ref(std::vector<uint8_t>& out, const RefBlock& r) {
        if (!_refs.insert(r.ref_id).second)
            return;
        begin_block(out, BLOCK_REF, 0, 1, sizeof(r));
        std::memcpy(extend(out, sizeof(r)), &r, sizeof(r));
    }

    /// Writes whole blocks into the open file. After false the file is closed.
    bool write(const std::vector<uint8_t>& blocks, double clock) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string why = put(blocks.data(), blocks.size());
        const double took =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double minute = std::floor(clock / 60);
        if (minute != _minute) {
            _longest[1] = minute == _minute + 1 ? _longest[0] : 0;
            _longest[0] = 0;
            _minute = minute;
        }
        _longest[0] = std::max(_longest[0], took);
        if (why.empty())
            return true;
        fail(why, clock);
        return false;
    }

    /// Ends the open file, if there is one, and gives it its final name.
    void close() {
        if (_fd < 0)
            return;
        ::close(_fd);
        _fd = -1;
        ::rename((_path + ".part").c_str(), _path.c_str());
        _path.clear();
        _sources.clear();
        _refs.clear();
    }

    /// The open file's final name; empty without one.
    const std::string& path() const {
        return _path;
    }
    /// Why nothing is written; empty if nothing is wrong.
    const std::string& problem() const {
        return _problem;
    }
    uint64_t bytes() const {
        return _bytes;
    }
    /// As of the last look; below 0 before the first.
    double last_free_gb() const {
        return _free;
    }
    /// The longest write of this minute and the one before, s.
    double longest_write() const {
        return std::max(_longest[0], _longest[1]);
    }

protected:
    /// Room on the disk, GB. Virtual for the test.
    virtual double free_gb() const {
        struct statvfs s;
        return ::statvfs(_s.base_dir.c_str(), &s) == 0 ? (double)s.f_bavail * s.f_frsize / 1e9 : 0;
    }

private:
    static bool ends_with(const std::string& s, const std::string& tail) {
        return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    }
    static bool exists(const std::string& path) {
        return ::access(path.c_str(), F_OK) == 0;
    }

    void fail(const std::string& why, double clock) {
        _problem = why;
        _look_at = clock + 60;
        close();
    }

    bool look_at_disk(double clock) {
        _free = free_gb();
        _look_at = clock + 60;
        if (_free >= _s.min_free_gb)
            return true;
        fail("less than " + std::to_string((long long)_s.min_free_gb) + " GB free below "
                 + _s.base_dir,
             clock);
        return false;
    }

    /// Opens a new file and writes its head; why it could not.
    std::string begin(double clock) {
        for (time_t t = (time_t)std::floor(clock); t < clock + 600; ++t) {
            struct tm tm;
            char day[16], name[32];
            if (!gmtime_r(&t, &tm) || !std::strftime(day, sizeof(day), "%Y%m%d", &tm)
                || !std::strftime(name, sizeof(name), "%Y%m%dT%H%M%SZ", &tm))
                return "the clock is wrong";
            const std::string dir = _s.base_dir + "/" + day;
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            if (ec)
                return "cannot make " + dir + ": " + ec.message();
            _path = dir + "/rec_" + name + ".grd";
            if (exists(_path))
                continue;
            _fd = ::open((_path + ".part").c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
            if (_fd >= 0)
                break;
            if (errno != EEXIST) {
                const std::string why = "cannot open " + _path + ".part: " + std::strerror(errno);
                _path.clear();
                return why;
            }
        }
        if (_fd < 0) {
            _path.clear();
            return "no free file name";
        }
        FileHead h{};
        std::memcpy(h.magic, "GNSSRECD", 8);
        h.version = FILE_VERSION;
        h.head_bytes = (uint32_t)(sizeof(h) + _s.text.size());
        h.t_open = clock;
        std::strncpy(h.code, _s.code.c_str(), sizeof(h.code) - 1);
        h.pos_id = _s.pos_id;
        h.n_dish = N_DISH;
        h.window_records = WINDOW_RECORDS;
        h.text_bytes = (uint32_t)_s.text.size();
        for (int d = 0; d < N_DISH; ++d)
            std::copy(_s.pos[(size_t)d].begin(), _s.pos[(size_t)d].end(), h.pos[d]);
        std::string all((const char*)&h, sizeof(h));
        all += _s.text;
        const std::string why = put(all.data(), all.size());
        if (!why.empty()) {
            // There is nothing in it.
            ::unlink((_path + ".part").c_str());
            ::close(_fd);
            _fd = -1;
            _path.clear();
        }
        return why;
    }

    std::string put(const void* data, size_t n) {
        const char* p = (const char*)data;
        while (n > 0) {
            const ssize_t got = ::write(_fd, p, n);
            if (got < 0 && errno == EINTR)
                continue;
            if (got <= 0)
                return "cannot write " + _path + ".part: " + std::strerror(errno);
            p += got;
            n -= (size_t)got;
            _bytes += (uint64_t)got;
        }
        return "";
    }

    Setup _s;
    int _fd = -1, _lock = -1;
    std::string _path, _problem;
    double _part = 0;    ///< the open file's multiple of file_s
    double _look_at = 0; ///< when to look at the disk again
    double _free = -1;
    uint64_t _bytes = 0;
    std::map<uint64_t, uint32_t> _sources; ///< of the open file, as are _refs
    std::set<uint32_t> _refs;
    double _minute = 0;
    double _longest[2] = {0, 0}; ///< of _minute, and of the one before
};

} // namespace gnss_rec

#endif // GNSS_REC_FILE_HPP
