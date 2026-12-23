#include "gnssRecSum.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

using nlohmann::json;

namespace gnss_rec {

namespace {

using cd = std::complex<double>;

constexpr double SAMPLE_RATE = 3.2e9;
constexpr uint32_t FFT_LEN = 16384, HOPS = 2048;
constexpr double C_M_S = 299792458.0;
constexpr int64_t WINDOW_SAMPLES = WINDOW_RECORDS * RECORD_SAMPLES;
/// The accepted range of this host's clock minus the UTC of a frame's end, s. A frame that waited
/// is up to minutes old; a wrong start time is wrong by hours or by 1024 weeks.
constexpr double LAG_MIN = -5, LAG_MAX = 300;
constexpr int64_t ALL = std::numeric_limits<int64_t>::max();

/// A NUL-padded field that may lack the last NUL.
std::string text_of(const char* s, size_t n) {
    return std::string(s, strnlen(s, n));
}
template<size_t N>
void put_text(char (&to)[N], const std::string& s) {
    std::memset(to, 0, N);
    std::memcpy(to, s.data(), std::min(s.size(), N - 1));
}

/// Whether the end of a frame that check_frame() accepts is missing: bufferRecv fills what was
/// not sent with zeros. Then the last cell is all zero, and so is a cell of a channel and record
/// that has values for another satellite. A channel that is dead is zero for every satellite.
/// Cells without a scale are honest zeros and say nothing: the replica of that slot was empty in
/// its first record of the frame.
bool cut_short(const uint8_t* f) {
    const auto& h = *(const StreamHeader*)f;
    const auto has_replica = [&](uint32_t k) {
        return cells(f)[k].energy > 0.0 && cells(f)[k].scale > 0.0;
    };
    const auto empty = [&](uint32_t k) {
        const int16_t* v = values(f, k);
        return std::all_of(v, v + 2 * h.n_input, [](int16_t x) { return x == 0; });
    };
    uint32_t last = h.n_cell;
    while (last > 0 && !has_replica(last - 1))
        --last;
    if (last == 0 || !empty(last - 1))
        return false;
    std::map<std::pair<int32_t, uint16_t>, bool> has_values; // of a channel and record
    for (uint32_t i = 0; i < h.n_row; ++i) {
        const StreamRow& r = rows(f)[i];
        const int32_t* freq = freq_ids(f) + chains(f)[r.chain].first_freq;
        for (uint32_t k = r.first_cell; k < r.first_cell + r.n_cell; ++k) {
            if (!has_replica(k))
                continue;
            const auto it =
                has_values.emplace(std::pair(freq[cells(f)[k].chan], r.rec), !empty(k)).first;
            if (it->second != !empty(k))
                return true;
        }
    }
    return false;
}

/// exp(2 pi i x), x in cycles.
cd turn(double x) {
    return std::polar(1.0, 2.0 * M_PI * (x - std::nearbyint(x)));
}

/// One cell into the sums of its row and channel. @p a: [N_INPUT][re, im]; @p pr, @p pi: the
/// dishes' phasors; @p g: the reference. Adds to the sums of v conj(R) and returns R.
cd add_steered(const double* __restrict__ a, const double* __restrict__ pr,
               const double* __restrict__ pi, const Reference& g, double* __restrict__ t_re,
               double* __restrict__ t_im) {
    alignas(64) double re[N_INPUT], im[N_INPUT];
    for (int p = 0; p < N_INPUT; p += N_DISH)
        for (int d = 0; d < N_DISH; ++d) {
            const double x = a[2 * (p + d)], y = a[2 * (p + d) + 1];
            re[p + d] = x * pr[d] - y * pi[d];
            im[p + d] = x * pi[d] + y * pr[d];
        }
    // Eight sums side by side, for the vectoriser.
    const double *gr = g.re.data(), *gi = g.im.data();
    double s_re[8] = {}, s_im[8] = {};
    for (int d = 0; d < N_DISH; d += 8)
        for (int k = 0; k < 8; ++k) {
            s_re[k] += gr[d + k] * re[d + k] + gi[d + k] * im[d + k];
            s_im[k] += gr[d + k] * im[d + k] - gi[d + k] * re[d + k];
        }
    double r = 0, i = 0;
    for (int k = 0; k < 8; ++k) {
        r += s_re[k];
        i += s_im[k];
    }
    for (int e = 0; e < N_INPUT; ++e) {
        t_re[e] += re[e] * r + im[e] * i;
        t_im[e] += im[e] * r - re[e] * i;
    }
    return {r, i};
}

void add_power(const double* __restrict__ a, double* __restrict__ power) {
    for (int e = 0; e < N_INPUT; ++e)
        power[e] += a[2 * e] * a[2 * e] + a[2 * e + 1] * a[2 * e + 1];
}

} // namespace

const std::array<const char*, N_KIND> KIND_NAMES = {"complex",      "doubtful", "no_direction",
                                                    "no_reference", "no_signs", "skipped"};

// -------------------------------------------------------------------------------------------------
// The config

SumConfig SumConfig::read(const json& j) {
    SumConfig c;
    const auto wrong = [](const std::string& what) { throw std::invalid_argument(what); };
    try {
        c.base_dir = j.at("base_dir").get<std::string>();
        c.dirs_file = j.at("dirs_file").get<std::string>();
        c.model_file = j.at("model_file").get<std::string>();
        c.positions_file = j.at("positions_file").get<std::string>();
        c.left_out_inputs = j.value("left_out_inputs", c.left_out_inputs);
        c.close_after_s = j.value("close_after_s", c.close_after_s);
        c.file_s = j.value("file_s", c.file_s);
        c.min_free_gb = j.value("min_free_gb", c.min_free_gb);
        c.check_clock = j.value("check_clock", c.check_clock);
        for (const auto& [name, b] : j.at("chains").items()) {
            SumChain s;
            for (const auto& [key, value] : b.items()) {
                if (key == "on")
                    value.get_to(s.on);
                else if (key == "model_key")
                    value.get_to(s.model_key);
                else if (key == "needs_signs")
                    value.get_to(s.needs_signs);
                else if (key == "n_win")
                    value.get_to(s.n_win);
                else if (key == "phase")
                    value.get_to(s.phase);
                else
                    wrong("chains/" + name + ": unknown key " + key);
            }
            if (name.empty() || name.size() >= STREAM_NAME || s.model_key.empty()
                || s.model_key.size() >= sizeof(RefBlock::model_key))
                wrong("chains/" + name + ": the name and model_key must have 1 to 15 letters");
            if (s.n_win < 1 || s.n_win > 600)
                wrong("chains/" + name + ": n_win must be 1 to 600");
            c.chains[name] = s;
        }
    } catch (const json::exception& e) {
        wrong(e.what());
    }
    if (c.base_dir.empty() || c.chains.empty())
        wrong("base_dir and chains must not be empty");
    for (int e : c.left_out_inputs)
        if (e < 0 || e >= N_INPUT)
            wrong("left_out_inputs: no input " + std::to_string(e));
    if (!(c.close_after_s > 0) || !(c.file_s >= 1) || !(c.min_free_gb >= 0))
        wrong("close_after_s must be > 0, file_s at least 1 and min_free_gb >= 0");
    return c;
}

json SumConfig::to_json() const {
    json list;
    for (const auto& [name, s] : chains)
        list[name] = {{"on", s.on},
                      {"model_key", s.model_key},
                      {"needs_signs", s.needs_signs},
                      {"n_win", s.n_win},
                      {"phase", s.phase}};
    return {{"base_dir", base_dir},
            {"dirs_file", dirs_file},
            {"model_file", model_file},
            {"positions_file", positions_file},
            {"chains", list},
            {"left_out_inputs", left_out_inputs},
            {"close_after_s", close_after_s},
            {"file_s", file_s},
            {"min_free_gb", min_free_gb},
            {"check_clock", check_clock}};
}

// -------------------------------------------------------------------------------------------------
// The reference phasors

void ModelFile::look() {
    struct stat st;
    if (::stat(_path.c_str(), &st) != 0) {
        _problem = "cannot find " + _path;
        _seen = false;
        return;
    }
    if (_seen && st.st_ino == _stat.st_ino && st.st_size == _stat.st_size
        && st.st_mtim.tv_sec == _stat.st_mtim.tv_sec && st.st_mtim.tv_nsec == _stat.st_mtim.tv_nsec)
        return;
    _seen = true;
    _stat = st;
    try {
        std::ifstream f(_path);
        json bands = json::parse(f).at("bands");
        if (!bands.is_object())
            throw std::runtime_error("bands is not a table");
        _bands = std::move(bands);
        _made.clear();
        _problem.clear();
    } catch (const std::exception& e) {
        _problem = _path + " is damaged: " + e.what();
    }
}

std::shared_ptr<const Reference> ModelFile::get(const std::string& key, std::string& why) {
    look();
    if (_bands.is_null()) {
        why = _problem;
        return nullptr;
    }
    auto it = _made.find(key);
    if (it == _made.end()) {
        std::string bad;
        auto r = make(key, bad);
        it = _made.emplace(key, std::make_pair(std::move(r), std::move(bad))).first;
    }
    why = it->second.second;
    return it->second.first;
}

std::shared_ptr<const Reference> ModelFile::make(const std::string& key, std::string& why) const {
    const auto b = _bands.find(key);
    if (b == _bands.end()) {
        why = "no key " + key + " in " + _path;
        return nullptr;
    }
    auto r = std::make_shared<Reference>();
    try {
        const auto g = b->get<std::vector<std::vector<double>>>();
        if (g.size() != N_INPUT)
            throw std::runtime_error("not 128 pairs");
        for (size_t e = 0; e < g.size(); ++e) {
            if (g[e].size() != 2 || !std::isfinite(g[e][0]) || !std::isfinite(g[e][1]))
                throw std::runtime_error("not 128 finite pairs");
            const double a = std::hypot(g[e][0], g[e][1]);
            if (a < 1e-30
                || std::find(_left_out.begin(), _left_out.end(), (int)e) != _left_out.end())
                continue;
            r->block.g[e][0] = (float)(g[e][0] / a);
            r->block.g[e][1] = (float)(g[e][1] / a);
        }
    } catch (const std::exception& e) {
        why = "key " + key + " in " + _path + ": " + e.what();
        return nullptr;
    }
    r->block.ref_id = crc32(r->block.g, sizeof(r->block.g));
    r->block.n_input = N_INPUT;
    put_text(r->block.model_key, key);
    bool any = false;
    for (int d = 0; d < N_DISH; ++d) {
        r->re[(size_t)d] = r->block.g[d][0];
        r->im[(size_t)d] = r->block.g[d][1];
        any |= r->re[(size_t)d] != 0 || r->im[(size_t)d] != 0;
    }
    if (!any) {
        why = "key " + key + " in " + _path + ": no X input is left";
        return nullptr;
    }
    return r;
}

// -------------------------------------------------------------------------------------------------
// What is open

/// The sums of one satellite's records that are treated alike.
struct RecSum::Row {
    SumRow head{};
    bool wiped = false;
    std::vector<uint8_t> rec;   ///< [K]
    std::vector<double> energy; ///< [n_chan], as are n and s
    std::vector<int64_t> n;
    std::vector<double> s;               ///< sum of |R|^2
    std::vector<double> power;           ///< [n_chan][N_INPUT], as are t_re and t_im
    std::vector<double> t_re, t_im;      ///< sum of v conj(R)
    std::vector<std::complex<double>> z; ///< [K][n_chan]
};

struct RecSum::Group {
    int64_t start = 0;
    std::shared_ptr<const gnss::RecDirTable> table;
    std::shared_ptr<const Reference> ref;
    std::vector<std::unique_ptr<Row>> rows;
    Row* last = nullptr; ///< the row of the record before
};

/// A chain in one epoch of a half.
struct RecSum::ChainState {
    const SumChain* how = nullptr;
    SumCounters::Chain* count = nullptr;
    char sys = 0; ///< in the direction table
    uint64_t serial = 0;
    SourceBlock source{};
    std::vector<Group> groups; ///< few: a new one opens as the one before ends

    int places() const {
        return WINDOW_RECORDS * how->n_win;
    }
};

struct RecSum::Half {
    std::string name;      ///< for the log
    StreamHeader head{};   ///< of the last frame
    double heard = 0;      ///< when it came, on this host's clock
    bool doubtful = false; ///< the sample count went back and utc0 has not changed since
    uint64_t serial = 0;
    SourceBlock source{}; ///< of the HalfRows
    std::map<std::string, ChainState> chains;
    std::map<int64_t, HalfRow> windows; ///< by start

    bool open() const {
        for (const auto& [name, cs] : chains)
            if (!cs.groups.empty())
                return true;
        return !windows.empty();
    }
};

// -------------------------------------------------------------------------------------------------

RecSum::RecSum(const SumConfig& config, const std::string& code, SumLog log,
               std::function<std::unique_ptr<RecFile>(RecFile::Setup)> file) :
    _config(config), _log(std::move(log)), _dirs(config.dirs_file),
    _model(config.model_file, config.left_out_inputs) {
    RecFile::Setup s;
    json positions;
    try {
        std::ifstream f(config.positions_file);
        positions = json::parse(f);
        for (int d = 0; d < N_DISH; ++d) {
            const auto p = positions.at("positions_by_dish")
                               .at(std::to_string(d))
                               .get<std::array<double, 3>>();
            for (size_t c = 0; c < 3; ++c) {
                if (!std::isfinite(p[c]))
                    throw std::runtime_error("dish " + std::to_string(d) + " is not finite");
                s.pos[(size_t)d][c] = p[c];
                _pos[(size_t)d][c] = p[c] / C_M_S;
            }
        }
    } catch (const std::exception& e) {
        throw std::invalid_argument("no 64 dish positions in " + config.positions_file + ": "
                                    + e.what());
    }
    positions.erase("positions_by_dish");
    static_assert(sizeof(s.pos) == N_DISH * 3 * sizeof(double), "no gaps");
    s.pos_id = _pos_id = crc32(s.pos.data(), sizeof(s.pos));
    s.base_dir = config.base_dir;
    s.file_s = config.file_s;
    s.min_free_gb = config.min_free_gb;
    s.code = code;
    s.text = json{{"config", config.to_json()}, {"positions", positions}}.dump();
    _file = file ? file(std::move(s)) : std::make_unique<RecFile>(std::move(s));
    if (!_file->lock())
        throw std::invalid_argument("another process writes its files below " + config.base_dir);
    const int left = _file->recover();
    if (left > 0)
        _log(true, std::to_string(left) + " files were left open by a process that died");
    for (const auto& [name, c] : _config.chains)
        if (c.on)
            _count.chains[name];
}

RecSum::~RecSum() {}

void RecSum::note(const std::string& about, const std::string& why) {
    std::string& last = _notes[about];
    if (why == last)
        return;
    if (why.empty())
        _log(false, about + ": good again");
    else
        _log(true, about + ": " + why);
    last = why;
}

const char* RecSum::foreign(const uint8_t* f) const {
    const auto& h = *(const StreamHeader*)f;
    if (h.n_input != N_INPUT)
        return "not 128 inputs";
    if (h.fft_len != FFT_LEN || h.hops_per_record != HOPS || h.sample_rate != SAMPLE_RATE)
        return "records of another length";
    if (h.n_rec == 0 || h.n_rec > gnss_gpu::MAX_REC || !(h.lanes & LANE_PROMPT))
        return "no records or no prompts";
    if (!std::isfinite(h.start_utc) || !std::isfinite(h.utc0) || h.seq0 < 0 || h.seq0 > ALL / 2)
        return "a time out of range";
    const std::string node = text_of(h.node, sizeof(h.node));
    if (node.empty()
        || !std::all_of(node.begin(), node.end(), [](char c) { return c > ' ' && c <= '~'; }))
        return "no node name";
    std::set<std::string> names;
    for (uint32_t i = 0; i < h.n_chain; ++i)
        if (!names.insert(text_of(chains(f)[i].name, STREAM_NAME)).second)
            return "two chains of one name";
    for (uint32_t i = 0; i < h.n_row; ++i)
        if (rows(f)[i].window_start != h.seq0 + rows(f)[i].rec * RECORD_SAMPLES)
            return "a record that is not at its place";
    return nullptr;
}

void RecSum::refuse(const uint8_t* f, size_t room, const std::string& why) {
    ++_count.refused;
    std::string who = "a frame";
    if (check_frame(f, room) == nullptr) {
        const auto& h = *(const StreamHeader*)f;
        who = "a frame of " + text_of(h.node, sizeof(h.node)) + "/" + std::to_string(h.half);
        for (char& c : who)
            if (c < ' ' || c > '~')
                c = '?';
    }
    if (_notes.size() < 1000 && _notes.emplace("refused " + who, why).second)
        _log(true, who + " was refused: " + why + ". Further ones are only counted");
}

void RecSum::frame(const uint8_t* f, size_t room, double clock) {
    if (!(std::abs(clock - _ticked) < 1.0))
        tick(clock);
    const char* why = check_frame(f, room);
    if (!why)
        why = foreign(f);
    if (!why && cut_short(f))
        why = "its end is missing";
    if (why) {
        refuse(f, room, why);
        return;
    }
    try {
        add_frame(f, clock);
    } catch (const std::exception& e) {
        refuse(f, room, e.what());
    }
}

void RecSum::add_frame(const uint8_t* f, double clock) {
    const auto& head = *(const StreamHeader*)f;
    std::unique_ptr<Half>& at = _halves[{text_of(head.node, sizeof(head.node)), head.half}];
    const bool first = !at;
    if (first) {
        at = std::make_unique<Half>();
        at->name = text_of(head.node, sizeof(head.node)) + "/" + std::to_string(head.half);
    }
    Half& h = *at;
    if (!first && head.start_utc == h.head.start_utc && head.frame_no <= h.head.frame_no) {
        ++_count.repeated;
        return;
    }

    std::string why;
    bool stepped = false, doubtful = h.doubtful;
    if (!first) {
        if (head.start_utc != h.head.start_utc || head.utc0 != h.head.utc0) {
            why = head.start_utc != h.head.start_utc ? "the sender started again"
                                                     : "another UTC of sample 0";
            doubtful = false;
        } else if (head.seq0 <= h.head.seq0) {
            why = "the sample count went back; the time is doubtful until the sender starts again";
            stepped = doubtful = true;
        } else
            for (uint32_t i = 0; i < head.n_chain && why.empty(); ++i) {
                const StreamChain& c = chains(f)[i];
                const auto cs = h.chains.find(text_of(c.name, sizeof(c.name)));
                if (cs == h.chains.end())
                    continue;
                const SourceBlock& s = cs->second.source;
                if ((uint32_t)c.n_chan != s.n_chan
                    || std::memcmp(freq_ids(f) + c.first_freq, s.freq_id,
                                   s.n_chan * sizeof(int32_t))
                           != 0)
                    why = "the channels of " + cs->first + " changed";
            }
    }
    if (!why.empty()) {
        close_until(h, ALL, clock);
        ++_count.epochs;
        _log(true, h.name + ": new epoch: " + why);
    }
    if (first || !why.empty())
        begin_epoch(h, head, stepped, doubtful);
    close_until(h, head.seq0, clock);

    const double end = head.utc0 + (double)(head.seq0 + head.n_rec * RECORD_SAMPLES) / SAMPLE_RATE;
    const double lag = clock - end;
    const bool off =
        !(head.utc0 > 0) || (_config.check_clock && !(lag >= LAG_MIN && lag <= LAG_MAX));
    note("the time of " + h.name,
         off ? "doubtful: its frames end more than 5 s after or 300 s before this host's clock"
             : "");
    _doubtful = h.doubtful || off;
    h.head = head;
    h.heard = clock;
    add_half_row(h, head, clock, _doubtful);

    _by_index.clear();
    for (uint32_t i = 0; i < head.n_chain; ++i)
        _by_index.push_back(chain_state(h, f, chains(f)[i]));
    for (uint32_t i = 0; i < head.n_row; ++i) {
        const StreamRow& row = rows(f)[i];
        if (_by_index[row.chain] && (row.ctl.run & gnss_gpu::RUN))
            add_record(h, *_by_index[row.chain], f, row);
    }
    ++_count.used;
}

void RecSum::begin_epoch(Half& h, const StreamHeader& head, bool stepped, bool doubtful) {
    h.chains.clear();
    h.doubtful = doubtful;
    h.serial = _serial++;
    SourceBlock& s = h.source;
    s = SourceBlock{};
    put_text(s.node, text_of(head.node, sizeof(head.node)));
    put_text(s.code, text_of(head.code, sizeof(head.code)));
    s.half = head.half;
    s.n_win = 1;
    s.start_utc = head.start_utc;
    s.utc0 = head.utc0;
    s.sample_rate = head.sample_rate;
    s.first_sample = head.seq0;
    s.fft_len = head.fft_len;
    s.hops_per_record = head.hops_per_record;
    s.n_input = head.n_input;
    s.flags = stepped ? SourceBlock::STEPPED_BACK : 0;
}

/// The state of a chain that is on, made at its first frame of the epoch; else null.
RecSum::ChainState* RecSum::chain_state(Half& h, const uint8_t* f, const StreamChain& c) {
    const std::string name = text_of(c.name, sizeof(c.name));
    const auto it = h.chains.find(name);
    if (it != h.chains.end())
        return &it->second;
    const auto how = _config.chains.find(name);
    if (how == _config.chains.end() || !how->second.on)
        return nullptr;
    ChainState& cs = h.chains[name];
    cs.how = &how->second;
    cs.count = &_count.chains[name];
    cs.sys = gnss::rec_dir_system(name);
    cs.serial = _serial++;
    cs.source = h.source;
    put_text(cs.source.chain, name);
    cs.source.chain_id = c.chain_id;
    cs.source.n_chan = (uint32_t)c.n_chan;
    cs.source.n_win = (uint32_t)cs.how->n_win;
    if (cs.how->needs_signs)
        cs.source.flags |= SourceBlock::NEEDS_SIGNS;
    std::copy_n(freq_ids(f) + c.first_freq, c.n_chan, cs.source.freq_id);
    return &cs;
}

void RecSum::add_half_row(Half& h, const StreamHeader& head, double clock, bool doubtful) {
    const double end = head.utc0 + (double)(head.seq0 + head.n_rec * RECORD_SAMPLES) / SAMPLE_RATE;
    for (uint32_t r = 0; r < head.n_rec; ++r) {
        const int64_t start = (head.seq0 + r * RECORD_SAMPLES) / WINDOW_SAMPLES * WINDOW_SAMPLES;
        HalfRow& w = h.windows[start];
        if (w.n_expected == 0) {
            w.start = start;
            w.n_expected = WINDOW_RECORDS;
            w.frame_first = head.frame_no;
        }
        w.frame_last = head.frame_no;
        w.n_packed = head.n_packed;
        w.n_off = head.n_off;
        w.n_late = head.n_late;
        w.n_full = head.n_full;
        w.n_mismatch = head.n_mismatch;
        w.n_error = head.n_error;
        w.n_row_cut = head.n_row_cut;
        w.n_cell_shifted = head.n_cell_shifted;
        w.lag_s = (float)(clock - end);
        ++w.n_received;
        if (doubtful)
            w.flags |= HalfRow::TIME_DOUBTFUL;
    }
}

/// The open group of @p cs that begins at @p start; a new one takes the direction table and the
/// reference of now and keeps them.
RecSum::Group& RecSum::group(ChainState& cs, int64_t start) {
    for (Group& g : cs.groups)
        if (g.start == start)
            return g;
    Group g;
    g.start = start;
    g.table = _dirs.get();
    std::string why;
    g.ref = _model.get(cs.how->model_key, why);
    cs.groups.push_back(std::move(g));
    return cs.groups.back();
}

void RecSum::add_record(const Half& h, ChainState& cs, const uint8_t* f, const StreamRow& row) {
    const gnss_gpu::PrnCtl& c = row.ctl;
    if (!std::isfinite(c.ang0) || !std::isfinite(c.fcar + c.ctrim_hz)) {
        ++cs.count->records[KIND_SKIPPED];
        return;
    }
    const int n_place = cs.places();
    const size_t n_chan = cs.source.n_chan;
    const int64_t span = n_place * RECORD_SAMPLES;
    const int64_t start = row.window_start / span * span;
    const int place = (int)((row.window_start - start) / RECORD_SAMPLES);
    const int64_t middle = row.window_start + RECORD_SAMPLES / 2;
    const bool wiped = c.run & gnss_gpu::RUN_SIGNS;
    Group& g = group(cs, start);

    uint8_t flags = 0;
    gnss::RecDirection dir{};
    if (_doubtful)
        flags |= ROW_TIME;
    else if (!g.table
             || !g.table->at(cs.sys, c.prn, h.head.utc0 + (double)middle / SAMPLE_RATE, dir)) {
        flags |= ROW_NO_DIRECTION;
        dir = gnss::RecDirection{};
    }
    if (!g.ref)
        flags |= ROW_NO_REFERENCE;
    if (cs.how->needs_signs && !wiped)
        flags |= ROW_NO_SIGNS;
    const bool steer = flags == 0, phase = steer && cs.how->phase;

    const auto same = [&](const Row& r) {
        return r.head.prn == c.prn && r.head.catnum == dir.catnum && r.wiped == wiped
               && r.head.flags == flags;
    };
    if (!g.last || !same(*g.last)) {
        const auto it = std::find_if(g.rows.begin(), g.rows.end(),
                                     [&](const std::unique_ptr<Row>& r) { return same(*r); });
        if (it != g.rows.end())
            g.last = it->get();
        else {
            auto r = std::make_unique<Row>();
            r->wiped = wiped;
            r->rec.resize((size_t)n_place);
            r->energy.resize(n_chan);
            r->n.resize(n_chan);
            r->power.resize(n_chan * N_INPUT);
            if (steer) {
                r->s.resize(n_chan);
                r->t_re.resize(n_chan * N_INPUT);
                r->t_im.resize(n_chan * N_INPUT);
            }
            if (phase)
                r->z.resize((size_t)n_place * n_chan);
            // The replica's carrier at the first record, as a tone.
            const double freq = c.fcar + c.ctrim_hz;
            SumRow& s = r->head;
            s.start = start;
            s.tone_sample = middle;
            s.tone_freq = freq;
            s.cp_seed = c.cp_seed;
            s.fcar_report = c.fcar_report;
            s.prn = c.prn;
            s.catnum = dir.catnum;
            s.slot = row.slot;
            s.flags = flags;
            s.pos_id = _pos_id;
            if (dir.src != 0)
                s.table_id = g.table->head().id;
            if (steer)
                s.ref_id = g.ref->block.ref_id;
            g.rows.push_back(std::move(r));
            g.last = g.rows.back().get();
        }
    }
    Row& r = *g.last;
    SumRow& s = r.head;
    if (r.rec[(size_t)place]) {
        ++cs.count->records[KIND_SKIPPED];
        return;
    }
    ++cs.count->records[steer                      ? KIND_COMPLEX
                        : flags & ROW_TIME         ? KIND_DOUBTFUL
                        : flags & ROW_NO_DIRECTION ? KIND_NO_DIRECTION
                        : flags & ROW_NO_REFERENCE ? KIND_NO_REFERENCE
                                                   : KIND_NO_SIGNS];

    // The replica's carrier phase at the middle, cycles. ang0 is its phase at the record's hop 0
    // plus fft_len - 1 samples (gnssRecStream.hpp).
    const double replica =
        c.ang0 / (2.0 * M_PI)
        + (c.fcar + c.ctrim_hz) * ((double)(RECORD_SAMPLES / 2 - (FFT_LEN - 1)) / SAMPLE_RATE);
    if (s.n_wiped + s.n_unwiped == 0) {
        s.tone_phase = replica - std::floor(replica);
        if (s.tone_phase >= 1.0)
            s.tone_phase = 0.0;
    }
    r.rec[(size_t)place] =
        (uint8_t)(REC_IN | (wiped ? REC_WIPED : 0) | (c.reanchored == 1 ? REC_FRESH : 0)
                  | (c.reanchored == 3 ? REC_REPIN : 0));
    s.n_fresh += c.reanchored == 1;
    s.n_repin += c.reanchored == 3;
    // The row keeps the direction of its record nearest to its middle.
    const auto from_middle = [&](int k) { return std::abs(2 * k + 1 - n_place); };
    if (dir.src != 0
        && (s.dir_src == 0
            || std::make_pair(from_middle(place), place)
                   < std::make_pair(from_middle(s.dir_rec), (int)s.dir_rec))) {
        s.dir_rec = (uint16_t)place;
        s.dir_src = (uint8_t)dir.src;
        for (int k = 0; k < 3; ++k) {
            s.u[k] = dir.u[k];
            s.u_rate[k] = (float)dir.rate[k];
        }
    }
    ++(wiped ? s.n_wiped : s.n_unwiped);

    double tau[N_DISH];
    cd z_turn;
    if (steer) {
        for (int d = 0; d < N_DISH; ++d) {
            const std::array<double, 3>& p = _pos[(size_t)d];
            tau[d] = p[0] * dir.u[0] + p[1] * dir.u[1] + p[2] * dir.u[2];
        }
        _phasors.start(tau, N_DISH);
        const double tone =
            s.tone_phase + s.tone_freq * ((double)(middle - s.tone_sample) / SAMPLE_RATE);
        z_turn = turn(replica - tone);
    }
    const StreamChain& chain = chains(f)[row.chain];
    alignas(64) double a[2 * N_INPUT];
    for (uint32_t k = row.first_cell; k < row.first_cell + row.n_cell; ++k) {
        const StreamCell& cell = cells(f)[k];
        if (!cell_values(chain, cell, values(f, k), N_INPUT, a))
            continue;
        const size_t ch = (size_t)cell.chan;
        add_power(a, &r.power[ch * N_INPUT]);
        r.energy[ch] += cell.energy;
        r.n[ch] += 1;
        if (!steer)
            continue;
        _phasors.at(cs.source.freq_id[ch]);
        const cd sum = add_steered(a, _phasors.re(), _phasors.im(), *g.ref, &r.t_re[ch * N_INPUT],
                                   &r.t_im[ch * N_INPUT]);
        r.s[ch] += std::norm(sum);
        if (phase)
            r.z[(size_t)place * n_chan + ch] = std::conj(sum) * z_turn;
    }
}

void RecSum::close_until(Half& h, int64_t seq, double clock) {
    for (auto& [name, cs] : h.chains) {
        const int64_t span = cs.places() * RECORD_SAMPLES;
        for (Group& g : cs.groups)
            if (g.start + span <= seq)
                write_group(cs, g, clock);
        cs.groups.erase(std::remove_if(cs.groups.begin(), cs.groups.end(),
                                       [&](const Group& g) { return g.start + span <= seq; }),
                        cs.groups.end());
    }
    while (!h.windows.empty() && h.windows.begin()->first + WINDOW_SAMPLES <= seq) {
        const HalfRow w = h.windows.begin()->second;
        h.windows.erase(h.windows.begin());
        bool written = false;
        if (_file->open(clock)) {
            _out.clear();
            begin_block(_out, BLOCK_HALF, _file->source(_out, h.serial, h.source), 1, sizeof(w));
            std::memcpy(extend(_out, sizeof(w)), &w, sizeof(w));
            written = _file->write(_out, clock);
        }
        _count.rows_lost += !written;
    }
    note("the files", _file->problem());
}

void RecSum::write_group(const ChainState& cs, Group& g, double clock) {
    if (!_file->open(clock)) {
        _count.rows_lost += g.rows.size();
        return;
    }
    const auto key = [](const Row& r) {
        return std::make_tuple(r.head.prn, r.head.catnum, r.head.n_wiped, r.head.flags);
    };
    std::sort(g.rows.begin(), g.rows.end(),
              [&](const auto& a, const auto& b) { return key(*a) < key(*b); });
    const uint32_t full = PART_COMPLEX | (cs.how->phase ? PART_PHASE : 0);
    _out.clear();
    const uint32_t source = _file->source(_out, cs.serial, cs.source);
    for (const uint32_t parts : {0u, full}) {
        const auto in = [&](const auto& r) { return (r->head.flags == 0 ? full : 0u) == parts; };
        const auto n = (uint32_t)std::count_if(g.rows.begin(), g.rows.end(), in);
        if (n == 0)
            continue;
        if (parts)
            _file->ref(_out, g.ref->block);
        const size_t bytes = sum_row_bytes((size_t)cs.places(), cs.source.n_chan, parts);
        begin_block(_out, BLOCK_SUM, source, n, bytes, parts);
        uint8_t* p = extend(_out, n * bytes);
        for (const auto& r : g.rows)
            if (in(r)) {
                write_row(p, cs, *r, g);
                p += bytes;
            }
    }
    if (_file->write(_out, clock))
        cs.count->rows += g.rows.size();
    else
        _count.rows_lost += g.rows.size();
}

void RecSum::write_row(uint8_t* p, const ChainState& cs, const Row& r, const Group& g) const {
    const auto put = [&p](const void* data, size_t n) {
        std::memcpy(p, data, n);
        p += n;
    };
    const size_t n_chan = cs.source.n_chan, n_place = r.rec.size();
    const bool steer = !r.t_re.empty(), phase = !r.z.empty();
    put(&r.head, sizeof(r.head));
    put(r.rec.data(), n_place);
    put(r.energy.data(), n_chan * sizeof(double));
    put(r.n.data(), n_chan * sizeof(int64_t));

    // An input's own power is in its product with R, and all of them are in |R|^2.
    double own[N_DISH] = {};
    if (steer) {
        for (int d = 0; d < N_DISH; ++d)
            own[d] = std::norm(cd(g.ref->re[(size_t)d], g.ref->im[(size_t)d]));
        for (size_t c = 0; c < n_chan; ++c) {
            double q = r.s[c];
            for (int d = 0; d < N_DISH; ++d)
                q -= own[d] * r.power[c * N_INPUT + (size_t)d];
            put(&q, sizeof(q));
        }
    }
    std::vector<double> scale(phase ? n_chan : 0);
    for (size_t c = 0; c < scale.size(); ++c) {
        double most = 0;
        for (size_t k = 0; k < n_place; ++k) {
            const cd z = r.z[k * n_chan + c];
            const double m = std::max(std::abs(z.real()), std::abs(z.imag()));
            if (std::isfinite(m))
                most = std::max(most, m);
        }
        scale[c] = most / 32767;
        put(&scale[c], sizeof(double));
    }
    for (const double v : r.power) {
        const float x = (float)v;
        put(&x, sizeof(x));
    }
    if (steer)
        for (size_t c = 0; c < n_chan; ++c)
            for (size_t e = 0; e < N_INPUT; ++e) {
                const size_t k = c * N_INPUT + e;
                double re = r.t_re[k], im = r.t_im[k];
                if (e < N_DISH) {
                    re -= g.ref->re[e] * r.power[k];
                    im -= g.ref->im[e] * r.power[k];
                }
                const float x[2] = {(float)re, (float)im};
                put(x, sizeof(x));
            }
    if (phase)
        for (size_t k = 0; k < n_place; ++k)
            for (size_t c = 0; c < n_chan; ++c) {
                const cd z = r.z[k * n_chan + c];
                int16_t x[2] = {0, 0};
                if (scale[c] > 0 && std::isfinite(z.real()) && std::isfinite(z.imag())) {
                    x[0] = (int16_t)std::lrint(z.real() / scale[c]);
                    x[1] = (int16_t)std::lrint(z.imag() / scale[c]);
                }
                put(x, sizeof(x));
            }
}

void RecSum::tick(double clock) {
    if (_started == 0)
        _started = clock;
    _ticked = clock;
    for (auto& [key, h] : _halves)
        if (clock - h->heard >= _config.close_after_s && h->open()) {
            _log(true, h->name + ": silent, its open rows are written");
            close_until(*h, ALL, clock);
        }
    _file->tick(clock);
    note("the files", _file->problem());
    const auto table = _dirs.get();
    _table_id = table ? table->head().id : 0;
    note("the direction table", _dirs.problem());
    for (const auto& [name, c] : _config.chains) {
        if (!c.on)
            continue;
        std::string why;
        const auto ref = _model.get(c.model_key, why);
        _ref_ids[name] = ref ? ref->block.ref_id : 0;
        note("the reference of " + name, why);
    }
    note("the model file", _model.problem());
}

void RecSum::stop(double clock) {
    for (auto& [key, h] : _halves)
        close_until(*h, ALL, clock);
    _file->close();
}

std::map<std::pair<std::string, int>, double> RecSum::half_ages(double clock) const {
    std::map<std::pair<std::string, int>, double> ages;
    for (const auto& [key, h] : _halves)
        ages[key] = clock - h->heard;
    return ages;
}

double RecSum::table_age(double clock) const {
    return clock - (_table_id ? (double)_table_id / 1000 : _started);
}

json RecSum::state(double clock) const {
    const auto said = [&](const std::string& about) {
        const auto it = _notes.find(about);
        return it == _notes.end() ? std::string() : it->second;
    };
    json halves = json::array(), list = json::object();
    for (const auto& [key, h] : _halves)
        halves.push_back({{"node", key.first},
                          {"half", key.second},
                          {"start_utc", h->head.start_utc},
                          {"utc0", h->head.utc0},
                          {"doubtful", h->doubtful || !said("the time of " + h->name).empty()},
                          {"age_s", clock - h->heard}});
    for (const auto& [name, c] : _config.chains) {
        json j = {{"on", c.on}, {"model_key", c.model_key}};
        const auto n = _count.chains.find(name);
        if (n != _count.chains.end()) {
            const auto id = _ref_ids.find(name);
            j["ref_id"] = id == _ref_ids.end() ? 0 : id->second;
            j["problem"] = said("the reference of " + name);
            j["rows"] = n->second.rows;
            for (size_t k = 0; k < N_KIND; ++k)
                j["records"][KIND_NAMES[k]] = n->second.records[k];
        }
        list[name] = j;
    }
    return {{"halves", halves},
            {"chains", list},
            {"table",
             {{"id", _table_id},
              {"age_s", table_age(clock)},
              {"problem", said("the direction table")}}},
            {"model_problem", said("the model file")},
            {"file",
             {{"open", _file->path()},
              {"problem", _file->problem()},
              {"free_gb", _file->last_free_gb()},
              {"bytes", _file->bytes()},
              {"longest_write_s", _file->longest_write()}}},
            {"frames",
             {{"used", _count.used}, {"repeated", _count.repeated}, {"refused", _count.refused}}},
            {"epochs", _count.epochs},
            {"rows_lost", _count.rows_lost}};
}

} // namespace gnss_rec
