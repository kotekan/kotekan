#ifndef GNSS_REC_SUM_HPP
#define GNSS_REC_SUM_HPP
/**
 * @file gnssRecSum.hpp
 * @brief The sums of the 10-ms record stream: frames (gnssRecStream.hpp) in, files
 *        (gnssRecFile.hpp) out.
 *  - gnss_rec::SumChain, SumConfig
 *  - gnss_rec::Reference, ModelFile
 *  - gnss_rec::RecSum
 *
 * A record's amplitudes A_e are steered with the satellite's direction at the record's middle,
 *   v_e = A_e exp(+2 pi i f (p_dish . u) / c),
 * and multiplied by the conjugate of the array's own sum of the same record and channel,
 *   R = sum over the X inputs with a reference phasor g of conj(g_e) v_e.
 * That takes out the carrier's phase, whatever it is, so nothing depends on the node's running
 * phase and a lost frame only lowers the counts. A row holds the sums over a window
 *   D_e = sum v_e conj(R),   Q = sum |R|^2,   P_e = sum |A_e|^2,
 * D and Q without the part that an input's own power puts into them through R. The phase that was
 * taken out is kept record by record:
 *   phase of the array's carrier = tone_phase + tone_freq (n - tone_sample) / fs + arg(Z) / 2 pi.
 *
 * No kotekan dependencies but json.hpp. Not thread-safe. The caller gives the clock.
 */

#include "gnssElemPhasors.hpp"
#include "gnssRecDirs.hpp"
#include "gnssRecFile.hpp"
#include "gnssRecStream.hpp"

#include "json.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace gnss_rec {

/// Samples of one record; the stream has no other length.
constexpr int64_t RECORD_SAMPLES = 2048 * 16384;

/// Says something to the operator; true: a warning.
using SumLog = std::function<void(bool, const std::string&)>;

/// How one chain is summed.
struct SumChain {
    bool on = true;
    std::string model_key;    ///< its reference phasors in the model file
    bool needs_signs = false; ///< its symbols are shorter than a record
    int n_win = 1;            ///< windows of 96 records in a row
    bool phase = true;        ///< keep the phase of every record
};

struct SumConfig {
    std::string base_dir, dirs_file, model_file, positions_file;
    std::map<std::string, SumChain> chains;
    std::vector<int> left_out_inputs; ///< inputs that R leaves out
    double close_after_s = 120;       ///< a half silent for so long has its rows closed
    double file_s = 3600;
    double min_free_gb = 1000;
    bool check_clock = true; ///< off for recorded data

    /// The config in @p j; throws std::invalid_argument with what is wrong.
    static SumConfig read(const nlohmann::json& j);
    nlohmann::json to_json() const;
};

/// A chain's reference phasors.
struct Reference {
    RefBlock block{};
    /// g of the X inputs, 0 for one that R leaves out.
    std::array<double, N_DISH> re{}, im{};
};

/// The file of the reference phasors, looked at with one stat per get(). A file that is gone or
/// damaged leaves the last good one in use.
class ModelFile {
public:
    ModelFile(std::string path, std::vector<int> left_out) :
        _path(std::move(path)), _left_out(std::move(left_out)) {}
    /// The phasors under @p key, or null with the reason in @p why.
    std::shared_ptr<const Reference> get(const std::string& key, std::string& why);
    /// What was wrong at the last look at the file; empty if nothing.
    const std::string& problem() const {
        return _problem;
    }

private:
    void look();
    std::shared_ptr<const Reference> make(const std::string& key, std::string& why) const;

    const std::string _path;
    const std::vector<int> _left_out;
    nlohmann::json _bands; ///< of the last good file, null before there was one
    std::map<std::string, std::pair<std::shared_ptr<const Reference>, std::string>> _made;
    std::string _problem;
    bool _seen = false;
    struct stat _stat {};
};

/// What becomes of a record, the first that applies.
enum RecordKind {
    KIND_COMPLEX,
    KIND_DOUBTFUL,
    KIND_NO_DIRECTION,
    KIND_NO_REFERENCE,
    KIND_NO_SIGNS,
    KIND_SKIPPED,
    N_KIND
};
extern const std::array<const char*, N_KIND> KIND_NAMES;

struct SumCounters {
    struct Chain {
        std::array<uint64_t, N_KIND> records{};
        uint64_t rows = 0; ///< written
    };
    uint64_t used = 0, repeated = 0, refused = 0; ///< frames
    uint64_t epochs = 0;                          ///< that followed another
    uint64_t rows_lost = 0;                       ///< could not be written, HalfRows included
    std::map<std::string, Chain> chains;          ///< the ones that are on
};

/**
 * The whole receiving side behind the socket. A half is one GPU of a node; its frames come in
 * order. A group is the rows of one half, epoch, chain and start; it keeps the direction table and
 * the reference it began with. Its rows are written when the half sends a frame from behind the
 * group's end, when the half was silent for close_after_s, at a new epoch and at stop(). A row
 * holds only records that are treated alike, so all its sums cover the same records.
 *
 * Only the constructor throws, for a config or a positions file that is wrong, and if another
 * process writes below base_dir.
 */
class RecSum {
public:
    /// @p file: where the rows go; null: files as the config says. For the test.
    RecSum(const SumConfig& config, const std::string& code, SumLog log,
           std::function<std::unique_ptr<RecFile>(RecFile::Setup)> file = nullptr);
    ~RecSum();

    /// Adds the frame at @p f in a buffer of @p room bytes, received at @p clock.
    void frame(const uint8_t* f, size_t room, double clock);
    /// The work that hangs on the clock: silent halves, the file's end, the disk. frame() does it
    /// once a second; the caller must when no frames come.
    void tick(double clock);
    /// Writes all that is open and ends the file.
    void stop(double clock);

    const SumCounters& counters() const {
        return _count;
    }
    const RecFile& file() const {
        return *_file;
    }
    /// The age of each half's last frame, by "node" and half.
    std::map<std::pair<std::string, int>, double> half_ages(double clock) const;
    /// The age of the direction table; without one, the time since the start.
    double table_age(double clock) const;
    /// What is going on, for people and checks.
    nlohmann::json state(double clock) const;

private:
    struct Row;
    struct Group;
    struct ChainState;
    struct Half;

    const char* foreign(const uint8_t* f) const;
    void refuse(const uint8_t* f, size_t room, const std::string& why);
    void add_frame(const uint8_t* f, double clock);
    void begin_epoch(Half& h, const StreamHeader& head, bool stepped, bool doubtful);
    ChainState* chain_state(Half& h, const uint8_t* f, const StreamChain& c);
    void add_record(const Half& h, ChainState& cs, const uint8_t* f, const StreamRow& row);
    Group& group(ChainState& cs, int64_t start);
    void add_half_row(Half& h, const StreamHeader& head, double clock, bool doubtful);
    /// Writes and forgets what ends at or before sample @p seq.
    void close_until(Half& h, int64_t seq, double clock);
    void write_group(const ChainState& cs, Group& g, double clock);
    void write_row(uint8_t* out, const ChainState& cs, const Row& r, const Group& g) const;
    /// Logs @p why under @p about when it changed.
    void note(const std::string& about, const std::string& why);

    SumConfig _config;
    SumLog _log;
    std::array<std::array<double, 3>, N_DISH> _pos{}; ///< over c: seconds
    uint32_t _pos_id = 0;
    std::unique_ptr<RecFile> _file;
    gnss::RecDirFile _dirs;
    ModelFile _model;
    std::map<std::pair<std::string, int>, std::unique_ptr<Half>> _halves;
    std::map<std::string, std::string> _notes;
    SumCounters _count;
    uint64_t _serial = 0;  ///< of the next source
    int64_t _table_id = 0; ///< at the last tick, as are _ref_ids; 0: none
    std::map<std::string, uint32_t> _ref_ids;
    bool _doubtful = false;             ///< the time of the frame being added is
    double _started = 0;                ///< the first tick; 0 before
    double _ticked = 0;                 ///< the last
    std::vector<uint8_t> _out;          ///< blocks to write
    std::vector<ChainState*> _by_index; ///< of the frame being added
    gnss::ElemPhasors _phasors;
};

} // namespace gnss_rec

#endif // GNSS_REC_SUM_HPP
