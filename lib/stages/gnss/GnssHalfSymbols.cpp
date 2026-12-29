#include "GnssHalfSymbols.hpp"

#include "GnssChanMetadata.hpp"        // for get_gnss_chan_metadata, metadata_is_gnss_chan
#include "StageFactory.hpp"            // for REGISTER_KOTEKAN_STAGE
#include "configUpdater.hpp"           // for configUpdater
#include "dspPfbPrototype.hpp"         // for window_from_string
#include "gnssChannelizedDespread.hpp" // for split_despread
#include "gnssPrnMap.hpp"              // for parse_track_prn_map
#include "gnssLoSynth.hpp"             // for lo_carrier_corr_hz
#include "gnssRecord.hpp"              // for record_stride, REC_*, RECORD_UTC_SLOT
#include "gnssSignal.hpp"              // for signal_by_name
#include "kotekanLogging.hpp"          // for FATAL_ERROR, INFO, WARN
#include "visUtil.hpp"                 // for frameID

#include "json.hpp" // for json

#include <algorithm>  // for find, nth_element, max, min
#include <chrono>     // for steady_clock
#include <cmath>      // for floor, ceil, llround, pow, log10, cos, sin
#include <cstring>    // for memcpy
#include <ctime>      // for gmtime_r, strftime
#include <functional> // for bind

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using cf = std::complex<float>;

REGISTER_KOTEKAN_STAGE(GnssHalfSymbols);

namespace {
constexpr double PW_ALPHA = 0.02; // the prompt-power average's weight per record (~50 records)
constexpr double SYM_W = 5e-4;    // the symbol statistics' weight per half-period symbol (~1 s)
// The pilot amplitude's weight per period (~32 ms). The per-period amplitude ripples by several
// times, so dividing each symbol by its own period's amplitude buries the data in outliers.
constexpr double AMP_W = 1.0 / 32.0;

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
} // namespace

GnssHalfSymbols::GnssHalfSymbols(Config& config, const std::string& unique_name,
                                 bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssHalfSymbols::main_thread, this)) {
    _rec_buf = get_buffer("rec_buf");
    _rec_buf->register_consumer(unique_name);
    _chan_buf = get_buffer("chan_buf");
    _chan_buf->register_consumer(unique_name);
    if (!metadata_is_gnss_chan(_rec_buf) || !metadata_is_gnss_chan(_chan_buf))
        FATAL_ERROR("GnssHalfSymbols[{:s}]: rec_buf and chan_buf need a GnssChanMetadata pool",
                    unique_name);

    const std::string sig_name = config.get<std::string>(unique_name, "signal");
    const gnss::SignalDescriptor* sig = gnss::signal_by_name(sig_name);
    if (!sig)
        FATAL_ERROR("GnssHalfSymbols[{:s}]: unknown signal '{:s}'", unique_name, sig_name);
    _carrier = sig->carrier_hz;
    _period_s = sig->code_period_s;
    _code_len = (int)sig->code_length;
    _split = config.get_default<int>(unique_name, "split_chip", _code_len / 2);
    if (_split <= 0 || _split >= _code_len)
        FATAL_ERROR("GnssHalfSymbols[{:s}]: split_chip must be inside the code", unique_name);
    _data_offset_rad =
        config.get_default<double>(unique_name, "data_offset_deg", 90.0) * M_PI / 180.0;
    const std::vector<int> prns = config.get<std::vector<int>>(unique_name, "prns");
    _n_prn = (int)prns.size();
    _n_elem = config.get_default<int>(unique_name, "n_elements", 0);
    _fft_len = config.get<int>(unique_name, "fft_length");
    _fs = config.get<double>(unique_name, "sample_rate");
    _rec_samples = (long long)config.get<int>(unique_name, "hops_per_record") * _fft_len;
    _min_snr = config.get_default<double>(unique_name, "min_snr_db", 6.0);
    _idle_close_s = config.get_default<double>(unique_name, "idle_close_s", 10.0);
    _out_dir = config.get<std::string>(unique_name, "out_dir");
    _n_workers = std::max(1, config.get_default<int>(unique_name, "n_workers", 2));
    _keep = std::max(1, config.get_default<int>(unique_name, "symbol_export", 2000));
    _max_queue = 256; // records a worker may fall behind before it drops the oldest
    _offset = config.get_default<double>(unique_name, "code_offset_chips", 0.0);
    _auto_offset = config.get_default<bool>(unique_name, "auto_offset", true);
    _scan_every = std::max(1, config.get_default<int>(unique_name, "scan_every", 100));
    _scan_min = std::max(1, config.get_default<int>(unique_name, "scan_min", 30));
    _scan_pow.assign(2 * SCAN_HALF + 1, 0.0);
    const int ring_frames = std::max(4, config.get_default<int>(unique_name, "ring_frames", 16));

    const std::vector<int> col_ids = config.get<std::vector<int>>(unique_name, "channel_ids");
    _n_cols = (int)col_ids.size();
    _want = config.get<std::vector<int>>(unique_name, "despread_channels");
    for (int ch : _want) {
        const auto it = std::find(col_ids.begin(), col_ids.end(), ch);
        if (it == col_ids.end())
            FATAL_ERROR("GnssHalfSymbols[{:s}]: channel {:d} is not in channel_ids", unique_name,
                        ch);
        _cols.push_back((int)(it - col_ids.begin()));
    }

    const std::string win = config.get_default<std::string>(unique_name, "pfb_window", "hamming");
    const bool iq = config.get_default<std::string>(unique_name, "input_type", "real") != "real";
    try {
        _chz = gnss::Channelization{_fs,
                                    config.get<int>(unique_name, "spectrum_length"),
                                    config.get_default<int>(unique_name, "num_taps", 4),
                                    dsp::window_from_string(win),
                                    iq,
                                    config.get_default<bool>(unique_name, "pfb_time_order", false)};
    } catch (const std::exception& e) {
        FATAL_ERROR("GnssHalfSymbols[{:s}]: {:s}", unique_name, e.what());
        return;
    }
    _sig = sig;
    _f_offset = config.get<double>(unique_name, "f_offset")
                + gnss::lo_carrier_corr_hz(config, unique_name);
    _bds3s_prns = config.get_default<std::vector<int>>(unique_name, "bds3s_prns", {});
    _slots_prns = prns;
    _slots_pairs = config.get<std::vector<std::vector<int>>>(unique_name, "pairs");
    auto set = std::make_shared<PairSet>();
    const std::string err = make_set(prns, _slots_pairs, *set);
    if (!err.empty()) {
        FATAL_ERROR("GnssHalfSymbols[{:s}]: {:s}", unique_name, err);
        return;
    }
    _bank = set->bank;
    _pairs = set->pairs;
    _set = _applied = _pairs_set = set;
    if (_bank->comb_mult() != 1 || _bank->fft_len() != _fft_len)
        FATAL_ERROR("GnssHalfSymbols[{:s}]: the bank's hop ({:d}) or comb ({:d}) does not match",
                    unique_name, _bank->fft_len(), _bank->comb_mult());

    const size_t need = (size_t)_n_prn * gnss::record_stride(_n_elem) * sizeof(float);
    if ((size_t)_rec_buf->frame_size < need)
        FATAL_ERROR("GnssHalfSymbols[{:s}]: record frames under {:d} B", unique_name, need);

    _ring.resize((size_t)ring_frames);
    _pw_avg.assign((size_t)_n_prn, 0.0);
    _pw_prn.assign((size_t)_n_prn, 0);
    _queues.resize((size_t)_n_workers);
    INFO("GnssHalfSymbols[{:s}]: {:d} pairs, split at chip {:d}, channels {:d}..{:d}, files in "
         "{:s}",
         unique_name, (int)_pairs.size(), _split, _want.front(), _want.back(), _out_dir);

    const std::string slots_config =
        config.get_default<std::string>(unique_name, "slots_config", "");
    if (!slots_config.empty()) {
        using namespace std::placeholders;
        kotekan::configUpdater::instance().subscribe(
            slots_config, std::bind(&GnssHalfSymbols::slots_callback, this, _1),
            std::bind(&GnssHalfSymbols::slots_validator, this, _1));
    }

    kotekan::restServer::instance().register_get_callback(
        unique_name + "/get_status",
        std::bind(&GnssHalfSymbols::get_status_callback, this, std::placeholders::_1));
}

GnssHalfSymbols::~GnssHalfSymbols() {
    kotekan::restServer::instance().remove_get_callback(unique_name + "/get_status");
    for (Pair& q : _pairs)
        close_file(q);
}

void GnssHalfSymbols::main_thread() {
    _chan_th = std::thread(&GnssHalfSymbols::chan_thread, this);
    for (int w = 0; w < _n_workers; ++w)
        _workers.emplace_back(&GnssHalfSymbols::worker, this, w);

    frameID rec_id(_rec_buf);
    while (!stop_thread) {
        const uint8_t* rec = _rec_buf->wait_for_full_frame(unique_name, rec_id);
        if (rec == nullptr)
            break;
        push_record((const float*)rec, get_gnss_chan_metadata(_rec_buf, rec_id)->sample_seq);
        _rec_buf->mark_frame_empty(unique_name, rec_id++);
    }

    {
        std::lock_guard<std::mutex> lk(_q_m);
        _q_cv.notify_all();
    }
    {
        std::lock_guard<std::mutex> lk(_swap_m);
        _swap_cv.notify_all();
    }
    for (auto& t : _workers)
        t.join();
    _chan_th.join();
}

// Copy the despread channels of each chan_buf frame into the ring and release it at once.
void GnssHalfSymbols::chan_thread() {
    frameID id(_chan_buf);
    while (!stop_thread) {
        const cf* in = (const cf*)_chan_buf->wait_for_full_frame(unique_name, id);
        if (in == nullptr)
            break;
        const GnssChanMetadata* mi = get_gnss_chan_metadata(_chan_buf, id);
        const int n_hops = (int)(_chan_buf->frame_size / sizeof(cf) / (size_t)_n_cols);
        if (mi != nullptr && mi->sample_seq >= 0) {
            std::unique_lock<std::shared_mutex> lk(_ring_m);
            _ring_end = std::max<long long>(_ring_end, mi->sample_seq / _fft_len + n_hops);
            ChanFrame& f = _ring[_ring_next];
            _ring_next = (_ring_next + 1) % _ring.size();
            f.first_hop = mi->sample_seq / _fft_len;
            f.n_hops = n_hops;
            f.data.resize(_cols.size());
            for (size_t c = 0; c < _cols.size(); ++c) {
                f.data[c].resize((size_t)n_hops);
                const cf* src = in + _cols[c];
                for (int h = 0; h < n_hops; ++h)
                    f.data[c][(size_t)h] = src[(size_t)h * (size_t)_n_cols];
            }
        }
        _chan_buf->mark_frame_empty(unique_name, id++);
        std::lock_guard<std::mutex> lk(_new_m);
        _new_cv.notify_all();
    }
}

int GnssHalfSymbols::gather(long long h0, int n, std::vector<std::vector<cf>>& out) {
    out.resize(_cols.size());
    for (auto& row : out)
        row.resize((size_t)n);
    std::shared_lock<std::shared_mutex> lk(_ring_m);
    if (h0 + n > _ring_end)
        return 1;
    long long h = h0;
    while (h < h0 + n) {
        const ChanFrame* f = nullptr;
        for (const ChanFrame& r : _ring)
            if (r.first_hop >= 0 && h >= r.first_hop && h < r.first_hop + r.n_hops) {
                f = &r;
                break;
            }
        if (f == nullptr)
            return -1;
        const size_t src = (size_t)(h - f->first_hop), dst = (size_t)(h - h0);
        const int cnt = (int)(std::min<long long>(f->first_hop + f->n_hops, h0 + n) - h);
        for (size_t c = 0; c < _cols.size(); ++c)
            std::memcpy(&out[c][dst], &f->data[c][src], (size_t)cnt * sizeof(cf));
        h += cnt;
    }
    return 0;
}

// Keep each slot's prompt-power average, and hand the record's models to the workers.
void GnssHalfSymbols::push_record(const float* rec, long long wstart) {
    // A staged set goes out from its first record, or at once when the hop counter goes back (an
    // F-engine re-base), after which at_hop may never come.
    const long long hop = wstart / _fft_len;
    {
        std::lock_guard<std::mutex> lk(_staged_m);
        if (_staged && (_staged->at_hop < 0 || hop >= _staged->at_hop || hop < _last_hop))
            _set = std::move(_staged);
    }
    _last_hop = hop;
    const int stride = gnss::record_stride(_n_elem);
    auto b = std::make_shared<RecordBatch>();
    b->wstart = wstart;
    b->set = _set;
    b->prn.resize((size_t)_n_prn);
    b->dop.resize((size_t)_n_prn);
    b->arg.resize((size_t)_n_prn);
    b->utc.resize((size_t)_n_prn);
    b->snr_db.assign((size_t)_n_prn, 0.0f);
    b->active.assign(_set->pairs.size(), 0);
    std::vector<double> pw;
    for (int p = 0; p < _n_prn; ++p) {
        const float* r = rec + (size_t)p * stride;
        const int prn = (int)r[gnss::REC_PRN];
        b->prn[(size_t)p] = prn;
        b->dop[(size_t)p] = r[gnss::REC_DOPPLER];
        b->arg[(size_t)p] = r[gnss::REC_CP];
        double utc;
        std::memcpy(&utc, &r[gnss::RECORD_UTC_SLOT], sizeof(double));
        b->utc[(size_t)p] = utc;
        if (prn != _pw_prn[(size_t)p]) {
            _pw_prn[(size_t)p] = prn;
            _pw_avg[(size_t)p] = 0.0;
        }
        const float e = r[gnss::REC_P_ENERGY];
        if (prn > 0 && r[gnss::REC_NCHAN] > 0.0f && e > 0.0f) {
            const double v = ((double)r[gnss::REC_P_RE] * r[gnss::REC_P_RE]
                              + (double)r[gnss::REC_P_IM] * r[gnss::REC_P_IM])
                             / (double)e;
            double& a = _pw_avg[(size_t)p];
            a = a > 0.0 ? a + PW_ALPHA * (v - a) : v;
        }
        if (_pw_avg[(size_t)p] > 0.0)
            pw.push_back(_pw_avg[(size_t)p]);
    }
    if (pw.size() < 3)
        return;
    std::nth_element(pw.begin(), pw.begin() + (long)pw.size() / 2, pw.end());
    const double med = pw[pw.size() / 2];
    const double bar = med * std::pow(10.0, _min_snr / 10.0);
    bool any = false;
    for (int p = 0; p < _n_prn; ++p)
        if (_pw_avg[(size_t)p] > 0.0)
            b->snr_db[(size_t)p] = (float)(10.0 * std::log10(_pw_avg[(size_t)p] / med));
    for (size_t i = 0; i < _set->pairs.size(); ++i) {
        const Pair& q = _set->pairs[i];
        if (b->prn[(size_t)q.pilot] == q.prn && _pw_avg[(size_t)q.pilot] > bar) {
            b->active[i] = 1;
            any = true;
        }
    }
    // With no pair active, one record in IDLE_EVERY still goes out, so the workers close the
    // files of pilots that have set.
    constexpr long long IDLE_EVERY = 256;
    if (!any && ++_n_idle % IDLE_EVERY != 0)
        return;
    std::lock_guard<std::mutex> lk(_q_m);
    for (int w = 0; w < _n_workers; ++w) {
        auto& q = _queues[(size_t)w];
        if ((int)q.size() >= _max_queue) {
            q.pop_front();
            std::lock_guard<std::mutex> ok(_m);
            if (b->set == _pairs_set) // b->active indexes _pairs
                for (size_t i = (size_t)w; i < _pairs.size(); i += (size_t)_n_workers)
                    if (b->active[i])
                        _pairs[i].n_drop++;
        }
        q.push_back(b);
    }
    _q_cv.notify_all();
}

void GnssHalfSymbols::worker(int w) {
    std::vector<std::complex<double>> z((size_t)_code_len);
    std::vector<std::vector<cf>> scratch;
    while (true) {
        std::shared_ptr<const RecordBatch> b;
        {
            std::unique_lock<std::mutex> lk(_q_m);
            _q_cv.wait(lk, [&] { return stop_thread || !_queues[(size_t)w].empty(); });
            if (stop_thread)
                return;
            b = _queues[(size_t)w].front();
            _queues[(size_t)w].pop_front();
        }
        if (!take_set(b->set))
            continue;
        const double now = now_s();
        for (size_t i = (size_t)w; i < _pairs.size(); i += (size_t)_n_workers) {
            Pair& q = _pairs[i];
            if (b->active[i]) {
                q.snr_db = b->snr_db[(size_t)q.pilot];
                despread(q, *b, z, scratch);
            } else if (q.out && now - q.last_write > _idle_close_s) {
                close_file(q);
            }
        }
    }
}

bool GnssHalfSymbols::take_set(const std::shared_ptr<const PairSet>& set) {
    std::unique_lock<std::mutex> lk(_swap_m);
    while (_applied->gen < set->gen && !stop_thread) {
        const long long round = _swap_round;
        if (++_swap_waiting < _n_workers) {
            _swap_cv.wait(lk, [&] { return _swap_round != round || stop_thread; });
            continue;
        }
        apply_set(set);
        _swap_waiting = 0;
        ++_swap_round;
        _swap_cv.notify_all();
    }
    return _applied == set;
}

void GnssHalfSymbols::apply_set(const std::shared_ptr<const PairSet>& set) {
    // A pair in both sets keeps its state, with the new set's slot and bank row, and builds its
    // filter again from the new bank.
    std::vector<Pair> next = set->pairs;
    std::vector<char> kept(_pairs.size(), 0);
    for (Pair& n : next)
        for (size_t i = 0; i < _pairs.size(); ++i)
            if (!kept[i] && _pairs[i].prn == n.prn && _pairs[i].data_prn == n.data_prn) {
                const int pilot = n.pilot, data = n.data;
                n = std::move(_pairs[i]);
                n.pilot = pilot;
                n.data = data;
                n.filt_dop = 1e30;
                kept[i] = 1;
                break;
            }
    int n_kept = 0;
    for (size_t i = 0; i < _pairs.size(); ++i) {
        if (kept[i])
            ++n_kept;
        else
            close_file(_pairs[i]);
    }
    {
        std::lock_guard<std::mutex> lk(_m);
        _pairs.swap(next);
        _pairs_set = set;
    }
    _bank = set->bank;
    _applied = set;
    INFO("GnssHalfSymbols[{:s}]: on {:d} pairs ({:d} kept)", unique_name, (int)_pairs.size(),
         n_kept);
}

std::string GnssHalfSymbols::make_set(const std::vector<int>& prns,
                                      const std::vector<std::vector<int>>& pairs, PairSet& out) {
    // The bank holds the tracker's PRNs, then any data code the tracker does not.
    std::vector<int> bank_prns = prns;
    out.pairs.clear();
    for (const auto& pr : pairs) {
        if (pr.size() != 2)
            return "pairs are [pilot PRN, data PRN]";
        Pair q;
        q.prn = pr[0];
        q.data_prn = pr[1];
        const auto pit = std::find(prns.begin(), prns.end(), q.prn);
        if (pit == prns.end())
            return "pilot " + std::to_string(q.prn) + " is not in prns";
        q.pilot = (int)(pit - prns.begin());
        auto dit = std::find(bank_prns.begin(), bank_prns.end(), q.data_prn);
        if (dit == bank_prns.end())
            dit = bank_prns.insert(bank_prns.end(), q.data_prn);
        q.data = (int)(dit - bank_prns.begin());
        out.pairs.push_back(q);
    }
    try {
        out.bank = std::make_shared<gnss::ChannelizedReplicaBank>(*_sig, _chz, _f_offset, bank_prns,
                                                                  _bds3s_prns);
    } catch (const std::exception& e) {
        return e.what();
    }
    for (size_t r = 0; r < bank_prns.size(); ++r)
        if ((long)out.bank->full_code((int)r).size() != out.bank->eff_code_length())
            return "PRN " + std::to_string(bank_prns[r]) + " has no code on " + _sig->name;
    out.prns = prns;
    return "";
}

std::string GnssHalfSymbols::parse_slots(const nlohmann::json& update, PairSet& out,
                                         std::vector<std::vector<int>>& pairs) {
    const std::string err = gnss::parse_track_prn_map(update, _n_prn, *_sig, out.prns, out.at_hop);
    if (!err.empty())
        return err;
    try {
        pairs = update.at("pairs").get<std::vector<std::vector<int>>>();
    } catch (const std::exception& e) {
        return std::string("bad pairs payload: ") + e.what();
    }
    return "";
}

std::string GnssHalfSymbols::slots_validator(const nlohmann::json& update) {
    PairSet set;
    std::vector<std::vector<int>> pairs;
    std::string err = parse_slots(update, set, pairs);
    // Any set but the one staged last is built here, so a PRN without a code is refused.
    if (err.empty() && !(set.prns == _slots_prns && pairs == _slots_pairs))
        err = make_set(set.prns, pairs, set);
    return err;
}

bool GnssHalfSymbols::slots_callback(nlohmann::json& update) {
    auto set = std::make_shared<PairSet>();
    std::vector<std::vector<int>> pairs;
    if (!parse_slots(update, *set, pairs).empty())
        return false; // slots_validator refused it already
    if (set->prns == _slots_prns && pairs == _slots_pairs) {
        // The set staged last: a new at_hop still moves it while it waits.
        std::lock_guard<std::mutex> lk(_staged_m);
        if (_staged && _staged->at_hop != set->at_hop) {
            auto again = std::make_shared<PairSet>(*_staged);
            again->at_hop = set->at_hop;
            _staged = again;
        }
        return true;
    }
    // Built outside _staged_m, which push_record takes every record.
    if (!make_set(set->prns, pairs, *set).empty())
        return false;
    set->gen = ++_slots_gen;
    _slots_prns = set->prns;
    _slots_pairs = pairs;
    INFO("GnssHalfSymbols[{:s}]: {:d} pairs staged for record hop >= {:d}", unique_name,
         (int)set->pairs.size(), set->at_hop);
    std::lock_guard<std::mutex> lk(_staged_m);
    _staged = set;
    return true;
}

void GnssHalfSymbols::close_file(Pair& q) {
    if (!q.out)
        return;
    fclose(q.out);
    q.out = nullptr;
    INFO("GnssHalfSymbols[{:s}]: closed {:s}", unique_name, q.path);
    std::lock_guard<std::mutex> lk(_m);
    q.path.clear();
    q.n_sym = 0;
    q.amp = 0.0;
}

// The code periods whose middle chip falls in this record, under the pilot's model.
void GnssHalfSymbols::despread(Pair& q, const RecordBatch& b, std::vector<std::complex<double>>& z,
                               std::vector<std::vector<cf>>& scratch) {
    const int p = q.pilot;
    const double dop = b.dop[(size_t)p];
    if (std::fabs(dop - q.filt_dop) > 25.0) {
        q.filt = _bank->hoprate_filter(_want, dop, -1);
        q.filt_dop = dop;
    }
    const long double cps = (long double)_bank->eff_chip_rate() / (long double)_fs
                            * (1.0L + (long double)_bank->code_doppler_sign * dop / _carrier);
    const long double arg_trk = b.arg[(size_t)p];
    double off;
    {
        std::lock_guard<std::mutex> lk(_m);
        off = _offset;
    }
    const long double arg = arg_trk + (long double)off;
    const long double c_lo = arg + (long double)b.wstart * cps;
    const long double c_hi = arg + (long double)(b.wstart + _rec_samples) * cps;
    const int lf = _bank->num_taps() * _fft_len;
    const long double period_samples = (long double)_period_s * (long double)_fs;
    const std::complex<double> turn(std::cos(_data_offset_rad), -std::sin(_data_offset_rad));

    for (long long F = (long long)std::floor((c_lo - _code_len / 2) / _code_len);; ++F) {
        const long double mid = (long double)F * _code_len + _code_len / 2;
        if (mid >= c_hi)
            break;
        if (mid < c_lo)
            continue;
        const long long chip_lo = F * _code_len;
        const long double n_s = ((long double)chip_lo - arg) / cps;
        const long double n_e = ((long double)(chip_lo + _code_len) - arg) / cps;
        // Already despread under the previous record's model.
        if (q.last_id >= 0 && n_s < q.last_n + period_samples / 2)
            continue;
        const long long h0 = (long long)std::floor(n_s / _fft_len) - 1;
        const int n_hops = (int)((long long)std::ceil((n_e + lf) / _fft_len) + 1 - h0);
        // A record can come before the chan_buf frame holding the end of its last period.
        int got = gather(h0, n_hops, scratch);
        for (int tries = 0; got > 0 && tries < 10 && !stop_thread; ++tries) {
            std::unique_lock<std::mutex> lk(_new_m);
            _new_cv.wait_for(lk, std::chrono::milliseconds(10));
            lk.unlock();
            got = gather(h0, n_hops, scratch);
        }
        if (got != 0) {
            std::lock_guard<std::mutex> lk(_m);
            q.n_skip++;
            continue;
        }
        std::vector<const cf*> ptr;
        for (auto& row : scratch)
            ptr.push_back(row.data());
        std::fill(z.begin(), z.end(), std::complex<double>(0.0, 0.0));
        _bank->hoprate_adjoint(q.filt, h0 * _fft_len, (double)arg, dop, n_hops, ptr, chip_lo, z);
        const auto ph = gnss::split_despread(z, _bank->full_code(p), (size_t)_split);
        const auto dh = gnss::split_despread(z, _bank->full_code(q.data), (size_t)_split);
        if (q.n_period % _scan_every == 0)
            scan(q, chip_lo, arg_trk, cps, dop, z, scratch);

        long long id;
        if (q.last_id < 0 || n_s - q.last_n > (long double)_fs)
            id = std::llround(n_s / period_samples);
        else
            id = q.last_id + std::llround((n_s - q.last_n) / period_samples);
        q.last_id = id;
        q.last_n = n_s;
        const double utc = b.utc[(size_t)p] + (double)((n_s - (long double)b.wstart) / _fs);

        if (!q.out) {
            const time_t t = (time_t)utc;
            struct tm tmv;
            gmtime_r(&t, &tmv);
            char stamp[32];
            strftime(stamp, sizeof(stamp), "%Y%m%dT%H%M%S", &tmv);
            const std::string path =
                _out_dir + "/cs_" + std::to_string(q.prn) + "_" + stamp + ".bin";
            q.out = fopen(path.c_str(), "wb");
            if (!q.out) {
                WARN("GnssHalfSymbols[{:s}]: cannot open {:s}", unique_name, path);
            } else {
                INFO("GnssHalfSymbols[{:s}]: recording PRN {:d}/{:d} to {:s}", unique_name, q.prn,
                     q.data_prn, path);
                std::lock_guard<std::mutex> lk(_m);
                q.path = path;
            }
        }
        if (q.out) {
            const float hdr[2] = {(float)dop, (float)off};
            const cf v[4] = {cf(ph[0]), cf(ph[1]), cf(dh[0]), cf(dh[1])};
            fwrite(&id, sizeof(id), 1, q.out);
            fwrite(&utc, sizeof(utc), 1, q.out);
            fwrite(hdr, sizeof(float), 2, q.out);
            fwrite(v, sizeof(cf), 4, q.out);
            q.last_write = now_s();
        }

        // Each half against the pilot's phase over the period, turned by the components' offset,
        // in units of the pilot's averaged half-period amplitude.
        const std::complex<double> ref = ph[0] + ph[1];
        const double mag = std::abs(ref) / 2.0;
        q.amp = q.amp > 0.0 ? q.amp + AMP_W * (mag - q.amp) : mag;
        const double half = mag > 0.0 ? q.amp : 0.0;
        Period per{id, 0.0f, 0.0f};
        if (half > 0.0) {
            const std::complex<double> u = std::conj(ref) / std::abs(ref) * turn;
            per.s0 = (float)((dh[0] * u).real() / half);
            per.s1 = (float)((dh[1] * u).real() / half);
        }
        std::lock_guard<std::mutex> lk(_m);
        if (half > 0.0) {
            for (const float v : {per.s0, per.s1}) {
                const double w = std::max(SYM_W, 1.0 / (double)++q.n_sym);
                q.m1 += w * (std::fabs(v) - q.m1);
                q.m2 += w * ((double)v * v - q.m2);
            }
        }
        q.sym.push_back(per);
        while ((int)q.sym.size() > _keep)
            q.sym.pop_front();
        q.t_last = now_s();
        q.n_period++;
        q.utc_ref = utc;
        q.id_ref = id;
    }
}

// The pilot at each scan step from the tracker's code phase, normalised by the step powers' sum
// so every satellite weighs the same; then the peak, once enough scans are in.
void GnssHalfSymbols::scan(const Pair& q, long long chip_lo,
                           long double arg, long double cps, double dop,
                           std::vector<std::complex<double>>& z,
                           std::vector<std::vector<cf>>& scratch) {
    const int lf = _bank->num_taps() * _fft_len;
    const int margin = (int)std::ceil((SCAN_HALF * SCAN_STEP) / (double)cps / _fft_len) + 1;
    const long double n_s = ((long double)chip_lo - arg) / cps;
    const long double n_e = ((long double)(chip_lo + _code_len) - arg) / cps;
    const long long h0 = (long long)std::floor(n_s / _fft_len) - 1 - margin;
    const int n_hops = (int)((long long)std::ceil((n_e + lf) / _fft_len) + 1 + margin - h0);
    if (gather(h0, n_hops, scratch) != 0)
        return;
    std::vector<const cf*> ptr;
    for (auto& row : scratch)
        ptr.push_back(row.data());
    const std::vector<int8_t>& code = _bank->full_code(q.pilot);
    std::vector<double> pw(2 * SCAN_HALF + 1);
    double sum = 0.0;
    for (int i = 0; i <= 2 * SCAN_HALF; ++i) {
        std::fill(z.begin(), z.end(), std::complex<double>(0.0, 0.0));
        const double a = (double)arg + (i - SCAN_HALF) * SCAN_STEP;
        _bank->hoprate_adjoint(q.filt, h0 * _fft_len, a, dop, n_hops, ptr, chip_lo, z);
        std::complex<double> c(0.0, 0.0);
        for (size_t j = 0; j < code.size(); ++j)
            c += (double)code[j] * z[j];
        pw[(size_t)i] = std::norm(c);
        sum += pw[(size_t)i];
    }
    if (!(sum > 0.0))
        return;
    std::lock_guard<std::mutex> lk(_m);
    for (int i = 0; i <= 2 * SCAN_HALF; ++i)
        _scan_pow[(size_t)i] += pw[(size_t)i] / sum;
    if (++_scan_n < _scan_min || !_auto_offset)
        return;
    const int k = (int)(std::max_element(_scan_pow.begin(), _scan_pow.end()) - _scan_pow.begin());
    double frac = 0.0;
    if (k > 0 && k < 2 * SCAN_HALF) {
        const double l = _scan_pow[(size_t)k - 1], m = _scan_pow[(size_t)k],
                     r = _scan_pow[(size_t)k + 1];
        const double den = l - 2.0 * m + r;
        if (den < 0.0)
            frac = 0.5 * (l - r) / den;
    }
    const double peak = (k - SCAN_HALF + frac) * SCAN_STEP;
    if (std::fabs(peak - _offset) > 0.05) {
        INFO("GnssHalfSymbols[{:s}]: code offset {:+.3f} chips (from {:+.3f}) after {:d} scans",
             unique_name, peak, _offset, _scan_n);
        _offset = peak;
    }
}

void GnssHalfSymbols::get_status_callback(kotekan::connectionInstance& conn) {
    struct Row {
        int prn, data_prn;
        float pilot_db;
        double snr_db, age_s, utc_ref;
        long long n_period, n_drop, n_skip, id_ref;
        std::string path;
        std::vector<Period> sym;
    };
    std::vector<Row> snap;
    const double now = now_s();
    double off;
    long long scan_n;
    nlohmann::json scan_db = nlohmann::json::array();
    {
        std::lock_guard<std::mutex> lk(_m);
        off = _offset;
        scan_n = _scan_n;
        const double top = *std::max_element(_scan_pow.begin(), _scan_pow.end());
        for (double v : _scan_pow)
            scan_db.push_back(top > 0.0 && v > 0.0 ? std::round(100.0 * std::log10(v / top)) / 10.0
                                                   : -99.0);
        for (const Pair& q : _pairs) {
            if (q.sym.empty())
                continue;
            // As NavSymbolTrack::snr_db.
            const double var = q.m2 - q.m1 * q.m1;
            const double snr = var > 0.0 && q.m1 > 0.0 ? 10.0 * std::log10(q.m1 * q.m1 / var) : 0.0;
            snap.push_back({q.prn, q.data_prn, q.snr_db, snr, now - q.t_last, q.utc_ref,
                            q.n_period, q.n_drop, q.n_skip, q.id_ref, q.path,
                            std::vector<Period>(q.sym.begin(), q.sym.end())});
        }
    }
    nlohmann::json rows = nlohmann::json::array();
    for (const Row& r : snap) {
        nlohmann::json sym = nlohmann::json::array();
        for (const Period& y : r.sym)
            sym.push_back({y.id, std::round((double)y.s0 * 100.0) / 100.0,
                           std::round((double)y.s1 * 100.0) / 100.0});
        rows.push_back({{"prn", r.prn},
                        {"data_prn", r.data_prn},
                        {"snr_db", std::round(r.snr_db * 10.0) / 10.0},
                        {"sym_s", _period_s / 2.0},
                        {"pilot_db", std::round((double)r.pilot_db * 10.0) / 10.0},
                        {"age_s", std::round(r.age_s * 10.0) / 10.0},
                        {"code_offset_chips", off},
                        {"scan_n", scan_n},
                        {"scan_db", scan_db},
                        {"n_period", r.n_period},
                        {"n_drop", r.n_drop},
                        {"n_skip", r.n_skip},
                        {"utc_ref", r.utc_ref},
                        {"id_ref", r.id_ref},
                        {"path", r.path},
                        {"sym", sym}});
    }
    conn.send_json_reply(rows);
}
