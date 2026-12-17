#include "GnssL6CskDespread.hpp"

#include "GnssChanMetadata.hpp" // for get_gnss_chan_metadata, metadata_is_gnss_chan
#include "StageFactory.hpp"     // for REGISTER_KOTEKAN_STAGE
#include "dspPfbPrototype.hpp"  // for window_from_string
#include "gnssLoSynth.hpp" // for lo_carrier_corr_hz
#include "gnssRecord.hpp"       // for record_stride, REC_*, RECORD_UTC_SLOT
#include "gnssSignal.hpp"       // for signal_by_name
#include "kotekanLogging.hpp"   // for FATAL_ERROR, INFO
#include "visUtil.hpp"          // for frameID

#include <algorithm> // for nth_element, min, max
#include <chrono>    // for milliseconds
#include <cmath>     // for floor, ceil, llround, log10, pow
#include <cstring>   // for memcpy
#include <ctime>     // for clock_gettime
#include <functional>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using cf = std::complex<float>;

REGISTER_KOTEKAN_STAGE(GnssL6CskDespread);

namespace {
constexpr int L6_CODE = 10230;         // chips of each code per 4 ms
constexpr int L6_SYM = 2 * L6_CODE;    // composite chips per 4 ms symbol
constexpr int N_ROT = 256;             // rotations N = 0..255
constexpr double SYM_S = 4e-3;
constexpr double SYNC_DB = 12.0; // a symbol votes on the epoch when it stands this far over the mean
constexpr int SYNC_VOTES = 40;   // votes per decision
// The interleave: strong symbols that test both parities vote on it, PARITY_VOTES per decision,
// and a share of PARITY_KEEP keeps it; a kept one is tested again every PARITY_CHECK symbols.
constexpr int PARITY_VOTES = 40;
constexpr double PARITY_KEEP = 0.9;
constexpr long long PARITY_CHECK = 16;
// QZSS light time to the ground, s: 0.12-0.135 for its geosynchronous orbits. A preamble's second
// is round(receive GPS time - this), so any value within +-0.3 s of the truth gives the same second.
constexpr double QZSS_LIGHT_S = 0.127;
constexpr long long SYM_PER_S = 250;
constexpr double PW_ALPHA = 0.02;
constexpr double L5_PER_L6_CHIP = 2.0; // 10.23 Mcps over 5.115 Mcps
constexpr double GPS_EPOCH_UNIX = 315964800.0; // 1980-01-06 in unix seconds
// Symbols go out this far behind the newest: the workers finish out of order. A missing one is
// waited for until OUT_WAIT behind the newest, then skipped (a gap in the stream).
constexpr long long OUT_LAG = 8;
constexpr long long OUT_WAIT = 64;
const int PREAMBLE[4] = {0x1A, 0xCF, 0xFC, 0x1D};

long long thread_cpu_ns() {
    timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

// A symbol's confidence from its peak's power over the mean of the other rotations (db) and the
// code's mean signal power over the same noise (s): correlate's power at each rotation is
// exponential on noise, and the symbol is the strongest of both parities' 2 N_ROT rotations, or
// of the kept parity's N_ROT.
uint8_t csk_conf(float db, double s, bool one_par) {
    const int rivals = (one_par ? 1 : 2) * N_ROT - 1;
    return gnss::nav_conf(gnss::csk_log_odds(std::pow(10.0, db / 10.0), s, rivals));
}

// IS-QZSS-L6 Table 3.2.2-1: the 20-stage register's initial state per PRN, octal.
const std::map<int, const char*> L6_INIT = {
    {193, "0255021"}, {194, "0327455"}, {195, "0531421"}, {196, "0615350"}, {197, "0635477"},
    {198, "1547457"}, {199, "1715254"}, {200, "1741247"}, {201, "2322713"}, {202, "2534561"},
    {203, "1142153"}, {204, "1723711"}, {205, "3672765"}, {206, "0030404"}, {207, "0000546"},
    {208, "1306224"}, {209, "3642512"}, {210, "0255043"}, {211, "2020075"}, {212, "3571777"}};

// The PRN's 10230-chip code as +-1 (0 -> +1). Fibonacci registers shifting toward the last
// stage with feedback into the first, the octal state's first bit in stage 20, output stage 20
// (~/gnss/fixtures/qzss_l6/l6code.py: all 20 published end states after 10229 shifts), XOR the
// 10-stage register from all ones.
std::vector<float> l6_code(int prn) {
    const long v = std::strtol(L6_INIT.at(prn), nullptr, 8);
    int a[20], b[10];
    for (int i = 0; i < 20; ++i)
        a[19 - i] = (int)((v >> (19 - i)) & 1); // reversed: the first octal bit into stage 20
    for (int i = 0; i < 10; ++i)
        b[i] = 1;
    std::vector<float> out((size_t)L6_CODE);
    for (int n = 0; n < L6_CODE; ++n) {
        const int bit = a[19] ^ b[9];
        out[(size_t)n] = bit ? -1.0f : 1.0f;
        const int fa = a[19] ^ a[18] ^ a[15] ^ a[13];
        const int fb = b[9] ^ b[8] ^ b[5] ^ b[4] ^ b[3] ^ b[2];
        for (int i = 19; i > 0; --i)
            a[i] = a[i - 1];
        a[0] = fa;
        for (int i = 9; i > 0; --i)
            b[i] = b[i - 1];
        b[0] = fb;
    }
    return out;
}
} // namespace

GnssL6CskDespread::GnssL6CskDespread(Config& config, const std::string& unique_name,
                                     bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssL6CskDespread::main_thread, this)) {
    _rec_buf = get_buffer("rec_buf");
    _rec_buf->register_consumer(unique_name);
    _chan_buf = get_buffer("chan_buf");
    _chan_buf->register_consumer(unique_name);
    if (!metadata_is_gnss_chan(_rec_buf) || !metadata_is_gnss_chan(_chan_buf))
        FATAL_ERROR("GnssL6CskDespread[{:s}]: rec_buf and chan_buf need a GnssChanMetadata pool",
                    unique_name);

    const std::string sig_name = config.get<std::string>(unique_name, "signal");
    const gnss::SignalDescriptor* sig = gnss::signal_by_name(sig_name);
    if (!sig)
        FATAL_ERROR("GnssL6CskDespread[{:s}]: unknown signal '{:s}'", unique_name, sig_name);
    _carrier = sig->carrier_hz;
    _l5_carrier = config.get_default<double>(unique_name, "l5_carrier_hz", 1176.45e6);
    const std::vector<int> prns = config.get<std::vector<int>>(unique_name, "prns");
    _n_prn = (int)prns.size();
    _n_elem = config.get_default<int>(unique_name, "n_elements", 0);
    _fft_len = config.get<int>(unique_name, "fft_length");
    _fs = config.get<double>(unique_name, "sample_rate");
    _rec_samples = (long long)config.get<int>(unique_name, "hops_per_record") * _fft_len;
    _min_snr = config.get_default<double>(unique_name, "min_snr_db", 6.0);
    _n_workers = std::max(1, config.get_default<int>(unique_name, "n_workers", 2));
    _keep = std::max(1, config.get_default<int>(unique_name, "symbol_export", 1000));
    _max_queue = 256;
    _gps_minus_utc = config.get_default<double>(unique_name, "gps_minus_utc_s", 18.0);
    _min_out_db = config.get_default<double>(unique_name, "min_out_db", 10.0);
    _min_out_hyst_db = config.get_default<double>(unique_name, "min_out_hyst_db", 0.5);
    if (_min_out_hyst_db < 0.0)
        FATAL_ERROR("GnssL6CskDespread[{:s}]: min_out_hyst_db must be >= 0", unique_name);
    if (config.exists(unique_name, "out_d_buf") != config.exists(unique_name, "out_e_buf"))
        FATAL_ERROR("GnssL6CskDespread[{:s}]: out_d_buf and out_e_buf go together", unique_name);
    if (config.exists(unique_name, "out_d_buf")) {
        _out_d_buf = get_buffer("out_d_buf");
        _out_e_buf = get_buffer("out_e_buf");
        for (Buffer* b : {_out_d_buf, _out_e_buf}) {
            b->register_producer(unique_name);
            if ((size_t)b->frame_size < gnss::nav_sym_frame_bytes(1))
                FATAL_ERROR("GnssL6CskDespread[{:s}]: out_d_buf and out_e_buf frames under {:d} B",
                            unique_name, gnss::nav_sym_frame_bytes(1));
        }
    }
    const int ring_frames = std::max(4, config.get_default<int>(unique_name, "ring_frames", 16));

    const std::vector<int> col_ids = config.get<std::vector<int>>(unique_name, "channel_ids");
    _n_cols = (int)col_ids.size();
    _want = config.get<std::vector<int>>(unique_name, "csk_channels");
    for (int ch : _want) {
        const auto it = std::find(col_ids.begin(), col_ids.end(), ch);
        if (it == col_ids.end())
            FATAL_ERROR("GnssL6CskDespread[{:s}]: csk channel {:d} is not in channel_ids",
                        unique_name, ch);
        _cols.push_back((int)(it - col_ids.begin()));
    }

    const std::string win = config.get_default<std::string>(unique_name, "pfb_window", "hamming");
    const bool iq = config.get_default<std::string>(unique_name, "input_type", "real") != "real";
    try {
        const gnss::Channelization chz{
            _fs,
            config.get<int>(unique_name, "spectrum_length"),
            config.get_default<int>(unique_name, "num_taps", 4),
            dsp::window_from_string(win),
            iq,
            config.get_default<bool>(unique_name, "pfb_time_order", false)};
        // Only the bank's chip grid and carrier are used (the adjoint), so any PRN of the
        // descriptor's family stands in for the L6 codes.
        _bank = std::make_unique<gnss::ChannelizedReplicaBank>(
            *sig, chz,
            config.get<double>(unique_name, "f_offset")
                + gnss::lo_carrier_corr_hz(config, unique_name),
            std::vector<int>{1});
    } catch (const std::exception& e) {
        FATAL_ERROR("GnssL6CskDespread[{:s}]: {:s}", unique_name, e.what());
        return;
    }
    if (_bank->comb_mult() != 1 || _bank->fft_len() != _fft_len)
        FATAL_ERROR("GnssL6CskDespread[{:s}]: the bank's hop ({:d}) or comb ({:d}) does not match",
                    unique_name, _bank->fft_len(), _bank->comb_mult());
    if (std::fabs(_bank->eff_chip_rate() - 5.115e6) > 1.0)
        FATAL_ERROR("GnssL6CskDespread[{:s}]: the bank chips at {:.0f}/s, not L6's 5.115e6",
                    unique_name, _bank->eff_chip_rate());

    // FFT of each code; a symbol's parity sequence is correlated against them.
    fftwf_complex* a = fftwf_alloc_complex(L6_CODE);
    fftwf_complex* bb = fftwf_alloc_complex(L6_CODE);
    _fwd = fftwf_plan_dft_1d(L6_CODE, a, bb, FFTW_FORWARD, FFTW_ESTIMATE);
    _inv = fftwf_plan_dft_1d(L6_CODE, a, bb, FFTW_BACKWARD, FFTW_ESTIMATE);
    for (const auto& t : config.get<std::vector<std::vector<int>>>(unique_name, "l6_prns")) {
        if (t.size() != 3 || !L6_INIT.count(t[1]) || !L6_INIT.count(t[2]))
            FATAL_ERROR("GnssL6CskDespread[{:s}]: l6_prns entries are [l5_prn, d_prn, e_prn], "
                        "codes 193..212",
                        unique_name);
        std::array<int, 2> idx;
        for (int k = 0; k < 2; ++k) {
            const auto code = l6_code(t[1 + k]);
            for (int j = 0; j < L6_CODE; ++j) {
                a[j][0] = code[(size_t)j];
                a[j][1] = 0.0f;
            }
            fftwf_execute_dft(_fwd, a, bb);
            std::vector<cf> f((size_t)L6_CODE);
            for (int j = 0; j < L6_CODE; ++j)
                f[(size_t)j] = cf(bb[j][0], bb[j][1]);
            idx[(size_t)k] = (int)_code_fft.size();
            _code_fft.push_back(std::move(f));
            _code_prn.push_back(t[1 + k]);
        }
        _l6[t[0]] = idx;
    }
    fftwf_free(a);
    fftwf_free(bb);

    const size_t need = (size_t)_n_prn * gnss::record_stride(_n_elem) * sizeof(float);
    if ((size_t)_rec_buf->frame_size < need)
        FATAL_ERROR("GnssL6CskDespread[{:s}]: record frames under {:d} B", unique_name, need);

    _ring.resize((size_t)ring_frames);
    _slots.resize((size_t)_n_prn);
    _pw_avg.assign((size_t)_n_prn, 0.0);
    _pw_prn.assign((size_t)_n_prn, 0);
    _queues.resize((size_t)_n_workers);
    INFO("GnssL6CskDespread[{:s}]: {:d} L5 slots, {:d} L6 satellites, channels {:d}..{:d}, "
         "{:d} workers",
         unique_name, _n_prn, (int)_l6.size(), _want.front(), _want.back(), _n_workers);

    kotekan::restServer::instance().register_get_callback(
        unique_name + "/get_status",
        std::bind(&GnssL6CskDespread::get_status_callback, this, std::placeholders::_1));
    kotekan::restServer::instance().register_post_callback(
        unique_name + "/capture", std::bind(&GnssL6CskDespread::capture_callback, this,
                                            std::placeholders::_1, std::placeholders::_2));
}

GnssL6CskDespread::~GnssL6CskDespread() {
    kotekan::restServer::instance().remove_get_callback(unique_name + "/get_status");
    kotekan::restServer::instance().remove_json_callback(unique_name + "/capture");
    for (Slot& s : _slots)
        if (s.cap)
            fclose(s.cap);
    if (_fwd)
        fftwf_destroy_plan(_fwd);
    if (_inv)
        fftwf_destroy_plan(_inv);
}

void GnssL6CskDespread::main_thread() {
    _chan_th = std::thread(&GnssL6CskDespread::chan_thread, this);
    for (int w = 0; w < _n_workers; ++w)
        _workers.emplace_back(&GnssL6CskDespread::worker, this, w);

    frameID rec_id(_rec_buf);
    auto t_log = std::chrono::steady_clock::now();
    while (!stop_thread) {
        const uint8_t* rec = _rec_buf->wait_for_full_frame(unique_name, rec_id);
        if (rec == nullptr)
            break;
        push_record((const float*)rec, get_gnss_chan_metadata(_rec_buf, rec_id)->sample_seq);
        _rec_buf->mark_frame_empty(unique_name, rec_id++);
        if (_out_d_buf)
            send_symbols();
        const auto now = std::chrono::steady_clock::now();
        if (now - t_log >= std::chrono::seconds(60)) {
            const double s = std::chrono::duration<double>(now - t_log).count();
            t_log = now;
            const long long n = _n_timed.exchange(0);
            const double per = n > 0 ? 1e-6 / (double)n : 0.0;
            INFO("GnssL6CskDespread[{:s}]: workers' CPU {:.2f} cores; per symbol ({:d} in {:.0f} s) "
                 "gather {:.3f} ms, adjoint {:.3f} ms, correlations {:.3f} ms, rest {:.3f} ms",
                 unique_name, 1e-9 * (double)_cpu_batch.exchange(0) / s, n, s,
                 (double)_cpu_gather.exchange(0) * per, (double)_cpu_adjoint.exchange(0) * per,
                 (double)_cpu_corr.exchange(0) * per, (double)_cpu_rest.exchange(0) * per);
        }
    }
    {
        std::lock_guard<std::mutex> lk(_q_m);
        _q_cv.notify_all();
    }
    for (auto& t : _workers)
        t.join();
    _chan_th.join();
}

void GnssL6CskDespread::chan_thread() {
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

int GnssL6CskDespread::gather(long long h0, int n, std::vector<std::vector<cf>>& out) {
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

void GnssL6CskDespread::push_record(const float* rec, long long wstart) {
    const int stride = gnss::record_stride(_n_elem);
    auto b = std::make_shared<RecordBatch>();
    b->wstart = wstart;
    b->prn.resize((size_t)_n_prn);
    b->dop.resize((size_t)_n_prn);
    b->arg.resize((size_t)_n_prn);
    b->utc.resize((size_t)_n_prn);
    b->active.assign((size_t)_n_prn, 0);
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
    // The bar is the median slot's power: with fewer than three slots reporting (the L5 chain
    // cycling its dark probes, or slots unseeded), keep the last one rather than stop.
    if (pw.size() >= 3) {
        std::nth_element(pw.begin(), pw.begin() + (long)pw.size() / 2, pw.end());
        _bar = pw[pw.size() / 2] * std::pow(10.0, _min_snr / 10.0);
    }
    if (_bar <= 0.0)
        return;
    const double bar = _bar;
    bool any = false;
    for (int p = 0; p < _n_prn; ++p)
        if (_l6.count(b->prn[(size_t)p]) && _pw_avg[(size_t)p] > bar) {
            b->active[(size_t)p] = 1;
            any = true;
        }
    {
        std::lock_guard<std::mutex> lk(_m);
        for (int p = 0; p < _n_prn; ++p)
            _slots[(size_t)p].live = b->active[(size_t)p];
    }
    if (!any)
        return;
    std::lock_guard<std::mutex> lk(_q_m);
    for (int w = 0; w < _n_workers; ++w) {
        auto& q = _queues[(size_t)w];
        if ((int)q.size() >= _max_queue) {
            q.pop_front();
            std::lock_guard<std::mutex> ok(_m);
            for (int p = w; p < _n_prn; p += _n_workers)
                if (b->active[(size_t)p])
                    _slots[(size_t)p].n_drop++;
        }
        q.push_back(b);
    }
    _q_cv.notify_all();
}

void GnssL6CskDespread::worker(int w) {
    std::vector<std::complex<double>> z((size_t)L6_SYM);
    std::vector<std::vector<cf>> scratch;
    Work wk;
    wk.w = w;
    wk.filt.resize((size_t)_n_prn);
    wk.filt_dop.assign((size_t)_n_prn, 1e30);
    wk.last_n.assign((size_t)_n_prn, -1e30L);
    wk.in = fftwf_alloc_complex(L6_CODE);
    wk.out = fftwf_alloc_complex(L6_CODE);
    wk.spec = fftwf_alloc_complex(L6_CODE);
    while (true) {
        std::shared_ptr<const RecordBatch> b;
        {
            std::unique_lock<std::mutex> lk(_q_m);
            _q_cv.wait(lk, [&] { return stop_thread || !_queues[(size_t)w].empty(); });
            if (stop_thread)
                break;
            b = _queues[(size_t)w].front();
            _queues[(size_t)w].pop_front();
        }
        const long long t_batch = thread_cpu_ns();
        // Every worker takes every slot, and of each slot the symbols S with S % n_workers == w,
        // so one bright satellite is spread over all of them.
        for (int p = 0; p < _n_prn; ++p) {
            Slot& s = _slots[(size_t)p];
            {
                std::lock_guard<std::mutex> lk(_m);
                if (b->prn[(size_t)p] != s.prn) {
                    if (s.cap)
                        fclose(s.cap);
                    s = Slot();
                    s.prn = b->prn[(size_t)p];
                    const auto it = _l6.find(s.prn);
                    if (it != _l6.end()) {
                        s.d = it->second[0];
                        s.e = it->second[1];
                    }
                }
            }
            if (wk.slot_prn.size() != (size_t)_n_prn)
                wk.slot_prn.assign((size_t)_n_prn, 0);
            if (wk.slot_prn[(size_t)p] != b->prn[(size_t)p]) {
                wk.slot_prn[(size_t)p] = b->prn[(size_t)p];
                wk.filt_dop[(size_t)p] = 1e30;
                wk.last_n[(size_t)p] = -1e30L;
            }
            if (b->active[(size_t)p] && s.d >= 0)
                despread(s, *b, p, z, scratch, wk);
        }
        _cpu_batch += thread_cpu_ns() - t_batch;
    }
    fftwf_free(wk.in);
    fftwf_free(wk.out);
    fftwf_free(wk.spec);
}

// |sum_j c[(j + N) mod L] z_par[j]|^2 for N = 0..255, by one FFT pair: with y = conj(z_par),
// the sum is conj(IFFT(C . conj(Y))[N]). Y is the parity's, for both codes.
void GnssL6CskDespread::spectrum(const std::vector<std::complex<double>>& z, int parity,
                                 Work& wk) const {
    for (int j = 0; j < L6_CODE; ++j) {
        const std::complex<double>& v = z[(size_t)(2 * j + parity)];
        wk.in[j][0] = (float)v.real();
        wk.in[j][1] = (float)-v.imag();
    }
    fftwf_execute_dft(_fwd, wk.in, wk.spec);
}

void GnssL6CskDespread::correlate(int ci, Work& wk, int& n_best, double& db,
                                  int& n_global) const {
    const std::vector<cf>& c = _code_fft[(size_t)ci];
    for (int k = 0; k < L6_CODE; ++k) {
        const cf y(wk.spec[k][0], -wk.spec[k][1]); // conj(Y)
        const cf p = c[(size_t)k] * y;
        wk.in[k][0] = p.real();
        wk.in[k][1] = p.imag();
    }
    fftwf_execute_dft(_inv, wk.in, wk.out);
    double best = -1.0, total = 0.0;
    n_best = 0;
    for (int n = 0; n < N_ROT; ++n) {
        const double v = (double)wk.out[n][0] * wk.out[n][0] + (double)wk.out[n][1] * wk.out[n][1];
        total += v;
        if (v > best) {
            best = v;
            n_best = n;
        }
    }
    const double noise = std::max((total - best) / (N_ROT - 1), 1e-30);
    db = 10.0 * std::log10(std::max(best, 1e-30) / noise);
    // The peak over every lag: outside 0..255 (near L6_CODE) means the rotation runs the other way.
    double gbest = -1.0;
    n_global = 0;
    for (int n = 0; n < L6_CODE; ++n) {
        const double v = (double)wk.out[n][0] * wk.out[n][0] + (double)wk.out[n][1] * wk.out[n][1];
        if (v > gbest) {
            gbest = v;
            n_global = n;
        }
    }
}

// The 4 ms symbols whose middle chip falls in this record, under this record's L5 model mapped
// to L6.
void GnssL6CskDespread::despread(Slot& s, const RecordBatch& b, int p,
                                 std::vector<std::complex<double>>& z,
                                 std::vector<std::vector<cf>>& scratch, Work& wk) {
    const double dop = b.dop[(size_t)p] * _carrier / _l5_carrier;
    if (std::fabs(dop - wk.filt_dop[(size_t)p]) > 25.0) {
        wk.filt[(size_t)p] = _bank->hoprate_filter(_want, dop, -1);
        wk.filt_dop[(size_t)p] = dop;
    }
    const long double cps = (long double)_bank->eff_chip_rate() / (long double)_fs
                            * (1.0L + (long double)_bank->code_doppler_sign * dop / _carrier);
    const long double arg = (long double)b.arg[(size_t)p] / L5_PER_L6_CHIP;
    const long double c_lo = arg + (long double)b.wstart * cps;
    const long double c_hi = arg + (long double)(b.wstart + _rec_samples) * cps;
    const int lf = _bank->num_taps() * _fft_len;
    const long double sym_samples = (long double)SYM_S * (long double)_fs;

    for (long long S = (long long)std::floor((c_lo - L6_SYM) / L6_SYM);; ++S) {
        const long double mid = (long double)S * L6_SYM + L6_SYM / 2;
        if (mid >= c_hi)
            break;
        if (mid < c_lo)
            continue;
        if (((S % _n_workers) + _n_workers) % _n_workers != wk.w)
            continue;
        int ms_off, lock;
        {
            std::lock_guard<std::mutex> lk(_m);
            ms_off = s.ms_off;
            lock = s.par_lock;
        }
        // The symbol epoch within the 4 ms grid, found from the data (ms_off, below).
        const long long chip_lo = S * L6_SYM + (long long)ms_off * (L6_SYM / 4);
        const long double n_s = ((long double)chip_lo - arg) / cps;
        const long double n_e = ((long double)(chip_lo + L6_SYM) - arg) / cps;
        // Already despread under an earlier record's model (by this worker).
        if (n_s < wk.last_n[(size_t)p] + sym_samples / 2)
            continue;
        const long long h0 = (long long)std::floor(n_s / _fft_len) - 1;
        const int n_hops = (int)((long long)std::ceil((n_e + lf) / _fft_len) + 1 - h0);
        const long long t0 = thread_cpu_ns();
        int got = gather(h0, n_hops, scratch);
        for (int tries = 0; got > 0 && tries < 10 && !stop_thread; ++tries) {
            std::unique_lock<std::mutex> lk(_new_m);
            _new_cv.wait_for(lk, std::chrono::milliseconds(10));
            lk.unlock();
            got = gather(h0, n_hops, scratch);
        }
        if (got != 0)
            continue;
        std::vector<const cf*> ptr;
        for (auto& row : scratch)
            ptr.push_back(row.data());
        const long long t1 = thread_cpu_ns();
        std::fill(z.begin(), z.end(), std::complex<double>(0.0, 0.0));
        _bank->hoprate_adjoint(wk.filt[(size_t)p], h0 * _fft_len, (double)arg, dop, n_hops, ptr,
                               chip_lo, z);
        wk.last_n[(size_t)p] = n_s;
        const long long id = std::llround(n_s / sym_samples);
        const double utc = b.utc[(size_t)p] + (double)((n_s - (long double)b.wstart) / _fs);

        // Each code against both parities: the stronger fixes the interleave for this symbol.
        // A kept interleave puts code D on its parity and code E on the other.
        int nd[2], ne[2], gd[2], ge[2];
        double dd[2], de[2];
        const long long t2 = thread_cpu_ns();
        const bool one_par = lock >= 0 && id % PARITY_CHECK != 0;
        int pd, pe;
        if (one_par) {
            pd = lock;
            pe = 1 - lock;
            spectrum(z, pd, wk);
            correlate(s.d, wk, nd[pd], dd[pd], gd[pd]);
            spectrum(z, pe, wk);
            correlate(s.e, wk, ne[pe], de[pe], ge[pe]);
        } else {
            for (int par = 0; par < 2; ++par) {
                spectrum(z, par, wk);
                correlate(s.d, wk, nd[par], dd[par], gd[par]);
                correlate(s.e, wk, ne[par], de[par], ge[par]);
            }
            pd = dd[0] >= dd[1] ? 0 : 1;
            pe = de[0] >= de[1] ? 0 : 1;
        }
        Symbol sym{id, nd[pd], ne[pe], (float)dd[pd], (float)de[pe], one_par};
        const long long t3 = thread_cpu_ns();
        _cpu_gather += t1 - t0;
        _cpu_adjoint += t2 - t1;
        _cpu_corr += t3 - t2;
        _n_timed++;

        std::lock_guard<std::mutex> lk(_m);
        if (s.cap) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
                    .count()
                > s.cap_until) {
                fclose(s.cap);
                s.cap = nullptr;
                INFO("GnssL6CskDespread[{:s}]: capture of L5 PRN {:d} done", unique_name, s.prn);
            } else {
                // per symbol: int64 id, float64 utc, float64 L6 Doppler, int64 chip_lo, float64
                // L6 argument, then the 20460 composite chip outputs as complex64
                std::vector<std::complex<float>> zf(z.begin(), z.end());
                const double a6 = (double)arg;
                fwrite(&id, sizeof(id), 1, s.cap);
                fwrite(&utc, sizeof(utc), 1, s.cap);
                fwrite(&dop, sizeof(dop), 1, s.cap);
                fwrite(&chip_lo, sizeof(chip_lo), 1, s.cap);
                fwrite(&a6, sizeof(a6), 1, s.cap);
                fwrite(zf.data(), sizeof(std::complex<float>), zf.size(), s.cap);
            }
        }
        s.par_d[pd]++;
        if (gd[pd] < N_ROT)
            s.peak_in++;
        else if (gd[pd] >= L6_CODE - N_ROT)
            s.peak_mirror++;
        // Symbol sync: a window starting d ms after the symbol's first chip puts a strong peak at
        // lag ~2557.5 d + N. Vote over the strong symbols; a clear majority for d != 0 moves the
        // grid back by d ms (forward by 4 - d).
        const double gdb = std::max(dd[pd], de[pe]);
        if (!one_par && gdb > SYNC_DB && pe == 1 - pd) {
            s.par_votes[(size_t)pd]++;
            const int n = s.par_votes[0] + s.par_votes[1];
            if (n >= PARITY_VOTES) {
                const int best = s.par_votes[1] > s.par_votes[0] ? 1 : 0;
                const int keep = s.par_votes[(size_t)best] >= PARITY_KEEP * n ? best : -1;
                if (keep != s.par_lock)
                    INFO("GnssL6CskDespread[{:s}]: L5 PRN {:d}: interleave {:s} ({:d} of {:d} "
                         "votes for code D on the {:s} chips)",
                         unique_name, s.prn, keep >= 0 ? "kept" : "tested on every symbol",
                         s.par_votes[(size_t)best], n, best == 0 ? "even" : "odd");
                s.par_lock = keep;
                s.par_votes = {0, 0};
            }
        }
        if (gdb > SYNC_DB) {
            const int g = dd[pd] >= de[pe] ? gd[pd] : ge[pe];
            const int d = (int)std::floor(g / (L6_CODE / 4.0)) % 4;
            s.votes[(size_t)d]++;
            s.n_votes++;
            if (s.n_votes >= SYNC_VOTES) {
                int best = 0;
                for (int k = 1; k < 4; ++k)
                    if (s.votes[(size_t)k] > s.votes[(size_t)best])
                        best = k;
                if (best != 0 && s.votes[(size_t)best] * 2 > s.n_votes) {
                    s.ms_off = (s.ms_off + 4 - best) % 4;
                    s.n_sync++;
                    s.par_lock = -1; // an odd move swaps the parities
                    s.par_votes = {0, 0};
                    INFO("GnssL6CskDespread[{:s}]: L5 PRN {:d}: symbol epoch moved {:d} ms ({:d} of {:d} "
                         "votes), now {:d} ms into the grid",
                         unique_name, s.prn, best, s.votes[(size_t)best], s.n_votes, s.ms_off);
                }
                s.votes = {0, 0, 0, 0};
                s.n_votes = 0;
            }
        }
        s.sym[id] = sym;
        while ((int)s.sym.size() > _keep)
            s.sym.erase(s.sym.begin());
        s.n_sym++;
        s.snr_d += 0.02 * (sym.db_d - s.snr_d);
        s.snr_e += 0.02 * (sym.db_e - s.snr_e);
        if (id >= s.id_ref) {
            s.utc_ref = utc;
            s.id_ref = id;
        }
        // The preamble windows this symbol completes: workers finish out of order, so a
        // window is checked when its last member arrives, once.
        for (long long st = id - 3; st <= id; ++st) {
            bool all = true, pre_d = true, pre_e = true;
            for (int i = 0; i < 4 && all; ++i) {
                const auto it = s.sym.find(st + i);
                if (it == s.sym.end()) {
                    all = false;
                    break;
                }
                pre_d = pre_d && it->second.n_d == PREAMBLE[i];
                pre_e = pre_e && it->second.n_e == PREAMBLE[i];
            }
            if (all) {
                s.pre_d += pre_d;
                s.pre_e += pre_e;
                if (pre_d || pre_e)
                    anchor(s, st);
            }
        }
        _cpu_rest += thread_cpu_ns() - t3;
    }
}

void GnssL6CskDespread::get_status_callback(kotekan::connectionInstance& conn) {
    nlohmann::json rows = nlohmann::json::array();
    std::lock_guard<std::mutex> lk(_m);
    for (const Slot& s : _slots) {
        if (s.prn <= 0 || s.d < 0 || s.sym.empty())
            continue;
        nlohmann::json sym = nlohmann::json::array();
        for (const auto& kv : s.sym) {
            const Symbol& y = kv.second;
            sym.push_back({y.id, y.n_d, std::round((double)y.db_d * 10.0) / 10.0, y.n_e,
                           std::round((double)y.db_e * 10.0) / 10.0});
        }
        rows.push_back({{"l5_prn", s.prn},
                        {"d_prn", _code_prn[(size_t)s.d]},
                        {"e_prn", _code_prn[(size_t)s.e]},
                        {"snr_db_d", s.snr_d},
                        {"snr_db_e", s.snr_e},
                        {"out_d", s.out_d},
                        {"out_e", s.out_e},
                        {"live", s.live},
                        {"n_sym", s.n_sym},
                        {"n_drop", s.n_drop},
                        {"preambles_d", s.pre_d},
                        {"preambles_e", s.pre_e},
                        {"parity_d_even", s.par_d[0]},
                        {"parity_d_odd", s.par_d[1]},
                        {"parity_lock", s.par_lock},
                        {"peak_d_in_0_255", s.peak_in},
                        {"peak_d_mirrored", s.peak_mirror},
                        {"ms_off", s.ms_off},
                        {"sv_ok", s.sv_ok},
                        {"sv_off", s.sv_off},
                        {"n_anchor", s.n_anchor},
                        {"n_anchor_moved", s.n_anchor_moved},
                        {"n_sync", s.n_sync},
                        {"utc_ref", s.utc_ref},
                        {"id_ref", s.id_ref},
                        {"sym", sym}});
    }
    conn.send_json_reply(rows);
}

void GnssL6CskDespread::capture_callback(kotekan::connectionInstance& conn, nlohmann::json& body) {
    int prn;
    double seconds;
    std::string path;
    try {
        prn = body.at("prn").get<int>();
        seconds = body.at("seconds").get<double>();
        path = body.at("path").get<std::string>();
    } catch (const std::exception& e) {
        conn.send_error(std::string("capture wants {prn (L5), seconds, path}: ") + e.what(),
                        kotekan::HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    std::lock_guard<std::mutex> lk(_m);
    for (Slot& s : _slots) {
        if (s.prn != prn || s.d < 0)
            continue;
        if (s.cap)
            fclose(s.cap);
        s.cap = fopen(path.c_str(), "wb");
        if (!s.cap) {
            conn.send_error("cannot open " + path, kotekan::HTTP_RESPONSE::BAD_REQUEST);
            return;
        }
        s.cap_until = std::chrono::duration<double>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count()
                      + seconds;
        INFO("GnssL6CskDespread[{:s}]: capturing L5 PRN {:d} for {:g} s to {:s}", unique_name, prn,
             seconds, path);
        conn.send_empty_reply(kotekan::HTTP_RESPONSE::OK);
        return;
    }
    conn.send_error("L5 PRN " + std::to_string(prn) + " is in no L6 slot",
                    kotekan::HTTP_RESPONSE::BAD_REQUEST);
}

// A preamble starts symbol `st`, the first of a QZSST second: the satellite-time index there is
// that second times 250, so sv = id + sv_off for the slot's symbols. Every later preamble checks
// it; one that disagrees (the symbol sync moved the grid, or the stream restarted) re-anchors.
void GnssL6CskDespread::anchor(Slot& s, long long st) {
    const double utc_st = s.utc_ref + (double)(st - s.id_ref) * SYM_S;
    const long long sec = std::llround(utc_st - GPS_EPOCH_UNIX + _gps_minus_utc - QZSS_LIGHT_S);
    const long long off = sec * SYM_PER_S - st;
    s.n_anchor++;
    if (s.sv_ok && off == s.sv_off)
        return;
    if (s.sv_ok)
        s.n_anchor_moved++;
    s.sv_off = off;
    s.sv_ok = true;
    INFO("GnssL6CskDespread[{:s}]: L5 PRN {:d}: symbol {:d} opens GPS second {:d} (sv = id + {:d})",
         unique_name, s.prn, st, sec, off);
}

void GnssL6CskDespread::send_symbols() {
    std::vector<gnss::NavSymRow> rows_d, rows_e;
    const double now = current_time();
    {
        std::lock_guard<std::mutex> lk(_m);
        for (Slot& s : _slots) {
            if (s.d < 0 || !s.sv_ok || s.sym.empty())
                continue;
            // A slot the records no longer despread has no stragglers to wait for.
            const long long last = s.live ? s.id_ref - OUT_LAG : s.id_ref;
            long long id = std::max(s.next_out, s.sym.begin()->first);
            s.out_d = gnss::nav_out_gate(s.out_d, s.snr_d, _min_out_db, _min_out_hyst_db);
            s.out_e = gnss::nav_out_gate(s.out_e, s.snr_e, _min_out_db, _min_out_hyst_db);
            const bool on_d = s.out_d, on_e = s.out_e;
            // Each code's mean signal power over the noise: a symbol's peak holds the signal and
            // one noise power, and snr_d and snr_e average the peaks in dB.
            const double sig_d = std::max(0.0, std::pow(10.0, s.snr_d / 10.0) - 1.0);
            const double sig_e = std::max(0.0, std::pow(10.0, s.snr_e / 10.0) - 1.0);
            gnss::NavSymRow rd{}, re{};
            for (; id <= last; ++id) {
                const auto it = s.sym.find(id);
                // A straggler: wait for it while it is young, else leave a gap.
                if (it == s.sym.end() && s.live && id > s.id_ref - OUT_WAIT)
                    break;
                // A row holds consecutive symbols; a missing one ends it.
                if (it == s.sym.end() || rd.n == gnss::NAV_SYM_MAX) {
                    if (rd.n > 0 && on_d)
                        rows_d.push_back(rd);
                    if (re.n > 0 && on_e)
                        rows_e.push_back(re);
                    rd = gnss::NavSymRow{};
                    re = gnss::NavSymRow{};
                    if (it == s.sym.end())
                        continue;
                }
                if (rd.n == 0) {
                    rd.prn = _code_prn[(size_t)s.d];
                    re.prn = _code_prn[(size_t)s.e];
                    rd.first = re.first = id + s.sv_off;
                    rd.stream_id = re.stream_id = s.sv_off;
                    // the sender labels symbol k as t0 + k sym_dt
                    rd.t0 = re.t0 = s.utc_ref - (double)(s.id_ref + s.sv_off) * SYM_S;
                    rd.sym_dt = re.sym_dt = SYM_S;
                    rd.t_dec = re.t_dec = now;
                }
                rd.value[rd.n] = (uint8_t)it->second.n_d;
                re.value[re.n] = (uint8_t)it->second.n_e;
                rd.conf[rd.n++] = csk_conf(it->second.db_d, sig_d, it->second.one_par);
                re.conf[re.n++] = csk_conf(it->second.db_e, sig_e, it->second.one_par);
            }
            if (rd.n > 0 && on_d)
                rows_d.push_back(rd);
            if (re.n > 0 && on_e)
                rows_e.push_back(re);
            s.next_out = id;
        }
    }
    write_rows(_out_d_buf, _out_d_frame, rows_d);
    write_rows(_out_e_buf, _out_e_frame, rows_e);
}

void GnssL6CskDespread::write_rows(Buffer* buf, int& frame,
                                   const std::vector<gnss::NavSymRow>& rows) {
    const size_t cap = (buf->frame_size - 8) / sizeof(gnss::NavSymRow);
    for (size_t r0 = 0; r0 < rows.size(); r0 += cap) {
        const size_t n = std::min(cap, rows.size() - r0);
        if (!buf->is_frame_empty(frame)) {
            if (_n_out_dropped++ % 1000 == 0)
                WARN("GnssL6CskDespread[{:s}]: {:s} full, {:d} frame(s) of symbols dropped",
                     unique_name, buf->buffer_name, _n_out_dropped);
            continue;
        }
        uint8_t* out = buf->wait_for_empty_frame(unique_name, frame);
        if (out == nullptr)
            return;
        const int32_t n_rows = (int32_t)n;
        std::memset(out, 0, 8);
        std::memcpy(out, &n_rows, sizeof(n_rows));
        std::memcpy(out + 8, rows.data() + r0, n * sizeof(gnss::NavSymRow));
        buf->mark_frame_full(unique_name, frame);
        frame = (frame + 1) % buf->num_frames;
    }
}
