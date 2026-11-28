#include "BasebandBeamformer.hpp"

#include "BasebandMetadata.hpp"   // for BasebandMetadata
#include "SingleBeamMetadata.hpp" // for SingleBeamMetadata
#include "StageFactory.hpp"       // for REGISTER_KOTEKAN_STAGE
#include "apparentPosition.hpp"   // for cirs_from_j2000, local_earth_rotation_angle
#include "kotekanLogging.hpp"     // for INFO, WARN, ERROR, DEBUG, FATAL_ERROR
#include "visUtil.hpp"            // for frameID, modulo

#include "fmt.hpp" // for format

#include <algorithm>              // for sort, min, max, nth_element
#include <chrono>                 // for steady_clock, duration
#include <cmath>                  // for cos, sin, NAN, sqrt, fabs
#include <cstdio>                 // for FILE, fopen, fread, fclose
#include <cstring>                // for memcpy
#include <ctime>                  // for tm, timegm, strptime
#include <exception>              // for exception
#include <filesystem>             // for directory_iterator, path
#include <functional>             // for bind, placeholders
#include <highfive/H5DataSet.hpp> // for DataSet
#include <highfive/H5File.hpp>    // for File
#include <numeric>                // for accumulate
#include <stdexcept>              // for runtime_error
#include <utility>                // for move, pair

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::connectionInstance;
using kotekan::HTTP_RESPONSE;
using kotekan::restServer;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(BasebandBeamformer);

namespace {

constexpr double DELTA_TIME_S = 2.56e-6; // one FPGA sample
constexpr double FREQ0_MHZ = 800.0;
constexpr double DFREQ_MHZ = -400.0 / 1024;
constexpr double DEG = M_PI / 180.0;
constexpr int NFREQ = 1024;

double monotonic() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// Unix time in a daily gain file's name: gain_YYYYmmddTHHMMSS..., or -1.
double gain_file_time(const std::string& name) {
    if (name.size() < 20 || name.compare(0, 5, "gain_") != 0)
        return -1;
    std::tm tm = {};
    if (strptime(name.substr(5, 15).c_str(), "%Y%m%dT%H%M%S", &tm) == nullptr)
        return -1;
    return static_cast<double>(timegm(&tm));
}

/// numpy-style population standard deviation, mean and median of a series.
void series_stats(std::vector<double> v, double& mean, double& std, double& median) {
    const double n = static_cast<double>(v.size());
    mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
    double ss = 0;
    for (double x : v)
        ss += (x - mean) * (x - mean);
    std = std::sqrt(ss / n);
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    median = v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

} // namespace


BasebandBeamformer::BasebandBeamformer(Config& config, const std::string& unique_name,
                                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&BasebandBeamformer::main_thread, this)),
    _num_elements(config.get<uint32_t>(unique_name, "num_elements")),
    _samples_per_frame(config.get<uint32_t>(unique_name, "samples_per_data_set")),
    _max_samples(config.get<int64_t>(unique_name, "max_samples")),
    _gains_dir(config.get_default<std::string>(unique_name, "gains_dir", "")),
    _gain_file(config.get_default<std::string>(unique_name, "gain_file", "")),
    _num_threads(config.get_default<uint32_t>(unique_name, "num_threads", 4)),
    _event_wait(config.get_default<double>(unique_name, "event_wait", 60.0)),
    _idle_timeout(config.get_default<double>(unique_name, "idle_timeout", 5.0)),
    _latitude(config.get_default<double>(unique_name, "latitude", 49.3207092194)),
    _longitude(config.get_default<double>(unique_name, "longitude", -119.6236774310)),
    _ut1_minus_utc(config.get_default<double>(unique_name, "ut1_minus_utc", 0.0)),
    _gain_refresh_interval(config.get_default<double>(unique_name, "gain_refresh_interval", 600.0)),
    _gain_preload_time(config.get_default<double>(unique_name, "gain_preload_time", 0.0)),
    in_buf(get_buffer("in_buf")), out_buf(get_buffer("out_buf")),
    _frames_metric(
        Metrics::instance().add_counter("kotekan_baseband_beamformer_frames_total", unique_name)),
    _skipped_metric(Metrics::instance().add_counter(
        "kotekan_baseband_beamformer_frames_skipped_total", unique_name)),
    _freqs_metric(Metrics::instance().add_counter("kotekan_baseband_beamformer_frequencies_total",
                                                  unique_name)) {

    if (_max_samples <= 0)
        throw std::runtime_error(fmt::format("{:s}: max_samples must be positive", unique_name));
    const size_t beam_bytes = 2 * _max_samples * 2 * sizeof(float);
    if (out_buf->frame_size != beam_bytes)
        throw std::runtime_error(fmt::format("{:s}: out_buf frame_size is {:d}, expected "
                                             "2 * max_samples * 8 = {:d}",
                                             unique_name, out_buf->frame_size, beam_bytes));
    if (_gains_dir.empty() == _gain_file.empty())
        throw std::runtime_error(
            fmt::format("{:s}: give exactly one of gains_dir and gain_file", unique_name));
    if (_num_elements % 8 != 0)
        throw std::runtime_error(
            fmt::format("{:s}: num_elements must be a multiple of 8", unique_name));

    // The feed geometry, in frame order
    const std::string layout_file = config.get<std::string>(unique_name, "layout_file");
    HighFive::File layout(layout_file, HighFive::File::ReadOnly);
    layout.getDataSet("chan_id").read(_chan_id);
    layout.getDataSet("x").read(_x);
    layout.getDataSet("y").read(_y);
    layout.getDataSet("delay").read(_delay);
    layout.getDataSet("pol").read(_pol);
    for (size_t n : {_chan_id.size(), _x.size(), _y.size(), _delay.size(), _pol.size()})
        if (n != _num_elements)
            throw std::runtime_error(
                fmt::format("{:s}: layout_file {:s} has {:d} inputs, expected {:d}", unique_name,
                            layout_file, n, _num_elements));
    INFO("Feed layout from {:s}", layout_file);

    in_buf->register_consumer(unique_name);
    out_buf->register_producer(unique_name);

    restServer::instance().register_post_callback(
        unique_name + "/event", std::bind(&BasebandBeamformer::event_callback, this,
                                          std::placeholders::_1, std::placeholders::_2));
    restServer::instance().register_get_callback(
        unique_name + "/status",
        std::bind(&BasebandBeamformer::status_callback, this, std::placeholders::_1));
}

BasebandBeamformer::~BasebandBeamformer() {
    restServer::instance().remove_json_callback(unique_name + "/event");
    restServer::instance().remove_get_callback(unique_name + "/status");
}


// -- REST ------------------------------------------------------------------------------------

void BasebandBeamformer::event_callback(connectionInstance& conn, nlohmann::json& json) {
    Pointing p;
    uint64_t event_id;
    try {
        event_id = json.at("event_id").get<uint64_t>();
        p.ra = json.at("ra").get<double>();
        p.dec = json.at("dec").get<double>();
        p.dm = json.at("dm").get<double>();
        p.beam_no = json.value("beam_no", int64_t(-1));
        p.dm_error = json.value("dm_error", 0.0);
        p.dm_range = json.value("dm_range", 0.0);
        // seconds to the nearest 1024 samples, at least 1024 (the pipeline's --max-seconds)
        const double max_seconds = json.value("max_seconds", 0.0);
        if (max_seconds > 0)
            p.max_samples =
                std::max<int64_t>(
                    static_cast<int64_t>(std::rint(max_seconds / DELTA_TIME_S / 1024)), 1)
                * 1024;
    } catch (std::exception& e) {
        conn.send_error(fmt::format("expected event_id, ra, dec and dm: {:s}", e.what()),
                        HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    p.posted = monotonic();
    {
        std::lock_guard<std::mutex> lk(_events_mtx);
        _pointings[event_id] = p;
    }
    _pointing_cv.notify_all();
    INFO("Event {:d}: pointing RA {:.4f} Dec {:.4f}, DM {:.2f} (error {:.2f}), window {:d} "
         "samples",
         event_id, p.ra, p.dec, p.dm, p.dm_error,
         p.max_samples > 0 ? std::min(p.max_samples, _max_samples) : _max_samples);
    conn.send_empty_reply(HTTP_RESPONSE::OK);
}

void BasebandBeamformer::status_callback(connectionInstance& conn) {
    nlohmann::json reply = nlohmann::json::object();
    std::lock_guard<std::mutex> lk(_events_mtx);
    for (auto& entry : _events) {
        const auto& ev = entry.second;
        int64_t complete = 0;
        for (auto& freq : ev->freqs)
            complete += freq.second->emitted ? 1 : 0;
        reply[std::to_string(entry.first)] = {{"ready", ev->ready},
                                              {"skipped", ev->skipped},
                                              {"gain_file", ev->gain_path},
                                              {"frequencies", ev->freqs.size()},
                                              {"frequencies_emitted", complete},
                                              {"frames_skipped", ev->frames_skipped}};
    }
    conn.send_json_reply(reply);
}


// -- gains -----------------------------------------------------------------------------------

bool BasebandBeamformer::gain_file_is_good(const std::string& h5_name) {
    {
        std::lock_guard<std::mutex> lk(_gains_mtx);
        auto it = _gain_verdicts.find(h5_name);
        if (it != _gain_verdicts.end())
            return it->second;
    }
    // config.get_cal_file's check: the solution's broker directory exists and its
    // gains pass gain_assessment.
    bool good = false;
    std::tm tm = {};
    strptime(h5_name.substr(5, 15).c_str(), "%Y%m%dT%H%M%S", &tm);
    const std::string suffix = fmt::format("{:02d}_{:02d}_T{:02d}{:02d}{:02d}_scl", tm.tm_mon + 1,
                                           tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    std::string broker;
    for (auto& entry : std::filesystem::directory_iterator(_gains_dir)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("broker_", 0) == 0 && name.size() >= suffix.size()
            && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
            broker = entry.path().string();
            break;
        }
    }
    if (!broker.empty()) {
        // min/max of the real and imaginary parts, per frequency, over all inputs
        std::vector<std::vector<double>> stats(4, std::vector<double>(NFREQ, 0.0));
        int zero_freqs = 0;
        std::vector<float> buf(2 * _num_elements);
        for (int f = 0; f < NFREQ; ++f) {
            std::fill(buf.begin(), buf.end(), 0.f);
            const std::string bin = fmt::format("{:s}/quick_gains_{:04d}_reordered.bin", broker, f);
            if (FILE* fp = std::fopen(bin.c_str(), "rb")) {
                size_t got = std::fread(buf.data(), sizeof(float), buf.size(), fp);
                std::fclose(fp);
                if (got != buf.size())
                    std::fill(buf.begin() + got, buf.end(), 0.f);
            }
            float re_min = buf[0], re_max = buf[0], im_min = buf[1], im_max = buf[1];
            for (size_t k = 0; k < _num_elements; ++k) {
                re_min = std::min(re_min, buf[2 * k]);
                re_max = std::max(re_max, buf[2 * k]);
                im_min = std::min(im_min, buf[2 * k + 1]);
                im_max = std::max(im_max, buf[2 * k + 1]);
            }
            stats[0][f] = re_min;
            stats[1][f] = re_max;
            stats[2][f] = im_min;
            stats[3][f] = im_max;
            if (re_min == 0 || re_max == 0 || im_min == 0 || im_max == 0)
                ++zero_freqs;
        }
        good = zero_freqs <= 50;
        for (auto& s : stats) {
            double mean, std, median;
            series_stats(s, mean, std, median);
            if (std > 5 || mean == 0 || median == 0)
                good = false;
        }
    }
    INFO("Gain solution {:s}: {:s}", h5_name,
         broker.empty() ? "no broker directory, rejected" : (good ? "good" : "rejected"));
    std::lock_guard<std::mutex> lk(_gains_mtx);
    _gain_verdicts[h5_name] = good;
    return good;
}

std::string BasebandBeamformer::choose_gain_file(double event_time, double restart_time) {
    if (!_gain_file.empty())
        return _gain_file;
    // config.get_cal_file: closest in time to the event, made after the FPGA restart
    // before it, passing the quality check.
    std::vector<std::pair<double, std::string>> candidates;
    for (auto& entry : std::filesystem::directory_iterator(_gains_dir + "/hdf5_files")) {
        const std::string name = entry.path().filename().string();
        const double t = gain_file_time(name);
        if (t > 0 && name.size() > 3 && name.compare(name.size() - 3, 3, ".h5") == 0)
            candidates.emplace_back(t, name);
    }
    std::sort(candidates.begin(), candidates.end(), [&](const auto& a, const auto& b) {
        return std::fabs(a.first - event_time) < std::fabs(b.first - event_time);
    });
    for (auto& [t, name] : candidates)
        if (t > restart_time && gain_file_is_good(name))
            return _gains_dir + "/hdf5_files/" + name;
    return "";
}

std::shared_ptr<std::vector<std::complex<float>>>
BasebandBeamformer::load_gains(const std::string& path) {
    {
        std::lock_guard<std::mutex> lk(_gains_mtx);
        auto it = _gain_cache.find(path);
        if (it != _gain_cache.end())
            return it->second;
    }
    HighFive::File f(path, HighFive::File::ReadOnly);
    std::vector<std::vector<std::complex<float>>> gain;
    f.getDataSet("gain").read(gain);
    if (gain.size() != NFREQ)
        throw std::runtime_error(fmt::format("{:s}: gain has {:d} frequencies", path, gain.size()));
    // reorder each frequency's gains (indexed by chan_id) to the frames' input order
    auto g = std::make_shared<std::vector<std::complex<float>>>(NFREQ * _num_elements);
    for (int f_id = 0; f_id < NFREQ; ++f_id)
        for (size_t k = 0; k < _num_elements; ++k)
            (*g)[f_id * _num_elements + k] = gain[f_id].at(_chan_id[k]);
    INFO("Gains from {:s}", path);
    std::lock_guard<std::mutex> lk(_gains_mtx);
    if (_gain_cache.size() >= 3)
        _gain_cache.erase(_gain_cache.begin());
    _gain_cache[path] = g;
    return g;
}


// -- per event and frequency setup -------------------------------------------------------------

bool BasebandBeamformer::prepare_event(Event& event, const BasebandMetadata& meta) {
    // Wait for the event's pointing, up to event_wait seconds from its first frame
    Pointing pointing;
    {
        std::unique_lock<std::mutex> lk(_events_mtx);
        const auto deadline = std::chrono::steady_clock::now()
                              + std::chrono::duration<double>(
                                  std::max(0.0, event.first_seen + _event_wait - monotonic()));
        if (!_pointing_cv.wait_until(lk, deadline, [&] {
                return stop_thread || _pointings.count(event.event_id) > 0;
            })) {
            WARN("Event {:d}: no pointing after {:.0f} s, skipping it", event.event_id,
                 _event_wait);
            return false;
        }
        if (stop_thread)
            return false;
        pointing = _pointings.at(event.event_id);
    }
    const double t0 = monotonic();
    const double event_time = meta.time0_ctime;
    const double restart_time = meta.time0_ctime - meta.time0_fpga * DELTA_TIME_S;
    const std::string path = choose_gain_file(event_time, restart_time);
    if (path.empty()) {
        ERROR("Event {:d}: no good gain solution after the FPGA restart, skipping it",
              event.event_id);
        return false;
    }
    auto gains = load_gains(path);
    // The apparent position moves ~0.01 mas a second: once per event is enough
    const int64_t ndump = static_cast<int64_t>(meta.event_end_fpga - meta.time0_fpga);
    const double t_fs =
        meta.time0_ctime + meta.time0_ctime_offset + (ndump - 1) / 2.0 * DELTA_TIME_S;
    const auto cirs = apparent_position::cirs_from_j2000(pointing.ra, pointing.dec, t_fs);

    std::lock_guard<std::mutex> lk(_events_mtx);
    event.pointing = pointing;
    event.gain_path = path;
    event.gains = gains;
    event.cirs = cirs;
    event.ready = true;
    INFO("Event {:d}: ready in {:.2f} s (gains {:s})", event.event_id, monotonic() - t0, path);
    return true;
}

std::shared_ptr<BasebandBeamformer::FreqBeam>
BasebandBeamformer::make_freq_beam(Event& event, const BasebandMetadata& meta) {
    auto fb = std::make_shared<FreqBeam>();
    fb->event_id = event.event_id;
    fb->freq_id = static_cast<uint32_t>(meta.freq_id);
    fb->pointing = event.pointing;
    fb->gain_path = event.gain_path;
    fb->first_packet_recv_time = meta.first_packet_recv_time;

    // The central max_samples of the dump, starting on a multiple of 64 samples
    const int64_t ndump =
        std::max<int64_t>(static_cast<int64_t>(meta.event_end_fpga - meta.time0_fpga), 0);
    // the event's own window if it asked for one, never more than the buffers hold
    const int64_t window = event.pointing.max_samples > 0
                               ? std::min(event.pointing.max_samples, _max_samples)
                               : _max_samples;
    int64_t start = 0, stop = ndump;
    if (window > 0 && window < ndump) {
        // rint rounds halves to even, as Python's round() in the baseband pipeline does
        start = std::min<int64_t>(static_cast<int64_t>(std::rint((ndump - window) / 2.0 / 64)) * 64,
                                  ndump - window);
        stop = start + window;
    }
    fb->time0_fpga = meta.time0_fpga + start;
    fb->ntime = stop - start;
    fb->time0_ctime = meta.time0_ctime + start * DELTA_TIME_S;
    fb->time0_ctime_offset = meta.time0_ctime_offset;
    fb->beam.assign(2 * fb->ntime * 2, NAN);

    // Fringestop at the dump's midpoint at this frequency (as tied_array does)
    fb->fringestop_ctime =
        meta.time0_ctime + meta.time0_ctime_offset + (ndump - 1) / 2.0 * DELTA_TIME_S;
    const double ha = apparent_position::local_earth_rotation_angle(fb->fringestop_ctime,
                                                                    _longitude, _ut1_minus_utc)
                      - event.cirs.ra;
    const double dec = event.cirs.dec, lat = _latitude * DEG;
    const double cx = -std::cos(dec) * std::sin(ha);
    const double cy = std::cos(lat) * std::sin(dec) - std::sin(lat) * std::cos(dec) * std::cos(ha);
    const double freq_hz = (FREQ0_MHZ + DFREQ_MHZ * fb->freq_id) * 1e6;
    const std::complex<float>* gains = event.gains->data() + fb->freq_id * _num_elements;

    fb->weights.assign(4 * _num_elements, 0.f);
    fb->members.assign(2 * _num_elements, 0);
    for (size_t k = 0; k < _num_elements; ++k) {
        const int p = _pol[k];
        if (p < 0)
            continue;
        const double phase = 2 * M_PI * (_x[k] * cx + _y[k] * cy + _delay[k]) * freq_hz;
        const std::complex<double> w = std::complex<double>(std::cos(phase), std::sin(phase))
                                       * std::conj(std::complex<double>(gains[k]));
        fb->weights[(2 * p) * _num_elements + k] = static_cast<float>(w.real());
        fb->weights[(2 * p + 1) * _num_elements + k] = static_cast<float>(w.imag());
        fb->members[p * _num_elements + k] = 1;
    }
    return fb;
}


// -- the kernel --------------------------------------------------------------------------------

void BasebandBeamformer::beamform_rows(const uint8_t* frame, int64_t row, int64_t n,
                                       const FreqBeam& fb, float* out) const {
    // out points at sample `start` of pol 0; pol 1 is `ntime` samples further on
    const size_t ne = _num_elements;
    const float* w0r = fb.weights.data();
    const float* w0i = w0r + ne;
    const float* w1r = w0i + ne;
    const float* w1i = w1r + ne;
    const uint8_t* m0 = fb.members.data();
    const uint8_t* m1 = m0 + ne;
    float* out1 = out + 2 * fb.ntime;

    for (int64_t t = 0; t < n; ++t) {
        const uint8_t* s = frame + (row + t) * ne;
        float a0r, a0i, a1r, a1i;
        bool z0, z1;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 v0r = _mm256_setzero_ps(), v0i = _mm256_setzero_ps();
        __m256 v1r = _mm256_setzero_ps(), v1i = _mm256_setzero_ps();
        __m256i vz0 = _mm256_setzero_si256(), vz1 = _mm256_setzero_si256();
        const __m256i eight = _mm256_set1_epi32(8), fifteen = _mm256_set1_epi32(15);
        const __m256i zero = _mm256_setzero_si256();
        for (size_t k = 0; k < ne; k += 8) {
            const __m256i b =
                _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + k)));
            const __m256 re = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b, 4), eight));
            const __m256 im =
                _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b, fifteen), eight));
            const __m256 wr0 = _mm256_loadu_ps(w0r + k), wi0 = _mm256_loadu_ps(w0i + k);
            const __m256 wr1 = _mm256_loadu_ps(w1r + k), wi1 = _mm256_loadu_ps(w1i + k);
            v0r = _mm256_fnmadd_ps(wi0, im, _mm256_fmadd_ps(wr0, re, v0r));
            v0i = _mm256_fmadd_ps(wi0, re, _mm256_fmadd_ps(wr0, im, v0i));
            v1r = _mm256_fnmadd_ps(wi1, im, _mm256_fmadd_ps(wr1, re, v1r));
            v1i = _mm256_fmadd_ps(wi1, re, _mm256_fmadd_ps(wr1, im, v1i));
            const __m256i missing = _mm256_cmpeq_epi32(b, zero);
            vz0 = _mm256_or_si256(
                vz0, _mm256_and_si256(missing, _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                                                   reinterpret_cast<const __m128i*>(m0 + k)))));
            vz1 = _mm256_or_si256(
                vz1, _mm256_and_si256(missing, _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                                                   reinterpret_cast<const __m128i*>(m1 + k)))));
        }
        auto hsum = [](__m256 v) {
            __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
            lo = _mm_add_ps(lo, hi);
            lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
            return _mm_cvtss_f32(lo);
        };
        a0r = hsum(v0r);
        a0i = hsum(v0i);
        a1r = hsum(v1r);
        a1i = hsum(v1i);
        z0 = !_mm256_testz_si256(vz0, vz0);
        z1 = !_mm256_testz_si256(vz1, vz1);
#else
        a0r = a0i = a1r = a1i = 0;
        z0 = z1 = false;
        for (size_t k = 0; k < ne; ++k) {
            const uint8_t b = s[k];
            const float re = static_cast<float>(b >> 4) - 8, im = static_cast<float>(b & 15) - 8;
            a0r += w0r[k] * re - w0i[k] * im;
            a0i += w0r[k] * im + w0i[k] * re;
            a1r += w1r[k] * re - w1i[k] * im;
            a1i += w1r[k] * im + w1i[k] * re;
            z0 |= m0[k] && b == 0;
            z1 |= m1[k] && b == 0;
        }
#endif
        out[2 * t] = z0 ? NAN : a0r;
        out[2 * t + 1] = z0 ? NAN : a0i;
        out1[2 * t] = z1 ? NAN : a1r;
        out1[2 * t + 1] = z1 ? NAN : a1i;
    }
}


// -- threads -----------------------------------------------------------------------------------

void BasebandBeamformer::kernel_loop() {
    while (true) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(_jobs_mtx);
            _jobs_cv.wait(lk, [&] { return _threads_stop || !_jobs.empty(); });
            if (_jobs.empty())
                return;
            job = std::move(_jobs.front());
            _jobs.pop_front();
        }
        FreqBeam& fb = *job.beam;
        const double k0 = monotonic();
        beamform_rows(in_buf->frames[job.frame_id], job.row, job.n, fb,
                      fb.beam.data() + 2 * job.start);
        const double k1 = monotonic();
        fb.kernel_ns += static_cast<int64_t>((k1 - k0) * 1e9);
        fb.wait_ns += static_cast<int64_t>((k0 - job.taken) * 1e9);
        fb.frames += 1;
        const int64_t samples = (fb.samples += job.n);
        if (samples >= fb.ntime)
            fb.beamformed = k1;
        {
            std::lock_guard<std::mutex> lk(_events_mtx);
            auto it = _events.find(fb.event_id);
            if (it != _events.end())
                it->second->inflight -= 1;
        }
        if (samples >= fb.ntime && !fb.emitted.exchange(true))
            emit(job.beam);
        // release finished frames, in order
        {
            std::lock_guard<std::mutex> lk(_done_mtx);
            *job.done = true;
            release_done_frames();
        }
    }
}

void BasebandBeamformer::release_done_frames() {
    while (!_inflight_frames.empty() && *_inflight_frames.front().second) {
        in_buf->mark_frame_empty(unique_name, _inflight_frames.front().first);
        _inflight_frames.pop_front();
        _done_cv.notify_one();
    }
}

void BasebandBeamformer::emit(const std::shared_ptr<FreqBeam>& beam) {
    {
        std::lock_guard<std::mutex> lk(_out_mtx);
        _to_emit.push_back(beam);
    }
    _out_cv.notify_one();
}

void BasebandBeamformer::output_loop() {
    frameID out_id(out_buf);
    while (true) {
        std::shared_ptr<FreqBeam> fb;
        {
            std::unique_lock<std::mutex> lk(_out_mtx);
            _out_cv.wait(lk, [&] { return _threads_stop || !_to_emit.empty(); });
            if (_to_emit.empty())
                return;
            fb = _to_emit.front();
            _to_emit.pop_front();
        }
        uint8_t* frame = out_buf->wait_for_empty_frame(unique_name, out_id);
        if (frame == nullptr)
            return;
        out_buf->allocate_new_metadata_object(out_id);
        auto meta = std::static_pointer_cast<SingleBeamMetadata>(out_buf->get_metadata(out_id));
        meta->event_id = fb->event_id;
        meta->freq_id = fb->freq_id;
        meta->time0_fpga = fb->time0_fpga;
        meta->time0_ctime = fb->time0_ctime;
        meta->time0_ctime_offset = fb->time0_ctime_offset;
        meta->ntime = fb->ntime;
        meta->nsamples_received = fb->samples;
        meta->nframes = fb->frames;
        meta->ra = fb->pointing.ra;
        meta->dec = fb->pointing.dec;
        meta->dm = fb->pointing.dm;
        meta->first_packet_recv_time = fb->first_packet_recv_time;
        meta->fringestop_ctime = fb->fringestop_ctime;
        meta->beam_no = fb->pointing.beam_no;
        meta->dm_error = fb->pointing.dm_error;
        meta->dm_range = fb->pointing.dm_range;
        meta->tail = fb->ntime;
        meta->rfi = 0;
        meta->end_of_event = fb->end_of_event ? 1 : 0;
        meta->event_nfreq = fb->event_nfreq;
        meta->reserved = 0;
        meta->timing = SingleBeamTiming{};
        meta->timing.first_frame = fb->first_frame;
        meta->timing.last_frame = fb->last_frame;
        meta->timing.beamformed = fb->beamformed;
        meta->timing.kernel_s = fb->kernel_ns * 1e-9;
        meta->timing.wait_s = fb->wait_ns * 1e-9;
        {
            const std::string cal = fb->gain_path.substr(fb->gain_path.find_last_of('/') + 1);
            std::memset(meta->calibrator, 0, sizeof(meta->calibrator));
            std::memcpy(meta->calibrator, cal.data(),
                        std::min(cal.size(), sizeof(meta->calibrator) - 1));
        }
        if (!fb->end_of_event) {
            // [2][max_samples] complex64; a shorter dump leaves the rest NaN
            float* out = reinterpret_cast<float*>(frame);
            std::fill(out, out + 2 * _max_samples * 2, NAN);
            for (int p = 0; p < 2; ++p)
                std::memcpy(out + p * _max_samples * 2, fb->beam.data() + p * fb->ntime * 2,
                            fb->ntime * 2 * sizeof(float));
            _freqs_metric.inc();
        }
        meta->timing.emitted = monotonic();
        out_buf->mark_frame_full(unique_name, out_id++);
        DEBUG("Event {:d} freq {:d}: emitted, {:d} of {:d} samples", fb->event_id, fb->freq_id,
              (int64_t)fb->samples, fb->ntime);
        fb->beam.clear();
        fb->beam.shrink_to_fit();
    }
}

void BasebandBeamformer::refresher_loop() {
    // Gain solutions change about once a day: keep the one a live event would pick assessed
    // and loaded, so the first frame of an event never waits for it.
    while (true) {
        const double when =
            _gain_preload_time > 0
                ? _gain_preload_time
                : std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
                      .count();
        try {
            const double t0 = monotonic();
            const std::string path = choose_gain_file(when, -1.0);
            if (path.empty()) {
                WARN("No good gain solution found to preload");
            } else {
                bool cached;
                {
                    std::lock_guard<std::mutex> lk(_gains_mtx);
                    cached = _gain_cache.count(path) > 0;
                }
                if (!cached) {
                    load_gains(path);
                    INFO("Preloaded gains {:s} in {:.2f} s", path, monotonic() - t0);
                }
            }
        } catch (std::exception& e) {
            ERROR("Preloading gains failed: {:s}", e.what());
        }
        std::unique_lock<std::mutex> lk(_out_mtx);
        if (_stop_cv.wait_for(lk, std::chrono::duration<double>(_gain_refresh_interval),
                              [&] { return _threads_stop; }))
            return;
    }
}

void BasebandBeamformer::closer_loop() {
    // Close events that have gone quiet: emit their incomplete frequencies
    while (true) {
        {
            std::unique_lock<std::mutex> lk(_out_mtx);
            if (_stop_cv.wait_for(lk, std::chrono::milliseconds(500),
                                  [&] { return _threads_stop; }))
                return;
        }
        const double now = monotonic();
        std::vector<std::shared_ptr<FreqBeam>> flush;
        {
            std::lock_guard<std::mutex> lk(_events_mtx);
            for (auto it = _events.begin(); it != _events.end();) {
                Event& ev = *it->second;
                if (ev.inflight == 0 && now - ev.last_seen > _idle_timeout) {
                    int64_t incomplete = 0;
                    for (auto& freq : ev.freqs)
                        if (!freq.second->emitted.exchange(true)) {
                            flush.push_back(freq.second);
                            ++incomplete;
                        }
                    _closed[ev.event_id] = now;
                    if (!ev.freqs.empty()) {
                        auto marker = std::make_shared<FreqBeam>();
                        marker->event_id = ev.event_id;
                        marker->pointing = ev.pointing;
                        marker->gain_path = ev.gain_path;
                        marker->end_of_event = true;
                        marker->beamformed = now;
                        marker->event_nfreq = static_cast<int32_t>(ev.freqs.size());
                        flush.push_back(marker);
                    }
                    INFO("Event {:d}: closed, {:d} frequencies, {:d} incomplete, {:d} frames "
                         "skipped",
                         ev.event_id, ev.freqs.size(), incomplete, ev.frames_skipped);
                    it = _events.erase(it);
                } else {
                    ++it;
                }
            }
            // forget closed events and pointings after an hour
            for (auto it = _closed.begin(); it != _closed.end();)
                it = now - it->second > 3600 ? _closed.erase(it) : std::next(it);
            for (auto it = _pointings.begin(); it != _pointings.end();)
                it = now - it->second.posted > 3600 ? _pointings.erase(it) : std::next(it);
        }
        for (auto& fb : flush)
            emit(fb);
    }
}


// -- main loop ---------------------------------------------------------------------------------

void BasebandBeamformer::main_thread() {
    // Kernel threads inherit this thread's CPU affinity
    apply_cpu_affinity();
    for (uint32_t i = 0; i < _num_threads; ++i)
        _kernel_threads.emplace_back(&BasebandBeamformer::kernel_loop, this);
    _output_thread = std::thread(&BasebandBeamformer::output_loop, this);
    _closer_thread = std::thread(&BasebandBeamformer::closer_loop, this);
    _refresher_thread = std::thread(&BasebandBeamformer::refresher_loop, this);

    frameID frame_id(in_buf);
    while (!stop_thread) {
        // With every frame of in_buf in flight, the next one is still held by this stage, and
        // wait_for_full_frame would hand it out again: wait for the oldest to be released.
        {
            std::unique_lock<std::mutex> lk(_done_mtx);
            while (!stop_thread
                   && _inflight_frames.size() >= static_cast<size_t>(in_buf->num_frames))
                _done_cv.wait_for(lk, std::chrono::milliseconds(100));
        }
        if (stop_thread)
            break;
        const uint8_t* frame = in_buf->wait_for_full_frame(unique_name, frame_id);
        if (frame == nullptr)
            break;
        const double taken = monotonic();
        const int id = frame_id++;
        auto done = std::make_shared<std::atomic<bool>>(false);
        {
            std::lock_guard<std::mutex> lk(_done_mtx);
            _inflight_frames.emplace_back(id, done);
        }

        auto meta = std::static_pointer_cast<BasebandMetadata>(in_buf->get_metadata(id));
        std::shared_ptr<Event> ev;
        std::shared_ptr<FreqBeam> fb;
        bool skip = false;
        try {
            {
                std::lock_guard<std::mutex> lk(_events_mtx);
                auto& slot = _events[meta->event_id];
                if (!slot) {
                    slot = std::make_shared<Event>();
                    slot->event_id = meta->event_id;
                    slot->first_seen = monotonic();
                    // a late frame of an event already closed: don't start it again
                    if (_closed.count(meta->event_id))
                        slot->skipped = true;
                }
                ev = slot;
                ev->last_seen = monotonic();
                ev->inflight += 1; // held until this frame is handed off or skipped
            }
            if (!ev->ready && !ev->skipped && !prepare_event(*ev, *meta)) {
                std::lock_guard<std::mutex> lk(_events_mtx);
                ev->skipped = true;
            }
            if (ev->skipped) {
                skip = true;
            } else {
                {
                    std::lock_guard<std::mutex> lk(_events_mtx);
                    auto it = ev->freqs.find(meta->freq_id);
                    if (it != ev->freqs.end())
                        fb = it->second;
                }
                if (!fb) {
                    fb = make_freq_beam(*ev, *meta);
                    fb->first_frame = taken;
                    std::lock_guard<std::mutex> lk(_events_mtx);
                    ev->freqs[meta->freq_id] = fb;
                }
                if (fb->emitted) {
                    skip = true; // late frame for a frequency already sent on
                }
            }
        } catch (std::exception& e) {
            FATAL_ERROR("Event {:d}: {:s}", meta->event_id, e.what());
            break;
        }

        // Where this frame's samples go in the kept window
        int64_t start = 0, row = 0, n = 0;
        if (!skip) {
            start = meta->frame_fpga_seq - static_cast<int64_t>(fb->time0_fpga);
            n = meta->valid_to;
            if (start < 0) {
                row = -start;
                n += start;
                start = 0;
            }
            n = std::min(n, fb->ntime - start);
            if (n <= 0 || start >= fb->ntime)
                skip = true; // outside the kept window
        }

        if (skip) {
            {
                std::lock_guard<std::mutex> lk(_events_mtx);
                ev->inflight -= 1;
                if (ev->skipped) {
                    ev->frames_skipped += 1;
                    _skipped_metric.inc();
                }
            }
            std::lock_guard<std::mutex> lk(_done_mtx);
            *done = true;
            release_done_frames();
            continue;
        }
        _frames_metric.inc();
        fb->last_frame = taken;
        {
            std::lock_guard<std::mutex> lk(_jobs_mtx);
            _jobs.push_back({id, fb, start, row, n, done, taken});
        }
        _jobs_cv.notify_one();
    }

    {
        std::lock_guard<std::mutex> lk1(_jobs_mtx);
        std::lock_guard<std::mutex> lk2(_out_mtx);
        _threads_stop = true;
    }
    _jobs_cv.notify_all();
    _out_cv.notify_all();
    _stop_cv.notify_all();
    _pointing_cv.notify_all();
    for (auto& t : _kernel_threads)
        t.join();
    _output_thread.join();
    _closer_thread.join();
    _refresher_thread.join();
}
