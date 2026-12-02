#include "BasebandDedisperser.hpp"

#include "SingleBeamMetadata.hpp" // for SingleBeamMetadata
#include "StageFactory.hpp"       // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"          // for Telescope
#include "fftwPlannerLock.hpp"    // for fftw_planner_mutex
#include "kotekanLogging.hpp"     // for INFO, DEBUG, FATAL_ERROR
#include "mathUtil.hpp"           // for median_and_noise
#include "singleBeamSearch.hpp"   // for K_DM, DOWNSAMPLE_FACTOR
#include "visUtil.hpp"            // for frameID, modulo, monotonic_time

#include "fmt.hpp" // for format

#include <algorithm>  // for min, fill
#include <chrono>     // for milliseconds, steady_clock
#include <cmath>      // for isnan, isfinite, fabs, cos, sin, NAN, M_PI
#include <complex>    // for complex
#include <cstring>    // for memcpy
#include <exception>  // for exception
#include <functional> // for bind

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(BasebandDedisperser);

namespace {

using single_beam_search::DOWNSAMPLE_FACTOR;
using single_beam_search::K_DM;

} // namespace


std::shared_ptr<kotekan::GenericNDArray> BasebandDedisperser::power_desc(int64_t max_samples) {
    return kotekan::GenericNDArray::describe(kotekan::float32, "power", {2, max_samples},
                                             {"P", "T"}, {1, 1});
}

std::shared_ptr<kotekan::GenericNDArray> BasebandDedisperser::norm_desc(int64_t max_samples) {
    return kotekan::GenericNDArray::describe(kotekan::float32, "norm", {max_samples}, {"T"}, {1});
}

std::shared_ptr<kotekan::GenericNDArray> BasebandDedisperser::norm_ds_desc(int64_t max_samples) {
    return kotekan::GenericNDArray::describe(
        kotekan::float32, "norm_ds", {max_samples / DOWNSAMPLE_FACTOR}, {"T"}, {DOWNSAMPLE_FACTOR});
}

BasebandDedisperser::BasebandDedisperser(Config& config, const std::string& unique_name,
                                         bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container,
          std::bind(&BasebandDedisperser::main_thread, this)),
    _max_samples(config.get<int64_t>(unique_name, "max_samples")),
    _num_threads(config.get_default<uint32_t>(unique_name, "num_threads", 8)),
    _sample_us(Telescope::instance().seq_length_nsec() * 1e-3), in_buf(get_buffer("in_buf")),
    out_beam(get_buffer("out_beam")), out_power(get_buffer("out_power")),
    out_norm(get_buffer("out_norm")), out_norm_ds(get_buffer("out_norm_ds")),
    _freqs_metric(kotekan::prometheus::Metrics::instance().add_counter(
        "kotekan_baseband_dedisperser_frequencies_total", unique_name)),
    _freq_seconds_metric(kotekan::prometheus::Metrics::instance().add_gauge(
        "kotekan_baseband_dedisperser_frequency_seconds", unique_name)) {
    in_buf->require_frame_desc(SingleBeamMetadata::beam_frame_desc(_max_samples));
    out_beam->require_frame_desc(SingleBeamMetadata::beam_frame_desc(_max_samples));
    out_power->require_frame_desc(power_desc(_max_samples));
    out_norm->require_frame_desc(norm_desc(_max_samples));
    out_norm_ds->require_frame_desc(norm_ds_desc(_max_samples));
    for (Buffer* b : {out_power, out_norm, out_norm_ds})
        if (b->num_frames != out_beam->num_frames)
            FATAL_ERROR("{:s} has {:d} frames, but {:s} has {:d}: the outputs need the same "
                        "num_frames",
                        b->buffer_name, b->num_frames, out_beam->buffer_name, out_beam->num_frames);
    in_buf->register_consumer(unique_name);
    for (Buffer* b : {out_beam, out_power, out_norm, out_norm_ds})
        b->register_producer(unique_name);
}

BasebandDedisperser::~BasebandDedisperser() {
    std::lock_guard<std::mutex> lk(fftw_planner_mutex());
    for (auto& p : _plans) {
        fftwf_destroy_plan(p.second.first);
        fftwf_destroy_plan(p.second.second);
    }
}

std::pair<fftwf_plan, fftwf_plan> BasebandDedisperser::plans_for(int64_t n) {
    std::lock_guard<std::mutex> lk(_plans_mtx);
    auto it = _plans.find(n);
    if (it != _plans.end())
        return it->second;
    // Plans are made on scratch arrays and run on others with fftwf_execute_dft, which needs
    // the same alignment: every array here comes from fftwf_malloc.
    auto* a = fftwf_alloc_complex(n);
    auto* b = fftwf_alloc_complex(n);
    std::pair<fftwf_plan, fftwf_plan> p;
    {
        std::lock_guard<std::mutex> plk(fftw_planner_mutex());
        p.first = fftwf_plan_dft_1d(n, a, b, FFTW_FORWARD, FFTW_ESTIMATE);
        p.second = fftwf_plan_dft_1d(n, a, b, FFTW_BACKWARD, FFTW_ESTIMATE);
    }
    fftwf_free(a);
    fftwf_free(b);
    _plans[n] = p;
    return p;
}

void BasebandDedisperser::process(const Job& job) {
    const int in_id = job.in_id, out_id = job.out_id;
    auto in_meta = std::static_pointer_cast<SingleBeamMetadata>(in_buf->get_metadata(in_id));
    for (Buffer* b : {out_beam, out_power, out_norm, out_norm_ds})
        b->allocate_new_metadata_object(out_id);
    auto meta = std::static_pointer_cast<SingleBeamMetadata>(out_beam->get_metadata(out_id));
    *meta = *in_meta;
    if (in_meta->end_of_event) {
        copy_metadata(out_id);
        return; // marker: nothing to compute
    }
    const double t0 = monotonic_time();

    const int64_t N = _max_samples;
    const int64_t ntime = std::min<int64_t>(in_meta->valid_to, N);
    const auto* in = reinterpret_cast<const std::complex<float>*>(in_buf->frames[in_id]);
    auto* beam = reinterpret_cast<std::complex<float>*>(out_beam->frames[out_id]);
    float* power = reinterpret_cast<float*>(out_power->frames[out_id]);
    float* norm = reinterpret_cast<float*>(out_norm->frames[out_id]);
    float* norm_ds = reinterpret_cast<float*>(out_norm_ds->frames[out_id]);

    // 1. tail mask: the dump's end is the last sample where both polarisations are present;
    //    everything after it is NaN. Gaps before it (frames lost on the way) stay NaN in the
    //    output and count as zeros in the dedispersion, so a lost frame costs only its own
    //    samples. Without gaps this is the offline pipeline's tail mask.
    auto present = [&](int64_t t) {
        return !(std::isnan(in[t].real()) || std::isnan(in[t].imag())
                 || std::isnan(in[N + t].real()) || std::isnan(in[N + t].imag()));
    };
    int64_t tail = ntime;
    while (tail > 0 && !present(tail - 1))
        --tail;
    const std::complex<float> cnan(NAN, NAN);
    for (int p = 0; p < 2; ++p) {
        std::memcpy(beam + p * N, in + p * N, tail * sizeof(std::complex<float>));
        std::fill(beam + p * N + tail, beam + (p + 1) * N, cnan);
    }
    std::fill(power, power + 2 * N, NAN);

    // 2. coherent dedispersion of the first `tail` samples, then power
    const double dm = in_meta->dm;
    const double f0 = Telescope::instance().to_freq_MHz(static_cast<freq_id_t>(in_meta->freq_id));
    if (tail > 0 && dm != 0) {
        const int64_t nfft = tail;
        auto plans = plans_for(nfft);
        auto* buf = fftwf_alloc_complex(nfft);
        auto* spec = fftwf_alloc_complex(nfft);
        // the coherent dedispersion chirp for this channel
        std::vector<std::complex<float>> chirp(nfft);
        const int64_t npos = (nfft - 1) / 2 + 1;
        for (int64_t k = 0; k < nfft; ++k) {
            const double f = (k < npos ? k : k - nfft) / (nfft * _sample_us); // MHz
            const double shift = 2 * M_PI * 1e6 * K_DM * dm * f * f / (f + f0) / (f0 * f0);
            chirp[k] = std::complex<float>(std::cos(shift), std::sin(shift));
        }
        for (int p = 0; p < 2; ++p) {
            auto* x = reinterpret_cast<std::complex<float>*>(buf);
            for (int64_t t = 0; t < tail; ++t) {
                const std::complex<float> v = beam[p * N + t];
                x[t] = std::isnan(v.real()) || std::isnan(v.imag()) ? std::complex<float>(0, 0) : v;
            }
            std::fill(x + tail, x + nfft, std::complex<float>(0, 0));
            fftwf_execute_dft(plans.first, buf, spec);
            auto* s = reinterpret_cast<std::complex<float>*>(spec);
            for (int64_t k = 0; k < nfft; ++k)
                s[k] *= chirp[k];
            fftwf_execute_dft(plans.second, spec, buf);
            const float scale = 1.0f / static_cast<float>(nfft);
            for (int64_t t = 0; t < tail; ++t) {
                const std::complex<float> b = beam[p * N + t];
                if (std::isnan(b.real()) || std::isnan(b.imag()))
                    continue; // a gap: stays NaN
                const std::complex<float> v = x[t] * scale;
                power[p * N + t] = v.real() * v.real() + v.imag() * v.imag();
            }
        }
        fftwf_free(buf);
        fftwf_free(spec);
    } else {
        for (int p = 0; p < 2; ++p)
            for (int64_t t = 0; t < tail; ++t)
                power[p * N + t] = std::norm(beam[p * N + t]);
    }

    // 3. normalised, polarisation-summed power and the RFI flag
    std::fill(norm, norm + N, NAN);
    std::vector<float> s(ntime);
    for (int64_t t = 0; t < ntime; ++t)
        s[t] = power[t] + power[N + t];
    double med, mad;
    median_and_noise(s, med, mad);
    int rfi = 1;
    if (std::isfinite(mad) && mad > 0) {
        int64_t beyond = 0;
        for (int64_t t = 0; t < ntime; ++t) {
            norm[t] = static_cast<float>((s[t] - med) / mad);
            beyond += std::fabs(norm[t]) > 5 ? 1 : 0;
        }
        // NaN samples count as not beyond
        rfi = ntime > 0 && static_cast<double>(beyond) / ntime > 0.01 ? 1 : 0;
    }

    // 4. 64-sample bin means, NaN-aware
    const int64_t nds = N / DOWNSAMPLE_FACTOR;
    std::fill(norm_ds, norm_ds + nds, NAN);
    for (int64_t b = 0; b < ntime / DOWNSAMPLE_FACTOR; ++b) {
        double sum = 0;
        int64_t cnt = 0;
        for (int64_t t = b * DOWNSAMPLE_FACTOR; t < (b + 1) * DOWNSAMPLE_FACTOR; ++t)
            if (!std::isnan(norm[t])) {
                sum += norm[t];
                ++cnt;
            }
        norm_ds[b] = cnt ? static_cast<float>(sum / cnt) : NAN;
    }

    meta->tail = tail;
    meta->rfi = rfi;
    copy_metadata(out_id);
    _freqs_metric.inc();
    _freq_seconds_metric.set(monotonic_time() - t0);
}

void BasebandDedisperser::copy_metadata(int out_id) {
    auto meta = std::static_pointer_cast<SingleBeamMetadata>(out_beam->get_metadata(out_id));
    for (Buffer* b : {out_power, out_norm, out_norm_ds})
        *std::static_pointer_cast<SingleBeamMetadata>(b->get_metadata(out_id)) = *meta;
}

void BasebandDedisperser::release_done() {
    std::lock_guard<std::mutex> lk(_done_mtx);
    while (!_inflight.empty() && *_inflight.front().done) {
        in_buf->mark_frame_empty(unique_name, _inflight.front().in_id);
        for (Buffer* b : {out_beam, out_power, out_norm, out_norm_ds})
            b->mark_frame_full(unique_name, _inflight.front().out_id);
        _inflight.pop_front();
        _done_cv.notify_one();
    }
}

void BasebandDedisperser::worker_loop() {
    while (true) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(_jobs_mtx);
            _jobs_cv.wait(lk, [&] { return _stop_workers || !_jobs.empty(); });
            if (_jobs.empty())
                return;
            job = _jobs.front();
            _jobs.pop_front();
        }
        try {
            process(job);
        } catch (std::exception& e) {
            FATAL_ERROR("{:s}", e.what());
        }
        *job.done = true;
        release_done();
    }
}

void BasebandDedisperser::main_thread() {
    apply_cpu_affinity();
    for (uint32_t i = 0; i < _num_threads; ++i)
        _workers.emplace_back(&BasebandDedisperser::worker_loop, this);

    frameID in_id(in_buf), out_id(out_beam);
    const size_t max_inflight =
        static_cast<size_t>(std::min(in_buf->num_frames, out_beam->num_frames));
    while (!stop_thread) {
        // With every frame in flight, the next one is still held by this stage, and
        // wait_for_full_frame / wait_for_empty_frame would hand it out again: wait for the
        // oldest to be released.
        {
            std::unique_lock<std::mutex> lk(_done_mtx);
            while (!stop_thread && _inflight.size() >= max_inflight)
                _done_cv.wait_for(lk, std::chrono::milliseconds(100));
        }
        if (stop_thread)
            break;
        if (in_buf->wait_for_full_frame(unique_name, in_id) == nullptr)
            break;
        bool stopped = false;
        for (Buffer* b : {out_beam, out_power, out_norm, out_norm_ds})
            stopped = stopped || b->wait_for_empty_frame(unique_name, out_id) == nullptr;
        if (stopped)
            break;
        Job job{in_id++, out_id++, std::make_shared<std::atomic<bool>>(false)};
        {
            std::lock_guard<std::mutex> lk(_done_mtx);
            _inflight.push_back(job);
        }
        {
            std::lock_guard<std::mutex> lk(_jobs_mtx);
            _jobs.push_back(job);
        }
        _jobs_cv.notify_one();
    }

    {
        std::lock_guard<std::mutex> lk(_jobs_mtx);
        _stop_workers = true;
    }
    _jobs_cv.notify_all();
    for (auto& w : _workers)
        w.join();
}
