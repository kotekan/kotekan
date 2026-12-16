#include "SingleBeamWriter.hpp"

#include "BasebandDedisperser.hpp" // for power_desc, norm_desc, norm_ds_desc
#include "StageFactory.hpp"        // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"           // for Telescope, EOP
#include "kotekanLogging.hpp"      // for INFO, ERROR, FATAL_ERROR
#include "singleBeamSearch.hpp"    // for search, Matrix, DOWNSAMPLE_FACTOR
#include "visUtil.hpp"             // for frameID, modulo, monotonic_time

#include "fmt.hpp"  // for format
#include "json.hpp" // for json

#include <algorithm>  // for sort, max, min
#include <cmath>      // for NAN, cos, sin, acos, atan2, M_PI
#include <cstdio>     // for rename
#include <cstring>    // for memcpy, strnlen
#include <exception>  // for exception
#include <functional> // for bind
#include <hdf5.h>     // for H5*
#include <stdexcept>  // for runtime_error
#include <sys/stat.h> // for mkdir

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(SingleBeamWriter);

namespace {

using single_beam_search::DOWNSAMPLE_FACTOR;

// -- small HDF5 helpers (C API: exact layouts, as the baseband analysis tools read them) -------

void check(herr_t status, const char* what) {
    if (status < 0)
        throw std::runtime_error(fmt::format("HDF5 error: {:s}", what));
}

hid_t check_id(hid_t id, const char* what) {
    if (id < 0)
        throw std::runtime_error(fmt::format("HDF5 error: {:s}", what));
    return id;
}

hid_t vlen_string_type() {
    hid_t t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, H5T_VARIABLE);
    H5Tset_cset(t, H5T_CSET_UTF8);
    return t;
}

void attr_string(hid_t loc, const char* name, const std::string& value) {
    hid_t t = vlen_string_type();
    hid_t s = H5Screate(H5S_SCALAR);
    hid_t a = check_id(H5Acreate2(loc, name, t, s, H5P_DEFAULT, H5P_DEFAULT), name);
    const char* p = value.c_str();
    check(H5Awrite(a, t, &p), name);
    H5Aclose(a);
    H5Sclose(s);
    H5Tclose(t);
}

void attr_strings(hid_t loc, const char* name, const std::vector<std::string>& values) {
    hid_t t = vlen_string_type();
    hsize_t n = values.size();
    hid_t s = H5Screate_simple(1, &n, nullptr);
    hid_t a = check_id(H5Acreate2(loc, name, t, s, H5P_DEFAULT, H5P_DEFAULT), name);
    std::vector<const char*> p;
    for (auto& v : values)
        p.push_back(v.c_str());
    check(H5Awrite(a, t, p.data()), name);
    H5Aclose(a);
    H5Sclose(s);
    H5Tclose(t);
}

template<typename T>
void attr_scalar(hid_t loc, const char* name, hid_t type, T value) {
    hid_t s = H5Screate(H5S_SCALAR);
    hid_t a = check_id(H5Acreate2(loc, name, type, s, H5P_DEFAULT, H5P_DEFAULT), name);
    check(H5Awrite(a, type, &value), name);
    H5Aclose(a);
    H5Sclose(s);
}

/// complex64 as a compound of float "r" and "i", as the analysis tools expect
hid_t complex64_type() {
    hid_t t = H5Tcreate(H5T_COMPOUND, 8);
    H5Tinsert(t, "r", 0, H5T_NATIVE_FLOAT);
    H5Tinsert(t, "i", 4, H5T_NATIVE_FLOAT);
    return t;
}

hid_t dataset_1d(hid_t loc, const char* name, hid_t type, hsize_t n, const void* data) {
    hid_t s = H5Screate_simple(1, &n, nullptr);
    hid_t d = check_id(H5Dcreate2(loc, name, type, s, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), name);
    if (n > 0)
        check(H5Dwrite(d, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data), name);
    H5Sclose(s);
    return d;
}

} // namespace


SingleBeamWriter::SingleBeamWriter(Config& config, const std::string& unique_name,
                                   bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&SingleBeamWriter::main_thread, this)),
    _max_samples(config.get<int64_t>(unique_name, "max_samples")),
    _out_dir(config.get<std::string>(unique_name, "out_dir")),
    _layout_file(config.get<std::string>(unique_name, "layout_file")),
    _dm_range(config.get_default<double>(unique_name, "dm_range", 5.0)),
    _dm_search_errors(config.get_default<double>(unique_name, "dm_search_errors", 5.0)),
    _sample_s(Telescope::instance().seq_length_nsec() * 1e-9), in_beam(get_buffer("in_beam")),
    in_power(get_buffer("in_power")), in_norm(get_buffer("in_norm")),
    in_norm_ds(get_buffer("in_norm_ds")),
    _written_metric(
        Metrics::instance().add_counter("kotekan_singlebeam_events_written_total", unique_name)),
    _write_seconds_metric(
        Metrics::instance().add_gauge("kotekan_singlebeam_write_seconds", unique_name)),
    _search_seconds_metric(
        Metrics::instance().add_gauge("kotekan_singlebeam_search_seconds", unique_name)) {
    in_beam->require_frame_desc(SingleBeamMetadata::beam_frame_desc(_max_samples));
    in_power->require_frame_desc(BasebandDedisperser::power_desc(_max_samples));
    in_norm->require_frame_desc(BasebandDedisperser::norm_desc(_max_samples));
    in_norm_ds->require_frame_desc(BasebandDedisperser::norm_ds_desc(_max_samples));
    mkdir(_out_dir.c_str(), 0755);
    for (Buffer* b : {in_beam, in_power, in_norm, in_norm_ds})
        b->register_consumer(unique_name);
}


void SingleBeamWriter::main_thread() {
    std::thread writer(&SingleBeamWriter::writer_loop, this);
    frameID frame_id(in_beam);
    const int64_t N = _max_samples;
    while (!stop_thread) {
        // the four inputs carry the same frequency at the same frame index
        const uint8_t* frames[4];
        bool stopped = false;
        int i = 0;
        for (Buffer* b : {in_beam, in_power, in_norm, in_norm_ds})
            stopped =
                stopped || (frames[i++] = b->wait_for_full_frame(unique_name, frame_id)) == nullptr;
        if (stopped)
            break;
        auto meta = std::static_pointer_cast<SingleBeamMetadata>(in_beam->get_metadata(frame_id));
        EventData& ev = _events[meta->event_id];
        ev.event_id = meta->event_id;
        if (meta->end_of_event) {
            ev.expected = meta->event_nfreq;
            ev.marker = *meta;
        } else {
            auto fp = std::make_shared<FreqProduct>();
            fp->meta = *meta;
            const int64_t nt = std::min<int64_t>(meta->valid_to, N);
            const auto* beam = reinterpret_cast<const std::complex<float>*>(frames[0]);
            const float* power = reinterpret_cast<const float*>(frames[1]);
            const float* norm = reinterpret_cast<const float*>(frames[2]);
            const float* norm_ds = reinterpret_cast<const float*>(frames[3]);
            fp->beam.resize(2 * nt);
            fp->power.resize(2 * nt);
            for (int p = 0; p < 2; ++p) {
                std::memcpy(fp->beam.data() + p * nt, beam + p * N,
                            nt * sizeof(std::complex<float>));
                std::memcpy(fp->power.data() + p * nt, power + p * N, nt * sizeof(float));
            }
            fp->norm.assign(norm, norm + nt);
            fp->norm_ds.assign(norm_ds, norm_ds + nt / DOWNSAMPLE_FACTOR);
            ev.freqs.push_back(fp);
        }
        for (Buffer* b : {in_beam, in_power, in_norm, in_norm_ds})
            b->mark_frame_empty(unique_name, frame_id);
        frame_id++;

        // Frames stay in order from the beamformer's output on, so the marker comes after every
        // frequency of its event that made it: write what arrived.
        if (meta->end_of_event) {
            const int64_t got = static_cast<int64_t>(ev.freqs.size());
            if (got < ev.expected)
                WARN("Event {:d}: end of event with {:d} of {:d} frequencies; writing those",
                     ev.event_id, got, ev.expected);
            else
                INFO("Event {:d}: end of event, {:d} frequencies", ev.event_id, got);
            {
                std::lock_guard<std::mutex> lk(_queue_mtx);
                _queue.push_back(std::move(ev));
            }
            _events.erase(meta->event_id);
            _queue_cv.notify_one();
        }
    }
    {
        std::lock_guard<std::mutex> lk(_queue_mtx);
        _stop_writer = true;
    }
    _queue_cv.notify_all();
    writer.join();
}

void SingleBeamWriter::writer_loop() {
    while (true) {
        EventData ev;
        {
            std::unique_lock<std::mutex> lk(_queue_mtx);
            _queue_cv.wait(lk, [&] { return _stop_writer || !_queue.empty(); });
            if (_queue.empty())
                return;
            ev = std::move(_queue.front());
            _queue.pop_front();
        }
        try {
            write_event(ev);
        } catch (std::exception& e) {
            ERROR("Event {:d}: writing the single beam failed: {:s}", ev.event_id, e.what());
        }
    }
}


void SingleBeamWriter::write_event(EventData& ev) {
    const Telescope& tel = Telescope::instance();
    const double t0 = monotonic_time();
    auto& freqs = ev.freqs;
    std::sort(freqs.begin(), freqs.end(),
              [](const auto& a, const auto& b) { return a->meta.freq_id < b->meta.freq_id; });
    const hsize_t nf = freqs.size();
    int64_t ntime = 0, frames = 0, complete = 0, rfi = 0;
    for (auto& f : freqs) {
        ntime = std::max(ntime, f->meta.valid_to);
        frames += f->meta.nframes;
        complete += f->meta.nsamples_received >= f->meta.valid_to ? 1 : 0;
        rfi += f->meta.rfi ? 1 : 0;
    }
    const SingleBeamMetadata& m0 = ev.marker;
    const std::string calibrator(m0.calibrator, strnlen(m0.calibrator, sizeof(m0.calibrator)));

    // -- DM and width search on the channels not flagged as RFI ------------------------------
    single_beam_search::Matrix norm, norm_ds;
    std::vector<double> fmhz;
    std::vector<int64_t> fpga;
    {
        std::vector<std::shared_ptr<FreqProduct>> use;
        for (auto& f : freqs)
            if (!f->meta.rfi && f->meta.tail > 0)
                use.push_back(f);
        norm.rows = norm_ds.rows = use.size();
        norm.cols = ntime;
        norm_ds.cols = ntime / DOWNSAMPLE_FACTOR;
        norm.data.assign(norm.rows * norm.cols, NAN);
        norm_ds.data.assign(norm_ds.rows * norm_ds.cols, NAN);
        for (size_t i = 0; i < use.size(); ++i) {
            std::copy(use[i]->norm.begin(), use[i]->norm.end(), norm.row(i));
            std::copy(use[i]->norm_ds.begin(), use[i]->norm_ds.end(), norm_ds.row(i));
            fmhz.push_back(tel.to_freq_MHz(static_cast<freq_id_t>(use[i]->meta.freq_id)));
            fpga.push_back(static_cast<int64_t>(use[i]->meta.time0_fpga));
        }
    }
    // as the prototype: +-max(dm_range, dm_search_errors x the L1 DM error), unless the
    // event asked for its own range
    const double dm_range =
        m0.dm_range > 0 ? m0.dm_range : std::max(_dm_range, _dm_search_errors * m0.dm_error);
    const auto result = single_beam_search::search(norm, norm_ds, fmhz, fpga, m0.dm, dm_range);
    const double t_search = monotonic_time() - t0;

    // -- tiedbeam_locations: the pointing in CHIME's beam grid at 400 MHz (beam_model's
    //    get_position_from_equatorial, no telescope rotation) at the last channel's time0
    const double t_loc = freqs.empty() ? 0 : freqs.back()->meta.time0_ctime;
    const vec3d_t n = tel.vec_itrs_to_topo(
        tel.vec_cirs_to_itrs(tel.vec_cirs_from_ra_dec(m0.ra_cirs, m0.dec_cirs),
                             tel.get_EOP_at_time_ns(static_cast<int64_t>(t_loc * 1e9))));
    // n is (east, north, up); the grid's y is the elevation above the north horizon
    const double sin_phi = std::sqrt(std::max(0.0, 1 - n[1] * n[1]));
    const double x_deg = std::atan2(-n[0], n[2]) * sin_phi * 180 / M_PI;
    const double y_deg = std::asin(std::clamp(n[1], -1.0, 1.0)) * 180 / M_PI;
    // the file records J2000 when the event gave it, else the CIRS pointing
    const bool j2000 = std::isfinite(m0.ra) && std::isfinite(m0.dec);
    const double loc_ra = j2000 ? m0.ra : m0.ra_cirs, loc_dec = j2000 ? m0.dec : m0.dec_cirs;

    // -- the file ------------------------------------------------------------------------------
    const std::string path = fmt::format("{:s}/singlebeam_{:d}.h5", _out_dir, ev.event_id);
    const std::string tmp = path + ".tmp";
    hid_t f =
        check_id(H5Fcreate(tmp.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), "create file");
    try {
        attr_string(f, "__memh5_subclass", "baseband_analysis.core.bbdata.BBData");
        attr_scalar(f, "delta_time", H5T_NATIVE_DOUBLE, _sample_s);
        attr_scalar(f, "event_id", H5T_NATIVE_INT64, static_cast<int64_t>(ev.event_id));

        hid_t im = check_id(H5Gcreate2(f, "index_map", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                            "index_map");
        {
            // index_map/freq: (centre f8, id u4), packed
            hid_t t = H5Tcreate(H5T_COMPOUND, 12);
            H5Tinsert(t, "centre", 0, H5T_NATIVE_DOUBLE);
            H5Tinsert(t, "id", 8, H5T_NATIVE_UINT32);
            std::vector<uint8_t> buf(12 * nf);
            for (hsize_t i = 0; i < nf; ++i) {
                const double c = tel.to_freq_MHz(static_cast<freq_id_t>(freqs[i]->meta.freq_id));
                const uint32_t id = static_cast<uint32_t>(freqs[i]->meta.freq_id);
                std::memcpy(&buf[12 * i], &c, 8);
                std::memcpy(&buf[12 * i + 8], &id, 4);
            }
            H5Dclose(dataset_1d(im, "freq", t, nf, buf.data()));
            H5Tclose(t);
        }
        {
            // index_map/time: (offset_fpga u8, offset_s f8)
            hid_t t = H5Tcreate(H5T_COMPOUND, 16);
            H5Tinsert(t, "offset_fpga", 0, H5T_NATIVE_UINT64);
            H5Tinsert(t, "offset_s", 8, H5T_NATIVE_DOUBLE);
            std::vector<uint8_t> buf(16 * ntime);
            for (int64_t i = 0; i < ntime; ++i) {
                const uint64_t o = i;
                const double s = i * _sample_s;
                std::memcpy(&buf[16 * i], &o, 8);
                std::memcpy(&buf[16 * i + 8], &s, 8);
            }
            H5Dclose(dataset_1d(im, "time", t, ntime, buf.data()));
            H5Tclose(t);
        }
        {
            const int64_t beams[2] = {0, 1};
            H5Dclose(dataset_1d(im, "beam", H5T_NATIVE_INT64, 2, beams));
        }
        {
            // index_map/input: copied from the layout file, as written by export-layout
            hid_t lf =
                check_id(H5Fopen(_layout_file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), "layout_file");
            check(H5Ocopy(lf, "index_map_input", im, "input", H5P_DEFAULT, H5P_DEFAULT),
                  "copy index_map/input");
            H5Fclose(lf);
        }
        H5Gclose(im);

        {
            // time0: (fpga_count u8, ctime f8, ctime_offset f8) per frequency
            hid_t t = H5Tcreate(H5T_COMPOUND, 24);
            H5Tinsert(t, "fpga_count", 0, H5T_NATIVE_UINT64);
            H5Tinsert(t, "ctime", 8, H5T_NATIVE_DOUBLE);
            H5Tinsert(t, "ctime_offset", 16, H5T_NATIVE_DOUBLE);
            std::vector<uint8_t> buf(24 * nf);
            for (hsize_t i = 0; i < nf; ++i) {
                std::memcpy(&buf[24 * i], &freqs[i]->meta.time0_fpga, 8);
                std::memcpy(&buf[24 * i + 8], &freqs[i]->meta.time0_ctime, 8);
                std::memcpy(&buf[24 * i + 16], &freqs[i]->meta.time0_ctime_offset, 8);
            }
            hid_t d = dataset_1d(f, "time0", t, nf, buf.data());
            attr_strings(d, "axis", {"freq"});
            H5Dclose(d);
            H5Tclose(t);
        }
        {
            std::vector<double> recv;
            for (auto& fr : freqs)
                recv.push_back(fr->meta.first_packet_recv_time);
            hid_t d = dataset_1d(f, "first_packet_recv_time", H5T_NATIVE_DOUBLE, nf, recv.data());
            attr_strings(d, "axis", {"freq"});
            H5Dclose(d);
        }

        // tiedbeam_baseband and tiedbeam_power: (freq, beam, time), one frequency at a time
        hid_t ctype = complex64_type();
        const hsize_t dims[3] = {nf, 2, static_cast<hsize_t>(ntime)};
        hid_t fspace = H5Screate_simple(3, dims, nullptr);
        hid_t dbb = check_id(H5Dcreate2(f, "tiedbeam_baseband", ctype, fspace, H5P_DEFAULT,
                                        H5P_DEFAULT, H5P_DEFAULT),
                             "tiedbeam_baseband");
        hid_t dpw = check_id(H5Dcreate2(f, "tiedbeam_power", H5T_NATIVE_FLOAT, fspace, H5P_DEFAULT,
                                        H5P_DEFAULT, H5P_DEFAULT),
                             "tiedbeam_power");
        std::vector<std::complex<float>> cbuf(2 * ntime);
        std::vector<float> pbuf(2 * ntime);
        const hsize_t mdims[3] = {1, 2, static_cast<hsize_t>(ntime)};
        hid_t mspace = H5Screate_simple(3, mdims, nullptr);
        for (hsize_t i = 0; i < nf; ++i) {
            const auto& fr = *freqs[i];
            const int64_t nt = fr.meta.valid_to;
            std::fill(cbuf.begin(), cbuf.end(), std::complex<float>(NAN, NAN));
            std::fill(pbuf.begin(), pbuf.end(), NAN);
            for (int p = 0; p < 2; ++p) {
                std::copy(fr.beam.begin() + p * nt, fr.beam.begin() + (p + 1) * nt,
                          cbuf.begin() + p * ntime);
                std::copy(fr.power.begin() + p * nt, fr.power.begin() + (p + 1) * nt,
                          pbuf.begin() + p * ntime);
            }
            const hsize_t start[3] = {i, 0, 0};
            H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, mdims, nullptr);
            check(H5Dwrite(dbb, ctype, mspace, fspace, H5P_DEFAULT, cbuf.data()), "write baseband");
            check(H5Dwrite(dpw, H5T_NATIVE_FLOAT, mspace, fspace, H5P_DEFAULT, pbuf.data()),
                  "write power");
        }
        H5Sclose(mspace);
        attr_strings(dbb, "axis", {"freq", "beam", "time"});
        attr_string(dbb, "calibrator", calibrator);
        attr_scalar(dbb, "conjugate_beamform", H5T_NATIVE_INT64, int64_t(1));
        attr_scalar(dbb, "fill_value", ctype, std::complex<float>(NAN, NAN));
        attr_strings(dpw, "axis", {"freq", "beam", "time"});
        attr_string(dpw, "calibrator", calibrator);
        attr_scalar(dpw, "DM_coherent", H5T_NATIVE_DOUBLE, m0.dm);
        attr_scalar(dpw, "time_downsample_factor", H5T_NATIVE_INT64, int64_t(1));
        attr_scalar(dpw, "fill_value", H5T_NATIVE_FLOAT, static_cast<float>(NAN));
        H5Dclose(dbb);
        H5Dclose(dpw);
        H5Sclose(fspace);
        H5Tclose(ctype);

        {
            // tiedbeam_locations: (ra, dec, x_400MHz, y_400MHz f8, pol S1), packed
            hid_t s1 = H5Tcopy(H5T_C_S1);
            H5Tset_size(s1, 1);
            hid_t t = H5Tcreate(H5T_COMPOUND, 33);
            H5Tinsert(t, "ra", 0, H5T_NATIVE_DOUBLE);
            H5Tinsert(t, "dec", 8, H5T_NATIVE_DOUBLE);
            H5Tinsert(t, "x_400MHz", 16, H5T_NATIVE_DOUBLE);
            H5Tinsert(t, "y_400MHz", 24, H5T_NATIVE_DOUBLE);
            H5Tinsert(t, "pol", 32, s1);
            std::vector<uint8_t> buf(66);
            const char pols[2] = {'S', 'E'};
            for (int b = 0; b < 2; ++b) {
                std::memcpy(&buf[33 * b], &loc_ra, 8);
                std::memcpy(&buf[33 * b + 8], &loc_dec, 8);
                std::memcpy(&buf[33 * b + 16], &x_deg, 8);
                std::memcpy(&buf[33 * b + 24], &y_deg, 8);
                buf[33 * b + 32] = static_cast<uint8_t>(pols[b]);
            }
            hid_t d = dataset_1d(f, "tiedbeam_locations", t, 2, buf.data());
            attr_strings(d, "axis", {"beam"});
            H5Dclose(d);
            H5Tclose(t);
            H5Tclose(s1);
        }

        // the realtime extras
        attr_scalar(f, "realtime", H5T_NATIVE_INT64, int64_t(1));
        if (m0.beam_no >= 0)
            attr_scalar(f, "realtime_beam_no", H5T_NATIVE_INT64, m0.beam_no);
        nlohmann::json summary = {{"event_id", ev.event_id},
                                  {"freqs", nf},
                                  {"freqs_complete", complete},
                                  {"frames", frames},
                                  {"rfi_channels", rfi},
                                  {"ra", m0.ra},
                                  {"dec", m0.dec},
                                  {"ra_cirs", m0.ra_cirs},
                                  {"dec_cirs", m0.dec_cirs},
                                  {"pointing_frame", j2000 ? "J2000" : "CIRS"},
                                  {"dm", m0.dm},
                                  {"dm_error", m0.dm_error},
                                  {"dm_range", dm_range},
                                  {"calibrator", calibrator},
                                  {"writer", "kotekan"}};
        attr_string(f, "realtime_summary", summary.dump());
        attr_string(f, "realtime_search", single_beam_search::to_json_string(result, rfi));
    } catch (...) {
        H5Fclose(f);
        std::remove(tmp.c_str());
        throw;
    }
    H5Fclose(f);
    if (std::rename(tmp.c_str(), path.c_str()) != 0)
        throw std::runtime_error(fmt::format("could not rename {:s} to {:s}", tmp, path));

    const double t_done = monotonic_time();
    const double total = t_done - t0;
    _written_metric.inc();
    _write_seconds_metric.set(total);
    _search_seconds_metric.set(t_search);
    INFO("Event {:d}: wrote {:s}: {:d} frequencies ({:d} complete, {:d} RFI), DM {:.3f} (L1 "
         "{:.2f}, {:d} trials), best width {:.4f} ms, S/N {:.1f}; search {:.2f} s, total {:.2f} s",
         ev.event_id, path, nf, complete, rfi, result.dm, m0.dm, result.dm_trials,
         result.best_width_samples * _sample_s * 1e3, result.best_snr, t_search, total);
}
