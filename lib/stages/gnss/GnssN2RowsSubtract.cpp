#include "GnssN2RowsSubtract.hpp"

#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "chordMetadata.hpp"     // for chordMetadata
#include "gnssRowsSubtract.hpp"  // for prompt_vectors, project_off, add_outer_lower
#include "kotekanLogging.hpp"    // for INFO, WARN, FATAL_ERROR
#include "prometheusMetrics.hpp" // for Metrics
#include "restServer.hpp"        // for restServer, connectionInstance

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <thread>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(GnssN2RowsSubtract);

namespace {
constexpr int32_t RSUB_VERSION = 1;
constexpr int32_t RSUB_MAGIC = 0x42555352; // "RSUB"
constexpr size_t MAX_QUEUE = 48;           // entries held per input, the oldest dropped
} // namespace

GnssN2RowsSubtract::GnssN2RowsSubtract(Config& config, const std::string& unique_name,
                                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssN2RowsSubtract::main_thread, this)),
    num_elements(config.get_default<int>(unique_name, "num_elements", 128)),
    num_local_freq(config.get<int>(unique_name, "num_local_freq")),
    n_live(config.get_default<int>(unique_name, "n_live", 128)),
    hops_per_record(config.get_default<int>(unique_name, "hops_per_record", 2048)),
    samples_per_data_set(config.get<int>(unique_name, "samples_per_data_set")),
    samples_per_hop(config.get_default<int64_t>(unique_name, "samples_per_hop", 16384)),
    frames_per_bin(config.get_default<int>(unique_name, "frames_per_bin", 512)),
    every_frames(config.get_default<int>(unique_name, "every_frames", 1)),
    frames_total(Metrics::instance().add_counter("kotekan_gnss_rows_subtract_frames_total",
                                                 unique_name, {"result"})),
    vectors_gauge(Metrics::instance().add_gauge("kotekan_gnss_rows_subtract_vectors", unique_name)),
    ms_gauge(Metrics::instance().add_gauge("kotekan_gnss_rows_subtract_frame_ms", unique_name)) {
    stations = config.get<std::vector<int>>(unique_name, "stations");
    n = (int)stations.size();
    if (n < 1 || !std::is_sorted(stations.begin(), stations.end()))
        FATAL_ERROR("GnssN2RowsSubtract: stations must be non-empty and ascending");
    for (const int s : stations)
        if (s < 0 || s >= num_elements || s >= n_live)
            FATAL_ERROR("GnssN2RowsSubtract: station {:d} is outside [0, {:d})", s,
                        std::min(num_elements, n_live));
    ntri = (size_t)n * (n + 1) / 2;
    rows = gnss_gpu::gpu_rows(config, config.get<std::string>(unique_name, "rows_path"));
    // Rows given by their bands learn their channels and freq_ids from the tiles' frames.
    band = rows[0].band;
    if (band) {
        row_fids.resize(rows.size());
        kotekan::restServer::instance().register_get_callback(
            unique_name + "/comb", [this](kotekan::connectionInstance& conn) {
                std::lock_guard<std::mutex> lk(comb_mtx);
                std::map<std::string, std::string> q = conn.get_query();
                conn.send_json_reply(
                    gnss::comb_reply(watch, combs, q.count("chain") ? q["chain"] : ""));
            });
    } else {
        row_fids = config.get<std::vector<std::vector<int32_t>>>(unique_name, "row_freq_ids");
        if (row_fids.size() != rows.size())
            FATAL_ERROR("GnssN2RowsSubtract: row_freq_ids has {:d} rows, gnss_rows {:d}",
                        row_fids.size(), rows.size());
        for (size_t r = 0; r < rows.size(); ++r)
            if (row_fids[r].size() != rows[r].channels.size())
                FATAL_ERROR("GnssN2RowsSubtract: row_freq_ids[{:d}] has {:d} channels, {:s} {:d}",
                            r, row_fids[r].size(), rows[r].name, rows[r].channels.size());
    }
    if (frames_per_bin < 1 || every_frames < 1 || samples_per_hop < 1 || hops_per_record < 1
        || samples_per_data_set % hops_per_record != 0)
        FATAL_ERROR("GnssN2RowsSubtract: frames_per_bin, samples_per_hop and hops_per_record must "
                    "be positive, as every_frames, and hops_per_record divide "
                    "samples_per_data_set");
    xtab = gnss_n2proj::extract_table(gnss_n2proj::Layout{num_elements}, stations);

    live_buf = get_buffer("live_buf");
    live_buf->register_consumer(unique_name);
    basis_buf = get_buffer("basis_buf");
    basis_buf->register_consumer(unique_name);
    tiles_buf = get_buffer("rows_tiles_buf");
    tiles_buf->register_consumer(unique_name);
    ctl_buf = get_buffer("rows_ctl_buf");
    ctl_buf->register_consumer(unique_name);
    out_buf = get_buffer("out_buf");
    out_buf->register_producer(unique_name);
    out_bytes = 64 + (4 * (size_t)n + 7) / 8 * 8 + (size_t)num_local_freq * (16 + 16 * ntri);
    if ((size_t)out_buf->frame_size < out_bytes)
        FATAL_ERROR("GnssN2RowsSubtract: out_buf frames of {:d} bytes, need {:d}",
                    out_buf->frame_size, out_bytes);
}

GnssN2RowsSubtract::~GnssN2RowsSubtract() {
    if (band)
        kotekan::restServer::instance().remove_get_callback(unique_name + "/comb");
}

void GnssN2RowsSubtract::plan_rows(const std::vector<int>& coarse_freq) {
    std::map<std::string, gnss::ChainComb> c;
    for (size_t r = 0; r < rows.size(); ++r) {
        c[rows[r].name] = gnss_gpu::plan_row(rows[r], coarse_freq);
        row_fids[r].assign(c[rows[r].name].freq_ids.begin(), c[rows[r].name].freq_ids.end());
    }
    std::lock_guard<std::mutex> lk(comb_mtx);
    watch.plan(coarse_freq);
    combs = std::move(c);
}

void GnssN2RowsSubtract::live_reader() {
    const gnss_n2proj::Layout L{num_elements};
    const size_t per_freq = L.per_freq();
    int id = 0;
    while (!stop_thread) {
        const uint8_t* f = live_buf->wait_for_full_frame(unique_name, id);
        if (f == nullptr)
            break;
        int32_t hh[4];
        std::memcpy(hh, f + 16, sizeof(hh));
        const auto meta = std::dynamic_pointer_cast<chordMetadata>(live_buf->get_metadata(id));
        // The slots are the comb's live channels, at most num_local_freq.
        const int S = hh[1];
        if (hh[0] != gnss_n2proj::LIVE_VERSION || S < 1 || S > num_local_freq
            || hh[2] != (int32_t)per_freq || hh[3] != gnss_n2proj::LIVE_MAGIC || !meta
            || !meta->has_coarse_freq() || (int)meta->get_coarse_freq().size() != S) {
            frames_total.labels({"bad_live"}).inc();
        } else {
            LiveEntry e;
            std::memcpy(&e.seq, f, sizeof(int64_t));
            std::memcpy(&e.src_seq, f + 8, sizeof(int64_t));
            const std::vector<int> fids = meta->get_coarse_freq();
            e.fid.assign(fids.begin(), fids.end());
            e.k.resize(S);
            std::memcpy(e.k.data(), f + 64, 4 * (size_t)S);
            const int32_t* proj =
                (const int32_t*)(f + gnss_n2proj::live_head_bytes(S)) + (size_t)S * per_freq;
            e.proj.resize((size_t)S * ntri);
            for (int s = 0; s < S; ++s) {
                const int32_t* blk = proj + (size_t)s * per_freq;
                cf* out = &e.proj[(size_t)s * ntri];
                for (size_t t = 0; t < ntri; ++t)
                    out[t] = cf((float)blk[xtab[t]], (float)blk[xtab[t] + 1]);
            }
            std::lock_guard<std::mutex> lk(mtx);
            live_q.push_back(std::move(e));
            if (live_q.size() > MAX_QUEUE) {
                live_q.pop_front();
                frames_total.labels({"behind"}).inc();
            }
        }
        live_buf->mark_frame_empty(unique_name, id);
        id = (id + 1) % live_buf->num_frames;
        cv.notify_all();
    }
}

void GnssN2RowsSubtract::basis_reader() {
    int id = 0;
    while (!stop_thread) {
        const uint8_t* f = basis_buf->wait_for_full_frame(unique_name, id);
        if (f == nullptr)
            break;
        int32_t head[7];
        std::memcpy(head, f + 8, sizeof(head));
        const int version = head[0], nb = head[1], n_slots = head[3], k_slot = head[4];
        const size_t slot_bytes = (size_t)head[5];
        bool ok = head[6] == gnss_n2proj::BASIS_MAGIC && nb == n && n_slots >= 1
                  && n_slots <= num_local_freq && k_slot >= 0
                  && (version == gnss_n2proj::BASIS_VERSION
                      || version == gnss_n2proj::BASIS_VERSION_MODEL)
                  && std::memcmp(f + 64, stations.data(), 4 * (size_t)n) == 0;
        size_t hb = gnss_n2proj::basis_head_bytes(n);
        if (ok && version == gnss_n2proj::BASIS_VERSION_MODEL) {
            int32_t n_pairs = 0;
            std::memcpy(&n_pairs, f + hb, sizeof(n_pairs));
            hb = gnss_n2proj::basis_head_bytes(n, n_pairs);
        }
        ok = ok && hb + (size_t)n_slots * slot_bytes <= (size_t)basis_buf->frame_size
             && slot_bytes >= gnss_n2proj::basis_slot_bytes(k_slot, n);
        if (!ok) {
            frames_total.labels({"bad_basis"}).inc();
        } else {
            BasisEntry e;
            std::memcpy(&e.src_seq, f + gnss_n2proj::BASIS_SRC_SEQ, sizeof(int64_t));
            e.k_slot = k_slot;
            e.fid.resize(n_slots);
            e.k.resize(n_slots);
            e.q.resize((size_t)n_slots * k_slot * n);
            for (int s = 0; s < n_slots; ++s) {
                const uint8_t* sl = f + hb + (size_t)s * slot_bytes;
                int32_t sh[2];
                std::memcpy(sh, sl, sizeof(sh));
                e.fid[s] = sh[0];
                e.k[s] = std::max(0, std::min(sh[1], k_slot));
                std::memcpy(&e.q[(size_t)s * k_slot * n], sl + 16, sizeof(cf) * (size_t)e.k[s] * n);
            }
            std::lock_guard<std::mutex> lk(mtx);
            basis_q.push_back(std::move(e));
            if (basis_q.size() > MAX_QUEUE)
                basis_q.pop_front();
        }
        basis_buf->mark_frame_empty(unique_name, id);
        id = (id + 1) % basis_buf->num_frames;
        cv.notify_all();
    }
}

void GnssN2RowsSubtract::rows_reader() {
    int id = 0;
    size_t fg_total = 0;
    for (const gnss_gpu::GpuRow& r : rows)
        fg_total += r.max_chan;
    const size_t rec_words = (size_t)tiles_buf->frame_size / sizeof(int32_t);
    while (!stop_thread) {
        const uint8_t* tiles = tiles_buf->wait_for_full_frame(unique_name, id);
        if (tiles == nullptr)
            break;
        const uint8_t* ctl = ctl_buf->wait_for_full_frame(unique_name, id);
        if (ctl == nullptr)
            break;
        if (band) {
            const auto meta = std::dynamic_pointer_cast<chordMetadata>(tiles_buf->get_metadata(id));
            if (!meta || !meta->has_coarse_freq())
                FATAL_ERROR("GnssN2RowsSubtract: {:s} carries no coarse_freq, which gnss_rows "
                            "given by their bands need",
                            tiles_buf->buffer_name);
            const std::vector<int> cf = meta->get_coarse_freq();
            if (!watch.planned())
                plan_rows(cf);
            else if (watch.changed(cf))
                FATAL_ERROR("{:s}", watch.change_message(unique_name, cf));
        }
        // n_rec from the header of the first row with channels on this comb; the tiles frame is
        // n_rec x fg_total x n_tile tiles.
        size_t r0 = 0;
        while (r0 < rows.size() && rows[r0].channels.empty())
            ++r0;
        const int n_rec =
            r0 < rows.size() ? ((const gnss_gpu::FrameHdr*)(ctl + rows[r0].ctl_offset))->n_rec : 0;
        const size_t per_tile_chan = n_rec > 0 ? rec_words / ((size_t)n_rec * fg_total * 512) : 0;
        if (n_rec < 1 || per_tile_chan * n_rec * fg_total * 512 != rec_words
            || (int64_t)n_rec * hops_per_record != samples_per_data_set) {
            frames_total.labels({"bad_rows"}).inc();
        } else {
            RowsEntry e;
            std::memcpy(&e.sample0, ctl + rows[r0].ctl_offset + 16, sizeof(int64_t));
            for (size_t r = 0; r < rows.size(); ++r)
                gnss_gpu::prompt_vectors(ctl + rows[r].ctl_offset, (const int32_t*)tiles, rows[r],
                                         (int)fg_total, (int)per_tile_chan, num_elements, n_live,
                                         hops_per_record, stations, row_fids[r], e.fid, e.u);
            std::lock_guard<std::mutex> lk(mtx);
            rows_q.push_back(std::move(e));
            if (rows_q.size() > MAX_QUEUE)
                rows_q.pop_front();
        }
        ctl_buf->mark_frame_empty(unique_name, id);
        tiles_buf->mark_frame_empty(unique_name, id);
        id = (id + 1) % tiles_buf->num_frames;
        cv.notify_all();
    }
}

void GnssN2RowsSubtract::add_frame(const LiveEntry& L, const BasisEntry& B, const RowsEntry& R) {
    const int S = (int)L.fid.size();
    if (bin_fid.empty()) {
        bin_fid = L.fid;
        bin_frames.assign(S, 0);
        bin_vec.assign(S, 0);
        sum_proj.assign((size_t)S * ntri * 2, 0.0);
        sum_corr.assign((size_t)S * ntri * 2, 0.0);
    }
    fr_re.resize(ntri);
    fr_im.resize(ntri);
    // The vectors by channel
    std::vector<std::vector<int>> by_slot(S);
    for (size_t v = 0; v < R.fid.size(); ++v)
        for (int s = 0; s < S; ++s)
            if (R.fid[v] == L.fid[s]) {
                by_slot[s].push_back((int)v);
                break;
            }
    for (int s = 0; s < S; ++s) {
        if (L.fid[s] != bin_fid[s] || B.fid[s] != L.fid[s] || B.k[s] != L.k[s])
            continue;
        const int m = (int)by_slot[s].size(), k = B.k[s];
        std::fill(fr_re.begin(), fr_re.end(), 0.0f);
        std::fill(fr_im.begin(), fr_im.end(), 0.0f);
        if (m > 0) {
            qr.resize((size_t)k * n);
            qi.resize((size_t)k * n);
            const cf* q = &B.q[(size_t)s * B.k_slot * n];
            for (size_t i = 0; i < (size_t)k * n; ++i) {
                qr[i] = q[i].real();
                qi[i] = q[i].imag();
            }
            ur.resize((size_t)m * n);
            ui.resize((size_t)m * n);
            for (int j = 0; j < m; ++j) {
                const cf* u = &R.u[(size_t)by_slot[s][j] * n];
                for (int i = 0; i < n; ++i) {
                    ur[(size_t)j * n + i] = u[i].real();
                    ui[(size_t)j * n + i] = u[i].imag();
                }
            }
            gnss_gpu::project_off(n, k, qr.data(), qi.data(), m, ur.data(), ui.data(), coef);
            for (int j = 0; j < m; ++j)
                gnss_gpu::add_outer_lower(n, &ur[(size_t)j * n], &ui[(size_t)j * n], fr_re.data(),
                                          fr_im.data());
        }
        double* sp = &sum_proj[(size_t)s * ntri * 2];
        double* sc = &sum_corr[(size_t)s * ntri * 2];
        const cf* pj = &L.proj[(size_t)s * ntri];
        for (size_t t = 0; t < ntri; ++t) {
            sp[2 * t] += pj[t].real();
            sp[2 * t + 1] += pj[t].imag();
            sc[2 * t] += fr_re[t];
            sc[2 * t + 1] += fr_im[t];
        }
        ++bin_frames[s];
        bin_vec[s] += m;
    }
    if (bin_seq0 < 0)
        bin_seq0 = L.seq;
    bin_seq1 = L.seq;
}

bool GnssN2RowsSubtract::emit_bin() {
    if (bin_fid.empty())
        return true;
    uint8_t* f = out_buf->wait_for_empty_frame(unique_name, out_id);
    if (f == nullptr)
        return false;
    std::memset(f, 0, out_bytes);
    const int32_t head[5] = {RSUB_VERSION, n, (int32_t)bin_fid.size(), frames_per_bin, RSUB_MAGIC};
    std::memcpy(f, &bin_seq0, sizeof(int64_t));
    std::memcpy(f + 8, &bin_seq1, sizeof(int64_t));
    std::memcpy(f + 16, head, sizeof(head));
    std::memcpy(f + 64, stations.data(), 4 * (size_t)n);
    uint8_t* p = f + 64 + (4 * (size_t)n + 7) / 8 * 8;
    for (size_t s = 0; s < bin_fid.size(); ++s) {
        const int32_t sh[4] = {bin_fid[s], bin_frames[s], bin_vec[s], 0};
        std::memcpy(p, sh, sizeof(sh));
        auto* pp = (cf*)(p + 16);
        auto* pc = pp + ntri;
        const double* sp = &sum_proj[(size_t)s * ntri * 2];
        const double* sc = &sum_corr[(size_t)s * ntri * 2];
        for (size_t t = 0; t < ntri; ++t) {
            pp[t] = cf((float)sp[2 * t], (float)sp[2 * t + 1]);
            pc[t] = cf((float)sc[2 * t], (float)sc[2 * t + 1]);
        }
        p += 16 + 16 * ntri;
    }
    out_buf->mark_frame_full(unique_name, out_id);
    out_id = (out_id + 1) % out_buf->num_frames;
    bin_fid.clear();
    bin_seq0 = bin_seq1 = -1;
    return true;
}

void GnssN2RowsSubtract::main_thread() {
    std::thread t_live(&GnssN2RowsSubtract::live_reader, this);
    std::thread t_basis(&GnssN2RowsSubtract::basis_reader, this);
    std::thread t_rows(&GnssN2RowsSubtract::rows_reader, this);
    while (!stop_thread) {
        LiveEntry L;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait_for(lk, std::chrono::milliseconds(500),
                        [this] { return stop_thread || !live_q.empty(); });
            if (stop_thread || live_q.empty())
                continue;
            // The rows of a frame may land after its live blocks: wait for them a little.
            const int64_t want = live_q.front().seq * samples_per_hop;
            cv.wait_for(lk, std::chrono::milliseconds(200), [this, want] {
                return stop_thread || (!rows_q.empty() && rows_q.back().sample0 >= want);
            });
            L = std::move(live_q.front());
            live_q.pop_front();
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t want = L.seq * samples_per_hop;
        BasisEntry B;
        RowsEntry R;
        bool have_b = false, have_r = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (const BasisEntry& b : basis_q)
                if (b.src_seq == L.src_seq && b.fid.size() == L.fid.size()) {
                    B = b;
                    have_b = true;
                }
            while (!rows_q.empty() && rows_q.front().sample0 < want)
                rows_q.pop_front();
            if (!rows_q.empty() && rows_q.front().sample0 == want) {
                R = std::move(rows_q.front());
                rows_q.pop_front();
                have_r = true;
            }
        }
        // The bin: frames_per_bin frames on the absolute frame count.
        const int64_t b = L.seq / ((int64_t)samples_per_data_set * frames_per_bin);
        if (b != bin) {
            if (!emit_bin())
                break;
            bin = b;
        }
        if ((L.seq / samples_per_data_set) % every_frames != 0)
            frames_total.labels({"skipped"}).inc();
        else if (L.src_seq < 0 || !have_b)
            frames_total.labels({"no_basis"}).inc();
        else if (!have_r)
            frames_total.labels({"no_rows"}).inc();
        else if (!bin_fid.empty() && bin_fid.size() != L.fid.size())
            frames_total.labels({"bad_live"}).inc();
        else {
            add_frame(L, B, R);
            frames_total.labels({"added"}).inc();
            vectors_gauge.set((double)R.fid.size());
        }
        ms_gauge.set(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count());
    }
    // The readers return when the pipeline's shutdown releases their waits.
    t_live.join();
    t_basis.join();
    t_rows.join();
}
