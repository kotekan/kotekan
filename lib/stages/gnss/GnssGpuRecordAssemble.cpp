#include "GnssGpuRecordAssemble.hpp"

#include "GnssChanMetadata.hpp"
#include "StageFactory.hpp"
#include "chordMetadata.hpp"    // for chordMetadata, get_chord_metadata
#include "gnssChanPower.hpp"    // for ChanPower
#include "gnssCombPlan.hpp"     // for plan_real_comb, ChainComb, CombWatch, comb_reply
#include "gnssProjSubspace.hpp" // for ProjBoard

#include <algorithm>     // for replace, any_of
#include <cstring>       // for memset
#include <fmt/ranges.h>  // for vector formatting
#include <map>           // for map
#include <set>           // for set
#include <sys/syscall.h> // for SYS_gettid
#include <unistd.h>      // for syscall

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(GnssGpuRecordAssemble);

const std::vector<std::string> GnssGpuRecordAssemble::ROW_KEYS = {"out_buf", "prns", "channel_ids"};
const std::vector<std::string> GnssGpuRecordAssemble::ROW_ONLY_KEYS = {"beam_cube_chain",
                                                                       "chain",
                                                                       "cube_buf",
                                                                       "ctl_buf",
                                                                       "elem_sum_shared_ref",
                                                                       "fg_total",
                                                                       "gnss_row",
                                                                       "in_buf",
                                                                       "lane_transfer_freq_ids",
                                                                       "lane_transfer_prn_freq_ids",
                                                                       "lane_transfer_prns",
                                                                       "rec_row",
                                                                       "record_cp_mod_chips",
                                                                       "tiles_buf"};

namespace {

/// Bit c: channel @p ids[c] is in the second Nyquist zone of real input of hop @p fft_len.
uint64_t second_zone(const std::vector<int>& ids, int64_t fft_len) {
    uint64_t mask = 0;
    for (size_t c = 0; c < ids.size() && c < 64; ++c)
        if ((int64_t)ids[c] > fft_len / 2)
            mask |= 1ULL << c;
    return mask;
}

} // namespace

std::vector<std::string> GnssGpuRecordAssemble::row_keys(Config& config,
                                                         const std::string& unique_name) {
    std::vector<std::string> keys = ROW_KEYS;
    if (config.exists(unique_name, "out_buf"))
        std::replace(keys.begin(), keys.end(), std::string("out_buf"), std::string("rec_row"));
    // Rows that name their band, not their channels, all do.
    if (config.exists(unique_name, "chains"))
        for (const auto& row : config.get_value(unique_name, "chains"))
            if (row.is_object() && row.contains("band_freq_ids"))
                std::replace(keys.begin(), keys.end(), std::string("channel_ids"),
                             std::string("band_freq_ids"));
    return keys;
}

GnssGpuRecordAssemble::Row::Row(Config& config, const gnss::HostRow& row, double (*clock_s)()) :
    chain(config, row.cfg_path, row.name, gnss::ProjBoard::instance(), gnss::ChanPower::instance(),
          clock_s) {}

GnssGpuRecordAssemble::GnssGpuRecordAssemble(Config& config, const std::string& unique_name,
                                             bufferContainer& buffer_container,
                                             double (*clock_s)()) :
    Stage(config, unique_name, buffer_container,
          std::bind(&GnssGpuRecordAssemble::main_thread, this)),
    _host_rows(gnss::host_rows(config, unique_name, "_n2assemble", row_keys(config, unique_name),
                               ROW_ONLY_KEYS)) {
    _workers = gnss::host_workers(config, unique_name, _host_rows);
    // A host block's out_buf is every row's: the GPU half's record buffer.
    if (!_host_rows[0].key.empty() && config.exists(unique_name, "out_buf"))
        _rec_buf = get_buffer("out_buf");
    std::vector<gnss::RecRow> rec_rows;
    // Each row's broker chain: its gnss_row's or its own chain, empty with neither.
    std::vector<std::string> chains;
    std::vector<std::vector<gnss::RestVerb>> verbs;
    for (const gnss::HostRow& hr : _host_rows) {
        // Exact paths: a row must not take its input from the host block or the root.
        const bool in = config.exists(hr.cfg_path, "in_buf");
        const bool tiles = config.exists(hr.cfg_path, "tiles_buf");
        if (in == tiles || tiles != config.exists(hr.cfg_path, "ctl_buf"))
            FATAL_ERROR("{:s}: set in_buf, or tiles_buf and ctl_buf", hr.name);
        if (config.exists(hr.cfg_path, "gnss_row") != config.exists(hr.cfg_path, "fg_total")
            || (in && config.exists(hr.cfg_path, "gnss_row")))
            FATAL_ERROR("{:s}: gnss_row and fg_total go together, with tiles_buf", hr.name);
        Row& row = _rows.emplace_back(config, hr, clock_s);
        const bool band = !row.chain.band().empty();
        if (in && band)
            FATAL_ERROR("{:s}: band_freq_ids needs tiles_buf and ctl_buf, whose metadata names the "
                        "comb",
                        hr.name);
        if (in) {
            row.in_buf =
                buffer_container.get_buffer(config.get<std::string>(hr.cfg_path, "in_buf"));
        } else {
            row.tiles_buf =
                buffer_container.get_buffer(config.get<std::string>(hr.cfg_path, "tiles_buf"));
            row.ctl_buf =
                buffer_container.get_buffer(config.get<std::string>(hr.cfg_path, "ctl_buf"));
            const int hops_per_record = config.get<int>(hr.cfg_path, "hops_per_record");
            row.epl_shape = {
                config.get<int>(hr.cfg_path, "num_elements"),
                config.get_default<int>(hr.cfg_path, "num_synth", 128),
                config.get<int>(hr.cfg_path, "n_elements"),
                row.chain.max_chan(),
                (int)config.get<std::vector<int>>(hr.cfg_path, "prns").size(),
                config.get_default<int>(hr.cfg_path, "lanes_per_slot", gnss_gpu::LANES_FULL),
                hops_per_record,
                config.get<int>(hr.cfg_path, "samples_per_data_set") / hops_per_record};
            if (config.exists(hr.cfg_path, "gnss_row"))
                read_gpu_row(config, hr, row);
            row.epl_shape.check(hr.name, row.tiles_buf->frame_size);
            row.fft_len = config.get<int64_t>(hr.cfg_path, "fft_len");
            // Second-Nyquist-zone channels (ids above fft_len / 2 on real input): the injector
            // packs their replica unconjugated (GnssCudaDespread::second_zone_mask), so their
            // tiles are conjugated back here. Both sides read the same channel_ids, or plan the
            // same comb.
            row.real_input =
                config.get_default<std::string>(hr.cfg_path, "input_type", "real") == "real";
            if (row.real_input && !band) {
                row.epl_shape.conj_mask = second_zone(
                    config.get<std::vector<int>>(hr.cfg_path, "channel_ids"), row.fft_len);
                if (row.epl_shape.conj_mask)
                    INFO("{:s}: second-Nyquist-zone channels {:#x} (conjugated tiles)", hr.name,
                         (unsigned long long)row.epl_shape.conj_mask);
            }
            row.epl_bytes = gnss_gpu::frame_bytes(row.epl_shape.n_prn, row.epl_shape.n_chan,
                                                  gnss_gpu::ROWS_PLAIN, row.epl_shape.n_live);
            row.epl.reset(new uint8_t[row.epl_bytes]);
        }
        if (_rec_buf) {
            if (config.exists(hr.cfg_path, "out_buf"))
                FATAL_ERROR("{:s}: row {:s} sets out_buf, which the host block sets for every row",
                            unique_name, hr.key);
            const gnss::RecRow rec =
                gnss::rec_row(config.get<nlohmann::json>(hr.cfg_path, "rec_row"));
            row.chain.check_rec_row(rec);
            if (config.exists(hr.cfg_path, "gnss_row")
                && rec.chain_id
                       != gnss_gpu::gpu_row(config.get<nlohmann::json>(hr.cfg_path, "gnss_row"))
                              .chain_id)
                FATAL_ERROR("{:s}: rec_row has chain_id {:d}, its gnss_row another", hr.name,
                            rec.chain_id);
            row.out_buf = _rec_buf;
            row.rec_offset = rec.offset;
            row.rec_bytes = rec.bytes;
            rec_rows.push_back(rec);
        } else {
            if (config.exists(hr.cfg_path, "rec_row"))
                FATAL_ERROR("{:s}: rec_row is set, but the host block sets no out_buf for its "
                            "rows",
                            hr.name);
            row.out_buf =
                buffer_container.get_buffer(config.get<std::string>(hr.cfg_path, "out_buf"));
            row.producer = hr.name;
            row.out_buf->register_producer(row.producer);
            row.chain.check_out_buf(row.out_buf);
        }
        if (row.chain.cube_on()) {
            const std::string cbuf = config.get<std::string>(hr.cfg_path, "cube_buf");
            row.cube_out_buf = buffer_container.get_buffer(cbuf);
            row.cube_out_buf->register_producer(hr.name);
            row.chain.check_cube_buf(cbuf, row.cube_out_buf);
        }
        chains.push_back(config.exists(hr.cfg_path, "chain")
                             ? config.get<std::string>(hr.cfg_path, "chain")
                             : "");
        if (config.exists(hr.cfg_path, "gnss_row")) {
            const std::string c =
                gnss_gpu::gpu_row(config.get<nlohmann::json>(hr.cfg_path, "gnss_row")).chain;
            if (!chains.back().empty() && chains.back() != c)
                FATAL_ERROR("{:s}: chain {:s}, but its gnss_row is chain {:s}", hr.name,
                            chains.back(), c);
            chains.back() = c;
        }
        verbs.push_back(row.chain.rest_verbs());
    }
    if (_rec_buf) {
        _rec_dir = std::make_unique<gnss::RecDir>(unique_name, rec_rows, _rec_buf);
        for (const gnss::HostWorker& w : _workers) {
            _rec_buf->register_producer(w.name);
            for (size_t i : w.rows) {
                Row& row = _rows[i];
                row.producer = w.name;
                row.marks = i == w.rows.back();
                row.dir_row = _rec_dir->find((int64_t)row.rec_offset);
                row.shares_worker = w.rows.size() > 1;
            }
        }
    }
    for (const gnss::HostWorker& w : _workers)
        register_inputs(w);
    gnss::rest_register_rows(unique_name, _host_rows, chains, verbs, _rest_paths);
    if (std::any_of(_rows.begin(), _rows.end(),
                    [](const Row& r) { return !r.chain.band().empty(); }))
        gnss::rest_register_unique(
            unique_name + "/comb", [this](kotekan::connectionInstance& conn) { get_comb(conn); },
            _rest_paths);
}

void GnssGpuRecordAssemble::get_comb(kotekan::connectionInstance& conn) {
    std::lock_guard<std::mutex> lk(_comb_mtx);
    std::map<std::string, gnss::ChainComb> combs;
    std::vector<std::string> chains;
    const gnss::CombWatch* watch = nullptr;
    for (const Row& row : _rows) {
        chains.push_back(row.chain_name);
        if (row.watch.planned()) {
            combs[row.chain_name] = row.comb;
            watch = &row.watch;
        }
    }
    gnss::reply_comb(conn, unique_name + "/comb", watch ? *watch : gnss::CombWatch(), combs,
                     chains);
}

void GnssGpuRecordAssemble::register_inputs(const gnss::HostWorker& w) {
    std::set<Buffer*> taken;
    for (size_t a = 0; a < w.rows.size(); ++a) {
        const Row& row = _rows[w.rows[a]];
        bool shared = false;
        for (size_t b = 0; b < a && row.tiles_buf; ++b)
            shared = shared
                     || (_rows[w.rows[b]].tiles_buf == row.tiles_buf
                         && _rows[w.rows[b]].ctl_buf == row.ctl_buf);
        if (shared)
            continue;
        for (Buffer* b : {row.in_buf, row.tiles_buf, row.ctl_buf}) {
            if (b == nullptr)
                continue;
            if (!taken.insert(b).second)
                FATAL_ERROR("{:s}: {:s} reads {:s} for two rows that do not share both tiles_buf "
                            "and ctl_buf",
                            _host_rows[w.rows[a]].name, w.name, b->buffer_name);
            b->register_consumer(w.name);
        }
    }
}

GnssGpuRecordAssemble::~GnssGpuRecordAssemble() {
    gnss::release_host(_host_rows, _rest_paths);
}

void GnssGpuRecordAssemble::main_thread() {
    if (_workers[0].cpus.empty()) {
        gnss::run_rows(_workers.size(), get_cpu_affinity(),
                       std::bind(&GnssGpuRecordAssemble::run_worker, this, std::placeholders::_1));
        return;
    }
    std::vector<std::string> names;
    std::vector<std::vector<int>> cpus;
    for (const gnss::HostWorker& w : _workers) {
        // A worker of one row takes the thread name its row's own stage had.
        names.push_back(w.rows.size() == 1 ? _host_rows[w.rows[0]].name : w.name);
        cpus.push_back(w.cpus);
    }
    gnss::run_workers(names, cpus,
                      std::bind(&GnssGpuRecordAssemble::run_pinned, this, std::placeholders::_1));
}

void GnssGpuRecordAssemble::run_pinned(size_t w) {
    const pid_t tid = syscall(SYS_gettid);
    register_tid(tid);
    run_worker(w);
    unregister_tid(tid);
}

void GnssGpuRecordAssemble::run_worker(size_t w) {
    const gnss::HostWorker& wk = _workers[w];
    while (!stop_thread) {
        for (size_t pos = 0; pos < wk.rows.size(); ++pos) {
            Row& row = _rows[wk.rows[pos]];
            const uint8_t* in = nullptr;
            if (row.in_buf)
                in = row.in_buf->wait_for_full_frame(wk.name, row.in_id);
            else if (row.assembled || assemble_frames(wk, pos))
                in = row.epl.get();
            if (in == nullptr)
                return;
            row.assembled = false;
            if (!run_records(wk.rows[pos], in))
                return;
            if (row.in_buf) {
                row.in_buf->mark_frame_empty(wk.name, row.in_id);
                row.in_id = (row.in_id + 1) % row.in_buf->num_frames;
            }
        }
    }
}

bool GnssGpuRecordAssemble::run_records(size_t i, const uint8_t* in) {
    Row& row = _rows[i];
    const std::string& name = _host_rows[i].name;
    Buffer* out_buf = row.out_buf;
    // A row without channels writes an empty record into a GPU half's record buffer, every row
    // being in each frame, and nothing into its own.
    if (row.idle && !_rec_dir)
        return true;
    const int n_rec = row.idle ? row.epl_shape.n_rec : row.chain.begin_frame(in);
    if (_rec_dir) {
        // Each frame holds one record of every row, and a worker of several rows holds each of
        // its frames open until its last row's record is written there.
        int first = 0;
        if (!_rec_n_rec.compare_exchange_strong(first, n_rec) && n_rec != first)
            FATAL_ERROR("{:s}: {:d} records this frame, another row of {:s} {:d}; every row of a "
                        "GPU half's record buffer must write the same records per frame",
                        name, n_rec, out_buf->buffer_name, first);
        if (row.shares_worker && n_rec >= out_buf->num_frames)
            FATAL_ERROR("{:s}: {:d} records this frame; a worker of several rows must write fewer "
                        "records per frame than the {:d} frames of {:s}",
                        name, n_rec, out_buf->num_frames, out_buf->buffer_name);
    }
    for (int r = 0; r < n_rec && !stop_thread; ++r) {
        uint8_t* frame = out_buf->wait_for_empty_frame(row.producer, row.out_id);
        if (frame == nullptr)
            return false;
        if (row.idle) {
            std::memset(frame + row.rec_offset, 0, row.rec_bytes);
            _rec_dir->write(
                frame, row.dir_row,
                row.idle_seq0 + (int64_t)r * row.epl_shape.hops_per_record * row.fft_len, true);
        } else {
            const int64_t wstart = row.chain.assemble_record(r, (float*)(frame + row.rec_offset));
            emit_cube_window(i);
            if (_rec_dir)
                _rec_dir->write(frame, row.dir_row, wstart);
            else if (out_buf->metadata_pool) {
                out_buf->allocate_new_metadata_object(row.out_id);
                get_gnss_chan_metadata(out_buf, row.out_id)->sample_seq = wstart;
            }
        }
        if (row.marks)
            out_buf->mark_frame_full(row.producer, row.out_id);
        row.out_id = (row.out_id + 1) % out_buf->num_frames;
        row.records_done.store(row.records_done.load() + 1);
    }
    return true;
}

void GnssGpuRecordAssemble::read_gpu_row(Config& config, const gnss::HostRow& hr, Row& row) {
    const gnss_gpu::GpuRow g =
        gnss_gpu::gpu_row(config.get<nlohmann::json>(hr.cfg_path, "gnss_row"));
    // The tag names the chain the row was cut for; tie it to this row's own name.
    if (hr.name != "/" + g.name + "_n2assemble")
        FATAL_ERROR("{:s}: gnss_row {:s} is another chain's row", hr.name, g.name);
    gnss_gpu::EplShape& sh = row.epl_shape;
    // A row of a band is sized for max_chan; the comb names its channels.
    const bool chans_ok = g.band == !row.chain.band().empty() && g.max_chan == sh.n_chan;
    if (!chans_ok || g.n_prn != sh.n_prn || g.lanes != sh.num_synth
        || g.ctl_bytes != gnss_gpu::ctl_bytes(sh.n_prn, sh.n_chan))
        FATAL_ERROR("{:s}: gnss_row {:s} is {:d} channels x {:d} PRN on {:d} lanes with {:d} "
                    "control bytes, this row {:d} x {:d} on {:d} with {:d}",
                    hr.name, g.name, g.max_chan, g.n_prn, g.lanes, g.ctl_bytes, sh.n_chan, sh.n_prn,
                    sh.num_synth, gnss_gpu::ctl_bytes(sh.n_prn, sh.n_chan));
    if (g.ctl_offset + g.ctl_bytes > row.ctl_buf->frame_size)
        FATAL_ERROR("{:s}: control block bytes [{:d}, {:d}) are not inside ctl_buf's {:d}", hr.name,
                    g.ctl_offset, g.ctl_offset + g.ctl_bytes, row.ctl_buf->frame_size);
    sh.fg_total = config.get<int>(hr.cfg_path, "fg_total");
    sh.fg_offset = g.fg_offset;
    row.ctl_offset = g.ctl_offset;
    row.tag = g.tag();
    row.chain_name = g.chain;
    row.gpu = g;
}

bool GnssGpuRecordAssemble::assemble_frames(const gnss::HostWorker& w, size_t pos) {
    const Row& first = _rows[w.rows[pos]];
    Buffer* const ctl_buf = first.ctl_buf;
    Buffer* const tiles_buf = first.tiles_buf;
    const int ctl_id = first.ctl_id, tiles_id = first.tiles_id;
    const uint8_t* ctl = ctl_buf->wait_for_full_frame(w.name, ctl_id);
    if (ctl == nullptr)
        return false;
    const int32_t* tiles = (const int32_t*)tiles_buf->wait_for_full_frame(w.name, tiles_id);
    if (tiles == nullptr)
        return false;
    // cudaOutputData fills both from one GPU frame, the tiles with the correlator's metadata: its
    // first hop must be each control block's, and its channels are the comb a band's rows plan
    // from.
    const std::shared_ptr<chordMetadata> meta = get_chord_metadata(tiles_buf, tiles_id);
    std::vector<int> coarse_freq;
    for (size_t p = pos; p < w.rows.size(); ++p) {
        Row& row = _rows[w.rows[p]];
        if (row.tiles_buf != tiles_buf || row.chain.band().empty())
            continue;
        const std::string& name = _host_rows[w.rows[p]].name;
        if (coarse_freq.empty()) {
            if (!meta || !meta->has_coarse_freq())
                FATAL_ERROR("{:s}: tiles frame {:d} carries no CHORD metadata with the channels "
                            "(coarse_freq) to plan its band on",
                            name, tiles_id);
            coarse_freq = meta->get_coarse_freq();
        }
        if (!row.watch.planned())
            plan_row(w.rows[p], coarse_freq);
        else if (row.watch.changed(coarse_freq))
            FATAL_ERROR("{:s}", row.watch.change_message(name, coarse_freq));
    }
    // In a GPU half's shared array each block must be its row's: shape checks cannot tell two
    // rows of one shape apart. A row without channels has no block.
    for (size_t p = pos; p < w.rows.size(); ++p) {
        const Row& row = _rows[w.rows[p]];
        if (row.tiles_buf != tiles_buf || row.idle)
            continue;
        const int64_t tag = ((const gnss_gpu::FrameHdr*)(ctl + row.ctl_offset))->_pad1;
        if (tag != row.tag)
            FATAL_ERROR("{:s}: the control block at byte {:d} of ctl_buf carries row tag {:#x}, "
                        "this row expects {:#x} (magic, chain id, row, fg_offset, 16 bits each)",
                        _host_rows[w.rows[p]].name, row.ctl_offset, tag, row.tag);
    }
    for (; pos < w.rows.size(); ++pos) {
        Row& row = _rows[w.rows[pos]];
        if (row.tiles_buf != tiles_buf)
            continue;
        row.assembled = true;
        row.ctl_id = (ctl_id + 1) % ctl_buf->num_frames;
        row.tiles_id = (tiles_id + 1) % tiles_buf->num_frames;
        const std::string& name = _host_rows[w.rows[pos]].name;
        if (!meta || !meta->has_fpga_seq_num())
            FATAL_ERROR("{:s}: tiles frame {:d} carries no CHORD metadata with a sequence number",
                        name, tiles_id);
        // An empty record keeps the frame's time.
        if (row.idle) {
            row.idle_seq0 = meta->get_fpga_seq_num() * row.fft_len;
            continue;
        }
        const uint8_t* block = ctl + row.ctl_offset;
        const int64_t seq0 = ((const gnss_gpu::FrameHdr*)block)->seq0;
        if (meta->get_fpga_seq_num() * row.fft_len != seq0)
            FATAL_ERROR("{:s}: the tiles frame starts at hop {:d}, its control block at sample "
                        "{:d} (hop {:d} at fft_len {:d}): the two buffers are out of step",
                        name, meta->get_fpga_seq_num(), seq0, seq0 / row.fft_len, row.fft_len);
        row.epl_shape.assemble(name, block, tiles, row.epl.get(), row.epl_bytes);
    }
    ctl_buf->mark_frame_empty(w.name, ctl_id);
    tiles_buf->mark_frame_empty(w.name, tiles_id);
    return true;
}

void GnssGpuRecordAssemble::plan_row(size_t i, const std::vector<int>& coarse_freq) {
    Row& row = _rows[i];
    const std::string& name = _host_rows[i].name;
    std::string err;
    const gnss::ChainComb comb =
        row.real_input
            ? gnss::plan_real_comb(row.chain.band(), coarse_freq, err, row.chain.max_chan(),
                                   row.fft_len)
            : gnss::plan_chain_comb(row.chain.band(), coarse_freq, err, row.chain.max_chan());
    if (!err.empty())
        FATAL_ERROR("{:s}: {:s}", name, err);
    // The local channels and their order the correlator packs (gnss_gpu::plan_row).
    gnss_gpu::plan_row(row.gpu, coarse_freq);
    if (std::vector<int32_t>(comb.local.begin(), comb.local.end()) != row.gpu.channels)
        FATAL_ERROR("{:s}: band_freq_ids put the comb on local channels {}, gnss_row on {}", name,
                    comb.local, row.gpu.channels);
    {
        std::lock_guard<std::mutex> lk(_comb_mtx);
        row.watch.plan(coarse_freq);
        row.comb = comb;
    }
    if (_rec_dir)
        gnss::set_rec_comb(_rec_buf->buffer_name, coarse_freq, _rec_dir->row(row.dir_row).chain_id,
                           comb);
    row.idle = comb.empty();
    if (row.idle) {
        INFO("{:s}: the comb carries none of its band: no records", name);
        return;
    }
    // The injector packs the comb's channels first, in this order (gnssCombPlan.hpp).
    row.epl_shape.n_chan = comb.n();
    if (row.real_input)
        row.epl_shape.conj_mask = second_zone(comb.freq_ids, row.fft_len);
    row.chain.set_channels(comb.freq_ids, coarse_freq);
    INFO("{:s}: {:s} (second-Nyquist-zone mask {:#x})", name, gnss::to_json(comb).dump(),
         (unsigned long long)row.epl_shape.conj_mask);
}

void GnssGpuRecordAssemble::emit_cube_window(size_t i) {
    Row& row = _rows[i];
    if (!row.chain.cube_window_ready())
        return;
    // Never blocks (see the header): this stage is in the real-time path, so a full buffer
    // costs the archive a window, never the tracker a record.
    // is_frame_empty() is a safe pre-check because this row is the buffer's only producer.
    if (!row.cube_out_buf->is_frame_empty(row.cube_out_id)) {
        row.chain.take_cube_window(nullptr);
        return;
    }
    const std::string& name = _host_rows[i].name;
    uint8_t* f = row.cube_out_buf->wait_for_empty_frame(name, row.cube_out_id);
    if (f == nullptr)
        return; // shutting down
    const int64_t w0 = row.chain.take_cube_window(f);
    // A frame that feeds bufferSend needs a metadata object: bufferSend drops a frame without
    // one. Stamped like the record leg: the window's first sample, so a consumer after
    // bufferRecv can address the frame without parsing it.
    if (row.cube_out_buf->metadata_pool) {
        row.cube_out_buf->allocate_new_metadata_object(row.cube_out_id);
        if (auto* m = get_gnss_chan_metadata(row.cube_out_buf, row.cube_out_id))
            m->sample_seq = w0;
    }
    row.cube_out_buf->mark_frame_full(name, row.cube_out_id);
    row.cube_out_id = (row.cube_out_id + 1) % row.cube_out_buf->num_frames;
}
