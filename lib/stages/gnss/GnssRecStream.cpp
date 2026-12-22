#include "GnssRecStream.hpp"

#include "GnssChanMetadata.hpp" // for get_gnss_chan_metadata
#include "StageFactory.hpp"
#include "SystemInterface.hpp" // for get_short_hostname
#include "chordMetadata.hpp"   // for chordMetadata
#include "configUpdater.hpp"   // for configUpdater
#include "gnssGpuRows.hpp"     // for GpuRow, gpu_row
#include "kotekanLogging.hpp"  // for FATAL_ERROR, INFO, WARN
#include "version.h"           // for get_git_commit_hash

#include <algorithm>     // for find_if, sort
#include <cstring>       // for strncpy
#include <functional>    // for bind
#include <pthread.h>     // for pthread_setaffinity_np, pthread_setname_np
#include <sched.h>       // for cpu_set_t
#include <sys/syscall.h> // for SYS_gettid
#include <thread>        // for thread
#include <unistd.h>      // for syscall
#include <utility>       // for move, pair
#include <vector>        // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(GnssRecStream);

const std::array<const char*, GnssRecStream::N_RESULT> GnssRecStream::RESULTS = {
    "packed", "off", "late", "full", "mismatch", "error"};

namespace {

/// The rows of the record assembler at config path @p records, in the order of the half's arrays,
/// each shape checked against the tiles frame.
std::vector<gnss_rec::PackChain> read_chains(Config& config, const std::string& records,
                                             size_t tiles_bytes, size_t ctl_bytes) {
    std::vector<std::pair<int, gnss_rec::PackChain>> found;
    const nlohmann::json list = config.get_value(records, "chains");
    for (auto it = list.begin(); it != list.end(); ++it) {
        const std::string path = records + "/chains/" + it.key();
        const gnss_gpu::GpuRow g = gnss_gpu::gpu_row(config.get_value(path, "gnss_row"));
        gnss_rec::PackChain c;
        c.name = g.chain;
        c.chain_id = g.chain_id;
        c.tag = g.tag();
        c.ctl_offset = g.ctl_offset;
        c.band = config.get<std::vector<int>>(path, "band_freq_ids");
        c.max_chan = g.max_chan;
        c.fft_len = config.get<int64_t>(path, "fft_len");
        c.real_input = config.get_default<std::string>(path, "input_type", "real") == "real";
        const int hops = config.get<int>(path, "hops_per_record");
        c.shape.num_elements = config.get<int>(path, "num_elements");
        c.shape.num_synth = config.get_default<int>(path, "num_synth", 128);
        c.shape.n_live = config.get<int>(path, "n_elements");
        c.shape.n_chan = g.max_chan;
        c.shape.n_prn = g.n_prn;
        c.shape.lanes_per_slot =
            config.get_default<int>(path, "lanes_per_slot", gnss_gpu::LANES_FULL);
        c.shape.hops_per_record = hops;
        c.shape.n_rec = config.get<int>(path, "samples_per_data_set") / hops;
        c.shape.fg_total = config.get<int>(path, "fg_total");
        c.shape.fg_offset = g.fg_offset;
        c.shape.check(path, tiles_bytes);
        if (!g.band || g.max_chan > gnss_rec::MAX_CHAN)
            FATAL_ERROR_NON_OO("{:s}: gnss_row must name its band, of at most {:d} channels on one "
                               "comb",
                               path, gnss_rec::MAX_CHAN);
        if (c.shape.n_rec > gnss_gpu::MAX_REC
            || g.ctl_bytes != gnss_gpu::ctl_bytes(g.n_prn, g.max_chan)
            || g.ctl_offset + g.ctl_bytes > ctl_bytes)
            FATAL_ERROR_NON_OO("{:s}: a control block of {:d} bytes at {:d} for {:d} PRN x {:d} "
                               "channels x {:d} records, in frames of {:d}",
                               path, g.ctl_bytes, g.ctl_offset, g.n_prn, g.max_chan, c.shape.n_rec,
                               ctl_bytes);
        found.emplace_back(g.row, std::move(c));
    }
    if (found.empty() || found.size() > 64)
        FATAL_ERROR_NON_OO("{:s}: {:d} chains, must be 1 to 64", records, found.size());
    std::sort(found.begin(), found.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<gnss_rec::PackChain> chains;
    for (auto& f : found) {
        const gnss_gpu::EplShape &a = found[0].second.shape, &b = f.second.shape;
        if (a.n_live != b.n_live || a.n_rec != b.n_rec || a.hops_per_record != b.hops_per_record)
            FATAL_ERROR_NON_OO("{:s}: {:s} and {:s} differ in inputs or records", records,
                               found[0].second.name, f.second.name);
        chains.push_back(std::move(f.second));
    }
    return chains;
}

} // namespace

GnssRecStream::GnssRecStream(Config& config, const std::string& unique_name,
                             bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssRecStream::main_thread, this)),
    _tiles_buf(get_buffer("tiles_buf")), _ctl_buf(get_buffer("ctl_buf")),
    _out_buf(get_buffer("out_buf")),
    _max_hold(config.get_default<double>(unique_name, "max_hold_ms", 40.0)),
    _pack_seconds(
        Metrics::instance().add_gauge("kotekan_gnss_rec_stream_pack_seconds", unique_name)) {
    const std::string records = config.get<std::string>(unique_name, "records");
    _packer = std::make_unique<gnss_rec::Packer>(
        read_chains(config, records, _tiles_buf->frame_size, _ctl_buf->frame_size));
    if (!(_max_hold.count() > 0.0))
        FATAL_ERROR("max_hold_ms must be > 0");
    if (!_out_buf->metadata_pool)
        FATAL_ERROR("{:s} needs a metadata_pool: bufferSend sends no frame without metadata",
                    _out_buf->buffer_name);
    if (_out_buf->frame_size < _packer->min_frame_bytes())
        FATAL_ERROR("{:s}: frames of {:d} B cannot hold the {:d} B of tables without a row",
                    _out_buf->buffer_name, _out_buf->frame_size, _packer->min_frame_bytes());
    if (_out_buf->frame_size < _packer->max_frame_bytes())
        WARN("{:s}: frames of {:d} B do not hold every slot, which takes {:d} B: rows are left out "
             "when more run than fit",
             _out_buf->buffer_name, _out_buf->frame_size, _packer->max_frame_bytes());

    _header.half = config.get<int>(unique_name, "gpu");
    std::strncpy(_header.node, get_short_hostname().c_str(), gnss_rec::STREAM_NAME - 1);
    std::strncpy(_header.code, get_git_commit_hash(), gnss_rec::STREAM_NAME - 1);
    _header.start_utc =
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    _header.sample_rate = config.get<double>(records, "sample_rate");

    auto& frames = Metrics::instance().add_counter("kotekan_gnss_rec_stream_frames_total",
                                                   unique_name, {"result"});
    for (int r = 0; r < N_RESULT; ++r)
        _metric[(size_t)r] = &frames.labels({RESULTS[(size_t)r]});

    _tiles_buf->register_consumer(unique_name);
    _ctl_buf->register_consumer(unique_name);
    _out_buf->register_producer(unique_name);

    // Last: the subscription calls back at once with the block's initial value. The validator
    // refuses a bad update before the callback runs, which must not fail: that stops kotekan.
    using namespace std::placeholders;
    kotekan::configUpdater::instance().subscribe(
        config.get<std::string>(unique_name, "updatable_config/gnss_rec_stream"),
        std::bind(&GnssRecStream::switch_callback, this, _1), [this](const nlohmann::json& j) {
            uint64_t on;
            return read_switch(j, on);
        });
}

GnssRecStream::~GnssRecStream() {}

std::string GnssRecStream::read_switch(const nlohmann::json& j, uint64_t& on) const {
    const std::vector<gnss_rec::PackChain>& chains = _packer->chains();
    try {
        on = 0;
        for (size_t i = 0; i < chains.size(); ++i)
            on |= 1ULL << i;
        for (const std::string& name : j.at("leave_out").get<std::vector<std::string>>()) {
            const auto it =
                std::find_if(chains.begin(), chains.end(),
                             [&](const gnss_rec::PackChain& c) { return c.name == name; });
            if (it == chains.end())
                return "leave_out: no chain " + name;
            on &= ~(1ULL << (it - chains.begin()));
        }
        if (!j.at("enabled").get<bool>())
            on = 0;
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

bool GnssRecStream::switch_callback(nlohmann::json& j) {
    // Only the config's own block can still be bad here.
    uint64_t on = 0;
    const std::string why = read_switch(j, on);
    if (!why.empty()) {
        WARN("the record stream stays off: {:s}", why);
        return true;
    }
    INFO("record stream {:s}", on ? "on" : "off");
    _warned = false;
    _on = on;
    return true;
}

void GnssRecStream::count(Result r) {
    ++_n[(size_t)r];
    _metric[(size_t)r]->inc();
}

void GnssRecStream::main_thread() {
    std::thread packer;
    try {
        packer = std::thread(&GnssRecStream::pack_thread, this);
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        for (int c : get_cpu_affinity())
            CPU_SET(c, &cpus);
        pthread_setaffinity_np(packer.native_handle(), sizeof(cpus), &cpus);
        pthread_setname_np(packer.native_handle(), "rec_stream_pack");
    } catch (const std::exception& e) {
        // The frames are then released as late.
        WARN("no thread to pack in: {:s}", e.what());
    }

    int ctl_id = 0, tiles_id = 0;
    for (uint64_t frame_no = 0; !stop_thread; ++frame_no) {
        const uint8_t* ctl = _ctl_buf->wait_for_full_frame(unique_name, ctl_id);
        if (ctl == nullptr)
            break;
        const uint8_t* tiles = _tiles_buf->wait_for_full_frame(unique_name, tiles_id);
        if (tiles == nullptr)
            break;
        const uint64_t on = _on;
        if (on == 0)
            count(OFF);
        else if (_tiles_buf->get_num_full_frames() > MAX_FULL
                 || _ctl_buf->get_num_full_frames() > MAX_FULL)
            count(LATE);
        else
            offer({frame_no, on, ctl, (const int32_t*)tiles, _tiles_buf->get_metadata(tiles_id)});
        _ctl_buf->mark_frame_empty(unique_name, ctl_id);
        _tiles_buf->mark_frame_empty(unique_name, tiles_id);
        ctl_id = (ctl_id + 1) % _ctl_buf->num_frames;
        tiles_id = (tiles_id + 1) % _tiles_buf->num_frames;
    }

    {
        std::lock_guard<std::mutex> lk(_mtx);
        _end = true;
    }
    _cv.notify_all();
    if (packer.joinable())
        packer.join();
}

void GnssRecStream::offer(Job job) {
    std::unique_lock<std::mutex> lk(_mtx);
    if (_state != State::idle) {
        count(LATE);
        return;
    }
    _job = std::move(job);
    _state = State::packing;
    _cv.notify_all();
    if (!_cv.wait_for(lk, _max_hold, [this] { return _state != State::packing; })) {
        _state = State::abandoned;
        count(LATE);
    }
}

void GnssRecStream::pack_thread() {
    const pid_t tid = syscall(SYS_gettid);
    register_tid(tid);
    std::unique_lock<std::mutex> lk(_mtx);
    while (true) {
        _cv.wait(lk, [this] { return _state == State::packing || _end; });
        if (_end)
            break;
        const Job job = std::move(_job);
        lk.unlock();
        const Result result = pack_job(job);
        lk.lock();
        // Only what was packed while the input was held is good. The next job waits for this
        // thread, so it finds the counters and the output frame settled.
        const bool held = _state == State::packing;
        _state = State::idle;
        if (held) {
            count(result);
            if (result == PACKED) {
                const auto* h = (const gnss_rec::StreamHeader*)_out_buf->frames[(size_t)_out_id];
                _header.n_row_cut = h->n_row_cut;
                _header.n_cell_shifted = h->n_cell_shifted;
                _out_buf->mark_frame_full(unique_name, _out_id);
                _out_id = (_out_id + 1) % _out_buf->num_frames;
            }
        }
        _cv.notify_all();
    }
    lk.unlock();
    unregister_tid(tid);
}

GnssRecStream::Result GnssRecStream::pack_job(const Job& job) {
    // Everything that can fail runs in here: this thread must not end before the stage does.
    std::string why;
    Result result = MISMATCH;
    try {
        // Only this thread fills out_buf, so an empty frame stays empty and the wait returns it.
        if (!_out_buf->is_frame_empty(_out_id))
            return FULL;
        uint8_t* out = _out_buf->wait_for_empty_frame(unique_name, _out_id);
        if (out == nullptr)
            return FULL; // shutting down
        const auto t0 = std::chrono::steady_clock::now();
        const auto meta = std::dynamic_pointer_cast<chordMetadata>(job.meta);
        if (!meta || !meta->has_fpga_seq_num() || !meta->has_coarse_freq())
            why = "the tiles frame has no CHORD metadata with its sequence number and channels";
        else
            why = _packer->plan(meta->get_coarse_freq());
        if (why.empty()) {
            gnss_rec::StreamHeader h = _header;
            h.frame_no = job.frame_no;
            h.n_packed = _n[PACKED];
            h.n_off = _n[OFF];
            h.n_late = _n[LATE];
            h.n_full = _n[FULL];
            h.n_mismatch = _n[MISMATCH];
            h.n_error = _n[FAILED];
            const int64_t seq0 = meta->get_fpga_seq_num() * _packer->chains()[0].fft_len;
            why = pack(job.ctl, job.tiles, seq0, job.on, h, out);
            if (why.empty()) {
                _out_buf->allocate_new_metadata_object(_out_id);
                if (auto* m = get_gnss_chan_metadata(_out_buf, _out_id))
                    m->sample_seq = seq0;
                _pack_seconds.set(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                _errors = 0;
                return PACKED;
            }
        }
    } catch (const std::exception& e) {
        why = e.what();
        result = FAILED;
    } catch (...) {
        why = "unknown exception";
        result = FAILED;
    }
    if (!_warned.exchange(true))
        WARN("frame {:d} not sent: {:s}. Further ones are only counted", job.frame_no, why);
    if (result == FAILED && ++_errors >= MAX_ERRORS) {
        _errors = 0;
        _on = 0;
        WARN("{:d} frames in a row failed, the last with: {:s}. The record stream is off until the "
             "switch is posted again",
             MAX_ERRORS, why);
    }
    return result;
}

std::string GnssRecStream::pack(const uint8_t* ctl, const int32_t* tiles, int64_t seq0, uint64_t on,
                                gnss_rec::StreamHeader& h, uint8_t* out) {
    return _packer->pack(ctl, tiles, seq0, on, h, out, _out_buf->frame_size);
}
