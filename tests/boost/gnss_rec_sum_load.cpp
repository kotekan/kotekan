// The record stream of 16 GPU halves in real time, for a kotekan with GnssRecSum: the 27 chains of
// a node with 0.44 of their slots running, 0.98 GB/s in all, through the node's own sender
// (GnssRecStreamSend) with the settings the config generator gives it. Not a unit test.
//
//   gnss_rec_sum_load PORT SECONDS [RATE = 1] [DIR]
//
// RATE 2 sends twice as fast. The sample counts then run faster than the clock too, so the first
// frames are given an age that lasts to the end. With DIR it first writes the files the sums read,
// for every satellite of the stream, to DIR/{dirs.bin,model.json,positions.json}; SECONDS 0 does
// only that.
//
// Like GnssRecStream it leaves a frame out when none of the 16 output frames is empty, and counts
// it in the headers. Prints what became of the frames; returns 1 if any was not sent.

#include "Config.hpp"            // for Config
#include "GnssChanMetadata.hpp"  // for GnssChanMetadata
#include "GnssRecStreamSend.hpp" // for GnssRecStreamSend
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "errors.h"              // for __enable_syslog
#include "gnssRecDirs.hpp"       // for rec_dir_system
#include "gnssRecPack.hpp"       // for Packer, PackChain
#include "gnssRecStream.hpp"     // for StreamHeader, StreamRow
#include "gnss_rec_frames.hpp"   // for Half, node_chains
#include "gnss_rec_sum_sky.hpp"  // for direction_table, model, positions
#include "prometheusMetrics.hpp" // for Metrics

#include "json.hpp" // for json

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sched.h>
#include <set>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <utility>
#include <vector>

using namespace gnss_rec;
using namespace gnss_rec_test;
using Clock = std::chrono::steady_clock;
namespace sky = gnss_rec_sky;

namespace {

constexpr int N_HALF = 16, N_MADE = 6, DEPTH = 16;
constexpr size_t FRAME_BYTES = 13 << 19; ///< REC_STREAM_FRAME_BYTES of the config generator
constexpr double FRAME_S = (double)N_REC * HOPS * FFT_LEN / SAMPLE_RATE;
constexpr double LIVE = 0.44;

std::atomic<bool> stop{false};

Clock::duration seconds(double s) {
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s));
}
double utc() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

/// A few frames of one half; only their sample counts and numbers change while they are sent.
std::vector<std::vector<uint8_t>> make_frames(const Half& half, int number) {
    std::vector<PackChain> chains;
    for (int i = 0; i < (int)half.chains.size(); ++i) {
        PackChain c;
        c.name = half.chains[(size_t)i].name;
        c.chain_id = i + 1;
        c.shape = half.shape(i);
        c.tag = half.tag(i);
        c.ctl_offset = half.ctl_offset[(size_t)i];
        c.max_chan = half.chains[(size_t)i].n_chan;
        c.fft_len = FFT_LEN;
        for (int k = 0; k < c.max_chan; ++k)
            c.band.push_back(half.freq_id(i, k));
        chains.push_back(c);
    }
    Packer packer(chains);
    const std::string err = packer.plan(half.coarse_freq);
    if (!err.empty()) {
        std::fprintf(stderr, "%s\n", err.c_str());
        std::exit(2);
    }
    const Runs runs = [&](int chain, int slot, int) {
        return slot < LIVE * half.chains[(size_t)chain].n_prn;
    };
    std::vector<uint8_t> ctl(half.ctl_bytes);
    std::vector<int32_t> tiles(half.n_tile_values);
    std::vector<std::vector<uint8_t>> frames;
    for (int k = 0; k < N_MADE; ++k) {
        half.write_ctl(ctl.data(), 0, runs, (uint32_t)(100 * number + k));
        // The rows of a signal with data signs all have them, which costs the most.
        for (size_t i = 0; i < half.chains.size(); ++i) {
            auto* pc =
                (gnss_gpu::PrnCtl*)(ctl.data() + half.ctl_offset[i] + gnss_gpu::off_prnctl());
            for (int p = 0; p < N_REC * half.chains[i].n_prn; ++p)
                if (pc[p].run)
                    pc[p].run |= gnss_gpu::RUN_SIGNS;
        }
        half.write_tiles(tiles.data(), 300, (uint32_t)(100 * number + k));
        StreamHeader h{};
        std::snprintf(h.node, sizeof(h.node), "cx%d", 20 + number / 2);
        std::strcpy(h.code, "load");
        h.half = number % 2;
        h.sample_rate = SAMPLE_RATE;
        std::vector<uint8_t> f(packer.max_frame_bytes());
        const std::string why =
            packer.pack(ctl.data(), tiles.data(), 0, ~0ULL, h, f.data(), f.size());
        if (!why.empty()) {
            std::fprintf(stderr, "%s\n", why.c_str());
            std::exit(2);
        }
        f.resize(((const StreamHeader*)f.data())->bytes);
        f.shrink_to_fit();
        frames.push_back(std::move(f));
    }
    return frames;
}

/// The sum of a counter over its labels.
uint64_t counted(const std::string& name) {
    std::istringstream in(kotekan::prometheus::Metrics::instance().serialize());
    double n = 0;
    for (std::string line; std::getline(in, line);)
        if (line.rfind(name + "{", 0) == 0)
            n += std::stod(line.substr(line.rfind('}') + 1));
    return (uint64_t)n;
}

struct Totals {
    std::atomic<uint64_t> frames{0}, bytes{0}, full{0};
};

/// Fills the buffer of one half's sender, as GnssRecStream does.
void fill(const std::vector<std::vector<uint8_t>>& made, Buffer& buf, double rate, uint64_t n_frame,
          double utc_start, Clock::time_point start, Totals& t) {
    // Frame k covers the samples from first + k frames on, and ends at utc_start + k frames.
    const int64_t frame = (int64_t)N_REC * HOPS * FFT_LEN;
    const int64_t first = 1200000 * frame;
    const double utc0 = utc_start - (double)(first + frame) / SAMPLE_RATE;
    int id = 0;
    uint64_t full = 0;
    for (uint64_t k = 0; k < n_frame && !stop; ++k) {
        std::this_thread::sleep_until(start + seconds((double)k * FRAME_S / rate));
        if (!buf.is_frame_empty(id)) {
            ++full;
            continue;
        }
        uint8_t* f = buf.wait_for_empty_frame("load", id);
        if (!f)
            break;
        const std::vector<uint8_t>& from = made[k % made.size()];
        std::memcpy(f, from.data(), from.size());
        auto* h = (StreamHeader*)f;
        h->seq0 = first + (int64_t)k * frame;
        h->utc0 = utc0;
        h->start_utc = utc_start;
        h->frame_no = k;
        h->n_full = full;
        h->n_packed = k - full;
        auto* row = (StreamRow*)(f + h->off_row);
        for (uint32_t i = 0; i < h->n_row; ++i)
            row[i].window_start = h->seq0 + row[i].rec * (int64_t)HOPS * FFT_LEN;
        buf.allocate_new_metadata_object(id);
        get_gnss_chan_metadata(&buf, id)->sample_seq = h->seq0;
        buf.mark_frame_full("load", id);
        id = (id + 1) % buf.num_frames;
        ++t.frames;
        t.bytes += from.size();
    }
    t.full += full;
}

/// The files the sums read, for every satellite of the stream from now on.
void write_files(const Half& half, const std::string& dir, double utc_first, double utc_last) {
    std::vector<sky::Chain> chains;
    std::set<std::pair<char, int>> known; // a satellite has one place in the table
    for (const ChainDef& d : half.chains) {
        const std::string name = d.name;
        const char sys = gnss::rec_dir_system(name);
        sky::Chain c;
        c.name = c.model_key = name;
        c.g = sky::response(chains.size());
        for (int p = 0; p < d.n_prn; ++p) {
            if (!known.insert({sys, p + 1}).second)
                continue;
            sky::Satellite s;
            s.prn = p + 1;
            s.catnum = 1000 * (int)(chains.size() + 1) + p;
            s.sys = sys;
            s.az = 0.1 * p;
            s.t0 = std::floor(utc_first) - 30 - sky::T_FIRST;
            s.t1 = std::ceil(utc_last) + 30 - sky::T_FIRST;
            c.slots.push_back(s);
        }
        chains.push_back(c);
    }
    sky::replace_file(dir + "/dirs.bin", sky::direction_table(chains, (int64_t)(utc() * 1000)));
    sky::replace_file(dir + "/model.json", sky::model(chains).dump());
    sky::replace_file(dir + "/positions.json", sky::positions().dump());
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "gnss_rec_sum_load PORT SECONDS [RATE] [DIR]\n");
        return 2;
    }
    const int port = std::atoi(argv[1]);
    const double length = std::atof(argv[2]);
    const double rate = argc > 3 ? std::atof(argv[3]) : 1;
    signal(SIGINT, [](int) { stop = true; });
    signal(SIGTERM, [](int) { stop = true; });

    const Half half(node_chains());
    std::vector<std::vector<std::vector<uint8_t>>> made((size_t)N_HALF);
    std::vector<std::thread> threads;
    for (int i = 0; i < N_HALF; ++i)
        threads.emplace_back([&, i] { made[(size_t)i] = make_frames(half, i); });
    for (std::thread& t : threads)
        t.join();
    threads.clear();

    // The end of the first frame, in sample time.
    const double age = std::max(0.0, rate - 1) * length;
    if (argc > 4)
        write_files(half, argv[4], utc() - age, utc() + length);
    if (length <= 0)
        return 0;
    const auto start = Clock::now() + std::chrono::seconds(2);
    const double utc_start = utc() + 2 - age;
    const uint64_t n_frame = (uint64_t)(length * rate / FRAME_S);

    __enable_syslog = 0;
    kotekan::Config config;
    nlohmann::json j = {{"log_level", "info"}, {"cpu_affinity", nlohmann::json::array()}};
    cpu_set_t mine;
    sched_getaffinity(0, sizeof(mine), &mine);
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &mine))
            j["cpu_affinity"].push_back(c);
    const auto name = [](const char* what, int i) { return what + std::to_string(i); };
    for (int i = 0; i < N_HALF; ++i)
        j[name("send", i)] = {{"buf", name("out", i)},
                              {"server_ip", "127.0.0.1"},
                              {"server_port", port},
                              {"drop_frames", true},
                              {"max_pacing_rate_mbps", 1400 * std::max(1.0, rate)},
                              {"reconnect_time", 5},
                              {"send_timeout", 2},
                              {"use_config_tracker", false}};
    config.update_config(j);
    kotekan::bufferContainer bc;
    const auto pool =
        metadataPool::create(N_HALF * DEPTH, sizeof(GnssChanMetadata), "gnss", "GnssChanMetadata");
    std::vector<std::unique_ptr<Buffer>> bufs;
    std::vector<std::unique_ptr<GnssRecStreamSend>> senders;
    for (int i = 0; i < N_HALF; ++i) {
        bufs.push_back(std::make_unique<Buffer>(DEPTH, FRAME_BYTES, pool, name("out", i),
                                                "standard", 0, false, false, std::vector<int>{},
                                                true));
        bc.add_buffer(name("out", i), bufs.back().get());
        bufs.back()->register_producer("load");
        senders.push_back(std::make_unique<GnssRecStreamSend>(config, "/" + name("send", i), bc));
        senders.back()->start();
    }

    Totals t;
    for (int i = 0; i < N_HALF; ++i)
        threads.emplace_back([&, i] {
            fill(made[(size_t)i], *bufs[(size_t)i], rate, n_frame, utc_start, start, t);
        });
    for (std::thread& th : threads)
        th.join();
    const double wall = std::chrono::duration<double>(Clock::now() - start).count();
    for (int k = 0; k < 50; ++k) {
        int left = 0;
        for (const auto& b : bufs)
            left += b->get_num_full_frames();
        if (left == 0)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const uint64_t dropped = counted("kotekan_buffer_send_dropped_frame_count");
    for (int i = 0; i < N_HALF; ++i) {
        senders[(size_t)i]->stop();
        bufs[(size_t)i]->send_shutdown_signal();
    }
    for (const auto& s : senders)
        s->join();
    rusage u;
    getrusage(RUSAGE_SELF, &u);
    std::printf("%lu frames of %.2f MB due, %.3f GB/s; no empty output frame for %lu; dropped by "
                "the senders %lu; the load's cpu %.2f cores\n",
                n_frame * N_HALF, (double)made[0][0].size() / 1e6, (double)t.bytes / 1e9 / wall,
                t.full.load(), dropped, (double)(u.ru_utime.tv_sec + u.ru_stime.tv_sec) / wall);
    return t.full + dropped > 0;
}
