// The record stream of 16 GPU halves in real time, for a kotekan with GnssRecSum: the 27 chains of
// a node with 0.44 of their slots running, 0.98 GB/s in all. Not a unit test.
//
//   gnss_rec_sum_load PORT SECONDS [RATE = 1] [DIR]
//
// RATE 2 sends twice as fast. The sample counts then run faster than the clock too, so the first
// frames are given an age that lasts to the end. With DIR it first writes the files the sums read,
// for every satellite of the stream, to DIR/{dirs.bin,model.json,positions.json}.
//
// A sender that is more than 16 frames behind, the depth of a node's queue, leaves frames out, and
// one that loses its connection makes a new one after a second, as GnssRecStreamSend does. Prints
// what was sent and left out; returns 1 if anything was left out.

#include "GnssChanMetadata.hpp" // for GnssChanMetadata
#include "bufferSend.hpp"       // for bufferFrameHeaderNoConfigTracker
#include "gnssRecDirs.hpp"      // for rec_dir_system
#include "gnssRecPack.hpp"      // for Packer, PackChain
#include "gnssRecStream.hpp"    // for StreamHeader, StreamRow
#include "gnss_rec_frames.hpp"  // for Half, node_chains
#include "gnss_rec_sum_sky.hpp" // for direction_table, model, positions

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <set>
#include <string>
#include <sys/resource.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace gnss_rec;
using namespace gnss_rec_test;
using Clock = std::chrono::steady_clock;
namespace sky = gnss_rec_sky;

namespace {

constexpr int N_HALF = 16, N_MADE = 6, DEPTH = 16;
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

struct Totals {
    std::atomic<uint64_t> frames{0}, bytes{0}, left_out{0}, connections{0};
    std::atomic<double> longest{0};
};

int connect_to(int port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (sockaddr*)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

bool send_all(int fd, const void* p, size_t n) {
    for (const char* b = (const char*)p; n > 0;) {
        const ssize_t k = send(fd, b, n, MSG_NOSIGNAL);
        if (k <= 0)
            return false;
        b += k;
        n -= (size_t)k;
    }
    return true;
}

void send_half(std::vector<std::vector<uint8_t>>& made, int port, double rate, uint64_t n_frame,
               double utc_start, Clock::time_point start, Totals& t) {
    // Frame k covers the samples from first + k frames on, and ends at utc_start + k frames.
    const int64_t frame = (int64_t)N_REC * HOPS * FFT_LEN;
    const int64_t first = 1200000 * frame;
    const double utc0 = utc_start - (double)(first + frame) / SAMPLE_RATE;
    int fd = -1;
    for (uint64_t k = 0; k < n_frame && !stop; ++k) {
        const auto due = start + seconds((double)k * FRAME_S / rate);
        std::this_thread::sleep_until(due);
        if (Clock::now() > due + seconds(DEPTH * FRAME_S / rate)) {
            ++t.left_out;
            continue;
        }
        if (fd < 0 && (fd = connect_to(port)) < 0) {
            ++t.left_out;
            std::this_thread::sleep_for(std::chrono::seconds(1));
            continue;
        }
        t.connections += k == 0;
        std::vector<uint8_t>& f = made[k % made.size()];
        auto* h = (StreamHeader*)f.data();
        h->seq0 = first + (int64_t)k * frame;
        h->utc0 = utc0;
        h->start_utc = utc_start;
        h->frame_no = h->n_packed = k;
        auto* row = (StreamRow*)(f.data() + h->off_row);
        for (uint32_t i = 0; i < h->n_row; ++i)
            row[i].window_start = h->seq0 + row[i].rec * (int64_t)HOPS * FFT_LEN;
        GnssChanMetadata meta;
        meta.sample_seq = h->seq0;
        char m[64];
        const bufferFrameHeaderNoConfigTracker head{(uint32_t)meta.serialize(m), h->bytes};
        const auto t0 = Clock::now();
        if (send_all(fd, &head, sizeof(head)) && send_all(fd, m, head.metadata_size)
            && send_all(fd, f.data(), f.size())) {
            ++t.frames;
            t.bytes += f.size();
        } else {
            std::printf("connection lost at frame %lu\n", k);
            close(fd);
            fd = -1;
            ++t.left_out;
        }
        const double took = std::chrono::duration<double>(Clock::now() - t0).count();
        double old = t.longest;
        while (took > old && !t.longest.compare_exchange_weak(old, took)) {
        }
    }
    if (fd >= 0)
        close(fd);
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
    const auto start = Clock::now() + std::chrono::seconds(1);
    const double utc_start = utc() + 1 - age;
    const uint64_t n_frame = (uint64_t)(length * rate / FRAME_S);
    Totals t;
    for (int i = 0; i < N_HALF; ++i)
        threads.emplace_back(
            [&, i] { send_half(made[(size_t)i], port, rate, n_frame, utc_start, start, t); });
    for (std::thread& th : threads)
        th.join();
    const double wall = std::chrono::duration<double>(Clock::now() - start).count();
    rusage u;
    getrusage(RUSAGE_SELF, &u);
    std::printf("sent %lu of %lu frames, %.2f MB each, %.3f GB/s; left out %lu; longest send %.0f "
                "ms; sender's cpu %.2f cores\n",
                t.frames.load(), n_frame * N_HALF, (double)made[0][0].size() / 1e6,
                (double)t.bytes / 1e9 / wall, t.left_out.load(), 1e3 * t.longest,
                (double)(u.ru_utime.tv_sec + u.ru_stime.tv_sec) / wall);
    return t.left_out > 0;
}
