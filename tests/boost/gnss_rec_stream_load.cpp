// GnssRecStream and GnssRecStreamSend at the size and rate of one GPU half of a node, with both
// stages on one core as there: what they cost, and that no receiver can hold up the thread that
// fills the input. Not a unit test: it prints a table and returns 1 if that thread ever waited
// longer than half a frame.
//
//   gnss_rec_stream_load [seconds per case = 10] [cpu = 20] [numa node = 1]
//
// Run it under taskset with some cores of that node; the stages take the one named.

#include "Config.hpp"            // for Config
#include "GnssChanMetadata.hpp"  // for GnssChanMetadata
#include "GnssRecStream.hpp"     // for GnssRecStream
#include "GnssRecStreamSend.hpp" // for GnssRecStreamSend
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "chordMetadata.hpp"     // for chordMetadata, get_chord_metadata
#include "configUpdater.hpp"     // for configUpdater
#include "gnssRecStream.hpp"     // for check_frame, StreamHeader
#include "gnss_rec_frames.hpp"   // for Half, node_chains
#include "prometheusMetrics.hpp" // for Metrics

#include "json.hpp" // for json

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <emmintrin.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace gnss_rec;
using namespace gnss_rec_test;
using nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {

constexpr double PERIOD_MS = 41.94304;
constexpr int DEPTH = 8, AHEAD = 3, N_OUT = 16;

double ms(Clock::duration d) {
    return std::chrono::duration<double, std::milli>(d).count();
}

class TimedStream : public GnssRecStream {
public:
    using GnssRecStream::GnssRecStream;
    std::vector<double> pack_ms;

protected:
    std::string pack(const uint8_t* ctl, const int32_t* tiles, int64_t seq0, uint64_t on,
                     StreamHeader& h, uint8_t* out) override {
        const auto t0 = Clock::now();
        std::string err = GnssRecStream::pack(ctl, tiles, seq0, on, h, out);
        pack_ms.push_back(ms(Clock::now() - t0));
        return err;
    }
};

enum class Far { good, absent, slow, stuck, restart };

/// The receiving end on a loopback port.
class Receiver {
public:
    explicit Receiver(Far how) : how(how) {
        const int fd = open_listener();
        socklen_t len = sizeof(addr);
        getsockname(fd, (sockaddr*)&addr, &len);
        if (how == Far::absent)
            close(fd);
        else
            thread = std::thread(&Receiver::run, this, fd);
    }
    ~Receiver() {
        end = true;
        if (thread.joinable())
            thread.join();
    }
    int port() const {
        return ntohs(addr.sin_port);
    }
    std::atomic<uint64_t> bytes{0}, frames{0}, bad{0};
    std::function<void(const StreamHeader&)> on_frame;

private:
    int open_listener() {
        const int fd = socket(AF_INET, SOCK_STREAM, 0);
        const int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (addr.sin_family == 0) {
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        }
        if (bind(fd, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(fd, 1) != 0) {
            std::perror("receiver");
            std::exit(2);
        }
        timeval tv{0, 100000};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)); // accept() and recv()
        return fd;
    }
    bool read(int fd, uint8_t* p, size_t n, Clock::time_point until) {
        while (n > 0) {
            if (end || Clock::now() > until)
                return false;
            // A slow one takes about 12 MB/s.
            const size_t want = how == Far::slow ? std::min(n, (size_t)65536) : n;
            const ssize_t got = recv(fd, p, want, 0);
            if (got == 0 || (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK))
                return false;
            if (got > 0) {
                p += got;
                n -= (size_t)got;
                bytes += (uint64_t)got;
            }
            if (how == Far::slow)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return true;
    }
    void run(int listener) {
        std::vector<uint8_t> f(16 << 20);
        while (!end) {
            const int fd = accept(listener, nullptr, nullptr);
            if (fd < 0)
                continue;
            timeval tv{0, 100000};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            const auto until =
                Clock::now()
                + (how == Far::restart ? std::chrono::milliseconds(1500) : std::chrono::hours(1));
            while (how == Far::stuck && !end)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            uint32_t h[2];
            while (read(fd, (uint8_t*)h, sizeof(h), until) && read(fd, f.data(), h[0], until)
                   && h[1] <= f.size() && read(fd, f.data(), h[1], until)) {
                ++frames;
                bad += check_frame(f.data(), h[1]) != nullptr;
                if (on_frame)
                    on_frame(*(const StreamHeader*)f.data());
            }
            close(fd);
            if (how == Far::restart) {
                close(listener);
                std::this_thread::sleep_for(std::chrono::milliseconds(1500));
                listener = open_listener();
            }
        }
        close(listener);
    }

    Far how;
    sockaddr_in addr{};
    std::atomic<bool> end{false};
    std::thread thread;
};

/// CPU seconds of this process's threads by name.
std::map<std::string, double> cpu_by_name() {
    std::map<std::string, double> s;
    for (const auto& d : std::filesystem::directory_iterator("/proc/self/task")) {
        std::ifstream f(d.path() / "stat");
        std::string line;
        std::getline(f, line);
        const size_t a = line.find('('), b = line.rfind(')');
        if (a == std::string::npos || b == std::string::npos)
            continue;
        std::istringstream rest(line.substr(b + 2));
        std::string word;
        double ticks = 0;
        for (int k = 3; k <= 15 && rest >> word; ++k)
            if (k >= 14)
                ticks += std::stod(word);
        s[line.substr(a + 1, b - a - 1)] += ticks / (double)sysconf(_SC_CLK_TCK);
    }
    return s;
}

double metric(const std::string& stage, const std::string& result) {
    const std::string text = kotekan::prometheus::Metrics::instance().serialize();
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);)
        if (line.rfind("kotekan_gnss_rec_stream_frames_total{", 0) == 0
            && line.find("\"" + stage + "\"") != std::string::npos
            && line.find("\"" + result + "\"") != std::string::npos)
            return std::stod(line.substr(line.rfind('}') + 1));
    return 0;
}

struct Case {
    const char* name;
    bool with_stage, enabled;
    double live; ///< the share of a chain's slots that run
    Far far;
};

/// Runs one case; returns the longest wait of the filling thread, ms.
double run_case(const Half& half, const Case& c, double seconds, int cpu, int numa, int index) {
    const Runs runs = [&](int chain, int slot, int) {
        return slot < c.live * half.chains[(size_t)chain].n_prn;
    };
    const std::string stream = "rec_stream" + std::to_string(index),
                      sender = "rec_send" + std::to_string(index);
    Receiver far(c.far);
    kotekan::Config config;
    config.update_config(
        json{{"log_level", "error"},
             {"cpu_affinity", {cpu}},
             {"samples_per_data_set", N_REC * HOPS},
             {"records", half.records()},
             {stream,
              {{"records", "/records"},
               {"gpu", 0},
               {"tiles_buf", "tiles"},
               {"ctl_buf", "ctl"},
               {"out_buf", "out"},
               {"updatable_config", {{"gnss_rec_stream", "/updatable_config/gnss_rec_stream"}}}}},
             {sender,
              {{"buf", "out"},
               {"server_ip", "127.0.0.1"},
               {"server_port", far.port()},
               {"send_timeout", 2},
               {"reconnect_time", 1},
               {"drop_frames", true},
               {"use_config_tracker", false},
               {"max_pacing_rate_mbps", 1400}}},
             {"updatable_config",
              {{"gnss_rec_stream",
                {{"kotekan_update_endpoint", "json"},
                 {"enabled", c.enabled},
                 {"leave_out", json::array()}}}}}});
    kotekan::configUpdater::instance().apply_config(config);
    kotekan::bufferContainer bc;
    const auto in_pool = metadataPool::create(32, sizeof(chordMetadata), "chord", "chordMetadata");
    const auto out_pool =
        metadataPool::create(32, sizeof(GnssChanMetadata), "gnss", "GnssChanMetadata");
    const auto make = [&](const char* name, int n, size_t bytes,
                          const std::shared_ptr<metadataPool>& pool) {
        auto b = std::make_unique<Buffer>(n, bytes, pool, name, "standard", numa, false, false,
                                          std::vector<int>{}, true);
        bc.add_buffer(name, b.get());
        return b;
    };
    const auto tiles = make("tiles", DEPTH, half.n_tile_values * 4, in_pool);
    const auto ctl = make("ctl", DEPTH, half.ctl_bytes, in_pool);
    const auto out = make("out", N_OUT, 6500000, out_pool);
    for (Buffer* b : {tiles.get(), ctl.get()}) {
        b->register_producer("gpu");
        b->register_consumer("work");
    }
    for (int k = 0; k < DEPTH; ++k) {
        half.write_ctl(ctl->frames[(size_t)k], 0, runs, (uint32_t)k);
        half.write_tiles((int32_t*)tiles->frames[(size_t)k], 300, (uint32_t)k);
    }

    std::mutex mtx;
    std::map<uint64_t, Clock::time_point> filled;
    std::vector<double> latency;
    uint64_t sent_bytes = 0;
    far.on_frame = [&](const StreamHeader& h) {
        std::lock_guard<std::mutex> lk(mtx);
        if (filled.count(h.frame_no))
            latency.push_back(ms(Clock::now() - filled[h.frame_no]));
        sent_bytes = h.bytes;
    };

    std::unique_ptr<TimedStream> stage;
    std::unique_ptr<GnssRecStreamSend> send;
    if (c.with_stage) {
        stage = std::make_unique<TimedStream>(config, "/" + stream, bc);
        send = std::make_unique<GnssRecStreamSend>(config, "/" + sender, bc);
        stage->start();
        send->start();
    }
    std::atomic<bool> end{false};
    std::thread work([&] {
        for (int id = 0; !end; id = (id + 1) % DEPTH) {
            if (!ctl->wait_for_full_frame("work", id) || !tiles->wait_for_full_frame("work", id))
                return;
            std::this_thread::sleep_for(std::chrono::milliseconds(12));
            ctl->mark_frame_empty("work", id);
            tiles->mark_frame_empty("work", id);
        }
    });

    double longest = 0;
    const auto take = [&](int id) {
        const auto t0 = Clock::now();
        tiles->wait_for_empty_frame("gpu", id);
        ctl->wait_for_empty_frame("gpu", id);
        longest = std::max(longest, ms(Clock::now() - t0));
    };
    for (int k = 0; k < AHEAD; ++k)
        take(k);
    const int n = (int)(seconds * 1e3 / PERIOD_MS);
    const auto cpu0 = cpu_by_name();
    const auto start = Clock::now();
    for (int k = 0; k < n; ++k) {
        const int id = k % DEPTH;
        take((k + AHEAD) % DEPTH);
        const int64_t hop0 = 1000000 + (int64_t)k * N_REC * HOPS;
        for (size_t i = 0; i < half.chains.size(); ++i)
            ((gnss_gpu::FrameHdr*)(ctl->frames[(size_t)id] + half.ctl_offset[i]))->seq0 =
                hop0 * FFT_LEN;
        // The GPU writes to memory, so the frame is in no cache.
        for (size_t b = 0; b < tiles->frame_size; b += 64)
            _mm_clflush(tiles->frames[(size_t)id] + b);
        std::this_thread::sleep_until(
            start
            + std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double, std::milli>((k + 1) * PERIOD_MS)));
        tiles->allocate_new_metadata_object(id);
        const auto m = get_chord_metadata(tiles.get(), id);
        m->set_fpga_seq_num(hop0);
        m->set_coarse_freq(half.coarse_freq);
        {
            std::lock_guard<std::mutex> lk(mtx);
            filled[(uint64_t)k] = Clock::now();
        }
        tiles->mark_frame_full("gpu", id);
        ctl->mark_frame_full("gpu", id);
    }
    const double wall = ms(Clock::now() - start) / 1e3;
    const auto cpu1 = cpu_by_name();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    std::map<std::string, double> n_by;
    for (const char* r : {"packed", "off", "late", "full", "mismatch", "error"})
        n_by[r] = metric("/" + stream, r);
    end = true;
    if (stage) {
        stage->stop();
        send->stop();
    }
    for (Buffer* b : {tiles.get(), ctl.get(), out.get()})
        b->send_shutdown_signal();
    if (stage) {
        stage->join();
        send->join();
    }
    work.join();
    kotekan::configUpdater::instance().reset();

    const auto used = [&](const std::string& name) {
        const auto a = cpu0.find(name), b = cpu1.find(name);
        return b == cpu1.end() ? 0.0
                               : 100 * (b->second - (a == cpu0.end() ? 0.0 : a->second)) / wall;
    };
    const auto at = [](std::vector<double> v, double q) {
        if (v.empty())
            return 0.0;
        std::sort(v.begin(), v.end());
        return v[(size_t)(q * (double)(v.size() - 1))];
    };
    const std::vector<double> none;
    const std::vector<double>& pack = stage ? stage->pack_ms : none;
    std::printf("%-26s longest producer wait %7.3f ms | frames %4d: packed %4.0f off %4.0f late "
                "%3.0f full %4.0f other %2.0f | received %4lu, %lu bad, %.2f MB each | pack ms "
                "median %.2f p99 %.2f max %.2f | filled to received ms median %.1f max %.1f | "
                "%% of a core: release %.2f pack %.2f send %.2f\n",
                c.name, longest, n, n_by["packed"], n_by["off"], n_by["late"], n_by["full"],
                n_by["mismatch"] + n_by["error"], far.frames.load(), far.bad.load(),
                (double)sent_bytes / 1e6, at(pack, 0.5), at(pack, 0.99), at(pack, 1),
                at(latency, 0.5), at(latency, 1), used("/" + stream), used("rec_stream_pack"),
                used("/" + sender));
    std::fflush(stdout);
    return longest;
}

} // namespace

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::atof(argv[1]) : 10;
    const int cpu = argc > 2 ? std::atoi(argv[2]) : 20;
    const int numa = argc > 3 ? std::atoi(argv[3]) : 1;
    signal(SIGTERM, SIG_IGN); // as in the unit tests: a FATAL_ERROR then only throws
    const Half half(node_chains());
    const Case cases[] = {
        {"without the stage", false, false, 0.44, Far::good},
        {"switch off", true, false, 0.44, Far::good},
        {"0.44 of the slots", true, true, 0.44, Far::good},
        {"every slot", true, true, 1.0, Far::good},
        {"no receiver", true, true, 0.44, Far::absent},
        {"slow receiver", true, true, 0.44, Far::slow},
        {"receiver does not read", true, true, 0.44, Far::stuck},
        {"receiver restarts", true, true, 0.44, Far::restart},
        {"every slot, does not read", true, true, 1.0, Far::stuck},
    };
    bool held = false;
    int index = 0;
    for (const Case& c : cases)
        held |= run_case(half, c, seconds, cpu, numa, index++) > PERIOD_MS / 2;
    return held;
}
