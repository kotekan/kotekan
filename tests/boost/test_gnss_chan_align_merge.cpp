#define BOOST_TEST_MODULE "test_gnss_chan_align_merge"

// GnssChanAlignMerge when sample_seq goes backwards: on one input (its node restarted) the merge
// carries on without it until it passes where it left off; on every input (the F-engine
// controller restarted) it FATALs. With band_freq_ids, the output names the inputs' channels;
// and GnssChanMetadata carries the names over the wire. Each case runs in a forked child, since
// FATAL_ERROR raises SIGTERM.

#include "Config.hpp"             // for Config
#include "GnssChanAlignMerge.hpp" // for GnssChanAlignMerge
#include "GnssChanMetadata.hpp"   // for get_gnss_chan_metadata
#include "bufferContainer.hpp"    // for bufferContainer
#include "kotekanLogging.hpp"     // for kotekanLogging
#include "metadata.hpp"           // for metadataPool
#include "visUtil.hpp"            // for frameID

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp>
#include <complex>
#include <csignal>
#include <ctime>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using json = nlohmann::json;
using cf = std::complex<float>;

namespace {

constexpr int N_IN = 3;
constexpr int N_CHAN = 2; // per input
constexpr int N_HOPS = 4;
constexpr int64_t BASE = 1000000000000; // sample_seq of epoch 0
constexpr int64_t STEP = N_HOPS;        // sample_seq per frame
constexpr int64_t BACK = 40000000000;   // a restarted node's step backwards

/// Runs @p fn in a forked child and returns the string it returns.
std::string in_child(std::string (*fn)()) {
    int fd[2];
    BOOST_REQUIRE(pipe(fd) == 0);
    const pid_t pid = fork();
    BOOST_REQUIRE(pid >= 0);
    if (pid == 0) {
        close(fd[0]);
        std::signal(SIGTERM, SIG_IGN); // FATAL_ERROR raises it before it throws
        const std::string msg = fn();
        if (write(fd[1], msg.data(), msg.size()) != (ssize_t)msg.size())
            _exit(2);
        _exit(0);
    }
    close(fd[1]);
    std::string msg;
    char b[256];
    ssize_t n;
    while ((n = read(fd[0], b, sizeof(b))) > 0)
        msg.append(b, (size_t)n);
    close(fd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    BOOST_REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    return msg;
}

/// A merge of N_IN inputs, fed and read by the test.
struct Merge {
    std::shared_ptr<metadataPool> pool =
        metadataPool::create(256, sizeof(GnssChanMetadata), "pool", "GnssChanMetadata");
    std::vector<std::unique_ptr<Buffer>> bufs;
    kotekan::bufferContainer bc;
    kotekan::Config config;
    std::unique_ptr<GnssChanAlignMerge> merge;
    std::vector<frameID> in_ids;
    std::unique_ptr<frameID> out_id;

    explicit Merge(const std::vector<int>& band = {}) {
        json cfg = {{"log_level", "warn"},
                    {"cpu_affinity", {0}},
                    {"merge",
                     {{"in_bufs", json::array()},
                      {"out_buf", "out"},
                      {"in_channels", std::vector<int>(N_IN, N_CHAN)},
                      {"samples_per_data_set", N_HOPS},
                      {"input_timeout_s", 2.0}}}};
        for (int i = 0; i < N_IN; ++i) {
            const std::string name = "in" + std::to_string(i);
            cfg["merge"]["in_bufs"].push_back(name);
            add(name, 16, N_HOPS * N_CHAN);
        }
        add("out", 32, N_HOPS * N_CHAN * N_IN);
        if (!band.empty())
            cfg["merge"]["band_freq_ids"] = band;
        config.update_config(cfg);
        merge = std::make_unique<GnssChanAlignMerge>(config, "/merge", bc);
        for (int i = 0; i < N_IN; ++i) {
            bufs[i]->register_producer("feeder");
            in_ids.emplace_back(bufs[i].get());
        }
        bufs[N_IN]->register_consumer("reader");
        out_id = std::make_unique<frameID>(bufs[N_IN].get());
        merge->start();
    }

    void add(const std::string& name, int n_frames, int n_cf) {
        bufs.push_back(std::make_unique<Buffer>(n_frames, n_cf * sizeof(cf), pool, name, "standard",
                                                0, false, false, std::vector<int>{}, false));
        bc.add_buffer(name, bufs.back().get());
    }

    /// A frame of epoch @p k on input @p i, every sample (i + 1, k), at sample_seq @p seq.
    void put(int i, int64_t seq, float k, const std::vector<int>& names = {}) {
        Buffer* b = bufs[i].get();
        cf* f = (cf*)b->wait_for_empty_frame("feeder", in_ids[i]);
        std::fill(f, f + N_HOPS * N_CHAN, cf((float)(i + 1), k));
        b->allocate_new_metadata_object(in_ids[i]);
        get_gnss_chan_metadata(b, in_ids[i])->sample_seq = seq;
        get_gnss_chan_metadata(b, in_ids[i])->freq_ids = names;
        b->mark_frame_full("feeder", in_ids[i]++);
    }
    void put(int i, int k) {
        put(i, BASE + k * STEP, (float)k);
    }

    /// The next output frame as "k:m" with k its epoch and m, per input, 1 for that input's
    /// epoch-k samples, 0 for zeros and x for anything else; "timeout" if none comes in 5 s.
    std::string get() {
        Buffer* b = bufs[N_IN].get();
        timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_sec += 5;
        if (b->wait_for_full_frame_timeout("reader", *out_id, until) != 0)
            return "timeout";
        const cf* f = (const cf*)b->frames[*out_id];
        const int64_t k = (get_gnss_chan_metadata(b, *out_id)->sample_seq - BASE) / STEP;
        std::string m;
        for (int i = 0; i < N_IN; ++i) {
            const cf v = f[i * N_CHAN];
            m += v == cf((float)(i + 1), (float)k) ? '1' : v == cf(0.0f, 0.0f) ? '0' : 'x';
        }
        b->mark_frame_empty("reader", (*out_id)++);
        return std::to_string(k) + ":" + m;
    }

    /// The next output frame's channel names, comma-separated.
    std::string names() {
        Buffer* b = bufs[N_IN].get();
        timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_sec += 5;
        if (b->wait_for_full_frame_timeout("reader", *out_id, until) != 0)
            return "timeout";
        std::string m;
        for (int f : get_gnss_chan_metadata(b, *out_id)->freq_ids)
            m += (m.empty() ? "" : ",") + std::to_string(f);
        b->mark_frame_empty("reader", (*out_id)++);
        return m;
    }

    /// The FATAL the stage raised, or "".
    std::string fatal() {
        for (int t = 0; t < 200; ++t) {
            const std::string msg = kotekan::kotekanLogging::get_error_message();
            if (msg != "not set")
                return msg;
            usleep(10000);
        }
        return "";
    }

    ~Merge() {
        merge->stop();
        for (auto& b : bufs)
            b->send_shutdown_signal();
        merge->join();
    }
};

/// Epochs 0-4 on every input, then epochs 5-9 on inputs 0 and 1 while input 2 sends frames from
/// BACK samples earlier, then epochs 10-14 on every input. Returns the outputs and any FATAL.
std::string one_input_resets() {
    Merge m;
    std::string out;
    for (int k = 0; k < 5; ++k)
        for (int i = 0; i < N_IN; ++i)
            m.put(i, k);
    for (int k = 0; k < 5; ++k)
        out += m.get() + " ";
    // Input 2's stale frames are queued before the others' epoch 5, so the merge finds them on
    // its next sweep.
    for (int k = 5; k < 8; ++k)
        m.put(2, BASE + k * STEP - BACK, -1.0f);
    for (int k = 5; k < 10; ++k)
        for (int i = 0; i < 2; ++i)
            m.put(i, k);
    for (int k = 5; k < 10; ++k)
        out += m.get() + " ";
    for (int k = 10; k < 15; ++k)
        for (int i = N_IN - 1; i >= 0; --i)
            m.put(i, k);
    for (int k = 10; k < 15; ++k)
        out += m.get() + " ";
    return out + "fatal:" + m.fatal();
}

/// Epochs 0-4 on every input, then every input sends frames from BACK samples earlier.
std::string all_inputs_reset() {
    Merge m;
    for (int k = 0; k < 5; ++k)
        for (int i = 0; i < N_IN; ++i)
            m.put(i, k);
    for (int k = 0; k < 5; ++k)
        m.get();
    for (int i = 0; i < N_IN; ++i)
        m.put(i, BASE + 5 * STEP - BACK, -1.0f);
    return m.fatal();
}

/// Inputs 0 and 1 name their channels, input 2 none; then input 1 names a channel outside the
/// band.
std::string named_inputs() {
    Merge m({3, 19, 4, 20});
    for (int i = 0; i < N_IN; ++i)
        m.put(i, BASE, 0.0f,
              i == 0   ? std::vector<int>{3, 19}
              : i == 1 ? std::vector<int>{4}
                       : std::vector<int>{});
    std::string out = m.names() + " ";
    for (int i = 0; i < N_IN; ++i)
        m.put(i, BASE + STEP, 1.0f, i == 1 ? std::vector<int>{5} : std::vector<int>{});
    return out + "fatal:" + m.fatal();
}

/// Input 0's sender reconnects into input 2: its names leave input 0.
std::string sender_moves() {
    Merge m({3, 19, 4, 20});
    m.put(0, BASE, 0.0f, {3, 19});
    m.put(1, BASE, 0.0f, {4});
    m.put(2, BASE, 0.0f, {});
    std::string out = m.names() + " ";
    m.put(0, BASE + STEP, 1.0f, {});
    m.put(1, BASE + STEP, 1.0f, {4});
    m.put(2, BASE + STEP, 1.0f, {3, 19});
    return out + m.names();
}

} // namespace

BOOST_AUTO_TEST_CASE(metadata_names_round_trip) {
    GnssChanMetadata a, b;
    a.sample_seq = 123456789012;
    a.freq_ids = {3, 19, 51, 275};
    std::vector<char> w(a.get_serialized_size());
    a.serialize(w.data());
    BOOST_CHECK_EQUAL(w.size(), 12u);
    b.set_from_bytes(w.data(), w.size());
    BOOST_CHECK_EQUAL(b.sample_seq, a.sample_seq);
    BOOST_CHECK(b.freq_ids == a.freq_ids);
    // two combs, descending, or a freq_id out of range: sent unnamed
    for (const std::vector<int>& f : {std::vector<int>{3, 4}, std::vector<int>{19, 3},
                                      std::vector<int>{3, 3 + 16 * 18}, std::vector<int>{8192}}) {
        BOOST_CHECK(!gnss_chan_nameable(f));
        a.freq_ids = f;
        a.serialize(w.data());
        b.set_from_bytes(w.data(), w.size());
        BOOST_CHECK(b.freq_ids.empty());
    }
    // the highest CHORD freq_ids, as the L1 search taps carry them
    for (const std::vector<int>& f : {std::vector<int>{8175, 8191}, std::vector<int>{5974, 6070}}) {
        BOOST_CHECK(gnss_chan_nameable(f));
        a.freq_ids = f;
        a.serialize(w.data());
        b.set_from_bytes(w.data(), w.size());
        BOOST_CHECK(b.freq_ids == f);
    }
    // an old sender's word: unnamed
    std::fill(w.begin() + 8, w.end(), 0);
    b.set_from_bytes(w.data(), w.size());
    BOOST_CHECK(b.freq_ids.empty());
}

BOOST_AUTO_TEST_CASE(band_names_the_columns) {
    const std::string out = in_child(named_inputs);
    BOOST_TEST_MESSAGE(out);
    BOOST_CHECK_EQUAL(out.substr(0, out.find("fatal:")), "3,19,4,-1,-1,-1 ");
    BOOST_CHECK_NE(out.find("outside band_freq_ids"), std::string::npos);
}

BOOST_AUTO_TEST_CASE(one_input_backwards_rejoins) {
    const std::string out = in_child(one_input_resets);
    BOOST_TEST_MESSAGE(out);
    BOOST_CHECK_EQUAL(out, "0:111 1:111 2:111 3:111 4:111 "
                           "5:110 6:110 7:110 8:110 9:110 "
                           "10:111 11:111 12:111 13:111 14:111 fatal:");
}

BOOST_AUTO_TEST_CASE(all_inputs_backwards_is_fatal) {
    const std::string msg = in_child(all_inputs_reset);
    BOOST_TEST_MESSAGE(msg);
    BOOST_CHECK_NE(msg.find("BACKWARDS"), std::string::npos);
}

BOOST_AUTO_TEST_CASE(sender_moves_input) {
    BOOST_CHECK_EQUAL(in_child(sender_moves), "3,19,4,-1,-1,-1 -1,-1,4,-1,3,19");
}
