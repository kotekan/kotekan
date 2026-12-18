#define BOOST_TEST_MODULE "test_gnss_n2project_mask"

#include "Config.hpp"                // for Config
#include "GnssN2Project.hpp"         // for GnssN2Project
#include "NDArray.hpp"               // for GenericNDArray
#include "Telescope.hpp"             // for Telescope
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "chordMetadata.hpp"         // for get_chord_metadata, chordMetadata
#include "configUpdater.hpp"         // for configUpdater
#include "gnssN2ProjectMath.hpp"     // for Layout, writeback, basis_head_bytes
#include "gnssProjSubspace.hpp"      // for ProjBoard, ProjEntry
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadataFactory.hpp"       // for metadataFactory
#include "test_utils.hpp"            // for add_test_telescope_config
#include "visUtil.hpp"               // for ts_to_double

#include "json.hpp" // for json

#include <algorithm>
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_REQUIRE
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::configUpdater;
using kotekan::metadataFactory;
using json = nlohmann::json;
using cd = std::complex<double>;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

// 32 inputs: stations 0-23 (tracker elements in the same order, X 0-11, Y 12-23), 24-31 outside.
static const int n_elem = 32;
static const int n_st = 24;
static const int n_freq = 2;
static const int spd = 4096;
static const int64_t seq0 = 1000000;
static const int masked_input = 5;
static const int n_frames = 12;

static std::vector<int> range(int lo, int hi, int skip = -1) {
    std::vector<int> v;
    for (int i = lo; i < hi; ++i)
        if (i != skip)
            v.push_back(i);
    return v;
}

static json base_config() {
    json cfg;
    cfg["type"] = "config";
    cfg["log_level"] = "WARN";
    cfg["cpu_affinity"] = std::vector<int>{0};
    add_test_telescope_config(cfg);
    cfg["gps_time"] = {{"frame0_nano", 1767225600000000000}};
    cfg["chord_pool"] = {{"kotekan_metadata_pool", "chordMetadata"}, {"num_metadata_objects", 64}};
    cfg["num_polarizations"] = 2;
    cfg["num_elements"] = n_elem;
    cfg["num_local_freq"] = n_freq;
    cfg["samples_per_data_set"] = spd;
    cfg["sub_integration_ntime"] = spd;
    return cfg;
}

// A lanes stage on @p stations; with @p noise its model on each station's X-Y pair.
static json stage_config(const std::vector<int>& stations, bool noise, bool subscribe) {
    json s;
    s["kotekan_stage"] = "GnssN2Project";
    s["stations"] = stations;
    s["source"] = "lanes";
    s["board_group"] = "/tb";
    s["tracker_stations"] = range(0, n_st);
    s["k_lanes_max"] = 2;
    s["lane_max_age_s"] = 1e6;
    s["lane_coh_min"] = 0.05;
    s["live_freq_ids"] = {0, 1};
    s["k_max"] = 2;
    if (noise) {
        s["noise_model"] = true;
        s["noise_model_tau_s"] = 0.5;
        json pairs = json::array();
        for (int a = 0; a < n_st / 2; ++a)
            if (std::find(stations.begin(), stations.end(), a) != stations.end()
                && std::find(stations.begin(), stations.end(), a + n_st / 2) != stations.end())
                pairs.push_back({a, a + n_st / 2});
        s["noise_model_pairs"] = pairs;
    }
    if (subscribe)
        s["updatable_config"]["bad_inputs"] = "/updatable_config/bad_inputs";
    return s;
}

static json bad_inputs_block(const std::vector<int>& bad, double start_time) {
    return {{"kotekan_update_endpoint", "json"},
            {"bad_inputs", bad},
            {"start_time", start_time},
            {"update_id", "initial"}};
}

static std::shared_ptr<kotekan::GenericNDArray> corr_desc() {
    gnss_n2proj::Layout L;
    L.n_elem = n_elem;
    return kotekan::GenericNDArray::describe(
        kotekan::int32, "n2k_correlation", {1, n_freq, L.num_blocks(), L.bs, L.bs, 2},
        {"Tc", "F", "DPhi", "DPlo1", "DPlo2", "C"}, {spd, 1, 16, 1, 1, 1});
}

// Two lane directions per channel on the board, on the tracker element axis.
static void publish_lanes() {
    const double now_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    for (int fid = 0; fid < n_freq; ++fid)
        for (int l = 0; l < 2; ++l) {
            gnss::ProjEntry e;
            e.owner = "/test/lane/" + std::to_string(l + 1);
            e.src = 2;
            e.t_pub = now_s;
            e.power = 10.0 - l;
            e.coh = 0.5;
            e.n = n_st;
            e.k = 1;
            for (int i = 0; i < n_st; ++i) {
                const double ph = 0.37 * (l + 1) * i + 0.9 * fid + 0.2 * l;
                e.q.emplace_back((float)std::cos(ph), (float)std::sin(ph));
            }
            gnss::ProjBoard::instance().publish("/tb", fid, e);
        }
}

// Frame i: noise plus two sources, one of them on the board's first lane, as a Hermitian matrix
// over all inputs; the masked input carries a strong source of its own.
static void fill_frame(int32_t* f, int i) {
    gnss_n2proj::Layout L;
    L.n_elem = n_elem;
    std::mt19937 rng(1234 + i);
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<int> all = range(0, n_elem);
    std::vector<cd> V((size_t)n_elem * n_elem);
    for (int fid = 0; fid < n_freq; ++fid) {
        std::vector<cd> a(n_elem), b(n_elem);
        for (int k = 0; k < n_elem; ++k) {
            const double ph = 0.37 * k + 0.9 * fid;
            a[k] = std::polar(30.0, -ph);
            b[k] = cd(g(rng), g(rng)) * 10.0;
        }
        b[masked_input] *= 50.0;
        for (int r = 0; r < n_elem; ++r)
            for (int c = 0; c <= r; ++c) {
                cd v = a[r] * std::conj(a[c]) + b[r] * std::conj(b[c]);
                if (r == c)
                    v += 400.0 + 50.0 * r;
                else
                    v += cd(g(rng), g(rng)) * 5.0;
                V[(size_t)r * n_elem + c] = v;
                V[(size_t)c * n_elem + r] = std::conj(v);
            }
        gnss_n2proj::writeback(L, f + (size_t)fid * L.per_freq(), all, V.data());
    }
}

struct Harness {
    std::unique_ptr<Config> config;
    std::unique_ptr<metadataFactory> mfac;
    std::shared_ptr<metadataPool> pool;
    std::unique_ptr<Buffer> in;
    std::vector<std::unique_ptr<Buffer>> bufs;
    bufferContainer bc;
    std::vector<std::unique_ptr<GnssN2Project>> stages;
    std::vector<std::vector<std::vector<int32_t>>> out;   ///< [stage][frame]
    std::vector<std::vector<std::vector<uint8_t>>> basis; ///< [stage][frame], with basis_buf
    size_t frame_size = 0;

    explicit Harness(const json& cfg) {
        config = std::make_unique<Config>();
        config->update_config(cfg);
        configUpdater::instance().apply_config(*config);
        Telescope::instance(*config);
        mfac = std::make_unique<metadataFactory>(*config);
        pool = mfac->build_pools()["chord_pool"];
        gnss_n2proj::Layout L;
        L.n_elem = n_elem;
        frame_size = L.per_freq() * n_freq * sizeof(int32_t);
        in = std::make_unique<Buffer>(n_frames, frame_size, pool, "in", "ndarray", 0, false, false,
                                      std::vector<int>{}, true);
        in->ensure_frame_desc(corr_desc());
        in->register_producer("test");
        bc.add_buffer("in", in.get());
    }

    Buffer* add_buffer(const std::string& name, size_t size, bool ndarray) {
        bufs.push_back(std::make_unique<Buffer>(n_frames, size, pool, name,
                                                ndarray ? "ndarray" : "standard", 0, false, false,
                                                std::vector<int>{}, true));
        if (ndarray)
            bufs.back()->ensure_frame_desc(corr_desc());
        bc.add_buffer(name, bufs.back().get());
        return bufs.back().get();
    }

    // Constructs the stages named in the config (each reads "in", writes "<name>_out" and, if
    // the config gives basis_buf, "<name>_basis").
    void build(const std::vector<std::string>& names, size_t basis_size) {
        for (const std::string& nm : names) {
            add_buffer(nm + "_out", frame_size, true);
            if (basis_size)
                add_buffer(nm + "_basis", basis_size, false);
        }
        for (const std::string& nm : names)
            stages.push_back(std::make_unique<GnssN2Project>(*config, "/" + nm, bc));
        for (const std::string& nm : names) {
            bc.get_buffer(nm + "_out")->register_consumer("test");
            if (basis_size)
                bc.get_buffer(nm + "_basis")->register_consumer("test");
        }
        out.resize(names.size());
        basis.resize(names.size());
    }

    void run(const std::vector<std::string>& names, bool with_basis) {
        for (auto& s : stages)
            s->start();
        for (int i = 0; i < n_frames; ++i) {
            int32_t* f = (int32_t*)in->wait_for_empty_frame("test", i % in->num_frames);
            BOOST_REQUIRE(f != nullptr);
            fill_frame(f, i);
            in->allocate_new_metadata_object(i % in->num_frames);
            auto meta = get_chord_metadata(in.get(), i % in->num_frames);
            meta->set_fpga_seq_num(seq0 + (int64_t)i * spd);
            meta->set_coarse_freq({0, 1});
            in->mark_frame_full("test", i % in->num_frames);
        }
        for (size_t s = 0; s < names.size(); ++s)
            for (int i = 0; i < n_frames; ++i) {
                Buffer* ob = bc.get_buffer(names[s] + "_out");
                const int32_t* o = (const int32_t*)ob->wait_for_full_frame("test", i);
                BOOST_REQUIRE(o != nullptr);
                out[s].emplace_back(o, o + frame_size / sizeof(int32_t));
                ob->mark_frame_empty("test", i);
                if (with_basis) {
                    Buffer* bb = bc.get_buffer(names[s] + "_basis");
                    const uint8_t* b = bb->wait_for_full_frame("test", i);
                    BOOST_REQUIRE(b != nullptr);
                    basis[s].emplace_back(b, b + bb->frame_size);
                    bb->mark_frame_empty("test", i);
                }
            }
        in->send_shutdown_signal();
        for (auto& b : bufs)
            b->send_shutdown_signal();
        for (auto& s : stages) {
            s->stop();
            s->join();
        }
        configUpdater::instance().reset();
    }
};

// The largest |a - b| over two output frames.
static int64_t max_diff(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    int64_t m = 0;
    for (size_t k = 0; k < a.size(); ++k)
        m = std::max<int64_t>(m, std::llabs((int64_t)a[k] - b[k]));
    return m;
}

// Every word of a frame's products with input i, both triangles.
static std::vector<int32_t> products_of(const std::vector<int32_t>& f, int i) {
    gnss_n2proj::Layout L;
    L.n_elem = n_elem;
    std::vector<int32_t> v;
    for (int fid = 0; fid < n_freq; ++fid)
        for (int j = 0; j < n_elem; ++j) {
            const size_t k = (size_t)fid * L.per_freq() + (i >= j ? L.idx(i, j) : L.idx(j, i));
            v.push_back(f[k]);
            v.push_back(f[k + 1]);
        }
    return v;
}

BOOST_AUTO_TEST_CASE(masked_station_is_an_outside_input) {
    // A: all 24 stations, input 5 flagged from the start (and input 30, outside the stations,
    // ignored). B: input 5 left out of the stations. With the noise model and the basis record.
    json cfg = base_config();
    cfg["updatable_config"]["bad_inputs"] = bad_inputs_block({masked_input, 30}, 0.0);
    const std::vector<int> st_a = range(0, n_st), st_b = range(0, n_st, masked_input);
    cfg["a"] = stage_config(st_a, true, true);
    cfg["b"] = stage_config(st_b, true, false);
    const size_t np_a = 12, np_b = 11;
    const size_t basis_a = gnss_n2proj::basis_head_bytes(n_st, np_a)
                           + n_freq * gnss_n2proj::basis_slot_bytes(2, n_st, np_a);
    const size_t basis_b = gnss_n2proj::basis_head_bytes(n_st - 1, np_b)
                           + n_freq * gnss_n2proj::basis_slot_bytes(2, n_st - 1, np_b);
    cfg["a"]["basis_buf"] = "a_basis";
    cfg["b"]["basis_buf"] = "b_basis";
    for (const char* nm : {"a", "b"}) {
        cfg[nm]["in_buf"] = "in";
        cfg[nm]["out_buf"] = std::string(nm) + "_out";
    }
    publish_lanes();
    Harness h(cfg);
    h.build({"a", "b"}, std::max(basis_a, basis_b));
    h.run({"a", "b"}, true);

    for (int i = 0; i < n_frames; ++i) {
        BOOST_CHECK_MESSAGE(max_diff(h.out[0][i], h.out[1][i]) <= 1,
                            "frame " << i << ": masked and outside differ by "
                                     << max_diff(h.out[0][i], h.out[1][i]));
        // The products are projected: not the input
        std::vector<int32_t> raw(h.out[0][i].size());
        fill_frame(raw.data(), i);
        BOOST_CHECK(max_diff(h.out[0][i], raw) > 100);
        // The masked input's own product is untouched
        BOOST_CHECK(products_of(h.out[0][i], masked_input)[2 * masked_input]
                    == products_of(raw, masked_input)[2 * masked_input]);
    }
    // A's record keeps all 24 stations; the masked one has no basis, no auto and no pair.
    const uint8_t* rec = h.basis[0].back().data();
    int32_t head[7];
    std::memcpy(head, rec + 8, sizeof(head));
    BOOST_CHECK_EQUAL(head[1], n_st);
    const size_t slot_bytes = gnss_n2proj::basis_slot_bytes(2, n_st, np_a);
    for (int s = 0; s < n_freq; ++s) {
        const uint8_t* slot = rec + gnss_n2proj::basis_head_bytes(n_st, np_a) + s * slot_bytes;
        int32_t k;
        std::memcpy(&k, slot + 4, sizeof(k));
        BOOST_CHECK_EQUAL(k, 2);
        const std::complex<float>* q = (const std::complex<float>*)(slot + 16);
        const float* d = (const float*)(slot + 16 + 8 * 2 * n_st);
        const std::complex<float>* sp = (const std::complex<float>*)(d + n_st);
        for (int j = 0; j < k; ++j)
            BOOST_CHECK(q[j * n_st + masked_input] == std::complex<float>(0.0f, 0.0f));
        BOOST_CHECK_EQUAL(d[masked_input], 0.0f);
        BOOST_CHECK(d[0] > 0.0f);
        BOOST_CHECK(sp[masked_input] == std::complex<float>(0.0f, 0.0f));
        BOOST_CHECK(std::abs(sp[0]) > 0.0f);
    }
}

BOOST_AUTO_TEST_CASE(mask_switches_on_the_frame_after_start_time) {
    // a2 starts with no flags and is posted input 5 from just before frame 5's first sample;
    // c2 keeps all stations unmasked; b2 never has input 5. Before the switch a2 is c2, from it
    // a2 is b2. An outage update is ignored.
    json cfg = base_config();
    cfg["updatable_config"]["bad_inputs"] = bad_inputs_block({}, 0.0);
    cfg["a2"] = stage_config(range(0, n_st), false, true);
    cfg["c2"] = stage_config(range(0, n_st), false, false);
    cfg["b2"] = stage_config(range(0, n_st, masked_input), false, false);
    for (const char* nm : {"a2", "b2", "c2"}) {
        cfg[nm]["in_buf"] = "in";
        cfg[nm]["out_buf"] = std::string(nm) + "_out";
    }
    publish_lanes();
    Harness h(cfg);
    h.build({"a2", "b2", "c2"}, 0);
    GnssN2Project& a = *h.stages[0];
    const int k_switch = 5;
    const Telescope& tel = Telescope::instance();
    json outage = {{"bad_inputs", range(0, 13)},
                   {"start_time", ts_to_double(tel.to_time(seq0 + 2 * spd))},
                   {"update_id", "outage"}};
    json u = {{"bad_inputs", {masked_input}},
              {"start_time", ts_to_double(tel.to_time(seq0 + k_switch * spd - 100))},
              {"update_id", "u"}};
    BOOST_CHECK(a.bad_inputs_callback(outage));
    BOOST_CHECK(a.bad_inputs_callback(u));
    h.run({"a2", "b2", "c2"}, false);

    for (int i = 0; i < n_frames; ++i) {
        const int64_t d_c = max_diff(h.out[0][i], h.out[2][i]);
        const int64_t d_b = max_diff(h.out[0][i], h.out[1][i]);
        if (i < k_switch)
            BOOST_CHECK_MESSAGE(d_c == 0, "frame " << i << ": A differs from C by " << d_c);
        else
            BOOST_CHECK_MESSAGE(d_b <= 1, "frame " << i << ": A differs from B by " << d_b);
    }
    BOOST_CHECK(max_diff(h.out[1][k_switch], h.out[2][k_switch]) > 100);
}
