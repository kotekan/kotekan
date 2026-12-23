#define BOOST_TEST_MODULE "test_gnss_rec_stream"

// The record stream: a packed frame against gnss_gpu::assemble_epl on the same tiles, the
// GnssRecStream stage between buffers that are filled as cudaOutputData fills them, and its frames
// through GnssRecStreamSend and bufferRecv.

#include "Config.hpp"            // for Config
#include "GnssChanMetadata.hpp"  // for GnssChanMetadata, get_gnss_chan_metadata
#include "GnssRecStream.hpp"     // for GnssRecStream
#include "GnssRecStreamSend.hpp" // for GnssRecStreamSend
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "bufferRecv.hpp"        // for bufferRecv
#include "bufferSend.hpp"        // for bufferFrameHeaderNoConfigTracker
#include "chordMetadata.hpp"     // for chordMetadata, get_chord_metadata
#include "configUpdater.hpp"     // for configUpdater
#include "gnssEplAssemble.hpp"   // for EplShape
#include "gnssRecPack.hpp"       // for Packer, PackChain
#include "gnssRecStream.hpp"     // for check_frame, cell_values, ...
#include "gnss_rec_frames.hpp"   // for Half, node_chains, small_chains
#include "restServer.hpp"        // for restServer

#include "json.hpp" // for json

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <boost/test/included/unit_test.hpp>
#include <chrono>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace gnss_rec;
using namespace gnss_rec_test;
using nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
void sleep_ms(double ms) {
    std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms));
}

/// The packer of a half, planned on its comb.
Packer make_packer(const Half& half, bool planned = true) {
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
    Packer p(chains);
    if (planned)
        BOOST_REQUIRE_EQUAL(p.plan(half.coarse_freq), "");
    return p;
}

struct Frame {
    std::vector<uint8_t> ctl;
    std::vector<int32_t> tiles;
};
Frame make_frame(const Half& half, int64_t hop0, const Runs& runs, uint32_t seed,
                 double rms = 300) {
    Frame f{std::vector<uint8_t>(half.ctl_bytes), std::vector<int32_t>(half.n_tile_values)};
    half.write_ctl(f.ctl.data(), hop0, runs, seed);
    half.write_tiles(f.tiles.data(), rms, seed + 1);
    return f;
}

/// Slots that run in every record, that start late, that stop early and that are dark.
bool mixed(int chain, int slot, int rec) {
    switch ((chain + slot) % 4) {
        case 0:
            return true;
        case 1:
            return rec >= 2;
        case 2:
            return rec == 0;
        default:
            return false;
    }
}
bool all(int, int, int) {
    return true;
}

constexpr uint64_t ALL_ON = ~0ULL;

} // namespace

// Every value that comes back from a frame is, to the last bit, what the record assembler makes of
// the same tiles: corr of assemble_epl times 1 / E.
BOOST_AUTO_TEST_CASE(a_frame_gives_the_nodes_own_values) {
    const Half half(node_chains());
    const Frame f = make_frame(half, 81920, mixed, 1);
    Packer packer = make_packer(half);
    std::vector<uint8_t> out(packer.max_frame_bytes(), 0xEE);
    StreamHeader h{};
    h.half = 1;
    h.frame_no = 7;
    BOOST_REQUIRE_EQUAL(packer.pack(f.ctl.data(), f.tiles.data(), 81920LL * FFT_LEN, ALL_ON, h,
                                    out.data(), out.size()),
                        "");
    BOOST_REQUIRE(check_frame(out.data(), out.size()) == nullptr);
    const auto* g = (const StreamHeader*)out.data();
    BOOST_CHECK_EQUAL(frame_length(out.data(), out.size()), g->bytes);
    BOOST_CHECK_EQUAL(g->frame_no, 7);
    BOOST_CHECK_EQUAL(g->seq0, 81920LL * FFT_LEN);
    BOOST_CHECK_EQUAL(g->utc0, UTC0);
    BOOST_CHECK_EQUAL(g->n_input, N_ELEM);
    BOOST_CHECK_EQUAL(g->n_rec, N_REC);
    BOOST_CHECK_EQUAL(g->hops_per_record, HOPS);
    BOOST_CHECK_EQUAL(g->fft_len, FFT_LEN);
    BOOST_CHECK_EQUAL(g->lanes, LANE_PROMPT);
    BOOST_CHECK_EQUAL(g->n_row_cut, 0);
    BOOST_CHECK_EQUAL(g->n_cell_shifted, 0);
    BOOST_REQUIRE_EQUAL(g->n_chain, half.chains.size());

    size_t next_row = 0, next_cell = 0, differ = 0, n_conj = 0;
    for (int i = 0; i < (int)half.chains.size(); ++i) {
        const ChainDef& def = half.chains[(size_t)i];
        const StreamChain& c = chains(out.data())[i];
        BOOST_CHECK_EQUAL(std::string(c.name), def.name);
        BOOST_CHECK_EQUAL(c.chain_id, i + 1);
        BOOST_CHECK_EQUAL(c.sent, 1);
        BOOST_REQUIRE_EQUAL(c.n_chan, def.n_chan);
        for (int k = 0; k < c.n_chan; ++k)
            BOOST_CHECK_EQUAL(freq_ids(out.data())[c.first_freq + k], half.freq_id(i, k));
        BOOST_CHECK_EQUAL(c.first_row, next_row);
        BOOST_CHECK_EQUAL(c.n_row, c.n_row_live);

        // The chain through the record assembler's own transform.
        const gnss_gpu::EplShape shape = half.shape(i);
        const uint8_t* block = f.ctl.data() + half.ctl_offset[(size_t)i];
        std::vector<uint8_t> epl(
            gnss_gpu::frame_bytes(def.n_prn, def.n_chan, gnss_gpu::ROWS_PLAIN, N_ELEM));
        shape.assemble("test", block, f.tiles.data(), epl.data(), epl.size());
        const auto* in_pc = (const gnss_gpu::PrnCtl*)(block + gnss_gpu::off_prnctl());
        const auto* pc = (const gnss_gpu::PrnCtl*)(epl.data() + gnss_gpu::off_prnctl());
        const auto* corr = (const double*)(epl.data() + gnss_gpu::off_corr(def.n_prn));
        const auto* energy = (const double*)(epl.data()
                                             + gnss_gpu::off_energy(def.n_prn, def.n_chan,
                                                                    gnss_gpu::ROWS_PLAIN, N_ELEM));
        for (int p = 0; p < def.n_prn; ++p)
            for (int r = 0; r < N_REC; ++r) {
                if (!mixed(i, p, r))
                    continue;
                BOOST_REQUIRE_LT(next_row, g->n_row);
                const StreamRow& row = rows(out.data())[next_row++];
                BOOST_REQUIRE(row.chain == i && row.slot == p && row.rec == r);
                BOOST_CHECK(std::memcmp(&row.ctl, &in_pc[r * def.n_prn + p], sizeof(row.ctl)) == 0);
                BOOST_CHECK_EQUAL(row.window_start, (81920LL + r * HOPS) * FFT_LEN);
                BOOST_CHECK_EQUAL(row.first_cell, next_cell);
                int n = 0;
                for (int k = 0; k < def.n_chan; ++k) {
                    if (!((row.ctl.chan_mask >> k) & 1))
                        continue;
                    ++n;
                    const StreamCell& cell = cells(out.data())[next_cell];
                    BOOST_REQUIRE_EQUAL(cell.chan, k);
                    BOOST_CHECK_EQUAL(cell.shift, 0);
                    double a[2 * N_ELEM];
                    BOOST_REQUIRE(cell_values(c, cell, values(out.data(), next_cell), N_ELEM, a));
                    ++next_cell;
                    const size_t prow =
                        (size_t)(pc[r * def.n_prn + p].job0 + gnss_gpu::ROW_P) * def.n_chan + k;
                    BOOST_CHECK_EQUAL(cell.energy, energy[prow]);
                    const double inv = 1.0 / energy[prow];
                    for (int e = 0; e < 2 * N_ELEM; ++e) {
                        const double want = corr[prow * N_ELEM * 2 + e] * inv;
                        differ += std::memcmp(&want, &a[e], sizeof(double)) != 0;
                    }
                    n_conj += (c.conj_mask >> k) & 1;
                }
                BOOST_CHECK_EQUAL(row.n_cell, n);
            }
    }
    BOOST_CHECK_EQUAL(next_row, g->n_row);
    BOOST_CHECK_EQUAL(next_cell, g->n_cell);
    BOOST_CHECK_EQUAL(differ, 0);
    BOOST_CHECK_GT(n_conj, 0);
    BOOST_TEST_MESSAGE("compared " << next_cell * 2 * N_ELEM << " numbers");
}

// A cell beyond int16 is shifted by the fewest bits that hold it, for its loudest input alone, and
// rounded without an offset; the other cells are untouched.
BOOST_AUTO_TEST_CASE(strong_cells_are_shifted_not_clipped) {
    const Half half(small_chains());
    Frame f = make_frame(half, 0, all, 3, 100);
    const struct {
        int32_t peak;
        int shift;
    } cases[] = {{32767, 0},  {-32767, 0},     {32768, 1},     {-32768, 1},  {65534, 1},
                 {65535, 2},  {-65535, 2},     {229376, 3},    {-229376, 3}, {262140, 4},
                 {262139, 3}, {INT32_MAX, 17}, {INT32_MIN, 17}};
    // One per slot of chain bbb, on its only channel.
    int slot = 0;
    for (const auto& c : cases) {
        *half.prompt(f.tiles.data(), 1, slot, 2, 0, 77) = c.peak;
        half.prompt(f.tiles.data(), 1, slot, 2, 0, 5)[1] = -4321;
        ++slot;
    }
    Packer packer = make_packer(half);
    std::vector<uint8_t> out(packer.max_frame_bytes());
    StreamHeader h{};
    BOOST_REQUIRE_EQUAL(
        packer.pack(f.ctl.data(), f.tiles.data(), 0, ALL_ON, h, out.data(), out.size()), "");
    BOOST_REQUIRE(check_frame(out.data(), out.size()) == nullptr);
    BOOST_CHECK_EQUAL(h.n_cell_shifted, std::size(cases) - 2);
    size_t seen = 0;
    for (uint32_t i = 0; i < h.n_row; ++i) {
        const StreamRow& row = rows(out.data())[i];
        for (uint32_t k = row.first_cell; k < row.first_cell + row.n_cell; ++k) {
            const StreamCell& cell = cells(out.data())[k];
            const bool strong = row.chain == 1 && row.rec == 2 && row.slot < (int)std::size(cases);
            BOOST_CHECK_EQUAL(cell.shift, strong ? cases[row.slot].shift : 0);
            seen += strong;
            const int64_t half_unit = (1LL << cell.shift) / 2;
            for (int e = 0; e < N_ELEM; ++e)
                for (int q : {0, 1}) {
                    const int64_t in =
                        half.prompt(f.tiles.data(), row.chain, row.slot, row.rec, cell.chan, e)[q];
                    const int64_t back =
                        (int64_t)values(out.data(), k)[2 * e + q] * (1LL << cell.shift);
                    BOOST_REQUIRE_LE(std::abs(back - in), half_unit);
                }
        }
    }
    BOOST_CHECK_EQUAL(seen, std::size(cases));
}

// With every slot running on every channel the frame has the size the buffer is made for.
BOOST_AUTO_TEST_CASE(every_slot_live_fits) {
    Half half(node_chains());
    Frame f = make_frame(half, 0, all, 5);
    for (int i = 0; i < (int)half.chains.size(); ++i) {
        auto* pc =
            (gnss_gpu::PrnCtl*)(f.ctl.data() + half.ctl_offset[(size_t)i] + gnss_gpu::off_prnctl());
        for (int k = 0; k < N_REC * half.chains[(size_t)i].n_prn; ++k)
            pc[k].chan_mask = ~0ULL; // bits above the channels do not count
    }
    Packer packer = make_packer(half);
    std::vector<uint8_t> out(packer.max_frame_bytes());
    StreamHeader h{};
    BOOST_REQUIRE_EQUAL(
        packer.pack(f.ctl.data(), f.tiles.data(), 0, ALL_ON, h, out.data(), out.size()), "");
    BOOST_CHECK(check_frame(out.data(), out.size()) == nullptr);
    BOOST_CHECK_EQUAL(h.n_cell, 2727 * N_REC);
    BOOST_CHECK_EQUAL(h.n_row, 600 * N_REC);
    BOOST_CHECK_EQUAL(h.n_row_cut, 0);
    BOOST_CHECK_EQUAL(h.bytes, packer.max_frame_bytes());
    BOOST_CHECK_LT(h.bytes, 6815744); // rec_stream_buf's frames in the nodes' config
    BOOST_TEST_MESSAGE("every slot: " << h.bytes << " bytes");
}

// With less room than that, the rows that do not fit are left out and counted, chain by chain; the
// frame is whole, ends inside its room, and what it holds is right.
BOOST_AUTO_TEST_CASE(more_live_than_fits) {
    const Half half(node_chains());
    const Frame f = make_frame(half, 0, all, 6);
    Packer packer = make_packer(half);
    uint32_t live = 0;
    {
        std::vector<uint8_t> out(packer.max_frame_bytes());
        StreamHeader h{};
        packer.pack(f.ctl.data(), f.tiles.data(), 0, ALL_ON, h, out.data(), out.size());
        live = h.n_row;
    }
    for (size_t room : {(size_t)3000000, (size_t)700001, packer.min_frame_bytes() + 40000,
                        packer.min_frame_bytes()}) {
        std::vector<uint8_t> out(room + 4096, 0xEE);
        StreamHeader h{};
        h.n_row_cut = 1000;
        BOOST_REQUIRE_EQUAL(
            packer.pack(f.ctl.data(), f.tiles.data(), 0, ALL_ON, h, out.data(), room), "");
        BOOST_CHECK(check_frame(out.data(), room) == nullptr);
        BOOST_CHECK_LE(h.bytes, room);
        BOOST_CHECK(
            std::all_of(out.begin() + room, out.end(), [](uint8_t b) { return b == 0xEE; }));
        BOOST_CHECK_EQUAL(h.n_row + h.n_row_cut - 1000, live);
        uint32_t chain_live = 0;
        for (uint32_t i = 0; i < h.n_chain; ++i)
            chain_live += chains(out.data())[i].n_row_live;
        BOOST_CHECK_EQUAL(chain_live, live);
        for (uint32_t i = 0; i < h.n_row; ++i) {
            const StreamRow& row = rows(out.data())[i];
            const StreamCell& cell = cells(out.data())[row.first_cell];
            BOOST_CHECK_EQUAL(values(out.data(), row.first_cell)[2 * 100 + 1],
                              half.prompt(const_cast<int32_t*>(f.tiles.data()), row.chain, row.slot,
                                          row.rec, cell.chan, 100)[1]);
        }
        BOOST_TEST_MESSAGE("room " << room << ": " << h.n_row << " of " << live << " rows, "
                                   << h.bytes << " bytes");
    }
}

// A chain the switch leaves out has its line in the table and no rows.
BOOST_AUTO_TEST_CASE(a_chain_left_out) {
    const Half half(small_chains());
    const Frame f = make_frame(half, 0, all, 7);
    Packer packer = make_packer(half);
    std::vector<uint8_t> out(packer.max_frame_bytes());
    StreamHeader h{};
    BOOST_REQUIRE_EQUAL(
        packer.pack(f.ctl.data(), f.tiles.data(), 0, ALL_ON & ~2ULL, h, out.data(), out.size()),
        "");
    BOOST_CHECK(check_frame(out.data(), out.size()) == nullptr);
    BOOST_CHECK_EQUAL(h.n_row, (5 + 4 + 3) * N_REC);
    const StreamChain& c = chains(out.data())[1];
    BOOST_CHECK(c.sent == 0 && c.n_row == 0 && c.n_row_live == 0 && c.n_chan == 1);
}

// A chain whose band is not on the comb is idle: its block is not read.
BOOST_AUTO_TEST_CASE(a_chain_off_the_comb) {
    const Half half(small_chains());
    Frame f = make_frame(half, 0, all, 8);
    std::memset(f.ctl.data() + half.ctl_offset[2], 0xFF, half.ctl_bytes - half.ctl_offset[2]);
    Packer packer = make_packer(half, false);
    std::vector<int> comb = half.coarse_freq;
    for (int k = 0; k < 4; ++k)
        comb[(size_t)half.local(2, k)] = -1;
    BOOST_REQUIRE_EQUAL(packer.plan(comb), "");
    std::vector<uint8_t> out(packer.max_frame_bytes());
    StreamHeader h{};
    BOOST_REQUIRE_EQUAL(
        packer.pack(f.ctl.data(), f.tiles.data(), 0, ALL_ON, h, out.data(), out.size()), "");
    BOOST_CHECK(check_frame(out.data(), out.size()) == nullptr);
    BOOST_CHECK_EQUAL(chains(out.data())[2].n_chan, 0);
    // ddd shares the first two of ccc's channels.
    BOOST_CHECK_EQUAL(chains(out.data())[3].n_chan, 0);
    BOOST_CHECK_EQUAL(h.n_row, (5 + 32) * N_REC);
    // Another comb later is refused, the first stays planned.
    BOOST_CHECK_NE(packer.plan(half.coarse_freq), "");
    BOOST_CHECK_EQUAL(packer.plan(comb), "");
}

// Only a channel above fft_len / 2 is conjugated: that one is its own image.
BOOST_AUTO_TEST_CASE(the_edge_of_the_second_zone) {
    PackChain c;
    c.name = "edge";
    c.shape = Half(small_chains()).shape(0);
    c.band = {FFT_LEN / 2 - 1, FFT_LEN / 2, FFT_LEN / 2 + 2};
    c.max_chan = 3;
    c.fft_len = FFT_LEN;
    Packer packer({c});
    BOOST_REQUIRE_EQUAL(packer.plan({FFT_LEN / 2 - 2, FFT_LEN / 2 - 1, FFT_LEN / 2}), "");
    // In the order of their frame channels.
    BOOST_CHECK(packer.chains()[0].freq_ids
                == std::vector<int>({FFT_LEN / 2 + 2, FFT_LEN / 2 - 1, FFT_LEN / 2}));
    BOOST_CHECK_EQUAL(packer.chains()[0].shape.conj_mask, 1);
}

// What does not fit the config is refused with a reason.
BOOST_AUTO_TEST_CASE(another_frame_is_refused) {
    const Half half(small_chains());
    const Frame good = make_frame(half, 64, all, 9);
    Packer packer = make_packer(half);
    std::vector<uint8_t> out(packer.max_frame_bytes());
    const auto refused = [&](const std::function<void(gnss_gpu::FrameHdr&, gnss_gpu::PrnCtl*)>& f,
                             int64_t hop0 = 64) {
        Frame bad = good;
        uint8_t* b = bad.ctl.data() + half.ctl_offset[1];
        f(*(gnss_gpu::FrameHdr*)b, (gnss_gpu::PrnCtl*)(b + gnss_gpu::off_prnctl()));
        StreamHeader h{};
        return !packer
                    .pack(bad.ctl.data(), bad.tiles.data(), hop0 * FFT_LEN, ALL_ON, h, out.data(),
                          out.size())
                    .empty();
    };
    using H = gnss_gpu::FrameHdr;
    using P = gnss_gpu::PrnCtl;
    BOOST_CHECK(!refused([](H&, P*) {}));
    BOOST_CHECK(refused([](H&, P*) {}, 65));
    BOOST_CHECK(refused([](H& h, P*) { h.seq0 += FFT_LEN; }));
    BOOST_CHECK(refused([](H& h, P*) { h._pad1 += 1; }));
    BOOST_CHECK(refused([](H& h, P*) { h.n_prn = 1 << 30; }));
    BOOST_CHECK(refused([](H& h, P*) { h.n_chan = 2; }));
    BOOST_CHECK(refused([](H& h, P*) { h.n_rec = 5; }));
    BOOST_CHECK(refused([](H& h, P*) { h.lanes_per_slot = 0; }));
    BOOST_CHECK(refused([](H&, P* p) { p[40].job0 = -1; }));
    BOOST_CHECK(refused([](H&, P* p) { p[40].job0 = INT32_MAX; }));
    BOOST_CHECK(refused([](H&, P* p) { p[40].job0 = 32 * gnss_gpu::MAX_REC * 4 - 3; }));
}

// Nothing a frame can hold makes the packer or a reader leave its arrays (run it with
// -fsanitize=address): the control array is overwritten at random behind its headers, as when the
// frame was released and is being filled again, and the packed frame before it is read.
BOOST_AUTO_TEST_CASE(random_bytes_are_survived) {
    const Half half(small_chains());
    const Frame good = make_frame(half, 64, mixed, 10);
    Packer packer = make_packer(half);
    std::mt19937 rng(11);
    int packed = 0, readable = 0;
    double sum = 0;
    for (int n = 0; n < 2000; ++n) {
        // Heap blocks of the exact size, so that a read past the end is seen.
        Frame f = good;
        std::vector<uint8_t> out(packer.max_frame_bytes() / (size_t)(1 + n % 3));
        for (unsigned k = 0; k < 1 + rng() % 8; ++k)
            f.ctl[rng() % f.ctl.size()] = (uint8_t)rng();
        for (unsigned k = 0; k < 8; ++k)
            f.tiles[rng() % f.tiles.size()] = (int32_t)rng();
        StreamHeader h{};
        if (!packer
                 .pack(f.ctl.data(), f.tiles.data(), 64LL * FFT_LEN, ALL_ON, h, out.data(),
                       out.size())
                 .empty())
            continue;
        ++packed;
        BOOST_REQUIRE(check_frame(out.data(), out.size()) == nullptr);
        for (unsigned k = 0; k < rng() % 4; ++k)
            out[rng() % std::min<size_t>(h.off_value, out.size())] = (uint8_t)rng();
        const size_t room = rng() % 8 ? out.size() : rng() % out.size();
        const std::vector<uint8_t> got(out.begin(), out.begin() + (long)room);
        if (check_frame(got.data(), got.size()) != nullptr)
            continue;
        ++readable;
        const auto* g = (const StreamHeader*)got.data();
        for (uint32_t i = 0; i < g->n_row; ++i) {
            const StreamRow& row = rows(got.data())[i];
            for (uint32_t k = row.first_cell; k < row.first_cell + row.n_cell; ++k) {
                double a[2 * N_ELEM] = {};
                BOOST_REQUIRE_EQUAL(g->n_input, N_ELEM);
                cell_values(chains(got.data())[row.chain], cells(got.data())[k],
                            values(got.data(), k), N_ELEM, a);
                sum += a[0];
            }
        }
    }
    BOOST_CHECK_GT(packed, 1000);
    BOOST_CHECK_GT(readable, 500);
    BOOST_TEST_MESSAGE(packed << " packed, " << readable << " readable, " << sum);
}

// ---------------------------------------------------------------------------------------------
// The stage

namespace {

/// GnssRecStream with a hook before the packing of each frame, on the packer's thread.
class HookedStream : public GnssRecStream {
public:
    HookedStream(kotekan::Config& config, const std::string& name, kotekan::bufferContainer& bc) :
        GnssRecStream(config, name, bc) {}
    std::function<void(uint64_t)> hook;
    std::atomic<int> calls{0};

protected:
    std::string pack(const uint8_t* ctl, const int32_t* tiles, int64_t seq0, uint64_t on,
                     StreamHeader& h, uint8_t* out) override {
        ++calls;
        if (hook)
            hook(h.frame_no);
        return GnssRecStream::pack(ctl, tiles, seq0, on, h, out);
    }
};

/// The status of the reply to a POST of @p body to the switch.
int post_switch(const json& body) {
    static bool started = false;
    if (!started)
        kotekan::restServer::instance().start("127.0.0.1", 0);
    started = true;
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(kotekan::restServer::instance().port());
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (fd < 0 || connect(fd, (sockaddr*)&addr, sizeof(addr)) != 0)
        throw std::runtime_error("cannot connect to the REST server");
    const std::string data = body.dump();
    const std::string req =
        "POST /updatable_config/gnss_rec_stream HTTP/1.0\r\nContent-Type: application/json\r\n"
        "Content-Length: "
        + std::to_string(data.size()) + "\r\n\r\n" + data;
    if (send(fd, req.data(), req.size(), 0) != (ssize_t)req.size())
        throw std::runtime_error("cannot send");
    std::string reply;
    char b[4096];
    ssize_t n;
    while ((n = recv(fd, b, sizeof(b), 0)) > 0)
        reply.append(b, (size_t)n);
    close(fd);
    return std::stoi(reply.substr(reply.find(' ') + 1, 3));
}

int free_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(addr);
    BOOST_REQUIRE(fd >= 0 && bind(fd, (sockaddr*)&addr, sizeof(addr)) == 0
                  && getsockname(fd, (sockaddr*)&addr, &len) == 0);
    close(fd);
    return ntohs(addr.sin_port);
}

/// A half's two input buffers, eight frames deep, filled at a steady rate by a thread that takes
/// each frame AHEAD frames before it fills it, as cudaOutputData does; a second consumer that
/// holds each frame a while, as the record assembler does; and, unless without, the stage and a
/// reader of its frames, directly or at the far end of a connection.
struct Pipeline {
    static constexpr int DEPTH = 8, AHEAD = 3;
    static constexpr double WORK_MS = 12;

    Half half{small_chains()};
    double period_ms;
    kotekan::Config config;
    kotekan::bufferContainer bc;
    std::shared_ptr<metadataPool> chord =
        metadataPool::create(32, sizeof(chordMetadata), "main_pool", "chordMetadata");
    std::shared_ptr<metadataPool> gnss =
        metadataPool::create(32, sizeof(GnssChanMetadata), "gnss_pool", "GnssChanMetadata");
    std::unique_ptr<Buffer> tiles, ctl, out, received;
    Buffer* read_from = nullptr;
    std::unique_ptr<HookedStream> stage;
    std::unique_ptr<GnssRecStreamSend> send;
    std::unique_ptr<bufferRecv> recv;
    std::vector<std::thread> threads;
    std::atomic<bool> end{false};
    std::atomic<int> frames{0};
    double longest_wait = 0;                           ///< of the filling thread, ms
    std::function<void(int, Buffer&, uint8_t*)> spoil; ///< frame number, tiles buffer, control

    std::atomic<bool> read{true}; ///< the reader takes frames
    std::atomic<bool> work{true}; ///< the other consumer takes frames
    std::mutex mtx;
    std::vector<StreamHeader> got; ///< under mtx, as are errors and sent_last
    uint64_t sent_last = 0;        ///< bit per chain: sent in the last frame
    std::vector<std::string> errors;

    /// @p room: the size of the output frames as a part of what every slot takes.
    Pipeline(double period, bool with_stage, bool enabled = true, double max_hold_ms = 40,
             bool wire = false, double room = 1) : period_ms(period) {
        // Each stage registers its metrics under its own name.
        static int n_made = 0;
        const std::string name = "stream" + std::to_string(n_made++);
        const int port = wire ? free_port() : 0;
        const json cfg = {
            {"log_level", "warn"},
            {"cpu_affinity", {0, 1, 2, 3}},
            {"samples_per_data_set", N_REC * HOPS},
            {"records", half.records()},
            {name,
             {{"records", "/records"},
              {"gpu", 1},
              {"max_hold_ms", max_hold_ms},
              {"tiles_buf", "tiles"},
              {"ctl_buf", "ctl"},
              {"out_buf", "out"},
              {"updatable_config", {{"gnss_rec_stream", "/updatable_config/gnss_rec_stream"}}}}},
            {name + "_send",
             {{"buf", "out"},
              {"server_ip", "127.0.0.1"},
              {"server_port", port},
              {"reconnect_time", 1},
              {"use_config_tracker", false}}},
            {name + "_recv",
             {{"buf", "received"},
              {"listen_port", port},
              {"allow_short_frames", true},
              {"use_config_tracker", false}}},
            {"updatable_config",
             {{"gnss_rec_stream",
               {{"kotekan_update_endpoint", "json"},
                {"enabled", enabled},
                {"leave_out", json::array()}}}}}};
        config.update_config(cfg);
        kotekan::configUpdater::instance().apply_config(config);
        const auto make = [&](const char* name, int n, size_t bytes) {
            auto b = std::make_unique<Buffer>(n, bytes, n == DEPTH ? chord : gnss, name, "standard",
                                              0, false, false, std::vector<int>{}, true);
            bc.add_buffer(name, b.get());
            return b;
        };
        tiles = make("tiles", DEPTH, half.n_tile_values * 4);
        ctl = make("ctl", DEPTH, half.ctl_bytes);
        out = make("out", 6, (size_t)(room * make_packer(half).max_frame_bytes()));
        received = make("received", 6, out->frame_size);
        read_from = wire ? received.get() : out.get();
        for (Buffer* b : {tiles.get(), ctl.get()}) {
            b->register_producer("gpu");
            b->register_consumer("work");
        }
        if (with_stage) {
            stage = std::make_unique<HookedStream>(config, "/" + name, bc);
            read_from->register_consumer("reader");
        }
        if (wire) {
            send = std::make_unique<GnssRecStreamSend>(config, "/" + name + "_send", bc);
            recv = std::make_unique<bufferRecv>(config, "/" + name + "_recv", bc);
        }
    }

    std::vector<kotekan::Stage*> stages() const {
        std::vector<kotekan::Stage*> s;
        for (kotekan::Stage* p : {(kotekan::Stage*)recv.get(), (kotekan::Stage*)send.get()})
            if (p)
                s.push_back(p);
        return s;
    }
    void start() {
        for (kotekan::Stage* s : stages())
            s->start();
        if (stage) {
            stage->start();
            threads.emplace_back(&Pipeline::read_loop, this);
        }
        threads.emplace_back(&Pipeline::work_loop, this);
        threads.emplace_back(&Pipeline::fill_loop, this);
    }
    void wait_frames(int n) {
        const auto t0 = Clock::now();
        while (frames < n && ms_since(t0) < 60e3)
            sleep_ms(1);
        BOOST_REQUIRE_GE(frames.load(), n);
    }
    void stop() {
        end = true;
        if (stage)
            stage->stop();
        for (kotekan::Stage* s : stages())
            s->stop();
        for (Buffer* b : {tiles.get(), ctl.get(), out.get(), received.get()})
            b->send_shutdown_signal();
        for (std::thread& t : threads)
            t.join();
        threads.clear();
        if (stage)
            stage->join();
        for (kotekan::Stage* s : stages())
            s->join();
        for (const std::string& e : errors)
            BOOST_ERROR(e);
    }
    ~Pipeline() {
        if (!threads.empty())
            stop();
        kotekan::configUpdater::instance().reset();
    }

    int64_t hop0(uint64_t frame_no) const {
        return 1000000 + (int64_t)frame_no * N_REC * HOPS;
    }
    void write(uint64_t frame_no, uint8_t* c, int32_t* t) const {
        half.write_ctl(c, hop0(frame_no), mixed, (uint32_t)frame_no);
        half.write_tiles(t, 300, (uint32_t)frame_no);
    }

    void fill_loop() {
        std::vector<uint8_t> c(half.ctl_bytes);
        std::vector<int32_t> t(half.n_tile_values);
        const auto take = [&](int n) {
            const auto t0 = Clock::now();
            const bool ok = tiles->wait_for_empty_frame("gpu", n % DEPTH)
                            && ctl->wait_for_empty_frame("gpu", n % DEPTH);
            longest_wait = std::max(longest_wait, ms_since(t0));
            return ok;
        };
        for (int n = 0; n < AHEAD; ++n)
            take(n);
        auto due = Clock::now();
        for (int n = 0; !end; ++n) {
            if (!take(n + AHEAD))
                return;
            write((uint64_t)n, c.data(), t.data());
            due += std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double, std::milli>(period_ms));
            std::this_thread::sleep_until(due);
            const int id = n % DEPTH;
            std::memcpy(ctl->frames[(size_t)id], c.data(), c.size());
            std::memcpy(tiles->frames[(size_t)id], t.data(), t.size() * 4);
            tiles->allocate_new_metadata_object(id);
            const auto m = get_chord_metadata(tiles.get(), id);
            m->set_fpga_seq_num(hop0((uint64_t)n));
            m->set_coarse_freq(half.coarse_freq);
            if (spoil)
                spoil(n, *tiles, ctl->frames[(size_t)id]);
            ++frames;
            tiles->mark_frame_full("gpu", id);
            ctl->mark_frame_full("gpu", id);
        }
    }
    void work_loop() {
        for (int id = 0; !end; id = (id + 1) % DEPTH) {
            if (!ctl->wait_for_full_frame("work", id) || !tiles->wait_for_full_frame("work", id))
                return;
            sleep_ms(std::min(WORK_MS, period_ms / 4));
            while (!work && !end)
                sleep_ms(1);
            ctl->mark_frame_empty("work", id);
            tiles->mark_frame_empty("work", id);
        }
    }
    /// Reads the stage's frames and compares each with the numbers it was made from.
    void read_loop() {
        std::vector<uint8_t> c(half.ctl_bytes);
        std::vector<int32_t> t(half.n_tile_values);
        Buffer* buf = read_from;
        for (int id = 0; !end; id = (id + 1) % buf->num_frames) {
            const uint8_t* f = buf->wait_for_full_frame("reader", id);
            while (f && !read && !end)
                sleep_ms(1);
            if (!f)
                return;
            std::string err;
            StreamHeader h{};
            uint64_t sent = 0;
            if (const char* why = check_frame(f, buf->frame_size))
                err = why;
            else {
                std::memcpy(&h, f, sizeof(h));
                for (uint32_t i = 0; i < h.n_chain; ++i)
                    sent |= (uint64_t)(chains(f)[i].sent != 0) << i;
                write(h.frame_no, c.data(), t.data());
                const auto* m = get_gnss_chan_metadata(buf, id);
                if (h.seq0 != hop0(h.frame_no) * FFT_LEN || h.n_row == 0 || h.half != 1
                    || h.sample_rate != SAMPLE_RATE || !m || m->sample_seq != h.seq0)
                    err = "header or metadata";
                if (h.n_packed + h.n_off + h.n_late + h.n_full + h.n_mismatch + h.n_error
                    != h.frame_no)
                    err = "the counters do not add up to the frame number";
                size_t differ = 0;
                for (uint32_t i = 0; i < h.n_row; ++i) {
                    const StreamRow& row = rows(f)[i];
                    for (uint32_t k = row.first_cell; k < row.first_cell + row.n_cell; ++k)
                        for (int e = 0; e < N_ELEM && !cells(f)[k].shift; ++e)
                            for (int q : {0, 1})
                                differ += values(f, k)[2 * e + q]
                                          != half.prompt(t.data(), row.chain, row.slot, row.rec,
                                                         cells(f)[k].chan, e)[q];
                }
                if (differ)
                    err = std::to_string(differ) + " values differ";
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (!err.empty())
                    errors.push_back("frame " + std::to_string(h.frame_no) + ": " + err);
                got.push_back(h);
                sent_last = sent;
            }
            buf->mark_frame_empty("reader", id);
        }
    }
    size_t n_got() {
        std::lock_guard<std::mutex> lk(mtx);
        return got.size();
    }
    StreamHeader last() {
        std::lock_guard<std::mutex> lk(mtx);
        BOOST_REQUIRE(!got.empty());
        return got.back();
    }
    uint64_t last_sent() {
        std::lock_guard<std::mutex> lk(mtx);
        return sent_last;
    }
};

json switch_body(bool enabled, const std::vector<std::string>& leave_out = {}) {
    return {{"enabled", enabled}, {"leave_out", leave_out}};
}

} // namespace

// The packer stops for 0.1, 0.3 and 2 s, before a frame is packed, and the filling thread never
// waits longer than it does without the stage. Every frame that comes out is whole and right.
BOOST_AUTO_TEST_CASE(a_stopped_packer_does_not_hold_the_input) {
    double without = 0;
    {
        Pipeline p(41.94, false);
        p.start();
        p.wait_frames(20);
        p.stop();
        without = p.longest_wait;
    }
    for (const double stop_ms : {0.0, 100.0, 300.0, 2000.0}) {
        Pipeline p(41.94, true);
        p.stage->hook = [&](uint64_t n) {
            if (n == 5)
                sleep_ms(stop_ms);
        };
        p.start();
        const int n = 20 + (int)(stop_ms / p.period_ms);
        p.wait_frames(n);
        sleep_ms(30);
        const StreamHeader h = p.last();
        p.stop();
        BOOST_TEST_MESSAGE("packer stopped for "
                           << stop_ms << " ms: longest wait of the filling thread "
                           << p.longest_wait << " ms (" << without << " without the stage), "
                           << h.n_late << " frames late of " << h.frame_no);
        BOOST_CHECK_LT(p.longest_wait, without + 10);
        BOOST_CHECK_GE(h.frame_no, (uint64_t)n - 3);
        BOOST_CHECK_EQUAL(h.n_full + h.n_mismatch + h.n_error + h.n_off, 0);
        if (stop_ms == 0)
            BOOST_CHECK_LE(h.n_late, 1);
        else
            BOOST_CHECK_LE(h.n_late, 2 + (uint64_t)(stop_ms / p.period_ms));
    }
    // The control: a stage that waits for its packer does hold the filling thread.
    Pipeline p(41.94, true, true, 5000);
    p.stage->hook = [](uint64_t n) {
        if (n == 5)
            sleep_ms(600);
    };
    p.start();
    p.wait_frames(25);
    p.stop();
    BOOST_TEST_MESSAGE("the control: " << p.longest_wait << " ms");
    BOOST_CHECK_GT(p.longest_wait, 200);
}

// Both input frames stay full while they are packed, long after the other consumer is done with
// them.
BOOST_AUTO_TEST_CASE(the_input_is_held_while_it_is_packed) {
    Pipeline p(80, true);
    std::atomic<int> held{0}, gone{0};
    p.stage->hook = [&](uint64_t n) {
        const int id = (int)(n % Pipeline::DEPTH);
        sleep_ms(2 * Pipeline::WORK_MS);
        ++(p.tiles->is_frame_empty(id) || p.ctl->is_frame_empty(id) ? gone : held);
    };
    p.start();
    p.wait_frames(12);
    p.stop();
    BOOST_CHECK_EQUAL(gone, 0);
    BOOST_CHECK_GE(held, 8);
}

// The header's totals of rows left out and of cells shifted run on from frame to frame.
BOOST_AUTO_TEST_CASE(cut_and_shifted_totals_run_on) {
    Pipeline p(10, true, true, 40, false, 0.3);
    p.spoil = [&](int n, Buffer& tiles, uint8_t*) {
        // The first chain's first slot runs in every record, and its rows are the first packed.
        if (n == 5 || n == 8)
            *p.half.prompt((int32_t*)tiles.frames[(size_t)(n % Pipeline::DEPTH)], 0, 0, 0, 0, 3) =
                100000;
    };
    p.start();
    p.wait_frames(20);
    sleep_ms(20);
    const StreamHeader h = p.last();
    p.stop();
    BOOST_REQUIRE_EQUAL(h.n_packed, h.frame_no); // none of these is late
    const uint64_t cut = p.got.front().n_row_cut;
    BOOST_CHECK_GT(cut, 0);
    BOOST_CHECK_EQUAL(h.n_row_cut, (h.n_packed + 1) * cut);
    BOOST_CHECK_EQUAL(h.n_cell_shifted, 2);
}

// Packing that throws costs its frame only. Ten in a row turn the stream off, and a POST turns it
// on again.
BOOST_AUTO_TEST_CASE(packing_that_throws) {
    Pipeline p(10, true);
    // By call, not by frame: on a busy host some frames are late and never get here, and the error
    // of one that is too slow is not counted.
    int call = 0;
    p.stage->hook = [&](uint64_t) {
        const int n = call++;
        if (n == 3)
            throw std::runtime_error("made to fail");
        if (n >= 10 && n < 20)
            throw 5;
    };
    p.start();
    for (int k = 0; k < 40 && p.stage->calls < 20; ++k)
        p.wait_frames(p.frames + 10);
    p.wait_frames(p.frames + 20);
    BOOST_CHECK_EQUAL(p.stage->calls, 20);
    const StreamHeader first = p.last();
    BOOST_CHECK_LE(first.n_error, 1);
    BOOST_CHECK_GE(first.n_error + first.n_late, 1);
    const size_t before = p.n_got();
    BOOST_CHECK_EQUAL(post_switch(switch_body(true)), 200);
    for (int k = 0; k < 40 && p.n_got() <= before + 5; ++k)
        p.wait_frames(p.frames + 10);
    BOOST_CHECK_GT(p.n_got(), before + 5);
    const StreamHeader h = p.last();
    BOOST_CHECK_LE(h.n_error, 11);
    BOOST_CHECK_GE(h.n_error + h.n_late, 11);
    BOOST_CHECK_GE(h.n_off, 18);
    p.stop();
    BOOST_CHECK_LT(p.longest_wait, 10);
}

// A frame that is not what the config says is counted and released; the next ones go on.
BOOST_AUTO_TEST_CASE(a_mismatch_is_counted) {
    Pipeline p(10, true);
    p.spoil = [&](int n, Buffer& tiles, uint8_t* ctl) {
        const auto m = get_chord_metadata(&tiles, n % Pipeline::DEPTH);
        if (n == 5)
            ((gnss_gpu::FrameHdr*)(ctl + p.half.ctl_offset[1]))->_pad1 += 1;
        else if (n == 6)
            m->set_fpga_seq_num(p.hop0(6) + 1);
        else if (n == 7)
            m->set_coarse_freq({1, 2, 3});
        else if (n == 8)
            tiles.set_metadata(8 % Pipeline::DEPTH, nullptr);
    };
    p.start();
    p.wait_frames(20);
    sleep_ms(20);
    const StreamHeader h = p.last();
    p.stop();
    BOOST_CHECK_EQUAL(h.n_mismatch, 4);
    BOOST_CHECK_GE(h.n_packed, 12);
    BOOST_CHECK_LT(p.longest_wait, 10);
}

// While more than two input frames are full, whoever holds them, no frame is packed.
BOOST_AUTO_TEST_CASE(a_late_input_is_released_unread) {
    Pipeline p(20, true);
    std::atomic<int> most{0};
    p.stage->hook = [&](uint64_t) { most = std::max(most.load(), p.tiles->get_num_full_frames()); };
    p.start();
    p.wait_frames(10);
    p.work = false;
    p.wait_frames(14); // the other consumer holds four
    p.work = true;
    p.wait_frames(30);
    const StreamHeader h = p.last();
    p.stop();
    BOOST_CHECK_LE(most, GnssRecStream::MAX_FULL);
    BOOST_CHECK_GE(h.n_late, 1);
    BOOST_CHECK_LE(h.n_late, 6);
    BOOST_CHECK_LT(p.longest_wait, 10);
}

// Without an empty output frame the stage drops and goes on.
BOOST_AUTO_TEST_CASE(a_reader_that_stops) {
    Pipeline p(10, true);
    p.start();
    p.wait_frames(5);
    p.read = false;
    p.wait_frames(45);
    p.read = true;
    p.wait_frames(60);
    const StreamHeader h = p.last();
    p.stop();
    BOOST_CHECK_GE(h.n_full, 25);
    BOOST_CHECK_LE(h.n_full, 40);
    BOOST_CHECK_LT(p.longest_wait, 10);
}

// The frames through a connection as on the node and the receiving host. The sender may try to
// connect before the receiver listens; it then drops frames for its reconnect_time, 1 s here. From
// the first frame that arrives on, every frame given to the sender arrives.
BOOST_AUTO_TEST_CASE(over_a_connection) {
    Pipeline p(20, true, true, 40, true);
    p.start();
    const auto t0 = Clock::now();
    while (p.n_got() == 0 && ms_since(t0) < 20e3)
        sleep_ms(1);
    BOOST_REQUIRE_GT(p.n_got(), 0);
    p.wait_frames(p.frames + 40);
    sleep_ms(50);
    p.stop();
    const StreamHeader &a = p.got.front(), &b = p.got.back();
    BOOST_CHECK_GT(p.got.size(), 30);
    BOOST_CHECK_EQUAL(p.got.size(), b.n_packed - a.n_packed + 1);
    BOOST_CHECK_LT(b.bytes, p.out->frame_size);
    BOOST_CHECK_LT(p.longest_wait, 10);
}

// The sender sends each frame at its own length and distrusts its server: after a connection that
// ended at once it waits for reconnect_time.
BOOST_AUTO_TEST_CASE(the_sender) {
    const Half half(small_chains());
    const Frame f = make_frame(half, 0, mixed, 12);
    Packer packer = make_packer(half);
    kotekan::Config config;
    const int listener = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(addr);
    const timeval timeout = {10, 0};
    BOOST_REQUIRE(bind(listener, (sockaddr*)&addr, sizeof(addr)) == 0 && listen(listener, 1) == 0
                  && getsockname(listener, (sockaddr*)&addr, &len) == 0
                  && setsockopt(listener, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0);
    config.update_config({{"log_level", "warn"},
                          {"cpu_affinity", {0}},
                          {"the_sender",
                           {{"buf", "out"},
                            {"server_ip", "127.0.0.1"},
                            {"server_port", ntohs(addr.sin_port)},
                            {"reconnect_time", 2},
                            {"drop_frames", false},
                            {"use_config_tracker", false}}}});
    Buffer buf(4, packer.max_frame_bytes(),
               metadataPool::create(8, sizeof(GnssChanMetadata), "gnss_pool", "GnssChanMetadata"),
               "out", "standard", 0, false, false, std::vector<int>{}, true);
    buf.register_producer("test");
    kotekan::bufferContainer bc;
    bc.add_buffer("out", &buf);
    GnssRecStreamSend send(config, "/the_sender", bc);
    // Also when a BOOST_REQUIRE throws: the stage's destructor hangs while its threads run.
    struct Stop {
        GnssRecStreamSend& send;
        Buffer& buf;
        ~Stop() {
            send.stop();
            buf.send_shutdown_signal();
            send.join();
        }
    } stop{send, buf};
    send.start();
    const int conn = accept(listener, nullptr, nullptr);
    const auto t0 = Clock::now();
    StreamHeader h{};
    for (int id = 0; id < 2; ++id) {
        packer.pack(f.ctl.data(), f.tiles.data(), 0, ALL_ON, h,
                    buf.wait_for_empty_frame("test", id), buf.frame_size);
        buf.allocate_new_metadata_object(id);
        buf.mark_frame_full("test", id);
    }
    BOOST_CHECK_LT(h.bytes, buf.frame_size);
    for (int id = 0; id < 2; ++id) {
        bufferFrameHeaderNoConfigTracker wire{};
        BOOST_CHECK_EQUAL(recv(conn, &wire, sizeof(wire), MSG_WAITALL), sizeof(wire));
        BOOST_REQUIRE_EQUAL(wire.frame_size, h.bytes);
        std::vector<uint8_t> data(wire.metadata_size + wire.frame_size);
        BOOST_CHECK_EQUAL(recv(conn, data.data(), data.size(), MSG_WAITALL), data.size());
        BOOST_CHECK(check_frame(data.data() + wire.metadata_size, wire.frame_size) == nullptr);
    }
    close(conn);
    buf.wait_for_empty_frame("test", 2);
    buf.allocate_new_metadata_object(2);
    buf.mark_frame_full("test", 2);
    const int again = accept(listener, nullptr, nullptr);
    BOOST_CHECK_GE(again, 0);
    BOOST_CHECK_GT(ms_since(t0), 1500);
    close(again);
    close(listener);
}

// Off, the stage releases its input and does nothing else: no packing, no output frame. It goes on
// and off while running; a bad POST changes nothing.
BOOST_AUTO_TEST_CASE(the_switch) {
    Pipeline p(10, true, false);
    p.start();
    p.wait_frames(20);
    BOOST_CHECK_EQUAL(p.stage->calls, 0);
    BOOST_CHECK_EQUAL(p.out->get_frames_arrived(), 0);
    BOOST_CHECK_EQUAL(p.n_got(), 0);

    BOOST_CHECK_EQUAL(post_switch(switch_body(true, {"ccc"})), 200);
    p.wait_frames(p.frames + 10);
    BOOST_CHECK_GT(p.n_got(), 5);
    BOOST_CHECK_GE(p.last().n_off, 20);
    BOOST_CHECK_EQUAL(p.last_sent(), 0b1011); // all but ccc

    for (const json& bad :
         {switch_body(false, {"nope"}), json{{"enabled", 0}, {"leave_out", json::array()}},
          json{{"enabled", false}}, json{{"enabled", false}, {"leave_out", {1, 2}}}})
        BOOST_CHECK_EQUAL(post_switch(bad), 400);
    size_t n = p.n_got();
    p.wait_frames(p.frames + 10);
    BOOST_CHECK_GT(p.n_got(), n + 5);

    BOOST_CHECK_EQUAL(post_switch(switch_body(false)), 200);
    p.wait_frames(p.frames + 3);
    const int calls = p.stage->calls;
    const uint64_t sent = p.out->get_frames_arrived();
    p.wait_frames(p.frames + 10);
    BOOST_CHECK_EQUAL(p.stage->calls, calls);
    BOOST_CHECK_EQUAL(p.out->get_frames_arrived(), sent);
    p.stop();
    BOOST_CHECK_LT(p.longest_wait, 10);
}

// The stage ends while its packer is stopped.
BOOST_AUTO_TEST_CASE(a_stop_while_packing) {
    Pipeline p(10, true);
    p.stage->hook = [](uint64_t n) {
        if (n == 5)
            sleep_ms(500);
    };
    p.start();
    p.wait_frames(8);
    const auto t0 = Clock::now();
    p.stop();
    BOOST_CHECK_LT(ms_since(t0), 1000);
}
