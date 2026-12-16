// Boost tests for the DTV relay: the packet and the pilot's decision, the receiver's release
// rules on a simulated clock, then the stages

#define BOOST_TEST_MODULE "test_dtv_relay"

#include "CHIMETelescope.hpp"
#include "Config.hpp"
#include "DtvRelayReceiver.hpp"
#include "DtvRelaySender.hpp"
#include "N2FrameDesc.hpp"
#include "N2FrameView.hpp"
#include "N2Metadata.hpp"
#include "N2Util.hpp"
#include "NDArray.hpp"
#include "StageFactory.hpp"
#include "Telescope.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "chordMetadata.hpp"
#include "configUpdater.hpp"
#include "dtv_relay_python_fixtures.hpp"
#include "kotekanLoggingFixture.hpp"
#include "prometheusMetrics.hpp"
#include "restClient.hpp"
#include "restServer.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <boost/test/included/unit_test.hpp>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <poll.h>
#include <random>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

using namespace dtv_relay;

namespace {

const int64_t FRAME0_NS = 1'700'000'000'000'000'000;
const uint64_t HASH = 0x123456789ABCDEF0;
const int64_t N_F = 8192;
const double T = FRAME_SECONDS;
const uint8_t K = KEEP, F = FLAG, D = NO_DECISION, N = NONE, X = REJECT_BIT;

nlohmann::json profile(int c, int rid, const std::string& status = "calibrated",
                       const nlohmann::json& extra = nlohmann::json::object()) {
    nlohmann::json cal = {{"status", status},
                          {"decision_version", "fine_decision_v3"},
                          {"cfar_multiplier_q16", 70000}};
    cal.update(extra);
    return {{"physical_channel", c}, {"receiver_channel_id", rid}, {"fine_calibration", cal}};
}

/// Pilots of 18, 24 and 29, and the control 37.
nlohmann::json bundle() {
    nlohmann::json profiles = nlohmann::json::array();
    for (const auto& [c, rid, word] : std::vector<std::tuple<int, int, uint64_t>>{
             {18, 2531, 3 << 16}, {24, 2715, 3 << 16}, {29, 2869, 2 << 16}})
        profiles.push_back(profile(c, rid, "calibrated", {{"power_limit_multiplier_q16", word}}));
    profiles.push_back(profile(37, 3115, "control"));
    return {{"profiles", profiles}};
}

const Roles ROLES = bundle_roles(bundle(), {});

/// Parameters with the Pathfinder's C = 24, so that only the rule under test masks.
Params deep(double timeout = 2.0, int k = 3) {
    Params p;
    p.c = 24;
    p.timeout = timeout;
    p.k = k;
    return p;
}

/// A receiver holding one bin of channel 29 (and optionally 18), with its releases recorded.
/// write() frees a slot as the stage does: the oldest frame leaves once C - spare - 1 frames
/// wait.
struct Rx {
    std::vector<Receiver::Release> out;
    std::vector<Receiver::Alarm> alarms;
    std::unique_ptr<Receiver> r;

    explicit Rx(std::vector<int> channels = {29}, Params params = deep()) {
        const std::map<int, int> bins = {{29, 2870}, {18, 2532}, {24, 2716}};
        std::vector<int> freq;
        for (const int c : channels)
            freq.push_back(bins.at(c));
        r = std::make_unique<Receiver>(PATHFINDER, FRAME0_NS, freq, ROLES, HASH, std::set<int>{},
                                       params);
    }
    void drain() {
        for (auto& rel : r->take_released())
            out.push_back(rel);
        for (auto& a : r->take_alarms())
            alarms.push_back(a);
    }
    void write(int64_t i, double t = -1) {
        t = t < 0 ? i * T : t;
        r->write(i * N_F, t);
        while (r->queue_size() > 0
               && r->queue_size() >= size_t(r->params().c - r->params().spare - 1)) {
            drain(); // as the stage publishes released frames before it frees a slot
            r->queue_end(t);
        }
        drain();
    }
    bool packet(int64_t i, uint8_t this_frame, uint8_t prev = N, double t = -1, int c = 29,
                int64_t epoch = FRAME0_NS, uint64_t hash = HASH) {
        const auto raw = encode({PATHFINDER, c, epoch, uint64_t(i * N_F), hash, this_frame, prev});
        const bool ok = r->packet(raw.data(), raw.size(), t < 0 ? (i + 0.1) * T : t).empty();
        drain();
        return ok;
    }
    void poll(double t) {
        r->poll(t);
        drain();
    }
    std::map<int64_t, int> codes(int c = 29) const {
        std::map<int64_t, int> result;
        for (const auto& rel : out)
            result[rel.f] = rel.codes.at(c);
        return result;
    }
};

Params params(double timeout, int k) {
    return deep(timeout, k);
}

/// The CHIME queue, C = 4.
Params chime(double timeout, int k) {
    Params p;
    p.timeout = timeout;
    p.k = k;
    return p;
}

using Codes = std::map<int64_t, int>;

} // namespace

BOOST_AUTO_TEST_CASE(packet_is_32_bytes_and_round_trips) {
    Packet p{PATHFINDER, 29, FRAME0_NS, uint64_t(1000 * N_F), HASH, K, F};
    const auto raw = encode(p);
    BOOST_CHECK_EQUAL(raw.size(), 32u);
    BOOST_CHECK(*decode(raw.data(), raw.size()) == p);
    for (const uint8_t a : {N, D, F, K})
        for (const uint8_t b : {N, D, F, K}) {
            Packet q = p;
            q.this_frame = a;
            q.prev_frame = b;
            const auto rq = encode(q);
            BOOST_CHECK(*decode(rq.data(), rq.size()) == q);
        }
}

BOOST_AUTO_TEST_CASE(format_check) {
    const auto good = encode({PATHFINDER, 29, FRAME0_NS, uint64_t(1000 * N_F), HASH, K, F});
    // magic, version, instrument, bits 4-7, reserved, channel 9, 13 and 38
    for (const auto& [offset, value] : std::vector<std::pair<int, int>>{
             {0, 0}, {2, 4}, {3, 9}, {5, 0x10}, {6, 1}, {4, 9}, {4, 13}, {4, 38}}) {
        auto raw = good;
        raw[offset] = value;
        BOOST_CHECK(!decode(raw.data(), raw.size()));
        BOOST_CHECK(!decode(raw.data(), 31));
    }
    BOOST_CHECK(!decode(good.data(), 31));
}

BOOST_AUTO_TEST_CASE(off_grid_frame_fails_the_format_check) {
    auto raw = encode({PATHFINDER, 29, FRAME0_NS, uint64_t(1000 * N_F + 1), HASH, K});
    BOOST_CHECK(!decode(raw.data(), raw.size()));
    raw = encode({CHIME_UPGRADE, 29, FRAME0_NS, uint64_t(1001 * N_F), HASH, K}); // N_f 16384
    BOOST_CHECK(!decode(raw.data(), raw.size()));
}

BOOST_AUTO_TEST_CASE(pilot_decides_its_pair_at_the_fixed_word) {
    const uint64_t u = 3 << 16;
    BOOST_CHECK_EQUAL(decide(3, 1, u), K);
    BOOST_CHECK_EQUAL(decide(4, 1, u), F);
    BOOST_CHECK_EQUAL(decide(UNTESTED_N_PEAK, UNTESTED_D_RHO, u), D); // the detector did not test
    BOOST_CHECK_EQUAL(decide(5, 0, u), D);                            // d_rho = 0 has no decision
}

BOOST_AUTO_TEST_CASE(keep_is_pilotproxy_v3_keep) {
    const uint64_t top = UINT64_MAX;
    BOOST_CHECK_EQUAL(keep(3, 1, 3 << 16), 1);
    BOOST_CHECK_EQUAL(keep(3 * (1 << 16) + 1, 1 << 16, 3 << 16), 0);
    BOOST_CHECK_EQUAL(keep(top, top, 1 << 16), 1);
    BOOST_CHECK_EQUAL(keep(top, top - 1, 1 << 16), 0);
    BOOST_CHECK_EQUAL(keep(top, 1, top), 0);
    BOOST_CHECK_EQUAL(keep(0, 1, 1), 1);
    BOOST_CHECK_EQUAL(keep(5, 0, top), -1);
}

BOOST_AUTO_TEST_CASE(packets_match_the_python_packer) {
    for (const auto& c : python_fixtures::packets) {
        const Packet p{c.instrument, c.channel, c.epoch, c.s, c.hash, c.this_frame, c.prev_frame};
        BOOST_CHECK(encode(p) == c.raw);
        const auto q = decode(c.raw.data(), c.raw.size());
        BOOST_REQUIRE(q);
        BOOST_CHECK(*q == p);
    }
}

BOOST_AUTO_TEST_CASE(decisions_match_the_python_reference) {
    for (const auto& c : python_fixtures::decisions) {
        BOOST_CHECK_EQUAL(keep(c.n_peak, c.d_rho, c.word), c.keep);
        BOOST_CHECK_EQUAL(decide(c.n_peak, c.d_rho, c.word), c.decision);
    }
}

BOOST_AUTO_TEST_CASE(keep_bit_keeps_and_the_other_decisions_mask_at_once) {
    Rx rx;
    int i = 0;
    for (const uint8_t d : {K, F, D}) {
        rx.write(i);
        rx.packet(i, d);
        ++i;
    }
    BOOST_CHECK(rx.codes() == (Codes{{0, KEPT}, {1, DTV | X}, {2, UNDECIDED | X}}));
    for (int j = 0; j < 3; ++j) // released when the bit arrives
        BOOST_CHECK_CLOSE(rx.out[j].t_release, (j + 0.1) * T, 1e-9);
}

BOOST_AUTO_TEST_CASE(one_lost_packet_costs_nothing) {
    Rx rx({29}, params(10, 10));
    for (int i = 0; i < 4; ++i) {
        rx.write(i);
        if (i != 1)
            rx.packet(i, K, K);
    }
    BOOST_CHECK(rx.codes() == (Codes{{0, KEPT}, {1, KEPT}, {2, KEPT}, {3, KEPT}}));
}

BOOST_AUTO_TEST_CASE(two_lost_packets_mask_one_frame_by_the_gap_rule) {
    Rx rx({29}, params(10, 10));
    for (int i = 0; i < 5; ++i) {
        rx.write(i);
        if (i != 1 && i != 2)
            rx.packet(i, K, K);
    }
    // packet 3 carries frames 3 and 2; frame 1 cannot be carried any more
    BOOST_CHECK(rx.codes() == (Codes{{0, KEPT}, {1, GAP | X}, {2, KEPT}, {3, KEPT}, {4, KEPT}}));
    BOOST_CHECK_CLOSE(rx.out[1].t_release, 3.1 * T, 1e-9);
}

BOOST_AUTO_TEST_CASE(a_frame_written_after_its_packets_passed_is_masked_at_its_write) {
    Rx rx({29}, params(10, 10));
    rx.write(0);
    rx.write(1);
    rx.packet(3, K, K, 1.5 * T); // the pilot runs ahead of this node by up to F = 2 frames
    rx.write(2, 2 * T);
    rx.write(3, 3 * T);
    BOOST_CHECK(rx.codes() == (Codes{{0, GAP | X}, {1, GAP | X}, {2, KEPT}, {3, KEPT}}));
}

BOOST_AUTO_TEST_CASE(reordered_packets_lose_nothing) {
    Rx rx({29}, params(10, 10));
    rx.write(0);
    rx.packet(0, K, N);
    for (int i = 1; i < 9; i += 2) { // packets i and i + 1 swapped
        rx.write(i);
        rx.write(i + 1);
        rx.packet(i + 1, K, K, (i + 1.1) * T);
        rx.packet(i, K, K, (i + 1.2) * T);
    }
    Codes want;
    for (int i = 0; i < 9; ++i)
        want[i] = KEPT;
    BOOST_CHECK(rx.codes() == want);
}

BOOST_AUTO_TEST_CASE(no_previous_decision_masks_the_frame_before) {
    // a pilot's first packet after a start carries no decision of the frame before
    Rx rx({29}, params(10, 10));
    rx.write(0);
    rx.write(1);
    rx.packet(1, K, N);
    BOOST_CHECK(rx.codes() == (Codes{{0, GAP | X}, {1, KEPT}}));
}

BOOST_AUTO_TEST_CASE(per_frame_timeout_masks_an_undecided_frame) {
    Rx rx({29}, params(2, 10));
    rx.write(0);
    rx.poll(1.99 * T);
    BOOST_CHECK(rx.out.empty());
    rx.poll(2.0 * T);
    BOOST_CHECK(rx.codes() == (Codes{{0, TIMEOUT | X}}));
}

BOOST_AUTO_TEST_CASE(once_masked_a_frame_stays_masked) {
    Rx rx({29}, params(2, 10));
    rx.write(0);
    rx.poll(2 * T);
    rx.write(1, 2.5 * T);
    rx.packet(1, K, K, 2.6 * T); // frame 0's keep bit, late
    BOOST_CHECK(rx.codes() == (Codes{{0, TIMEOUT | X}, {1, KEPT}}));
    BOOST_CHECK_EQUAL(rx.r->late(), 1u);
    rx.write(2, 3 * T);
    rx.packet(2, K, K, 3.1 * T); // a routine repeat of frame 1's decision is not late
    BOOST_CHECK_EQUAL(rx.r->late(), 1u);
}

BOOST_AUTO_TEST_CASE(end_of_queue_backstop_frees_a_slot_for_the_correlator) {
    // with C = 4, one slot kept for the next write and one for the frame N2Accumulate holds, a
    // frame waits one write
    Rx rx({29}, chime(0, 100));
    for (int i = 0; i < 6; ++i) {
        rx.write(i);
        BOOST_CHECK_LE(rx.r->queue_size(), 1u);
    }
    Codes want;
    for (int i = 0; i < 5; ++i)
        want[i] = QUEUE_END | X;
    BOOST_CHECK(rx.codes() == want);
    for (int j = 0; j < 5; ++j)
        BOOST_CHECK_CLOSE(rx.out[j].t_release, (j + 1) * T, 1e-9);
}

BOOST_AUTO_TEST_CASE(end_of_queue_in_link_down_counts_as_link_down) {
    Rx rx({29}, chime(0, 3));
    for (int i = 0; i < 5; ++i)
        rx.write(i);
    // link-down from the third silent write, at which frame 1 leaves
    BOOST_CHECK(
        rx.codes()
        == (Codes{{0, QUEUE_END | X}, {1, LINK_DOWN | X}, {2, LINK_DOWN | X}, {3, LINK_DOWN | X}}));
}

BOOST_AUTO_TEST_CASE(frames_leave_in_order) {
    Rx rx({29}, params(10, 10));
    rx.write(0);
    rx.write(1);
    rx.packet(1, K, N, 1.2 * T); // decides 1 and masks 0 by the gap rule
    BOOST_REQUIRE_EQUAL(rx.out.size(), 2u);
    BOOST_CHECK(rx.out[0].f == 0 && rx.out[1].f == 1);
    Rx rx2({29, 18}, params(10, 10));
    rx2.write(0);
    rx2.write(1);
    for (const int c : {29, 18})
        rx2.packet(1, K, c == 18 ? D : K, 1.2 * T, c);
    rx2.packet(0, K, N, 1.3 * T, 18);
    BOOST_REQUIRE_EQUAL(rx2.out.size(), 2u);
    BOOST_CHECK(rx2.out[0].f == 0 && rx2.out[1].f == 1);
}

BOOST_AUTO_TEST_CASE(link_down_waits_out_the_timeout_and_any_packet_ends_it) {
    Rx rx({29}, params(2, 3));
    for (int i = 0; i < 3; ++i)
        rx.write(i);
    // three writes without a packet: link-down, but no frame is masked before its timeout
    BOOST_CHECK(rx.r->link_down().count(29) && rx.out.empty());
    rx.poll(2.0 * T);
    BOOST_CHECK(rx.codes() == (Codes{{0, LINK_DOWN | X}}));
    rx.write(3);
    rx.packet(3, K, K); // ends link-down; frames 1 and 2 are past the gap horizon
    BOOST_CHECK(rx.r->link_down().empty());
    BOOST_CHECK(rx.codes() == (Codes{{0, LINK_DOWN | X}, {1, GAP | X}, {2, KEPT}, {3, KEPT}}));
}

BOOST_AUTO_TEST_CASE(link_down_does_not_mask_a_frame_whose_bit_arrives_in_time) {
    Rx rx({29}, params(2, 3));
    for (int i = 0; i < 4; ++i) {
        rx.write(i);
        rx.poll((i + 0.5) * T);
    }
    BOOST_CHECK(rx.r->link_down().count(29));
    rx.packet(3, K, K, 3.6 * T); // the bit for the just-written frame arrives in time
    BOOST_CHECK_EQUAL(rx.codes().at(3), KEPT);
    BOOST_CHECK_EQUAL(rx.codes().at(2), KEPT);
}

BOOST_AUTO_TEST_CASE(link_down_needs_k_consecutive_silent_frames) {
    Rx rx({29}, params(0, 3));
    for (int i = 0; i < 10; ++i) {
        rx.write(i);
        if (i % 2) // a packet every other frame, each carrying two decisions
            rx.packet(i, K, K);
    }
    for (const auto& [f, code] : rx.codes())
        BOOST_CHECK_EQUAL(code, KEPT);
    BOOST_CHECK(!rx.codes().empty());
}

BOOST_AUTO_TEST_CASE(link_down_alarm_after_one_second) {
    Rx rx({29}, params(2, 3));
    for (int i = 0; i < 40; ++i) {
        rx.write(i);
        rx.poll((i + 0.5) * T);
    }
    BOOST_REQUIRE_EQUAL(rx.alarms.size(), 1u);
    BOOST_CHECK_EQUAL(rx.alarms[0].channel, 29);
    BOOST_CHECK(1.0 <= rx.alarms[0].seconds && rx.alarms[0].seconds < 1.0 + T);
}

BOOST_AUTO_TEST_CASE(epoch_change_clears_the_queue) {
    Rx rx({29}, params(0, 10));
    rx.write(0);
    rx.write(1);
    rx.packet(1, K, N);
    rx.write(2);
    rx.r->set_epoch(FRAME0_NS + 1, 2.5 * T);
    rx.drain();
    BOOST_CHECK(rx.codes() == (Codes{{0, GAP | X}, {1, KEPT}, {2, EPOCH | X}}));
    BOOST_CHECK(!rx.packet(3, K, K)); // the old epoch, and no frame written yet
    rx.r->write(0, 3 * T);            // the new epoch restarts the frame count
    BOOST_CHECK(rx.packet(0, K, N, 3.1 * T, 29, FRAME0_NS + 1));
    BOOST_CHECK_EQUAL(rx.codes().at(0), KEPT);
    BOOST_CHECK_EQUAL(rx.r->refused().at("epoch"), 1u);
}

BOOST_AUTO_TEST_CASE(operator_switch_passes_the_frames_written_after_it) {
    Rx rx({29}, params(0, 10));
    rx.write(0);
    rx.r->set_mode(Mode::pass);
    rx.write(1); // passed through, behind frame 0, which still waits for its own decision
    BOOST_CHECK(rx.out.empty());
    rx.packet(1, K, F, 1.1 * T);
    BOOST_CHECK(rx.codes() == (Codes{{0, DTV | X}, {1, OFF}})); // OFF: no reject bit
    rx.r->set_mode(Mode::wait);
    rx.write(2);
    rx.packet(2, F, K);
    BOOST_CHECK_EQUAL(rx.codes().at(2), DTV | X);
}

BOOST_AUTO_TEST_CASE(frame_waiting_at_a_switch_off_is_masked_at_its_timeout) {
    // frame 1 waits for channel 29 when the switch goes off at frame 2
    Rx rx({29}, params(2, 10));
    rx.write(0);
    rx.packet(0, F);
    rx.write(1);
    rx.r->set_mode(Mode::pass);
    rx.write(2);
    BOOST_CHECK(rx.codes() == (Codes{{0, DTV | X}}));
    rx.poll(3 * T);
    BOOST_CHECK(rx.codes() == (Codes{{0, DTV | X}, {1, TIMEOUT | X}, {2, OFF}}));
}

BOOST_AUTO_TEST_CASE(acceptance_refuses_and_changes_nothing) {
    struct Case {
        int64_t i;
        int c;
        int64_t epoch;
        uint64_t hash;
        std::string reason;
    };
    for (const auto& k : std::vector<Case>{{0, 29, FRAME0_NS + 1, HASH, "epoch"},
                                           {0, 29, FRAME0_NS, HASH ^ 1, "hash"},
                                           {0, 24, FRAME0_NS, HASH, "channel"},
                                           {3, 29, FRAME0_NS, HASH, "ahead"},
                                           {1'000'000, 29, FRAME0_NS, HASH, "ahead"}}) {
        Rx rx({29}, params(10, 10));
        rx.write(0);
        // 3 is F + 1 frames past the newest written frame
        BOOST_CHECK(!rx.packet(k.i, K, K, -1, k.c, k.epoch, k.hash));
        BOOST_CHECK(rx.r->refused() == (std::map<std::string, uint64_t>{{k.reason, 1}}));
        BOOST_CHECK(rx.out.empty() && rx.r->early_size() == 0);
        BOOST_CHECK(rx.packet(0, K, N));
        BOOST_CHECK(rx.codes() == (Codes{{0, KEPT}}));
    }
}

BOOST_AUTO_TEST_CASE(wrong_frame_number_within_f_decides_the_frame_it_names) {
    // a packet that names a frame up to F ahead is taken as that frame's decision
    Rx rx({29}, params(10, 10));
    rx.write(0);
    rx.packet(0, K, N);
    rx.packet(2, K, K, 0.2 * T); // wrong: frames 1 and 2 are really flagged
    rx.write(1);
    rx.packet(1, F, K);
    rx.write(2);
    rx.packet(2, F, F);
    BOOST_CHECK(rx.codes() == (Codes{{0, KEPT}, {1, KEPT}, {2, KEPT}}));
    BOOST_CHECK(!rx.packet(3 + 2, K, K)); // beyond F of the newest frame: refused
}

BOOST_AUTO_TEST_CASE(packet_before_the_first_write_is_refused) {
    Rx rx;
    BOOST_CHECK(!rx.packet(0, K));
    BOOST_CHECK(rx.r->refused() == (std::map<std::string, uint64_t>{{"ahead", 1}}));
}

BOOST_AUTO_TEST_CASE(early_decision_is_used_when_the_frame_is_written) {
    // a sister whose clock lags the pilot's holds the decision until it writes the frame
    Rx rx({29}, params(10, 10));
    rx.write(0);
    rx.packet(0, K, N);
    rx.packet(1, F, K, 0.9 * T);
    rx.packet(2, K, F, 0.95 * T);
    rx.write(1);
    rx.write(2);
    BOOST_CHECK(rx.codes() == (Codes{{0, KEPT}, {1, DTV | X}, {2, KEPT}}));
    BOOST_CHECK_EQUAL(rx.r->early_size(), 0u);
}

BOOST_AUTO_TEST_CASE(frame_is_never_kept_without_its_keep_bit) {
    // a random mix of lost, late and reordered packets never keeps a frame whose keep bit
    // did not arrive before its release
    std::mt19937 rng(7);
    auto pick = [&rng](const std::vector<double>& v) { return v[rng() % v.size()]; };
    std::uniform_real_distribution<double> uniform(0, 1);
    std::exponential_distribution<double> lag(1 / (0.8 * T));
    for (int trial = 0; trial < 30; ++trial) {
        Rx rx({29}, params(pick({0, 1, 2, 3}), int(pick({2, 3, 5}))));
        std::map<int64_t, uint8_t> bits;
        std::map<int64_t, double> seen;
        std::vector<std::tuple<double, int, int64_t>> events; // time, kind, frame
        for (int64_t i = 0; i < 60; ++i) {
            bits[i] = uint8_t(pick({K, K, K, F, D}));
            events.emplace_back(i * T, 0, i);
            if (uniform(rng) > 0.3)
                events.emplace_back(i * T + lag(rng), 2, i);
            events.emplace_back(i * T + 0.5 * T, 1, i);
        }
        std::sort(events.begin(), events.end());
        for (const auto& [t, kind, i] : events) {
            if (kind == 0) {
                rx.write(i, t);
            } else if (kind == 1) {
                rx.poll(t);
            } else if (rx.packet(i, bits[i], i ? bits[i - 1] : N, t)) {
                seen.emplace(i, t);
                seen.emplace(i - 1, t);
            }
        }
        for (const auto& rel : rx.out)
            if (rel.codes.at(29) == KEPT) {
                BOOST_CHECK_EQUAL(bits[rel.f], K);
                BOOST_CHECK(seen.count(rel.f) && seen[rel.f] <= rel.t_release);
            }
    }
}

BOOST_AUTO_TEST_CASE(writer_never_blocks) {
    Rx rx({29}, chime(0, 1'000'000));
    for (int i = 0; i < 1000; ++i) {
        rx.write(i);
        BOOST_CHECK_LE(rx.r->queue_size(), 1u);
    }
    BOOST_CHECK_EQUAL(rx.r->counts().at(QUEUE_END), 999u);
}

BOOST_AUTO_TEST_CASE(decision_processed_before_the_timeout_poll_is_used) {
    // Packet 0 is lost; packet 1 carries the keep bits of frames 1 and 0, at 1.99, 2.00 and
    // 2.01 frame periods after frame 0's write, before or after the poll at the same time.
    for (const double a : {1.99, 2.00, 2.01}) {
        for (const bool poll_first : {true, false}) {
            BOOST_TEST_CONTEXT("arrival " << a << " T, poll first " << poll_first) {
                Rx rx({29}, params(2, 10));
                rx.write(0, 0);
                rx.write(1, T);
                if (poll_first)
                    rx.poll(a * T);
                rx.packet(1, K, K, a * T);
                if (!poll_first)
                    rx.poll(a * T);
                // frame 0 is due from 2 T, the timeout included
                const bool due = a >= 2.0;
                BOOST_CHECK_EQUAL(rx.codes().at(0), poll_first && due ? TIMEOUT | X : KEPT);
                BOOST_CHECK_EQUAL(rx.codes().at(1), KEPT);
                BOOST_CHECK_EQUAL(rx.r->overdue(), !poll_first && due ? 1u : 0u);
                BOOST_CHECK_EQUAL(rx.r->late(), poll_first && due ? 1u : 0u);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(queue_end_waits_for_a_released_frame_to_be_published) {
    // two frames wait and the stage needs a slot, but a packet releases frame 0 first
    Rx rx({29}, chime(0, 100));
    rx.r->write(0, 0);
    rx.r->write(N_F, T);
    const auto raw = encode({PATHFINDER, 29, FRAME0_NS, 0, HASH, K, N});
    BOOST_REQUIRE(rx.r->packet(raw.data(), raw.size(), 1.1 * T).empty());
    rx.r->queue_end(1.2 * T);
    rx.drain();
    BOOST_CHECK(rx.codes() == (Codes{{0, KEPT}}));
    BOOST_CHECK_EQUAL(rx.r->queue_size(), 1u);
    rx.r->queue_end(1.3 * T); // published: frame 1 may leave now
    rx.drain();
    BOOST_CHECK(rx.codes() == (Codes{{0, KEPT}, {1, QUEUE_END | X}}));
}

BOOST_AUTO_TEST_CASE(link_down_alarm_is_raised_before_a_late_packet_ends_it) {
    // no poll for 1.5 s of link-down, then the first packet after the outage
    Rx rx({29}, params(0, 3));
    for (int i = 0; i < 3; ++i)
        rx.write(i); // link-down from the third silent write, at 2 T
    BOOST_REQUIRE(rx.r->link_down().count(29) && rx.alarms.empty());
    rx.packet(2, K, K, 2 * T + 1.5);
    BOOST_CHECK(rx.r->link_down().empty());
    BOOST_REQUIRE_EQUAL(rx.alarms.size(), 1u);
    BOOST_CHECK_CLOSE(rx.alarms[0].seconds, 1.5, 1e-9);
}

BOOST_AUTO_TEST_CASE(arrival_and_decision_are_kept_apart) {
    // frame 1 is written while off, behind frame 0; its bit arrives but decides nothing, and
    // the same packet, carrying nothing for frame 0, masks it by the gap rule
    Rx rx({29}, params(2, 10));
    rx.write(0, 0);
    rx.r->set_mode(Mode::pass);
    rx.write(1, T);
    rx.packet(1, K, N, 1.1 * T);
    BOOST_REQUIRE(rx.codes() == (Codes{{0, GAP | X}, {1, OFF}}));
    BOOST_CHECK(rx.out[0].arrival.empty() && rx.out[0].decision.empty());
    BOOST_CHECK_EQUAL(rx.out[1].arrival.at(29), 1.1 * T);
    BOOST_CHECK(rx.out[1].decision.empty());
    // a decision is timed when it sets the code: at its packet, or at the write for an early one
    rx.r->set_mode(Mode::wait);
    rx.write(2, 2.7 * T);
    rx.packet(2, F, N, 2.8 * T);
    rx.packet(3, K, F, 2.9 * T);
    rx.write(3, 3 * T);
    BOOST_REQUIRE(rx.codes().at(2) == (DTV | X) && rx.codes().at(3) == KEPT);
    BOOST_CHECK_EQUAL(rx.out[2].decision.at(29), 2.8 * T);
    BOOST_CHECK_EQUAL(rx.out[3].arrival.at(29), 2.9 * T);
    BOOST_CHECK_EQUAL(rx.out[3].decision.at(29), 3 * T);
}

BOOST_AUTO_TEST_CASE(write_must_be_on_the_frame_grid) {
    Rx rx;
    BOOST_CHECK_THROW(rx.r->write(5 * N_F + 1, 0), std::invalid_argument);
    BOOST_CHECK_THROW(rx.r->write(uint64_t(-N_F), 0), std::invalid_argument);
    rx.write(5);
    BOOST_CHECK_EQUAL(rx.r->queue_size(), 1u);
}

BOOST_AUTO_TEST_CASE(write_must_advance) {
    Rx rx;
    rx.write(5);
    BOOST_CHECK_THROW(rx.write(5), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(counters_by_reason) {
    Rx rx({29}, params(2, 10));
    rx.write(0);
    rx.packet(0, K);
    rx.write(1);
    rx.packet(1, F, K);
    rx.write(2);
    rx.poll(4 * T);
    BOOST_CHECK(rx.r->counts() == (std::map<uint8_t, uint64_t>{{KEPT, 1}, {DTV, 1}, {TIMEOUT, 1}}));
    BOOST_CHECK_EQUAL(rx.r->by_channel().at({29, TIMEOUT}), 1u);
}

BOOST_AUTO_TEST_CASE(parameters_are_checked) {
    auto broken = [](Params p, const std::string& rule) {
        try {
            check_params(p);
        } catch (const std::invalid_argument& e) {
            return std::string(e.what()).find(rule) != std::string::npos;
        }
        return false;
    };
    Params p;
    BOOST_CHECK_NO_THROW(check_params(p));
    p.spare = 0;
    BOOST_CHECK(broken(p, "spare"));
    p.spare = 2; // C = 4 would force every frame out at its own write
    BOOST_CHECK(broken(p, "spare <= C - 3"));
    p.spare = 1;
    p.c = 3;
    BOOST_CHECK(broken(p, "spare <= C - 3"));
    p = Params();
    p.k = 1;
    BOOST_CHECK(broken(p, "K >= 2"));
    p = Params();
    p.timeout = -1;
    BOOST_CHECK(broken(p, "timeout"));
    p = Params();
    p.ahead = -1;
    BOOST_CHECK(broken(p, "F >= 0"));
}

BOOST_AUTO_TEST_CASE(straddling_bin_keeps_only_when_both_channels_keep) {
    const nlohmann::json b = {{"profiles", {profile(14, 2408), profile(15, 2439)}}};
    Receiver r(PATHFINDER, FRAME0_NS, {2437, 2440}, bundle_roles(b, {}), HASH);
    BOOST_CHECK(r.local() == (std::vector<int>{14, 15}));
    BOOST_CHECK(r.decision_frame({{14, KEPT}, {15, KEPT}}) == (std::vector<uint8_t>{KEPT, KEPT}));
    BOOST_CHECK(r.decision_frame({{14, KEPT}, {15, GAP | X}})
                == (std::vector<uint8_t>{GAP | X, GAP | X}));
    const std::set<int> p = {2439}; // channel 15's pilot, so channel 15 is masked outright
    Receiver masked(PATHFINDER, FRAME0_NS, {2437, 2440}, bundle_roles(b, p), HASH, p);
    BOOST_CHECK(masked.local() == (std::vector<int>{14}));
    BOOST_CHECK(masked.decision_frame({{14, KEPT}})
                == (std::vector<uint8_t>{MASKED | X, MASKED | X}));
}

BOOST_AUTO_TEST_CASE(permanent_bins_and_bins_outside_every_channel) {
    Receiver r(PATHFINDER, FRAME0_NS, {2048, 2532, 2533, 2870}, ROLES, HASH, {2532});
    BOOST_CHECK(r.decision_frame({{18, KEPT}, {29, DTV | X}})
                == (std::vector<uint8_t>{NOT_RELAYED, MASKED | X, KEPT, DTV | X}));
}

BOOST_AUTO_TEST_CASE(sister_freq_ids_limit_the_bins_that_wait) {
    const std::vector<int> listed = {2870, 3000};
    Receiver r(PATHFINDER, FRAME0_NS, {2532, 2870, 2871, 2048}, ROLES, HASH, {}, deep(), Mode::wait,
               T, nullptr, &listed);
    BOOST_CHECK(r.local() == (std::vector<int>{29}));
    r.write(0, 0);
    const auto raw = encode({PATHFINDER, 18, FRAME0_NS, 0, HASH, F, N});
    BOOST_CHECK_EQUAL(r.packet(raw.data(), raw.size(), 0.1 * T), "channel");
    BOOST_CHECK(r.decision_frame({{29, DTV | X}})
                == (std::vector<uint8_t>{NOT_RELAYED, DTV | X, NOT_RELAYED, NOT_RELAYED}));
}

BOOST_AUTO_TEST_CASE(control_channel_is_not_relayed) {
    Receiver r(PATHFINDER, FRAME0_NS, {3115, 3116}, ROLES, HASH);
    BOOST_CHECK(r.local().empty());
    BOOST_CHECK(bound_pilots(ROLES, {3115}).empty());
    BOOST_CHECK(r.decision_frame({}) == (std::vector<uint8_t>{NOT_RELAYED, NOT_RELAYED}));
}

BOOST_AUTO_TEST_CASE(bundle_roles_with_mask_control) {
    nlohmann::json b = {{"profiles",
                         {profile(18, 2531),
                          profile(37, 3115, "control", {{"power_limit_multiplier_q16", 76891}})}}};
    Roles r = bundle_roles(b, {});
    BOOST_CHECK(r.words == (std::map<int, uint64_t>{{18, 70000}}));
    BOOST_CHECK(r.pilots == (std::map<int, int>{{18, 2531}, {37, 3115}}));
    r = bundle_roles(b, {}, true);
    BOOST_CHECK(r.words == (std::map<int, uint64_t>{{18, 70000}, {37, 76891}}));
    BOOST_CHECK(r.pilots == (std::map<int, int>{{18, 2531}, {37, 3115}}));
    BOOST_CHECK(r.masked.empty());
    // the control's pilot in P masks it outright only under mask_control
    BOOST_CHECK(bundle_roles(b, {3115}).masked.empty());
    r = bundle_roles(b, {3115}, true);
    BOOST_CHECK(r.masked == (std::set<int>{37}));
    BOOST_CHECK(r.words == (std::map<int, uint64_t>{{18, 70000}}));
    BOOST_CHECK(r.pilots == (std::map<int, int>{{18, 2531}}));
    b["profiles"][1]["fine_calibration"]["decision_version"] = "fine_decision_v2";
    BOOST_CHECK(!bundle_roles(b, {}).words.count(37));
    BOOST_CHECK_THROW(bundle_roles(b, {}, true), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(channel_and_receiver_ids_must_be_integers) {
    for (const auto& [key, value] :
         std::vector<std::pair<std::string, nlohmann::json>>{{"physical_channel", 18.5},
                                                             {"physical_channel", "18"},
                                                             {"receiver_channel_id", 2531.5},
                                                             {"receiver_channel_id", "2531"},
                                                             {"receiver_channel_id", true}}) {
        BOOST_TEST_CONTEXT(key << " " << value.dump()) {
            nlohmann::json b = {{"profiles", {profile(18, 2531)}}};
            b["profiles"][0][key] = value;
            BOOST_CHECK_THROW(bundle_roles(b, {}), std::invalid_argument);
        }
    }
}

BOOST_AUTO_TEST_CASE(a_frequency_listed_twice_is_refused) {
    for (const std::vector<int>& freq :
         {std::vector<int>{2531, 2048, 2531}, std::vector<int>{2048, 2531, 2048}}) {
        std::string message;
        try {
            bound_pilots(ROLES, freq);
        } catch (const std::invalid_argument& e) {
            message = e.what();
        }
        BOOST_CHECK_MESSAGE(message.find(std::to_string(freq[0])) != std::string::npos,
                            "refused with \"" + message + "\"");
    }
}

BOOST_AUTO_TEST_CASE(masked_control_is_relayed_like_a_calibrated_channel) {
    const Roles roles = bundle_roles(bundle(), {}, true);
    BOOST_CHECK(bound_pilots(roles, {3115}) == (std::map<int, int>{{37, 0}}));
    Receiver r(PATHFINDER, FRAME0_NS, {3116, 3117}, roles, HASH);
    BOOST_CHECK(r.local() == (std::vector<int>{37}));
    const uint8_t decisions[] = {K, F, D};
    for (int i = 0; i < 3; ++i) {
        r.write(i * N_F, i * T);
        r.accept({PATHFINDER, 37, FRAME0_NS, uint64_t(i * N_F), HASH, decisions[i], N},
                 (i + 0.1) * T);
    }
    r.write(3 * N_F, 3 * T);
    r.poll(6 * T);
    std::vector<uint8_t> codes;
    for (const auto& rel : r.take_released())
        codes.push_back(rel.codes.at(37));
    BOOST_CHECK(codes == (std::vector<uint8_t>{KEPT, DTV | X, UNDECIDED | X, TIMEOUT | X}));
    BOOST_CHECK(r.decision_frame({{37, DTV | X}}) == (std::vector<uint8_t>{DTV | X, DTV | X}));
    const std::set<int> p = {3115};
    Receiver masked(PATHFINDER, FRAME0_NS, {3116, 3117}, bundle_roles(bundle(), p, true), HASH, p);
    BOOST_CHECK(masked.local().empty());
    BOOST_CHECK(masked.decision_frame({}) == (std::vector<uint8_t>{MASKED | X, MASKED | X}));
    Receiver unmasked(PATHFINDER, FRAME0_NS, {3116, 3117}, bundle_roles(bundle(), p), HASH, p);
    BOOST_CHECK(unmasked.decision_frame({}) == (std::vector<uint8_t>{NOT_RELAYED, NOT_RELAYED}));
}

BOOST_AUTO_TEST_CASE(detector_list_must_be_p_on_the_node_s_bins) {
    const std::vector<int> freqs = {2531, 2532, 2715};
    const std::set<int> p = {2532, 2049}; // 2049 is on another node
    const Roles roles = bundle_roles(bundle(), p);
    const std::vector<int> right = {2532};
    Receiver(PATHFINDER, FRAME0_NS, freqs, roles, HASH, p, {}, Mode::wait, T, &right);
    for (const auto& wrong : std::vector<std::vector<int>>{{}, {2532, 2049}, {2531, 2532}})
        BOOST_CHECK_THROW(
            Receiver(PATHFINDER, FRAME0_NS, freqs, roles, HASH, p, {}, Mode::wait, T, &wrong),
            std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(membership_and_groups) {
    // a Pathfinder pilot lies inside its channel; CHIME freq_id 768 is centred on 500 MHz
    BOOST_CHECK(bin_channels(PATHFINDER, 2869) == (std::vector<int>{29}));
    BOOST_CHECK(bin_channels(PATHFINDER, 2048).empty());
    BOOST_CHECK(bin_channels(CHIME_UPGRADE, 768) == (std::vector<int>{18, 19}));
    BOOST_CHECK_EQUAL(group(29), "239.77.0.29");
}

// The stages below hash the bundle at startup, which needs OpenSSL.
#ifdef WITH_SSL

// The stage, between a local gate and N2Accumulate's gate input

namespace {

/// Pathfinder bins: 2531 is channel 18's pilot, 2532 its sister, 2870 a sister of 29, and
/// 2048 is in no channel.
const std::vector<int> stage_freq = {2531, 2532, 2870, 2048};
constexpr int rows = 2;

/// Installs the bundle in its own directory, with the fixtures' weights.bin; returns the path of
/// pilot_profiles.json.
std::string write_bundle(const nlohmann::json& b, const std::string& name) {
    const std::string dir = "/tmp/test_dtv_relay_" + name + "_" + std::to_string(getpid());
    BOOST_REQUIRE_EQUAL(system(("mkdir -p " + dir).c_str()), 0);
    std::ofstream(dir + "/pilot_profiles.json") << b.dump();
    std::ofstream(dir + "/weights.bin") << python_fixtures::bundle_weights;
    return dir + "/pilot_profiles.json";
}

std::string weights_of(const std::string& path) {
    return path.substr(0, path.rfind('/')) + "/weights.bin";
}

void remove_bundle(const std::string& path) {
    std::remove(path.c_str());
    std::remove(weights_of(path).c_str());
    rmdir(path.substr(0, path.rfind('/')).c_str());
}

nlohmann::json base_config() {
    return {{"cpu_affinity", {0}},
            {"log_level", "ERROR"},
            {"num_polarizations", 2},
            {"num_dishes", 32},
            {"telescope",
             {{"name", "CHIMETelescope"},
              {"sampling_rate_MHz", 800.0},
              {"fft_length", 2048},
              {"nyquist_zone", 2},
              {"inst_lat", 50.0},
              {"inst_long", -120.0}}},
            {"gps_time", {{"frame0_nano", FRAME0_NS}}}};
}

struct StagePipeline {
    const std::vector<int> freq;
    const int nf;
    const int port;
    const std::string name;
    kotekan::Config config;
    std::shared_ptr<metadataPool> pool;
    std::vector<std::unique_ptr<Buffer>> owned;
    Buffer *in, *out, *corr, *stat;
    kotekan::bufferContainer buffers;
    std::unique_ptr<kotekan::Stage> stage;
    std::string path;
    uint64_t hash;
    int64_t epoch = 0;
    int64_t first = 1000; ///< frame number of frame 0

    explicit StagePipeline(const nlohmann::json& settings = nlohmann::json::object(),
                           bool enabled = true, std::vector<int> freq_ = stage_freq,
                           const nlohmann::json& b = bundle(),
                           const std::string& name_ = "/relay") :
        freq(freq_), nf(freq_.size()), port(20000 + getpid() % 20000), name(name_),
        pool(metadataPool::create(64, sizeof(chordMetadata), "pool", "chordMetadata")),
        path(write_bundle(b, name.substr(1))), hash(bundle_hash(path, weights_of(path))) {
        chordMetadata metadata;
        for (const auto* name : {"in", "out", "corr"})
            owned.emplace_back(std::make_unique<Buffer>(4, rows * nf, pool, name, "standard", 0,
                                                        false, false, std::vector<int>{}, true));
        in = owned[0].get();
        out = owned[1].get();
        corr = owned[2].get();
        owned.emplace_back(std::make_unique<Buffer>(4, nf * 2 * sizeof(uint64_t), pool, "stat",
                                                    "standard", 0, false, false, std::vector<int>{},
                                                    true));
        stat = owned[3].get();
        nlohmann::json cfg = base_config();
        cfg[name.substr(1)] = {{"in_dtv_gate_buf", "in"},
                               {"out_dtv_gate_buf", "out"},
                               {"corr_buf", "corr"},
                               {"stat_buf", "stat"},
                               {"relay_instrument", "pathfinder"},
                               {"pilot_profiles_path", path},
                               {"relay_bundle_hash", fmt::format("{:#x}", hash)},
                               {"relay_port", port},
                               {"relay_multicast", false},
                               {"relay_interface", "127.0.0.1"}};
        if (!enabled) {
            cfg["dtv_mask_enabled"] = {
                {"kotekan_update_endpoint", "json"}, {"enabled", false}, {"valid_at_time_ns", 0}};
            cfg[name.substr(1)]["enabled_updatable_config"] = "/dtv_mask_enabled";
        }
        cfg[name.substr(1)].update(settings);
        config.update_config(cfg);
        epoch = Telescope::instance(config).to_time_ns(0);
        BOOST_REQUIRE(dynamic_cast<const CHIMETelescope*>(&Telescope::instance()));
        if (!enabled)
            kotekan::configUpdater::instance().apply_config(config);
        const auto desc = kotekan::GenericNDArray::describe(kotekan::uint8, "dtv_gate", {rows, nf},
                                                            {"Tc", "F"}, {4096, 1});
        in->ensure_frame_desc(desc);
        for (auto& b : owned)
            buffers.add_buffer(b->buffer_name, b.get());
        in->register_producer("test");
        out->register_consumer("test");
        stat->register_producer("test");
        corr->register_producer("test");
        corr->register_consumer("n2a");
        auto makers = kotekan::StageFactoryRegistry::get_registered_stages();
        stage.reset(makers.at("DtvRelayReceiver")->create(config, name, buffers));
    }

    ~StagePipeline() {
        for (auto& b : owned)
            b->send_shutdown_signal();
        stage->stop();
        stage->join();
        kotekan::prometheus::Metrics::instance().remove_stage_metrics(name);
        remove_bundle(path);
    }

    int64_t seq(int i) const {
        return (first + i) * N_F;
    }

    /// Start the frames a minute or more from now, so that a switch posted for them is ahead.
    void start_in_the_future() {
        first =
            Telescope::instance().to_seq(N2::current_system_time_ns() + 60'000'000'000) / N_F + 1;
    }

    /// The start time of frame i.
    int64_t frame_ns(int i) const {
        return Telescope::instance().to_time_ns(seq(i));
    }

    /// Give the stage local gate frame i and its statistic, and wait for them to be taken.
    /// Without stat_rows, a bin's row keeps where its byte is 1 and flags where it is 0.
    void fill(int i, const std::vector<uint8_t>& keep,
              std::vector<std::pair<uint64_t, uint64_t>> stat_rows = {}) {
        put(i, keep, stat_rows);
        const int slot = i % 4;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!in->is_frame_empty(slot) && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        BOOST_REQUIRE(in->is_frame_empty(slot));
    }

    /// Give the stage local gate frame i and its statistic.
    void put(int i, const std::vector<uint8_t>& keep,
             std::vector<std::pair<uint64_t, uint64_t>> stat_rows = {}) {
        const int slot = i % 4;
        if (stat_rows.empty())
            for (const uint8_t k : keep) // n_peak 1 keeps and 4 flags at every word here
                stat_rows.push_back({k ? 1 : 4, 1});
        BOOST_REQUIRE(stat->wait_for_empty_frame("test", slot));
        stat->allocate_new_metadata_object(slot);
        auto stat_meta = get_chord_metadata(stat, slot);
        stat_meta->set_fpga_seq_num(seq(i));
        stat_meta->set_coarse_freq(freq);
        uint64_t* pair = reinterpret_cast<uint64_t*>(stat->frames[slot]);
        for (int f = 0; f < nf; ++f) {
            pair[2 * f] = stat_rows[f].first;
            pair[2 * f + 1] = stat_rows[f].second;
        }
        stat->mark_frame_full("test", slot);
        BOOST_REQUIRE(in->wait_for_empty_frame("test", slot));
        in->allocate_new_metadata_object(slot);
        auto meta = get_chord_metadata(in, slot);
        meta->set_from_frame_desc(in->get_frame_desc<kotekan::GenericNDArray>());
        meta->set_fpga_seq_num(seq(i));
        meta->set_time_downsampling_fpga(4096);
        meta->set_coarse_freq(freq);
        meta->set_freq_upchan_factor(std::vector<int>(nf, 1));
        for (int t = 0; t < rows; ++t)
            std::memcpy(in->frames[slot] + t * nf, keep.data(), nf);
        in->mark_frame_full("test", slot);
    }

    /// A packet to the stage's port: unicast on loopback, or to the channel's group.
    void send(int i, int c, uint8_t this_frame, uint8_t prev = NONE, bool to_group = false) {
        const auto raw = encode({PATHFINDER, c, epoch, uint64_t(seq(i)), hash, this_frame, prev});
        const int s = socket(AF_INET, SOCK_DGRAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        inet_pton(AF_INET, to_group ? group(c).c_str() : "127.0.0.1", &addr.sin_addr);
        in_addr loopback{};
        inet_pton(AF_INET, "127.0.0.1", &loopback);
        setsockopt(s, IPPROTO_IP, IP_MULTICAST_IF, &loopback, sizeof(loopback));
        BOOST_REQUIRE_EQUAL(
            sendto(s, raw.data(), raw.size(), 0, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
            ssize_t(raw.size()));
        close(s);
    }

    /// The gate of frame i, checking both rows agree and the metadata; nothing after timeout.
    std::optional<std::vector<int>> gate(int i, int timeout_ms = 2000) {
        const int slot = i % 4;
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (out->is_frame_empty(slot) && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (out->is_frame_empty(slot))
            return std::nullopt;
        const uint8_t* data = out->wait_for_full_frame("test", slot);
        std::vector<int> result(data, data + nf);
        for (int f = 0; f < nf; ++f)
            BOOST_CHECK_EQUAL(data[nf + f], data[f]);
        const auto meta = get_chord_metadata(out, slot);
        BOOST_CHECK_EQUAL(meta->get_fpga_seq_num(), seq(i));
        BOOST_CHECK(meta->get_coarse_freq() == freq);
        BOOST_CHECK_EQUAL(meta->get_name(), "dtv_gate");
        out->mark_frame_empty("test", slot);
        return result;
    }

    void fill_corr(int slot) {
        BOOST_REQUIRE(corr->wait_for_empty_frame("test", slot));
        corr->allocate_new_metadata_object(slot);
        corr->mark_frame_full("test", slot);
    }

    /// Wait for the stage to release frame i, without consuming it.
    void wait_released(int i) {
        for (int n = 0; n < 2000 && out->is_frame_empty(i % 4); ++n)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        BOOST_REQUIRE(!out->is_frame_empty(i % 4));
    }

    /// N2Accumulate consumes correlation frame slot.
    void consume_corr(int slot) {
        BOOST_REQUIRE(corr->wait_for_full_frame("n2a", slot));
        corr->mark_frame_empty("n2a", slot);
    }
};

bool has_metric(const std::string& line) {
    return kotekan::prometheus::Metrics::instance().serialize().find(line) != std::string::npos;
}

/// POST /dtv_mask_enabled.
void post(bool enabled, int64_t valid_at_time_ns) {
    static bool started = false;
    if (!started)
        kotekan::restServer::instance().start("127.0.0.1", 0);
    started = true;
    const auto reply = restClient::instance().make_request_blocking(
        "/dtv_mask_enabled",
        nlohmann::json{{"enabled", enabled}, {"valid_at_time_ns", valid_at_time_ns}}, "127.0.0.1",
        kotekan::restServer::instance().port());
    BOOST_REQUIRE_MESSAGE(reply.first, reply.second);
}

} // namespace

BOOST_AUTO_TEST_CASE(stage_composes_the_local_and_relayed_decisions) {
    StagePipeline p;
    p.stage->start();
    // 18's pilot is local, so its sister follows the local byte; 29 waits for its packet
    p.fill(0, {1, 1, 1, 1});
    BOOST_CHECK(!p.gate(0, 20));
    p.send(0, 29, KEEP);
    BOOST_CHECK(p.gate(0) == (std::vector<int>{1, 1, 1, 1}));
    p.fill(1, {0, 1, 1, 1});
    p.send(1, 29, FLAG, KEEP);
    BOOST_CHECK(p.gate(1) == (std::vector<int>{0, 0, 0, 1}));
    // no packet: 29 is masked at the timeout of 2 frames
    p.fill(2, {1, 1, 1, 1});
    BOOST_CHECK(p.gate(2) == (std::vector<int>{1, 1, 0, 1}));
    p.send(5, 29, KEEP); // more than F ahead
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const std::string stage = "{stage_name=\"/relay\",";
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total" + stage
                           + "channel=\"29\",code=\"timeout\"} 1\n"));
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total" + stage
                           + "channel=\"29\",code=\"dtv\"} 1\n"));
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total" + stage
                           + "channel=\"18\",code=\"kept\"} 2\n"));
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_refused_packets_total" + stage
                           + "reason=\"ahead\"} 1\n"));
}

BOOST_AUTO_TEST_CASE(stage_takes_ahead_frames_from_its_config) {
    StagePipeline p({{"ahead_frames", 4}}, true, stage_freq, bundle(), "/relay_ahead");
    p.stage->start();
    p.fill(0, {1, 1, 1, 1});
    p.send(0, 29, KEEP);
    BOOST_CHECK(p.gate(0) == (std::vector<int>{1, 1, 1, 1}));
    p.send(4, 29, KEEP); // 4 frames past the newest write: refused at the default F = 2
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    for (int i = 1; i <= 3; ++i) {
        p.fill(i, {1, 1, 1, 1});
        BOOST_CHECK(p.gate(i) == (std::vector<int>{1, 1, 0, 1}));
    }
    p.fill(4, {1, 1, 1, 1});
    BOOST_CHECK(p.gate(4) == (std::vector<int>{1, 1, 1, 1}));
    BOOST_CHECK(!has_metric("kotekan_dtvrelayreceiver_refused_packets_total{stage_name=\"/"
                            "relay_ahead\",reason=\"ahead\"}"));
}

BOOST_AUTO_TEST_CASE(stage_on_the_pilot_node_takes_the_decision_from_the_statistic) {
    StagePipeline p;
    p.stage->start();
    // d_rho = 0 is no decision, though the local byte is 0 as for a flag
    p.fill(0, {0, 1, 1, 1}, {{5, 0}, {1, 1}, {1, 1}, {1, 1}});
    p.send(0, 29, KEEP);
    BOOST_CHECK(p.gate(0) == (std::vector<int>{0, 0, 1, 1}));
    // the sister follows the statistic, not the pilot's local byte
    p.fill(1, {0, 1, 1, 1}, {{1, 1}, {1, 1}, {1, 1}, {1, 1}});
    p.send(1, 29, KEEP, KEEP);
    BOOST_CHECK(p.gate(1) == (std::vector<int>{0, 1, 1, 1}));
    const std::string stage = "{stage_name=\"/relay\",";
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total" + stage
                           + "channel=\"18\",code=\"no_decision\"} 1\n"));
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total" + stage
                           + "channel=\"18\",code=\"kept\"} 1\n"));
    BOOST_CHECK(!has_metric("channel=\"18\",code=\"dtv\""));
}

BOOST_AUTO_TEST_CASE(stage_masks_the_oldest_when_the_correlation_buffer_needs_a_slot) {
    StagePipeline p({{"timeout_frames", 0}});
    p.stage->start();
    p.fill(0, {1, 1, 1, 1});
    p.fill_corr(0);
    BOOST_CHECK(!p.gate(0, 50));
    // two waiting frames, the held frame and the spare slot fill the buffer: frame 0 leaves
    p.fill(1, {1, 1, 1, 1});
    p.fill_corr(1);
    p.wait_released(0);
    p.consume_corr(0);
    BOOST_CHECK(p.gate(0) == (std::vector<int>{1, 1, 0, 1}));
    BOOST_CHECK(!p.gate(1, 50));
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total{stage_name=\"/relay\","
                           "channel=\"29\",code=\"queue_end\"} 1\n"));
}

BOOST_AUTO_TEST_CASE(stage_masks_only_the_oldest_of_two_late_frames) {
    StagePipeline p({{"timeout_frames", 0}});
    p.stage->start();
    p.fill(0, {1, 1, 1, 1});
    p.send(0, 29, KEEP);
    p.fill_corr(0); // N2Accumulate holds frame 0 and its gate for the pair
    p.wait_released(0);
    p.fill(1, {1, 1, 1, 1});
    p.fill_corr(1);
    p.fill(2, {1, 1, 1, 1});
    p.fill_corr(2);
    // frame 1 leaves; frame 1's gate, not yet consumed, does not make frame 2 leave too
    p.wait_released(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    p.send(2, 29, KEEP);
    p.wait_released(2); // before gate(0) frees a gate whose data frame stays full here
    BOOST_CHECK(p.gate(0) == (std::vector<int>{1, 1, 1, 1}));
    BOOST_CHECK(p.gate(1) == (std::vector<int>{1, 1, 0, 1}));
    BOOST_CHECK(p.gate(2) == (std::vector<int>{1, 1, 1, 1}));
}

BOOST_AUTO_TEST_CASE(stage_with_sister_freq_ids_keeps_the_local_byte_elsewhere) {
    StagePipeline p({{"relay_sister_freq_ids", {2870}}});
    p.stage->start();
    // 18 does not wait here: its pilot and sister bins keep their local bytes
    p.fill(0, {0, 1, 1, 1});
    p.send(0, 29, FLAG);
    p.send(0, 18, KEEP);
    BOOST_CHECK(p.gate(0) == (std::vector<int>{0, 1, 0, 1}));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_refused_packets_total{stage_name=\"/relay\","
                           "reason=\"channel\"} 1\n"));
    BOOST_CHECK(!has_metric("channel=\"18\""));
}

BOOST_AUTO_TEST_CASE(stage_without_a_listed_bin_opens_no_socket) {
    StagePipeline p({{"relay_sister_freq_ids", {3000}}});
    p.stage->start();
    p.fill(0, {0, 1, 1, 1});
    BOOST_CHECK(p.gate(0) == (std::vector<int>{0, 1, 1, 1}));
    const int s = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(p.port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    BOOST_CHECK_EQUAL(bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
    close(s);
}

BOOST_AUTO_TEST_CASE(second_unicast_receiver_on_a_port_stops) {
    {
        StagePipeline first;
        first.stage->start();
        first.fill(0, {1, 1, 1, 1});
        StagePipeline second(nlohmann::json::object(), true, stage_freq, bundle(), "/relay2");
        second.put(0, {1, 1, 1, 1});
        BOOST_CHECK_THROW(second.stage->main_thread(), FatalError);
    }
    // multicast receivers share the port
    StagePipeline a({{"relay_multicast", true}}, true, stage_freq, bundle(), "/relay2");
    StagePipeline b({{"relay_multicast", true}}, true, stage_freq, bundle(), "/relay3");
    a.stage->start();
    b.stage->start();
    a.fill(0, {1, 1, 1, 1});
    b.fill(0, {1, 1, 1, 1});
}

BOOST_AUTO_TEST_CASE(stage_passes_the_local_gate_while_off) {
    StagePipeline p(nlohmann::json::object(), false);
    p.stage->start();
    p.fill(0, {1, 1, 1, 1});
    BOOST_CHECK(p.gate(0) == (std::vector<int>{1, 1, 1, 1}));
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total{stage_name=\"/relay\","
                           "channel=\"29\",code=\"off\"} 1\n"));
}

BOOST_AUTO_TEST_CASE(stage_shadow_runs_the_rules_and_passes_the_local_gate) {
    StagePipeline p({{"relay_mode", "shadow"}});
    p.stage->start();
    p.fill(0, {0, 1, 1, 1});
    p.send(0, 29, FLAG);
    BOOST_CHECK(p.gate(0) == (std::vector<int>{0, 1, 1, 1}));
    p.fill(1, {1, 1, 1, 1}); // no packet: 29 times out, and the gate is still the local one
    BOOST_CHECK(p.gate(1) == (std::vector<int>{1, 1, 1, 1}));
    const std::string stage = "{stage_name=\"/relay\",";
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total" + stage
                           + "channel=\"29\",code=\"dtv\"} 1\n"));
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total" + stage
                           + "channel=\"29\",code=\"timeout\"} 1\n"));
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total" + stage
                           + "channel=\"18\",code=\"dtv\"} 1\n"));
}

BOOST_AUTO_TEST_CASE(stage_shadow_runs_the_rules_while_the_switch_is_off) {
    StagePipeline p({{"relay_mode", "shadow"}}, false);
    p.stage->start();
    p.fill(0, {0, 1, 1, 1});
    p.send(0, 29, FLAG);
    BOOST_CHECK(p.gate(0) == (std::vector<int>{0, 1, 1, 1}));
    p.fill(1, {1, 1, 1, 1}); // no packet: 29 times out
    BOOST_CHECK(p.gate(1) == (std::vector<int>{1, 1, 1, 1}));
    const std::string stage = "{stage_name=\"/relay\",";
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total" + stage
                           + "channel=\"29\",code=\"dtv\"} 1\n"));
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total" + stage
                           + "channel=\"29\",code=\"timeout\"} 1\n"));
    BOOST_CHECK(!has_metric("code=\"off\"}"));
}

BOOST_AUTO_TEST_CASE(stage_switches_at_the_first_frame_starting_at_or_after_the_time) {
    // A switch 1 ns before, at and 1 ns after the start of frame 1; 29 is flagged throughout
    for (const int64_t offset : {-1, 0, 1}) {
        BOOST_TEST_CONTEXT("offset " << offset << " ns") {
            StagePipeline p(nlohmann::json::object(), false);
            p.start_in_the_future();
            p.stage->start();
            post(true, p.frame_ns(1) + offset);
            const int first_on = offset > 0 ? 2 : 1;
            for (int k = 0; k < 3; ++k) {
                p.fill(k, {1, 1, 1, 1});
                p.send(k, 29, FLAG, FLAG);
                BOOST_CHECK(p.gate(k) == (std::vector<int>{1, 1, k < first_on, 1}));
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(stage_keeps_a_switch_posted_before_the_previous_one_applied) {
    StagePipeline p(nlohmann::json::object(), false);
    p.start_in_the_future();
    p.stage->start();
    post(true, p.frame_ns(1));
    post(false, p.frame_ns(3));
    for (int k = 0; k < 4; ++k) {
        p.fill(k, {1, 1, 1, 1});
        p.send(k, 29, FLAG, FLAG);
        BOOST_CHECK(p.gate(k) == (std::vector<int>{1, 1, k == 0 || k == 3, 1}));
    }
}

BOOST_AUTO_TEST_CASE(stage_frame_waiting_at_a_switch_off_finishes_under_its_own_mode) {
    // on for frames 0 and 1, off from frame 2; frame 1 has no decision for 29
    StagePipeline p(nlohmann::json::object(), false);
    p.start_in_the_future();
    p.stage->start();
    post(true, p.frame_ns(0));
    p.fill(0, {1, 1, 1, 1});
    p.send(0, 29, FLAG);
    post(false, p.frame_ns(2));
    p.fill(1, {1, 1, 1, 1});
    p.fill(2, {1, 1, 1, 1});
    BOOST_CHECK(p.gate(0) == (std::vector<int>{1, 1, 0, 1}));
    BOOST_CHECK(p.gate(1) == (std::vector<int>{1, 1, 0, 1})); // masked at its timeout
    BOOST_CHECK(p.gate(2) == (std::vector<int>{1, 1, 1, 1}));
    BOOST_CHECK(has_metric("kotekan_dtvrelayreceiver_released_total{stage_name=\"/relay\","
                           "channel=\"29\",code=\"timeout\"} 1\n"));
}

BOOST_AUTO_TEST_CASE(stage_shadow_passes_the_local_gate_through_every_switch) {
    StagePipeline p({{"relay_mode", "shadow"}}, false);
    p.start_in_the_future();
    p.stage->start();
    post(true, p.frame_ns(1));
    post(false, p.frame_ns(3));
    for (int k = 0; k < 5; ++k) {
        const std::vector<uint8_t> local = {uint8_t(k % 2), 1, uint8_t(k == 2), 1};
        p.fill(k, local);
        if (k != 1) // no decision for 29 at frame 1: it times out
            p.send(k, 29, FLAG, FLAG);
        BOOST_CHECK(p.gate(k) == std::vector<int>(local.begin(), local.end()));
    }
    BOOST_CHECK(!has_metric("code=\"off\"}"));
}

namespace {

/// A record file read back with numpy, NaN as null.
nlohmann::json read_record(const std::string& path) {
    const std::string script = "/tmp/test_dtv_relay_read_" + std::to_string(getpid()) + ".py";
    std::ofstream(script) << "import json, sys\n"
                             "import numpy as np\n"
                             "z = np.load(sys.argv[1], allow_pickle=False)\n"
                             "d = {k: z[k].tolist() for k in z.files}\n"
                             "d['dtypes'] = {k: z[k].dtype.str for k in z.files}\n"
                             "for k in ('t_arrival', 't_decision'):\n"
                             "    if k in d:\n"
                             "        d[k] = [[None if x != x else x for x in r] for r in d[k]]\n"
                             "if 't_deadline' in d:\n"
                             "    d['t_deadline'] = [x if abs(x) < 1e300 else str(x) for x in "
                             "d['t_deadline']]\n"
                             "print(json.dumps(d))\n";
    FILE* pipe = popen(("python3 " + script + " " + path).c_str(), "r");
    BOOST_REQUIRE(pipe);
    std::string out;
    char buf[4096];
    while (size_t n = fread(buf, 1, sizeof(buf), pipe))
        out.append(buf, n);
    BOOST_REQUIRE_MESSAGE(pclose(pipe) == 0, "numpy could not read " + path);
    std::remove(script.c_str());
    return nlohmann::json::parse(out);
}

} // namespace

BOOST_AUTO_TEST_CASE(stage_records_each_released_frame) {
    const std::string dir = "/tmp/test_dtv_relay_records_" + std::to_string(getpid());
    BOOST_REQUIRE_EQUAL(system(("mkdir -p " + dir).c_str()), 0);
    {
        StagePipeline p({{"record_dir", dir}, {"record_frames", 2}, {"record_name", "gpu0"}});
        p.stage->start();
        p.fill(0, {1, 1, 1, 1});
        p.send(0, 29, KEEP);
        BOOST_CHECK(p.gate(0));
        p.fill(1, {0, 1, 1, 1});
        p.send(1, 29, FLAG, KEEP);
        BOOST_CHECK(p.gate(1));
        p.fill(2, {1, 1, 1, 1}); // 29 times out
        BOOST_CHECK(p.gate(2));
    } // the last frame is written at the end
    const auto first = read_record(dir + "/gpu0_" + std::to_string(1000 * N_F) + ".npz");
    const auto last = read_record(dir + "/gpu0_" + std::to_string(1002 * N_F) + ".npz");
    BOOST_CHECK_EQUAL(first["name"], "gpu0");
    BOOST_CHECK(first["coarse_freq"] == nlohmann::json(stage_freq));
    BOOST_CHECK(first["channels"] == nlohmann::json({18, 29}));
    BOOST_CHECK(first["seq"] == nlohmann::json({1000 * N_F, 1001 * N_F}));
    BOOST_CHECK(last["seq"] == nlohmann::json({1002 * N_F}));
    BOOST_CHECK(first["codes"]
                == nlohmann::json(
                    {{KEPT, KEPT, KEPT, NOT_RELAYED}, {DTV | X, DTV | X, DTV | X, NOT_RELAYED}}));
    BOOST_CHECK(last["codes"] == nlohmann::json({{KEPT, KEPT, TIMEOUT | X, NOT_RELAYED}}));
    for (const auto& [k, dtype] : std::map<std::string, std::string>{{"name", "<U4"},
                                                                     {"coarse_freq", "<i8"},
                                                                     {"seq", "<i8"},
                                                                     {"codes", "|u1"},
                                                                     {"channels", "<i8"},
                                                                     {"t_write", "<f8"},
                                                                     {"t_release", "<f8"},
                                                                     {"t_deadline", "<f8"},
                                                                     {"t_arrival", "<f8"},
                                                                     {"t_decision", "<f8"},
                                                                     {"epoch", "<i8"},
                                                                     {"run", "<i8"}})
        BOOST_CHECK_EQUAL(first["dtypes"][k], dtype);
    BOOST_CHECK_EQUAL(first["epoch"], FRAME0_NS);
    BOOST_CHECK_EQUAL(last["run"], first["run"]);
    BOOST_CHECK_GT(first["run"].get<int64_t>(), 0);
    for (int i = 0; i < 2; ++i) {
        const double t = first["t_write"][i];
        BOOST_CHECK_GE(first["t_release"][i].get<double>(), t);
        BOOST_CHECK_CLOSE(first["t_deadline"][i].get<double>() - t, 2 * 0.04194304, 1e-6);
        // the local pilot's decision is set at the write, 29's at its packet
        BOOST_CHECK_EQUAL(first["t_decision"][i][0].get<double>(), t);
        BOOST_CHECK_GE(first["t_decision"][i][1].get<double>(), t);
    }
    // 29 timed out: no decision set its code
    BOOST_CHECK(last["t_decision"][0][0].is_number());
    BOOST_CHECK(last["t_decision"][0][1].is_null());
    for (int i = 0; i < 2; ++i) {
        const double t = first["t_write"][i];
        for (int j = 0; j < 2; ++j) { // the local pilot's own decision and 29's packet
            BOOST_REQUIRE(first["t_arrival"][i][j].is_number());
            BOOST_CHECK_GE(first["t_arrival"][i][j].get<double>(), t);
        }
    }
    BOOST_CHECK(last["t_arrival"][0][0].is_number());
    BOOST_CHECK(last["t_arrival"][0][1].is_null());
    BOOST_CHECK_EQUAL(system(("rm -r " + dir).c_str()), 0);
}

BOOST_AUTO_TEST_CASE(stage_never_writes_over_a_record_and_splits_files_at_an_epoch) {
    const std::string dir = "/tmp/test_dtv_relay_epoch_" + std::to_string(getpid());
    BOOST_REQUIRE_EQUAL(system(("rm -rf " + dir + " && mkdir -p " + dir).c_str()), 0);
    {
        StagePipeline p({{"record_dir", dir}, {"record_name", "gpu0"}});
        p.stage->start();
        p.fill(0, {1, 1, 1, 1});
        p.send(0, 29, KEEP);
        BOOST_CHECK(p.gate(0));
        p.fill(1, {1, 1, 1, 1});
        p.send(1, 29, FLAG, KEEP);
        BOOST_CHECK(p.gate(1));
        // the F-engine restarts: a new epoch, whose frame count starts again
        nlohmann::json cfg = base_config();
        cfg["gps_time"]["frame0_nano"] = FRAME0_NS + 1;
        kotekan::Config later;
        later.update_config(cfg);
        p.epoch = Telescope::instance(later).to_time_ns(0);
        p.first -= 2; // the third frame given to the stage, at the first seq again
        p.fill(2, {1, 1, 1, 1});
        p.send(2, 29, FLAG);
        BOOST_CHECK(p.gate(2));
    }
    const std::string first = dir + "/gpu0_" + std::to_string(1000 * N_F) + ".npz";
    std::vector<std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator(dir))
        files.push_back(entry.path().string());
    BOOST_REQUIRE_EQUAL(files.size(), 2u);
    const auto old = read_record(first);
    BOOST_CHECK(old["seq"] == nlohmann::json({1000 * N_F, 1001 * N_F}));
    BOOST_CHECK_EQUAL(old["epoch"], FRAME0_NS);
    const std::string second = files[0] == first ? files[1] : files[0];
    const auto rec = read_record(second);
    BOOST_CHECK_EQUAL(second, first.substr(0, first.size() - 4) + "_"
                                  + std::to_string(rec["run"].get<int64_t>()) + ".npz");
    BOOST_CHECK(rec["seq"] == nlohmann::json({1000 * N_F}));
    BOOST_CHECK_EQUAL(rec["epoch"], FRAME0_NS + 1);
    BOOST_CHECK_EQUAL(rec["run"], old["run"]);
    BOOST_CHECK(rec["codes"] == nlohmann::json({{KEPT, KEPT, DTV | X, NOT_RELAYED}}));
    BOOST_CHECK_EQUAL(system(("rm -r " + dir).c_str()), 0);
}

BOOST_AUTO_TEST_CASE(stage_does_not_wait_for_a_slow_record_writer) {
    // The first record file's write blocks on a FIFO until the test reads it. The gate keeps
    // flowing while the next 4 files wait for the writer, and shutdown writes them.
    const std::string dir = "/tmp/test_dtv_relay_slow_" + std::to_string(getpid());
    BOOST_REQUIRE_EQUAL(system(("rm -rf " + dir + " && mkdir -p " + dir).c_str()), 0);
    const std::string blocked = dir + "/gpu0_" + std::to_string(1000 * N_F) + ".npz";
    BOOST_REQUIRE_EQUAL(mkfifo((blocked + ".tmp").c_str(), 0600), 0);
    {
        StagePipeline p({{"record_dir", dir}, {"record_name", "gpu0"}, {"record_frames", 1}});
        p.stage->start();
        for (int i = 0; i < 5; ++i) {
            p.fill(i, {1, 1, 1, 1});
            p.send(i, 29, KEEP, i ? KEEP : NONE);
            BOOST_CHECK(p.gate(i) == (std::vector<int>{1, 1, 1, 1}));
        }
        BOOST_CHECK(!has_metric("kotekan_dtvrelayreceiver_record_errors_total{"));
        std::ifstream fifo(blocked + ".tmp", std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(fifo)),
                                std::istreambuf_iterator<char>());
        BOOST_CHECK_GT(bytes.size(), 0u);
    }
    for (int i = 1; i < 5; ++i)
        BOOST_CHECK(read_record(dir + "/gpu0_" + std::to_string((1000 + i) * N_F) + ".npz")["seq"]
                    == nlohmann::json({(1000 + i) * N_F}));
    BOOST_CHECK_EQUAL(system(("rm -r " + dir).c_str()), 0);
}

BOOST_AUTO_TEST_CASE(stage_receives_23_groups_on_two_sockets) {
    // a sister bin of each channel 14 to 36, as on a Pathfinder node, with every pilot
    // elsewhere: 23 groups, more than one socket can join
    nlohmann::json profiles = nlohmann::json::array();
    std::vector<int> freq;
    for (int c = 14; c <= 36; ++c) {
        const int pilot = (470 + 6 * (c - 14)) * 512 / 100 + 2;
        profiles.push_back(profile(c, pilot));
        freq.push_back(pilot + 1);
    }
    StagePipeline p({{"relay_multicast", true}}, true, freq, {{"profiles", profiles}});
    p.stage->start();
    p.fill(0, std::vector<uint8_t>(23, 1));
    for (const int c : {14, 33, 34, 36}) // groups on the first and second sockets
        p.send(0, c, KEEP, NONE, true);
    // the other channels time out
    const auto released = p.gate(0);
    BOOST_REQUIRE(released);
    const auto& gate = *released;
    for (int c = 14; c <= 36; ++c)
        BOOST_CHECK_EQUAL(gate[c - 14], c == 14 || c == 33 || c == 34 || c == 36);
}

// The sender, alone and with a receiver over loopback

namespace {

/// A pilot node: DtvRelaySender on a dtv_stat buffer of the given bins.
struct SenderPipeline {
    const std::vector<int> freq;
    kotekan::Config config;
    std::shared_ptr<metadataPool> pool;
    std::unique_ptr<Buffer> stat;
    kotekan::bufferContainer buffers;
    std::unique_ptr<kotekan::Stage> stage;
    std::string path;
    int next_slot = 0;

    SenderPipeline(std::vector<int> freq_, const nlohmann::json& settings) :
        freq(std::move(freq_)),
        pool(metadataPool::create(16, sizeof(chordMetadata), "sender_pool", "chordMetadata")),
        stat(std::make_unique<Buffer>(4, freq.size() * 2 * sizeof(uint64_t), pool, "stat",
                                      "standard", 0, false, false, std::vector<int>{}, true)),
        path(write_bundle(bundle(), "sender")) {
        nlohmann::json cfg = base_config();
        cfg["sender"] = {
            {"stat_buf", "stat"},
            {"relay_instrument", "pathfinder"},
            {"pilot_profiles_path", path},
            {"relay_bundle_hash", fmt::format("{:#x}", bundle_hash(path, weights_of(path)))},
            {"relay_interface", "127.0.0.1"}};
        cfg["sender"].update(settings);
        config.update_config(cfg);
        Telescope::instance(config);
        buffers.add_buffer("stat", stat.get());
        stat->register_producer("test");
        auto makers = kotekan::StageFactoryRegistry::get_registered_stages();
        stage.reset(makers.at("DtvRelaySender")->create(config, "/sender", buffers));
        stage->start();
    }

    ~SenderPipeline() {
        stat->send_shutdown_signal();
        stage->stop();
        stage->join();
        kotekan::prometheus::Metrics::instance().remove_stage_metrics("/sender");
        remove_bundle(path);
    }

    /// Give the stage the statistic of frame f, and wait for it to be released.
    void fill(int64_t f, const std::vector<std::pair<uint64_t, uint64_t>>& rows) {
        const int slot = next_slot;
        next_slot = (next_slot + 1) % 4;
        BOOST_REQUIRE(stat->wait_for_empty_frame("test", slot));
        stat->allocate_new_metadata_object(slot);
        auto meta = get_chord_metadata(stat.get(), slot);
        meta->set_fpga_seq_num(f * N_F);
        meta->set_coarse_freq(freq);
        uint64_t* pair = reinterpret_cast<uint64_t*>(stat->frames[slot]);
        for (size_t i = 0; i < rows.size(); ++i) {
            pair[2 * i] = rows[i].first;
            pair[2 * i + 1] = rows[i].second;
        }
        stat->mark_frame_full("test", slot);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!stat->is_frame_empty(slot) && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        BOOST_REQUIRE(stat->is_frame_empty(slot));
    }
};

/// A unicast socket on 127.0.0.1:port that collects datagrams.
struct Capture {
    int s;
    explicit Capture(int port) : s(socket(AF_INET, SOCK_DGRAM, 0)) {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        BOOST_REQUIRE_EQUAL(bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
    }
    ~Capture() {
        close(s);
    }
    /// The next datagram, or nothing after the timeout.
    std::optional<std::array<uint8_t, PACKET_SIZE>> next(int timeout_ms = 2000) {
        pollfd fd{s, POLLIN, 0};
        if (poll(&fd, 1, timeout_ms) <= 0)
            return std::nullopt;
        std::array<uint8_t, PACKET_SIZE> raw{};
        BOOST_CHECK_EQUAL(recv(s, raw.data(), raw.size(), 0), ssize_t(PACKET_SIZE));
        return raw;
    }
};

/// The sender counts after it sends, so a test waits for its metrics.
bool wait_metric(const std::string& line) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!has_metric(line) && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return has_metric(line);
}

std::vector<std::pair<uint64_t, uint64_t>> pilot_rows(uint64_t n18, uint64_t n29) {
    return {{n18, 1}, {n29, 1}}; // the words are 3 and 2: n_peak 3 and 2 keep, 4 and 3 flag
}

} // namespace

BOOST_AUTO_TEST_CASE(sender_matches_the_python_sender) {
    const int port = 20000 + getpid() % 20000;
    Capture c18(port + 1), c29(port + 2);
    std::map<int, std::vector<std::array<uint8_t, PACKET_SIZE>>> got, want;
    {
        SenderPipeline tx(python_fixtures::sender_freq,
                          {{"relay_port", port},
                           {"relay_multicast", false},
                           {"relay_fanout",
                            {{"18", {"127.0.0.1:" + std::to_string(port + 1)}},
                             {"29", {"127.0.0.1:" + std::to_string(port + 2)}}}}});
        for (int i = 0; i < python_fixtures::sender_frames; ++i) {
            const int f = python_fixtures::sender_first + i;
            if (std::count(python_fixtures::sender_skipped.begin(),
                           python_fixtures::sender_skipped.end(), f))
                continue;
            tx.fill(f, python_fixtures::sender_stat[i]);
        }
        for (const auto& [c, raw] : python_fixtures::sender_packets) {
            want[c].push_back(raw);
            const auto r = (c == 18 ? c18 : c29).next();
            BOOST_REQUIRE(r);
            got[c].push_back(*r);
        }
        BOOST_CHECK(!c18.next(20) && !c29.next(20));
        const std::string stage = "{stage_name=\"/sender\",";
        BOOST_CHECK(wait_metric("kotekan_dtvrelaysender_sent_packets_total" + stage
                                + "channel=\"29\"} 7\n"));
        BOOST_CHECK(wait_metric("kotekan_dtvrelaysender_decisions_total" + stage
                                + "channel=\"18\",decision=\"no_decision\"} 1\n"));
    }
    BOOST_CHECK(got == want);
}

BOOST_AUTO_TEST_CASE(sender_matches_the_python_sender_for_the_masked_control) {
    const int port = 20000 + getpid() % 20000;
    Capture c37(port + 1);
    std::vector<std::array<uint8_t, PACKET_SIZE>> got, want;
    for (const bool mask_control : {false, true}) {
        BOOST_TEST_CONTEXT("relay_mask_control " << mask_control) {
            SenderPipeline tx(
                python_fixtures::sender_control_freq,
                {{"relay_port", port},
                 {"relay_multicast", false},
                 {"relay_mask_control", mask_control},
                 {"relay_fanout", {{"37", {"127.0.0.1:" + std::to_string(port + 1)}}}}});
            for (int i = 0; i < python_fixtures::sender_frames; ++i) {
                const int f = python_fixtures::sender_first + i;
                if (std::count(python_fixtures::sender_skipped.begin(),
                               python_fixtures::sender_skipped.end(), f))
                    continue;
                tx.fill(f, python_fixtures::sender_control_stat[i]);
            }
            if (!mask_control) {
                BOOST_CHECK(!c37.next(50)); // the control is not relayed
                continue;
            }
            for (const auto& [c, raw] : python_fixtures::sender_control_packets) {
                BOOST_CHECK_EQUAL(c, 37);
                want.push_back(raw);
                const auto r = c37.next();
                BOOST_REQUIRE(r);
                got.push_back(*r);
            }
            BOOST_CHECK(!c37.next(20));
        }
    }
    BOOST_CHECK(!want.empty());
    BOOST_CHECK(got == want);
}

BOOST_AUTO_TEST_CASE(sender_counts_send_errors_and_keeps_going) {
    // broadcast without SO_BROADCAST: every send fails at once
    const int port = 20000 + getpid() % 20000;
    SenderPipeline tx({2531, 2869}, {{"relay_port", port},
                                     {"relay_multicast", false},
                                     {"relay_fanout", {{"18", {"255.255.255.255"}}}}});
    for (int f = 0; f < 6; ++f)
        tx.fill(1000 + f, pilot_rows(3, 2));
    BOOST_CHECK(wait_metric("kotekan_dtvrelaysender_send_errors_total{stage_name=\"/sender\","
                            "channel=\"18\",reason=\"other\"} 6\n"));
    BOOST_CHECK(wait_metric("kotekan_dtvrelaysender_decisions_total{stage_name=\"/sender\","
                            "channel=\"29\",decision=\"keep\"} 6\n"));
}

BOOST_AUTO_TEST_CASE(bundle_hash_matches_the_python_reference) {
    BOOST_CHECK_EQUAL(bundle().dump(), python_fixtures::bundle_text);
    const std::string path = write_bundle(bundle(), "hash");
    BOOST_CHECK_EQUAL(bundle_hash(path, weights_of(path)), python_fixtures::bundle_hash);
    remove_bundle(path);
}

namespace {

/// What a pipeline whose stage stopped in its constructor leaves behind.
void clean_up_stopped(const std::string& name) {
    kotekan::prometheus::Metrics::instance().remove_stage_metrics("/" + name);
    remove_bundle("/tmp/test_dtv_relay_" + name + "_" + std::to_string(getpid())
                  + "/pilot_profiles.json");
}

} // namespace

BOOST_AUTO_TEST_CASE(stages_stop_unless_the_bundle_hashes_to_relay_bundle_hash) {
    const nlohmann::json wrong = {
        {"relay_port", 11060},
        {"relay_bundle_hash", fmt::format("{:#x}", python_fixtures::bundle_hash ^ 1)}};
    BOOST_CHECK_THROW(StagePipeline{wrong}, FatalError);
    clean_up_stopped("relay");
    BOOST_CHECK_THROW(SenderPipeline({2531}, wrong), FatalError);
    clean_up_stopped("sender");
}

BOOST_AUTO_TEST_CASE(stage_refuses_a_record_size_that_is_not_positive_and_bounded) {
    for (const int64_t frames : {int64_t(-1), int64_t(0), int64_t(1) << 40}) {
        BOOST_TEST_CONTEXT("record_frames " << frames) {
            BOOST_CHECK_THROW(StagePipeline({{"record_dir", "/tmp"}, {"record_frames", frames}}),
                              FatalError);
            clean_up_stopped("relay");
        }
    }
}

BOOST_AUTO_TEST_CASE(receiver_stops_on_a_bad_port_group_base_or_hash) {
    for (const char* settings :
         {R"({"relay_port": 0})", R"({"relay_port": 65536})", R"({"relay_group_base": "x"})",
          R"({"relay_bundle_hash": ""})", R"({"relay_bundle_hash": "12zz"})"}) {
        BOOST_TEST_CONTEXT(settings) {
            BOOST_CHECK_THROW(StagePipeline{nlohmann::json::parse(settings)}, FatalError);
            clean_up_stopped("relay");
        }
    }
}

BOOST_AUTO_TEST_CASE(sender_stops_on_a_bad_fanout) {
    for (const char* fanout :
         {R"({"29": ["127.0.0.1:65536"]})", R"({"29": ["127.0.0.1:0"]})",
          R"({"29": ["127.0.0.1:x"]})", R"({"x": ["127.0.0.1"]})", R"({"29": ["host"]})",
          R"({"29x": ["127.0.0.1"]})", R"({"92": ["127.0.0.1"]})", R"({"29": ["127.0.0.1:80:90"]})",
          R"({"29": ["127.0.0.1:80x"]})"}) {
        BOOST_TEST_CONTEXT(fanout) {
            BOOST_CHECK_THROW(
                SenderPipeline({2869}, {{"relay_port", 11060},
                                        {"relay_multicast", false},
                                        {"relay_fanout", nlohmann::json::parse(fanout)}}),
                FatalError);
            clean_up_stopped("sender");
        }
    }
}

BOOST_AUTO_TEST_CASE(sender_to_receiver_round_trip) {
    // the receiver holds sisters of 18 and 29 and a bin in no channel; the sender their pilots
    for (const bool multicast : {true, false}) {
        BOOST_TEST_CONTEXT("multicast " << multicast) {
            StagePipeline rx({{"relay_multicast", multicast}}, true, {2532, 2870, 2048});
            nlohmann::json settings = {{"relay_port", rx.port}, {"relay_multicast", multicast}};
            if (!multicast)
                settings["relay_fanout"] = {{"18", {"127.0.0.1"}}, {"29", {"127.0.0.1"}}};
            SenderPipeline tx({2531, 2869}, settings);
            rx.stage->start();
            BOOST_REQUIRE_EQUAL(rx.epoch, FRAME0_NS);
            // n_peak per frame for 18 and 29, and the gate the receiver writes
            const std::vector<std::tuple<uint64_t, uint64_t, std::vector<int>>> frames = {
                {3, 2, {1, 1, 1}}, {4, 2, {0, 1, 1}}, {3, 3, {1, 0, 1}}, {4, 3, {0, 0, 1}}};
            for (size_t i = 0; i < frames.size(); ++i) {
                const auto& [n18, n29, gate] = frames[i];
                rx.fill(i, {1, 1, 1});
                tx.fill(1000 + i, pilot_rows(n18, n29));
                const auto out = rx.gate(i);
                BOOST_REQUIRE(out);
                BOOST_CHECK(*out == gate);
            }
            BOOST_CHECK(wait_metric("kotekan_dtvrelayreceiver_released_total{stage_name=\"/relay\","
                                    "channel=\"29\",code=\"kept\"} 2\n"));
        }
    }
}

BOOST_AUTO_TEST_CASE(masked_control_round_trip) {
    // the receiver holds a sister of the control and a bin in no channel; the sender its pilot.
    // Without relay_mask_control the control is neither sent nor gated.
    for (const bool mask_control : {false, true}) {
        BOOST_TEST_CONTEXT("relay_mask_control " << mask_control) {
            StagePipeline rx({{"relay_mask_control", mask_control}}, true, {3116, 2048});
            SenderPipeline tx({3115}, {{"relay_port", rx.port},
                                       {"relay_multicast", false},
                                       {"relay_mask_control", mask_control},
                                       {"relay_fanout", {{"37", {"127.0.0.1"}}}}});
            rx.stage->start();
            // n_peak of the control at d_rho 1 and its word 70000: 1 keeps, 2 flags
            const std::vector<std::pair<uint64_t, std::vector<int>>> frames = {
                {1, {1, 1}}, {2, {0, 1}}, {2, {0, 1}}, {1, {1, 1}}};
            for (size_t i = 0; i < frames.size(); ++i) {
                const auto& [n37, gate] = frames[i];
                rx.fill(i, {1, 1});
                tx.fill(1000 + i, {{n37, 1}});
                const auto out = rx.gate(i);
                BOOST_REQUIRE(out);
                BOOST_CHECK(*out == (mask_control ? gate : std::vector<int>{1, 1}));
            }
            if (mask_control)
                BOOST_CHECK(
                    wait_metric("kotekan_dtvrelayreceiver_released_total{stage_name=\"/relay\","
                                "channel=\"37\",code=\"dtv\"} 2\n"));
        }
    }
}

BOOST_AUTO_TEST_CASE(stage_on_the_control_s_pilot_node_follows_its_local_byte) {
    // the control's pilot bin decides its sister here, as for any relayed channel's pilot
    for (const bool mask_control : {false, true}) {
        BOOST_TEST_CONTEXT("relay_mask_control " << mask_control) {
            StagePipeline p({{"relay_mask_control", mask_control}}, true, {3115, 3116, 2048});
            p.stage->start();
            p.fill(0, {1, 1, 1});
            BOOST_CHECK(p.gate(0) == (std::vector<int>{1, 1, 1}));
            p.fill(1, {0, 1, 1});
            BOOST_CHECK(p.gate(1)
                        == (mask_control ? std::vector<int>{0, 0, 1} : std::vector<int>{0, 1, 1}));
        }
    }
}

// DtvRfiMask, DtvRelayReceiver and N2Accumulate on one switch

namespace {

/// The relay bundle, qualified for masking, so that DtvRfiMask can be switched on.
nlohmann::json qualified_bundle() {
    nlohmann::json b = bundle();
    for (auto& p : b["profiles"])
        p["fine_calibration"]["provenance"] = {
            {"mask_qualification",
             {{"test_report_sha256", std::string(64, 'a')}, {"reviewer", "test"}}}};
    return b;
}

/// Start a frame at seq, with a fresh metadata object.
std::shared_ptr<chordMetadata> start_frame(Buffer* buffer, int slot, int64_t seq, int64_t period) {
    BOOST_REQUIRE(buffer->wait_for_empty_frame("test", slot));
    buffer->allocate_new_metadata_object(slot);
    auto meta = get_chord_metadata(buffer, slot);
    meta->set_from_frame_desc(buffer->get_frame_desc<kotekan::GenericNDArray>());
    meta->set_fpga_seq_num(seq);
    meta->set_time_downsampling_fpga(period);
    meta->set_coarse_freq(stage_freq);
    meta->set_freq_upchan_factor(std::vector<int>(stage_freq.size(), 1));
    return meta;
}

/// DtvRfiMask writes the local gate of the stage_freq bins, DtvRelayReceiver the gate that
/// N2Accumulate reads, all three on /dtv_mask_enabled. One N2Accumulate bin is one frame of
/// two correlations.
struct JointPipeline {
    static constexpr int nf = 4, nt = 2, sub = N_F / nt, elements = 64;
    static constexpr int corr_size = nt * nf * 10 * 16 * 16 * 2, counts_size = nt * nf * 8 * 8;
    const std::string profiles, record_dir;
    const uint64_t hash;
    kotekan::Config config;
    std::shared_ptr<metadataPool> pool, n2_pool;
    std::vector<std::unique_ptr<Buffer>> owned;
    std::map<std::string, Buffer*> buf;
    kotekan::bufferContainer buffers;
    std::unique_ptr<kotekan::Stage> mask, relay, accumulate;
    int64_t first = 0;

    JointPipeline() :
        profiles(write_bundle(qualified_bundle(), "joint")),
        record_dir("/tmp/test_dtv_relay_joint_records_" + std::to_string(getpid())),
        hash(bundle_hash(profiles, weights_of(profiles))),
        pool(metadataPool::create(64, sizeof(chordMetadata), "joint_pool", "chordMetadata")),
        n2_pool(metadataPool::create(16, sizeof(N2Metadata), "joint_n2_pool", "N2Metadata")) {
        chordMetadata chord_metadata;
        N2Metadata n2_metadata;
        BOOST_REQUIRE_EQUAL(system(("mkdir -p " + record_dir).c_str()), 0);
        const std::vector<std::pair<std::string, size_t>> sizes = {
            {"rfi", N_F / 8 * nf},
            {"stat", nf * 2 * sizeof(uint64_t)},
            {"local_gate", nt * nf},
            {"gate", nt * nf},
            {"corr", corr_size * sizeof(int32_t)},
            {"counts", counts_size * sizeof(int32_t)},
            {"rficounts", nt * nf * sizeof(int32_t)},
            {"plcounts", nt * nf * sizeof(int32_t)},
            {"framemask", nt * nf}};
        for (const auto& [name, size] : sizes) {
            owned.emplace_back(std::make_unique<Buffer>(4, size, pool, name, "standard", 0, false,
                                                        false, std::vector<int>{}, true));
            buf[name] = owned.back().get();
        }
        owned.emplace_back(std::make_unique<Buffer>(
            8,
            kotekan::N2FrameDesc::calculate_frame_size(
                elements, 0, kotekan::N2FrameDesc::get_num_prod(elements, N2Layout::FullUpperTri)),
            n2_pool, "vis", "N2", 0, false, false, std::vector<int>{}, true));
        buf["vis"] = owned.back().get();

        nlohmann::json cfg = base_config();
        // Pathfinder freq IDs reach 4095: CHIMETelescope fixes 2048-point FFTs, so use the
        // generic telescope with Pathfinder's 8192-point FFT
        cfg["telescope"]["name"] = "ICETelescope";
        cfg["telescope"]["fft_length"] = 8192;
        cfg["telescope"]["num_local_freq"] = 1;
        cfg["dtv_mask_enabled"] = {
            {"kotekan_update_endpoint", "json"}, {"enabled", false}, {"valid_at_time_ns", 0}};
        cfg["mask"] = {{"num_local_freq", nf},
                       {"num_times", N_F},
                       {"rfi_buf", "rfi"},
                       {"stat_buf", "stat"},
                       {"out_dtv_gate_buf", "local_gate"},
                       {"pilot_profiles_path", profiles},
                       {"enabled_updatable_config", "/dtv_mask_enabled"}};
        cfg["relay"] = {{"in_dtv_gate_buf", "local_gate"},
                        {"out_dtv_gate_buf", "gate"},
                        {"corr_buf", "corr"},
                        {"stat_buf", "stat"},
                        {"relay_instrument", "pathfinder"},
                        {"pilot_profiles_path", profiles},
                        {"relay_bundle_hash", fmt::format("{:#x}", hash)},
                        {"relay_port", 20000 + getpid() % 20000},
                        {"relay_multicast", false},
                        {"relay_interface", "127.0.0.1"},
                        {"link_down_frames", 10},
                        {"record_dir", record_dir},
                        {"record_name", "joint"},
                        {"enabled_updatable_config", "/dtv_mask_enabled"}};
        cfg["accumulate"] = {{"num_freq_per_n2k_frame", nf},
                             {"num_subintegrations_per_bin", nt},
                             {"packet_loss_is_scalar", true},
                             {"samples_per_data_set", N_F},
                             {"sub_integration_ntime", sub},
                             {"variance_mode", "EvenOddPosDef"},
                             {"input_order", "CHIMEBeamformer"},
                             {"in_buf", "corr"},
                             {"in_counts_buf", "counts"},
                             {"in_rficounts_buf", "rficounts"},
                             {"in_plcounts_buf", "plcounts"},
                             {"in_rfiframemask_buf", "framemask"},
                             {"in_dtv_gate_buf", "gate"},
                             {"out_buf", "vis"},
                             {"dtv_mask_enabled_updatable_config", "/dtv_mask_enabled"}};
        config.update_config(cfg);
        Telescope::instance(config);
        kotekan::configUpdater::instance().apply_config(config);
        first =
            Telescope::instance().to_seq(N2::current_system_time_ns() + 60'000'000'000) / N_F + 1;

        const auto gate_desc = kotekan::GenericNDArray::describe(kotekan::uint8, "dtv_gate",
                                                                 {nt, nf}, {"Tc", "F"}, {sub, 1});
        buf["rfi"]->ensure_frame_desc(
            kotekan::GenericNDArray::describe(kotekan::uint1x8, "RFImask", {N_F / 1024, nf, 128},
                                              {"T8hi128", "F", "T8lo128"}, {1024, 1, 8}));
        buf["stat"]->ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::uint64, "dtv_stat", {nf, 2}, {"F", "S"}, {1, 1}));
        buf["local_gate"]->ensure_frame_desc(gate_desc);
        buf["gate"]->ensure_frame_desc(gate_desc);
        buf["corr"]->ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::int32, "n2k_correlation", {nt, nf, 10, 16, 16, 2},
            {"Tc", "F", "DPhi", "DPlo1", "DPlo2", "C"}, {sub, 1, 16, 1, 1, 1}));
        buf["counts"]->ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::int32, "n2k_counts", {nt, nf, 1, 8, 8},
            {"Tc", "F", "D8Phi", "D8Plo1", "D8Plo2"}, {sub, 1, 64, 8, 8}));
        buf["rficounts"]->ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::int32, "RFImask_counts", {nt, nf}, {"Tc", "F"}, {sub, 1}));
        buf["plcounts"]->ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::int32, "pl_lost_counts_scalar", {nt, nf}, {"Tc", "F"}, {sub, 1}));
        buf["framemask"]->ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::uint8, "RFIFrameMask", {nt, nf}, {"Tc", "F"}, {sub, 1}));
        buf["vis"]->ensure_frame_desc(std::make_shared<kotekan::N2FrameDesc>(
            elements, 0, kotekan::N2FrameDesc::get_num_prod(elements, N2Layout::FullUpperTri),
            N2Layout::FullUpperTri));
        for (auto& b : owned)
            buffers.add_buffer(b->buffer_name, b.get());
        for (const auto* name :
             {"rfi", "stat", "corr", "counts", "rficounts", "plcounts", "framemask"})
            buf[name]->register_producer("test");
        buf["vis"]->register_consumer("test");
        auto makers = kotekan::StageFactoryRegistry::get_registered_stages();
        mask.reset(makers.at("DtvRfiMask")->create(config, "/mask", buffers));
        relay.reset(makers.at("DtvRelayReceiver")->create(config, "/relay", buffers));
        accumulate.reset(makers.at("N2Accumulate")->create(config, "/accumulate", buffers));
        for (auto* stage : {mask.get(), relay.get(), accumulate.get()})
            stage->start();
    }

    /// Stop the stages, so that the receiver writes its record.
    void stop() {
        for (auto& b : owned)
            b->send_shutdown_signal();
        for (auto* stage : {mask.get(), relay.get(), accumulate.get()}) {
            if (!stage)
                continue;
            stage->stop();
            stage->join();
            kotekan::prometheus::Metrics::instance().remove_stage_metrics(stage->get_unique_name());
        }
        mask.reset();
        relay.reset();
        accumulate.reset();
    }

    ~JointPipeline() {
        stop();
        remove_bundle(profiles);
        BOOST_CHECK_EQUAL(system(("rm -rf " + record_dir).c_str()), 0);
    }

    int64_t seq(int k) const {
        return (first + k) * N_F;
    }

    int64_t frame_ns(int k) const {
        return Telescope::instance().to_time_ns(seq(k));
    }

    /// DtvRfiMask's inputs for frame k: no RFI, and every statistic row keeps.
    void mask_frame(int k) {
        const int slot = k % 4;
        start_frame(buf["rfi"], slot, seq(k), 1024);
        std::memset(buf["rfi"]->frames[slot], 0xff, buf["rfi"]->frame_size);
        start_frame(buf["stat"], slot, seq(k), N_F);
        auto* pair = reinterpret_cast<uint64_t*>(buf["stat"]->frames[slot]);
        for (int f = 0; f < nf; ++f) {
            pair[2 * f] = 1;
            pair[2 * f + 1] = 1;
        }
        buf["rfi"]->mark_frame_full("test", slot);
        buf["stat"]->mark_frame_full("test", slot);
    }

    /// N2Accumulate's inputs for frame k: random visibilities, no loss and no RFI.
    void correlate_frame(int k) {
        const int slot = k % 4;
        std::mt19937 rng(k);
        std::uniform_int_distribution<int32_t> value(-1000, 1000);
        for (const auto* name : {"corr", "counts", "rficounts", "plcounts", "framemask"}) {
            auto meta = start_frame(buf[name], slot, seq(k), sub);
            if (std::string(name) == "framemask") {
                meta->set_rfi_frame_excision_enabled(true);
                meta->set_rfi_frame_excision_thresholds({{3.0f, 0.1f}});
            }
        }
        auto* c = reinterpret_cast<int32_t*>(buf["corr"]->frames[slot]);
        for (int i = 0; i < corr_size; ++i)
            c[i] = value(rng);
        auto* n = reinterpret_cast<int32_t*>(buf["counts"]->frames[slot]);
        for (int i = 0; i < counts_size; ++i)
            n[i] = sub;
        std::memset(buf["rficounts"]->frames[slot], 0, buf["rficounts"]->frame_size);
        std::memset(buf["plcounts"]->frames[slot], 0, buf["plcounts"]->frame_size);
        std::memset(buf["framemask"]->frames[slot], 1, buf["framemask"]->frame_size);
        for (const auto* name : {"corr", "counts", "rficounts", "plcounts", "framemask"})
            buf[name]->mark_frame_full("test", slot);
    }

    struct Output {
        N2MetadataFormat meta;
        bool zero; ///< every visibility is 0
    };

    /// The output frames of N2Accumulate's bin k, one per frequency in order.
    std::vector<Output> bin(int k) {
        std::vector<Output> out;
        for (int f = 0; f < nf; ++f) {
            const int slot = (k * nf + f) % 8;
            BOOST_REQUIRE(buf["vis"]->wait_for_full_frame("test", slot));
            N2FrameView view(buf["vis"], slot);
            bool zero = true;
            for (const auto& v : view.vis)
                zero = zero && v == N2::cfloat(0, 0);
            out.push_back({*get_N2_metadata(buf["vis"], slot), zero});
            buf["vis"]->mark_frame_empty("test", slot);
        }
        return out;
    }
};

} // namespace

BOOST_AUTO_TEST_CASE(remote_sister_unresolved_at_a_switch_with_n2_behind) {
    // On for frames 1 and 2, off from frame 3. Channel 29's pilot is remote and sends nothing,
    // so its sister bin 2870 waits in frames 1 and 2 until the switch has gone off.
    // N2Accumulate is one frame behind when the second switch is posted.
    JointPipeline p;
    post(true, p.frame_ns(1));
    p.mask_frame(0);
    p.mask_frame(1);
    p.correlate_frame(0);
    const auto bin0 = p.bin(0);
    post(false, p.frame_ns(3));
    p.mask_frame(2);
    p.mask_frame(3);
    std::vector<std::vector<JointPipeline::Output>> bins = {bin0};
    for (int k = 1; k < 4; ++k) {
        p.correlate_frame(k);
        bins.push_back(p.bin(k));
    }
    for (int k = 0; k < 4; ++k) {
        const bool on = k == 1 || k == 2;
        for (int f = 0; f < JointPipeline::nf; ++f) {
            const int freq = stage_freq[f];
            BOOST_TEST_CONTEXT("frame " << k << ", freq " << freq) {
                const auto& out = bins[k][f];
                BOOST_CHECK_EQUAL(out.meta.fpga_start_tick, p.seq(k));
                BOOST_CHECK_EQUAL(out.meta.n_dtv_mask_enabled_fpga_ticks, on ? N_F : 0);
                // 2870 is gated while on: nothing of it reaches the visibilities
                const bool gated = on && freq == 2870;
                BOOST_CHECK_EQUAL(out.meta.n_valid_fpga_ticks, gated ? 0 : N_F);
                BOOST_CHECK_EQUAL(out.zero, gated);
            }
        }
    }
    p.stop();
    const auto rec = read_record(p.record_dir + "/joint_" + std::to_string(p.seq(0)) + ".npz");
    BOOST_CHECK(rec["seq"] == nlohmann::json({p.seq(0), p.seq(1), p.seq(2), p.seq(3)}));
    BOOST_CHECK(rec["codes"]
                == nlohmann::json({{OFF, OFF, OFF, NOT_RELAYED},
                                   {KEPT, KEPT, TIMEOUT | X, NOT_RELAYED},
                                   {KEPT, KEPT, TIMEOUT | X, NOT_RELAYED},
                                   {OFF, OFF, OFF, NOT_RELAYED}}));
}

#endif // WITH_SSL
