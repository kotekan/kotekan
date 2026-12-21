#define BOOST_TEST_MODULE "test_ICETelescope"

#include "Config.hpp"                // for Config
#include "ICETelescope.hpp"          // for ice_encode_stream_id
#include "Telescope.hpp"             // for Telescope, freq_id_t, stream_t
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp>
#include <set> // for set

using kotekan::Config;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

/// One crate of 16 ICEBoards: 1024 frequencies, 8 per stream
static const Telescope& get_telescope(bool scrambled_freq_order) {
    json json_config = {
        {"type", "config"},
        {"log_level", "info"},
        {"num_polarizations", 2},
        {"num_dishes", 128},
        {"num_local_freq", 8},
        {"telescope", {{"name", "ICETelescope"}, {"scrambled_freq_order", scrambled_freq_order}}}};
    Config conf;
    conf.update_config(json_config);
    return Telescope::instance(conf);
}

static stream_t get_stream(uint8_t slot, uint8_t link) {
    return ice_encode_stream_id({link, slot, 0, 0});
}

BOOST_AUTO_TEST_CASE(_to_freq_id) {
    const Telescope& tel = get_telescope(false);

    for (uint32_t slot = 0; slot < 16; slot++)
        for (uint32_t link = 0; link < 8; link++)
            for (uint32_t ind = 0; ind < 8; ind++)
                BOOST_CHECK_EQUAL(tel.to_freq_id(get_stream(slot, link), ind),
                                  slot + 16 * link + 128 * ind);
}

BOOST_AUTO_TEST_CASE(_to_freq_id_scrambled) {
    const Telescope& tel = get_telescope(true);

    // The F-engine sends the bins in the order 0, 512, 1, 513, ..., and slot s of link 0 has
    // the first frequency at position s
    BOOST_CHECK_EQUAL(tel.to_freq_id(get_stream(0, 0), 0), 0);
    BOOST_CHECK_EQUAL(tel.to_freq_id(get_stream(1, 0), 0), 512);
    BOOST_CHECK_EQUAL(tel.to_freq_id(get_stream(2, 0), 0), 1);
    BOOST_CHECK_EQUAL(tel.to_freq_id(get_stream(3, 0), 0), 513);
    BOOST_CHECK_EQUAL(tel.to_freq_id(get_stream(14, 7), 7), 511);
    BOOST_CHECK_EQUAL(tel.to_freq_id(get_stream(15, 7), 7), 1023);

    // Every frequency is sent once
    std::set<freq_id_t> freq_ids;
    for (uint32_t slot = 0; slot < 16; slot++)
        for (uint32_t link = 0; link < 8; link++)
            for (uint32_t ind = 0; ind < 8; ind++)
                freq_ids.insert(tel.to_freq_id(get_stream(slot, link), ind));
    BOOST_CHECK_EQUAL(freq_ids.size(), tel.num_freq());
    BOOST_CHECK_EQUAL(*freq_ids.rbegin(), tel.num_freq() - 1);
}
