#define BOOST_TEST_MODULE "test_baseband_request_freq_ids"

#include "basebandApiManager.hpp"

#include "json.hpp"

#include <boost/test/included/unit_test.hpp>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

using kotekan::basebandApiManager;
using nlohmann::json;

BOOST_AUTO_TEST_CASE(no_list_dumps_every_frequency) {
    const json request = {{"event_id", 1}, {"duration_nano", 460000000}};
    BOOST_CHECK(!basebandApiManager::requested_freq_ids(request).has_value());
}

BOOST_AUTO_TEST_CASE(list_names_the_frequencies) {
    const json request = {{"event_id", 1}, {"freq_ids", {844, 813, 614, 844}}};
    const auto freq_ids = basebandApiManager::requested_freq_ids(request);
    BOOST_REQUIRE(freq_ids.has_value());
    BOOST_CHECK(*freq_ids == std::set<uint32_t>({614, 813, 844}));
}

BOOST_AUTO_TEST_CASE(empty_list_dumps_nothing) {
    const json request = {{"event_id", 1}, {"freq_ids", json::array()}};
    const auto freq_ids = basebandApiManager::requested_freq_ids(request);
    BOOST_REQUIRE(freq_ids.has_value());
    BOOST_CHECK(freq_ids->empty());
}

BOOST_AUTO_TEST_CASE(bad_lists_are_rejected) {
    BOOST_CHECK_THROW(basebandApiManager::requested_freq_ids({{"freq_ids", 844}}),
                      std::invalid_argument);
    BOOST_CHECK_THROW(basebandApiManager::requested_freq_ids({{"freq_ids", {844, -1}}}),
                      std::invalid_argument);
    BOOST_CHECK_THROW(basebandApiManager::requested_freq_ids({{"freq_ids", {"844"}}}),
                      std::invalid_argument);
    BOOST_CHECK_THROW(basebandApiManager::requested_freq_ids({{"freq_ids", {844.5}}}),
                      std::invalid_argument);
    BOOST_CHECK_THROW(basebandApiManager::requested_freq_ids({{"freq_ids", {4294967296ULL}}}),
                      std::invalid_argument);
}

// The parsed form a REST request takes, rather than a json literal
BOOST_AUTO_TEST_CASE(parsed_request) {
    const auto request = json::parse(R"({"event_id": 7, "freq_ids": [813, 614]})");
    const auto freq_ids = basebandApiManager::requested_freq_ids(request);
    BOOST_REQUIRE(freq_ids.has_value());
    BOOST_CHECK(*freq_ids == std::set<uint32_t>({614, 813}));
}

// A stage takes one request from each of its frequencies in turn: a listed frequency brings
// the rest of its stage, and a frequency not held here is dropped
BOOST_AUTO_TEST_CASE(listed_frequencies_widen_to_whole_stages) {
    const std::map<uint32_t, std::vector<uint32_t>> stages = {
        {10, {10, 11}},     {11, {10, 11}},     {20, {20}},
        {30, {30, 31, 32}}, {31, {30, 31, 32}}, {32, {30, 31, 32}}};
    BOOST_CHECK(basebandApiManager::whole_stages({11}, stages) == std::set<uint32_t>({10, 11}));
    BOOST_CHECK(basebandApiManager::whole_stages({20, 32}, stages)
                == std::set<uint32_t>({20, 30, 31, 32}));
    BOOST_CHECK(basebandApiManager::whole_stages({99}, stages).empty());
    BOOST_CHECK(basebandApiManager::whole_stages({}, stages).empty());
}
