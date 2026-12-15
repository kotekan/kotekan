#define BOOST_TEST_MODULE "test_log_buffer"

#include "errors.h"           // for INFO_F, MAX_LOG_MSG_LEN
#include "kotekanLogging.hpp" // for INFO_NON_OO
#include "logBuffer.h"        // for log_buffer_append, set_log_buffer, get_log_buffer

#include <boost/test/included/unit_test.hpp>
#include <string>   // for string, to_string
#include <syslog.h> // for LOG_INFO
#include <thread>   // for thread

using kotekan::get_log_buffer;
using kotekan::log_buffer_append;
using kotekan::set_log_buffer;

BOOST_AUTO_TEST_CASE(off_keeps_nothing) {
    set_log_buffer(false);
    log_buffer_append(LOG_INFO, "", "dropped");
    BOOST_CHECK(get_log_buffer().empty());
}

BOOST_AUTO_TEST_CASE(keeps_the_last_lines) {
    set_log_buffer(true);
    for (int i = 0; i < LOG_BUFFER_LINES + 5; ++i)
        log_buffer_append(LOG_INFO, "", std::to_string(i));
    auto lines = get_log_buffer();
    BOOST_REQUIRE_EQUAL(lines.size(), size_t(LOG_BUFFER_LINES));
    BOOST_CHECK_EQUAL(lines.front()["msg"].get<std::string>(), "5");
    BOOST_CHECK_EQUAL(lines.back()["msg"].get<std::string>(), std::to_string(LOG_BUFFER_LINES + 4));
    BOOST_CHECK_EQUAL(lines.front()["level"].get<std::string>(), "INFO");
    set_log_buffer(false);
}

BOOST_AUTO_TEST_CASE(joins_prefix_and_cuts_long_lines) {
    const std::string long_text(64 * 1024, 'x');
    set_log_buffer(true);
    log_buffer_append(LOG_INFO, "p", "m");
    log_buffer_append(LOG_INFO, "", long_text);
    log_buffer_append(LOG_INFO, "p", long_text);
    log_buffer_append(LOG_INFO, std::string(MAX_LOG_MSG_LEN - 1, 'p'), "m");
    log_buffer_append(LOG_INFO, long_text, "m");
    auto lines = get_log_buffer();
    BOOST_REQUIRE_EQUAL(lines.size(), 5u);
    BOOST_CHECK_EQUAL(lines[0]["msg"].get<std::string>(), "p: m");
    BOOST_CHECK_EQUAL(lines[1]["msg"].get<std::string>(), long_text.substr(0, MAX_LOG_MSG_LEN));
    BOOST_CHECK_EQUAL(lines[2]["msg"].get<std::string>(),
                      "p: " + long_text.substr(0, MAX_LOG_MSG_LEN - 3));
    BOOST_CHECK_EQUAL(lines[3]["msg"].get<std::string>(),
                      std::string(MAX_LOG_MSG_LEN - 1, 'p') + ":");
    BOOST_CHECK_EQUAL(lines[4]["msg"].get<std::string>(), long_text.substr(0, MAX_LOG_MSG_LEN));
    set_log_buffer(false);
}

BOOST_AUTO_TEST_CASE(concurrent_writers) {
    set_log_buffer(true);
    std::thread writers[4];
    for (auto& writer : writers)
        writer = std::thread([] {
            for (int i = 0; i < LOG_BUFFER_LINES; ++i)
                log_buffer_append(LOG_INFO, "", "test");
        });
    for (auto& writer : writers)
        writer.join();
    const auto lines = get_log_buffer();
    BOOST_REQUIRE_EQUAL(lines.size(), size_t(LOG_BUFFER_LINES));
    for (size_t i = 1; i < lines.size(); ++i)
        BOOST_CHECK_LE(lines[i - 1]["time"].get<double>(), lines[i]["time"].get<double>());
    set_log_buffer(false);
}

BOOST_AUTO_TEST_CASE(records_logging_macros) {
    set_log_buffer(true);
    INFO_NON_OO("from the macro {:d}", 7);
    INFO_F("from C %s %d", "macro", 8);
    auto lines = get_log_buffer();
    BOOST_REQUIRE_EQUAL(lines.size(), 2u);
    BOOST_CHECK_EQUAL(lines[0]["msg"].get<std::string>(), "from the macro 7");
    BOOST_CHECK_EQUAL(lines[1]["msg"].get<std::string>(), "from C macro 8");
    set_log_buffer(false);
}

BOOST_AUTO_TEST_CASE(set_drops_kept_lines) {
    set_log_buffer(true);
    log_buffer_append(LOG_INFO, "", "old");
    set_log_buffer(true);
    BOOST_CHECK(get_log_buffer().empty());
    log_buffer_append(LOG_INFO, "", "new");
    set_log_buffer(false);
    BOOST_CHECK(get_log_buffer().empty());
}
