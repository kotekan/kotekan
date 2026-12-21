#include "basebandApiManager.hpp"

#include "Telescope.hpp"              // for Telescope
#include "basebandReadoutManager.hpp" // for basebandDumpStatus, basebandReadoutManager, baseba...
#include "kotekanLogging.hpp"         // for DEBUG_NON_OO, INFO_NON_OO, WARN_NON_OO
#include "prometheusMetrics.hpp"      // for Metrics, Counter
#include "restServer.hpp"             // for connectionInstance, HTTP_RESPONSE, restServer
#include "visUtil.hpp"                // for ts_to_double

#include "fmt.hpp" // for compile_string_to_view, format, fmt

#include <algorithm>   // for max, min
#include <chrono>      // for duration_cast, system_clock, duration, milliseconds
#include <ctime>       // for localtime_r, time_t, tm, timespec
#include <exception>   // for exception
#include <functional>  // for bind, _1, function
#include <iomanip>     // for operator<<, put_time
#include <json.hpp>    // for json_ref, json, basic_json
#include <memory>      // for shared_ptr, unique_ptr, __shared_ptr_access
#include <optional>    // for optional, nullopt
#include <set>         // for set
#include <sstream>     // for basic_ostream, basic_ostringstream, ostringstream
#include <stdexcept>   // for invalid_argument
#include <string>      // for basic_string, char_traits, operator<, to_string
#include <type_traits> // for enable_if<>::type  // IWYU pragma: keep
#include <utility>     // for pair
#include <vector>      // for vector

using nlohmann::json;


// Conversion of std::chrono::system_clock::time_point to JSON
namespace std {
namespace chrono {
void to_json(nlohmann::json& j, const system_clock::time_point& t) {
    std::time_t t_c = std::chrono::system_clock::to_time_t(t);
    std::tm t_tm;
    localtime_r(&t_c, &t_tm);
    std::ostringstream out;
    out << std::put_time(&t_tm, "%FT%T.")
        << std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch()).count()
               % 1000
        << std::put_time(&t_tm, "%z");
    j = out.str();
}
} // namespace chrono
} // namespace std

namespace kotekan {

// clang-format off
basebandReadoutManager&
basebandApiManager::basebandReadoutRegistry::operator[](const uint32_t& key) { // clang-format on
    return readout_map[key];
}

std::unique_lock<std::mutex> basebandApiManager::basebandReadoutRegistry::lock() {
    return std::unique_lock<std::mutex>(map_lock);
}

basebandApiManager::basebandReadoutRegistry::iterator
basebandApiManager::basebandReadoutRegistry::begin() noexcept {
    return readout_map.begin();
}

basebandApiManager::basebandReadoutRegistry::iterator
basebandApiManager::basebandReadoutRegistry::end() noexcept {
    return readout_map.end();
}

void to_json(json& j, const basebandDumpStatus& d) {
    j = json{{"file_name", d.request.file_name},
             {"total", d.bytes_total},
             {"remaining", d.bytes_remaining},
             {"received", d.request.received}};

    switch (d.state) {
        case basebandDumpStatus::State::WAITING:
            j["status"] = "waiting";
            break;
        case basebandDumpStatus::State::INPROGRESS:
            j["status"] = "inprogress";
            break;
        case basebandDumpStatus::State::DONE:
            j["status"] = "done";
            break;
        case basebandDumpStatus::State::ERROR:
            j["status"] = "error";
            j["reason"] = d.reason;
            break;
        default:
            j["status"] = "error";
            j["reason"] = "Internal: Unknown status code";
    }

    if (d.started) {
        j["started"] = *d.started;
    }

    if (d.finished) {
        j["finished"] = *d.finished;
    }
}

basebandApiManager::basebandApiManager() :
    // clang-format off
    request_counter(
        prometheus::Metrics::instance()
        .add_counter("kotekan_baseband_requests_total", "baseband")
        ) // clang-format on
{}

basebandApiManager& basebandApiManager::instance() {
    static basebandApiManager _instance;
    return _instance;
}

void basebandApiManager::register_with_server(restServer* rest_server,
                                              std::function<bool()> is_running) {
    using namespace std::placeholders;
    rest_server->register_get_callback(
        "/baseband", std::bind(&basebandApiManager::status_callback_all, this, _1));
    rest_server->register_post_callback(
        "/baseband", [this, is_running](connectionInstance& conn, json& request) {
            if (is_running && !is_running()) {
                conn.send_error("kotekan is not running", HTTP_RESPONSE::SERVICE_UNAVAILABLE);
                return;
            }
            handle_request_callback(conn, request);
        });
}

void basebandApiManager::status_callback_all(connectionInstance& conn) {
    std::map<std::string, std::vector<json>> event_readout_status;

    // Check if there is query arg "?event_id=<event_id>"
    auto query_args = conn.get_query();
    if (query_args.find("event_id") != query_args.end()) {
        uint64_t event_id;
        try {
            event_id = std::stoul(query_args["event_id"]);
        } catch (const std::exception& e) {
            WARN_NON_OO("Got bad event_id, error: {:s}", e.what());
            conn.send_empty_reply(HTTP_RESPONSE::BAD_REQUEST);
            return;
        }
        // This will call conn so we don't need to reply after this call.
        status_callback_single_event(event_id, conn);
        return;
    }

    // If there isn't an event_id given, then return all the events
    auto registry_lock = readout_registry.lock();
    for (auto& element : readout_registry) {
        uint32_t freq_id = element.first;
        auto& readout_manager = element.second;

        for (auto event : readout_manager.all()) {
            json j(event);
            j["freq_id"] = freq_id;
            event_readout_status[std::to_string(event.request.event_id)].push_back(j);
        }
    }
    conn.send_json_reply(json(event_readout_status));
}


void basebandApiManager::status_callback_single_event(const uint64_t event_id,
                                                      connectionInstance& conn) {
    std::vector<json> event_status;

    auto registry_lock = readout_registry.lock();
    for (auto& element : readout_registry) {
        uint32_t freq_id = element.first;
        auto& readout_manager = element.second;

        auto event = readout_manager.find(event_id);
        if (event) {
            json j(*event);
            j["freq_id"] = freq_id;
            event_status.push_back(j);
        }
    }

    if (event_status.empty()) {
        conn.send_empty_reply(HTTP_RESPONSE::NOT_FOUND);
    } else {
        conn.send_json_reply(json(event_status));
    }
}

basebandApiManager::basebandSlice
basebandApiManager::translate_trigger(const int64_t fpga_time0, const int64_t fpga_width,
                                      const double dm, const double dm_error,
                                      const uint32_t freq_id, const double ref_freq_hz) {

    auto& tel = Telescope::instance();
    const double freq = tel.to_freq_MHz(freq_id) * 1e6;
    const double fpga_frame_rate = 1.0 / ts_to_double(tel.seq_length());

    const double freq_inv_sq_diff = (1. / (freq * freq) - 1. / (ref_freq_hz * ref_freq_hz));
    double min_delay = K_DM * (dm - dm_error) * freq_inv_sq_diff;
    double max_delay = K_DM * (dm + dm_error) * freq_inv_sq_diff;
    DEBUG_NON_OO("min DM delay: {:f}, max DM delay, {:f}", min_delay, max_delay);

    int64_t min_delay_fpga = round(min_delay * fpga_frame_rate);
    int64_t max_delay_fpga = round(max_delay * fpga_frame_rate);

    // The delay is negative above the reference frequency and positive below it, so either
    // DM bound can be the one that arrives first.
    const int64_t first_delay_fpga = std::min(min_delay_fpga, max_delay_fpga);
    const int64_t last_delay_fpga = std::max(min_delay_fpga, max_delay_fpga);

    return {fpga_time0 >= 0 ? fpga_time0 + first_delay_fpga : fpga_time0,
            fpga_width + (last_delay_fpga - first_delay_fpga)};
}


void basebandApiManager::handle_request_callback(connectionInstance& conn, json& request) {
    auto now = std::chrono::system_clock::now();
    auto& tel = Telescope::instance();
    try {
        uint64_t event_id = request["event_id"];
        int64_t start_unix_seconds = request["start_unix_seconds"];

        int64_t start_fpga;
        if (start_unix_seconds >= 0) {
            int64_t start_unix_nano = request["start_unix_nano"];
            struct timespec ts = {start_unix_seconds, start_unix_nano};
            start_fpga = tel.to_seq(ts);
        } else {
            start_fpga = -1;
        }

        int64_t duration_nano = request["duration_nano"];
        int64_t duration_fpga = duration_nano / tel.seq_length_nsec();

        std::string file_path = request["file_path"];
        // Ensure there is no trailing slash
        while (file_path.back() == '/') {
            file_path.pop_back();
        }
        const double dm = request["dm"];
        const double dm_error = request["dm_error"];
        // Checked before any frequency is queued, so a bad list queues nothing
        auto freq_ids = requested_freq_ids(request);

        json response = json::object({});
        auto registry_lock = readout_registry.lock();
        if (freq_ids)
            freq_ids = whole_stages(*freq_ids, stage_freq_ids);
        for (auto& element : readout_registry) {
            const uint32_t freq_id = element.first;
            if (freq_ids && freq_ids->count(freq_id) == 0)
                continue;
            auto& readout_entry = element.second;

            const std::string readout_file_name =
                fmt::format(fmt("baseband_{:d}_{:d}.h5"), event_id, freq_id);

            const auto readout_slice =
                translate_trigger(start_fpga, duration_fpga, dm, dm_error, freq_id);
            readout_entry.add({event_id, readout_slice.start_fpga, readout_slice.length_fpga,
                               file_path, readout_file_name, now});
            response[std::to_string(freq_id)] = json{{"file_name", readout_file_name},
                                                     {"start_fpga", readout_slice.start_fpga},
                                                     {"length_fpga", readout_slice.length_fpga}};
        }

        request_counter.inc();

        conn.send_json_reply(response);
    } catch (const std::exception& ex) {
        INFO_NON_OO("Bad baseband request: {:s}", ex.what());
        conn.send_empty_reply(HTTP_RESPONSE::BAD_REQUEST);
    }
}


std::optional<std::set<uint32_t>>
basebandApiManager::requested_freq_ids(const nlohmann::json& request) {
    const auto it = request.find("freq_ids");
    if (it == request.end())
        return std::nullopt;
    if (!it->is_array())
        throw std::invalid_argument("freq_ids must be a list of frequency indexes");
    std::set<uint32_t> freq_ids;
    for (const auto& f : *it) {
        // Parsed JSON stores a non-negative integer as unsigned, a json built in code as signed
        const bool is_index =
            f.is_number_unsigned()
                ? f.get<uint64_t>() <= UINT32_MAX
                : f.is_number_integer() && f.get<int64_t>() >= 0 && f.get<int64_t>() <= UINT32_MAX;
        if (!is_index)
            throw std::invalid_argument("freq_ids must hold frequency indexes");
        freq_ids.insert(f.get<uint32_t>());
    }
    return freq_ids;
}


std::set<uint32_t>
basebandApiManager::whole_stages(const std::set<uint32_t>& listed,
                                 const std::map<uint32_t, std::vector<uint32_t>>& stage_freq_ids) {
    std::set<uint32_t> freq_ids;
    for (uint32_t freq_id : listed) {
        const auto it = stage_freq_ids.find(freq_id);
        if (it != stage_freq_ids.end())
            freq_ids.insert(it->second.begin(), it->second.end());
    }
    return freq_ids;
}


std::vector<basebandReadoutManager*>
basebandApiManager::register_readout_stage(const std::vector<uint32_t>& freq_ids) {
    std::vector<basebandReadoutManager*> mgrs;
    auto registry_lock = readout_registry.lock();
    for (uint32_t freq_id : freq_ids) {
        mgrs.push_back(&readout_registry[freq_id]);
        stage_freq_ids[freq_id] = freq_ids;
    }
    return mgrs;
}

} // namespace kotekan
