#include "bufferGains.hpp"

#include "NDArray.hpp"      // for NDArray, GenericNDArray
#include "StageFactory.hpp" // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"
#include "chordMetadata.hpp"  // for get_chord_metadata, chordMetadata
#include "configUpdater.hpp"  // for configUpdater
#include "kotekanLogging.hpp" // for FATAL_ERROR, INFO, WARN
#include "visUtil.hpp"

#include "fmt.hpp"      // for format, fmt
#include "jsonUtil.hpp" // for json_base64_to_array

#include <algorithm> // for all_of, copy_n, fill, max, min
#include <chrono>    // for milliseconds
#include <cmath>     // for isfinite
#include <condition_variable>
#include <deque>
#include <exception>  // for exception
#include <functional> // for bind, placeholders
#include <limits>     // for numeric_limits
#include <map>
#include <memory> // for shared_ptr
#include <mutex>
#include <stdexcept> // for invalid_argument
#include <utility>   // for move

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::configUpdater;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(bufferGains);


// A revision is decoded once and read by each NUMA-local writer in its own frequency order.
struct gainUpdate {
    std::string update_id;
    std::map<int, size_t> row;
    std::vector<std::complex<float>> gain;
    uint64_t seq = 0;
    bool timed = false;
    nlohmann::json block;
    uint64_t ticket = 0;
};

/// One schedule per gains endpoint. The active prefix is also the delivery log for
/// the ring writers. Only the future suffix can be reordered by a POST.
class gainSchedule {
public:
    using Revision = std::shared_ptr<const gainUpdate>;

    gainSchedule(const nlohmann::json& initial, int pol, int dishes, int depth) :
        num_pol(pol), num_dishes(dishes), num_elements(size_t(pol) * dishes), max_updates(depth),
        capacity(depth) {
        if (depth <= 0)
            throw std::runtime_error("gain_queue_size must be positive");
        try {
            auto first = parse_update(initial, true);
            queue.push_back(std::move(first));
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Invalid initial gains: ") + e.what());
        }
    }

    void attach(Buffer* out, int pol, int dishes, int depth,
                kotekan::prometheus::Counter& invalid) {
        if (pol != num_pol || dishes != num_dishes || depth != max_updates)
            throw std::runtime_error("Incompatible gain layouts or queue sizes on one endpoint");
        // An ahead-of-time phase reader can run before the N2 reader has even
        // taken the initial frame. The writer must have room for the entire queue.
        capacity = std::min(capacity, size_t(std::max(1, out->num_frames - 1)));
        auto& domain = domains[out];
        domain.invalid = &invalid;
    }

    void post(kotekan::connectionInstance& con, const nlohmann::json& data);
    nlohmann::json status() const;
    nlohmann::json snapshot() const;
    void set_frequencies(Buffer* out, const std::vector<int>& freq);
    Revision take(Buffer* out, const std::atomic_bool& stop);
    uint64_t reserve(uint64_t seq);

private:
    struct Domain {
        std::vector<int> freq;
        kotekan::prometheus::Counter* invalid = nullptr;
        uint64_t written = 0;
    };

    const int num_pol, num_dishes;
    const size_t num_elements;
    const int max_updates;
    size_t capacity;
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::map<Buffer*, Domain> domains;
    std::vector<std::shared_ptr<gainUpdate>> pending;
    std::deque<Revision> queue;
    // [0, active) can be written to each ring. Reader and writer counts are
    // absolute, so erasing a shared prefix never changes the next frame to take.
    size_t active = 1;
    uint64_t retired = 0;
    // First sample strictly after all frame starts already claimed by a reader.
    uint64_t next_seq = 0;
    uint64_t next_ticket = 1;
    std::vector<nlohmann::json> results;

    std::shared_ptr<gainUpdate> parse_update(const nlohmann::json& json, bool initial) const;
    std::string validate(const gainUpdate& update) const;
    void insert(std::shared_ptr<gainUpdate> update);
    void reject(const std::string& reason);
};

std::shared_ptr<gainUpdate> gainSchedule::parse_update(const nlohmann::json& json,
                                                       bool initial) const {
    auto parsed = std::make_shared<gainUpdate>();
    auto& update = *parsed;
    update.block = json;
    update.block["kotekan_update_endpoint"] = "json";
    if (json.contains("start_time")) {
        const double time = json.at("start_time").get<double>();
        if (!std::isfinite(time) || time < 0
            || time >= std::numeric_limits<int64_t>::max() / 1000000000)
            throw std::invalid_argument("Invalid gain start_time");
        if (!initial && time > 0) {
            const Telescope& tel = Telescope::instance();
            if (!tel.gps_time_enabled())
                throw std::invalid_argument("Scheduled gains require GPS time");
            update.timed = true;
            if (time > ts_to_double(tel.to_time(0))) {
                update.seq = tel.to_seq(double_to_ts(time));
                // to_seq rounds down. Never apply a solution before its start time.
                if (ts_to_double(tel.to_time(update.seq)) < time)
                    ++update.seq;
            }
        }
    }
    if (json.contains("update_id")) {
        if (!json.at("update_id").is_string())
            throw std::invalid_argument("bad value 'update_id': " + json.at("update_id").dump());
        update.update_id = json.at("update_id").get<std::string>();
    }

    const nlohmann::json& gain = json.at("gain");
    if (!gain.is_object())
        throw std::invalid_argument("'gain' must be an object, not " + gain.dump());
    if (gain.empty())
        return parsed;

    const auto& freq_id = json.at("freq_id");
    if (!freq_id.is_array() || freq_id.empty())
        throw std::invalid_argument("'freq_id' must be a non-empty array for posted gains");
    for (const auto& id : freq_id) {
        if (!id.is_number_integer() || id < 0 || id > std::numeric_limits<int>::max())
            throw std::invalid_argument("Invalid frequency id: " + id.dump());
        if (!update.row.emplace(id.get<int>(), update.row.size()).second)
            throw std::invalid_argument("Duplicate frequency id: " + id.dump());
    }
    if (gain.at("dtype") != "complex64")
        throw std::invalid_argument("'gain' dtype must be \"complex64\", not "
                                    + gain.at("dtype").dump());
    if (gain.contains("encoding") && gain.at("encoding") != "base64")
        throw std::invalid_argument("'gain' encoding must be \"base64\", not "
                                    + gain.at("encoding").dump());
    const auto& shape = gain.at("shape");
    if (!shape.is_array() || shape.size() != 2 || !shape[0].is_number_integer()
        || !shape[1].is_number_integer() || shape[0] != update.row.size()
        || shape[1] != num_elements)
        throw std::invalid_argument(
            fmt::format(fmt("'gain' shape must be [{:d}, {:d}] (freq_id length, num_elements), "
                            "not {:s}"),
                        update.row.size(), num_elements, shape.dump()));
    update.gain = json_base64_to_array<std::complex<float>>(gain).first;
    for (const std::complex<float>& g : update.gain)
        if (!std::isfinite(g.real()) || !std::isfinite(g.imag()))
            throw std::invalid_argument("'gain' holds a value that is not finite");
    return parsed;
}

std::string gainSchedule::validate(const gainUpdate& update) const {
    if (!update.gain.empty()) {
        for (const auto& item : domains) {
            for (const int f : item.second.freq) {
                if (!update.row.count(f))
                    return item.first->buffer_name + " requires frequency id " + std::to_string(f);
            }
        }
    }
    if (update.timed) {
        if (update.seq < next_seq)
            return "Gain start_time has already passed";
        for (const auto& other : queue)
            if (other->timed && other->seq == update.seq)
                return "Duplicate gain start_time";
    }
    return {};
}

void gainSchedule::reject(const std::string& reason) {
    WARN_NON_OO("Rejecting gains update: {:s}", reason);
    for (const auto& item : domains)
        item.second.invalid->inc();
}

// All domains have validated the candidate. Only the first reader to reach a
// scheduled change makes it available to the writers, so a new POST can still
// insert an earlier change ahead of any future one.
void gainSchedule::insert(std::shared_ptr<gainUpdate> update) {
    if (update->timed) {
        auto it = queue.begin() + active;
        while (it != queue.end() && (*it)->seq < update->seq)
            ++it;
        queue.insert(it, std::move(update));
    } else {
        update->seq = next_seq;
        if (next_seq == 0 && std::all_of(domains.begin(), domains.end(), [](const auto& d) {
                return d.second.written == 0;
            })) {
            queue.front() = std::move(update);
        } else {
            queue.insert(queue.begin() + active, std::move(update));
            ++active;
        }
    }
    changed.notify_all();
}

void gainSchedule::post(kotekan::connectionInstance& con, const nlohmann::json& data) {
    using kotekan::HTTP_RESPONSE;
    std::shared_ptr<gainUpdate> update;
    try {
        update = parse_update(data, false);
    } catch (const std::exception& e) {
        reject(e.what());
        con.send_error("Malformed gain update", HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    std::unique_lock<std::mutex> lock(mutex);
    auto error = validate(*update);
    if (!error.empty()) {
        lock.unlock();
        reject(error);
        con.send_error(error, HTTP_RESPONSE::BAD_REQUEST);
        return;
    }

    // A ring frame remains full until every consumer releases it. Keep the
    // last solution used by the slowest reader and all later solutions.
    if (active > 1) {
        uint64_t oldest = retired + active;
        for (const auto& item : domains) {
            // Read arrivals first. A concurrent write can only underestimate
            // the number released, so at worst this POST finds the queue full.
            const auto arrived = item.first->get_frames_arrived();
            const uint64_t full = item.first->get_num_full_frames();
            oldest = std::min(oldest, arrived - std::min(arrived, full));
        }
        while (retired + 1 < oldest) {
            queue.pop_front();
            ++retired;
            --active;
        }
    }
    if (queue.size() - 1 + pending.size() >= capacity) {
        lock.unlock();
        con.send_error("Gain queue full", HTTP_RESPONSE::SERVICE_UNAVAILABLE);
        return;
    }
    for (const auto& item : domains) {
        if (item.second.freq.empty()) {
            uint64_t ticket = next_ticket++;
            update->ticket = ticket;
            pending.push_back(std::move(update));
            lock.unlock();
            con.send_json_reply({{"request_id", ticket}, {"state", "pending"}},
                                HTTP_RESPONSE::ACCEPTED);
            return;
        }
    }
    insert(std::move(update));
    lock.unlock();
    con.send_empty_reply(HTTP_RESPONSE::OK);
}

void gainSchedule::set_frequencies(Buffer* out, const std::vector<int>& freq) {
    std::lock_guard<std::mutex> lock(mutex);
    auto& domain = domains.at(out);
    domain.freq = freq;
    if (out->num_frames < 2 && out->get_num_consumers() > 1)
        FATAL_ERROR_NON_OO("A gain buffer with multiple readers needs at least two frames");

    const auto error = validate(*queue.front());
    if (!error.empty())
        FATAL_ERROR_NON_OO("Invalid initial gains: {:s}", error);
    for (const auto& item : domains)
        if (item.second.freq.empty())
            return;

    for (auto& update : pending) {
        const auto reason = validate(*update);
        results.push_back({{"request_id", update->ticket},
                           {"update_id", update->update_id},
                           {"state", reason.empty() ? "accepted" : "rejected"},
                           {"reason", reason}});
        if (reason.empty())
            insert(std::move(update));
        else
            reject(reason);
    }
    pending.clear();
}

nlohmann::json gainSchedule::status() const {
    std::lock_guard<std::mutex> lock(mutex);
    nlohmann::json requests = results;
    for (const auto& update : pending)
        requests.push_back({{"request_id", update->ticket},
                            {"update_id", update->update_id},
                            {"state", "pending"}});
    nlohmann::json future = nlohmann::json::array();
    for (size_t i = active; i < queue.size(); ++i)
        future.push_back({{"update_id", queue[i]->update_id}, {"fpga_seq_num", queue[i]->seq}});
    return {{"active", queue[active - 1]->update_id},
            {"capacity", capacity},
            {"scheduled", std::move(future)},
            {"requests", std::move(requests)}};
}

nlohmann::json gainSchedule::snapshot() const {
    Revision current;
    {
        std::lock_guard<std::mutex> lock(mutex);
        current = queue[active - 1];
    }
    return current->block;
}

gainSchedule::Revision gainSchedule::take(Buffer* out, const std::atomic_bool& stop) {
    std::unique_lock<std::mutex> lock(mutex);
    auto& written = domains.at(out).written;
    while (!stop && written == retired + active)
        changed.wait_for(lock, std::chrono::milliseconds(100));
    if (stop)
        return {};
    const auto revision = queue.at(written - retired);
    ++written;
    return revision;
}

uint64_t gainSchedule::reserve(uint64_t seq) {
    std::lock_guard<std::mutex> lock(mutex);
    next_seq = std::max(next_seq, seq + 1);
    const size_t previous = active;
    while (active < queue.size() && queue[active]->seq <= seq)
        ++active;
    if (active != previous)
        changed.notify_all();
    size_t due = active;
    while (due > 1 && queue[due - 1]->seq > seq)
        --due;
    return retired + due;
}

bufferGains::bufferGains(Config& config, const std::string& unique_name,
                         bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&bufferGains::main_thread, this)),
    updates_counter(
        Metrics::instance().add_counter("kotekan_buffergains_update_count", unique_name)),
    invalid_updates_counter(
        Metrics::instance().add_counter("kotekan_buffergains_invalid_update_count", unique_name)) {

    num_local_freq = config.get<int>(unique_name, "num_local_freq");
    num_polarizations = config.get<int>(unique_name, "num_polarizations");
    num_dishes = config.get<int>(unique_name, "num_dishes");
    if (num_local_freq <= 0 || num_polarizations <= 0 || num_dishes <= 0)
        FATAL_ERROR("num_local_freq ({:d}), num_polarizations ({:d}) and num_dishes ({:d}) must "
                    "be positive",
                    num_local_freq, num_polarizations, num_dishes);
    num_elements = size_t(num_polarizations) * size_t(num_dishes);

    const std::vector<float> default_gains =
        config.get_default<std::vector<float>>(unique_name, "default_gains", {1.0f, 0.0f});
    if (default_gains.size() != 2)
        FATAL_ERROR("default_gains must be [real, imag]");
    default_gain = {default_gains[0], default_gains[1]};

    out_buf = get_buffer("out_buf");
    out_buf->register_producer(unique_name);
    // The buffer must be declared in the config; this checks that we agree with it.
    out_buf->require_frame_desc(gains_frame_desc(num_local_freq, num_polarizations, num_dishes));

    metadata_source = get_buffer("metadata_source");
    metadata_source->register_consumer(unique_name);

    const int depth = config.get_default<int>(unique_name, "gain_queue_size", 16);
    schedule = configUpdater::instance().subscribe_shared<gainSchedule>(
        config.get<std::string>(unique_name, "updatable_config/gains"), unique_name,
        num_polarizations, num_dishes, depth);
    schedule->attach(out_buf, num_polarizations, num_dishes, depth, invalid_updates_counter);
}

void bufferGains::main_thread() {
    // Always present: the constructor requires it.
    const std::shared_ptr<const kotekan::GenericNDArray> frame_desc =
        out_buf->get_frame_desc<kotekan::GenericNDArray>();

    std::vector<int> coarse_freq;
    // Release the voltage frame before checking the shared gain schedule.
    if (metadata_source->wait_for_full_frame(unique_name, 0) == nullptr)
        return;
    {
        const std::shared_ptr<const chordMetadata> clock_meta =
            get_chord_metadata(metadata_source, 0);
        if (!clock_meta->has_coarse_freq())
            FATAL_ERROR("metadata_source {:s} has no coarse_freq, needed to select the gains",
                        metadata_source->buffer_name);
        coarse_freq = clock_meta->get_coarse_freq();
        if (coarse_freq.size() != size_t(num_local_freq))
            FATAL_ERROR("metadata_source {:s} has {:d} frequencies, but num_local_freq is {:d}",
                        metadata_source->buffer_name, coarse_freq.size(), num_local_freq);
    }
    metadata_source->mark_frame_empty(unique_name, 0);
    // Only the first frame is needed; stop being a consumer so that the producer does not
    // wait for us on the frames after it.
    metadata_source->unregister_consumer(unique_name);
    INFO("Gains frequencies taken from the first frame of {:s}", metadata_source->buffer_name);

    schedule->set_frequencies(out_buf, coarse_freq);
    int frame_id = 0;
    while (!stop_thread) {
        auto revision = schedule->take(out_buf, stop_thread);
        if (!revision)
            return;
        const auto& update = *revision;
        // Blocking here paces production to the consumers; null means shutdown.
        std::complex<float>* const frame = static_cast<std::complex<float>*>(
            static_cast<void*>(out_buf->wait_for_empty_frame(unique_name, frame_id)));
        if (frame == nullptr)
            return;

        for (int f = 0; f < num_local_freq; ++f) {
            std::complex<float>* const row = frame + size_t(f) * num_elements;
            if (update.gain.empty()) {
                std::fill(row, row + num_elements, default_gain);
            } else {
                const size_t src = update.row.at(coarse_freq[f]);
                std::copy_n(update.gain.data() + src * num_elements, num_elements, row);
            }
        }

        out_buf->allocate_new_metadata_object(frame_id);
        const std::shared_ptr<chordMetadata> meta = get_chord_metadata(out_buf, frame_id);
        meta->set_from_frame_desc(frame_desc);
        meta->set_coarse_freq(coarse_freq);
        meta->set_fpga_seq_num(update.seq);
        out_buf->mark_frame_full(unique_name, frame_id);
        updates_counter.inc();
        INFO("Wrote gains update '{:s}' to {:s}[{:d}]", update.update_id, out_buf->buffer_name,
             frame_id);
        frame_id = (frame_id + 1) % out_buf->num_frames;
    }
}


std::shared_ptr<const kotekan::FrameDesc> gains_frame_desc(int num_freq, int num_polarizations,
                                                           int num_dishes) {
    return kotekan::NDArray<float, 4>::describe(
        "gain", {num_freq, num_polarizations, num_dishes, 2}, {"F", "P", "D", "C"}, {1, 1, 1, 1});
}

gainsReader::gainsReader(Buffer* buf, const std::string& consumer) : buf(buf), consumer(consumer) {
    buf->register_consumer(consumer);
}

int gainsReader::update(const std::vector<int>& coarse_freq,
                        std::vector<std::complex<float>>& gains, uint64_t seq) {
    if (buf->frame_size != gains.size() * sizeof(std::complex<float>))
        FATAL_ERROR_NON_OO("{:s}: frames of {:d} bytes, but {:d} gains", buf->buffer_name,
                           buf->frame_size, gains.size());

    // Resolve the producer after stage construction. Input files and test sources
    // have no live schedule and can still be polled.
    if (consumed == 0) {
        for (const auto& producer : buf->get_producer_names()) {
            schedule = configUpdater::instance().subscription<gainSchedule>(producer);
            if (schedule)
                break;
        }
        if (buf->wait_for_full_frame(consumer, next_frame_id) == nullptr)
            return -1;
    }
    const uint64_t due = schedule ? schedule->reserve(seq) : 0;
    if (schedule && due < consumed)
        FATAL_ERROR_NON_OO("Gains reader {:s} moved backwards", consumer);
    for (int taken = 0;; ++taken) {
        if (schedule && consumed == due)
            return taken;
        if (consumed > 0) {
            if (schedule) {
                const int status = buf->wait_for_full_frame_timeout(
                    consumer, next_frame_id, double_to_ts(current_time() + 2.0));
                if (status == 1)
                    FATAL_ERROR_NON_OO("Timed out waiting for scheduled gains from {:s}",
                                       buf->buffer_name);
                if (status != 0)
                    return -1;
            } else {
                const int status =
                    buf->wait_for_full_frame_timeout(consumer, next_frame_id, {0, 0});
                // A replay may end while the data stream still needs its last gains.
                if (status != 0)
                    return taken;
            }
        }
        const auto meta = get_chord_metadata(buf, next_frame_id);
        if (!meta || !meta->has_coarse_freq() || meta->get_coarse_freq() != coarse_freq)
            FATAL_ERROR_NON_OO("The frequencies of {:s}[{:d}] are not those of {:s}",
                               buf->buffer_name, next_frame_id, consumer);
        std::copy_n(static_cast<const std::complex<float>*>(
                        static_cast<const void*>(buf->frames[next_frame_id])),
                    gains.size(), gains.begin());
        buf->mark_frame_empty(consumer, next_frame_id);
        last_frame_id = next_frame_id;
        next_frame_id = (next_frame_id + 1) % buf->num_frames;
        ++consumed;
    }
}
