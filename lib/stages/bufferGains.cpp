#include "bufferGains.hpp"

#include "NDArray.hpp"        // for NDArray, GenericNDArray
#include "StageFactory.hpp"   // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"      // for Telescope
#include "chordMetadata.hpp"  // for get_chord_metadata, chordMetadata
#include "kotekanLogging.hpp" // for FATAL_ERROR, INFO, WARN
#include "restServer.hpp"     // for HTTP_RESPONSE
#include "timeUtil.hpp"       // for nanosec_i64_to_timespec, timespec_to_nanosec_i64
#include "updateQueue.hpp"    // for updateQueue
#include "visUtil.hpp"        // for current_time, double_to_ts, ts_to_double, operator>

#include "fmt.hpp"      // for format, fmt
#include "jsonUtil.hpp" // for json_base64_to_array

#include <algorithm>  // for copy_n, fill, fill_n, min
#include <cmath>      // for isfinite
#include <cstdint>    // for uint8_t
#include <exception>  // for exception
#include <functional> // for bind, placeholders
#include <limits>     // for numeric_limits
#include <stdexcept>  // for invalid_argument
#include <utility>    // for move

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::configUpdater;
using kotekan::HTTP_RESPONSE;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(bufferGains);


bufferGains::bufferGains(Config& config, const std::string& unique_name,
                         bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&bufferGains::main_thread, this)),
    updates_counter(
        Metrics::instance().add_counter("kotekan_buffergains_update_count", unique_name)),
    late_updates_counter(
        Metrics::instance().add_counter("kotekan_buffergains_late_update_count", unique_name)),
    invalid_updates_counter(
        Metrics::instance().add_counter("kotekan_buffergains_invalid_update_count", unique_name)) {

    num_local_freq = config.get<int>(unique_name, "num_local_freq");
    num_polarizations = config.get<int>(unique_name, "num_polarizations");
    num_dishes = config.get<int>(unique_name, "num_dishes");
    gains_lifetime_in_samples = config.get<int64_t>(unique_name, "gains_lifetime_in_samples");
    if (num_local_freq <= 0 || num_polarizations <= 0 || num_dishes <= 0
        || gains_lifetime_in_samples <= 0)
        FATAL_ERROR("num_local_freq ({:d}), num_polarizations ({:d}), num_dishes ({:d}) and "
                    "gains_lifetime_in_samples ({:d}) must be positive",
                    num_local_freq, num_polarizations, num_dishes, gains_lifetime_in_samples);
    num_elements = size_t(num_polarizations) * size_t(num_dishes);

    const std::vector<float> default_gains =
        config.get_default<std::vector<float>>(unique_name, "default_gains", {1.0f, 0.0f});
    if (default_gains.size() != 2)
        FATAL_ERROR("default_gains must be [real, imag]");
    default_gain = {default_gains[0], default_gains[1]};

    out_buf = get_buffer("out_buf");
    out_buf->register_producer(unique_name);
    // The buffer must be declared in the config; this checks that we agree with it.
    out_buf->require_frame_desc(
        gains_frame_desc(gains_lifetime_in_samples, num_local_freq, num_polarizations, num_dishes));

    metadata_sources = get_buffer_or_array("metadata_source");
    if (metadata_sources.empty())
        FATAL_ERROR("metadata_source must name at least one buffer");
    for (Buffer* const metadata_source : metadata_sources)
        metadata_source->register_consumer(unique_name);

    updates = std::make_unique<updateQueue<gainUpdate>>(
        config.get_default<uint32_t>(unique_name, "num_kept_updates", 5));

    use_fpga_time = Telescope::instance().gps_time_enabled();
    if (!use_fpga_time)
        WARN("No GPS time: applying gains updates by the wall clock, not by FPGA time.");

    // The initial config block arrives through the callback during subscribe().
    configUpdater::instance().subscribe(
        config.get<std::string>(unique_name, "updatable_config/gains"),
        std::bind(&bufferGains::receive_gains, this, std::placeholders::_1),
        std::bind(&bufferGains::validate_gains, this, std::placeholders::_1));
}

bufferGains::~bufferGains() = default;

bufferGains::gainUpdate bufferGains::parse_update(const nlohmann::json& json,
                                                  timespec& start_ts) const {
    gainUpdate update;

    if (!json.at("update_id").is_string() || json.at("update_id").get<std::string>().empty()
        || json.at("update_id").get<std::string>().size() > std::size_t(gains_update_id_length))
        throw std::invalid_argument(fmt::format(
            fmt("'update_id' must be a non-empty string of at most {:d} bytes, not {:s}"),
            gains_update_id_length, json.at("update_id").dump()));
    update.update_id = json.at("update_id").get<std::string>();

    // Without a usable start time, key the update to just after the last produced frame, so
    // that it applies to the next one.
    start_ts = use_fpga_time ? nanosec_i64_to_timespec(last_ref_time_ns + 1)
                             : double_to_ts(current_time());
    if (json.contains("start_time")) {
        const nlohmann::json& start_time = json.at("start_time");
        if (!start_time.is_number() || !std::isfinite(start_time.get<double>())
            || start_time.get<double>() < 0)
            throw std::invalid_argument("Invalid 'start_time': " + start_time.dump());
        const timespec requested_ts = double_to_ts(start_time.get<double>());
        if (requested_ts > Telescope::instance().to_time(0)) {
            start_ts = requested_ts;
            update.has_start_time = true;
        }
    }

    const nlohmann::json& gain = json.at("gain");
    if (!gain.is_object())
        throw std::invalid_argument("'gain' must be an object, not " + gain.dump());
    if (gain.empty())
        return update;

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
    return update;
}

int bufferGains::missing_frequency(const gainUpdate& update) const {
    if (update.gain.empty())
        return -1;
    for (int f : coarse_freq)
        if (!update.row.count(f))
            return f;
    return -1;
}

kotekan::configUpdater::validation bufferGains::validate_gains(const nlohmann::json& json) {
    std::string error;
    {
        std::lock_guard<std::mutex> lock(mtx);
        if (coarse_freq.empty())
            return {HTTP_RESPONSE::SERVICE_UNAVAILABLE,
                    unique_name + " does not know its frequencies yet; retry later"};
        try {
            timespec start_ts;
            const gainUpdate update = parse_update(json, start_ts);
            const int f = missing_frequency(update);
            // An update starting before one already queued could never take effect.
            const auto queued = updates->get_all_updates();
            if (f >= 0)
                error = fmt::format(fmt("No gains for frequency id {:d} of {:s}"), f, unique_name);
            else if (!queued.empty() && queued.back().first > start_ts)
                error = fmt::format(fmt("start_time {:f} precedes that of the queued update "
                                        "'{:s}' ({:f})"),
                                    ts_to_double(start_ts), queued.back().second->update_id,
                                    ts_to_double(queued.back().first));
        } catch (const std::exception& e) {
            error = e.what();
        }
    }
    if (error.empty())
        return {HTTP_RESPONSE::OK, ""};
    invalid_updates_counter.inc();
    return {HTTP_RESPONSE::BAD_REQUEST, "Rejected gains update: " + error};
}

bool bufferGains::receive_gains(nlohmann::json& json) {
    // POSTs were validated before this is called; only the initial block can fail here, and
    // returning false for it stops kotekan.
    timespec start_ts;
    gainUpdate update;
    try {
        update = parse_update(json, start_ts);
    } catch (const std::exception& e) {
        ERROR("Invalid gains update: {:s}", e.what());
        return false;
    }
    INFO("Queued gains update '{:s}' ({:s}) for start time {:f}", update.update_id,
         update.gain.empty() ? "default gains"
                             : fmt::format(fmt("{:d} frequencies"), update.row.size()),
         ts_to_double(start_ts));
    updates->insert(start_ts, std::move(update));
    return true;
}

void bufferGains::main_thread() {
    // Always present: the constructor requires it.
    const std::shared_ptr<const kotekan::GenericNDArray> frame_desc =
        out_buf->get_frame_desc<kotekan::GenericNDArray>();

    // The first frames of the metadata sources give the frequencies and the FPGA sequence number
    // of the first gains frame.
    std::vector<int> source_freq;
    int64_t first_fpga_seq_num = 0;
    for (Buffer* const metadata_source : metadata_sources) {
        if (metadata_source->wait_for_full_frame(unique_name, 0) == nullptr)
            return;
        const std::shared_ptr<const chordMetadata> clock_meta =
            get_chord_metadata(metadata_source, 0);
        if (!clock_meta->has_coarse_freq() || !clock_meta->has_fpga_seq_num())
            FATAL_ERROR("metadata_source {:s} needs coarse_freq and fpga_seq_num",
                        metadata_source->buffer_name);
        if (metadata_source == metadata_sources.front())
            first_fpga_seq_num = clock_meta->get_fpga_seq_num();
        else if (clock_meta->get_fpga_seq_num() != first_fpga_seq_num)
            FATAL_ERROR("The metadata sources disagree on the first FPGA sequence number: {:s} "
                        "starts at {:d}, {:s} at {:d}",
                        metadata_sources.front()->buffer_name, first_fpga_seq_num,
                        metadata_source->buffer_name, clock_meta->get_fpga_seq_num());
        const std::vector<int> freq = clock_meta->get_coarse_freq();
        source_freq.insert(source_freq.end(), freq.begin(), freq.end());
        metadata_source->mark_frame_empty(unique_name, 0);
        // Only the first frame is needed; stop being a consumer so that the producer does not
        // wait for us on the frames after it.
        metadata_source->unregister_consumer(unique_name);
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        coarse_freq = source_freq;
        if (coarse_freq.size() != size_t(num_local_freq))
            FATAL_ERROR("The metadata sources have {:d} frequencies, but num_local_freq is {:d}",
                        coarse_freq.size(), num_local_freq);
        // Only the initial block can be queued without its frequencies checked.
        for (const auto& queued : updates->get_all_updates()) {
            const int f = missing_frequency(*queued.second);
            if (f >= 0)
                FATAL_ERROR("Gains update '{:s}' has no gains for frequency id {:d}",
                            queued.second->update_id, f);
        }
    }
    INFO("Gains frames start at seq {:d}, with the frequencies of {:s}{:s}", first_fpga_seq_num,
         metadata_sources.front()->buffer_name, metadata_sources.size() > 1 ? " and others" : "");

    const Telescope& tel = Telescope::instance();
    // The update used for the previous frame, and the time it was looked up at.
    std::shared_ptr<const gainUpdate> prev_update;
    timespec prev_ref_ts = {0, 0};

    for (int64_t frame_index = 0; !stop_thread; ++frame_index) {
        const int frame_id = frame_index % out_buf->num_frames;
        // Blocking here paces production to the consumers; null means shutdown.
        std::complex<float>* const frame = static_cast<std::complex<float>*>(
            static_cast<void*>(out_buf->wait_for_empty_frame(unique_name, frame_id)));
        if (frame == nullptr)
            return;

        const int64_t fpga_seq_num = first_fpga_seq_num + frame_index * gains_lifetime_in_samples;
        // Without GPS time, sample the wall clock only after the wait above, which can outlast
        // a pending update.
        const timespec ref_ts =
            use_fpga_time ? tel.to_time(fpga_seq_num) : double_to_ts(current_time());
        last_ref_time_ns = timespec_to_nanosec_i64(ref_ts);

        const auto [start_ts, update] = updates->get_update(ref_ts);
        if (update != prev_update) {
            if (update != nullptr && update->has_start_time && frame_index > 0
                && !(start_ts > prev_ref_ts)) {
                WARN("Gains update '{:s}' is late: its start time {:f} precedes frames already "
                     "produced",
                     update->update_id, ts_to_double(start_ts));
                late_updates_counter.inc();
            }
            INFO("Gains update '{:s}' applies from seq {:d}",
                 update ? update->update_id : "default", fpga_seq_num);
            updates_counter.inc();
        }
        prev_update = update;
        prev_ref_ts = ref_ts;

        for (int f = 0; f < num_local_freq; ++f) {
            std::complex<float>* const row = frame + size_t(f) * num_elements;
            if (update == nullptr || update->gain.empty()) {
                std::fill(row, row + num_elements, default_gain);
            } else {
                const size_t src = update->row.at(coarse_freq[f]);
                std::copy_n(update->gain.data() + src * num_elements, num_elements, row);
            }
        }

        out_buf->allocate_new_metadata_object(frame_id);
        const std::shared_ptr<chordMetadata> meta = get_chord_metadata(out_buf, frame_id);
        meta->set_from_frame_desc(frame_desc);
        meta->set_fpga_seq_num(fpga_seq_num);
        meta->set_time_downsampling_fpga(gains_lifetime_in_samples);
        meta->set_coarse_freq(coarse_freq);
        meta->set_update_id(update ? update->update_id : "default");
        out_buf->mark_frame_full(unique_name, frame_id);
    }
}


std::shared_ptr<const kotekan::FrameDesc> gains_frame_desc(int64_t lifetime, int num_freq,
                                                           int num_polarizations, int num_dishes) {
    return kotekan::NDArray<float, 5>::describe("gain",
                                                {1, num_freq, num_polarizations, num_dishes, 2},
                                                {"Tg", "F", "P", "D", "C"}, {lifetime, 1, 1, 1, 1});
}

gainsReader::gainsReader(Buffer* buf, const std::string& consumer) : buf(buf), consumer(consumer) {
    buf->register_consumer(consumer);
}

bool gainsReader::read(const std::vector<int>& coarse_freq, int64_t seq,
                       std::vector<std::complex<float>>& gains) {
    if (buf->frame_size != gains.size() * sizeof(std::complex<float>))
        FATAL_ERROR_NON_OO("{:s}: frames of {:d} bytes, but {:d} gains", buf->buffer_name,
                           buf->frame_size, gains.size());
    const auto* frame = buf->wait_for_full_frame(consumer, next_frame_id);
    if (frame == nullptr)
        return false;
    const std::shared_ptr<const chordMetadata> meta = get_chord_metadata(buf, next_frame_id);
    if (!meta->has_fpga_seq_num() || meta->get_fpga_seq_num() != seq)
        FATAL_ERROR_NON_OO("{:s}[{:d}] starts at seq {:d}, but {:s} needs the gains of seq {:d}",
                           buf->buffer_name, next_frame_id,
                           meta->has_fpga_seq_num() ? meta->get_fpga_seq_num() : -1, consumer, seq);
    if (!meta->has_coarse_freq() || meta->get_coarse_freq() != coarse_freq)
        FATAL_ERROR_NON_OO("The frequencies of {:s}[{:d}] are not those of {:s}", buf->buffer_name,
                           next_frame_id, consumer);
    std::copy_n(static_cast<const std::complex<float>*>(static_cast<const void*>(frame)),
                gains.size(), gains.begin());
    id = meta->has_update_id() ? meta->get_update_id() : "";
    buf->mark_frame_empty(consumer, next_frame_id);
    last_frame_id = next_frame_id;
    next_frame_id = (next_frame_id + 1) % buf->num_frames;
    return true;
}

std::shared_ptr<const kotekan::FrameDesc> gains_update_id_frame_desc() {
    return kotekan::NDArray<std::uint8_t, 1>::describe("gains_update_id", {gains_update_id_length},
                                                       {"char"}, {1});
}

gainsRecord::gainsRecord(Buffer* buf, const std::string& producer, int64_t period) :
    buf(buf), producer(producer), period(period) {
    if (period < 0)
        FATAL_ERROR_NON_OO("{:s}: the gains record period {:d} must not be negative", producer,
                           period);
    buf->register_producer(producer);
    buf->require_frame_desc(gains_update_id_frame_desc());
}

bool gainsRecord::update(int64_t out_frame_index, const std::string& out_update_id,
                         const chordMetadata& out_meta) {
    const bool changed = frame_index < 0 || out_update_id != update_id;
    const bool repeat = !pending && period != 0 && out_frame_index - frame_index >= period;
    if (changed || repeat) {
        if (pending)
            WARN_NON_OO("{:s} was full: the gains record '{:s}' from FPGA sample {:d} is not "
                        "written",
                        buf->buffer_name, update_id, seq_num);
        update_id = out_update_id;
        seq_num = out_meta.get_fpga_seq_num();
        coarse_freq = out_meta.has_coarse_freq() ? out_meta.get_coarse_freq() : std::vector<int>();
        freq_upchan_factor = out_meta.has_freq_upchan_factor() ? out_meta.get_freq_upchan_factor()
                                                               : std::vector<int>();
        freq_upchan_index = out_meta.has_freq_upchan_index() ? out_meta.get_freq_upchan_index()
                                                             : std::vector<int>();
        frame_index = out_frame_index;
        pending = true;
    }
    // A full buffer must not hold up the stage: the record waits for a later frame
    if (!pending || !buf->is_frame_empty(frame_id))
        return true;
    std::uint8_t* const frame = buf->wait_for_empty_frame(producer, frame_id);
    if (frame == nullptr)
        return false;
    std::fill_n(frame, gains_update_id_length, 0);
    std::copy_n(update_id.data(), std::min(update_id.size(), std::size_t(gains_update_id_length)),
                frame);
    buf->allocate_new_metadata_object(frame_id);
    const std::shared_ptr<chordMetadata> record_meta = get_chord_metadata(buf, frame_id);
    record_meta->set_from_frame_desc(buf->get_frame_desc<kotekan::GenericNDArray>());
    record_meta->set_fpga_seq_num(seq_num);
    record_meta->set_update_id(update_id);
    if (!coarse_freq.empty())
        record_meta->set_coarse_freq(coarse_freq);
    if (!freq_upchan_factor.empty())
        record_meta->set_freq_upchan_factor(freq_upchan_factor);
    if (!freq_upchan_index.empty())
        record_meta->set_freq_upchan_index(freq_upchan_index);
    buf->mark_frame_full(producer, frame_id);
    frame_id = (frame_id + 1) % buf->num_frames;
    pending = false;
    return true;
}
