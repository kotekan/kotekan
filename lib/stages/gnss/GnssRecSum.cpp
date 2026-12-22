#include "GnssRecSum.hpp"

#include "StageFactory.hpp"
#include "kotekanLogging.hpp" // for FATAL_ERROR, INFO, WARN
#include "version.h"          // for get_git_commit_hash
#include "visUtil.hpp"        // for current_time, double_to_ts

#include "json.hpp"

#include <exception>
#include <functional>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;
using nlohmann::json;

REGISTER_KOTEKAN_STAGE(GnssRecSum);

GnssRecSum::GnssRecSum(Config& config, const std::string& unique_name,
                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssRecSum::main_thread, this)),
    _in_buf(get_buffer("in_buf")),
    _writing(Metrics::instance().add_gauge("kotekan_gnss_rec_sum_writing", unique_name)),
    _table_age(
        Metrics::instance().add_gauge("kotekan_gnss_rec_sum_table_age_seconds", unique_name)),
    _write_seconds(
        Metrics::instance().add_gauge("kotekan_gnss_rec_sum_write_seconds", unique_name)),
    _half_age(Metrics::instance().add_gauge("kotekan_gnss_rec_sum_half_age_seconds", unique_name,
                                            {"node", "half"})) {
    json block;
    for (const char* key :
         {"base_dir", "dirs_file", "model_file", "positions_file", "chains", "left_out_inputs",
          "close_after_s", "file_s", "min_free_gb", "check_clock"})
        if (config.exists(unique_name, key))
            block[key] = config.get_value(unique_name, key);
    std::string why;
    try {
        _sum = std::make_unique<gnss_rec::RecSum>(gnss_rec::SumConfig::read(block),
                                                  get_git_commit_hash(),
                                                  [this](bool warning, const std::string& what) {
                                                      if (warning)
                                                          WARN("{:s}", what);
                                                      else
                                                          INFO("{:s}", what);
                                                  });
    } catch (const std::exception& e) {
        why = e.what();
    }
    if (!_sum)
        FATAL_ERROR("{:s}", why);
    if (_in_buf->frame_size < sizeof(gnss_rec::StreamHeader))
        FATAL_ERROR("{:s}: frames of {:d} B hold no record stream frame", _in_buf->buffer_name,
                    _in_buf->frame_size);

    Metrics& m = Metrics::instance();
    auto& frames = m.add_counter("kotekan_gnss_rec_sum_frames_total", unique_name, {"result"});
    _used.metric = &frames.labels({"used"});
    _repeated.metric = &frames.labels({"repeated"});
    _refused.metric = &frames.labels({"refused"});
    _epochs.metric = &m.add_counter("kotekan_gnss_rec_sum_epochs_total", unique_name);
    _rows_lost.metric = &m.add_counter("kotekan_gnss_rec_sum_rows_lost_total", unique_name);
    _bytes.metric = &m.add_counter("kotekan_gnss_rec_sum_bytes_total", unique_name);
    auto& records =
        m.add_counter("kotekan_gnss_rec_sum_records_total", unique_name, {"chain", "kind"});
    auto& rows = m.add_counter("kotekan_gnss_rec_sum_rows_total", unique_name, {"chain"});
    for (const auto& c : _sum->counters().chains) {
        ChainTotals& t = _chains[c.first];
        for (size_t k = 0; k < gnss_rec::N_KIND; ++k)
            t.records[k].metric = &records.labels({c.first, gnss_rec::KIND_NAMES[k]});
        t.rows.metric = &rows.labels({c.first});
    }
    _sum->tick(current_time());
    publish(current_time());

    _in_buf->register_consumer(unique_name);
    kotekan::restServer::instance().register_get_callback(
        unique_name + "/state", [this](kotekan::connectionInstance& conn) {
            std::lock_guard<std::mutex> lk(_mtx);
            conn.send_text_reply(_state, "application/json");
        });
}

GnssRecSum::~GnssRecSum() {
    kotekan::restServer::instance().remove_get_callback(unique_name + "/state");
}

void GnssRecSum::main_thread() {
    frameID id(_in_buf);
    double published = 0;
    while (!stop_thread) {
        const int got =
            _in_buf->wait_for_full_frame_timeout(unique_name, id, double_to_ts(current_time() + 1));
        if (got < 0)
            break;
        const double now = current_time();
        if (got == 0) {
            _sum->frame(_in_buf->frames[(size_t)(int)id], _in_buf->frame_size, now);
            _in_buf->mark_frame_empty(unique_name, id++);
        } else
            _sum->tick(now);
        if (now - published >= 1 || now < published) {
            publish(now);
            published = now;
        }
    }
    _sum->stop(current_time());
    publish(current_time());
}

void GnssRecSum::publish(double now) {
    const gnss_rec::SumCounters& c = _sum->counters();
    _used.follow(c.used);
    _repeated.follow(c.repeated);
    _refused.follow(c.refused);
    _epochs.follow(c.epochs);
    _rows_lost.follow(c.rows_lost);
    _bytes.follow(_sum->file().bytes());
    for (const auto& [name, n] : c.chains) {
        ChainTotals& t = _chains[name];
        for (size_t k = 0; k < gnss_rec::N_KIND; ++k)
            t.records[k].follow(n.records[k]);
        t.rows.follow(n.rows);
    }
    _writing.set(_sum->file().problem().empty());
    _table_age.set(_sum->table_age(now));
    _write_seconds.set(_sum->file().longest_write());
    for (const auto& [half, age] : _sum->half_ages(now))
        _half_age.labels({half.first, std::to_string(half.second)}).set(age);
    // What is said of a damaged file may hold bytes of it that are no text.
    std::string state = _sum->state(now).dump(-1, ' ', false, json::error_handler_t::replace);
    std::lock_guard<std::mutex> lk(_mtx);
    _state = std::move(state);
}
