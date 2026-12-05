#include "bufferStatus.hpp"

#include "Config.hpp"            // for Config
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "buffer.hpp"            // for Buffer, GenericBuffer, is_frame_buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "kotekanLogging.hpp"    // for INFO
#include "prometheusMetrics.hpp" // for Gauge, Metrics, MetricFamily
#include "visUtil.hpp"           // for current_time

#include "fmt.hpp" // for compile_string_to_view

#include <algorithm>  // for equal
#include <functional> // for bind, function
#include <stdint.h>   // for uint32_t
#include <string>     // for basic_string, allocator, string
#include <unistd.h>   // for usleep
#include <utility>    // for pair
#include <vector>     // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(bufferStatus);

bufferStatus::bufferStatus(Config& config, const std::string& unique_name,
                           bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&bufferStatus::main_thread, this)) {
    buffers = buffer_container.get_buffer_map();

    // Apply config.
    time_delay = config.get_default<int>(unique_name, "time_delay", 1000000);
    print_status = config.get_default<bool>(unique_name, "print_status", true);
    print_full_status = config.get_default<bool>(unique_name, "print_full_status", false);
}

bufferStatus::~bufferStatus() {}

void bufferStatus::main_thread() {

    Metrics& metrics = Metrics::instance();
    auto& frames_counter =
        metrics.add_gauge("kotekan_bufferstatus_frames_total", unique_name, {"buffer_name"});
    auto& full_frames_counter =
        metrics.add_gauge("kotekan_bufferstatus_full_frames_total", unique_name, {"buffer_name"});

    // Cumulative number of frames the buffer's producer has marked full (Buffer::get_frames_arrived).
    auto& arrived_counter = metrics.add_counter("kotekan_bufferstatus_frames_arrived_total",
                                                unique_name, {"buffer_name"});
    std::map<std::string, uint64_t> last_arrived;

    double last_print_time = current_time();

    while (!stop_thread) {
        // Update the metrics every 100ms.
        // Note this puts a lower bound on the status messages.
        usleep(100000);
        double now = current_time();

        for (auto& buf_entry : buffers) {
            if (!is_frame_buffer(buf_entry.second))
                continue;
            Buffer* buf = dynamic_cast<Buffer*>(buf_entry.second);
            uint32_t num_full_frames = buf->get_num_full_frames();
            std::string buffer_name = buf_entry.first;
            full_frames_counter.labels({buffer_name}).set(num_full_frames);
            frames_counter.labels({buffer_name}).set(buf->num_frames);
            const uint64_t arrived = buf->get_frames_arrived();
            arrived_counter.labels({buffer_name}).inc(arrived - last_arrived[buffer_name]);
            last_arrived[buffer_name] = arrived;
        }

        if ((now - last_print_time) > ((double)time_delay / 1000000.0)) {
            last_print_time = now;
            if (print_status) {
                INFO("BUFFER_STATUS");
                for (auto& buf_entry : buffers)
                    buf_entry.second->print_buffer_status();
            }
            if (print_full_status) {
                INFO("FULL_BUFFER_STATUS");
                for (auto& buf_entry : buffers)
                    buf_entry.second->print_full_status();
            }
        }
    }
    INFO("Closing Buffer Status thread");
}
