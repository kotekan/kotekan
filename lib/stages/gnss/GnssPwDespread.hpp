/**
 * @file
 * @brief Semi-codeless GPS P(Y) on L2: each tracked satellite's W-bit dumps, as WBIT records
 *        over TCP.
 *  - GnssPwDespread : public kotekan::Stage
 */

#ifndef GNSS_PW_DESPREAD_STAGE_HPP
#define GNSS_PW_DESPREAD_STAGE_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "gnssPwDespread.hpp"  // for PwDespread, PwModel, PwStatus
#include "gpsPCode.hpp"        // for Tables
#include "restServer.hpp"      // for connectionInstance

#include "json.hpp" // for json

#include <condition_variable> // for condition_variable
#include <cstdint>            // for int64_t, uint8_t, uint32_t
#include <deque>              // for deque
#include <map>                // for map
#include <memory>             // for unique_ptr
#include <mutex>              // for mutex
#include <string>             // for string
#include <vector>             // for vector

/**
 * @class GnssPwDespread
 * @brief Despreads the raw L2 band with each satellite's P code at its tracked code phase and
 *        sends the W-bit dumps to a TCP server as WBIT records (gnss::wbit_record): the
 *        semi-codeless P(Y) stream to CHORD.
 *
 * A reader thread runs gnss::PwDespread on each frame; the stage's thread writes the records.
 * The satellites and their models come from set_models (python/scripts/gnss/pw_models.py, from
 * the L2C chain's tracker): each PRN searches for its P(Y) code phase near the model's, then
 * tracks it, and sends a record per record_dumps dumps. A send that fails or takes over
 * @c send_timeout_s closes the connection, which is retried every @c reconnect_time; meanwhile
 * the records are dropped and counted, and the input is never held back.
 *
 * @par REST
 * POST `<unique_name>/set_models`: `{"models": [{prn, sample, week, chip_int, chip_frac,
 * carrier_cycles, doppler_hz, doppler_hz_per_s, arc}, ...]}`, as gnss::PwModel; the satellites
 * left out stop.
 * GET `<unique_name>/get_status`: each satellite's state, code offset, C/N0 and axis, and the
 * connection's counts and lag_s, the newest record's last dump's age in GPS time when it went
 * out.
 *
 * @buffer in_buf The raw input, through a Valve so that a slow despread drops frames.
 *     @buffer_format complex int8
 *     @buffer_metadata GnssChanMetadata: the first sample's index
 *
 * @conf sample_rate    Double. Input samples per second.
 * @conf freq           Double. The LO, MHz.
 * @conf carrier_hz     Double (default 1227.6e6). GPS L2.
 * @conf dump_chips     Int (default 22). P chips per dump: one W bit.
 * @conf record_dumps   Int (default 6975). Dumps per record (15 ms).
 * @conf search_chips   Double (default 2). The search's reach either side of the model, chips.
 * @conf search_step    Double (default 0.5). The search's step, chips.
 * @conf ref_chips      Double (default 12). The noise tap's offset, chips: off the correlation.
 * @conf search_s       Double (default 6). Seconds of dumps per search.
 * @conf detect_sigma   Double (default 4). A search's detection threshold: with search_s 6,
 *                      ~30.5 dB-Hz despread. A noise detection only sends noise dumps, which
 *                      the node's coherence test drops, until the loss test ends it.
 * @conf dll_spacing    Double (default 0.5). The loop's early and late taps, chips.
 * @conf dll_s          Double (default 2). Seconds per loop step.
 * @conf dll_gain       Double (default 0.25). The loop's gain per step.
 * @conf tap_stride     Int (default 4). Tracking runs the early, late and noise taps every
 *                      tap_stride dumps.
 * @conf lose_sigma     Double (default 3). A loop window under this many sigma holds the loop.
 * @conf lose_windows   Int (default 30). Tracking ends when these last windows together are
 *                      under lose_sigma (60 s at dll_s 2).
 * @conf axis_s         Double (default 1). Seconds of dumps in each record's axis, and in each
 *                      window of the carrier loop, which pulls in +-1 / (4 axis_s) Hz.
 * @conf max_searching  Int (default 2). Satellites searching at once.
 * @conf retry_s        Double (default 10). A satellite whose search found nothing searches
 *                      again after retry_s times its misses in a row, at most six.
 * @conf model_max_age_s Double (default 10). A model older than this stops its satellite.
 * @conf threads        Int (default 1). The satellites are split over this many threads, each
 *                      with its own running sums (so the mix and sum run once per thread) and
 *                      its own max_searching; give the stage as many cores in cpu_affinity.
 * @conf server_ip      String (default "127.0.0.1").
 * @conf server_port    Int (default 12094).
 * @conf reconnect_time Double (default 5). Seconds between connection attempts.
 * @conf send_timeout_s Double (default 0.25). A send slower than this closes the connection.
 * @conf queue_max      Int (default 512). Records held for the writer; the oldest beyond are
 *                      dropped.
 */
class GnssPwDespread : public kotekan::Stage {
public:
    GnssPwDespread(kotekan::Config& config, const std::string& unique_name,
                   kotekan::bufferContainer& buffer_container);
    ~GnssPwDespread() override;
    void main_thread() override;

private:
    /// in_buf's frames through the despread to the queue, until the stage stops.
    void read_input();
    /// Worker @p k's share of each frame (instance 0 is the reader's).
    void work(size_t k);
    /// The models to the instances: a satellite keeps its instance, a new one goes to the
    /// instance with the fewest.
    void split_models(const std::vector<gnss::PwModel>& models);
    void set_models_callback(kotekan::connectionInstance& conn, nlohmann::json& body);
    void get_status_callback(kotekan::connectionInstance& conn);

    /// A record waiting for the writer.
    struct Pending {
        std::vector<uint8_t> record;
        double t_last_gps; ///< its last dump's GPS time, s
    };

    Buffer* _in_buf;
    double _sample_rate;
    double _frame0_s; ///< UTC of sample 0, Unix s
    gps_p::Tables _tables;
    std::vector<std::unique_ptr<gnss::PwDespread>> _despread; ///< one per thread
    std::map<int, size_t> _part;                              ///< PRN to instance

    // The reader hands each frame to the workers and waits for them.
    std::mutex _wm;
    std::condition_variable _wcv, _wdone;
    const int8_t* _w_iq = nullptr;
    size_t _w_n = 0;
    int64_t _w_seq = 0;
    long long _w_gen = 0;
    size_t _w_done = 0;
    bool _w_stop = false;
    std::vector<std::vector<gnss::PwRecord>> _w_out;
    gnss::PwParams _params;
    std::string _server_ip;
    int _server_port;
    double _reconnect_s, _send_timeout_s;
    size_t _queue_max;

    std::mutex _m; ///< guards everything below
    std::condition_variable _cv;
    std::vector<gnss::PwModel> _models;
    bool _models_new = false;
    std::vector<gnss::PwStatus> _status;
    std::deque<Pending> _queue;
    int _fd = -1;
    double _lag_s = -1;
    long long _n_records = 0, _n_bytes = 0, _n_frames = 0, _n_gaps = 0;
    long long _n_dropped_queue = 0, _n_dropped_down = 0, _n_connects = 0;
};

#endif // GNSS_PW_DESPREAD_STAGE_HPP
