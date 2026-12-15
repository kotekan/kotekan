/**
 * @file
 * @brief Codeless squared lines (gnss::SqLine) over REST, for satellites with no known code.
 *  - GnssSqLine : public kotekan::Stage
 */

#ifndef GNSS_SQ_LINE_STAGE_HPP
#define GNSS_SQ_LINE_STAGE_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "gnssSqLine.hpp"      // for SqLine, SqModel, SqDump
#include "restServer.hpp"      // for connectionInstance

#include "json.hpp" // for json

#include <cstdint> // for int64_t
#include <deque>   // for deque
#include <memory>  // for unique_ptr
#include <mutex>   // for mutex
#include <string>  // for string
#include <vector>  // for vector

/**
 * @class GnssSqLine
 * @brief Squares the band about a carrier and dumps the line at twice each posted model's
 *        carrier (gnss::SqLine), for python/scripts/gnss/sq_line.py to track.
 *
 * @par REST
 * POST `<unique_name>/set_models`: `{"models": [{id, sample, carrier_cycles, doppler_hz,
 * doppler_hz_per_s}, ...]}`, as gnss::SqModel; they replace the last from the next dump.
 * POST `<unique_name>/get_dumps`: `{"after": n}` gives the dumps numbered after n (at most
 * @c max_reply), as arrays: n, id, sample0, re, im, wipe_cycles, sigma, power.
 * GET `<unique_name>/get_status`: the models; frame, gap and dump counts; dump_samples, a dump's
 * length, and centre_samples, its middle (where wipe_cycles is) from sample0.
 *
 * @buffer in_buf The raw input, through a Valve so that a slow stage drops frames.
 *     @buffer_format complex int8
 *     @buffer_metadata GnssChanMetadata: the first sample's index
 *
 * @conf sample_rate     Double. Input samples per second.
 * @conf freq            Double. The LO, MHz.
 * @conf carrier_hz      Double (default 1227.6e6). The nominal carrier.
 * @conf box_quads       Int (default 3). y's sum, in quads of four samples: 3 is a P chip at
 *                       122.88 MSPS.
 * @conf dump_s          Double (default 0.002). Seconds per dump.
 * @conf model_max_age_s Double (default 60). A model older than this stops its line.
 * @conf keep_s          Double (default 60). Seconds of dumps held for get_dumps.
 * @conf max_reply       Int (default 20000). Dumps per get_dumps reply.
 */
class GnssSqLine : public kotekan::Stage {
public:
    GnssSqLine(kotekan::Config& config, const std::string& unique_name,
               kotekan::bufferContainer& buffer_container);
    ~GnssSqLine() override;
    void main_thread() override;

private:
    void set_models_callback(kotekan::connectionInstance& conn, nlohmann::json& body);
    void get_dumps_callback(kotekan::connectionInstance& conn, nlohmann::json& body);
    void get_status_callback(kotekan::connectionInstance& conn);

    Buffer* _in_buf;
    std::unique_ptr<gnss::SqLine> _sq;
    size_t _keep, _max_reply;
    int _dump_samples, _centre_samples; ///< a dump's length, and its middle from sample0

    std::mutex _m; ///< guards everything below
    std::vector<gnss::SqModel> _models, _active;
    bool _models_new = false;
    std::deque<gnss::SqDump> _dumps;
    long long _n_dumps = 0, _n_frames = 0, _n_gaps = 0;
};

#endif // GNSS_SQ_LINE_STAGE_HPP
