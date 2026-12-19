/**
 * @file
 * @brief Manager for tracking baseband readout stages and handling REST API
 *  - basebandApiManager
 */

#ifndef BASEBAND_API_MANAGER_HPP
#define BASEBAND_API_MANAGER_HPP

#include "basebandReadoutManager.hpp" // for basebandReadoutManager, basebandDumpStatus
#include "prometheusMetrics.hpp"      // for Counter
#include "restServer.hpp"             // for connectionInstance, restServer

#include "json.hpp" // for json

#include <functional> // for function
#include <map>        // for map, map<>::iterator
#include <math.h>     // for M_PI
#include <mutex>      // for mutex
#include <optional>   // for optional
#include <set>        // for set
#include <stdint.h>   // for uint32_t, int64_t, uint64_t
#include <vector>     // for vector


namespace kotekan {

/// Implicit conversion for constructing `nlohmann::json` from a `basebandDumpStatus`
void to_json(nlohmann::json& j, const basebandDumpStatus& s);


/**
 * @class basebandApiManager
 * @brief Class for receiving baseband dump requests and sending request status
 *
 * This class must be registered with a kotekan REST server instance,
 * using the @c register_with_server() function.
 *
 * This class is a singleton, and can be accessed with @c instance(). The normal
 * use is for the @c basebandReadout stage to call @c get_next_request in a
 * loop, and when the result is non-null, use the returned @c basebandDumpStatus
 * to keep track of the data written so far. Once the writing of the data file
 * is completed, the ``state`` of the request should be set to ``DONE``.
 *
 * @par Metrics
 * @metric kotekan_baseband_requests_total
 *         The count of dump requests received by the REST endpoint ``/baseband``
 *
 * @author Davor Cubranic
 */
class basebandApiManager {
public:
    /**
     * @brief Returns the singleton instance of the ``basebandApiManager`` object.
     * @return A reference to the ``basebandApiManager`` object
     */
    static basebandApiManager& instance();

    /**
     * @brief Register the GET and POST handlers for ``/baseband``.
     * @param rest_server The server to register with.
     * @param is_running Refuse triggers with 503 while this returns false.
     *                   Omit only if the telescope is always available.
     */
    void register_with_server(restServer* rest_server, std::function<bool()> is_running = {});

    /**
     * @brief The call back function for GET requests to `/baseband[?event_id=<event_id>]`
     *
     * The function sends over `conn` an HTTP response with the status of all
     * baseband dumps received since this instance started running.
     *
     * If the query option `?event_id=<event_id>` is provided in the URL then
     * the function @c status_callback_single_event() is called to return
     * just the information related to that single event_id.
     * See @c status_callback_single_event() for details of the return message in that case.
     *
     * The response is a JSON dictionary, with keys of unique ids of the
     * baseband events. The key's value is the status of that baseband dump, and
     * is a list with an element for each frequency index handled on the node.
     * These elements are dictionaries with the following structure:
     *   - freq_id : int
     *     Channel's frequency index
     *   - status : str
     *     Channel's dump progress (`waiting/inprogress/done/error`)
     *   - file_name : str
     *     Destination file (relative to the request's `file_path`)
     *   - length : int
     *     The total number of bytes that needs to be saved for the frequency
     *   - transferred : int
     *     The number of bytes that has been saved so far
     *   - reason : str
     *     Description of the error (only present if it occurred).
     *
     * @note This function is never called directly.
     *
     * @param conn The connection instance to send results to
     */
    void status_callback_all(connectionInstance& conn);

    /**
     * @brief Helper function for GET requests to `/baseband?event_id=<event_id>`.
     *
     * The function sends over `conn` an HTTP response with the status of a
     * specified baseband dump. The response is a JSON list, with an element for
     * each frequency index handled on the node. Each element is a dictionary
     * with elements:
     *   - freq_id : int
     *     Channel's frequency index
     *   - status : str
     *     Channel dump progress (`waiting/inprogress/done/error`)
     *   - file_name : str
     *     Destination file (relative to the request's `file_path`)
     *   - length : int
     *     The total number of bytes that needs to be saved for the frequency
     *   - transferred : int
     *     The number of bytes that has been saved so far
     *   - reason : str
     *     Description of the error (only present if it occurred).
     *
     * @note This function is never called directly.
     *
     * @param event_id unique identifier for the event
     * @param conn The connection instance to send results to
     */
    void status_callback_single_event(const uint64_t event_id, connectionInstance& conn);

    /**
     * @brief The call back function for POST requests to `/baseband`.
     *
     * The request MUST be a JSON dictionary, with the following elements:
     *   - event_id : int
     *     Unique identifier of the event. `BasebandWriter` names an event's files by it
     *     alone and appends to a file that exists, so a repeated identifier mixes two dumps.
     *   - start_unix_seconds : integer
     *     Whole part of the start time of the dump (seconds since Unix
     *     epoch) at the reference frequency channel
     *   - start_unix_nano : integer
     *     Fractional part of the start time of the dump (seconds since Unix
     *     epoch) at the reference frequency channel, in nanoseconds
     *   - duration_nano : integer
     *     Duration of the dump at the reference frequency channel, in
     *     nanoseconds
     *   - dm : number
     *     Dispersion measure, in pc cm-3.
     *   - dm_error : number
     *     Uncertainty on dispersion measure, in pc cm-3.
     *   - file_path : string
     *     the path relative to the archiver root where the baseband files should be saved
     *
     * and MAY contain:
     *   - freq_ids : list of int
     *     Frequency indexes to dump. Without it every frequency on the node is dumped.
     *     A readout stage takes one request from each of its frequencies in turn, so a
     *     listed frequency also dumps the other frequencies of its stage. A node that
     *     holds none of them dumps nothing and replies with an empty dictionary.
     *
     * On successful completion, sends over `conn` a JSON dictionary with keys
     * the dumped frequency indexes handled on the node, with the values another dictionary
     * with elements:
     *   - file_name : str
     *     Destination file (relative to the request's `file_path`)
     *   - start_fpga : int
     *     Starting FPGA time of the dump
     *   - length_fpga : int
     *     Length of the dump in FPGA time
     *
     * @pre The pipeline is running and its telescope is available.
     *
     * @param conn The connection instance to send results to
     * @param request JSON dictionary with the request data
     */
    void handle_request_callback(connectionInstance& conn, nlohmann::json& request);

    /**
     * @brief Register the frequencies of a readout stage
     *
     * The frequencies are registered together, so a request queues a dump for
     * all of them or for none.
     *
     * @param freq_ids the frequencies the stage reads out
     * @return the readout manager of each of `freq_ids`, in the same order
     */
    std::vector<basebandReadoutManager*>
    register_readout_stage(const std::vector<uint32_t>& freq_ids);

    /**
     * @brief The frequency indexes named by a request's optional `freq_ids`.
     *
     * @return no value when the request has no `freq_ids` (dump every frequency),
     * otherwise the set it names.
     * @throws std::invalid_argument if `freq_ids` is not a list of non-negative integers.
     */
    static std::optional<std::set<uint32_t>> requested_freq_ids(const nlohmann::json& request);

    /**
     * @brief Widen a set of listed frequencies to whole readout stages.
     *
     * @param listed the frequencies a request names
     * @param stage_freq_ids for each registered frequency, all the frequencies of its stage
     * @return the listed frequencies held here, with the other frequencies of their stages
     */
    static std::set<uint32_t>
    whole_stages(const std::set<uint32_t>& listed,
                 const std::map<uint32_t, std::vector<uint32_t>>& stage_freq_ids);

private:
    /// Constructor, not used directly
    basebandApiManager();

    /// Physical constant: elementary charge (C)
    static constexpr double ELEMENTARY_CHARGE = 1.6021766208e-19;
    /// Physical constant: the electric constant (vacuum permittivity, F/m)
    static constexpr double EPSILON_0 = 8.854187817620389e-12;
    /// Physical constant: mass of electron (kg)
    static constexpr double ELECTRON_MASS = 9.10938356e-31;
    /// Physical constant: speed of light in vacuum (m/s)
    static constexpr double C = 299792458.0;

    /// Unit definition: parsec (m)
    static constexpr double PARSEC = 3.0856775813057292e+16;
    /// Unit definition: Centimeters (m)
    static constexpr double CM = 1e-2;

    /// Physical constant: Dispersion measure, in Hz**2 s / (pc cm^-3)
    static constexpr double K_DM = (ELEMENTARY_CHARGE * ELEMENTARY_CHARGE / 2 / M_PI / 4 / M_PI
                                    / EPSILON_0 / ELECTRON_MASS / C * (PARSEC / (CM * CM * CM)));

    /// Reference frequency in the L1 subsystem. (TODO verify. May be off by 1 bin.)
    static constexpr double L1_REFERERENCE_FREQ = 400e6;

    /// convenience wrapper for a pair of starting FPGA frame and length of the dump in FPGA frames
    struct basebandSlice {
        int64_t start_fpga;
        int64_t length_fpga;
    };

    /// Utility function that adjusts the trigger times given for the reference
    /// frequency to those for the frequency `freq_id`, which can be above or
    /// below the reference
    static basebandSlice translate_trigger(int64_t fpga_time0, int64_t fpga_width, const double dm,
                                           const double dm_error, const uint32_t freq_id,
                                           const double ref_freq_hz = L1_REFERERENCE_FREQ);

    void status_callback_single_event(connectionInstance& conn);

    /**
     * @class basebandReadoutRegistry
     * @brief encapsulation of a lock-protected map to registered readout stage
     */
    class basebandReadoutRegistry {
    public:
        using iterator = std::map<uint32_t, basebandReadoutManager>::iterator;
        /// Hold the returned lock while using `begin`/`end` or `operator[]`, so that
        /// stages registering concurrently cannot modify the map mid-traversal.
        std::unique_lock<std::mutex> lock();
        iterator begin() noexcept;
        iterator end() noexcept;
        basebandReadoutManager& operator[](const uint32_t& key);

    private:
        std::mutex map_lock;
        std::map<uint32_t, basebandReadoutManager> readout_map;
    };

    /// Map of registered readout stages, indexed by `freq_id`
    basebandReadoutRegistry readout_registry;
    /// For each registered frequency, all the frequencies of its readout stage; guarded by the
    /// registry's lock
    std::map<uint32_t, std::vector<uint32_t>> stage_freq_ids;

    prometheus::Counter& request_counter;
};

} // namespace kotekan

#endif /* BASEBAND_API_MANAGER_HPP */
