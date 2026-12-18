/**
 * @file
 * @brief A GPU half's mirror row to lane directions on the ProjBoard.
 *  - GnssMirrorLanes : public kotekan::Stage
 */

#ifndef GNSS_MIRROR_LANES_STAGE_HPP
#define GNSS_MIRROR_LANES_STAGE_HPP

#include "Config.hpp"            // for Config
#include "Stage.hpp"             // for Stage
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "gnssCombPlan.hpp"      // for CombWatch
#include "gnssElemSteer.hpp"     // for ElemSteer
#include "gnssEplAssemble.hpp"   // for EplShape
#include "gnssGpuRows.hpp"       // for GpuRow
#include "gnssLaneDirection.hpp" // for LaneDirection
#include "restServer.hpp"        // for connectionInstance

#include <complex> // for complex
#include <cstdint> // for int64_t, uint8_t
#include <mutex>   // for mutex
#include <string>  // for string
#include <vector>  // for vector

/**
 * @class GnssMirrorLanes
 * @brief Each GPS satellite's element direction from the mirror row (cudaGnssMirrorInject), per
 *        channel, published on the ProjBoard as a lane like a chain's: GnssN2Project projects
 *        it on the row's channels.
 *
 * Reads the GPU half's shared tiles and control arrays (as GnssGpuRecordAssemble's rows do),
 * assembles the row's records with gnss_gpu::assemble_epl, and per running (record, slot)
 * pushes the P row, steered to the satellite, into a gnss::LaneDirection per channel. Every
 * @c elem_dir_every records a warm channel of coherence @c elem_dir_coh_min or more is
 * published as owner `/<row>_n2assemble/lane/<prn>` in the row's board group, raw frame, with
 * the track it was steered with. A frame whose control block lacks the row's tag (no injector
 * wrote it) is skipped and counted.
 *
 * The row has no geometry of its own: each satellite's line of sight is the newest one the
 * GPS chains' lanes on this node carry (@c geo_chains, any board group), read every
 * @c geo_every_s. A satellite without one, or with one older than @c geo_max_age_s, is not
 * pushed.
 *
 * @buffer tiles_buf The GPU half's mixed tiles, [Tc][fg_total][Tile][16][16][2] int32.
 * @buffer ctl_buf   The GPU half's control blocks.
 *
 * @conf gnss_row        The row's gnss_rows entry (gnssGpuRows.hpp); with band_freq_ids, one
 *                       given by its band, whose max_chan sizes the row.
 * @conf fg_total        Int. The tiles' channel count.
 * @conf num_elements, num_live_elements, hops_per_record, fft_len
 * @conf frame0_unix_ns  Int (default 0: the telescope's). Sample 0's UTC Unix time, ns.
 * @conf channel_ids     Int list. The row's channels' freq_ids, in its order.
 * @conf band_freq_ids   Int list: the row's whole band; with it, channel_ids is ignored. Its
 *                       channels are those the first tiles frame's coarse_freq carries
 *                       (gnss::plan_real_comb), the first of its slice; a later frame on other
 * channels is FATAL, and a row whose band misses the comb reads no block.
 * @conf elem_positions_enu Double list, [num_live_elements][3] m ENU.
 * @conf reference_element Int (default 0). The element whose phasor is unity.
 * @conf elem_steer_sign Double (default 1). As the record chains'.
 * @conf elem_dir_tau_s  Double (default 0.5). The direction's averaging time.
 * @conf elem_dir_every  Int (default 4). Records between publications.
 * @conf elem_dir_coh_min Double (default 0.05). Least coherence published.
 * @conf geo_chains      String list (default gps_l1ca, gps_l5, gps_l2c). Chains whose lanes
 *                       give the line of sight.
 * @conf geo_every_s     Double (default 1). How often the lines of sight are read.
 * @conf geo_max_age_s   Double (default 10). Oldest lane publication taken.
 *
 * @par REST
 * GET `<unique_name>/get_status`: frames, frames without the row's tag, and per satellite seen:
 * records, whether it is steered, publications, and per channel coherence and power.
 */
class GnssMirrorLanes : public kotekan::Stage {
public:
    GnssMirrorLanes(kotekan::Config& config, const std::string& unique_name,
                    kotekan::bufferContainer& buffer_container);
    ~GnssMirrorLanes() override;
    void main_thread() override;

private:
    /// One assembled frame's running records into the directions, and publications; under _m.
    void take_frame();
    /// Each slot's line of sight from the GPS chains' newest lanes.
    void read_geometry();
    void get_status_callback(kotekan::connectionInstance& conn);
    /// The row's channels' freq_ids, in its order: its directions and steering; under _m.
    void set_channels(const std::vector<int>& fids);

    Buffer* _tiles_buf;
    Buffer* _ctl_buf;
    gnss_gpu::EplShape _shape;
    size_t _ctl_offset;
    int64_t _tag;
    std::string _owner_base, _group;
    std::vector<int> _fids;
    /// With band_freq_ids: the band, the frames' channels it planned from, and whether the comb
    /// carries none of it.
    std::vector<int> _band;
    gnss::CombWatch _watch; ///< under _m
    gnss::ChainComb _comb;  ///< under _m
    /// Its gnss_row; with a band, its channels set when planned.
    gnss_gpu::GpuRow _gpu;
    std::string _chain_name;
    bool _idle = false;
    int64_t _fft_len, _frame0_unix_ns;
    std::vector<uint8_t> _epl;

    std::vector<double> _pos; ///< elem_positions_enu from the reference element
    double _steer_sign, _tau_s;
    gnss::ElemSteer _steer;
    gnss::LaneDirection _lane;
    int _every;
    double _coh_min;
    std::vector<std::string> _geo_chains;
    double _geo_every_s, _geo_max_age_s, _geo_next = 0.0;

    // per slot
    std::vector<double> _t_prev, _geo_t;
    std::vector<int> _cnt;
    std::vector<std::complex<float>> _steer_buf;
    std::vector<std::complex<double>> _v, _dir;

    std::mutex _m; ///< guards the directions and the counters below
    long long _frames = 0, _untagged = 0;
    std::vector<long long> _records, _published;
};

#endif // GNSS_MIRROR_LANES_STAGE_HPP
