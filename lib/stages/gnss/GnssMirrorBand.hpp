/**
 * @file
 * @brief A band's channels on a fixed channel grid, mirrored about a carrier.
 *  - GnssMirrorBand : public kotekan::Stage
 */

#ifndef GNSS_MIRROR_BAND_STAGE_HPP
#define GNSS_MIRROR_BAND_STAGE_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "gnssMirrorBand.hpp"  // for MirrorBand
#include "restServer.hpp"      // for connectionInstance

#include "json.hpp" // for json

#include <cstdint> // for int64_t
#include <memory>  // for unique_ptr
#include <mutex>   // for mutex
#include <string>  // for string

/**
 * @class GnssMirrorBand
 * @brief The mirror channels of a band (gnss::MirrorBand) from int8 I/Q samples: rotated for one
 *        satellite, mirror channel c is a replica of that satellite's real-code signals in
 *        channel c (GPS L2 P(Y) and M about 1227.6 MHz), to correlate other inputs against.
 *
 * Every in_buf frame gives an out_buf frame of mirror channels, and a direct_buf frame of the
 * band's own channels if there is one. Both hold [channel][time]: per channel, the frame's
 * blocks of gnss::MirrorBand::out_per_block() samples in order, one every 1 / channel_hz.
 *
 * Once set_clock gives the GPS time of sample 0, the output samples are moved later by up to
 * one channel sample (gnss::MirrorBand::set_shift) so that each falls on the grid of another
 * instrument's channel samples: GPS times grid_offset_ns past an even GPS second, plus whole
 * channel samples. The output frames' sample_seq is then the GPS time of their first sample,
 * in ns since the GPS epoch, and output sample m is at GPS time sample_seq + m / channel_hz.
 * Until then they go out with sample_seq -1.
 *
 * A satellite's rotation (gnss::MirrorBand::rotation_cycles) is twice its carrier phase
 * relative to carrier_hz at the sample's time. The LO runs at lo_hz + lo_err_hz (get_clock,
 * gnss::lo_err_hz): a phase measured from a combiner's adr_cycles (mirror_phase.py) already
 * includes the -lo_err_hz cycles per second; a predicted one must add them.
 *
 * @buffer in_buf  int8 I/Q samples (bladeRFInput). Each frame starts at a multiple of the block
 *     length from sample 0, which makes the mirror's phase absolute.
 *     @buffer_format cint8
 *     @buffer_metadata GnssChanMetadata
 * @buffer out_buf The mirror channels.
 *     @buffer_format (max_freq_id - min_freq_id + 1) x (in_buf samples / block samples x
 *         samples per block) cfloat32
 *     @buffer_metadata GnssChanMetadata: sample_seq is the GPS time of the first sample, ns,
 *         or -1 before set_clock
 * @buffer direct_buf (optional) The band's own channels, as out_buf.
 *     @buffer_format as out_buf
 *     @buffer_metadata GnssChanMetadata: as out_buf's
 *
 * @conf sample_rate  Double. Hz.
 * @conf freq         Double. The samples' centre frequency (the LO), MHz, as bladeRFInput's.
 * @conf carrier_hz   Double. The carrier to mirror about, Hz (GPS L2: 1227.6e6).
 * @conf channel_hz   Double. Channel spacing, Hz (CHORD: 195312.5); channel c is centred on
 *                    c * channel_hz.
 * @conf min_freq_id  Int. The first channel.
 * @conf max_freq_id  Int. The last channel.
 * @conf fftw_wisdom  String (default none). FFTW wisdom holding the block transform, made with
 *                    `fftwf-wisdom -m -o FILE cof<block samples>` on the host that runs it.
 *                    Without it the transform's plan is estimated: at 122.88 MSPS that runs
 *                    about 1.6 times slower.
 * @conf grid_offset_ns Int (default 0). Where the output samples fall: this many ns past an
 *                    even GPS second, modulo 1 / channel_hz. For CHORD, (frame0 in GPS ns +
 *                    its receiver clock offset) mod 5120.
 *
 * @par REST
 * POST `<unique_name>/set_clock`: {gpst0_ns, grid_offset_ns (optional)}: the GPS time of input
 * sample 0 at the antenna, in ns since the GPS epoch, as the receiver's clock solution gives
 * it, and optionally a new grid_offset_ns. Used from the next frame. GET
 * `<unique_name>/get_clock`: {gpst0_ns (null before set_clock), grid_offset_ns, shift_samples,
 * sample_rate, lo_hz, carrier_hz, channel_hz}.
 */
class GnssMirrorBand : public kotekan::Stage {
public:
    GnssMirrorBand(kotekan::Config& config, const std::string& unique_name,
                   kotekan::bufferContainer& buffer_container);
    ~GnssMirrorBand() override;
    void main_thread() override;

private:
    void set_clock_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    void get_clock_callback(kotekan::connectionInstance& conn);

    Buffer* _in_buf;
    Buffer* _out_buf;
    Buffer* _direct_buf = nullptr;
    std::unique_ptr<gnss::MirrorBand> _band;
    size_t _blocks; ///< blocks per frame
    double _sample_rate, _lo_hz, _lo_err_hz, _carrier_hz, _channel_hz;
    int64_t _period_ns; ///< 1 / channel_hz

    std::mutex _m; ///< guards the clock
    int64_t _gpst0_ns = -1;
    int64_t _grid_offset_ns;
    double _shift = 0; ///< the shift in use, input samples
};

#endif // GNSS_MIRROR_BAND_STAGE_HPP
