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

#include <memory> // for unique_ptr
#include <string> // for string

/**
 * @class GnssMirrorBand
 * @brief The mirror channels of a band (gnss::MirrorBand) from int8 I/Q samples: rotated for one
 *        satellite, mirror channel c is a replica of that satellite's real-code signals in
 *        channel c (GPS L2 P(Y) and M about 1227.6 MHz), to correlate other inputs against.
 *
 * Every in_buf frame gives an out_buf frame of mirror channels, and a direct_buf frame of the
 * band's own channels if there is one. Both hold [channel][time]: per channel, the frame's
 * blocks of gnss::MirrorBand::out_per_block() samples in order. Output sample m of a frame is at
 * input sample sample_seq + m * block samples / out_per_block(), one every 1 / channel_hz.
 * gnss::MirrorBand::rotation_cycles() gives a satellite's rotation from its carrier phase, as a
 * tracker on the same samples measures it.
 *
 * @buffer in_buf  int8 I/Q samples (bladeRFInput). Each frame starts at a multiple of the block
 *     length from sample 0, which makes the mirror's phase absolute.
 *     @buffer_format cint8
 *     @buffer_metadata GnssChanMetadata
 * @buffer out_buf The mirror channels.
 *     @buffer_format (max_freq_id - min_freq_id + 1) x (in_buf samples / block samples x
 *         samples per block) cfloat32
 *     @buffer_metadata GnssChanMetadata: in_buf's sample_seq
 * @buffer direct_buf (optional) The band's own channels, as out_buf.
 *     @buffer_format as out_buf
 *     @buffer_metadata GnssChanMetadata: in_buf's sample_seq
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
 */
class GnssMirrorBand : public kotekan::Stage {
public:
    GnssMirrorBand(kotekan::Config& config, const std::string& unique_name,
                   kotekan::bufferContainer& buffer_container);
    void main_thread() override;

private:
    Buffer* _in_buf;
    Buffer* _out_buf;
    Buffer* _direct_buf = nullptr;
    std::unique_ptr<gnss::MirrorBand> _band;
    size_t _blocks; ///< blocks per frame
};

#endif // GNSS_MIRROR_BAND_STAGE_HPP
