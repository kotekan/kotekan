/**
 * @file
 * @brief Unpack a CHORD 4+4b channelized stream to complex float for the search.
 *  - GnssChordDequantize : public kotekan::Stage
 */

#ifndef GNSS_CHORD_DEQUANTIZE_HPP
#define GNSS_CHORD_DEQUANTIZE_HPP

#include "Config.hpp"
#include "Stage.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"

#include <string>
#include <vector>

/**
 * @class GnssChordDequantize
 * @brief [hop][chan] 4+4b bytes -> [hop][chan] cfloat32.
 *
 * Converts CHORD's 4+4-bit channelized stream to the complex float @ref GnssChannelizedSearch
 * takes (the format of @ref fftwEngine's output). Acquisition runs on one element, so this is a
 * small stream and the conversion is not on a hot path.
 *
 * Decode: gnss44::unpack (high nibble = real, low nibble = imag, each stored as value + 8, as in
 * lib/testing/gpuSimulate.cpp). This is the layout of int4x2_swapped_withoffset_t (DataType.hpp),
 * whose component [0], the low nibble, is imag. Swapping the nibbles gives i*conj(x): the
 * magnitudes are unchanged, so power-only checks cannot see it, but the despread does not
 * match the replica. The imaginary part is negated, which the CHORD F-engine's output needs.
 * A stream of second-Nyquist-zone channels (gnss::Channelization) is the exception: its data
 * are the tapped channels' conjugated once more, so it is decoded with @c conjugate false.
 *
 * Output values are in lsb; the search normalizes.
 *
 * @conf in_buf        [hop][chan] 4+4b bytes (a GnssChordVoltageTap output, one element)
 * @conf out_buf       [hop][chan] cfloat32
 * @conf n_channels    channels in the input stream
 * @conf n_elements    must be 1 (default 1)
 * @conf element       must be 0 (default 0)
 * @conf samples_per_data_set  hops per frame
 * @conf conjugate     Bool (default true). False for a stream of second-Nyquist-zone channels.
 *
 * @conf band_freq_ids Int list, optional. The feed's band over every comb: each frame names its
 *                     channels (GnssChanMetadata::freq_ids), which must be in it.
 * @conf max_chan      Int, with band_freq_ids: n_channels, the most channels one comb has.
 * @conf mirror_freq_ids Int, with band_freq_ids, optional. Rename each channel f as
 *                     mirror_freq_ids - f on the way out (16384 for a second-Nyquist-zone band,
 *                     whose search names the physical channel). Default 0, names unchanged.
 *
 * Both buffers carry GnssChanMetadata; each frame's sample_seq and channel names are copied to
 * its output.
 */
class GnssChordDequantize : public kotekan::Stage {
public:
    GnssChordDequantize(kotekan::Config& config, const std::string& unique_name,
                        kotekan::bufferContainer& buffer_container);
    ~GnssChordDequantize() override = default;
    void main_thread() override;

private:
    Buffer* in_buf;
    Buffer* out_buf;
    int _n_chan;
    int _n_hops;
    bool _conjugate;
    std::vector<int> _band; ///< band_freq_ids, sorted; empty without
    int _mirror = 0;        ///< mirror_freq_ids, or 0
};

#endif // GNSS_CHORD_DEQUANTIZE_HPP
