#include "Config.hpp"          // for Config
#include "DataType.hpp"        // for float16_t
#include "NDArray.hpp"         // for GenericNDArray
#include "Stage.hpp"           // for Stage
#include "StageFactory.hpp"    // for REGISTER_KOTEKAN_STAGE
#include "Symbol.hpp"          // for Symbol
#include "Telescope.hpp"       // for Telescope, freq_id_t
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "chordMetadata.hpp"   // for chordMetadata, get_chord_metadata
#include "errors.h"            // for TEST_PASSED
#include "kotekanLogging.hpp"  // for FATAL_ERROR, INFO

#include <cmath>   // for floor, fabs, fmax
#include <cstddef> // for ptrdiff_t
#include <cstdint> // for uint8_t
#include <string>  // for string
#include <vector>  // for vector

/**
 * @brief Check that a tone lands in the right fine frequency of the quantized FRB beams.
 *
 * Reads the FRB3 beams written by cudaQuantize8 (`in_buf`) and their offsets and scales
 * (`offsetscale_buf`), and sums the decoded intensity over beams and times for each output
 * frequency. Each coarse frequency holds one tone, placed by `tone_offsets` as in
 * inventVoltageCHIME: its offset from the channel centre in MHz, in units of the channel width.
 *
 * The output must run high-to-low in MHz within each coarse frequency, as the CHIME FRB L1
 * nodes expect. For each coarse frequency, the fine frequency with the most power must be the
 * one that holds the tone in that layout, and it must exceed every other fine frequency by
 * `min_peak_ratio`. The metadata (`coarse_freq`, `freq_upchan_factor`, `freq_upchan_index`) must
 * describe the same layout. Ends the test after `num_frames_to_test` frames.
 */
class testFRB3Tone : public kotekan::Stage {
    const std::vector<double> tone_offsets =
        config.get<std::vector<double>>(unique_name, "tone_offsets");
    const double min_peak_ratio = config.get_default<double>(unique_name, "min_peak_ratio", 10.0);
    const int num_frames_to_test = config.get<int>(unique_name, "num_frames_to_test");

    Buffer* const in_buf;
    Buffer* const offsetscale_buf;

public:
    testFRB3Tone(kotekan::Config& config, const std::string& unique_name,
                 kotekan::bufferContainer& buffer_container) :
        Stage(config, unique_name, buffer_container,
              [](const kotekan::Stage& stage) {
                  return const_cast<kotekan::Stage&>(stage).main_thread();
              }),
        in_buf(get_buffer("in_buf")), offsetscale_buf(get_buffer("offsetscale_buf")) {
        in_buf->register_consumer(unique_name);
        offsetscale_buf->register_consumer(unique_name);
    }

    void main_thread() override {
        // The layout written by cudaQuantize8
        const std::vector<kotekan::Symbol> in_dimnames{"Ttilde256",     "R4",        "Fbar64",
                                                       "Ttilde16_lo16", "Rlo4",      "Fbar16_lo4",
                                                       "Fbarlo16",      "Ttildelo16"};
        const std::vector<kotekan::Symbol> offsetscale_dimnames{
            "Ttilde256", "R4", "Fbar64", "Ttilde16_lo16", "Rlo4", "Fbar16_lo4", "offset/scale"};
        const auto in_desc = in_buf->get_frame_desc<kotekan::GenericNDArray>();
        const auto offsetscale_desc = offsetscale_buf->get_frame_desc<kotekan::GenericNDArray>();
        if (!in_desc || in_desc->get_dimnames() != in_dimnames)
            FATAL_ERROR("Buffer {:s} does not have the layout of cudaQuantize8's beams",
                        in_buf->buffer_name);
        if (!offsetscale_desc || offsetscale_desc->get_dimnames() != offsetscale_dimnames)
            FATAL_ERROR(
                "Buffer {:s} does not have the layout of cudaQuantize8's offsets and scales",
                offsetscale_buf->buffer_name);
        const std::vector<std::ptrdiff_t> n = in_desc->get_extents();
        const std::vector<std::ptrdiff_t> m = offsetscale_desc->get_extents();
        for (int d = 0; d < 6; ++d)
            if (m.at(d) != n.at(d))
                FATAL_ERROR("Buffers {:s} and {:s} disagree in dimension {:d}", in_buf->buffer_name,
                            offsetscale_buf->buffer_name, d);
        if (n.at(0) != 1 || m.at(6) != 2)
            FATAL_ERROR("Unexpected extents of buffers {:s} and {:s}", in_buf->buffer_name,
                        offsetscale_buf->buffer_name);
        const std::ptrdiff_t num_frequencies = n.at(2) * n.at(5) * n.at(6);
        const std::ptrdiff_t num_coarse = tone_offsets.size();
        if (num_coarse == 0 || num_frequencies % num_coarse != 0)
            FATAL_ERROR("{:d} tone_offsets do not divide the {:d} frequencies", num_coarse,
                        num_frequencies);
        const std::ptrdiff_t num_fine = num_frequencies / num_coarse;

        const Telescope& tel = Telescope::instance();
        const int zone_sign = tel.nyquist_zone() % 2 ? +1 : -1;

        for (int frame_index = 0; frame_index < num_frames_to_test; ++frame_index) {
            const int frame_id = frame_index % in_buf->num_frames;
            const std::uint8_t* const beams = in_buf->wait_for_full_frame(unique_name, frame_id);
            if (!beams)
                return;
            const float16_t* const offsetscale = reinterpret_cast<const float16_t*>(
                offsetscale_buf->wait_for_full_frame(unique_name, frame_id));
            if (!offsetscale)
                return;

            // Sum the decoded intensity over beams and times
            std::vector<double> power(num_frequencies, 0.0);
            for (std::ptrdiff_t beam_outer = 0; beam_outer < n.at(1); ++beam_outer)
                for (std::ptrdiff_t freq_outer = 0; freq_outer < n.at(2); ++freq_outer)
                    for (std::ptrdiff_t time_outer = 0; time_outer < n.at(3); ++time_outer)
                        for (std::ptrdiff_t beam_packet = 0; beam_packet < n.at(4); ++beam_packet)
                            for (std::ptrdiff_t freq_packet = 0; freq_packet < n.at(5);
                                 ++freq_packet) {
                                const std::ptrdiff_t chunk =
                                    freq_packet
                                    + n.at(5)
                                          * (beam_packet
                                             + n.at(4)
                                                   * (time_outer
                                                      + n.at(3)
                                                            * (freq_outer + n.at(2) * beam_outer)));
                                const float offset = float(offsetscale[2 * chunk + 0]);
                                const float scale = float(offsetscale[2 * chunk + 1]);
                                for (std::ptrdiff_t freq_chunk = 0; freq_chunk < n.at(6);
                                     ++freq_chunk) {
                                    const std::ptrdiff_t freq =
                                        freq_chunk + n.at(6) * (freq_packet + n.at(5) * freq_outer);
                                    for (std::ptrdiff_t time_chunk = 0; time_chunk < n.at(7);
                                         ++time_chunk) {
                                        const std::uint8_t i =
                                            beams[time_chunk
                                                  + n.at(7) * (freq_chunk + n.at(6) * chunk)];
                                        // 0 marks a masked sample
                                        if (i != 0)
                                            power.at(freq) += offset + scale * i;
                                    }
                                }
                            }

            const auto meta = get_chord_metadata(in_buf, frame_id);
            const std::vector<int> coarse_freq = meta->get_coarse_freq();
            const std::vector<int> freq_upchan_factor = meta->get_freq_upchan_factor();
            const std::vector<int> freq_upchan_index = meta->get_freq_upchan_index();
            if (std::ptrdiff_t(coarse_freq.size()) != num_frequencies
                || std::ptrdiff_t(freq_upchan_factor.size()) != num_frequencies
                || std::ptrdiff_t(freq_upchan_index.size()) != num_frequencies)
                FATAL_ERROR("The metadata of buffer {:s} does not describe {:d} frequencies",
                            in_buf->buffer_name, num_frequencies);

            for (std::ptrdiff_t coarse = 0; coarse < num_coarse; ++coarse) {
                // The tone's fine frequency, counting high-to-low in MHz
                const double offset = tone_offsets.at(coarse);
                const std::ptrdiff_t expected = std::floor((0.5 - offset) * num_fine);
                if (!(expected >= 0 && expected < num_fine))
                    FATAL_ERROR("tone_offsets[{:d}] = {:g} is outside the coarse channel", coarse,
                                offset);

                std::ptrdiff_t peak = 0;
                for (std::ptrdiff_t fine = 1; fine < num_fine; ++fine)
                    if (power.at(coarse * num_fine + fine) > power.at(coarse * num_fine + peak))
                        peak = fine;
                const double peak_power = power.at(coarse * num_fine + peak);
                double other_power = 0;
                for (std::ptrdiff_t fine = 0; fine < num_fine; ++fine)
                    if (fine != peak)
                        other_power = std::fmax(other_power, power.at(coarse * num_fine + fine));
                INFO("Frame {:d}, coarse frequency {:d}: tone in fine frequency {:d}, expected "
                     "{:d}; power {:g}, next largest {:g}",
                     frame_index, coarse, peak, expected, peak_power, other_power);
                if (peak != expected)
                    FATAL_ERROR("Frame {:d}, coarse frequency {:d}: the tone is in fine frequency "
                                "{:d}, expected {:d}",
                                frame_index, coarse, peak, expected);
                if (!(peak_power > min_peak_ratio * other_power))
                    FATAL_ERROR("Frame {:d}, coarse frequency {:d}: the tone's power {:g} is not "
                                "{:g} times the next largest {:g}",
                                frame_index, coarse, peak_power, min_peak_ratio, other_power);

                // The metadata must place each fine frequency where the data has it
                const int freq_id = coarse_freq.at(coarse * num_fine);
                const double freq_MHz = tel.to_freq_MHz(freq_id_t(freq_id));
                const double width_MHz = tel.freq_width_MHz(freq_id_t(freq_id));
                for (std::ptrdiff_t fine = 0; fine < num_fine; ++fine) {
                    const std::ptrdiff_t freq = coarse * num_fine + fine;
                    if (coarse_freq.at(freq) != freq_id || freq_upchan_factor.at(freq) != num_fine)
                        FATAL_ERROR("Frame {:d}, frequency {:d}: metadata coarse_freq={:d}, "
                                    "freq_upchan_factor={:d}, expected {:d}, {:d}",
                                    frame_index, freq, coarse_freq.at(freq),
                                    freq_upchan_factor.at(freq), freq_id, num_fine);
                    // freq_upchan_index counts in baseband frequency, which an even Nyquist zone
                    // runs opposite to MHz
                    const double meta_offset =
                        zone_sign * ((freq_upchan_index.at(freq) + 0.5) / num_fine - 0.5);
                    const double layout_offset = 0.5 - (fine + 0.5) / num_fine;
                    if (std::fabs(meta_offset - layout_offset) > 0.25 / num_fine)
                        FATAL_ERROR("Frame {:d}, frequency {:d}: metadata freq_upchan_index={:d} "
                                    "describes {:.6f} MHz, but the output holds {:.6f} MHz",
                                    frame_index, freq, freq_upchan_index.at(freq),
                                    freq_MHz + meta_offset * width_MHz,
                                    freq_MHz + layout_offset * width_MHz);
                }
            }

            in_buf->mark_frame_empty(unique_name, frame_id);
            offsetscale_buf->mark_frame_empty(unique_name, frame_id);
        }

        INFO("All {:d} frames passed", num_frames_to_test);
        TEST_PASSED();
    }
};

REGISTER_KOTEKAN_STAGE(testFRB3Tone);
