#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "StageFactory.hpp"    // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"       // for Telescope
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "bufferGains.hpp"     // for gainsReader, gainsRecord, gains_frame_desc
#include "chordMetadata.hpp"   // for chordMetadata, get_chord_metadata
#include "kotekanLogging.hpp"  // for DEBUG, FATAL_ERROR, INFO

#include "fmt.hpp" // for compile_string_to_view, format

#include <algorithm>  // for clamp, max, min
#include <array>      // for array
#include <cassert>    // for assert
#include <cmath>      // for exp2, hypot, isfinite, isnan, lrint, sqrt, INFINITY, M_PI
#include <complex>    // for complex, imag, polar, real
#include <cstddef>    // for ptrdiff_t
#include <cstdint>    // for int8_t, int32_t
#include <functional> // for function
#include <memory>     // for allocator, __shared_ptr_access, shared_ptr
#include <optional>   // for optional
#include <string>     // for basic_string, string
#include <vector>     // for vector


/**
 * @class calcBBPhase
 * @brief Produce the baseband beamforming phases `A` and scale `S`.
 *
 * One phase matrix is produced per beam position frame and per bad feed mask frame; frame `k` of
 * each stream covers the same FPGA samples, so the three must have the same lifetime. Phases of
 * bad feeds are zero. A beam whose position is (NaN, NaN) is off: its phases are zero, and so
 * is its voltage.
 *
 * The phase of input d for a beam at n is the conjugate of the phase a source at n gives the
 * voltage of that input. In an odd Nyquist zone the voltage has the phase +2π ν n·r_d / c, as
 * measured on the CHORD pathfinder; in an even zone, as on CHIME, the sampled signal is
 * conjugated, and the voltage has the opposite phase.
 *
 * With the optional `gains` buffer, each phase is multiplied by a weight w from the complex gain
 * g of its input. The gains have an amplitude and a phase, in the convention of the N2 files: the
 * calibrated voltage of an input is g E. The weight is 1/conj(g) = g/|g|^2 times a real factor.
 * It removes the phase of the input and weights the inputs by 1/|g|; with inputs of equal noise,
 * as the F-engine's digital gains make them, that maximizes the signal-to-noise ratio of the
 * beam. An input whose gain is 0 or not finite has weight 0. Without gains, all weights are 1.
 *
 * The phases use the int8 range in each frequency and polarization: the good input with the
 * largest weight has |A| = 127.5, and bad feeds do not count. The scale S then makes the noise of
 * each beam the same, whatever the gains and bad feeds: S = bb_gain 2^24 / sqrt(Σ |A|^2), from
 * the quantized phases of that beam, frequency and polarization. With inputs of equal noise
 * sigma, a beam has noise bb_gain sigma before quantization. S is 0 for a beam that is off.
 *
 * With `bb_voltage_scale` in place of `bb_gain`, the beams are calibrated voltages. The beam
 * voltage is the mean of the calibrated voltages g E of the good inputs, phased to the beam and
 * weighted by 1/|g|^2; the beamformer's J is bb_voltage_scale times that, at every frequency and
 * polarization and whatever the bad feeds: S = bb_voltage_scale 2^24 127.5 min|g| / Σ |A|^2,
 * with the smallest |g| of the good inputs. The noise of a beam then follows the gains and the
 * number of good inputs. Where the gains put S outside [1, 2^31), S is 0 and the beam is off at
 * that frequency and polarization.
 *
 * Gains frame `k` applies to phase frame `k`, as for the bad feed mask, so the gains must have
 * the lifetime of the phases. A log line reports each change of the gains' update_id. The
 * optional `gains_record` buffer records which gains the phases use from which FPGA sample (see
 * gainsRecord).
 *
 * @par Buffers
 * @buffer bb_beam_positions The beam positions, [B][X/Y], float32
 * @buffer bf_mask           The bad feed mask, [Tbf=1][P][D], int8, 1 = good
 * @buffer gains             Optional. The gains, [Tg=1][F][P][D][C], float32
 * @buffer gains_record      Optional, with `gains`. The `update_id` of the gains in force from
 *                           the record's `fpga_seq_num` on, [gains_update_id_length], uint8,
 *                           NUL-padded
 * @buffer bb_phase          The phases, [Tbb=1][F][P][B][D][C], int8
 * @buffer bb_scale          The scale, [Tbb=1][F][P][B], int32; one frame per phase matrix
 *
 * @conf bb_phase_lifetime_in_samples Int. How many FPGA samples one phase matrix covers.
 * @conf bb_gain             Double. The noise of a beam in units of the noise of an input,
 *                           before quantization. Not with `bb_voltage_scale`.
 * @conf bb_voltage_scale    Double. The beam voltage J of a calibrated beam voltage of 1, in
 *                           place of `bb_gain`.
 * @conf frequency_channels  Array of Int, optional. The frequency IDs of the `F` axis. If not
 *                           given, they are the `coarse_freq` of the first beam position frame
 *                           (setBBBeams copies them from its metadata source).
 * @conf gains_record_period Int, default 0. If not 0, `gains_record` also gets a frame every
 *                           this many phase matrices, so that a consumer that missed a record
 *                           gets it again.
 */
class calcBBPhase : public kotekan::Stage {
    // Telescope setup
    const int num_components = config.get<int>(unique_name, "num_components");
    const int num_dishes = config.get<int>(unique_name, "num_dishes");
    const int num_polarizations = config.get<int>(unique_name, "num_polarizations");
    const int num_frequencies = config.get<int>(unique_name, "num_frequencies");
    const int num_times = config.get<int>(unique_name, "num_times");
    const int num_elements = num_dishes * num_polarizations;

    // Empty until the first beam position frame if not configured
    std::vector<int> frequency_channels =
        config.get_default<std::vector<int>>(unique_name, "frequency_channels", {});

    // Baseband beamformer setup
    const int bb_num_beams = config.get<int>(unique_name, "bb_num_beams");
    // The noise of a beam in units of the noise of an input, or 0 with bb_voltage_scale
    const double bb_gain = config.get_default<double>(unique_name, "bb_gain", 0.0);
    // J of a calibrated beam voltage of 1, or 0 with bb_gain
    const double bb_voltage_scale =
        config.get_default<double>(unique_name, "bb_voltage_scale", 0.0);

    // Each phase matrix is valid for this many FPGA samples. It is the cadence at which this
    // stage produces frames, and the `dimscaling` of the phase matrix's leading time axis.
    const std::int64_t bb_phase_lifetime_in_samples =
        config.get<std::int64_t>(unique_name, "bb_phase_lifetime_in_samples");

    const std::int64_t gains_record_period =
        config.get_default<std::int64_t>(unique_name, "gains_record_period", 0);

    const std::ptrdiff_t bb_beam_positions_frame_size [[maybe_unused]] =
        sizeof(float) * 2 * bb_num_beams;
    const std::ptrdiff_t A_frame_size [[maybe_unused]] = sizeof(std::int8_t) * num_components
                                                         * num_dishes * bb_num_beams
                                                         * num_polarizations * num_frequencies;
    const std::ptrdiff_t S_frame_size [[maybe_unused]] =
        sizeof(std::int32_t) * bb_num_beams * num_polarizations * num_frequencies;

    // Buffers
    Buffer* const bb_beam_positions_buffer;
    Buffer* const bf_mask_buffer;
    Buffer* const gains_buffer;        // optional
    Buffer* const gains_record_buffer; // optional
    std::optional<gainsReader> gains_reader;
    std::optional<gainsRecord> gains_record;
    Buffer* const A_buffer;
    Buffer* const S_buffer;

    // The gain of each input, [F][P][D], as its phase g/|g| and |g|. An input that does not
    // contribute has |g| = 0. All 1 without the gains buffer.
    std::vector<std::complex<float>> gain_phasors;
    std::vector<float> gain_abs;

    /// Set `gain_phasors` and `gain_abs` from `gains`, [F][P][D][C]
    void set_gains(const float* const gains) {
        for (std::size_t i = 0; i < gain_abs.size(); ++i) {
            const float a = std::hypot(gains[2 * i], gains[2 * i + 1]);
            if (!(std::isfinite(a) && a > 0)) {
                gain_phasors[i] = 0;
                gain_abs[i] = 0;
                continue;
            }
            gain_phasors[i] = std::complex<float>(gains[2 * i] / a, gains[2 * i + 1] / a);
            gain_abs[i] = a;
        }
    }

public:
    calcBBPhase(kotekan::Config& config, const std::string& unique_name,
                kotekan::bufferContainer& buffer_container) :
        Stage(config, unique_name, buffer_container,
              [](const kotekan::Stage& stage) {
                  return const_cast<kotekan::Stage&>(stage).main_thread();
              }),
        bb_beam_positions_buffer(get_buffer("bb_beam_positions")),
        bf_mask_buffer(get_buffer("bf_mask")),
        gains_buffer(config.exists(unique_name, "gains") ? get_buffer("gains") : nullptr),
        gains_record_buffer(config.exists(unique_name, "gains_record") ? get_buffer("gains_record")
                                                                       : nullptr),
        A_buffer(get_buffer("bb_phase")), S_buffer(get_buffer("bb_scale")),
        gain_phasors(std::size_t(num_frequencies) * num_elements, std::complex<float>(1, 0)),
        gain_abs(std::size_t(num_frequencies) * num_elements, 1.0f)
    //
    {
        assert(bb_beam_positions_buffer);
        assert(bf_mask_buffer);
        assert(A_buffer);
        assert(S_buffer);
        bb_beam_positions_buffer->register_consumer(unique_name);
        bf_mask_buffer->register_consumer(unique_name);
        if (gains_buffer) {
            gains_reader.emplace(gains_buffer, unique_name);
            // Gains frame `k` is applied to phase frame `k`, so the gains must have our lifetime
            gains_buffer->require_frame_desc(gains_frame_desc(
                bb_phase_lifetime_in_samples, num_frequencies, num_polarizations, num_dishes));
        }
        if (gains_record_buffer && !gains_buffer)
            FATAL_ERROR("gains_record needs gains");
        if (gains_record_buffer)
            gains_record.emplace(gains_record_buffer, unique_name, gains_record_period);
        A_buffer->register_producer(unique_name);
        S_buffer->register_producer(unique_name);

        bb_beam_positions_buffer->require_frame_desc(kotekan::NDArray<float, 2>::describe(
            "bb_beam_positions", {bb_num_beams, 2}, {"B", "X/Y"}, {1, 1}));

        // Mask frame `k` is applied to phase frame `k`, so the mask must have our lifetime
        bf_mask_buffer->require_frame_desc(kotekan::NDArray<std::int8_t, 3>::describe(
            "bf_mask", {1, num_polarizations, num_dishes}, {"Tbf", "P", "D"},
            {bb_phase_lifetime_in_samples, 1, 1}));

        // The leading axis has length 1 and carries the lifetime as its `dimscaling`; that is how
        // the GPU ring buffer learns how many FPGA samples one phase matrix covers. Same shape as
        // the bad feed mask's "Tbf" axis.
        A_buffer->require_frame_desc(kotekan::NDArray<std::int8_t, 6>::describe(
            "A", {1, num_frequencies, num_polarizations, bb_num_beams, num_dishes, num_components},
            {"Tbb", "F", "P", "B", "D", "C"}, {bb_phase_lifetime_in_samples, 1, 1, 1, 1, 1}));

        S_buffer->require_frame_desc(kotekan::NDArray<std::int32_t, 4>::describe(
            "S", {1, num_frequencies, num_polarizations, bb_num_beams}, {"Tbb", "F", "P", "B"},
            {bb_phase_lifetime_in_samples, 1, 1, 1}));

        const double scale = bb_gain + bb_voltage_scale;
        if (bb_gain * bb_voltage_scale != 0 || !(scale > 0 && std::isfinite(scale)))
            FATAL_ERROR("One of bb_gain ({:g}) and bb_voltage_scale ({:g}) must be given, and "
                        "be positive",
                        bb_gain, bb_voltage_scale);
    }

    virtual ~calcBBPhase() {}

    void main_thread() override {
        if (stop_thread)
            return;

        // Telescope
        const Telescope& telescope = Telescope::instance();

        // The sign of the phases; see the class comment
        const float phase_sign = telescope.nyquist_zone() % 2 == 1 ? -1 : +1;

        // Get dish positions (in the Telescope's GRID frame in meters).
        const std::vector<vec3d_t> feed_pos_m =
            telescope.get_feed_positions_m(num_elements, telescope.fiducial_element_order());
        assert(std::ptrdiff_t(feed_pos_m.size()) == num_elements);

        // The largest |A| of a frequency and polarization. The beamformer computes
        // J = S / 2^24 Σ A E.
        const float bb_amplitude = 127.5f;

        // Frequencies, set with the first beam position frame
        std::vector<float> frequencies(num_frequencies); // [Hz]
        const std::vector<int> freq_upchan_factor(num_frequencies, 1);
        const std::vector<int> freq_upchan_index(num_frequencies, 0);

        // [F][P][D] as read from the gains buffer
        std::vector<std::complex<float>> gains(gain_abs.size());
        // Scales of the last phase matrix that the gains put out of range
        int num_S_out_of_range = 0;

        // Check buffer sizes
        assert(std::ptrdiff_t(bb_beam_positions_buffer->frame_size)
               == bb_beam_positions_frame_size);
        assert(std::ptrdiff_t(A_buffer->frame_size) == A_frame_size);
        assert(std::ptrdiff_t(S_buffer->frame_size) == S_frame_size);

        // `frame_index` counts all frames produced, not just the current slot: it must keep
        // increasing so that the phase matrices form one continuous stream.
        for (std::int64_t frame_index = 0; !stop_thread; ++frame_index) {
            const int bb_beam_positions_frame_id =
                frame_index % bb_beam_positions_buffer->num_frames;
            const int bf_mask_frame_id = frame_index % bf_mask_buffer->num_frames;
            const int A_frame_id = frame_index % A_buffer->num_frames;
            const int S_frame_id = frame_index % S_buffer->num_frames;

            // Wait for buffers. Blocking here paces production to the consumers.
            DEBUG("[{:s}/{:d}] Waiting for buffer...", bb_beam_positions_buffer->buffer_name,
                  frame_index);
            const float* const bb_beam_positions_frame = static_cast<const float*>(
                static_cast<const void*>(bb_beam_positions_buffer->wait_for_full_frame(
                    unique_name, bb_beam_positions_frame_id)));
            if (!bb_beam_positions_frame)
                return;
            std::vector<bool> beam_is_off(bb_num_beams);
            for (int beam = 0; beam < bb_num_beams; ++beam) {
                const float n_x = bb_beam_positions_frame[2 * beam + 0];
                const float n_y = bb_beam_positions_frame[2 * beam + 1];
                beam_is_off[beam] = std::isnan(n_x) && std::isnan(n_y);
                if (!beam_is_off[beam] && (!std::isfinite(n_x) || !std::isfinite(n_y)))
                    FATAL_ERROR("{:s}[{:d}]: beam {:d} has a non-finite position ({:g}, {:g})",
                                bb_beam_positions_buffer->buffer_name, bb_beam_positions_frame_id,
                                beam, n_x, n_y);
            }

            // Get timing info from beam positions buffer.
            const auto& bb_beam_positions_meta = get_chord_metadata(
                bb_beam_positions_buffer->get_metadata(bb_beam_positions_frame_id));
            const std::uint64_t seq_num = bb_beam_positions_meta->get_fpga_seq_num();
            // One phase matrix per beam position frame, so the two cadences must agree;
            // otherwise the sequence numbers would advance at a different rate than the GPU
            // consumers assume.
            if (std::int64_t(bb_beam_positions_meta->get_time_downsampling_fpga())
                != bb_phase_lifetime_in_samples)
                FATAL_ERROR("{:s} advances by {:d} FPGA samples per frame, but "
                            "bb_phase_lifetime_in_samples is {:d}; they must be equal",
                            bb_beam_positions_buffer->buffer_name,
                            bb_beam_positions_meta->get_time_downsampling_fpga(),
                            bb_phase_lifetime_in_samples);

            if (frame_index == 0) {
                if (frequency_channels.empty()) {
                    if (!bb_beam_positions_meta->has_coarse_freq())
                        FATAL_ERROR("frequency_channels is not set, and {:s} has no coarse_freq",
                                    bb_beam_positions_buffer->buffer_name);
                    frequency_channels = bb_beam_positions_meta->get_coarse_freq();
                }
                if (std::ptrdiff_t(frequency_channels.size()) != num_frequencies)
                    FATAL_ERROR("There are {:d} frequency channels, but num_frequencies is {:d}",
                                frequency_channels.size(), num_frequencies);
                for (int freq = 0; freq < num_frequencies; ++freq) {
                    const freq_id_t channel = static_cast<freq_id_t>(frequency_channels.at(freq));
                    frequencies.at(freq) = telescope.to_freq_MHz(channel) * 1.0e+6f;
                }
            }

            if (gains_reader) {
                const std::string previous_id = gains_reader->update_id();
                if (!gains_reader->read(frequency_channels, seq_num, gains))
                    return;
                set_gains(reinterpret_cast<const float*>(gains.data()));
                if (frame_index == 0 || gains_reader->update_id() != previous_id)
                    INFO("Gains '{:s}' from {:s}[{:d}] apply from FPGA sample {:d}",
                         gains_reader->update_id(), gains_buffer->buffer_name,
                         gains_reader->frame_id(), seq_num);
            }

            DEBUG("[{:s}/{:d}] Waiting for buffer...", bf_mask_buffer->buffer_name, frame_index);
            const std::int8_t* const bf_mask_frame =
                static_cast<const std::int8_t*>(static_cast<const void*>(
                    bf_mask_buffer->wait_for_full_frame(unique_name, bf_mask_frame_id)));
            if (!bf_mask_frame)
                return;

            DEBUG("[{:s}/{:d}] Waiting for buffer...", A_buffer->buffer_name, frame_index);
            std::complex<std::int8_t>* const A_frame = static_cast<std::complex<std::int8_t>*>(
                static_cast<void*>(A_buffer->wait_for_empty_frame(unique_name, A_frame_id)));
            if (!A_frame)
                return;

            DEBUG("[{:s}/{:d}] Waiting for buffer...", S_buffer->buffer_name, frame_index);
            std::int32_t* const S_frame = static_cast<std::int32_t*>(
                static_cast<void*>(S_buffer->wait_for_empty_frame(unique_name, S_frame_id)));
            if (!S_frame)
                return;

            // Set A metadata
            A_buffer->allocate_new_metadata_object(A_frame_id);
            const auto& A_meta = get_chord_metadata(A_buffer->get_metadata(A_frame_id));
            A_meta->set_from_frame_desc(A_buffer->get_frame_desc<kotekan::GenericNDArray>());
            A_meta->set_fpga_seq_num(seq_num);
            A_meta->set_time_downsampling_fpga(bb_phase_lifetime_in_samples);
            A_meta->set_coarse_freq(frequency_channels);
            A_meta->set_freq_upchan_factor(freq_upchan_factor);
            A_meta->set_freq_upchan_index(freq_upchan_index);
            A_meta->check_frame_desc(A_buffer->get_frame_desc<kotekan::GenericNDArray>());

            // Set S metadata
            S_buffer->allocate_new_metadata_object(S_frame_id);
            const auto& S_meta = get_chord_metadata(S_buffer->get_metadata(S_frame_id));
            S_meta->set_from_frame_desc(S_buffer->get_frame_desc<kotekan::GenericNDArray>());
            S_meta->set_fpga_seq_num(seq_num);
            S_meta->set_time_downsampling_fpga(bb_phase_lifetime_in_samples);
            S_meta->set_coarse_freq(frequency_channels);
            S_meta->set_freq_upchan_factor(freq_upchan_factor);
            S_meta->set_freq_upchan_index(freq_upchan_index);
            S_meta->check_frame_desc(S_buffer->get_frame_desc<kotekan::GenericNDArray>());

            // The geometric delay of each element for each beam, [B][E] in seconds
            std::vector<float> delays(std::size_t(bb_num_beams) * num_elements);
            for (int beam = 0; beam < bb_num_beams; ++beam) {
                const float c0 = 299792458.0f; // speed of light in vacuum [m/s]
                // Buffered beam positions are nx & ny cartesian components in GRID frame.
                // |n| = 1.0. At the horizon, rounding can give n_x^2 + n_y^2 > 1.
                const float n_x = bb_beam_positions_frame[2 * beam + 0];
                const float n_y = bb_beam_positions_frame[2 * beam + 1];
                const float n_z = std::sqrt(std::max(0.0f, 1 - (n_x * n_x + n_y * n_y)));
                for (int element = 0; element < num_elements; ++element) {
                    // Dish positions are cartesian components in GRID frame in meters.
                    const float dish_x = feed_pos_m.at(element)[0];
                    const float dish_y = feed_pos_m.at(element)[1];
                    const float dish_z = feed_pos_m.at(element)[2];
                    delays[std::size_t(beam) * num_elements + element] =
                        n_x * dish_x / c0 + n_y * dish_y / c0 + n_z * dish_z / c0;
                }
            }

            // Set A and S
            {
                const std::ptrdiff_t str_dish = 1;
                const std::ptrdiff_t str_beam = str_dish * num_dishes;
                const std::ptrdiff_t str_polr = str_beam * bb_num_beams;
                const std::ptrdiff_t str_freq = str_polr * num_polarizations;
                const std::ptrdiff_t S_str_beam = 1;
                const std::ptrdiff_t S_str_polr = S_str_beam * bb_num_beams;
                const std::ptrdiff_t S_str_freq = S_str_polr * num_polarizations;
                std::vector<std::complex<float>> weights(num_dishes);
                int out_of_range = 0;
                for (int freq = 0; freq < num_frequencies; ++freq) {
                    const float two_pi_f = 2 * float(M_PI) * frequencies.at(freq);
                    for (int polr = 0; polr < num_polarizations; ++polr) {
                        // The weights relative to the largest, that of the smallest |g| of the
                        // good inputs. Bad feeds and inputs without a gain have weight 0.
                        const std::size_t fp_offset =
                            (std::size_t(freq) * num_polarizations + polr) * num_dishes;
                        float min_abs_g = INFINITY;
                        for (int dish = 0; dish < num_dishes; ++dish) {
                            const float abs_g = gain_abs[fp_offset + dish];
                            if (bf_mask_frame[dish + polr * num_dishes] && abs_g > 0)
                                min_abs_g = std::min(min_abs_g, abs_g);
                        }
                        for (int dish = 0; dish < num_dishes; ++dish) {
                            const float abs_g = gain_abs[fp_offset + dish];
                            if (bf_mask_frame[dish + polr * num_dishes] && abs_g > 0)
                                weights[dish] =
                                    gain_phasors[fp_offset + dish] * (min_abs_g / abs_g);
                            else
                                weights[dish] = 0;
                        }

                        for (int beam = 0; beam < bb_num_beams; ++beam) {
                            // Σ |A|^2 of the quantized phases
                            std::int64_t sum_abs2_A = 0;
                            for (int dish = 0; dish < num_dishes; ++dish) {
                                const std::ptrdiff_t idx = str_dish * dish + str_beam * beam
                                                           + str_polr * polr + str_freq * freq;
                                assert(idx >= 0
                                       && idx < std::ptrdiff_t(A_buffer->frame_size
                                                               / sizeof *A_frame));
                                const int element = dish + polr * num_dishes;
                                // Beams that are off have no phases
                                if (beam_is_off[beam]) {
                                    A_frame[idx] = std::complex<std::int8_t>(0, 0);
                                    continue;
                                }
                                using std::clamp, std::lrint, std::polar;
                                const float phi =
                                    phase_sign * two_pi_f
                                    * delays[std::size_t(beam) * num_elements + element];
                                // |A| is at most bb_amplitude, since no weight is larger than 1
                                const std::complex<float> A =
                                    polar(bb_amplitude, phi) * weights[dish];
                                const int A_re = clamp(int(lrint(real(A))), -127, +127);
                                const int A_im = clamp(int(lrint(imag(A))), -127, +127);
                                A_frame[idx] = std::complex<std::int8_t>(A_re, A_im);
                                sum_abs2_A += A_re * A_re + A_im * A_im;
                            }

                            const std::ptrdiff_t S_idx =
                                S_str_beam * beam + S_str_polr * polr + S_str_freq * freq;
                            assert(S_idx >= 0
                                   && S_idx
                                          < std::ptrdiff_t(S_buffer->frame_size / sizeof *S_frame));
                            if (sum_abs2_A == 0) {
                                S_frame[S_idx] = 0;
                                continue;
                            }
                            double S =
                                bb_voltage_scale > 0
                                    ? bb_voltage_scale * std::exp2(24) * bb_amplitude * min_abs_g
                                          / double(sum_abs2_A)
                                    : bb_gain * std::exp2(24) / std::sqrt(double(sum_abs2_A));
                            if (!(S >= 1 && S < 0x7fffffff)) {
                                if (bb_gain > 0)
                                    FATAL_ERROR("bb_gain is {:g}, which gives the scale {:g} for "
                                                "frequency {:d}, polarization {:d}, beam {:d}; it "
                                                "must be in [1, 2^31)",
                                                bb_gain, S, freq, polr, beam);
                                ++out_of_range;
                                S = 0;
                            }
                            S_frame[S_idx] = std::int32_t(std::lrint(S));
                        }
                    }
                }
                if (out_of_range != num_S_out_of_range)
                    WARN("With bb_voltage_scale {:g} the gains put {:d} of {:d} scales outside "
                         "[1, 2^31); those beams are off",
                         bb_voltage_scale, out_of_range,
                         num_frequencies * num_polarizations * bb_num_beams);
                num_S_out_of_range = out_of_range;
            }

            // Record the gains from the first phase matrix they apply to
            if (gains_record
                && !gains_record->update(frame_index, gains_reader->update_id(), *A_meta))
                return;

            // Mark buffers as full
            DEBUG("[{:s}/{:d}] Marking buffer as empty...", bb_beam_positions_buffer->buffer_name,
                  frame_index);
            bb_beam_positions_buffer->mark_frame_empty(unique_name, bb_beam_positions_frame_id);

            DEBUG("[{:s}/{:d}] Marking buffer as empty...", bf_mask_buffer->buffer_name,
                  frame_index);
            bf_mask_buffer->mark_frame_empty(unique_name, bf_mask_frame_id);

            DEBUG("[{:s}/{:d}] Marking buffer as full...", A_buffer->buffer_name, frame_index);
            A_buffer->mark_frame_full(unique_name, A_frame_id);

            DEBUG("[{:s}/{:d}] Marking buffer as full...", S_buffer->buffer_name, frame_index);
            S_buffer->mark_frame_full(unique_name, S_frame_id);
        }
    }
};

REGISTER_KOTEKAN_STAGE(calcBBPhase);
