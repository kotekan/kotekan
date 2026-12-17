#include "CHORDTelescope.hpp" // for CHORDTelescope
#include "Config.hpp"         // for Config
#include "DataType.hpp"       // for float16_t
#include "NDArray.hpp"
#include "Stage.hpp"                    // for Stage
#include "StageFactory.hpp"             // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"                // for Telescope, grid_idx_2d_t
#include "UpchannelizationSchedule.hpp" // for upchan_output_offset
#include "buffer.hpp"                   // for Buffer
#include "bufferContainer.hpp"          // for bufferContainer
#include "bufferGains.hpp"              // for gainsReader, gainsRecord, gains_frame_desc
#include "chordMetadata.hpp"            // for chordMetadata, get_chord_metadata
#include "frb1IntensityBound.hpp"       // for frb1_intensity_bound, frb1_intensity_limit
#include "frbDishLayout.hpp"            // for frb_dish_index_at_location
#include "kotekanLogging.hpp"           // for DEBUG, FATAL_ERROR, INFO

#include "fmt.hpp" // for compile_string_to_view, format

#include <algorithm>  // for fill
#include <cassert>    // for assert
#include <cmath>      // for abs, isfinite, sqrt, NAN
#include <complex>    // for complex
#include <cstddef>    // for ptrdiff_t
#include <cstdint>    // for int64_t
#include <functional> // for function
#include <memory>     // for allocator, __shared_ptr_access, shared_ptr
#include <numeric>    // for iota
#include <optional>   // for optional
#include <string>     // for basic_string, string
#include <vector>     // for vector

/**
 * @class setFRB1Phase
 * @brief Produce the FRB1 beamforming weights `W` as a stream of frames.
 *
 * Each frame holds one set of weights, valid for `frb1_phase_lifetime_in_samples` FPGA samples.
 * Frame `k` is stamped with the FPGA sequence number
 * `seq0 + offset + k * frb1_phase_lifetime_in_samples`, where `seq0` is the sequence number of the
 * first frame of the `metadata_source` voltage buffer(s) and `offset` is the time offset of the
 * upchannelizers' output (see `upchan_output_offset`): the FRB1 kernels locate weight element `k`
 * at `k * lifetime` FPGA samples after the beginning of their output, which starts that much
 * after the voltages, so both streams have to share an origin.
 *
 * The frame has a leading length-1 time axis `TW` whose `dimscaling` is the lifetime; that is how
 * the GPU ring buffer learns how many FPGA samples one set of weights covers.
 *
 * The weights change with the bad feed mask and the gains. The mask and the gains must have the
 * same lifetime and begin at `seq0`. Weight frame `k` is made from the mask and gains frames
 * valid at its first sample, frame `k + offset / lifetime`, so that the weights follow them; they
 * lag them by `offset % lifetime`. The weight of a dish grid cell is zero if the
 * feed the FRB1 kernel places there (see `frb_dish_index_at_location`) is bad. On CHORD this
 * includes feeds outside the main array, which the kernel places on otherwise empty cells.
 *
 * With the optional `gains` buffer, written by bufferGains, the weight of an input is
 * c / conj(g), from the complex gain g of its coarse frequency, polarization and dish. The gains
 * are in the convention of the N2 files: the calibrated voltage of an input is g E. The weight
 * removes the phase of the input and weights the inputs by 1/|g|; with inputs of equal noise, as
 * the F-engine's digital gains make them, that maximizes the signal-to-noise ratio of the beam,
 * as for the baseband beams (see calcBBPhase). An input whose gain is 0 or not finite has weight
 * 0, as does a bad feed. Without gains, all gains are 1.
 *
 * The real factor c keeps the noise of each beam the same, whatever the gains and bad feeds: in
 * each frequency and polarization, Σ |W|^2 over the cells holding a feed is that of
 * `frb1_input_scale` on every such cell. Without gains and bad feeds, every weight is
 * `frb1_input_scale`. Cells without a feed (padding) have the weight `frb1_input_scale`. By
 * the Cauchy-Schwarz inequality, Σ |W| over the cells can then not exceed its value for equal
 * weights, so the overflow check of the equal weights covers all gains and bad feeds.
 *
 * A log line reports each change of the gains' `update_id`. The optional `gains_record` buffer
 * records which gains the weights use from which FPGA sample (see gainsRecord).
 *
 * @par Buffers
 * @buffer frb1_phase      The weights, [TW=1][Fbar][P][dishN][dishM][C], float16
 * @buffer bf_mask         The bad feed mask, [Tbf=1][P][D], int8, 1 = good
 * @buffer metadata_source A voltage buffer, or a list of them. Only the first frame of each is
 *                         read, for its `fpga_seq_num`; then this stage stops consuming it.
 * @buffer gains           Optional. The gains of the `frequency_channels`, [Tg=1][F][P][D][C],
 *                         float32
 * @buffer gains_record    Optional, with `gains`. The `update_id` of the gains in force from the
 *                         record's `fpga_seq_num` on, [gains_update_id_length], uint8, NUL-padded
 *
 * @conf frb1_phase_lifetime_in_samples Int. How many FPGA samples one set of weights covers.
 * @conf max_upchannelization_factor    Int. The largest upchannelization factor of the run; it
 *                                      determines the upchannelizers' output offset.
 * @conf upchan_output_alignment        Int. Optional. Rounds the output offset up to a multiple
 *                                      of this.
 * @conf gains_record_period            Int, default 0. If not 0, `gains_record` also gets a frame
 *                                      every this many weight frames, so that a consumer that
 *                                      missed a record gets it again.
 */
class setFRB1Phase : public kotekan::Stage {
    // Telescope layout
    const int num_components = config.get<int>(unique_name, "num_components");
    const int num_dishes_x = Telescope::instance().get_grid_size_x();
    const int num_dishes_y = Telescope::instance().get_grid_size_y();
    // See calcFRB2Weights.cpp
    const bool frb1_swap_MN = config.get_default<bool>(unique_name, "frb1_swap_MN", false);
    const int num_dishes_M = frb1_swap_MN ? num_dishes_y : num_dishes_x;
    const int num_dishes_N = frb1_swap_MN ? num_dishes_x : num_dishes_y;
    const int num_polarizations = config.get<int>(unique_name, "num_polarizations");
    const int num_dishes = config.get<int>(unique_name, "num_dishes");

    const std::vector<int> frequency_channels =
        config.get<std::vector<int>>(unique_name, "frequency_channels");
    const int upchan_factor = config.get<int>(unique_name, "upchan_factor");
    // Note: The "channel" numbers here are "channel indices", not "channel ids".
    const int upchan_min_channel = config.get<int>(unique_name, "upchan_min_channel");
    const int upchan_max_channel = config.get<int>(unique_name, "upchan_max_channel");
    const int upchan_num_channels = upchan_max_channel - upchan_min_channel;
    const int upchan_max_num_channels = config.get<int>(unique_name, "upchan_max_num_channels");
    // The FRB1 kernels normalize the weights themselves, so this should be about 1
    const float frb1_input_scale = config.get_default<double>(unique_name, "frb1_input_scale", 1);

    // Each set of weights is valid for this many FPGA samples. It is the cadence at which this
    // stage produces frames, and the `dimscaling` of the weights' leading time axis.
    const std::int64_t frb1_phase_lifetime_in_samples =
        config.get<std::int64_t>(unique_name, "frb1_phase_lifetime_in_samples");
    // The FRB1 output begins this many FPGA samples after the voltages
    const std::int64_t output_offset = upchan_output_offset(config, unique_name);

    const std::int64_t gains_record_period =
        config.get_default<std::int64_t>(unique_name, "gains_record_period", 0);

    Buffer* const frb1_phase_buffer;
    Buffer* const bf_mask_buffer;
    const std::vector<Buffer*> metadata_sources;
    Buffer* const gains_buffer;        // optional
    Buffer* const gains_record_buffer; // optional
    std::optional<gainsReader> gains_reader;
    std::optional<gainsRecord> gains_record;

public:
    setFRB1Phase(kotekan::Config& config, const std::string& unique_name,
                 kotekan::bufferContainer& buffer_container) :
        Stage(config, unique_name, buffer_container,
              [](const kotekan::Stage& stage) {
                  return const_cast<kotekan::Stage&>(stage).main_thread();
              }),
        frb1_phase_buffer(get_buffer("frb1_phase")), bf_mask_buffer(get_buffer("bf_mask")),
        metadata_sources(get_buffer_or_array("metadata_source")),
        gains_buffer(config.exists(unique_name, "gains") ? get_buffer("gains") : nullptr),
        gains_record_buffer(config.exists(unique_name, "gains_record") ? get_buffer("gains_record")
                                                                       : nullptr)
    //
    {
        assert(upchan_min_channel >= 0);
        assert(upchan_max_channel >= upchan_min_channel);
        assert(upchan_num_channels <= upchan_max_num_channels);
        assert(frb1_phase_buffer);
        assert(bf_mask_buffer);
        if (frb1_phase_lifetime_in_samples <= 0)
            FATAL_ERROR("frb1_phase_lifetime_in_samples {:d} must be positive",
                        frb1_phase_lifetime_in_samples);
        if (metadata_sources.empty())
            FATAL_ERROR("metadata_source must name at least one buffer");

        frb1_phase_buffer->register_producer(unique_name);
        bf_mask_buffer->register_consumer(unique_name);
        for (Buffer* const metadata_source : metadata_sources)
            metadata_source->register_consumer(unique_name);

        if (gains_record_buffer && !gains_buffer)
            FATAL_ERROR("gains_record needs gains");
        if (gains_buffer) {
            // Gains frame `k` goes with mask frame `k`, so the gains must have our lifetime
            gains_buffer->require_frame_desc(gains_frame_desc(frb1_phase_lifetime_in_samples,
                                                              int(frequency_channels.size()),
                                                              num_polarizations, num_dishes));
            gains_reader.emplace(gains_buffer, unique_name);
        }
        if (gains_record_buffer)
            gains_record.emplace(gains_record_buffer, unique_name, gains_record_period);

        // The leading axis has length 1 and carries the lifetime as its `dimscaling`. Same shape
        // as the bad feed mask's "Tbf" axis and the baseband phase's "Tbb" axis.
        frb1_phase_buffer->require_frame_desc(kotekan::NDArray<float16_t, 6>::describe(
            "W",
            {1, upchan_max_num_channels * upchan_factor, num_polarizations, num_dishes_N,
             num_dishes_M, num_components},
            {"TW", "Fbar", "P", "dishN", "dishM", "C"},
            {frb1_phase_lifetime_in_samples, 1, 1, 1, 1, 1}));

        // The weights follow the mask frame by frame, so the mask must have our lifetime
        bf_mask_buffer->require_frame_desc(kotekan::NDArray<std::int8_t, 3>::describe(
            "bf_mask", {1, num_polarizations, num_dishes}, {"Tbf", "P", "D"},
            {frb1_phase_lifetime_in_samples, 1, 1}));
    }

    virtual ~setFRB1Phase() {}

    void main_thread() override {
        if (stop_thread)
            return;

        // Check buffer size
        const std::ptrdiff_t frame_num_values = std::ptrdiff_t(upchan_max_num_channels)
                                                * upchan_factor * num_polarizations * num_dishes_N
                                                * num_dishes_M;
        assert(std::ptrdiff_t(frb1_phase_buffer->frame_size)
               == std::ptrdiff_t(sizeof(float16_t)) * frame_num_values * num_components);

        // The FPGA sequence number of the first frame. See the class documentation.
        const std::optional<std::int64_t> seq0 = wait_for_first_fpga_seq_num();
        if (!seq0)
            return;
        INFO("FRB1 weight FPGA sequence numbers start at {:d}, from the first frame of {:s}", *seq0,
             metadata_sources.at(0)->buffer_name);

        // Frequency metadata
        std::vector<int> coarse_freq(upchan_num_channels * upchan_factor);
        std::vector<int> freq_upchan_factor(upchan_num_channels * upchan_factor);
        std::vector<int> freq_upchan_index(upchan_num_channels * upchan_factor);
        for (int freq = 0; freq < upchan_num_channels; ++freq) {
            for (int upchan_index = 0; upchan_index < upchan_factor; ++upchan_index) {
                const int idx = upchan_index + upchan_factor * freq;
                coarse_freq.at(idx) = frequency_channels.at(upchan_min_channel + freq);
                freq_upchan_factor.at(idx) = upchan_factor;
                freq_upchan_index.at(idx) = upchan_index;
            }
        }

        const std::ptrdiff_t str_dish_M = 1;
        const std::ptrdiff_t str_dish_N = str_dish_M * num_dishes_M;
        const std::ptrdiff_t str_polr = str_dish_N * num_dishes_N;
        const std::ptrdiff_t str_freq = str_polr * num_polarizations;

        // Ensure that the FRB1 kernel cannot overflow for equal weights `frb1_input_scale`, and
        // so for any gains and bad feeds (see the class comment)
        {
            const std::vector<std::complex<float16_t>> equal_weights(
                str_freq, std::complex<float16_t>(float16_t(frb1_input_scale), float16_t(0)));
            const double bound = kotekan::frb1_intensity_bound(
                reinterpret_cast<const float16_t*>(equal_weights.data()), num_polarizations,
                num_dishes_M, num_dishes_N);
            if (bound > kotekan::frb1_intensity_limit)
                FATAL_ERROR("The FRB1 weights can overflow Float16: they have a worst-case "
                            "intensity of {:g}, above the limit {:g}. Reduce frb1_input_scale by "
                            "at least a factor {:.3g}.",
                            bound, kotekan::frb1_intensity_limit,
                            std::sqrt(bound / kotekan::frb1_intensity_limit));
        }

        // The feed at each dish grid cell, placed as the FRB1 kernels place them. Padding dishes
        // (index >= num_dishes) have no feed and are not masked.
        std::vector<int> dish_index_at_loc(num_dishes_M * num_dishes_N);
        const CHORDTelescope* const chord_tel =
            dynamic_cast<const CHORDTelescope*>(&Telescope::instance());
        if (chord_tel) {
            // The grid indices are (M, N), swapped from the telescope's (x, y) if necessary
            for (int dish_M = 0; dish_M < num_dishes_M; ++dish_M)
                for (int dish_N = 0; dish_N < num_dishes_N; ++dish_N)
                    dish_index_at_loc.at(dish_M + num_dishes_M * dish_N) =
                        chord_tel->get_dish_idx_at_grid_indices(
                            frb1_swap_MN ? grid_idx_2d_t{dish_N, dish_M}
                                         : grid_idx_2d_t{dish_M, dish_N});
            dish_index_at_loc = kotekan::frb_dish_index_at_location(dish_index_at_loc, num_dishes,
                                                                    num_dishes_M, num_dishes_N);
        } else {
            // The CHIME FRB1 kernels have no dish layout: cell `i` holds dish `i`
            std::iota(dish_index_at_loc.begin(), dish_index_at_loc.end(), 0);
        }
        int num_feed_cells = 0;
        for (const int dish : dish_index_at_loc)
            if (dish < num_dishes)
                ++num_feed_cells;

        // The gains of the `frequency_channels`, [F][P][D]; all 1 without the gains buffer
        std::vector<std::complex<float>> gains(
            frequency_channels.size() * num_polarizations * num_dishes, std::complex<float>(1, 0));
        // 1/conj(g) of each input of one frequency, [P][D], 0 for bad feeds
        std::vector<std::complex<float>> inverse_gains(num_polarizations * num_dishes);

        const std::shared_ptr<const kotekan::GenericNDArray> frame_desc =
            frb1_phase_buffer->get_frame_desc<kotekan::GenericNDArray>();

        // Weight frame `k` begins `output_offset + k * lifetime` after the first mask frame, so
        // it is made from mask and gains frame `k + num_skipped_masks`. Skip the frames before.
        const std::int64_t num_skipped_masks = output_offset / frb1_phase_lifetime_in_samples;
        for (std::int64_t mask_index = 0; mask_index < num_skipped_masks; ++mask_index) {
            const int bf_mask_frame_id = mask_index % bf_mask_buffer->num_frames;
            if (!bf_mask_buffer->wait_for_full_frame(unique_name, bf_mask_frame_id))
                return;
            bf_mask_buffer->mark_frame_empty(unique_name, bf_mask_frame_id);
            if (gains_reader
                && !gains_reader->read(frequency_channels,
                                       *seq0 + mask_index * frb1_phase_lifetime_in_samples, gains))
                return;
        }

        // `frame_index` counts all frames produced, not just the current slot: it must keep
        // increasing so that the weights form one continuous stream.
        for (std::int64_t frame_index = 0; !stop_thread; ++frame_index) {
            const int frame_id = frame_index % frb1_phase_buffer->num_frames;
            const int bf_mask_frame_id =
                (frame_index + num_skipped_masks) % bf_mask_buffer->num_frames;

            DEBUG("[{:s}/{:d}] Waiting for buffer...", bf_mask_buffer->buffer_name, frame_index);
            const std::int8_t* const bf_mask_frame =
                static_cast<const std::int8_t*>(static_cast<const void*>(
                    bf_mask_buffer->wait_for_full_frame(unique_name, bf_mask_frame_id)));
            if (!bf_mask_frame)
                return;

            const std::int64_t seq_num =
                *seq0 + output_offset + frame_index * frb1_phase_lifetime_in_samples;

            // The gains of the mask frame
            if (gains_reader) {
                const std::string previous_id = gains_reader->update_id();
                if (!gains_reader->read(
                        frequency_channels,
                        *seq0 + (frame_index + num_skipped_masks) * frb1_phase_lifetime_in_samples,
                        gains))
                    return;
                if (frame_index == 0 || gains_reader->update_id() != previous_id)
                    INFO("Gains '{:s}' from {:s}[{:d}] apply from FPGA sample {:d}",
                         gains_reader->update_id(), gains_buffer->buffer_name,
                         gains_reader->frame_id(), seq_num);
            }

            // Wait for buffer. Blocking here paces production to the consumers.
            DEBUG("[{:s}/{:d}] Waiting for buffer...", frb1_phase_buffer->buffer_name, frame_index);
            std::complex<float16_t>* const frb1_phase_frame = static_cast<std::complex<float16_t>*>(
                static_cast<void*>(frb1_phase_buffer->wait_for_empty_frame(unique_name, frame_id)));
            if (!frb1_phase_frame)
                return;

            // Set metadata
            frb1_phase_buffer->allocate_new_metadata_object(frame_id);
            const auto& frb1_phase_meta =
                get_chord_metadata(frb1_phase_buffer->get_metadata(frame_id));
            frb1_phase_meta->set_from_frame_desc(frame_desc);
            frb1_phase_meta->set_fpga_seq_num(seq_num);
            frb1_phase_meta->set_time_downsampling_fpga(frb1_phase_lifetime_in_samples);
            frb1_phase_meta->set_coarse_freq(coarse_freq);
            frb1_phase_meta->set_freq_upchan_factor(freq_upchan_factor);
            frb1_phase_meta->set_freq_upchan_index(freq_upchan_index);
            frb1_phase_meta->check_frame_desc(frame_desc);

            // Set the weights; see the class comment. The unused frequencies are NaN.
            std::fill(frb1_phase_frame + str_freq * upchan_num_channels * upchan_factor,
                      frb1_phase_frame + frame_num_values,
                      std::complex<float16_t>(float16_t(NAN), float16_t(0)));
            for (int freq = 0; freq < upchan_num_channels; ++freq) {
                const std::size_t gains_offset =
                    std::size_t(upchan_min_channel + freq) * num_polarizations * num_dishes;
                for (int elem = 0; elem < num_polarizations * num_dishes; ++elem)
                    inverse_gains[elem] = bf_mask_frame[elem]
                                              ? inverse_conj(gains.at(gains_offset + elem))
                                              : std::complex<float>(0);
                for (int polr = 0; polr < num_polarizations; ++polr) {
                    const std::complex<float>* const polr_inverse_gains =
                        &inverse_gains[std::size_t(polr) * num_dishes];
                    double sum_abs2 = 0;
                    for (const int dish : dish_index_at_loc)
                        if (dish < num_dishes)
                            sum_abs2 += std::norm(polr_inverse_gains[dish]);
                    const float factor =
                        sum_abs2 > 0 ? frb1_input_scale * std::sqrt(num_feed_cells / sum_abs2) : 0;
                    for (int dish_N = 0; dish_N < num_dishes_N; ++dish_N) {
                        for (int dish_M = 0; dish_M < num_dishes_M; ++dish_M) {
                            const int dish = dish_index_at_loc.at(dish_M + num_dishes_M * dish_N);
                            const std::complex<float> W =
                                dish < num_dishes ? factor * polr_inverse_gains[dish]
                                                  : std::complex<float>(frb1_input_scale);
                            const std::complex<float16_t> W16(float16_t(real(W)),
                                                              float16_t(imag(W)));
                            for (int upchan_index = 0; upchan_index < upchan_factor; ++upchan_index)
                                frb1_phase_frame[str_dish_M * dish_M + str_dish_N * dish_N
                                                 + str_polr * polr
                                                 + str_freq
                                                       * (upchan_index + upchan_factor * freq)] =
                                    W16;
                        }
                    }
                }
            }

            // Record the gains from the first weight frame they apply to
            if (gains_record
                && !gains_record->update(frame_index, gains_reader->update_id(), *frb1_phase_meta))
                return;

            DEBUG("[{:s}/{:d}] Marking buffer as empty...", bf_mask_buffer->buffer_name,
                  frame_index);
            bf_mask_buffer->mark_frame_empty(unique_name, bf_mask_frame_id);

            // Mark buffer as full
            DEBUG("[{:s}/{:d}] Marking buffer as full...", frb1_phase_buffer->buffer_name,
                  frame_index);
            frb1_phase_buffer->mark_frame_full(unique_name, frame_id);
        }
    }

private:
    /// 1/conj(g), or 0 if |g| is 0 or not finite
    static std::complex<float> inverse_conj(const std::complex<float> g) {
        const float abs_g = std::abs(g);
        if (!(std::isfinite(abs_g) && abs_g > 0))
            return 0;
        return 1.0f / std::conj(g);
    }

    // Read the FPGA sequence number of the first frame of each metadata source, then stop being
    // a consumer so that the producers do not wait for us on the frames after it. The sources
    // must agree. Returns nothing if we are shutting down.
    std::optional<std::int64_t> wait_for_first_fpga_seq_num() {
        std::optional<std::int64_t> seq0;
        for (Buffer* const metadata_source : metadata_sources) {
            if (metadata_source->wait_for_full_frame(unique_name, 0) == nullptr)
                return std::nullopt;
            const std::shared_ptr<const chordMetadata> meta =
                get_chord_metadata(metadata_source, 0);
            if (!meta->has_fpga_seq_num())
                FATAL_ERROR("metadata_source {:s} has no fpga_seq_num, needed to start the FRB1 "
                            "weight sequence numbers",
                            metadata_source->buffer_name);
            const std::int64_t source_seq0 = meta->get_fpga_seq_num();
            // `output_offset` counts FPGA samples; see `upchan_output_offset`
            if (!meta->has_time_downsampling_fpga() || meta->get_time_downsampling_fpga() != 1)
                FATAL_ERROR("metadata_source {:s} must hold voltages with time_downsampling_fpga "
                            "1, where the FRB1 output offset is defined",
                            metadata_source->buffer_name);
            if (seq0 && source_seq0 != *seq0)
                FATAL_ERROR("The metadata sources disagree on the first FPGA sequence number: "
                            "{:s} starts at {:d}, {:s} at {:d}",
                            metadata_sources.at(0)->buffer_name, *seq0,
                            metadata_source->buffer_name, source_seq0);
            seq0 = source_seq0;
            metadata_source->mark_frame_empty(unique_name, 0);
            metadata_source->unregister_consumer(unique_name);
        }
        return seq0;
    }
};

REGISTER_KOTEKAN_STAGE(setFRB1Phase);
