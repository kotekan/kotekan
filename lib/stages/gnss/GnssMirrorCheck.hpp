/**
 * @file
 * @brief Each satellite's mirror channels correlated with the band's own channels.
 *  - GnssMirrorCheck : public kotekan::Stage
 */

#ifndef GNSS_MIRROR_CHECK_STAGE_HPP
#define GNSS_MIRROR_CHECK_STAGE_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "gnssMirrorBand.hpp"  // for MirrorBand
#include "restServer.hpp"      // for connectionInstance

#include "json.hpp" // for json

#include <complex> // for complex
#include <map>     // for map
#include <memory>  // for unique_ptr
#include <mutex>   // for mutex
#include <string>  // for string
#include <vector>  // for vector

/**
 * @class GnssMirrorCheck
 * @brief For each satellite with a carrier-phase model, GnssMirrorBand's mirror channels rotated
 *        for it (gnss::MirrorBand::rotation_cycles) and correlated with the band's own channels:
 *        what a CHORD node does with an input, here with the receiver's own channels as the input.
 *
 * Per channel, rho = sum(direct * conj(rotated mirror)) / sum(|direct|^2) over
 * integration_frames frames: about the satellite's in-phase real-code power less its quadrature
 * power, as a share of the channel's power. Satellites come and go with their models.
 *
 * @buffer mirror_buf GnssMirrorBand's out_buf.
 *     @buffer_format as GnssMirrorBand's out_buf
 *     @buffer_metadata GnssChanMetadata
 * @buffer direct_buf GnssMirrorBand's direct_buf.
 *     @buffer_format as GnssMirrorBand's out_buf
 *     @buffer_metadata GnssChanMetadata
 *
 * @conf sample_rate, freq, carrier_hz, channel_hz, min_freq_id, max_freq_id  As GnssMirrorBand's.
 * @conf frame0_utc   Double (default: the telescope's time of sample 0, from /gps_time). UTC of
 *                    sample 0, seconds, as the tracker that measures the phases labels them.
 * @conf integration_frames Int (default 62). Frames per result.
 * @conf max_model_age_s Double (default 2). A model further than this from a frame is not used.
 *
 * @par REST
 * POST `<unique_name>/set_phase`: [{prn, utc, cycles, hz, hz_per_s}], each satellite's carrier
 * phase relative to freq, as a tracker on the same samples measures it: `cycles` at `utc`,
 * advancing at `hz` (the carrier offset from freq, e.g. 2.6e6 + Doppler) changing at `hz_per_s`.
 * A model replaces the satellite's last one. GET `<unique_name>/get_status`: the last result,
 * {utc, frames, min_freq_id, prns: [{prn, frames, rho: [[re, im] per channel]}]}.
 */
class GnssMirrorCheck : public kotekan::Stage {
public:
    GnssMirrorCheck(kotekan::Config& config, const std::string& unique_name,
                    kotekan::bufferContainer& buffer_container);
    ~GnssMirrorCheck() override;
    void main_thread() override;

private:
    struct Model {
        double utc, cycles, hz, hz_per_s;
    };
    struct Sum {
        std::vector<std::complex<double>> corr;
        std::vector<double> pow;
        int frames = 0;
    };

    void set_phase_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    void get_status_callback(kotekan::connectionInstance& conn);
    /// Add one frame of products to the sum of every satellite with a model near the frame.
    void add_frame(int64_t seq, const std::complex<float>* mirror,
                   const std::complex<float>* direct);
    void publish(double utc);

    Buffer* _mirror_buf;
    Buffer* _direct_buf;
    std::unique_ptr<gnss::MirrorBand> _band;
    size_t _blocks, _n_chan, _samples; ///< blocks, channels and samples per channel per frame
    int _min_freq_id;
    double _sample_rate, _frame0_utc, _max_age_s;
    int _integration_frames;

    std::vector<std::complex<float>> _prod, _rot;
    std::vector<double> _pow;
    std::map<int, Sum> _sums;
    int _frames = 0;
    double _utc_start = 0;

    std::mutex _m; ///< guards _models and _status
    std::map<int, Model> _models;
    nlohmann::json _status;
};

#endif // GNSS_MIRROR_CHECK_STAGE_HPP
