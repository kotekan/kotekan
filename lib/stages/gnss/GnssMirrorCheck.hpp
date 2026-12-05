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
#include "restServer.hpp"      // for connectionInstance

#include "json.hpp" // for json

#include <complex> // for complex
#include <cstdint> // for int64_t, uint8_t
#include <map>     // for map
#include <mutex>   // for mutex
#include <string>  // for string
#include <vector>  // for vector

/**
 * @class GnssMirrorCheck
 * @brief What a CHORD node does with the mirror stream, with the band's own channels as the
 *        input: for each satellite with a phase model, the mirror channels rotated by the model
 *        and correlated with the band's channels.
 *
 * The mirror channels are first put through the stream's 2 bits (gnss::mirr_quantize) unless
 * @c quantize is false. Satellite s's template at the sample at GPS time t is mirror *
 * exp(+i 2 pi rot_s(t)), rot_s(t) = cycles + hz dt + hz_per_s dt^2 / 2, dt = t - the model's
 * time. Per channel, rho = sum(direct * conj(template)) / sum(|direct|^2) over
 * integration_frames frames: about the satellite's in-phase real-code power less its quadrature
 * power, as a share of the channel's power. Satellites come and go with their models; frames
 * without a GPS time are skipped.
 *
 * @buffer mirror_buf GnssMirrorBand's out_buf.
 *     @buffer_format as GnssMirrorBand's out_buf
 *     @buffer_metadata GnssChanMetadata: the first sample's GPS time, ns
 * @buffer direct_buf GnssMirrorBand's direct_buf.
 *     @buffer_format as GnssMirrorBand's out_buf
 *     @buffer_metadata GnssChanMetadata: as mirror_buf's
 *
 * @conf min_freq_id, max_freq_id, channel_hz  As GnssMirrorBand's.
 * @conf integration_frames Int (default 62). Frames per result.
 * @conf max_model_age_s Double (default 2). A model further than this from a frame is not used.
 * @conf quantize        Bool (default true). Correlate the mirror channels as the stream sends
 *                       them, at 2 bits.
 *
 * @par REST
 * POST `<unique_name>/set_phase`: [{prn, gpst_s, sample0, offset_ns, cycles_int, cycles_frac,
 * hz, hz_per_s, arc_id}], the phase stream's models: the rotation is cycles_int + cycles_frac
 * at GPS time gpst_s s + sample0 / channel_hz + offset_ns ns, advancing at hz changing at
 * hz_per_s. offset_ns, cycles_int, hz_per_s and arc_id default to 0. A model replaces the
 * satellite's last one.
 * GET `<unique_name>/get_status`: the last result, {gpst_ns (its start), frames, min_freq_id,
 * samples_per_frame, prns: [{prn, arc_id, frames, rho: [[re, im] per channel]}]}.
 */
class GnssMirrorCheck : public kotekan::Stage {
public:
    GnssMirrorCheck(kotekan::Config& config, const std::string& unique_name,
                    kotekan::bufferContainer& buffer_container);
    ~GnssMirrorCheck() override;
    void main_thread() override;

private:
    struct Model {
        int64_t gpst_ns; ///< the model's time
        double cycles, hz, hz_per_s;
        int64_t arc_id;
    };
    struct Sum {
        std::vector<std::complex<double>> corr;
        std::vector<double> pow;
        int frames = 0;
        int64_t arc_id = 0;
    };

    void set_phase_callback(kotekan::connectionInstance& conn, nlohmann::json& request);
    void get_status_callback(kotekan::connectionInstance& conn);
    /// Add one frame of products to the sum of every satellite with a model near the frame.
    void add_frame(int64_t gpst_ns, const std::complex<float>* mirror,
                   const std::complex<float>* direct);
    void publish(int64_t gpst_ns);

    Buffer* _mirror_buf;
    Buffer* _direct_buf;
    size_t _n_chan, _samples; ///< channels and samples per channel per frame
    int _min_freq_id;
    int64_t _period_ns;
    double _max_age_s;
    int _integration_frames;
    bool _quantize;

    std::vector<std::complex<float>> _mq, _prod, _rot;
    std::vector<uint8_t> _bits;
    std::vector<double> _pow;
    std::map<int, Sum> _sums;
    int _frames = 0;
    int64_t _t_start = 0;

    std::mutex _m; ///< guards _models and _status
    std::map<int, Model> _models;
    nlohmann::json _status;
};

#endif // GNSS_MIRROR_CHECK_STAGE_HPP
