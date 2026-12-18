/**
 * @file
 * @brief The mirror row's synthetic stations: GPS satellites' mirror templates for the N^2
 *        correlator.
 *  - cudaGnssMirrorInject : public cudaCommand
 */

#ifndef CUDA_GNSS_MIRROR_INJECT_HPP
#define CUDA_GNSS_MIRROR_INJECT_HPP

#include "DataType.hpp"          // for int4x2_swapped_withoffset_t
#include "NDArrayRingBuffer.hpp" // for NDArrayRingBuffer
#include "cudaCommand.hpp"       // for cudaCommand
#include "gnssGpuRows.hpp"       // for GpuRow

#include <cstdint> // for int32_t, int64_t, uint8_t
#include <mutex>   // for mutex
#include <string>  // for string
#include <vector>  // for vector

/**
 * @class cudaGnssMirrorInject
 * @brief Fill the mirror row's lanes of cudaCorrelatorDual's synthetic-station array with each
 *        satellite's mirror template, and its control block for GnssMirrorLanes.
 *
 * Runs in the GPU half's cudaProcess before cudaCorrelatorDual, as cudaGnssInject does, and like
 * it consumes the voltage ring for the frame's time only. Per frame it takes the row's channels
 * over the frame's hops from gnss::mirror::Board (GnssMirrorRecv) and the satellites whose model
 * is within @c max_model_age_s of the frame, plans the frame (gnss::mirror::plan_frame: a record
 * runs when every channel has @c min_present of its samples), writes the control block at the
 * row's place in the half's control array, and packs the templates (launch_mirror_pack). With no
 * mirror samples or no models the lanes read 0x88 and no slot runs.
 *
 * The row must follow the hosted cudaGnssInject's rows in gnss_rows, and this command that
 * injector: the injector uploads its rows' control span whole each frame.
 *
 * @conf As the ring consumers (buffer_depth, num_times, num_elements, num_local_freq,
 *       voltage_name), and:
 * @conf gnss_row          The row's gnss_rows entry; gnss_rows the half's list.
 * @conf gnss_synth_name   String. The synthetic-input array (cudaCorrelatorDual's).
 * @conf synth_lane_pitch  Int. Its lane axis.
 * @conf gnss_synth_channels Int list. Its channel axis as local channels; with a gnss_row given by
 *                         its band (gnssGpuRows.hpp), freq_ids on any comb, the axis those the
 *                         frames' coarse_freq carries in ascending freq_id.
 * @conf gnss_synth_channels_max Int, with a gnss_row given by its band and only then: the most
 *                         channels of gnss_synth_channels a comb carries, the array's size.
 * @conf gnss_rows_ctl_name String. The half's control array.
 * @conf channel_ids       Int list. The row's channels' freq_ids, in its order. Not read for a
 *                         row given by its band: its channels are those of its band the first
 *                         frame's coarse_freq carries (gnss_gpu::plan_row), served at GET
 *                         <unique_name>/comb. With none the command does nothing, and a later
 *                         frame on other channels is FATAL.
 * @conf hops_per_record   Int.
 * @conf fft_length        Int. Samples per hop (the control block's sample counts).
 * @conf max_model_age_s   Double (default 2). Models further from the frame are not used.
 * @conf min_present       Double (default 1). Fraction of a record's mirror samples needed.
 */
class cudaGnssMirrorInject : public cudaCommand {
public:
    cudaGnssMirrorInject(kotekan::Config& config, const std::string& unique_name,
                         kotekan::bufferContainer& host_buffers, cudaDeviceInterface& device,
                         int instance_num);
    ~cudaGnssMirrorInject() override;

    int wait_on_precondition() override;
    cudaEvent_t execute(cudaPipelineState& pipestate,
                        const std::vector<cudaEvent_t>& pre_events) override;
    void finalize_frame() override;

private:
    /// _chan_map: each of the row's channels' index in @p synth_local, the synth axis.
    void map_channels(const std::vector<std::int32_t>& synth_local);
    /// A row given by its band: its channels and the synth axis on the comb of @p coarse_freq.
    void plan_comb(const std::vector<int>& coarse_freq);

    const std::int32_t _buffer_depth, _num_times, _num_elements, _num_local_freq;
    const std::string _voltage_name, _synth_name, _ctl_name;
    const std::int32_t _lane_pitch;
    gnss_gpu::GpuRow _row;
    std::vector<int> _fids, _chan_map;
    std::vector<std::int32_t> _synth_channels;
    int _synth_n_chan = 0, _synth_max = 0, _hops_per_record, _n_rec;
    int64_t _fft_len;
    size_t _ctl_array_bytes;
    double _max_age_s, _min_present;

    /// Pinned staging per GPU frame: codes, run, rot, scale, then the control block.
    uint8_t* _stage = nullptr;
    size_t _stage_bytes = 0, _off_run = 0, _off_rot = 0, _off_scale = 0, _off_ctl = 0;

    long long _frames = 0, _records_run = 0, _sat_frames = 0;
    double _log_next = 0;

    NDArrayRingBuffer<kotekan::int4x2_swapped_withoffset_t, 4> voltage;

    /// The plan of a row given by its band; _comb_mtx guards both against the REST thread.
    std::mutex _comb_mtx;
    gnss::CombWatch _watch;
    gnss::ChainComb _comb;
};

#endif // CUDA_GNSS_MIRROR_INJECT_HPP
