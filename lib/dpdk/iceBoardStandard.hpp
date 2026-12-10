/**
 * @file
 * @brief Capture of a single stream of IceBoard packets feeding them into one buffer
 * - iceBoardStandard : public iceBoardHandler
 */

#ifndef ICE_BOARD_STANDARD_HPP
#define ICE_BOARD_STANDARD_HPP

#include "Config.hpp"
#include "ICETelescope.hpp"
#include "NDArray.hpp" // for GenericNDArray, NDArray
#include "Telescope.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "chordMetadata.hpp"
#include "iceBoardHandler.hpp"
#include "packet_copy.h"
#include "prometheusMetrics.hpp"
#include "restServer.hpp"
#include "util.h"

#include <vector> // for vector

/**
 * @brief DPDK Packet handler for capturing one port's data and placing it in one buffer
 *        with deterministic memory positioning (based on seq number) and missing frame zeroing.
 *
 * This handler strips header and footers and only places the data part of the
 * packet in the output frame in a location determined by the seq number in the header.
 * This means the location in the output frame corresponds to an exact seq number and time.
 *
 * Packets the F-engine flagged in the footer (an error in the within-crate data shuffle, see
 * iceBoardShuffle) are dropped, and their samples are marked lost.
 *
 * @note It is important that this handler is paired with a zeroSample stage to zero out
 *       memory which this handler did not fill because the packet was lost or invalid.
 *
 * @par REST Endpoints
 * @endpoint /\<unique_name\>/port_data ``[GET]`` Returns stats about the PORT and the packets
 * received on it.
 *
 * @par Buffers
 * @buffer out_buf  Kotekan buffer to place the packets in.
 *       @buffer_format int4x2_swapped_withoffset "E" [T, F, E]: every time sample holds the
 *                      num_local_freq frequencies of the stream, each with all elements
 *       @buffer_metadata chordMetadata
 * @buffer lost_samples_buf Kotekan buffer of flags (one per time sample)
 *       @buffer_format uint8 "lost_samples" [T], 1 = lost
 *       @buffer_metadata chordMetadata
 *
 * @conf  fpga_dataset          String. The dataset ID for the data being received from
 *                              the F-engine.
 *
 * @author Andre Renard
 */
class iceBoardStandard : public iceBoardHandler {

public:
    iceBoardStandard(kotekan::Config& config, const std::string& unique_name,
                     kotekan::bufferContainer& buffer_container, int port);

    virtual int handle_packet(rte_mbuf* mbuf) override;

protected:
    bool advance_frame(uint64_t new_seq, bool first_time = false);

    bool handle_lost_samples(int64_t lost_samples);

    bool copy_packet(struct rte_mbuf* mbuf);

    /**
     * @brief Checks the FPGA shuffle flags in the footer, and adds to their counters.
     *
     * @param mbuf The packet to check
     * @return true if the packet can be used, false if an error flag is set.
     */
    bool check_fpga_shuffle_flags(struct rte_mbuf* mbuf);

    /// The output buffer
    Buffer* out_buf;

    /// The current frame.
    uint8_t* out_frame;

    /// The ID of the current frame
    int32_t out_frame_id = 0;

    /// The flag buffer tracking lost samples
    Buffer* lost_samples_buf;

    // Parameters saved from the config files
    dset_id_t fpga_dataset;

    /// The active lost sample frame
    uint8_t* lost_samples_frame;

    /// Frame IDs
    int lost_samples_frame_id = 0;

    /// Number of frames captured
    uint64_t num_frames_captured;

    /// Maximum number of frames to capture (used for burst captures), 0 = unlimited
    uint64_t capture_n_frames;

    /// Error counts of each of the 16 lanes of the within-crate data shuffle
    uint64_t fpga_second_stage_shuffle_errors[16] = {0};

    /// Counters of the flags for a CRC error, a missing or short packet, a long packet and a
    /// FIFO overflow (sticky) on ANY lane of the within-crate data shuffle
    uint64_t fpga_second_stage_crc_errors = 0;
    uint64_t fpga_second_stage_missing_short_errors = 0;
    uint64_t fpga_second_stage_long_errors = 0;
    uint64_t fpga_second_stage_fifo_overflow_errors = 0;

    /// The number of packets dropped because an error flag was set
    uint64_t rx_shuffle_flags_set = 0;
};

iceBoardStandard::iceBoardStandard(kotekan::Config& config, const std::string& unique_name,
                                   kotekan::bufferContainer& buffer_container, int port) :
    iceBoardHandler(config, unique_name, buffer_container, port) {

    DEBUG("iceBoardStandard: {:s}", unique_name);

    out_buf = buffer_container.get_buffer(config.get<std::string>(unique_name, "out_buf"));
    out_buf->register_producer(unique_name);

    lost_samples_buf =
        buffer_container.get_buffer(config.get<std::string>(unique_name, "lost_samples_buf"));
    lost_samples_buf->register_producer(unique_name);
    // We want to make sure the flag buffers are zeroed between uses.
    lost_samples_buf->zero_frames();

    out_buf->ensure_frame_desc(
        kotekan::NDArray<kotekan::GetType<kotekan::int4x2_swapped_withoffset>::type, 3>::describe(
            "E",
            {ptrdiff_t(out_buf->frame_size) / sample_size, num_local_freq,
             sample_size / num_local_freq},
            {"T", "F", "E"}, {1, 1, 1}));
    lost_samples_buf->ensure_frame_desc(
        kotekan::NDArray<kotekan::GetType<kotekan::uint8>::type, 1>::describe(
            "lost_samples", {ptrdiff_t(lost_samples_buf->frame_size)}, {"T"}, {1}));

    fpga_dataset = config.get_default<dset_id_t>("/fpga_dataset", "id", dset_id_t::null);

    // Number of frames to capture before stopping, 0 = unlimited
    capture_n_frames = config.get_default<uint64_t>(unique_name, "capture_n_frames", 0);

    // TODO Some parts of this function are common to the various ICEboard
    // handlers, and could likely be factored out.
    std::string endpoint_name = unique_name + "/port_data";
    kotekan::restServer::instance().register_get_callback(
        endpoint_name, [&](kotekan::connectionInstance& conn) {
            nlohmann::json info = get_json_port_info();

            std::vector<uint64_t> second_stage_errors;
            second_stage_errors.assign(fpga_second_stage_shuffle_errors,
                                       fpga_second_stage_shuffle_errors + 16);
            info["fpga_second_stage_shuffle_errors"] = second_stage_errors;
            info["fpga_second_stage_crc_errors"] = fpga_second_stage_crc_errors;
            info["fpga_second_stage_missing_short_errors"] = fpga_second_stage_missing_short_errors;
            info["fpga_second_stage_long_errors"] = fpga_second_stage_long_errors;
            info["fpga_second_stage_fifo_overflow_errors"] = fpga_second_stage_fifo_overflow_errors;
            info["shuffle_flags_set"] = rx_shuffle_flags_set;

            conn.send_json_reply(info);
        });
}

inline int iceBoardStandard::handle_packet(struct rte_mbuf* mbuf) {

    // Check if the packet is valid
    if (!iceBoardHandler::check_packet(mbuf))
        return 0; // Discards the packet.

    if (unlikely(!got_first_packet)) {
        if (likely(!iceBoardHandler::align_first_packet(mbuf)))
            return 0; // Not the first packet.

        // Setup the first buffer frame for copying data into
        if (!iceBoardStandard::advance_frame(last_seq, true))
            return -1; // This catches the exit condition.

        // The frame starts at the alignment edge.  If this packet is past the edge, or is
        // dropped below, the samples up to the next accepted packet are lost.
        last_seq -= samples_per_packet;
    } else {
        cur_seq = iceBoardHandler::get_mbuf_seq_num(mbuf);
    }

    // Check footers.  The lost packet system fills in the samples of a dropped packet.
    if (unlikely(!iceBoardStandard::check_fpga_shuffle_flags(mbuf)))
        return 0;

    int64_t diff = iceBoardHandler::get_packet_diff();

    // This checks if the FPGAs have reset the seq number count
    if (unlikely(!iceBoardHandler::check_for_reset(diff)))
        return -1;

    // Check if we have an out-of-order or duplicate packet
    if (unlikely(!iceBoardHandler::check_order(diff)))
        return 0; // For not we just disgard any dublicate/out-of-order packets.

    // Accepting the packet, add to stats
    rx_packets_total += 1;
    rx_bytes_total += mbuf->pkt_len;

    // Handle lost packets
    if (unlikely(diff > samples_per_packet))
        if (unlikely(!iceBoardStandard::handle_lost_samples(diff - samples_per_packet)))
            return -1;


    // copy packet
    if (unlikely(!iceBoardStandard::copy_packet(mbuf)))
        return -1;

    last_seq = cur_seq;

    return 0;
}

inline bool iceBoardStandard::advance_frame(uint64_t new_seq, bool first_time) {

    auto& tel = Telescope::instance();

    struct timeval now;
    gettimeofday(&now, nullptr);

    // Advance the frame
    if (!first_time) {
        out_buf->mark_frame_full(unique_name, out_frame_id);
        out_frame_id = (out_frame_id + 1) % out_buf->num_frames;

        // Advance the lost samples frame
        lost_samples_buf->mark_frame_full(unique_name, lost_samples_frame_id);
        lost_samples_frame_id = (lost_samples_frame_id + 1) % lost_samples_buf->num_frames;
    }

    // Check if we have captured enough frames
    num_frames_captured++;
    if (capture_n_frames != 0 && num_frames_captured > capture_n_frames) {
        return false;
    }

    // Get new output frame
    out_frame = out_buf->wait_for_empty_frame(unique_name, out_frame_id);
    if (out_frame == nullptr)
        return false;

    // Get new lost samples frame
    lost_samples_frame = lost_samples_buf->wait_for_empty_frame(unique_name, lost_samples_frame_id);
    if (lost_samples_frame == nullptr)
        return false;

    // Set metadata values.
    out_buf->allocate_new_metadata_object(out_frame_id);
    auto meta = get_chord_metadata(out_buf, out_frame_id);
    meta->set_from_frame_desc(out_buf->get_frame_desc<kotekan::GenericNDArray>());
    meta->set_first_packet_recv_time(now);
    meta->set_fpga_seq_num(new_seq);
    meta->set_time_downsampling_fpga(1);

    struct timespec gps_time = {0, 0};
    if (tel.gps_time_enabled())
        gps_time = tel.to_time(new_seq);
    meta->set_gps_time(gps_time);

    stream_t encoded_id = ice_encode_stream_id(port_stream_id);
    meta->set_stream_id(encoded_id);
    meta->set_dataset_id(fpga_dataset);

    // The frequencies of this stream, in the order they are in each time sample
    std::vector<int> coarse_freq(num_local_freq);
    for (int32_t i = 0; i < num_local_freq; ++i)
        coarse_freq[i] = tel.to_freq_id(encoded_id, i);
    const std::vector<int> freq_upchan_factor(num_local_freq, 1);
    const std::vector<int> freq_upchan_index(num_local_freq, 0);
    meta->set_coarse_freq(coarse_freq);
    meta->set_freq_upchan_factor(freq_upchan_factor);
    meta->set_freq_upchan_index(freq_upchan_index);

    // The zeroSamples stage adds the lost samples of the frame to this count
    meta->set_lost_timesamples(0);
    meta->set_rfi_flagged_samples(0);

    // The lost samples flags cover all frequencies of the stream
    lost_samples_buf->allocate_new_metadata_object(lost_samples_frame_id);
    auto lost_samples_meta = get_chord_metadata(lost_samples_buf, lost_samples_frame_id);
    lost_samples_meta->set_from_frame_desc(
        lost_samples_buf->get_frame_desc<kotekan::GenericNDArray>());
    lost_samples_meta->set_first_packet_recv_time(now);
    lost_samples_meta->set_fpga_seq_num(new_seq);
    lost_samples_meta->set_time_downsampling_fpga(1);
    lost_samples_meta->set_gps_time(gps_time);
    lost_samples_meta->set_dataset_id(fpga_dataset);
    lost_samples_meta->set_coarse_freq(coarse_freq);
    lost_samples_meta->set_freq_upchan_factor(freq_upchan_factor);
    lost_samples_meta->set_freq_upchan_index(freq_upchan_index);

    return true;
}

// Note this function is almost identical to the handle_lost_samples function in the
// iceboardshuffle except for the call to advance_frame().  It might be possible to
// refactor some of this code.
inline bool iceBoardStandard::handle_lost_samples(int64_t lost_samples) {

    int64_t lost_sample_location = last_seq + samples_per_packet
                                   - get_chord_metadata(out_buf, out_frame_id)->get_fpga_seq_num();
    uint64_t temp_seq = last_seq + samples_per_packet;

    // TODO this could be made more efficient by breaking it down into blocks of memsets.
    while (lost_samples > 0) {
        if (unlikely((size_t)(lost_sample_location * sample_size) == out_buf->frame_size)) {
            if (!advance_frame(temp_seq)) {
                return false;
            }
            lost_sample_location = 0;
        }

        // Set the lost samples flags in the lost samples frame.
        lost_samples_frame[lost_sample_location] = 1;
        lost_sample_location += 1;
        lost_samples -= 1;
        rx_lost_samples_total += 1;
        temp_seq += 1;
    }
    return true;
}

inline bool iceBoardStandard::copy_packet(struct rte_mbuf* mbuf) {

    // Note this assumes that frame_size is divisable by samples_per_packet,
    // or the assert below will fail.
    int64_t sample_location =
        cur_seq - get_chord_metadata(out_buf, out_frame_id)->get_fpga_seq_num();
    assert((size_t)(sample_location * sample_size) <= out_buf->frame_size);

    // Check if we are at the end of the current frame
    if (unlikely((size_t)(sample_location * sample_size) == out_buf->frame_size)) {
        // If there are no new frames to fill, we are just dropping the packet
        if (!advance_frame(cur_seq))
            return false;
        sample_location = 0;
    }

    // Initial packet offset, advances with each call to copy_block.
    int pkt_offset = header_offset;

    copy_block(&mbuf, (uint8_t*)&out_frame[sample_location * sample_size],
               sample_size * samples_per_packet, &pkt_offset);
    return true;
}

inline bool iceBoardStandard::check_fpga_shuffle_flags(struct rte_mbuf* mbuf) {

    const int flag_len = 4; // 32-bits = 4 bytes
    const int rounding_factor = 2;

    while (mbuf->next != nullptr)
        mbuf = mbuf->next;

    assert(mbuf->data_len >= flag_len + rounding_factor);
    const uint32_t flag_value =
        *rte_pktmbuf_mtod_offset(mbuf, uint32_t*, mbuf->data_len - flag_len - rounding_factor);

    // The most significant 16 bits are the flags of the within-crate data shuffle, laid out
    // as in iceBoardShuffle.  A single crate has no between-crate shuffle, but its error
    // flags (bits 8 to 10) reject a packet all the same.  The FIFO overflow flags are sticky,
    // so they are counted but do not reject a packet.
    fpga_second_stage_fifo_overflow_errors += (flag_value >> 31) & 1;
    if ((flag_value & 0x70000700) == 0)
        return true;

    for (int i = 0; i < 16; ++i)
        fpga_second_stage_shuffle_errors[i] += (flag_value >> (12 + i)) & 1;

    fpga_second_stage_missing_short_errors += (flag_value >> 28) & 1;
    fpga_second_stage_long_errors += (flag_value >> 29) & 1;
    fpga_second_stage_crc_errors += (flag_value >> 30) & 1;

    rx_shuffle_flags_set += 1;
    rx_errors_total += 1;

    return false;
}

#endif
