/**
 * @file
 * @brief Contains a V4L2 capture producer for kotekan.
 *  - v4l2Input : public kotekan::Stage
 */

#ifndef V4L2_INPUT_HPP
#define V4L2_INPUT_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer

#include <stddef.h> // for size_t
#include <stdint.h> // for uint32_t
#include <string> // for string
#include <sys/time.h> // for timeval
#include <vector>   // for vector

/**
 * @class v4l2Input
 * @brief Producer ``kotekan::Stage`` which captures frames from a V4L2 capture device (a camera,
 *        a capture card, the ``vivid`` test driver, an FPGA exposing a V4L2 node) into a
 *        ``Buffer`` of CHORD-style ``chordMetadata`` frames.
 *
 * One V4L2 buffer becomes one kotekan frame, so @c out_buf's frame size must equal the
 * @c sizeimage the driver reports for the configured format. The frame is described to
 * downstream stages by @c array_shape / @c dim_name / @c dim_scaling / @c type exactly like
 * ``testDataGen``, so e.g. a 1920x1080 @c GREY capture can be presented to ``bufferSend`` and
 * ``basebandReadout`` as a [16200, 1, 2, 64] @c int4x2_swapped_withoffset voltage ring (one byte
 * per time/pol/dish sample).
 *
 * Two ways of getting the data into the frame:
 *  - @c userptr (default, zero-copy): the stage queues the kotekan frames' own memory to the
 *    driver with @c V4L2_MEMORY_USERPTR, so the device DMAs/writes straight into
 *    @c out_buf. Up to @c num_v4l2_buffers frames are held by the driver at a time. The
 *    driver must support @c USERPTR (vb2 vmalloc/dma-sg drivers such as vivid and UVC do; some
 *    contiguous-DMA drivers do not).
 *  - @c mmap: the driver's own mmap'd buffers are copied once into the next empty frame.
 *
 * Time stamps: @c fpga_seq_num is @c sequence * @c array_shape[0] where @c sequence is the
 * driver's frame sequence number, so dropped frames show up as gaps. The driver's capture
 * time stamp (converted to wall-clock time if the driver uses CLOCK_MONOTONIC) is stored as
 * the first packet receive time ("time0"). @c frame_counter counts frames produced by this stage.
 *
 * @par Buffers
 * @buffer out_buf The kotekan buffer which will be fed.
 *     @buffer_format Array of bytes as laid out by the V4L2 format
 *     @buffer_metadata chordMetadata
 *
 * @conf   device           String (default "/dev/video0"). V4L2 capture device node.
 * @conf   width            Int (default 1920). Capture width in pixels.
 * @conf   height           Int (default 1080). Capture height in pixels.
 * @conf   pixel_format     String (default "GREY"). V4L2 fourcc, e.g. GREY, YUYV, Y16.
 * @conf   input           Int (default -1). V4L2 input to select with VIDIOC_S_INPUT; -1 leaves the
 *                          device's current input.
 * @conf   dv_timings       String (default ""). "query" runs VIDIOC_QUERY_DV_TIMINGS and applies the
 *                          result with VIDIOC_S_DV_TIMINGS (HDMI-style inputs, e.g. vivid's HDMI
 *                          input); empty leaves the timings alone.
 * @conf   fps              Float (default 0). Frame rate to deliver; 0 leaves the device's own rate. The stage
 *                          asks the driver with VIDIOC_S_PARM and reads back what it granted. If the driver
 *                          stays faster than @c fps (e.g. vivid's HDMI input is fixed at its DV timings' rate),
 *                          the stage skips frames evenly in software to hit @c fps on average; skipped frames are
 *                          counted in kotekan_v4l2input_decimated_frames_total (not as drops) and the delivered
 *                          frames keep their driver sequence numbers, so the sequence has deliberate gaps.
 *                          Use it to keep the stream under what the link carries.
 * @conf   io_mode          String (default "userptr"). "userptr" (zero copy) or "mmap" (one copy).
 * @conf   num_v4l2_buffers Int (default 4). V4L2 buffers in flight; must be less than the number
 *                          of frames in @c out_buf for @c userptr.
 * @conf   array_shape      List of ints (default [frame_size]). Product times the element size
 *                          must equal the frame size; literals only.
 * @conf   dim_name         List of strings (default ["D"]); same length as array_shape.
 * @conf   dim_scaling      List of ints (default [1]); same length as array_shape.
 * @conf   type             String (default "uint8"). uint8, int8, int4x2 or
 *                          int4x2_swapped_withoffset.
 * @conf   name             String (default "V"). Array name written to the metadata.
 * @conf   num_local_freq   Int (default 1). Number of frequencies described in the metadata.
 * @conf   manual_freq_ids  List of ints (default [0, 1, ...]). Frequency ids written to the metadata.
 * @conf   num_frames       Int (default -1). Stop after this many frames (-1 = run forever).
 * @conf   timeout_ms       Int (default 2000). Time to wait for a frame from the device before
 *                          raising a fatal error.
 *
 * @par Metrics
 * @metric kotekan_v4l2input_frames_total          Frames delivered into @c out_buf.
 * @metric kotekan_v4l2input_dropped_frames_total  Frames the driver skipped (gaps in sequence).
 *
 * @author Calvin Leung
 */
class v4l2Input : public kotekan::Stage {
public:
    v4l2Input(kotekan::Config& config, const std::string& unique_name,
              kotekan::bufferContainer& buffer_container);
    ~v4l2Input() override;

    void main_thread() override;

private:
    struct MmapBuf {
        void* start = nullptr;
        size_t length = 0;
    };

    void open_device();
    void close_device();
    void fill_metadata(int frame_id, uint64_t frame_count, uint64_t sequence, int64_t ts_sec,
                       int64_t ts_usec, bool ts_monotonic);
    void run_userptr();
    void run_mmap();

    Buffer* buf;
    int fd = -1;
    bool streaming = false;

    std::string _device;
    int _width, _height;
    std::string _pixel_format;
    std::string _io_mode;
    int _input;
    std::string _dv_timings;
    double _fps;
    /// Software decimation target (frames/s); 0 when the driver already delivers @c _fps or @c _fps is 0.
    double _soft_fps = 0;
    double _soft_t0 = 0;
    uint64_t _soft_emitted = 0;
    /// True if the frame with driver timestamp @p ts is to be delivered under the @c fps cap.
    bool keep_frame(const timeval& ts);
    int _num_v4l2_buffers;
    std::vector<int> _array_shape;
    std::vector<std::string> _dim_name;
    std::vector<std::ptrdiff_t> _dim_scaling;
    std::string _type;
    std::string _name;
    size_t _num_freq_in_frame;
    std::vector<uint32_t> _manual_freq_ids;
    int64_t _num_frames;
    int _timeout_ms;

    uint32_t sizeimage = 0;
    std::vector<MmapBuf> mmap_bufs;
};

#endif
