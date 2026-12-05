#include "v4l2Input.hpp"

#include "DataType.hpp"          // for DataType
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "chordMetadata.hpp"     // for chordMetadata, get_chord_metadata
#include "kotekanLogging.hpp"    // for INFO, WARN, ERROR, FATAL_ERROR
#include "prometheusMetrics.hpp" // for Metrics, Counter

#include "fmt.hpp" // for compile_string_to_view, format

#include <algorithm>         // for min
#include <cmath>             // for floor
#include <errno.h>           // for errno
#include <fcntl.h>           // for open, O_RDWR, O_NONBLOCK
#include <functional>        // for bind
#include <linux/videodev2.h> // for v4l2_*, VIDIOC_*
#include <memory>            // for shared_ptr
#include <poll.h>            // for poll
#include <signal.h>          // for raise, SIGINT
#include <stdexcept>         // for invalid_argument, runtime_error
#include <string.h>          // for memcpy, memset, strerror
#include <sys/ioctl.h>       // for ioctl
#include <sys/mman.h>        // for mmap, munmap
#include <sys/time.h>        // for timeval
#include <time.h>            // for clock_gettime
#include <unistd.h>          // for close

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(v4l2Input);

namespace {
int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

kotekan::DataType parse_type(const std::string& t, size_t& elem_size) {
    elem_size = 1;
    if (t == "uint8")
        return kotekan::uint8;
    if (t == "int8")
        return kotekan::int8;
    if (t == "int4x2")
        return kotekan::int4x2;
    if (t == "int4x2_swapped_withoffset")
        return kotekan::int4x2_swapped_withoffset;
    throw std::invalid_argument("v4l2Input: unsupported 'type': " + t);
}
} // namespace

v4l2Input::v4l2Input(Config& config, const std::string& unique_name,
                     bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&v4l2Input::main_thread, this)) {

    buf = get_buffer("out_buf");
    buf->register_producer(unique_name);

    _device = config.get_default<std::string>(unique_name, "device", "/dev/video0");
    _width = config.get_default<int>(unique_name, "width", 1920);
    _height = config.get_default<int>(unique_name, "height", 1080);
    _pixel_format = config.get_default<std::string>(unique_name, "pixel_format", "GREY");
    if (_pixel_format.size() != 4)
        throw std::invalid_argument("v4l2Input: 'pixel_format' must be a 4-character fourcc");
    _input = config.get_default<int>(unique_name, "input", -1);
    _dv_timings = config.get_default<std::string>(unique_name, "dv_timings", "");
    if (!_dv_timings.empty() && _dv_timings != "query")
        throw std::invalid_argument("v4l2Input: 'dv_timings' must be \"query\" or empty");
    _fps = config.get_default<double>(unique_name, "fps", 0.0);
    _io_mode = config.get_default<std::string>(unique_name, "io_mode", "userptr");
    if (_io_mode != "userptr" && _io_mode != "mmap")
        throw std::invalid_argument("v4l2Input: 'io_mode' must be 'userptr' or 'mmap'");
    _num_v4l2_buffers = config.get_default<int>(unique_name, "num_v4l2_buffers", 4);
    if (_num_v4l2_buffers < 1)
        throw std::invalid_argument("v4l2Input: 'num_v4l2_buffers' must be >= 1");
    if (_io_mode == "userptr" && _num_v4l2_buffers >= buf->num_frames)
        throw std::invalid_argument("v4l2Input: userptr mode needs more frames in out_buf than "
                                    "'num_v4l2_buffers' (the driver holds that many)");

    _type = config.get_default<std::string>(unique_name, "type", "uint8");
    size_t elem_size;
    parse_type(_type, elem_size);
    _name = config.get_default<std::string>(unique_name, "name", "V");
    _array_shape = config.get_default<std::vector<int>>(
        unique_name, "array_shape", std::vector<int>({int(buf->frame_size / elem_size)}));
    {
        size_t sz = elem_size;
        for (int s : _array_shape)
            sz *= s;
        if (sz != buf->frame_size)
            throw std::invalid_argument("v4l2Input: product of 'array_shape' must equal the "
                                        "buffer frame size");
    }
    _dim_name = config.get_default<std::vector<std::string>>(unique_name, "dim_name",
                                                             std::vector<std::string>({"D"}));
    _dim_scaling = config.get_default<std::vector<std::ptrdiff_t>>(
        unique_name, "dim_scaling", std::vector<std::ptrdiff_t>({1}));
    if (_array_shape.size() != _dim_name.size() || _array_shape.size() != _dim_scaling.size())
        throw std::invalid_argument("v4l2Input: 'array_shape', 'dim_name' and 'dim_scaling' must "
                                    "all be the same length");
    _num_freq_in_frame = config.get_default<size_t>(unique_name, "num_local_freq", 1);
    _manual_freq_ids = config.get_default<std::vector<uint32_t>>(unique_name, "manual_freq_ids",
                                                                 std::vector<uint32_t>());
    _num_frames = config.get_default<int64_t>(unique_name, "num_frames", -1);
    _timeout_ms = config.get_default<int>(unique_name, "timeout_ms", 2000);

    // Open and configure the device here so that bad settings fail at construction
    // (including under --dry-run being skipped is not needed: open errors are fatal anyway).
    open_device();
}

v4l2Input::~v4l2Input() {
    close_device();
}

void v4l2Input::open_device() {
    fd = open(_device.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0)
        throw std::runtime_error(
            fmt::format(fmt("v4l2Input: cannot open {:s}: {:s}"), _device, strerror(errno)));

    v4l2_capability cap;
    memset(&cap, 0, sizeof cap);
    if (xioctl(fd, VIDIOC_QUERYCAP, &cap) < 0)
        throw std::runtime_error("v4l2Input: VIDIOC_QUERYCAP failed (not a V4L2 device?)");
    uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
    if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING))
        throw std::runtime_error("v4l2Input: device lacks video capture + streaming capability");
    INFO("Opened {:s}: {:s} (driver {:s})", _device, (const char*)cap.card,
         (const char*)cap.driver);

    if (_input >= 0) {
        int in = _input;
        if (xioctl(fd, VIDIOC_S_INPUT, &in) < 0)
            throw std::runtime_error(
                fmt::format(fmt("v4l2Input: VIDIOC_S_INPUT({:d}) failed: {:s}"), _input,
                            strerror(errno)));
        INFO("Selected input {:d}", _input);
    }
    if (_dv_timings == "query") {
        v4l2_dv_timings dv;
        memset(&dv, 0, sizeof dv);
        if (xioctl(fd, VIDIOC_QUERY_DV_TIMINGS, &dv) < 0 || xioctl(fd, VIDIOC_S_DV_TIMINGS, &dv) < 0)
            throw std::runtime_error(fmt::format(
                fmt("v4l2Input: querying/setting DV timings failed: {:s}"), strerror(errno)));
        INFO("DV timings {:d}x{:d}", dv.bt.width, dv.bt.height);
    }

    v4l2_format f;
    memset(&f, 0, sizeof f);
    f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    f.fmt.pix.width = _width;
    f.fmt.pix.height = _height;
    f.fmt.pix.pixelformat = v4l2_fourcc(_pixel_format[0], _pixel_format[1], _pixel_format[2],
                                        _pixel_format[3]);
    f.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd, VIDIOC_S_FMT, &f) < 0)
        throw std::runtime_error(
            fmt::format(fmt("v4l2Input: VIDIOC_S_FMT failed: {:s}"), strerror(errno)));
    if (f.fmt.pix.pixelformat != v4l2_fourcc(_pixel_format[0], _pixel_format[1], _pixel_format[2],
                                             _pixel_format[3])
        || (int)f.fmt.pix.width != _width || (int)f.fmt.pix.height != _height)
        throw std::runtime_error(fmt::format(
            fmt("v4l2Input: driver changed the format to {:d}x{:d}; requested {:d}x{:d} {:s}"),
            f.fmt.pix.width, f.fmt.pix.height, _width, _height, _pixel_format));
    sizeimage = f.fmt.pix.sizeimage;
    if (sizeimage != buf->frame_size)
        throw std::runtime_error(fmt::format(
            fmt("v4l2Input: V4L2 image size {:d} B != out_buf frame size {:d} B"), sizeimage,
            buf->frame_size));
    INFO("Capture format {:d}x{:d} {:s}, {:d} B per frame, io_mode {:s}", _width, _height,
         _pixel_format, sizeimage, _io_mode);

    if (_fps > 0) {
        v4l2_streamparm sp;
        memset(&sp, 0, sizeof sp);
        sp.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        sp.parm.capture.timeperframe.numerator = 1000;
        sp.parm.capture.timeperframe.denominator = (uint32_t)(_fps * 1000.0 + 0.5);
        if (xioctl(fd, VIDIOC_S_PARM, &sp) < 0)
            WARN("VIDIOC_S_PARM failed: {:s}", strerror(errno));
        // Read back what the driver actually does (S_PARM may be ignored, as on vivid's HDMI input).
        memset(&sp, 0, sizeof sp);
        sp.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        double actual = 0;
        if (xioctl(fd, VIDIOC_G_PARM, &sp) == 0 && sp.parm.capture.timeperframe.numerator > 0)
            actual = (double)sp.parm.capture.timeperframe.denominator
                     / sp.parm.capture.timeperframe.numerator;
        if (actual > 0 && actual > _fps * 1.01) {
            _soft_fps = _fps;
            INFO("Driver frame rate is {:.3f} fps; skipping frames in software to deliver {:.3f} fps",
                 actual, _fps);
        } else if (actual > 0 && actual < _fps * 0.99) {
            WARN("Driver frame rate is {:.3f} fps, below the requested {:.3f}", actual, _fps);
        } else {
            INFO("Driver frame rate {:.3f} fps (requested {:.3f})", actual, _fps);
        }
    }

    v4l2_requestbuffers rb;
    memset(&rb, 0, sizeof rb);
    rb.count = _num_v4l2_buffers;
    rb.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    rb.memory = _io_mode == "userptr" ? V4L2_MEMORY_USERPTR : V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &rb) < 0)
        throw std::runtime_error(fmt::format(
            fmt("v4l2Input: VIDIOC_REQBUFS({:s}) failed: {:s}"), _io_mode, strerror(errno)));
    if ((int)rb.count < _num_v4l2_buffers) {
        WARN("Driver granted {:d} V4L2 buffers, asked for {:d}", rb.count, _num_v4l2_buffers);
        _num_v4l2_buffers = rb.count;
    }

    if (_io_mode == "mmap") {
        mmap_bufs.resize(_num_v4l2_buffers);
        for (int i = 0; i < _num_v4l2_buffers; i++) {
            v4l2_buffer b;
            memset(&b, 0, sizeof b);
            b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            b.memory = V4L2_MEMORY_MMAP;
            b.index = i;
            if (xioctl(fd, VIDIOC_QUERYBUF, &b) < 0)
                throw std::runtime_error("v4l2Input: VIDIOC_QUERYBUF failed");
            void* p = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, b.m.offset);
            if (p == MAP_FAILED)
                throw std::runtime_error("v4l2Input: mmap of V4L2 buffer failed");
            mmap_bufs[i].start = p;
            mmap_bufs[i].length = b.length;
        }
    }
}

void v4l2Input::close_device() {
    if (fd < 0)
        return;
    if (streaming) {
        v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        xioctl(fd, VIDIOC_STREAMOFF, &t);
        streaming = false;
    }
    for (auto& m : mmap_bufs)
        if (m.start)
            munmap(m.start, m.length);
    mmap_bufs.clear();
    // Release the driver's buffers (it may still reference kotekan frame memory in userptr mode).
    v4l2_requestbuffers rb;
    memset(&rb, 0, sizeof rb);
    rb.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    rb.memory = _io_mode == "userptr" ? V4L2_MEMORY_USERPTR : V4L2_MEMORY_MMAP;
    xioctl(fd, VIDIOC_REQBUFS, &rb);
    close(fd);
    fd = -1;
}

void v4l2Input::fill_metadata(int frame_id, uint64_t frame_count, uint64_t sequence,
                              int64_t ts_sec, int64_t ts_usec, bool ts_monotonic) {
    std::shared_ptr<chordMetadata> m = get_chord_metadata(buf, frame_id);
    size_t elem_size;
    m->type = parse_type(_type, elem_size);
    m->set_name(_name);
    m->dims = (int)_array_shape.size();
    for (int d = 0; d < m->dims; ++d)
        m->set_array_dimension(d, _array_shape[d], _dim_name[d], _dim_scaling[d]);
    m->set_strides_simple();

    m->set_fpga_seq_num(int64_t(sequence) * _array_shape[0]);
    m->set_time_downsampling_fpga(1);
    m->set_frame_counter(frame_count);

    std::vector<int> coarse_freq(_num_freq_in_frame);
    std::vector<int> upchan_factor(_num_freq_in_frame, 1);
    std::vector<int> upchan_index(_num_freq_in_frame, 0);
    for (size_t f = 0; f < _num_freq_in_frame; f++)
        coarse_freq[f] = _manual_freq_ids.empty() ? int(f) : _manual_freq_ids[f % _manual_freq_ids.size()];
    m->set_coarse_freq(coarse_freq);
    m->set_freq_upchan_factor(upchan_factor);
    m->set_freq_upchan_index(upchan_index);

    // time0: the driver's capture time stamp, as wall-clock time.
    timeval tv;
    tv.tv_sec = ts_sec;
    tv.tv_usec = ts_usec;
    if (ts_monotonic) {
        timespec mono, real;
        clock_gettime(CLOCK_MONOTONIC, &mono);
        clock_gettime(CLOCK_REALTIME, &real);
        int64_t off_us = (int64_t(real.tv_sec) - mono.tv_sec) * 1000000
                         + (real.tv_nsec - mono.tv_nsec) / 1000;
        int64_t us = ts_sec * 1000000 + ts_usec + off_us;
        tv.tv_sec = us / 1000000;
        tv.tv_usec = us % 1000000;
    }
    m->set_first_packet_recv_time(tv);
}

void v4l2Input::main_thread() {
    v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (_io_mode == "userptr")
        run_userptr();
    else
        run_mmap();
    if (streaming) {
        xioctl(fd, VIDIOC_STREAMOFF, &t);
        streaming = false;
    }
}

// Software frame-rate cap: emit a frame iff fewer have been emitted than floor(elapsed * fps) + 1, where elapsed is
// the driver timestamp since the first dequeued frame. Spreads the skipped frames evenly.
bool v4l2Input::keep_frame(const timeval& ts) {
    if (_soft_fps <= 0)
        return true;
    const double t = (double)ts.tv_sec + 1e-6 * (double)ts.tv_usec;
    if (_soft_emitted == 0 && _soft_t0 == 0)
        _soft_t0 = t;
    if ((double)_soft_emitted < std::floor((t - _soft_t0) * _soft_fps + 1e-9) + 1.0) {
        _soft_emitted++;
        return true;
    }
    return false;
}

// Zero copy: the kotekan frames themselves are the V4L2 buffers.
void v4l2Input::run_userptr() {
    auto& produced = Metrics::instance().add_counter("kotekan_v4l2input_frames_total", unique_name);
    auto& dropped =
        Metrics::instance().add_counter("kotekan_v4l2input_dropped_frames_total", unique_name);
    auto& decimated =
        Metrics::instance().add_counter("kotekan_v4l2input_decimated_frames_total", unique_name);

    std::vector<int> frame_of(_num_v4l2_buffers, -1);
    std::vector<uint8_t*> ptr_of(_num_v4l2_buffers, nullptr);
    int next_frame = 0; // frame_id of the next empty frame to hand to the driver
    auto queue = [&](int index) -> bool {
        uint8_t* p = buf->wait_for_empty_frame(unique_name, next_frame);
        if (p == nullptr)
            return false;
        buf->allocate_new_metadata_object(next_frame);
        v4l2_buffer b;
        memset(&b, 0, sizeof b);
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_USERPTR;
        b.index = index;
        b.m.userptr = (unsigned long)p;
        b.length = buf->frame_size;
        if (xioctl(fd, VIDIOC_QBUF, &b) < 0)
            FATAL_ERROR("v4l2Input: VIDIOC_QBUF(userptr) failed: {:s}", strerror(errno));
        frame_of[index] = next_frame;
        ptr_of[index] = p;
        next_frame = (next_frame + 1) % buf->num_frames;
        return true;
    };
    for (int i = 0; i < _num_v4l2_buffers; i++)
        if (!queue(i))
            return;

    v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMON, &t) < 0)
        FATAL_ERROR("v4l2Input: VIDIOC_STREAMON failed: {:s}", strerror(errno));
    streaming = true;

    uint64_t frame_count = 0, expected_seq = 0;
    bool first = true;
    int waited_ms = 0;
    while (!stop_thread) {
        pollfd p = {fd, POLLIN, 0};
        int r = poll(&p, 1, 100);
        if (r == 0) {
            waited_ms += 100;
            if (waited_ms >= _timeout_ms)
                FATAL_ERROR("v4l2Input: no frame from {:s} for {:d} ms", _device, waited_ms);
            continue;
        }
        if (r < 0 && errno != EINTR)
            FATAL_ERROR("v4l2Input: poll failed: {:s}", strerror(errno));
        waited_ms = 0;

        v4l2_buffer b;
        memset(&b, 0, sizeof b);
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_USERPTR;
        if (xioctl(fd, VIDIOC_DQBUF, &b) < 0) {
            if (errno == EAGAIN)
                continue;
            FATAL_ERROR("v4l2Input: VIDIOC_DQBUF failed: {:s}", strerror(errno));
        }
        if (!keep_frame(b.timestamp)) {
            // Under the fps cap: hand the same kotekan frame straight back to the driver, deliver nothing.
            decimated.inc();
            if (!first && b.sequence > expected_seq)
                dropped.inc(b.sequence - expected_seq);
            first = false;
            expected_seq = b.sequence + 1;
            v4l2_buffer rq;
            memset(&rq, 0, sizeof rq);
            rq.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            rq.memory = V4L2_MEMORY_USERPTR;
            rq.index = b.index;
            rq.m.userptr = (unsigned long)ptr_of[b.index];
            rq.length = buf->frame_size;
            if (xioctl(fd, VIDIOC_QBUF, &rq) < 0)
                FATAL_ERROR("v4l2Input: VIDIOC_QBUF(userptr) failed: {:s}", strerror(errno));
            continue;
        }
        int frame_id = frame_of[b.index];
        if (b.bytesused != buf->frame_size)
            WARN("Short frame: {:d} of {:d} bytes", b.bytesused, buf->frame_size);
        if (b.flags & V4L2_BUF_FLAG_ERROR)
            WARN("Driver flagged frame sequence {:d} as corrupt", b.sequence);
        if (!first && b.sequence > expected_seq)
            dropped.inc(b.sequence - expected_seq);
        first = false;
        expected_seq = b.sequence + 1;

        fill_metadata(frame_id, frame_count, b.sequence, b.timestamp.tv_sec, b.timestamp.tv_usec,
                      (b.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC);
        buf->mark_frame_full(unique_name, frame_id);
        produced.inc();
        frame_count++;

        if (_num_frames >= 0 && (int64_t)frame_count >= _num_frames) {
            INFO("Captured the requested number of frames ({:d}) - exiting", _num_frames);
            break;
        }
        // Hand the driver the next empty frame in this slot. This blocks if the consumer is
        // slow; the driver keeps filling its other buffers (and drops if it runs out).
        if (!queue(b.index))
            break;
    }
}

// One copy: driver-owned mmap buffers into the next empty frame.
void v4l2Input::run_mmap() {
    auto& produced = Metrics::instance().add_counter("kotekan_v4l2input_frames_total", unique_name);
    auto& dropped =
        Metrics::instance().add_counter("kotekan_v4l2input_dropped_frames_total", unique_name);
    auto& decimated =
        Metrics::instance().add_counter("kotekan_v4l2input_decimated_frames_total", unique_name);

    for (int i = 0; i < _num_v4l2_buffers; i++) {
        v4l2_buffer b;
        memset(&b, 0, sizeof b);
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        b.index = i;
        if (xioctl(fd, VIDIOC_QBUF, &b) < 0)
            FATAL_ERROR("v4l2Input: VIDIOC_QBUF(mmap) failed: {:s}", strerror(errno));
    }
    v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMON, &t) < 0)
        FATAL_ERROR("v4l2Input: VIDIOC_STREAMON failed: {:s}", strerror(errno));
    streaming = true;

    int frame_id = 0;
    uint64_t frame_count = 0, expected_seq = 0;
    bool first = true;
    int waited_ms = 0;
    while (!stop_thread) {
        pollfd p = {fd, POLLIN, 0};
        int r = poll(&p, 1, 100);
        if (r == 0) {
            waited_ms += 100;
            if (waited_ms >= _timeout_ms)
                FATAL_ERROR("v4l2Input: no frame from {:s} for {:d} ms", _device, waited_ms);
            continue;
        }
        if (r < 0 && errno != EINTR)
            FATAL_ERROR("v4l2Input: poll failed: {:s}", strerror(errno));
        waited_ms = 0;

        v4l2_buffer b;
        memset(&b, 0, sizeof b);
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        if (xioctl(fd, VIDIOC_DQBUF, &b) < 0) {
            if (errno == EAGAIN)
                continue;
            FATAL_ERROR("v4l2Input: VIDIOC_DQBUF failed: {:s}", strerror(errno));
        }
        if (b.flags & V4L2_BUF_FLAG_ERROR)
            WARN("Driver flagged frame sequence {:d} as corrupt", b.sequence);
        if (!first && b.sequence > expected_seq)
            dropped.inc(b.sequence - expected_seq);
        first = false;
        expected_seq = b.sequence + 1;

        if (!keep_frame(b.timestamp)) {
            decimated.inc();
            if (xioctl(fd, VIDIOC_QBUF, &b) < 0)
                FATAL_ERROR("v4l2Input: VIDIOC_QBUF(mmap) failed: {:s}", strerror(errno));
            continue;
        }
        uint8_t* dst = buf->wait_for_empty_frame(unique_name, frame_id);
        if (dst == nullptr)
            break;
        buf->allocate_new_metadata_object(frame_id);
        memcpy(dst, mmap_bufs[b.index].start, std::min<size_t>(b.bytesused, buf->frame_size));
        fill_metadata(frame_id, frame_count, b.sequence, b.timestamp.tv_sec, b.timestamp.tv_usec,
                      (b.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC);
        buf->mark_frame_full(unique_name, frame_id);
        produced.inc();
        frame_count++;
        frame_id = (frame_id + 1) % buf->num_frames;

        // Give the buffer back to the driver now that its contents are copied out.
        if (xioctl(fd, VIDIOC_QBUF, &b) < 0)
            FATAL_ERROR("v4l2Input: VIDIOC_QBUF(mmap) failed: {:s}", strerror(errno));

        if (_num_frames >= 0 && (int64_t)frame_count >= _num_frames) {
            INFO("Captured the requested number of frames ({:d}) - exiting", _num_frames);
            break;
        }
    }
}
