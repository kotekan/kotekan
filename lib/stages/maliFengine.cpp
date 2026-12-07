#include "maliFengine.hpp"

#include "Config.hpp"            // for Config
#include "NDArray.hpp"           // for GenericNDArray
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "chordMetadata.hpp"     // for chordMetadata, get_chord_metadata, metadata_is_chord
#include "kotekanLogging.hpp"    // for INFO, WARN, FATAL_ERROR
#include "pfbPrototype.hpp"      // for pfb_prototype, pfb_window_from_string
#include "prometheusMetrics.hpp" // for Metrics

#include <CL/cl_ext.h> // for CL_IMPORT_TYPE_ARM, CL_IMPORT_TYPE_DMA_BUF_ARM, CL_IMPORT_TYPE_HOST_ARM
#include <algorithm>   // for min
#include <chrono>      // for steady_clock
#include <exception>   // for exception
#include <functional>  // for bind
#include <stdexcept>   // for runtime_error

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(maliFengine);

#define CLCHK(x)                                                                                   \
    do {                                                                                           \
        cl_int e_ = (x);                                                                           \
        if (e_ != CL_SUCCESS)                                                                      \
            throw std::runtime_error("maliFengine: OpenCL error " + std::to_string(e_) + " in " #x); \
    } while (0)

maliFengine::maliFengine(Config& config, const std::string& unique_name,
                         bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&maliFengine::main_thread, this)) {

    in_buf = get_buffer("in_buf");
    in_buf->register_consumer(unique_name);
    out_buf = get_buffer("out_buf");
    out_buf->register_producer(unique_name);
    // out_buf's layout [T, F, P, D] and quantity name are declared in the config (kotekan_buffer: ndarray).
    out_buf->require_frame_desc();
    {
        auto desc = out_buf->get_frame_desc<kotekan::GenericNDArray>();
        if (!desc || !desc->get_quantity_name().valid()) {
            FATAL_ERROR("maliFengine: out_buf {:s} must be an ndarray buffer with a quantity_name "
                        "(e.g. \"E\"): it names the array in the output metadata.",
                        out_buf->buffer_name);
            return;
        }
    }

    _L = config.get_default<int>(unique_name, "spectrum_length", 8192);
    _N = 2 * _L;
    if (_N < 256 || _N > 16384 || (_N & (_N - 1))) {
        FATAL_ERROR("maliFengine: spectrum_length must be a power of two from 128 to 8192 (FFT "
                    "length 256..16384, the range the kernel was verified over); got {:d}.",
                    _L);
        return;
    }
    _P = config.get_default<int>(unique_name, "num_taps", 4);
    _zone = config.get_default<int>(unique_name, "nyquist_zone", 1);
    if (_P < 1 || _zone < 1) {
        FATAL_ERROR("maliFengine: num_taps ({:d}) and nyquist_zone ({:d}) must be at least 1.", _P,
                    _zone);
        return;
    }
    if (_P > 1) {
        const std::string window =
            config.get_default<std::string>(unique_name, "pfb_window", "hamming");
        try {
            _proto = pfb_prototype(_N, _P, pfb_window_from_string(window));
        } catch (const std::exception& e) {
            FATAL_ERROR("maliFengine: {:s}", e.what());
            return;
        }
    } else {
        _proto.assign(_N, 1.0f); // plain FFT
    }

    // One gain per channel, the same for both polarizations.
    const float g = config.get_default<float>(unique_name, "quant_gain", 1.0f);
    std::vector<float> cg(_L, 1.0f);
    if (config.exists(unique_name, "channel_gains")) {
        cg = config.get<std::vector<float>>(unique_name, "channel_gains");
        if ((int)cg.size() != _L) {
            FATAL_ERROR("maliFengine: channel_gains has {:d} entries, need spectrum_length = {:d}.",
                        (int)cg.size(), _L);
            return;
        }
    }
    _gain.resize(2 * (size_t)_L);
    for (int j = 0; j < _L; j++)
        _gain[2 * j] = _gain[2 * j + 1] = g * cg[j];

    // Input layout.
    _line_payload = config.get_default<int>(unique_name, "line_payload", 0);
    if (_line_payload) {
        _line_stride = config.get_default<int>(unique_name, "line_stride", _line_payload + 8);
        if (_line_payload < 8 || (_line_payload & (_line_payload - 1))
            || _line_stride < _line_payload + 8 || _line_stride % 8
            || in_buf->frame_size % _line_stride) {
            FATAL_ERROR("maliFengine: need line_payload a power of two >= 8, line_stride >= "
                        "line_payload + 8 and a multiple of 8, and in_buf frames ({:d} B) a whole "
                        "number of lines; got line_payload {:d}, line_stride {:d}.",
                        in_buf->frame_size, _line_payload, _line_stride);
            return;
        }
        _samples_per_frame = int64_t(in_buf->frame_size / _line_stride) * _line_payload / 2;
    } else {
        _line_stride = 0;
        _samples_per_frame = in_buf->frame_size / 2;
    }
    if (_samples_per_frame % _N || _samples_per_frame / _N < std::max(1, _P - 1)) {
        FATAL_ERROR("maliFengine: an in_buf frame holds {:d} time samples: it must hold a whole "
                    "number (>= num_taps - 1) of FFT lengths N = {:d}.",
                    _samples_per_frame, _N);
        return;
    }
    _B = int(_samples_per_frame / _N);
    if (out_buf->frame_size != (size_t)_B * _L * 2) {
        FATAL_ERROR("maliFengine: out_buf frames must be {:d} spectra x {:d} channels x 2 pols = "
                    "{:d} B; got {:d} B.",
                    _B, _L, (size_t)_B * _L * 2, out_buf->frame_size);
        return;
    }
    _zero_copy = config.get_default<bool>(unique_name, "zero_copy", true);

    // CHORD frequency ids: freq = floor(z/2) fs + id * (+-fs/N), counting down in even zones.
    _coarse_freq.resize(_L);
    for (int j = 0; j < _L; j++)
        _coarse_freq[j] = (_zone % 2) ? j + 1 : _L - j;
    _upchan_factor.assign(_L, 1);
    _upchan_index.assign(_L, 0);

    _m_gpu_seconds = &Metrics::instance().add_gauge("kotekan_malifengine_gpu_seconds", unique_name);
    _m_restarts =
        &Metrics::instance().add_counter("kotekan_malifengine_history_restarts_total", unique_name);
}

maliFengine::~maliFengine() {
    cl_teardown();
}

cl_mem maliFengine::import_frame(Buffer* buf, int id, cl_mem_flags flags) {
    cl_int err = CL_SUCCESS;
    cl_mem m = nullptr;
    int fd = buf->get_dmabuf_fd(id);
    if (fd >= 0) {
        const intptr_t props[] = {CL_IMPORT_TYPE_ARM, CL_IMPORT_TYPE_DMA_BUF_ARM, 0};
        m = _import(_ctx, flags, props, &fd, buf->frame_size, &err);
    } else {
        const intptr_t props[] = {CL_IMPORT_TYPE_ARM, CL_IMPORT_TYPE_HOST_ARM, 0};
        m = _import(_ctx, flags, props, buf->frames[id], buf->frame_size, &err);
    }
    if (err != CL_SUCCESS) {
        WARN("maliFengine: importing frame {:d} of {:s} ({:s}) failed with OpenCL error {:d}", id,
             buf->buffer_name, fd >= 0 ? "dma-buf" : "host memory", err);
        return nullptr;
    }
    return m;
}

void maliFengine::cl_setup() {
    cl_uint np = 0;
    if (clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || np == 0)
        throw std::runtime_error("maliFengine: no OpenCL platform (on the Orange Pi, set "
                                 "OCL_ICD_VENDORS and LD_LIBRARY_PATH for the libmali blob)");
    std::vector<cl_platform_id> plats(np);
    CLCHK(clGetPlatformIDs(np, plats.data(), nullptr));
    for (cl_platform_id p : plats)
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &_dev, nullptr) == CL_SUCCESS) {
            _plat = p;
            break;
        }
    if (!_plat)
        throw std::runtime_error("maliFengine: no OpenCL GPU device");
    char dev_name[256] = {0};
    clGetDeviceInfo(_dev, CL_DEVICE_NAME, sizeof dev_name - 1, dev_name, nullptr);
    cl_int err;
    _ctx = clCreateContext(nullptr, 1, &_dev, nullptr, nullptr, &err);
    CLCHK(err);
    _q = clCreateCommandQueueWithProperties(_ctx, _dev, nullptr, &err);
    CLCHK(err);
    auto mk = [&](size_t n) {
        cl_mem m = clCreateBuffer(_ctx, CL_MEM_READ_WRITE, n, nullptr, &err);
        CLCHK(err);
        return m;
    };

    maliFengineKernel::EngineParams p{};
    p.N = _N;
    p.P = _P;
    p.zone = _zone;
    p.proto = _proto.data();
    p.gain = _gain.data();
    p.plat = _plat;
    p.dev = _dev;
    p.ctx = _ctx;
    p.q = _q;
    p.LP = _line_payload ? _line_payload : 1; // LP 1: contiguous samples
    p.S = _line_payload ? _line_stride : 8;
    p.B = _B;
    p.xbytes = in_buf->frame_size;
    _eng = maliFengineKernel::engine_init(p);
    INFO("maliFengine: {:s}, N = {:d}, {:d} taps, zone {:d}, {:d} spectra per frame: {:s}", dev_name,
         _N, _P, _zone, _B, maliFengineKernel::engine_describe(_eng));
    if (_P > 1) {
        // The frame boundary: the previous frame's last P-1 blocks and this frame's first P-1,
        // contiguous, give this frame's first P-1 spectra with their true history.
        p.LP = 1;
        p.S = 8;
        p.B = 2 * (_P - 1);
        p.xbytes = (size_t)p.B * _N * 2;
        _eng_hist = maliFengineKernel::engine_init(p);
        _stage = mk(p.xbytes);
        _stage_out = mk((size_t)p.B * _L * 2);
    }

    _import = (import_fn)clGetExtensionFunctionAddressForPlatform(_plat, "clImportMemoryARM");
    auto import_all = [&](Buffer* buf, cl_mem_flags flags, std::vector<cl_mem>& mem) {
        if (!_zero_copy || !_import)
            return false;
        for (int i = 0; i < buf->num_frames; i++) {
            cl_mem m = import_frame(buf, i, flags);
            if (!m) {
                for (cl_mem x : mem)
                    clReleaseMemObject(x);
                mem.clear();
                return false;
            }
            mem.push_back(m);
        }
        return true;
    };
    if (!import_all(in_buf, CL_MEM_READ_ONLY, _in_mem))
        _in_dev = mk(in_buf->frame_size);
    if (!import_all(out_buf, CL_MEM_READ_WRITE, _out_mem))
        _out_dev = mk(out_buf->frame_size);
    auto how = [](Buffer* buf, bool imported) {
        return !imported ? "copied through a device buffer"
                         : buf->get_dmabuf_fd(0) >= 0 ? "imported as dma-bufs" : "imported host memory";
    };
    INFO("maliFengine: input frames {:s}, output frames {:s}", how(in_buf, !_in_mem.empty()),
         how(out_buf, !_out_mem.empty()));
}

void maliFengine::cl_teardown() {
    for (cl_mem m : _in_mem)
        clReleaseMemObject(m);
    for (cl_mem m : _out_mem)
        clReleaseMemObject(m);
    _in_mem.clear();
    _out_mem.clear();
    for (cl_mem* m : {&_in_dev, &_out_dev, &_stage, &_stage_out})
        if (*m) {
            clReleaseMemObject(*m);
            *m = nullptr;
        }
    maliFengineKernel::engine_free(_eng);
    maliFengineKernel::engine_free(_eng_hist);
    _eng = _eng_hist = nullptr;
    if (_q)
        clReleaseCommandQueue(_q);
    if (_ctx)
        clReleaseContext(_ctx);
    _q = nullptr;
    _ctx = nullptr;
}

void maliFengine::copy_payload(cl_mem src, size_t a, size_t b, cl_mem dst, size_t d) {
    if (!_line_payload) {
        if (b > a)
            CLCHK(clEnqueueCopyBuffer(_q, src, dst, a, d, b - a, 0, nullptr, nullptr));
        return;
    }
    const size_t LP = _line_payload, S = _line_stride;
    while (a < b) {
        const size_t line = a / LP, off = a % LP;
        if (off == 0 && b - a >= LP) { // whole lines: one rectangular copy, headers left out
            const size_t rows = (b - a) / LP;
            const size_t so[3] = {8, line, 0}, dso[3] = {d % LP, d / LP, 0}, reg[3] = {LP, rows, 1};
            CLCHK(clEnqueueCopyBufferRect(_q, src, dst, so, dso, reg, S, 0, LP, 0, 0, nullptr,
                                          nullptr));
            a += rows * LP;
            d += rows * LP;
        } else { // part of a line
            const size_t n = std::min(LP - off, b - a);
            CLCHK(clEnqueueCopyBuffer(_q, src, dst, line * S + 8 + off, d, n, 0, nullptr, nullptr));
            a += n;
            d += n;
        }
    }
}

void maliFengine::main_thread() {
    try {
        cl_setup();
    } catch (const std::exception& e) {
        FATAL_ERROR("{:s}", e.what());
        return;
    }

    const size_t hist_bytes = (size_t)(_P - 1) * _N * 2;       // payload bytes of P-1 blocks
    const size_t frame_payload = (size_t)_samples_per_frame * 2; // payload bytes per frame
    const size_t hist_out = (size_t)(_P - 1) * _L * 2;         // output bytes of P-1 spectra
    int frame_in = 0, frame_out = 0;
    bool have_prev = false, warned_align = false;
    int64_t prev_seq = 0;

    while (!stop_thread) {
        uint8_t* in = in_buf->wait_for_full_frame(unique_name, frame_in);
        if (in == nullptr)
            break;
        uint8_t* out = out_buf->wait_for_empty_frame(unique_name, frame_out);
        if (out == nullptr)
            break;
        if (!metadata_is_chord(in_buf, frame_in)) {
            FATAL_ERROR("maliFengine: {:s} frame {:d} has no chordMetadata", in_buf->buffer_name,
                        frame_in);
            break;
        }
        const std::shared_ptr<chordMetadata> mi = get_chord_metadata(in_buf, frame_in);
        const int64_t seq = mi->has_fpga_seq_num() ? mi->get_fpga_seq_num()
                                                   : (have_prev ? prev_seq + _samples_per_frame : 0);
        if (seq % _N && !warned_align) {
            WARN("maliFengine: fpga_seq_num {:d} is not a multiple of N = {:d}: output "
                 "fpga_seq_num is rounded down",
                 seq, _N);
            warned_align = true;
        }
        const bool hist_ok = _P > 1 && have_prev && seq == prev_seq + _samples_per_frame;

        const auto t0 = std::chrono::steady_clock::now();
        try {
            cl_mem x = _in_mem.empty() ? _in_dev : _in_mem[frame_in];
            cl_mem y = _out_mem.empty() ? _out_dev : _out_mem[frame_out];
            if (_in_mem.empty())
                CLCHK(clEnqueueWriteBuffer(_q, _in_dev, CL_FALSE, 0, in_buf->frame_size, in, 0,
                                           nullptr, nullptr));
            if (_P > 1) // this frame's first P-1 blocks -> upper half of the staging buffer
                copy_payload(x, 0, hist_bytes, _stage, hist_bytes);
            maliFengineKernel::engine_run(_eng, x, y);
            if (hist_ok) { // first P-1 spectra again, with the previous frame's blocks
                maliFengineKernel::engine_run(_eng_hist, _stage, _stage_out);
                CLCHK(clEnqueueCopyBuffer(_q, _stage_out, y, hist_out, 0, hist_out, 0, nullptr,
                                          nullptr));
            }
            if (_P > 1) // this frame's last P-1 blocks -> lower half, for the next frame
                copy_payload(x, frame_payload - hist_bytes, frame_payload, _stage, 0);
            if (_out_mem.empty())
                CLCHK(clEnqueueReadBuffer(_q, _out_dev, CL_FALSE, 0, out_buf->frame_size, out, 0,
                                          nullptr, nullptr));
            CLCHK(clFinish(_q));
        } catch (const std::exception& e) {
            FATAL_ERROR("{:s}", e.what());
            break;
        }
        _m_gpu_seconds->set(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (_P > 1 && !hist_ok)
            _m_restarts->inc();

        out_buf->allocate_new_metadata_object(frame_out);
        const std::shared_ptr<chordMetadata> mo = get_chord_metadata(out_buf, frame_out);
        mo->deepCopy(mi);
        mo->set_from_frame_desc(out_buf->get_frame_desc<kotekan::GenericNDArray>());
        mo->set_fpga_seq_num(seq / _N); // spectrum b's newest block is ADC samples [(s+b)N, (s+b+1)N)
        mo->set_time_downsampling_fpga(1);
        mo->set_coarse_freq(_coarse_freq);
        mo->set_freq_upchan_factor(_upchan_factor);
        mo->set_freq_upchan_index(_upchan_index);
        // Lost spectra: those reading lost input samples (an upper bound: each lost block spoils
        // P spectra), and the first P-1 without history.
        const int64_t lost_in = mi->has_lost_timesamples() ? mi->get_lost_timesamples() : 0;
        int64_t lost = lost_in > 0 ? (lost_in + _N - 1) / _N + _P - 1 : 0;
        if (_P > 1 && !hist_ok)
            lost += _P - 1;
        mo->set_lost_timesamples(int32_t(std::min<int64_t>(lost, _B)));

        prev_seq = seq;
        have_prev = true;
        in_buf->mark_frame_empty(unique_name, frame_in);
        out_buf->mark_frame_full(unique_name, frame_out);
        frame_in = (frame_in + 1) % in_buf->num_frames;
        frame_out = (frame_out + 1) % out_buf->num_frames;
    }
}
