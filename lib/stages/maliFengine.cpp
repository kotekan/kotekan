#include "maliFengine.hpp"

#include "Config.hpp"          // for Config
#include "StageFactory.hpp"    // for REGISTER_KOTEKAN_STAGE
#include "adcFengine.hpp"      // for adcFengine
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "kotekanLogging.hpp"  // for INFO, WARN

#include <CL/cl_ext.h> // for CL_IMPORT_TYPE_ARM, CL_IMPORT_TYPE_DMA_BUF_ARM, CL_IMPORT_TYPE_HOST_ARM
#include <algorithm>   // for min
#include <stdexcept>   // for runtime_error

using kotekan::bufferContainer;
using kotekan::Config;

REGISTER_KOTEKAN_STAGE(maliFengine);

#define CLCHK(x)                                                                                   \
    do {                                                                                           \
        cl_int e_ = (x);                                                                           \
        if (e_ != CL_SUCCESS)                                                                      \
            throw std::runtime_error("maliFengine: OpenCL error " + std::to_string(e_) + " in " #x); \
    } while (0)

maliFengine::maliFengine(Config& config, const std::string& unique_name,
                         bufferContainer& buffer_container) :
    adcFengine(config, unique_name, buffer_container, "maliFengine") {}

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

void maliFengine::gpu_setup() {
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

void maliFengine::gpu_run(int frame_in, uint8_t* in, int frame_out, uint8_t* out, bool hist_ok) {
    const size_t hist_bytes = (size_t)(_P - 1) * _N * 2;       // payload bytes of P-1 blocks
    const size_t frame_payload = (size_t)_samples_per_frame * 2; // payload bytes per frame
    const size_t hist_out = (size_t)(_P - 1) * _L * 2;         // output bytes of P-1 spectra
    cl_mem x = _in_mem.empty() ? _in_dev : _in_mem[frame_in];
    cl_mem y = _out_mem.empty() ? _out_dev : _out_mem[frame_out];
    if (_in_mem.empty())
        CLCHK(clEnqueueWriteBuffer(_q, _in_dev, CL_FALSE, 0, in_buf->frame_size, in, 0, nullptr,
                                   nullptr));
    if (_P > 1) // this frame's first P-1 blocks -> upper half of the staging buffer
        copy_payload(x, 0, hist_bytes, _stage, hist_bytes);
    maliFengineKernel::engine_run(_eng, x, y);
    if (hist_ok) { // first P-1 spectra again, with the previous frame's blocks
        maliFengineKernel::engine_run(_eng_hist, _stage, _stage_out);
        CLCHK(clEnqueueCopyBuffer(_q, _stage_out, y, hist_out, 0, hist_out, 0, nullptr, nullptr));
    }
    if (_P > 1) // this frame's last P-1 blocks -> lower half, for the next frame
        copy_payload(x, frame_payload - hist_bytes, frame_payload, _stage, 0);
    if (_out_mem.empty())
        CLCHK(clEnqueueReadBuffer(_q, _out_dev, CL_FALSE, 0, out_buf->frame_size, out, 0, nullptr,
                                  nullptr));
    CLCHK(clFinish(_q));
}
