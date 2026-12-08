#include "cudaFengine.hpp"

#include "Config.hpp"            // for Config
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "adcFengine.hpp"        // for adcFengine
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "cudaFengineKernel.hpp" // for EngineParams, engine_init, engine_run, ...
#include "kotekanLogging.hpp"    // for INFO, WARN

#include <cuda_runtime_api.h> // for cudaHostRegister, cudaMemcpyAsync, ...
#include <stdexcept>          // for runtime_error

using kotekan::bufferContainer;
using kotekan::Config;

REGISTER_KOTEKAN_STAGE(cudaFengine);

#define CUCHK(x)                                                                                   \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess)                                                                     \
            throw std::runtime_error(std::string("cudaFengine: ") + cudaGetErrorString(e_)        \
                                     + " in " #x);                                                \
    } while (0)

cudaFengine::cudaFengine(Config& config, const std::string& unique_name,
                         bufferContainer& buffer_container) :
    adcFengine(config, unique_name, buffer_container, "cudaFengine") {}

cudaFengine::~cudaFengine() {
    teardown();
}

bool cudaFengine::register_frames(Buffer* buf, std::vector<uint8_t*>& dev) {
    const size_t first = _registered.size();
    for (int i = 0; i < buf->num_frames; i++) {
        void* h = buf->frames[i];
        void* d = nullptr;
        cudaError_t err = cudaHostRegister(h, buf->frame_size, cudaHostRegisterMapped);
        if (err == cudaSuccess) {
            _registered.push_back(h);
            err = cudaHostGetDevicePointer(&d, h, 0);
        }
        if (err != cudaSuccess) {
            WARN("cudaFengine: registering frame {:d} of {:s} with CUDA failed: {:s}", i,
                 buf->buffer_name, cudaGetErrorString(err));
            cudaGetLastError(); // clear the error
            while (_registered.size() > first) {
                cudaHostUnregister(_registered.back());
                _registered.pop_back();
            }
            dev.clear();
            return false;
        }
        dev.push_back((uint8_t*)d);
    }
    return true;
}

void cudaFengine::gpu_setup() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0)
        throw std::runtime_error("cudaFengine: no CUDA device");
    CUCHK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CUCHK(cudaGetDeviceProperties(&prop, 0));
    cudaStream_t st;
    CUCHK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    _stream = st;

    cudaFengineKernel::EngineParams p{};
    p.N = _N;
    p.P = _P;
    p.zone = _zone;
    p.LP = _line_payload;
    p.S = _line_stride;
    p.B = _B;
    p.proto = _proto.data();
    p.gain = _gain.data();
    p.stream = _stream;
    _eng = cudaFengineKernel::engine_init(p);
    INFO("cudaFengine: {:s}, N = {:d}, {:d} taps, zone {:d}, {:d} spectra per frame: {:s}", prop.name,
         _N, _P, _zone, _B, cudaFengineKernel::engine_describe(_eng));

    if (!_zero_copy || !register_frames(in_buf, _in_reg))
        CUCHK(cudaMalloc((void**)&_in_dev, in_buf->frame_size));
    if (!_zero_copy || !register_frames(out_buf, _out_reg))
        CUCHK(cudaMalloc((void**)&_out_dev, out_buf->frame_size));
    INFO("cudaFengine: input frames {:s}, output frames {:s}",
         _in_reg.empty() ? "copied through a device buffer" : "registered with CUDA (read in place)",
         _out_reg.empty() ? "copied through a device buffer" : "registered with CUDA (written in place)");
}

void cudaFengine::gpu_run(int frame_in, uint8_t* in, int frame_out, uint8_t* out, bool hist_ok) {
    cudaStream_t st = (cudaStream_t)_stream;
    const uint8_t* x = _in_reg.empty() ? _in_dev : _in_reg[frame_in];
    uint8_t* y = _out_reg.empty() ? _out_dev : _out_reg[frame_out];
    if (_in_reg.empty())
        CUCHK(cudaMemcpyAsync(_in_dev, in, in_buf->frame_size, cudaMemcpyHostToDevice, st));
    cudaFengineKernel::engine_run(_eng, x, y, hist_ok);
    if (_out_reg.empty())
        CUCHK(cudaMemcpyAsync(out, _out_dev, out_buf->frame_size, cudaMemcpyDeviceToHost, st));
    CUCHK(cudaStreamSynchronize(st));
}

void cudaFengine::teardown() {
    if (_stream)
        cudaStreamSynchronize((cudaStream_t)_stream);
    for (void* h : _registered)
        cudaHostUnregister(h);
    _registered.clear();
    _in_reg.clear();
    _out_reg.clear();
    for (uint8_t** m : {&_in_dev, &_out_dev})
        if (*m) {
            cudaFree(*m);
            *m = nullptr;
        }
    cudaFengineKernel::engine_free(_eng);
    _eng = nullptr;
    if (_stream)
        cudaStreamDestroy((cudaStream_t)_stream);
    _stream = nullptr;
}
