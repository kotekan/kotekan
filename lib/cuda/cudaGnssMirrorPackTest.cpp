// The mirror row's pack kernel (launch_mirror_pack) against its host reference (pack_at) at
// production shape: every byte of the row's lanes, the bytes outside them untouched, and the
// kernel's time. Run: ./lib/cuda/cuda_gnss_mirror_pack_test [device]

#include "cudaGnssMirrorPack.hpp" // for launch_mirror_pack

#include "gnssMirrorPack.hpp" // for plan_frame, pack_at, MIRROR_N_PRN, MIRROR_LANES

#include <cstdint>        // for int64_t, uint8_t
#include <cstdio>         // for printf
#include <cstdlib>        // for atoi
#include <cuda_runtime.h> // for cudaMalloc, cudaMemcpy, cudaEvent*
#include <random>         // for mt19937
#include <vector>         // for vector

using namespace gnss::mirror;
using gnss_cuda::launch_mirror_pack;

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);        \
            return 2;                                                                              \
        }                                                                                          \
    } while (0)

int main(int argc, char** argv) {
    CK(cudaSetDevice(argc > 1 ? std::atoi(argv[1]) : 0));
    constexpr int N_CHAN = 7, N_HOPS = 8192, HPR = 2048, N_REC = N_HOPS / HPR;
    constexpr int STRIDE = 38, PITCH = 384, BASE = 128, LANES = MIRROR_LANES * MIRROR_N_PRN;
    const std::vector<int> chan_map = {2, 7, 11, 19, 23, 30, 37};
    const Grid g = Grid::from_unix(1796334003000003890LL, 18, 14820);
    const int64_t hop0 = 19'281'070'616LL;

    std::mt19937 rng(5);
    std::vector<uint8_t> codes((size_t)N_CHAN * N_HOPS);
    for (auto& c : codes)
        c = (uint8_t)(rng() & 15);
    for (int k = 3 * HPR + 100; k < 3 * HPR + 300; ++k) // a gap: record 3 does not run
        codes[(size_t)4 * N_HOPS + k] = MISSING;
    std::vector<Model> models;
    for (int prn : {3, 17, 30}) {
        Model m;
        m.prn = (uint16_t)prn;
        const int64_t t = g.gpst_of_hop(hop0 - 5000 * prn);
        m.gpst_s = t / 2'000'000'000 * 2;
        m.sample0 = (t - m.gpst_s * 1'000'000'000) / HOP_NS;
        m.offset_ns = (int32_t)((t - m.gpst_s * 1'000'000'000) % HOP_NS);
        m.cycles_frac = 0.1 * prn;
        m.hz = 2000.0 * prn - 31000.0;
        m.hz_per_s = 0.3 * prn;
        models.push_back(m);
    }
    const FramePlan p = plan_frame(codes.data(), N_CHAN, N_REC, HPR, models, g, hop0, 1.0);

    uint8_t *d_codes, *d_run, *d_synth;
    double* d_rot;
    float* d_scale;
    int* d_map;
    const size_t synth_bytes = (size_t)N_HOPS * STRIDE * PITCH;
    CK(cudaMalloc(&d_codes, codes.size()));
    CK(cudaMalloc(&d_run, p.run.size()));
    CK(cudaMalloc(&d_rot, p.rot.size() * sizeof(double)));
    CK(cudaMalloc(&d_scale, p.scale.size() * sizeof(float)));
    CK(cudaMalloc(&d_map, chan_map.size() * sizeof(int)));
    CK(cudaMalloc(&d_synth, synth_bytes));
    CK(cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_run, p.run.data(), p.run.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rot, p.rot.data(), p.rot.size() * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_scale, p.scale.data(), p.scale.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_map, chan_map.data(), chan_map.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_synth, 0x55, synth_bytes));

    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(launch_mirror_pack(d_codes, d_run, d_rot, d_scale, d_map, N_CHAN, N_HOPS, HPR, STRIDE, BASE,
                          PITCH, d_synth, 0));
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> synth(synth_bytes);
    CK(cudaMemcpy(synth.data(), d_synth, synth_bytes, cudaMemcpyDeviceToHost));

    long long bad = 0, other = 0, running = 0, zero = 0;
    for (int k = 0; k < N_HOPS; ++k)
        for (int c = 0; c < N_CHAN; ++c)
            for (int l = 0; l < LANES; ++l) {
                const uint8_t want = pack_at(p, codes.data(), k, c, l);
                const uint8_t got = synth[((size_t)k * STRIDE + chan_map[c]) * PITCH + BASE + l];
                bad += got != want;
                running += want != 0x88;
                zero += want == 0x88;
            }
    for (size_t i = 0; i < synth_bytes; ++i) {
        const size_t lane = i % PITCH, chan = i / PITCH % STRIDE;
        bool ours = lane >= (size_t)BASE && lane < (size_t)(BASE + LANES);
        bool our_chan = false;
        for (int m : chan_map)
            our_chan = our_chan || (size_t)m == chan;
        if (!(ours && our_chan))
            other += synth[i] != 0x55;
    }

    float ms_total = 0;
    const int reps = 20;
    CK(cudaEventRecord(a));
    for (int r = 0; r < reps; ++r)
        CK(launch_mirror_pack(d_codes, d_run, d_rot, d_scale, d_map, N_CHAN, N_HOPS, HPR, STRIDE,
                              BASE, PITCH, d_synth, 0));
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms_total, a, b));

    int records_run = 0;
    for (uint8_t r : p.run)
        records_run += r;
    printf("bytes compared %lld (%lld packed, %lld 0x88), mismatched %lld; bytes outside the row "
           "changed %lld; satellite records run %d of %d; kernel %.3f ms a frame\n",
           running + zero, running, zero, bad, other, records_run, N_REC * 3, ms_total / reps);
    const bool ok = bad == 0 && other == 0 && records_run == 3 * 3 && running > 0;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
