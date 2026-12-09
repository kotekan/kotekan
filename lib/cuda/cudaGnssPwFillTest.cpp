// The P(Y) chip fill kernel against the host reference (gps_p::Tables, gnss::pw), every chip,
// and its time at production shape. Run: ./lib/cuda/cuda_gnss_pw_fill_test [device]
#include "cudaGnssPwFill.hpp"

#include "gnssPwCode.hpp" // for W_CHIPS, WRing, fill_axis
#include "gpsPCode.hpp"   // for Tables, X1_CHIPS

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h> // for cudaMalloc, cudaMemcpy
#include <random>
#include <vector>

#define CK(x)                                                                                      \
    do {                                                                                           \
        const cudaError_t e_ = (x);                                                                \
        if (e_ != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__,     \
                         __LINE__);                                                                \
            return 2;                                                                              \
        }                                                                                          \
    } while (0)

int main(int argc, char** argv) {
    if (argc > 1)
        CK(cudaSetDevice(std::atoi(argv[1])));
    const gps_p::Tables t;
    const int L = (int)gps_p::X1_CHIPS;
    // Ten satellites, a record's 107 274 chips with 1024 either side, at code phases that put
    // one span across the table's end and one at the week's first chips.
    const int n_job = 10, n = 107274 + 2048;
    const int prns[n_job] = {1, 5, 7, 14, 15, 17, 20, 24, 30, 37};
    std::mt19937 rng(7);
    std::vector<gnss_cuda::PwFillJob> jobs((size_t)n_job);
    std::vector<int8_t> levels;
    std::vector<int8_t> want((size_t)n_job * (size_t)L, 99), ref((size_t)n);
    const float axis = 0.27f;
    for (int i = 0; i < n_job; ++i) {
        const int64_t epoch = i == 1 ? 0 : 1000 + 37 * i;
        const int first =
            i == 0 ? L - 50000 : (i == 1 ? L - 500 : (int)(rng() % (unsigned)(L - n)));
        // The span starts @c first chips into the epoch; job 1's starts before the week does.
        const int64_t k0 = epoch * gps_p::X1_CHIPS + first - (i == 1 ? L : 0);
        const int64_t j0 = (k0 >= 0 ? k0 : 0) / gnss::pw::W_CHIPS;
        // Job 3 lacks its last 200 dumps.
        const int n_lvl = n / gnss::pw::W_CHIPS + 2 - (i == 3 ? 200 : 0);
        gnss::pw::WRing ring(1 << 13);
        std::vector<int8_t> wi((size_t)n_lvl), wq((size_t)n_lvl);
        const float c = std::cos(2 * (float)M_PI * axis), s = std::sin(2 * (float)M_PI * axis);
        const int lvl_offset = (int)levels.size();
        for (int j = 0; j < n_lvl; ++j) {
            wi[(size_t)j] = (int8_t)(2 * (int)(rng() % 4) - 3);
            wq[(size_t)j] = (int8_t)(2 * (int)(rng() % 4) - 3);
            levels.push_back(gnss::pw::on_axis(wi[(size_t)j], wq[(size_t)j], c, s));
        }
        ring.push(j0, wi.data(), wq.data(), (size_t)n_lvl);
        jobs[(size_t)i] = {k0, j0, first, n, i * L, prns[i], lvl_offset, n_lvl};
        gnss::pw::fill_axis(t, prns[i], k0, n, ring, axis, ref.data());
        for (int x = 0; x < n; ++x)
            want[(size_t)i * (size_t)L + (size_t)((first + x) % L)] = ref[(size_t)x];
    }
    uint8_t *d_x1, *d_x2;
    int8_t *d_lvl, *d_code;
    gnss_cuda::PwFillJob* d_jobs;
    CK(cudaMalloc(&d_x1, t.x1.size()));
    CK(cudaMalloc(&d_x2, t.x2.size()));
    CK(cudaMalloc(&d_lvl, levels.size()));
    CK(cudaMalloc(&d_code, want.size()));
    CK(cudaMalloc(&d_jobs, jobs.size() * sizeof(gnss_cuda::PwFillJob)));
    CK(cudaMemcpy(d_x1, t.x1.data(), t.x1.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x2, t.x2.data(), t.x2.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_lvl, levels.data(), levels.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_jobs, jobs.data(), jobs.size() * sizeof(gnss_cuda::PwFillJob),
                  cudaMemcpyHostToDevice));
    CK(cudaMemset(d_code, 99, want.size()));
    CK(gnss_cuda::launch_pw_fill(d_x1, d_x2, d_lvl, d_jobs, n_job, n, L, d_code, nullptr));
    CK(cudaDeviceSynchronize());
    std::vector<int8_t> got(want.size());
    CK(cudaMemcpy(got.data(), d_code, got.size(), cudaMemcpyDeviceToHost));
    size_t bad = 0, zeros = 0, written = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        bad += got[i] != want[i];
        written += want[i] != 99;
        zeros += want[i] == 0;
    }
    std::printf("pw fill: %d satellites x %d chips, %zu written (%zu zero), %zu differ from the "
                "host\n",
                n_job, n, written, zeros, bad);
    const int reps = 200;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r)
        CK(gnss_cuda::launch_pw_fill(d_x1, d_x2, d_lvl, d_jobs, n_job, n, L, d_code, nullptr));
    CK(cudaDeviceSynchronize());
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("pw fill: %.3f ms per record of %d satellites\n", ms / reps, n_job);
    const bool ok = bad == 0 && written == (size_t)n_job * (size_t)n && zeros > 0;
    std::printf(ok ? "OK\n" : "FAILED\n");
    return ok ? 0 : 1;
}
