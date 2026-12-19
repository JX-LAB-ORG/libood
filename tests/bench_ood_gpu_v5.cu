#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include "ood_gpu_cuda.cuh"

#define CUDA_CHECK(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        exit(1); \
    } \
} while (0)

template <int UNROLL_OPS>
__device__ __forceinline__ float work_step(float v, float c) {
    #pragma unroll
    for (int k = 0; k < UNROLL_OPS; k++) {
        v = fmaf(v, 0.9997f, c);
        v = fmaf(v, v, 0.12345f) * 0.5f;
    }
    return v;
}

template <int UNROLL_OPS>
__global__ void kernel_lockstep(const int * __restrict__ iters,
                                const float * __restrict__ in_x,
                                float * __restrict__ out_y,
                                unsigned long long N) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    int cnt = iters[idx];
    float v = in_x[idx];
    float c = 0.001f * (float)(idx & 63);
    for (int i = 0; i < cnt; i++) {
        v = work_step<UNROLL_OPS>(v, c);
    }
    out_y[idx] = v;
}

template <int UNROLL_OPS>
__global__ void kernel_v4_global_atomic(const int * __restrict__ iters,
                                        const float * __restrict__ in_x,
                                        float * __restrict__ out_y,
                                        unsigned long long * __restrict__ global_cursor,
                                        unsigned long long N) {
    bool active = false;
    unsigned long long cur_idx = 0;
    int rem = 0;
    float v = 0.0f, c = 0.0f;

    if (ood_cuda_warp_refill(true, global_cursor, N, &cur_idx)) {
        active = true; rem = iters[cur_idx]; v = in_x[cur_idx]; c = 0.001f * (float)(cur_idx & 63);
    }
    while (__any_sync(0xFFFFFFFFu, active)) {
        if (active) {
            v = work_step<UNROLL_OPS>(v, c);
            if (--rem <= 0) { out_y[cur_idx] = v; active = false; }
        }
        unsigned long long next_idx = 0;
        if (ood_cuda_warp_refill(!active, global_cursor, N, &next_idx)) {
            active = true; cur_idx = next_idx; rem = iters[cur_idx]; v = in_x[cur_idx]; c = 0.001f * (float)(cur_idx & 63);
        }
    }
}

template <int UNROLL_OPS>
__global__ void kernel_v5_zero_atomic(const int * __restrict__ iters,
                                      const float * __restrict__ in_x,
                                      float * __restrict__ out_y,
                                      unsigned long long * __restrict__ global_cursor,
                                      unsigned long long N) {
    ood_cuda_warp_chunk_t wc;
    ood_cuda_warp_chunk_init(&wc);

    bool active = false;
    unsigned long long cur_idx = 0;
    int rem = 0;
    float v = 0.0f, c = 0.0f;

    if (ood_cuda_warp_refill_v5<2048ULL>(true, &wc, global_cursor, N, &cur_idx)) {
        active = true; rem = iters[cur_idx]; v = in_x[cur_idx]; c = 0.001f * (float)(cur_idx & 63);
    }

    while (__any_sync(0xFFFFFFFFu, active)) {
        if (active) {
            v = work_step<UNROLL_OPS>(v, c);
            if (--rem <= 0) {
                out_y[cur_idx] = v;
                active = false;
            }
        }
        /* Zero-atomic register refill! Only checks when at least 1 lane finished */
        unsigned long long next_idx = 0;
        if (ood_cuda_warp_refill_v5<2048ULL>(!active, &wc, global_cursor, N, &next_idx)) {
            active = true;
            cur_idx = next_idx;
            rem = iters[cur_idx];
            v = in_x[cur_idx];
            c = 0.001f * (float)(cur_idx & 63);
        }
    }
}

static float ev_ms(cudaEvent_t s, cudaEvent_t e) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    return ms;
}

template <int UNROLL_OPS>
static void run_suite(const char *label, int persist_blocks, unsigned long long N,
                      int *d_iters, float *d_in, float *d_out, unsigned long long *d_cursor,
                      std::vector<int> &h_iters, std::vector<float> &h_ref, std::vector<float> &h_out,
                      cudaEvent_t ev_s, cudaEvent_t ev_e) {
    printf("--- %s (N=%llu, %d FMAs/step, heavy=128, light=2) ---\n", label, N, UNROLL_OPS * 3);
    const int div_pcts[4] = {0, 50, 85, 98};
    const char *div_names[4] = {"0% Uniform", "50% Moderate", "85% Heavy", "98% Extreme"};

    for (int d = 0; d < 4; d++) {
        uint64_t rng = 0x9e3779b97f4a7c15ULL + d * 1337ULL;
        for (unsigned long long i = 0; i < N; i++) {
            rng = rng * 6364136223846793005ULL + 1;
            int r = (int)((rng >> 32) % 100);
            h_iters[i] = (div_pcts[d] == 0) ? 32 : ((r >= div_pcts[d]) ? 128 : 2);
        }
        CUDA_CHECK(cudaMemcpy(d_iters, h_iters.data(), N * sizeof(int), cudaMemcpyHostToDevice));

        int blk = 256, grd = (int)((N + blk - 1) / blk);
        kernel_lockstep<UNROLL_OPS><<<grd, blk>>>(d_iters, d_in, d_out, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        float t_lock = 1e9f;
        for (int it = 0; it < 5; it++) {
            CUDA_CHECK(cudaEventRecord(ev_s));
            kernel_lockstep<UNROLL_OPS><<<grd, blk>>>(d_iters, d_in, d_out, N);
            CUDA_CHECK(cudaEventRecord(ev_e)); CUDA_CHECK(cudaEventSynchronize(ev_e));
            t_lock = std::min(t_lock, ev_ms(ev_s, ev_e));
        }
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));

        /* v0.4 Global Atomic */
        CUDA_CHECK(cudaMemset(d_cursor, 0, sizeof(unsigned long long)));
        kernel_v4_global_atomic<UNROLL_OPS><<<persist_blocks, 256>>>(d_iters, d_in, d_out, d_cursor, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        float t_v4 = 1e9f;
        for (int it = 0; it < 5; it++) {
            CUDA_CHECK(cudaMemset(d_cursor, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaEventRecord(ev_s));
            kernel_v4_global_atomic<UNROLL_OPS><<<persist_blocks, 256>>>(d_iters, d_in, d_out, d_cursor, N);
            CUDA_CHECK(cudaEventRecord(ev_e)); CUDA_CHECK(cudaEventSynchronize(ev_e));
            t_v4 = std::min(t_v4, ev_ms(ev_s, ev_e));
        }

        /* v0.5 Zero-Atomic Register Chunk */
        CUDA_CHECK(cudaMemset(d_cursor, 0, sizeof(unsigned long long)));
        kernel_v5_zero_atomic<UNROLL_OPS><<<persist_blocks, 256>>>(d_iters, d_in, d_out, d_cursor, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        float t_v5 = 1e9f;
        for (int it = 0; it < 5; it++) {
            CUDA_CHECK(cudaMemset(d_cursor, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaEventRecord(ev_s));
            kernel_v5_zero_atomic<UNROLL_OPS><<<persist_blocks, 256>>>(d_iters, d_in, d_out, d_cursor, N);
            CUDA_CHECK(cudaEventRecord(ev_e)); CUDA_CHECK(cudaEventSynchronize(ev_e));
            t_v5 = std::min(t_v5, ev_ms(ev_s, ev_e));
        }
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
        float md = 0.0f;
        for (unsigned long long i = 0; i < N; i++) md = std::max(md, fabsf(h_ref[i] - h_out[i]));

        printf("  %-13s | Lockstep: %6.2f ms | v0.4 Global: %6.2f ms | v0.5 Zero-Atomic: %6.2f ms | vs Lock: %5.2fx | vs v0.4: %5.2fx | diff=%.1e\n",
               div_names[d], t_lock, t_v4, t_v5, t_lock / t_v5, t_v4 / t_v5, md);
    }
    printf("\n");
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== libood v0.5 GPU Zero-Atomic Warp-Refill Benchmark ===\n");
    printf("GPU: %s | SMs: %d | Compute: %d.%d\n\n", prop.name, prop.multiProcessorCount, prop.major, prop.minor);

    const unsigned long long N = 4000000ULL;
    std::vector<int> h_iters(N);
    std::vector<float> h_in(N), h_ref(N), h_out(N);
    for (unsigned long long i = 0; i < N; i++) h_in[i] = 0.01f * (float)(i % 101);

    int *d_iters; float *d_in, *d_out; unsigned long long *d_cursor;
    CUDA_CHECK(cudaMalloc(&d_iters, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cursor, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t ev_s, ev_e;
    CUDA_CHECK(cudaEventCreate(&ev_s)); CUDA_CHECK(cudaEventCreate(&ev_e));
    int persist_blocks = prop.multiProcessorCount * 4;

    run_suite<1>("Suite A: Ultra-Light Step", persist_blocks, N, d_iters, d_in, d_out, d_cursor, h_iters, h_ref, h_out, ev_s, ev_e);
    run_suite<12>("Suite B: Realistic Step (Ray/KV-like)", persist_blocks, N, d_iters, d_in, d_out, d_cursor, h_iters, h_ref, h_out, ev_s, ev_e);
    return 0;
}
