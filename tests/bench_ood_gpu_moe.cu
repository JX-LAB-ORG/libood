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

/* =========================================================================
 * SUITE 1: SIMT Divergence Spectrum — Naive Lockstep vs libood Warp-Refill
 * ========================================================================= */
__device__ __forceinline__ float work_step(float v, float c) {
    v = fmaf(v, 0.9997f, c);
    v = fmaf(v, v, 0.12345f);
    return v * 0.5f;
}

__global__ void kernel_div_lockstep(const int * __restrict__ iters,
                                    const float * __restrict__ in_x,
                                    float * __restrict__ out_y,
                                    unsigned long long N) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    int cnt = iters[idx];
    float v = in_x[idx];
    float c = 0.001f * (float)(idx & 63);
    for (int i = 0; i < cnt; i++) {
        v = work_step(v, c);
    }
    out_y[idx] = v;
}

__global__ void kernel_div_ood_refill(const int * __restrict__ iters,
                                      const float * __restrict__ in_x,
                                      float * __restrict__ out_y,
                                      unsigned long long * __restrict__ global_cursor,
                                      unsigned long long N) {
    bool active = false;
    unsigned long long cur_idx = 0;
    int rem = 0;
    float v = 0.0f, c = 0.0f;

    /* Initial fill */
    if (ood_cuda_warp_refill(true, global_cursor, N, &cur_idx)) {
        active = true;
        rem = iters[cur_idx];
        v = in_x[cur_idx];
        c = 0.001f * (float)(cur_idx & 63);
    }

    while (__any_sync(0xFFFFFFFFu, active)) {
        /* Execute 1 lockstep step across ALL active lanes (zero wasted slots!) */
        if (active) {
            v = work_step(v, c);
            rem--;
            if (rem <= 0) {
                out_y[cur_idx] = v;
                active = false;
            }
        }
        /* Immediately refill any finished lanes via single warp-aggregated atomic */
        unsigned long long next_idx = 0;
        if (ood_cuda_warp_refill(!active, global_cursor, N, &next_idx)) {
            active = true;
            cur_idx = next_idx;
            rem = iters[cur_idx];
            v = in_x[cur_idx];
            c = 0.001f * (float)(cur_idx & 63);
        }
    }
}

/* =========================================================================
 * SUITE 2: Skewed MoE SwiGLU FFN (256 experts, 4096 tok x K=4 = 16384, 80/20 skew)
 * Compare:
 *   A. Token-First (1 block per token-slot, scattered expert reads)
 *   B. Weight-First Static (1 block per expert -> severe SM straggler tail!)
 *   C. libood Persistent Tile-Stealing (ood_cuda_steal_tile + HotSplit -> balanced across all SMs!)
 * ========================================================================= */
#define MOE_E 256
#define MOE_T 4096
#define MOE_K 4
#define MOE_D 256
#define MOE_H 256
#define MOE_TILE_TOKS 16

struct MoETile {
    int expert;
    int off_start;
    int count;
};

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

/* Baseline A: Token-First (each block handles 1 token-expert assignment) */
__global__ void moe_token_first(const float * __restrict__ X,       /* [T, D] */
                                const int   * __restrict__ topk_e,  /* [T * K] */
                                const float * __restrict__ Wg,      /* [E, H, D] */
                                const float * __restrict__ Wu,      /* [E, H, D] */
                                const float * __restrict__ Wd,      /* [E, D, H] */
                                float       * __restrict__ Y_part)  /* [T * K, D] */
{
    int assign = blockIdx.x;
    int tok = assign / MOE_K;
    int e = topk_e[assign];
    int tid = threadIdx.x; /* 256 threads = H = D */

    __shared__ float s_x[MOE_D];
    __shared__ float s_h[MOE_H];

    s_x[tid] = X[(size_t)tok * MOE_D + tid];
    __syncthreads();

    const float *wg_row = Wg + ((size_t)e * MOE_H + tid) * MOE_D;
    const float *wu_row = Wu + ((size_t)e * MOE_H + tid) * MOE_D;
    float g = 0.0f, u = 0.0f;
    for (int d = 0; d < MOE_D; d++) {
        float xv = s_x[d];
        g = fmaf(wg_row[d], xv, g);
        u = fmaf(wu_row[d], xv, u);
    }
    s_h[tid] = silu_f(g) * u;
    __syncthreads();

    const float *wd_row = Wd + ((size_t)e * MOE_D + tid) * MOE_H;
    float acc = 0.0f;
    for (int h = 0; h < MOE_H; h++) {
        acc = fmaf(wd_row[h], s_h[h], acc);
    }
    Y_part[(size_t)assign * MOE_D + tid] = acc;
}

/* Shared helper: process a slice of tokens [off_start, off_start + count) for ONE expert e
 * Reads Wg, Wu, Wd ONCE per 32-token tile -> up to 32x DRAM bandwidth reduction! */
__device__ void moe_process_expert_tile(int e, int off_start, int count,
                                        const int   * __restrict__ sorted_assigns,
                                        const float * __restrict__ X,
                                        const float * __restrict__ Wg,
                                        const float * __restrict__ Wu,
                                        const float * __restrict__ Wd,
                                        float       * __restrict__ Y_part) {
    int tid = threadIdx.x; /* 256 threads */
    __shared__ float s_x[MOE_TILE_TOKS][MOE_D];
    __shared__ float s_h[MOE_TILE_TOKS][MOE_H];

    /* Process in chunks of up to MOE_TILE_TOKS (32) */
    for (int base = 0; base < count; base += MOE_TILE_TOKS) {
        int n = count - base;
        if (n > MOE_TILE_TOKS) n = MOE_TILE_TOKS;

        /* 1. Load n input tokens into shared memory */
        for (int t = 0; t < n; t++) {
            int assign = sorted_assigns[off_start + base + t];
            int tok = assign / MOE_K;
            s_x[t][tid] = X[(size_t)tok * MOE_D + tid];
        }
        __syncthreads();

        /* 2. Single-pass Wg/Wu read across all n tokens (register-blocked in g[], u[]) */
        const float *wg_row = Wg + ((size_t)e * MOE_H + tid) * MOE_D;
        const float *wu_row = Wu + ((size_t)e * MOE_H + tid) * MOE_D;
        float g[MOE_TILE_TOKS], u[MOE_TILE_TOKS];
        #pragma unroll
        for (int t = 0; t < MOE_TILE_TOKS; t++) { g[t] = 0.0f; u[t] = 0.0f; }

        for (int d = 0; d < MOE_D; d++) {
            float wgv = wg_row[d];
            float wuv = wu_row[d];
            for (int t = 0; t < n; t++) {
                float xv = s_x[t][d];
                g[t] = fmaf(wgv, xv, g[t]);
                u[t] = fmaf(wuv, xv, u[t]);
            }
        }
        for (int t = 0; t < n; t++) {
            s_h[t][tid] = silu_f(g[t]) * u[t];
        }
        __syncthreads();

        /* 3. Single-pass Wd read across all n tokens */
        const float *wd_row = Wd + ((size_t)e * MOE_D + tid) * MOE_H;
        float acc[MOE_TILE_TOKS];
        #pragma unroll
        for (int t = 0; t < MOE_TILE_TOKS; t++) acc[t] = 0.0f;

        for (int h = 0; h < MOE_H; h++) {
            float wdv = wd_row[h];
            for (int t = 0; t < n; t++) {
                acc[t] = fmaf(wdv, s_h[t][h], acc[t]);
            }
        }
        for (int t = 0; t < n; t++) {
            int assign = sorted_assigns[off_start + base + t];
            Y_part[(size_t)assign * MOE_D + tid] = acc[t];
        }
        __syncthreads();
    }
}

/* Baseline B: Weight-First Static (1 block = 1 expert -> hot experts create massive SM tail) */
__global__ void moe_static_expert(const int   * __restrict__ expert_offsets,
                                  const int   * __restrict__ sorted_assigns,
                                  const float * __restrict__ X,
                                  const float * __restrict__ Wg,
                                  const float * __restrict__ Wu,
                                  const float * __restrict__ Wd,
                                  float       * __restrict__ Y_part) {
    int e = blockIdx.x;
    int off = expert_offsets[e];
    int cnt = expert_offsets[e + 1] - off;
    if (cnt <= 0) return;
    moe_process_expert_tile(e, off, cnt, sorted_assigns, X, Wg, Wu, Wd, Y_part);
}

/* libood Persistent SM Tile-Stealing (HotSplit + ood_cuda_steal_tile) */
__global__ void moe_ood_persistent(const MoETile * __restrict__ tiles,
                                   int total_tiles,
                                   int * __restrict__ global_cursor,
                                   const int   * __restrict__ sorted_assigns,
                                   const float * __restrict__ X,
                                   const float * __restrict__ Wg,
                                   const float * __restrict__ Wu,
                                   const float * __restrict__ Wd,
                                   float       * __restrict__ Y_part,
                                   unsigned int * __restrict__ sm_counts) {
    __shared__ int s_tile_id;
    while (true) {
        int tid = ood_cuda_steal_tile(global_cursor, total_tiles, &s_tile_id);
        if (tid < 0) break;
        if (threadIdx.x == 0 && sm_counts) {
            atomicAdd(&sm_counts[ood_cuda_smid()], 1u);
        }
        MoETile mt = tiles[tid];
        moe_process_expert_tile(mt.expert, mt.off_start, mt.count, sorted_assigns, X, Wg, Wu, Wd, Y_part);
    }
}

static float run_event_ms(cudaEvent_t s, cudaEvent_t e) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    return ms;
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== libood GPU (CUDA Tier-2) Real-Silicon Benchmark ===\n");
    printf("GPU: %s | SMs: %d | Compute: %d.%d | Mem: %.1f GB \n\n",
           prop.name, prop.multiProcessorCount, prop.major, prop.minor,
           prop.totalGlobalMem / 1e9);

    cudaEvent_t ev_s, ev_e;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));

    /* =====================================================================
     * SUITE 1: SIMT Divergence Spectrum (4M items)
     * ===================================================================== */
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

    printf("--- Suite 1: SIMT Divergence Spectrum (4M items, heavy=128 steps, light=2 steps) ---\n");
    const int div_pcts[4] = {0, 50, 85, 98};
    const char *div_names[4] = {"0% Uniform", "50% Moderate", "85% Heavy", "98% Extreme"};

    int persist_blocks = prop.multiProcessorCount * 6;
    for (int d = 0; d < 4; d++) {
        uint64_t rng = 0x9e3779b97f4a7c15ULL + d * 1337ULL;
        for (unsigned long long i = 0; i < N; i++) {
            rng = rng * 6364136223846793005ULL + 1;
            int r = (int)((rng >> 32) % 100);
            if (div_pcts[d] == 0) h_iters[i] = 32;
            else h_iters[i] = (r >= div_pcts[d]) ? 128 : 2;
        }
        CUDA_CHECK(cudaMemcpy(d_iters, h_iters.data(), N * sizeof(int), cudaMemcpyHostToDevice));

        int blk = 256, grd = (int)((N + blk - 1) / blk);
        /* Warmup + measure Lockstep */
        kernel_div_lockstep<<<grd, blk>>>(d_iters, d_in, d_out, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        float best_lock = 1e9f;
        for (int it = 0; it < 5; it++) {
            CUDA_CHECK(cudaEventRecord(ev_s));
            kernel_div_lockstep<<<grd, blk>>>(d_iters, d_in, d_out, N);
            CUDA_CHECK(cudaEventRecord(ev_e));
            CUDA_CHECK(cudaEventSynchronize(ev_e));
            best_lock = std::min(best_lock, run_event_ms(ev_s, ev_e));
        }
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));

        /* Warmup + measure libood Warp-Refill */
        CUDA_CHECK(cudaMemset(d_cursor, 0, sizeof(unsigned long long)));
        kernel_div_ood_refill<<<persist_blocks, 256>>>(d_iters, d_in, d_out, d_cursor, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        float best_ood = 1e9f;
        for (int it = 0; it < 5; it++) {
            CUDA_CHECK(cudaMemset(d_cursor, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaEventRecord(ev_s));
            kernel_div_ood_refill<<<persist_blocks, 256>>>(d_iters, d_in, d_out, d_cursor, N);
            CUDA_CHECK(cudaEventRecord(ev_e));
            CUDA_CHECK(cudaEventSynchronize(ev_e));
            best_ood = std::min(best_ood, run_event_ms(ev_s, ev_e));
        }
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));

        float md = 0.0f;
        for (unsigned long long i = 0; i < N; i++) md = std::max(md, fabsf(h_ref[i] - h_out[i]));
        printf("  %-14s | Lockstep: %6.2f ms | libood Warp-Refill: %6.2f ms | Speedup: %5.2fx | diff=%.1e\n",
               div_names[d], best_lock, best_ood, best_lock / best_ood, md);
    }

    /* =====================================================================
     * SUITE 2: Skewed MoE SwiGLU FFN (256 Experts, 4096 tok x K=4, 80/20 Skew)
     * ===================================================================== */
    printf("\n--- Suite 2: Skewed MoE SwiGLU FFN (256 experts, 4096x4=16384 assigns, 80/20 skew, 3.22 GFLOP) ---\n");
    const size_t W_elems = (size_t)MOE_E * MOE_H * MOE_D;
    std::vector<float> h_X(MOE_T * MOE_D), h_Wg(W_elems), h_Wu(W_elems), h_Wd(W_elems);
    std::vector<int> h_topk(MOE_T * MOE_K);
    uint64_t rng = 0x123456789abcdefULL;
    for (size_t i = 0; i < h_X.size(); i++) h_X[i] = ((float)((int)(i % 31) - 15)) * 0.03f;
    for (size_t i = 0; i < W_elems; i++) {
        h_Wg[i] = ((float)((int)(i % 29) - 14)) * 0.01f;
        h_Wu[i] = ((float)((int)((i * 7) % 29) - 14)) * 0.01f;
        h_Wd[i] = ((float)((int)((i * 13) % 29) - 14)) * 0.01f;
    }

    /* 80/20 power-law skew: 80% of assignments hit top 8 hot experts (3.1% of experts!) */
    std::vector<std::vector<int>> buckets(MOE_E);
    for (int i = 0; i < MOE_T * MOE_K; i++) {
        rng = rng * 6364136223846793005ULL + 1;
        int r = (int)((rng >> 32) % 100);
        int e = (r < 80) ? (int)((rng >> 16) % 8) : (8 + (int)((rng >> 16) % (MOE_E - 8)));
        h_topk[i] = e;
        buckets[e].push_back(i);
    }
    std::vector<int> h_offsets(MOE_E + 1, 0), h_sorted;
    std::vector<MoETile> h_tiles;
    for (int e = 0; e < MOE_E; e++) {
        h_offsets[e] = (int)h_sorted.size();
        for (int a : buckets[e]) h_sorted.push_back(a);
        int cnt = (int)buckets[e].size();
        for (int off = 0; off < cnt; off += MOE_TILE_TOKS) {
            int n = std::min(MOE_TILE_TOKS, cnt - off);
            h_tiles.push_back({e, h_offsets[e] + off, n});
        }
    }
    h_offsets[MOE_E] = (int)h_sorted.size();
    /* Sort tiles largest-first (LPT) so big tiles get stolen first */
    std::sort(h_tiles.begin(), h_tiles.end(), [](const MoETile &a, const MoETile &b) { return a.count > b.count; });

    float *d_X, *d_Wg, *d_Wu, *d_Wd, *d_Y;
    int *d_topk, *d_offsets, *d_sorted, *d_tile_cursor;
    MoETile *d_tiles;
    unsigned int *d_sm_counts;
    CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Wg, W_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Wu, W_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Wd, W_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y, (size_t)MOE_T * MOE_K * MOE_D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk, h_topk.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_offsets, h_offsets.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sorted, h_sorted.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tiles, h_tiles.size() * sizeof(MoETile)));
    CUDA_CHECK(cudaMalloc(&d_tile_cursor, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sm_counts, 128 * sizeof(unsigned int)));

    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wg, h_Wg.data(), W_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wu, h_Wu.data(), W_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wd, h_Wd.data(), W_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offsets, h_offsets.data(), h_offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sorted, h_sorted.data(), h_sorted.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(MoETile), cudaMemcpyHostToDevice));

    std::vector<float> h_Y_ref(MOE_T * MOE_K * MOE_D), h_Y_chk(MOE_T * MOE_K * MOE_D);
    double gflops = 3.0 * 2.0 * (double)(MOE_T * MOE_K) * MOE_D * MOE_H / 1e9;

    /* A. Token-First */
    moe_token_first<<<MOE_T * MOE_K, 256>>>(d_X, d_topk, d_Wg, d_Wu, d_Wd, d_Y);
    CUDA_CHECK(cudaDeviceSynchronize());
    float best_tf = 1e9f;
    for (int it = 0; it < 5; it++) {
        CUDA_CHECK(cudaEventRecord(ev_s));
        moe_token_first<<<MOE_T * MOE_K, 256>>>(d_X, d_topk, d_Wg, d_Wu, d_Wd, d_Y);
        CUDA_CHECK(cudaEventRecord(ev_e));
        CUDA_CHECK(cudaEventSynchronize(ev_e));
        best_tf = std::min(best_tf, run_event_ms(ev_s, ev_e));
    }
    CUDA_CHECK(cudaMemcpy(h_Y_ref.data(), d_Y, h_Y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    printf("  [A. Token-First Naive]        %6.2f ms | %7.1f GFLOPS |  1.00x (ref)\n", best_tf, gflops / (best_tf / 1e3));

    /* B. Weight-First Static (1 block = 1 expert) */
    moe_static_expert<<<MOE_E, 256>>>(d_offsets, d_sorted, d_X, d_Wg, d_Wu, d_Wd, d_Y);
    CUDA_CHECK(cudaDeviceSynchronize());
    float best_st = 1e9f;
    for (int it = 0; it < 5; it++) {
        CUDA_CHECK(cudaEventRecord(ev_s));
        moe_static_expert<<<MOE_E, 256>>>(d_offsets, d_sorted, d_X, d_Wg, d_Wu, d_Wd, d_Y);
        CUDA_CHECK(cudaEventRecord(ev_e));
        CUDA_CHECK(cudaEventSynchronize(ev_e));
        best_st = std::min(best_st, run_event_ms(ev_s, ev_e));
    }
    CUDA_CHECK(cudaMemcpy(h_Y_chk.data(), d_Y, h_Y_chk.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float md_st = 0.0f;
    for (size_t i = 0; i < h_Y_ref.size(); i++) md_st = std::max(md_st, fabsf(h_Y_ref[i] - h_Y_chk[i]));
    printf("  [B. Weight-First Static]      %6.2f ms | %7.1f GFLOPS | %5.2fx | diff=%.1e\n",
           best_st, gflops / (best_st / 1e3), best_tf / best_st, md_st);

    /* C. libood Persistent Tile-Stealing */
    int moe_blocks = prop.multiProcessorCount * 2;
    CUDA_CHECK(cudaMemset(d_tile_cursor, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_sm_counts, 0, 128 * sizeof(unsigned int)));
    moe_ood_persistent<<<moe_blocks, 256>>>(d_tiles, (int)h_tiles.size(), d_tile_cursor, d_sorted, d_X, d_Wg, d_Wu, d_Wd, d_Y, d_sm_counts);
    CUDA_CHECK(cudaDeviceSynchronize());
    float best_ood = 1e9f;
    for (int it = 0; it < 5; it++) {
        CUDA_CHECK(cudaMemset(d_tile_cursor, 0, sizeof(int)));
        CUDA_CHECK(cudaEventRecord(ev_s));
        moe_ood_persistent<<<moe_blocks, 256>>>(d_tiles, (int)h_tiles.size(), d_tile_cursor, d_sorted, d_X, d_Wg, d_Wu, d_Wd, d_Y, nullptr);
        CUDA_CHECK(cudaEventRecord(ev_e));
        CUDA_CHECK(cudaEventSynchronize(ev_e));
        best_ood = std::min(best_ood, run_event_ms(ev_s, ev_e));
    }
    CUDA_CHECK(cudaMemcpy(h_Y_chk.data(), d_Y, h_Y_chk.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float md_ood = 0.0f;
    for (size_t i = 0; i < h_Y_ref.size(); i++) md_ood = std::max(md_ood, fabsf(h_Y_ref[i] - h_Y_chk[i]));
    printf("  [C. libood Persistent Steal]  %6.2f ms | %7.1f GFLOPS | %5.2fx (%.2fx vs Static) | diff=%.1e\n",
           best_ood, gflops / (best_ood / 1e3), best_tf / best_ood, best_st / best_ood, md_ood);

    unsigned int h_sm[128] = {0};
    CUDA_CHECK(cudaMemcpy(h_sm, d_sm_counts, 128 * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    unsigned int sm_min = 999999, sm_max = 0;
    for (int s = 0; s < prop.multiProcessorCount; s++) {
        if (h_sm[s] < sm_min) sm_min = h_sm[s];
        if (h_sm[s] > sm_max) sm_max = h_sm[s];
    }
    printf("  SM Tile Balance (%d tiles across %d SMs via %%smid): min=%u, max=%u tiles/SM\n",
           (int)h_tiles.size(), prop.multiProcessorCount, sm_min, sm_max);

    return 0;
}
