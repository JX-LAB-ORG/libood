#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <thread>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mma.h>

using namespace nvcuda;

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s); exit(1); } } while(0)

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

/* ============================================================================
 * PART 1: Register-Prefetched Double-Buffered 128x128 Causal-Fused Dual-INT8 WMMA
 *   Overlaps GMEM loads for k0+BK in registers while Tensor Cores run k0!
 * ============================================================================ */
#define BM 128
#define BN 128
#define BK 32

__global__ void __launch_bounds__(256) ood_gpu_dual_i8_db_128x128(
    int M, int N, int K,
    const int8_t *__restrict__ A_hi, const int8_t *__restrict__ A_lo,
    const int8_t *__restrict__ B_hi, const int8_t *__restrict__ B_lo,
    float s_hh, float s_hl,
    float *__restrict__ C
) {
    int bx = blockIdx.x, by = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5, lane_id = tid & 31;
    int wy = warp_id >> 1, wx = warp_id & 1;

    __shared__ union {
        struct {
            int8_t As_hi[2][BM][BK + 16];
            int8_t As_lo[2][BM][BK + 16];
            int8_t Bs_hi[2][BK][BN + 16];
            int8_t Bs_lo[2][BK][BN + 16];
        } tile;
        struct {
            int hh[8][256];
            int hl[8][256];
        } epi;
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc_hh[2][4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc_hl[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            wmma::fill_fragment(acc_hh[i][j], 0);
            wmma::fill_fragment(acc_hl[i][j], 0);
        }

    int row_base = by * BM, col_base = bx * BN;
    int ar = tid >> 1, ac = (tid & 1) << 4;
    int br = tid >> 3, bc = (tid & 7) << 4;

    /* Prologue: load stage 0 */
    *reinterpret_cast<int4 *>(&smem.tile.As_hi[0][ar][ac]) = *reinterpret_cast<const int4 *>(&A_hi[(size_t)(row_base + ar) * K + ac]);
    *reinterpret_cast<int4 *>(&smem.tile.As_lo[0][ar][ac]) = *reinterpret_cast<const int4 *>(&A_lo[(size_t)(row_base + ar) * K + ac]);
    *reinterpret_cast<int4 *>(&smem.tile.Bs_hi[0][br][bc]) = *reinterpret_cast<const int4 *>(&B_hi[(size_t)br * N + (col_base + bc)]);
    *reinterpret_cast<int4 *>(&smem.tile.Bs_lo[0][br][bc]) = *reinterpret_cast<const int4 *>(&B_lo[(size_t)br * N + (col_base + bc)]);
    __syncthreads();

    int stage = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        int next_k = k0 + BK;
        int next_stage = stage ^ 1;
        int4 r_ah, r_al, r_bh, r_bl;
        if (next_k < K) {
            r_ah = *reinterpret_cast<const int4 *>(&A_hi[(size_t)(row_base + ar) * K + (next_k + ac)]);
            r_al = *reinterpret_cast<const int4 *>(&A_lo[(size_t)(row_base + ar) * K + (next_k + ac)]);
            r_bh = *reinterpret_cast<const int4 *>(&B_hi[(size_t)(next_k + br) * N + (col_base + bc)]);
            r_bl = *reinterpret_cast<const int4 *>(&B_lo[(size_t)(next_k + br) * N + (col_base + bc)]);
        }

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa_hi[2], fa_lo[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> fb_hi[4], fb_lo[4];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                wmma::load_matrix_sync(fa_hi[i], &smem.tile.As_hi[stage][wy * 32 + i * 16][kk], BK + 16);
                wmma::load_matrix_sync(fa_lo[i], &smem.tile.As_lo[stage][wy * 32 + i * 16][kk], BK + 16);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                wmma::load_matrix_sync(fb_hi[j], &smem.tile.Bs_hi[stage][kk][wx * 64 + j * 16], BN + 16);
                wmma::load_matrix_sync(fb_lo[j], &smem.tile.Bs_lo[stage][kk][wx * 64 + j * 16], BN + 16);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    wmma::mma_sync(acc_hh[i][j], fa_hi[i], fb_hi[j], acc_hh[i][j]);
                    wmma::mma_sync(acc_hl[i][j], fa_hi[i], fb_lo[j], acc_hl[i][j]);
                    wmma::mma_sync(acc_hl[i][j], fa_lo[i], fb_hi[j], acc_hl[i][j]);
                }
        }

        if (next_k < K) {
            *reinterpret_cast<int4 *>(&smem.tile.As_hi[next_stage][ar][ac]) = r_ah;
            *reinterpret_cast<int4 *>(&smem.tile.As_lo[next_stage][ar][ac]) = r_al;
            *reinterpret_cast<int4 *>(&smem.tile.Bs_hi[next_stage][br][bc]) = r_bh;
            *reinterpret_cast<int4 *>(&smem.tile.Bs_lo[next_stage][br][bc]) = r_bl;
        }
        __syncthreads();
        stage = next_stage;
    }

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            wmma::store_matrix_sync(smem.epi.hh[warp_id], acc_hh[i][j], 16, wmma::mem_row_major);
            wmma::store_matrix_sync(smem.epi.hl[warp_id], acc_hl[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            int gr0 = row_base + wy * 32 + i * 16, gc0 = col_base + wx * 64 + j * 16;
            for (int e = lane_id; e < 256; e += 32) {
                int r = e >> 4, c = e & 15;
                C[(size_t)(gr0 + r) * N + (gc0 + c)] =
                    (float)smem.epi.hh[warp_id][e] * s_hh + (float)smem.epi.hl[warp_id][e] * s_hl;
            }
            __syncwarp();
        }
}

__global__ void __launch_bounds__(256) ood_gpu_pure_i8_db_128x128(
    int M, int N, int K,
    const int8_t *__restrict__ A, const int8_t *__restrict__ B,
    float scale, float *__restrict__ C
) {
    int bx = blockIdx.x, by = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5, lane_id = tid & 31;
    int wy = warp_id >> 1, wx = warp_id & 1;

    __shared__ union {
        struct {
            int8_t As[2][BM][BK + 16];
            int8_t Bs[2][BK][BN + 16];
        } tile;
        int epi[8][256];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) wmma::fill_fragment(acc[i][j], 0);

    int row_base = by * BM, col_base = bx * BN;
    int ar = tid >> 1, ac = (tid & 1) << 4;
    int br = tid >> 3, bc = (tid & 7) << 4;

    *reinterpret_cast<int4 *>(&smem.tile.As[0][ar][ac]) = *reinterpret_cast<const int4 *>(&A[(size_t)(row_base + ar) * K + ac]);
    *reinterpret_cast<int4 *>(&smem.tile.Bs[0][br][bc]) = *reinterpret_cast<const int4 *>(&B[(size_t)br * N + (col_base + bc)]);
    __syncthreads();

    int stage = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        int next_k = k0 + BK, next_stage = stage ^ 1;
        int4 ra, rb;
        if (next_k < K) {
            ra = *reinterpret_cast<const int4 *>(&A[(size_t)(row_base + ar) * K + (next_k + ac)]);
            rb = *reinterpret_cast<const int4 *>(&B[(size_t)(next_k + br) * N + (col_base + bc)]);
        }
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> fb[4];
            #pragma unroll
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(fa[i], &smem.tile.As[stage][wy * 32 + i * 16][kk], BK + 16);
            #pragma unroll
            for (int j = 0; j < 4; j++) wmma::load_matrix_sync(fb[j], &smem.tile.Bs[stage][kk][wx * 64 + j * 16], BN + 16);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        if (next_k < K) {
            *reinterpret_cast<int4 *>(&smem.tile.As[next_stage][ar][ac]) = ra;
            *reinterpret_cast<int4 *>(&smem.tile.Bs[next_stage][br][bc]) = rb;
        }
        __syncthreads();
        stage = next_stage;
    }

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            wmma::store_matrix_sync(smem.epi[warp_id], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            int gr0 = row_base + wy * 32 + i * 16, gc0 = col_base + wx * 64 + j * 16;
            for (int e = lane_id; e < 256; e += 32) {
                int r = e >> 4, c = e & 15;
                C[(size_t)(gr0 + r) * N + (gc0 + c)] = (float)smem.epi[warp_id][e] * scale;
            }
            __syncwarp();
        }
}

/* ============================================================================
 * PART 2: Heterogeneous CPU + GPU Causal Split on Mixed Workload
 *   - 200 tiny 16x16x16 matrices + 32 heavy 512x512x512 matrices
 *   - GPU-only (cuBLAS 232 launches) vs Heterogeneous:
 *     GPU runs persistent WMMA on the 32 heavy matrices WHILE CPU runs
 *     zero-pack tiny GEMM on the 200 tiny matrices concurrently!
 * ============================================================================ */
struct RaggedWMMA {
    const int8_t *A_hi, *A_lo, *B_hi, *B_lo;
    float *C;
    int M, N, K;
    int tile_m, tile_n;
};

__global__ void ood_gpu_ragged_wmma_persistent(
    const RaggedWMMA *__restrict__ tasks, int num_tasks, int *__restrict__ global_cursor,
    float s_hh, float s_hl, int dual
) {
    int warp_in_blk = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ int s_epi_hh[4][256], s_epi_hl[4][256];
    while (true) {
        int idx;
        if (lane == 0) idx = atomicAdd(global_cursor, 1);
        idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (idx >= num_tasks) break;
        RaggedWMMA t = tasks[idx];
        wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc_hh[4], acc_hl[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) { wmma::fill_fragment(acc_hh[j], 0); if (dual) wmma::fill_fragment(acc_hl[j], 0); }
        for (int k0 = 0; k0 < t.K; k0 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa_hi, fa_lo;
            wmma::load_matrix_sync(fa_hi, t.A_hi + (size_t)t.tile_m * t.K + k0, t.K);
            if (dual) wmma::load_matrix_sync(fa_lo, t.A_lo + (size_t)t.tile_m * t.K + k0, t.K);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> fb_hi, fb_lo;
                wmma::load_matrix_sync(fb_hi, t.B_hi + (size_t)k0 * t.N + (t.tile_n + j * 16), t.N);
                wmma::mma_sync(acc_hh[j], fa_hi, fb_hi, acc_hh[j]);
                if (dual) {
                    wmma::load_matrix_sync(fb_lo, t.B_lo + (size_t)k0 * t.N + (t.tile_n + j * 16), t.N);
                    wmma::mma_sync(acc_hl[j], fa_hi, fb_lo, acc_hl[j]);
                    wmma::mma_sync(acc_hl[j], fa_lo, fb_hi, acc_hl[j]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            wmma::store_matrix_sync(s_epi_hh[warp_in_blk], acc_hh[j], 16, wmma::mem_row_major);
            if (dual) wmma::store_matrix_sync(s_epi_hl[warp_in_blk], acc_hl[j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                int r = e >> 4, c = e & 15;
                float val = (float)s_epi_hh[warp_in_blk][e] * s_hh;
                if (dual) val += (float)s_epi_hl[warp_in_blk][e] * s_hl;
                t.C[(size_t)(t.tile_m + r) * t.N + (t.tile_n + j * 16 + c)] = val;
            }
            __syncwarp();
        }
    }
}

static void cpu_tiny_16x16x16(const float *A, const float *B, float *C) {
    for (int i = 0; i < 16; i++) {
        float acc[16] = {0};
        for (int k = 0; k < 16; k++) {
            float a = A[i * 16 + k];
            const float *br = B + k * 16;
            for (int j = 0; j < 16; j++) acc[j] += a * br[j];
        }
        memcpy(C + i * 16, acc, 16 * sizeof(float));
    }
}

static void bench_db(cublasHandle_t handle, int N, int iters) {
    size_t sz = (size_t)N * N;
    std::vector<float> hA(sz, 0.1f), hB(sz, 0.1f), hC_ref(sz), hC_d8(sz);
    std::vector<int8_t> hA_hi(sz), hA_lo(sz), hB_hi(sz), hB_lo(sz);
    uint32_t rng = 0x12345678u;
    const double S_HI = 128.0, S_LO = 128.0;
    float s_hh = (float)(1.0 / (S_HI * S_HI)), s_hl = (float)(1.0 / (S_HI * S_HI * S_LO));
    for (size_t i = 0; i < sz; i++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        double va = ((double)(rng & 0xFFFFu) / 65536.0) - 0.5; hA[i] = (float)va;
        double qa = round(va * S_HI); hA_hi[i] = (int8_t)qa; hA_lo[i] = (int8_t)round((va - qa / S_HI) * S_HI * S_LO);
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        double vb = ((double)(rng & 0xFFFFu) / 65536.0) - 0.5; hB[i] = (float)vb;
        double qb = round(vb * S_HI); hB_hi[i] = (int8_t)qb; hB_lo[i] = (int8_t)round((vb - qb / S_HI) * S_HI * S_LO);
    }
    float *dA, *dB, *dC; int8_t *dAh, *dAl, *dBh, *dBl;
    CUDA_CHECK(cudaMalloc(&dA, sz*4)); CUDA_CHECK(cudaMalloc(&dB, sz*4)); CUDA_CHECK(cudaMalloc(&dC, sz*4));
    CUDA_CHECK(cudaMalloc(&dAh, sz)); CUDA_CHECK(cudaMalloc(&dAl, sz));
    CUDA_CHECK(cudaMalloc(&dBh, sz)); CUDA_CHECK(cudaMalloc(&dBl, sz));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), sz*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), sz*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dAh, hA_hi.data(), sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dAl, hA_lo.data(), sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBh, hB_hi.data(), sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBl, hB_lo.data(), sz, cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    float alpha = 1.0f, beta = 0.0f;
    double flops = 2.0 * (double)N * N * N;

    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dC, N));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dC, N));
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_fp32 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_fp32, ev0, ev1)); ms_fp32 /= iters;
    CUDA_CHECK(cudaMemcpy(hC_ref.data(), dC, sz*4, cudaMemcpyDeviceToHost));

    dim3 grid(N / BN, N / BM), block(256);
    ood_gpu_dual_i8_db_128x128<<<grid, block>>>(N, N, N, dAh, dAl, dBh, dBl, s_hh, s_hl, dC);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++)
        ood_gpu_dual_i8_db_128x128<<<grid, block>>>(N, N, N, dAh, dAl, dBh, dBl, s_hh, s_hl, dC);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_d8 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_d8, ev0, ev1)); ms_d8 /= iters;
    CUDA_CHECK(cudaMemcpy(hC_d8.data(), dC, sz*4, cudaMemcpyDeviceToHost));

    ood_gpu_pure_i8_db_128x128<<<grid, block>>>(N, N, N, dAh, dBh, s_hh, dC);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++)
        ood_gpu_pure_i8_db_128x128<<<grid, block>>>(N, N, N, dAh, dBh, s_hh, dC);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_i8 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_i8, ev0, ev1)); ms_i8 /= iters;

    double err = 0, rmax = 0;
    for (size_t i = 0; i < sz; i++) {
        double r = fabs(hC_ref[i]); if (r > rmax) rmax = r;
        double e = fabs(hC_d8[i] - hC_ref[i]); if (e > err) err = e;
    }
    printf("\n=== GPU Double-Buffered 128x128 WMMA %dx%dx%d (Tesla T4) ===\n", N, N, N);
    printf("  1. cuBLAS FP32 (official)         : %6.2f ms | %6.2f TFLOPS | 1.00x\n", ms_fp32, flops / (ms_fp32 * 1e9));
    printf("  2. Dual-INT8 DB-128x128 (fused)   : %6.2f ms | %6.2f TOPS   | %.2fx | rel_err=%.2e\n",
           ms_d8, flops / (ms_d8 * 1e9), ms_fp32 / ms_d8, err / (rmax + 1e-9));
    printf("  3. Pure INT8 DB-128x128 (1-pass)  : %6.2f ms | %6.2f TOPS   | %.2fx\n",
           ms_i8, flops / (ms_i8 * 1e9), ms_fp32 / ms_i8);

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dAl); cudaFree(dBh); cudaFree(dBl);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

static void bench_hetero(cublasHandle_t handle) {
    /* 200 tiny 16x16x16 (host-resident) + 16 heavy 512x512x512 (device-resident) */
    const int NTINY = 200, NHEAVY = 16;
    std::vector<float> hAt(NTINY * 256, 0.05f), hBt(NTINY * 256, 0.05f), hCt(NTINY * 256, 0.0f);
    float *dAt, *dBt, *dCt;
    CUDA_CHECK(cudaMalloc(&dAt, NTINY * 256 * 4)); CUDA_CHECK(cudaMalloc(&dBt, NTINY * 256 * 4)); CUDA_CHECK(cudaMalloc(&dCt, NTINY * 256 * 4));

    std::vector<float *> dAhf(NHEAVY), dBhf(NHEAVY), dChf(NHEAVY);
    std::vector<int8_t *> dAh(NHEAVY), dAl(NHEAVY), dBh(NHEAVY), dBl(NHEAVY);
    std::vector<RaggedWMMA> tasks;
    for (int i = 0; i < NHEAVY; i++) {
        size_t sz = 512 * 512;
        CUDA_CHECK(cudaMalloc(&dAhf[i], sz*4)); CUDA_CHECK(cudaMalloc(&dBhf[i], sz*4)); CUDA_CHECK(cudaMalloc(&dChf[i], sz*4));
        CUDA_CHECK(cudaMalloc(&dAh[i], sz)); CUDA_CHECK(cudaMalloc(&dAl[i], sz));
        CUDA_CHECK(cudaMalloc(&dBh[i], sz)); CUDA_CHECK(cudaMalloc(&dBl[i], sz));
        CUDA_CHECK(cudaMemset(dAhf[i], 0, sz*4)); CUDA_CHECK(cudaMemset(dBhf[i], 0, sz*4));
        CUDA_CHECK(cudaMemset(dAh[i], 1, sz)); CUDA_CHECK(cudaMemset(dAl[i], 0, sz));
        CUDA_CHECK(cudaMemset(dBh[i], 1, sz)); CUDA_CHECK(cudaMemset(dBl[i], 0, sz));
        for (int tm = 0; tm < 512; tm += 16)
            for (int tn = 0; tn < 512; tn += 64)
                tasks.push_back({dAh[i], dAl[i], dBh[i], dBl[i], dChf[i], 512, 512, 512, tm, tn});
    }
    RaggedWMMA *d_tasks; int *d_cursor;
    CUDA_CHECK(cudaMalloc(&d_tasks, tasks.size() * sizeof(RaggedWMMA)));
    CUDA_CHECK(cudaMalloc(&d_cursor, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_tasks, tasks.data(), tasks.size() * sizeof(RaggedWMMA), cudaMemcpyHostToDevice));

    float alpha = 1.0f, beta = 0.0f;
    const int iters = 20;

    /* 1. GPU-Only (PCIe H2D tiny + 200 tiny cuBLAS + 16 heavy cuBLAS + D2H tiny) */
    double t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        CUDA_CHECK(cudaMemcpy(dAt, hAt.data(), NTINY * 256 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dBt, hBt.data(), NTINY * 256 * 4, cudaMemcpyHostToDevice));
        for (int i = 0; i < NTINY; i++)
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 16, 16, 16, &alpha, dBt + i*256, 16, dAt + i*256, 16, &beta, dCt + i*256, 16));
        for (int i = 0; i < NHEAVY; i++)
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 512, 512, 512, &alpha, dBhf[i], 512, dAhf[i], 512, &beta, dChf[i], 512));
        CUDA_CHECK(cudaMemcpy(hCt.data(), dCt, NTINY * 256 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    double ms_gpu_only = (now_ms() - t0) / iters;

    /* 2. libood Heterogeneous CPU+GPU Split (Zero-Wait Concurrent!)
     *    GPU runs 1-launch persistent Dual-INT8 WMMA on 16 heavy matrices
     *    WHILE CPU simultaneously computes all 200 tiny 16x16x16 locally (zero PCIe, zero launch!) */
    cudaStream_t st; CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        CUDA_CHECK(cudaMemsetAsync(d_cursor, 0, sizeof(int), st));
        ood_gpu_ragged_wmma_persistent<<<80, 128, 0, st>>>(d_tasks, (int)tasks.size(), d_cursor, 1.0f/16384.0f, 1.0f/2097152.0f, 1);
        /* Overlap CPU work while GPU runs asynchronously! */
        for (int i = 0; i < NTINY; i++)
            cpu_tiny_16x16x16(&hAt[i*256], &hBt[i*256], &hCt[i*256]);
        CUDA_CHECK(cudaStreamSynchronize(st));
    }
    double ms_hetero_d8 = (now_ms() - t0) / iters;

    t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        CUDA_CHECK(cudaMemsetAsync(d_cursor, 0, sizeof(int), st));
        ood_gpu_ragged_wmma_persistent<<<80, 128, 0, st>>>(d_tasks, (int)tasks.size(), d_cursor, 1.0f/16384.0f, 0.0f, 0);
        for (int i = 0; i < NTINY; i++)
            cpu_tiny_16x16x16(&hAt[i*256], &hBt[i*256], &hCt[i*256]);
        CUDA_CHECK(cudaStreamSynchronize(st));
    }
    double ms_hetero_i8 = (now_ms() - t0) / iters;

    printf("\n=== Heterogeneous CPU+GPU Split (200 tiny 16x16x16 + 16 heavy 512x512x512, Tesla T4) ===\n");
    printf("  1. GPU-Only cuBLAS (216 launches + PCIe)       : %5.2f ms | 1.00x\n", ms_gpu_only);
    printf("  2. libood Hetero (CPU tiny + GPU Dual-INT8)    : %5.2f ms | %.2fx\n", ms_hetero_d8, ms_gpu_only / ms_hetero_d8);
    printf("  3. libood Hetero (CPU tiny + GPU Pure INT8)    : %5.2f ms | %.2fx\n", ms_hetero_i8, ms_gpu_only / ms_hetero_i8);

    cudaStreamDestroy(st);
    cudaFree(dAt); cudaFree(dBt); cudaFree(dCt); cudaFree(d_tasks); cudaFree(d_cursor);
    for (int i = 0; i < NHEAVY; i++) {
        cudaFree(dAhf[i]); cudaFree(dBhf[i]); cudaFree(dChf[i]);
        cudaFree(dAh[i]); cudaFree(dAl[i]); cudaFree(dBh[i]); cudaFree(dBl[i]);
    }
}

int main() {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    bench_db(handle, 2048, 20);
    bench_db(handle, 4096, 10);
    bench_hetero(handle);
    CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
}
