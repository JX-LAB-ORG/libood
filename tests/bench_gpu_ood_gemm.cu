#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mma.h>

using namespace nvcuda;

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s); exit(1); } } while(0)

/* ============================================================================
 * PART 1: Single-SM Causal-Fused Dual-INT8 Tensor Core GEMM (sm_75 WMMA 16x16x16)
 *   - 1 single kernel launch, 0 intermediate global-mem buffers, 0 mid-barriers
 *   - Computes hh = A_hi*B_hi and hl = A_hi*B_lo + A_lo*B_hi strictly in SM regs
 *   - Fuses C_f32 = hh * s_hh + hl * s_hl in SMEM epilogue, writes C ONCE!
 * ============================================================================ */
#define BM 64
#define BN 64
#define BK 32

__global__ void ood_gpu_dual_i8_fused_wmma(
    int M, int N, int K,
    const int8_t *__restrict__ A_hi, const int8_t *__restrict__ A_lo,
    const int8_t *__restrict__ B_hi, const int8_t *__restrict__ B_lo,
    float s_hh, float s_hl,
    float *__restrict__ C
) {
    int bx = blockIdx.x, by = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int wy = warp_id >> 1; /* 0 or 1 */
    int wx = warp_id & 1;  /* 0 or 1 */

    __shared__ union {
        struct {
            int8_t As_hi[BM][BK + 16];
            int8_t As_lo[BM][BK + 16];
            int8_t Bs_hi[BK][BN + 16];
            int8_t Bs_lo[BK][BN + 16];
        } tile;
        struct {
            int hh[4][256];
            int hl[4][256];
        } epi;
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc_hh[2][2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc_hl[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            wmma::fill_fragment(acc_hh[i][j], 0);
            wmma::fill_fragment(acc_hl[i][j], 0);
        }

    int row_base = by * BM;
    int col_base = bx * BN;

    for (int k0 = 0; k0 < K; k0 += BK) {
        /* 128 threads load 64x32 bytes (2048 B = 128 x int4!) */
        int ar = tid >> 1;          /* 0..63 */
        int ac = (tid & 1) << 4;    /* 0 or 16 */
        *reinterpret_cast<int4 *>(&smem.tile.As_hi[ar][ac]) =
            *reinterpret_cast<const int4 *>(&A_hi[(size_t)(row_base + ar) * K + (k0 + ac)]);
        *reinterpret_cast<int4 *>(&smem.tile.As_lo[ar][ac]) =
            *reinterpret_cast<const int4 *>(&A_lo[(size_t)(row_base + ar) * K + (k0 + ac)]);

        /* 128 threads load 32x64 bytes (2048 B = 128 x int4!) */
        int br = tid >> 2;          /* 0..31 */
        int bc = (tid & 3) << 4;    /* 0, 16, 32, 48 */
        *reinterpret_cast<int4 *>(&smem.tile.Bs_hi[br][bc]) =
            *reinterpret_cast<const int4 *>(&B_hi[(size_t)(k0 + br) * N + (col_base + bc)]);
        *reinterpret_cast<int4 *>(&smem.tile.Bs_lo[br][bc]) =
            *reinterpret_cast<const int4 *>(&B_lo[(size_t)(k0 + br) * N + (col_base + bc)]);

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa_hi[2], fa_lo[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> fb_hi[2], fb_lo[2];

            #pragma unroll
            for (int i = 0; i < 2; i++) {
                wmma::load_matrix_sync(fa_hi[i], &smem.tile.As_hi[wy * 32 + i * 16][kk], BK + 16);
                wmma::load_matrix_sync(fa_lo[i], &smem.tile.As_lo[wy * 32 + i * 16][kk], BK + 16);
            }
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                wmma::load_matrix_sync(fb_hi[j], &smem.tile.Bs_hi[kk][wx * 32 + j * 16], BN + 16);
                wmma::load_matrix_sync(fb_lo[j], &smem.tile.Bs_lo[kk][wx * 32 + j * 16], BN + 16);
            }

            #pragma unroll
            for (int i = 0; i < 2; i++) {
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    wmma::mma_sync(acc_hh[i][j], fa_hi[i], fb_hi[j], acc_hh[i][j]);
                    wmma::mma_sync(acc_hl[i][j], fa_hi[i], fb_lo[j], acc_hl[i][j]);
                    wmma::mma_sync(acc_hl[i][j], fa_lo[i], fb_hi[j], acc_hl[i][j]);
                }
            }
        }
        __syncthreads();
    }

    /* Fused epilogue: each warp writes its 4 sub-tiles 16x16 via SMEM union -> coalesced float4 global write */
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            wmma::store_matrix_sync(smem.epi.hh[warp_id], acc_hh[i][j], 16, wmma::mem_row_major);
            wmma::store_matrix_sync(smem.epi.hl[warp_id], acc_hl[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            int gr0 = row_base + wy * 32 + i * 16;
            int gc0 = col_base + wx * 32 + j * 16;
            for (int e = lane_id; e < 256; e += 32) {
                int r = e >> 4, c = e & 15;
                float val = (float)smem.epi.hh[warp_id][e] * s_hh + (float)smem.epi.hl[warp_id][e] * s_hl;
                C[(size_t)(gr0 + r) * N + (gc0 + c)] = val;
            }
            __syncwarp();
        }
    }
}

/* Also 1-pass Pure INT8 WMMA kernel for direct comparison */
__global__ void ood_gpu_i8_wmma(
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
            int8_t As[BM][BK + 16];
            int8_t Bs[BK][BN + 16];
        } tile;
        int epi[4][256];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0);

    int row_base = by * BM, col_base = bx * BN;
    for (int k0 = 0; k0 < K; k0 += BK) {
        int ar = tid >> 1, ac = (tid & 1) << 4;
        *reinterpret_cast<int4 *>(&smem.tile.As[ar][ac]) =
            *reinterpret_cast<const int4 *>(&A[(size_t)(row_base + ar) * K + (k0 + ac)]);
        int br = tid >> 2, bc = (tid & 3) << 4;
        *reinterpret_cast<int4 *>(&smem.tile.Bs[br][bc]) =
            *reinterpret_cast<const int4 *>(&B[(size_t)(k0 + br) * N + (col_base + bc)]);
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> fb[2];
            #pragma unroll
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(fa[i], &smem.tile.As[wy * 32 + i * 16][kk], BK + 16);
            #pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(fb[j], &smem.tile.Bs[kk][wx * 32 + j * 16], BN + 16);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            wmma::store_matrix_sync(smem.epi[warp_id], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            int gr0 = row_base + wy * 32 + i * 16, gc0 = col_base + wx * 32 + j * 16;
            for (int e = lane_id; e < 256; e += 32) {
                int r = e >> 4, c = e & 15;
                C[(size_t)(gr0 + r) * N + (gc0 + c)] = (float)smem.epi[warp_id][e] * scale;
            }
            __syncwarp();
        }
}

/* ============================================================================
 * PART 2: GPU Persistent Work-Stealing Mega-Kernel for Ragged Batched GEMMs
 *   - 128 ragged matrices (80% tiny 16x64x64, 20% heavy 256x512x512)
 *   - 1 single persistent launch, atomic tile-stealing across all 40 SMs
 * ============================================================================ */
struct RaggedTask {
    const float *A, *B;
    float *C;
    int M, N, K;
    int tile_m, tile_n; /* output tile origin */
};

__global__ void ood_gpu_ragged_persistent_kernel(
    const RaggedTask *__restrict__ tasks,
    int num_tasks,
    int *__restrict__ global_cursor
) {
    __shared__ int s_task_idx;
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int tx = threadIdx.x, ty = threadIdx.y; /* 16x16 block = 256 threads */
    while (true) {
        if (tx == 0 && ty == 0) s_task_idx = atomicAdd(global_cursor, 1);
        __syncthreads();
        int idx = s_task_idx;
        if (idx >= num_tasks) break;

        RaggedTask t = tasks[idx];
        int row = t.tile_m + ty;
        int col = t.tile_n + tx;
        float acc = 0.0f;
        for (int k0 = 0; k0 < t.K; k0 += 16) {
            As[ty][tx] = (row < t.M && k0 + tx < t.K) ? t.A[(size_t)row * t.K + (k0 + tx)] : 0.0f;
            Bs[ty][tx] = (k0 + ty < t.K && col < t.N) ? t.B[(size_t)(k0 + ty) * t.N + col] : 0.0f;
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; k++) acc = fmaf(As[ty][k], Bs[k][tx], acc);
            __syncthreads();
        }
        if (row < t.M && col < t.N) t.C[(size_t)row * t.N + col] = acc;
        __syncthreads();
    }
}

static void bench_dual_i8_gpu(cublasHandle_t handle, int N, int iters) {
    size_t sz = (size_t)N * N;
    std::vector<float> hA(sz), hB(sz), hC_ref(sz), hC_d8(sz), hC_i8(sz);
    std::vector<int8_t> hA_hi(sz), hA_lo(sz), hB_hi(sz), hB_lo(sz);
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < sz; i++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        hA[i] = ((float)(rng & 0xFFFFu) / 65536.0f) - 0.5f;
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        hB[i] = ((float)(rng & 0xFFFFu) / 65536.0f) - 0.5f;
    }
    const double S_HI = 128.0, S_LO = 128.0;
    float s_hh = (float)(1.0 / (S_HI * S_HI));
    float s_hl = (float)(1.0 / (S_HI * S_HI * S_LO));
    for (size_t i = 0; i < sz; i++) {
        double va = hA[i], qa = round(va * S_HI), ra = va - qa / S_HI;
        hA_hi[i] = (int8_t)qa; hA_lo[i] = (int8_t)round(ra * S_HI * S_LO);
        double vb = hB[i], qb = round(vb * S_HI), rb = vb - qb / S_HI;
        hB_hi[i] = (int8_t)qb; hB_lo[i] = (int8_t)round(rb * S_HI * S_LO);
    }

    float *dA, *dB, *dC;
    int8_t *dA_hi, *dA_lo, *dB_hi, *dB_lo;
    CUDA_CHECK(cudaMalloc(&dA, sz * 4)); CUDA_CHECK(cudaMalloc(&dB, sz * 4)); CUDA_CHECK(cudaMalloc(&dC, sz * 4));
    CUDA_CHECK(cudaMalloc(&dA_hi, sz)); CUDA_CHECK(cudaMalloc(&dA_lo, sz));
    CUDA_CHECK(cudaMalloc(&dB_hi, sz)); CUDA_CHECK(cudaMalloc(&dB_lo, sz));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), sz * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), sz * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA_hi, hA_hi.data(), sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA_lo, hA_lo.data(), sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB_hi, hB_hi.data(), sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB_lo, hB_lo.data(), sz, cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    float alpha = 1.0f, beta = 0.0f;
    double flops = 2.0 * (double)N * (double)N * (double)N;

    /* 1. cuBLAS FP32 (row-major C = A*B <=> col-major C^T = B^T * A^T) */
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dC, N));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dC, N));
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_fp32 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_fp32, ev0, ev1)); ms_fp32 /= iters;
    CUDA_CHECK(cudaMemcpy(hC_ref.data(), dC, sz * 4, cudaMemcpyDeviceToHost));

    /* 2. libood GPU Fused Dual-INT8 Tensor Core (WMMA 16x16x16) */
    dim3 grid(N / BN, N / BM), block(128);
    ood_gpu_dual_i8_fused_wmma<<<grid, block>>>(N, N, N, dA_hi, dA_lo, dB_hi, dB_lo, s_hh, s_hl, dC);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++)
        ood_gpu_dual_i8_fused_wmma<<<grid, block>>>(N, N, N, dA_hi, dA_lo, dB_hi, dB_lo, s_hh, s_hl, dC);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_d8 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_d8, ev0, ev1)); ms_d8 /= iters;
    CUDA_CHECK(cudaMemcpy(hC_d8.data(), dC, sz * 4, cudaMemcpyDeviceToHost));

    /* 3. libood GPU Pure INT8 Tensor Core (1-pass WMMA) */
    ood_gpu_i8_wmma<<<grid, block>>>(N, N, N, dA_hi, dB_hi, s_hh, dC);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++)
        ood_gpu_i8_wmma<<<grid, block>>>(N, N, N, dA_hi, dB_hi, s_hh, dC);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_i8 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_i8, ev0, ev1)); ms_i8 /= iters;
    CUDA_CHECK(cudaMemcpy(hC_i8.data(), dC, sz * 4, cudaMemcpyDeviceToHost));

    double err_d8 = 0, err_i8 = 0, ref_max = 0;
    for (size_t i = 0; i < sz; i++) {
        double r = fabs(hC_ref[i]); if (r > ref_max) ref_max = r;
        double e1 = fabs(hC_d8[i] - hC_ref[i]); if (e1 > err_d8) err_d8 = e1;
        double e2 = fabs(hC_i8[i] - hC_ref[i]); if (e2 > err_i8) err_i8 = e2;
    }
    printf("\n=== GPU Tensor Core GEMM %dx%dx%d (Tesla T4, iters=%d) ===\n", N, N, N, iters);
    printf("  1. cuBLAS FP32 (official)          : %6.2f ms | %6.2f TFLOPS | 1.00x | ref\n",
           ms_fp32, flops / (ms_fp32 * 1e9));
    printf("  2. libood Fused Dual-INT8 WMMA     : %6.2f ms | %6.2f TOPS   | %.2fx | rel_err=%.2e\n",
           ms_d8, flops / (ms_d8 * 1e9), ms_fp32 / ms_d8, err_d8 / (ref_max + 1e-9));
    printf("  3. libood Pure INT8 WMMA (1-pass)  : %6.2f ms | %6.2f TOPS   | %.2fx | rel_err=%.2e\n",
           ms_i8, flops / (ms_i8 * 1e9), ms_fp32 / ms_i8, err_i8 / (ref_max + 1e-9));

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaFree(dA_hi); cudaFree(dA_lo); cudaFree(dB_hi); cudaFree(dB_lo);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

static void bench_ragged_gpu(cublasHandle_t handle) {
    const int B = 128;
    std::vector<int> Ms(B), Ns(B), Ks(B);
    std::vector<float *> dA(B), dB(B), dC_ref(B), dC_ood(B);
    std::vector<RaggedTask> h_tasks;
    double total_flops = 0.0;

    for (int i = 0; i < B; i++) {
        int heavy = (i >= 102); /* 80% tiny 16x64x64, 20% heavy 256x512x512 */
        Ms[i] = heavy ? 256 : 16;
        Ns[i] = heavy ? 512 : 64;
        Ks[i] = heavy ? 512 : 64;
        size_t sA = (size_t)Ms[i] * Ks[i], sB = (size_t)Ks[i] * Ns[i], sC = (size_t)Ms[i] * Ns[i];
        CUDA_CHECK(cudaMalloc(&dA[i], sA * 4));
        CUDA_CHECK(cudaMalloc(&dB[i], sB * 4));
        CUDA_CHECK(cudaMalloc(&dC_ref[i], sC * 4));
        CUDA_CHECK(cudaMalloc(&dC_ood[i], sC * 4));
        std::vector<float> tmpA(sA, 0.02f), tmpB(sB, 0.03f);
        CUDA_CHECK(cudaMemcpy(dA[i], tmpA.data(), sA * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB[i], tmpB.data(), sB * 4, cudaMemcpyHostToDevice));
        for (int tm = 0; tm < Ms[i]; tm += 16)
            for (int tn = 0; tn < Ns[i]; tn += 16)
                h_tasks.push_back({dA[i], dB[i], dC_ood[i], Ms[i], Ns[i], Ks[i], tm, tn});
        total_flops += 2.0 * (double)Ms[i] * Ns[i] * Ks[i];
    }

    RaggedTask *d_tasks; int *d_cursor;
    CUDA_CHECK(cudaMalloc(&d_tasks, h_tasks.size() * sizeof(RaggedTask)));
    CUDA_CHECK(cudaMalloc(&d_cursor, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_tasks, h_tasks.data(), h_tasks.size() * sizeof(RaggedTask), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    float alpha = 1.0f, beta = 0.0f;
    const int iters = 20;

    /* 1. Stock cuBLAS sequential loop */
    for (int i = 0; i < B; i++)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, Ns[i], Ms[i], Ks[i], &alpha, dB[i], Ns[i], dA[i], Ks[i], &beta, dC_ref[i], Ns[i]));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++)
        for (int i = 0; i < B; i++)
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, Ns[i], Ms[i], Ks[i], &alpha, dB[i], Ns[i], dA[i], Ks[i], &beta, dC_ref[i], Ns[i]));
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_cublas = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_cublas, ev0, ev1)); ms_cublas /= iters;

    /* 2. libood GPU Persistent Work-Stealing Mega-Kernel (1 launch, 160 persistent CTAs across 40 SMs) */
    CUDA_CHECK(cudaMemset(d_cursor, 0, sizeof(int)));
    ood_gpu_ragged_persistent_kernel<<<160, dim3(16, 16)>>>(d_tasks, (int)h_tasks.size(), d_cursor);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++) {
        CUDA_CHECK(cudaMemsetAsync(d_cursor, 0, sizeof(int)));
        ood_gpu_ragged_persistent_kernel<<<160, dim3(16, 16)>>>(d_tasks, (int)h_tasks.size(), d_cursor);
    }
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_ood = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_ood, ev0, ev1)); ms_ood /= iters;

    /* Verify numerical match */
    double max_err = 0.0;
    for (int i = 0; i < B; i++) {
        size_t sC = (size_t)Ms[i] * Ns[i];
        std::vector<float> r(sC), o(sC);
        CUDA_CHECK(cudaMemcpy(r.data(), dC_ref[i], sC * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o.data(), dC_ood[i], sC * 4, cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < sC; k++) {
            double e = fabs(r[k] - o[k]);
            if (e > max_err) max_err = e;
        }
    }

    printf("\n=== GPU Ragged 128-Batch (80%% tiny 16x64x64 / 20%% heavy 256x512x512, Tesla T4) ===\n");
    printf("  1. Stock cuBLAS Loop (128 launches) : %5.2f ms | %6.1f GFLOPS | 1.00x\n",
           ms_cublas, total_flops / (ms_cublas * 1e6));
    printf("  2. libood Persistent Steal (1 launch): %5.2f ms | %6.1f GFLOPS | %.2fx | max_err=%.2e\n",
           ms_ood, total_flops / (ms_ood * 1e6), ms_cublas / ms_ood, max_err);

    for (int i = 0; i < B; i++) { cudaFree(dA[i]); cudaFree(dB[i]); cudaFree(dC_ref[i]); cudaFree(dC_ood[i]); }
    cudaFree(d_tasks); cudaFree(d_cursor);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

int main() {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    bench_dual_i8_gpu(handle, 2048, 20);
    bench_dual_i8_gpu(handle, 4096, 10);
    bench_ragged_gpu(handle);
    CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
}
