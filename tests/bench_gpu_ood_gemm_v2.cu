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
 * PART 1: 128x128 CTA (8 warps = 256 threads) Causal-Fused Dual-INT8 WMMA
 *   - Each warp owns 32x64 (2x4 WMMA 16x16 tiles) -> 2x arithmetic intensity
 *   - 100% coalesced int4 GMEM -> SMEM loads, 0 bank conflicts (+16 padding)
 *   - Computes hh + (hl + lh) strictly inside SM registers, writes C_f32 ONCE!
 * ============================================================================ */
#define BM 128
#define BN 128
#define BK 32

__global__ void __launch_bounds__(256) ood_gpu_dual_i8_128x128(
    int M, int N, int K,
    const int8_t *__restrict__ A_hi, const int8_t *__restrict__ A_lo,
    const int8_t *__restrict__ B_hi, const int8_t *__restrict__ B_lo,
    float s_hh, float s_hl,
    float *__restrict__ C
) {
    int bx = blockIdx.x, by = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;   /* 0..7 */
    int lane_id = tid & 31;
    int wy = warp_id >> 1;    /* 0..3 (each 32 rows -> 128) */
    int wx = warp_id & 1;     /* 0..1 (each 64 cols -> 128) */

    __shared__ union {
        struct {
            int8_t As_hi[BM][BK + 16];
            int8_t As_lo[BM][BK + 16];
            int8_t Bs_hi[BK][BN + 16];
            int8_t Bs_lo[BK][BN + 16];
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

    int row_base = by * BM;
    int col_base = bx * BN;

    for (int k0 = 0; k0 < K; k0 += BK) {
        /* 256 threads load 128x32 B (4096 B = 256 x int4, 1 int4/thread!) */
        int ar = tid >> 1;          /* 0..127 */
        int ac = (tid & 1) << 4;    /* 0 or 16 */
        *reinterpret_cast<int4 *>(&smem.tile.As_hi[ar][ac]) =
            *reinterpret_cast<const int4 *>(&A_hi[(size_t)(row_base + ar) * K + (k0 + ac)]);
        *reinterpret_cast<int4 *>(&smem.tile.As_lo[ar][ac]) =
            *reinterpret_cast<const int4 *>(&A_lo[(size_t)(row_base + ar) * K + (k0 + ac)]);

        /* 256 threads load 32x128 B (4096 B = 256 x int4, 1 int4/thread!) */
        int br = tid >> 3;          /* 0..31 */
        int bc = (tid & 7) << 4;    /* 0,16,32,...,112 */
        *reinterpret_cast<int4 *>(&smem.tile.Bs_hi[br][bc]) =
            *reinterpret_cast<const int4 *>(&B_hi[(size_t)(k0 + br) * N + (col_base + bc)]);
        *reinterpret_cast<int4 *>(&smem.tile.Bs_lo[br][bc]) =
            *reinterpret_cast<const int4 *>(&B_lo[(size_t)(k0 + br) * N + (col_base + bc)]);

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa_hi[2], fa_lo[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> fb_hi[4], fb_lo[4];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                wmma::load_matrix_sync(fa_hi[i], &smem.tile.As_hi[wy * 32 + i * 16][kk], BK + 16);
                wmma::load_matrix_sync(fa_lo[i], &smem.tile.As_lo[wy * 32 + i * 16][kk], BK + 16);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                wmma::load_matrix_sync(fb_hi[j], &smem.tile.Bs_hi[kk][wx * 64 + j * 16], BN + 16);
                wmma::load_matrix_sync(fb_lo[j], &smem.tile.Bs_lo[kk][wx * 64 + j * 16], BN + 16);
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
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            wmma::store_matrix_sync(smem.epi.hh[warp_id], acc_hh[i][j], 16, wmma::mem_row_major);
            wmma::store_matrix_sync(smem.epi.hl[warp_id], acc_hl[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            int gr0 = row_base + wy * 32 + i * 16;
            int gc0 = col_base + wx * 64 + j * 16;
            for (int e = lane_id; e < 256; e += 32) {
                int r = e >> 4, c = e & 15;
                C[(size_t)(gr0 + r) * N + (gc0 + c)] =
                    (float)smem.epi.hh[warp_id][e] * s_hh + (float)smem.epi.hl[warp_id][e] * s_hl;
            }
            __syncwarp();
        }
}

__global__ void __launch_bounds__(256) ood_gpu_pure_i8_128x128(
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
        int epi[8][256];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) wmma::fill_fragment(acc[i][j], 0);

    int row_base = by * BM, col_base = bx * BN;
    for (int k0 = 0; k0 < K; k0 += BK) {
        int ar = tid >> 1, ac = (tid & 1) << 4;
        *reinterpret_cast<int4 *>(&smem.tile.As[ar][ac]) =
            *reinterpret_cast<const int4 *>(&A[(size_t)(row_base + ar) * K + (k0 + ac)]);
        int br = tid >> 3, bc = (tid & 7) << 4;
        *reinterpret_cast<int4 *>(&smem.tile.Bs[br][bc]) =
            *reinterpret_cast<const int4 *>(&B[(size_t)(k0 + br) * N + (col_base + bc)]);
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> fb[4];
            #pragma unroll
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(fa[i], &smem.tile.As[wy * 32 + i * 16][kk], BK + 16);
            #pragma unroll
            for (int j = 0; j < 4; j++) wmma::load_matrix_sync(fb[j], &smem.tile.Bs[kk][wx * 64 + j * 16], BN + 16);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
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
 * PART 2: Persistent Work-Stealing Tensor-Core Ragged Mega-Kernel (1 launch!)
 *   - 128 ragged matrices (80% tiny 16x64x64 + 20% heavy 256x512x512)
 *   - Each persistent warp steals a 16x64 tile (4 WMMA 16x16 tiles) atomically!
 *   - Zero kernel-launch overhead, zero wave quantization, full Tensor Core!
 * ============================================================================ */
struct RaggedWMMA {
    const int8_t *A_hi, *A_lo, *B_hi, *B_lo;
    float *C;
    int M, N, K;
    int tile_m, tile_n; /* 16 x 64 tile */
};

__global__ void ood_gpu_ragged_wmma_persistent(
    const RaggedWMMA *__restrict__ tasks,
    int num_tasks,
    int *__restrict__ global_cursor,
    float s_hh, float s_hl,
    int dual
) {
    int warp_in_blk = threadIdx.x >> 5; /* 4 warps/CTA -> independent warp-level stealing! */
    int lane = threadIdx.x & 31;
    __shared__ int s_epi_hh[4][256];
    __shared__ int s_epi_hl[4][256];

    while (true) {
        int idx;
        if (lane == 0) idx = atomicAdd(global_cursor, 1);
        idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (idx >= num_tasks) break;

        RaggedWMMA t = tasks[idx];
        wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc_hh[4], acc_hl[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            wmma::fill_fragment(acc_hh[j], 0);
            if (dual) wmma::fill_fragment(acc_hl[j], 0);
        }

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

static void bench_dense(cublasHandle_t handle, int N, int iters) {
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

    cudaEvent_t ev0, ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    float alpha = 1.0f, beta = 0.0f;
    double flops = 2.0 * (double)N * (double)N * (double)N;

    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dC, N));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dC, N));
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_fp32 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_fp32, ev0, ev1)); ms_fp32 /= iters;
    CUDA_CHECK(cudaMemcpy(hC_ref.data(), dC, sz * 4, cudaMemcpyDeviceToHost));

    dim3 grid(N / BN, N / BM), block(256);
    ood_gpu_dual_i8_128x128<<<grid, block>>>(N, N, N, dA_hi, dA_lo, dB_hi, dB_lo, s_hh, s_hl, dC);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++)
        ood_gpu_dual_i8_128x128<<<grid, block>>>(N, N, N, dA_hi, dA_lo, dB_hi, dB_lo, s_hh, s_hl, dC);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_d8 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_d8, ev0, ev1)); ms_d8 /= iters;
    CUDA_CHECK(cudaMemcpy(hC_d8.data(), dC, sz * 4, cudaMemcpyDeviceToHost));

    ood_gpu_pure_i8_128x128<<<grid, block>>>(N, N, N, dA_hi, dB_hi, s_hh, dC);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++)
        ood_gpu_pure_i8_128x128<<<grid, block>>>(N, N, N, dA_hi, dB_hi, s_hh, dC);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_i8 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_i8, ev0, ev1)); ms_i8 /= iters;
    CUDA_CHECK(cudaMemcpy(hC_i8.data(), dC, sz * 4, cudaMemcpyDeviceToHost));

    double err_d8 = 0, err_i8 = 0, ref_max = 0;
    for (size_t i = 0; i < sz; i++) {
        double r = fabs(hC_ref[i]); if (r > ref_max) ref_max = r;
        double e1 = fabs(hC_d8[i] - hC_ref[i]); if (e1 > err_d8) err_d8 = e1;
        double e2 = fabs(hC_i8[i] - hC_ref[i]); if (e2 > err_i8) err_i8 = e2;
    }
    printf("\n=== GPU 128x128 Tensor Core GEMM %dx%dx%d (Tesla T4) ===\n", N, N, N);
    printf("  1. cuBLAS FP32 (official)           : %6.2f ms | %6.2f TFLOPS | 1.00x | ref\n",
           ms_fp32, flops / (ms_fp32 * 1e9));
    printf("  2. libood Fused Dual-INT8 128x128   : %6.2f ms | %6.2f TOPS   | %.2fx | rel_err=%.2e\n",
           ms_d8, flops / (ms_d8 * 1e9), ms_fp32 / ms_d8, err_d8 / (ref_max + 1e-9));
    printf("  3. libood Pure INT8 128x128 (1-pass): %6.2f ms | %6.2f TOPS   | %.2fx | rel_err=%.2e\n",
           ms_i8, flops / (ms_i8 * 1e9), ms_fp32 / ms_i8, err_i8 / (ref_max + 1e-9));

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaFree(dA_hi); cudaFree(dA_lo); cudaFree(dB_hi); cudaFree(dB_lo);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

static void bench_ragged_wmma(cublasHandle_t handle) {
    const int B = 128;
    std::vector<int> Ms(B), Ns(B), Ks(B);
    std::vector<float *> dA(B), dB(B), dC_ref(B), dC_ood(B);
    std::vector<int8_t *> dAh(B), dAl(B), dBh(B), dBl(B);
    std::vector<RaggedWMMA> h_tasks;
    double total_flops = 0.0;
    const double S_HI = 128.0, S_LO = 128.0;
    float s_hh = (float)(1.0 / (S_HI * S_HI)), s_hl = (float)(1.0 / (S_HI * S_HI * S_LO));

    uint32_t rng = 0xCAFEBABEu;
    for (int i = 0; i < B; i++) {
        int heavy = (i >= 102);
        Ms[i] = heavy ? 256 : 16; Ns[i] = heavy ? 512 : 64; Ks[i] = heavy ? 512 : 64;
        size_t sA = (size_t)Ms[i] * Ks[i], sB = (size_t)Ks[i] * Ns[i], sC = (size_t)Ms[i] * Ns[i];
        std::vector<float> hA(sA), hB(sB);
        std::vector<int8_t> ah(sA), al(sA), bh(sB), bl(sB);
        for (size_t k = 0; k < sA; k++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            double v = ((double)(rng & 0xFFFFu) / 65536.0) - 0.5; hA[k] = (float)v;
            double q = round(v * S_HI); ah[k] = (int8_t)q; al[k] = (int8_t)round((v - q / S_HI) * S_HI * S_LO);
        }
        for (size_t k = 0; k < sB; k++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            double v = ((double)(rng & 0xFFFFu) / 65536.0) - 0.5; hB[k] = (float)v;
            double q = round(v * S_HI); bh[k] = (int8_t)q; bl[k] = (int8_t)round((v - q / S_HI) * S_HI * S_LO);
        }
        CUDA_CHECK(cudaMalloc(&dA[i], sA * 4)); CUDA_CHECK(cudaMalloc(&dB[i], sB * 4));
        CUDA_CHECK(cudaMalloc(&dC_ref[i], sC * 4)); CUDA_CHECK(cudaMalloc(&dC_ood[i], sC * 4));
        CUDA_CHECK(cudaMalloc(&dAh[i], sA)); CUDA_CHECK(cudaMalloc(&dAl[i], sA));
        CUDA_CHECK(cudaMalloc(&dBh[i], sB)); CUDA_CHECK(cudaMalloc(&dBl[i], sB));
        CUDA_CHECK(cudaMemcpy(dA[i], hA.data(), sA * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB[i], hB.data(), sB * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dAh[i], ah.data(), sA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dAl[i], al.data(), sA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dBh[i], bh.data(), sB, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dBl[i], bl.data(), sB, cudaMemcpyHostToDevice));
        for (int tm = 0; tm < Ms[i]; tm += 16)
            for (int tn = 0; tn < Ns[i]; tn += 64)
                h_tasks.push_back({dAh[i], dAl[i], dBh[i], dBl[i], dC_ood[i], Ms[i], Ns[i], Ks[i], tm, tn});
        total_flops += 2.0 * (double)Ms[i] * Ns[i] * Ks[i];
    }

    RaggedWMMA *d_tasks; int *d_cursor;
    CUDA_CHECK(cudaMalloc(&d_tasks, h_tasks.size() * sizeof(RaggedWMMA)));
    CUDA_CHECK(cudaMalloc(&d_cursor, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_tasks, h_tasks.data(), h_tasks.size() * sizeof(RaggedWMMA), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    float alpha = 1.0f, beta = 0.0f;
    const int iters = 30;

    /* 1. Stock cuBLAS FP32 loop (128 launches) */
    for (int i = 0; i < B; i++)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, Ns[i], Ms[i], Ks[i], &alpha, dB[i], Ns[i], dA[i], Ks[i], &beta, dC_ref[i], Ns[i]));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++)
        for (int i = 0; i < B; i++)
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, Ns[i], Ms[i], Ks[i], &alpha, dB[i], Ns[i], dA[i], Ks[i], &beta, dC_ref[i], Ns[i]));
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_cb = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_cb, ev0, ev1)); ms_cb /= iters;

    /* 2. libood Persistent Warp-Stealing Fused Dual-INT8 WMMA (1 launch!) */
    CUDA_CHECK(cudaMemset(d_cursor, 0, sizeof(int)));
    ood_gpu_ragged_wmma_persistent<<<80, 128>>>(d_tasks, (int)h_tasks.size(), d_cursor, s_hh, s_hl, 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++) {
        CUDA_CHECK(cudaMemsetAsync(d_cursor, 0, sizeof(int)));
        ood_gpu_ragged_wmma_persistent<<<80, 128>>>(d_tasks, (int)h_tasks.size(), d_cursor, s_hh, s_hl, 1);
    }
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_d8 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_d8, ev0, ev1)); ms_d8 /= iters;

    double err_d8 = 0.0, ref_max = 0.0;
    for (int i = 0; i < B; i++) {
        size_t sC = (size_t)Ms[i] * Ns[i];
        std::vector<float> r(sC), o(sC);
        CUDA_CHECK(cudaMemcpy(r.data(), dC_ref[i], sC * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o.data(), dC_ood[i], sC * 4, cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < sC; k++) {
            double rm = fabs(r[k]); if (rm > ref_max) ref_max = rm;
            double e = fabs(r[k] - o[k]); if (e > err_d8) err_d8 = e;
        }
    }

    /* 3. libood Persistent Warp-Stealing Pure INT8 WMMA (1 launch!) */
    CUDA_CHECK(cudaMemset(d_cursor, 0, sizeof(int)));
    ood_gpu_ragged_wmma_persistent<<<80, 128>>>(d_tasks, (int)h_tasks.size(), d_cursor, s_hh, s_hl, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; it++) {
        CUDA_CHECK(cudaMemsetAsync(d_cursor, 0, sizeof(int)));
        ood_gpu_ragged_wmma_persistent<<<80, 128>>>(d_tasks, (int)h_tasks.size(), d_cursor, s_hh, s_hl, 0);
    }
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_i8 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_i8, ev0, ev1)); ms_i8 /= iters;

    printf("\n=== GPU Ragged 128-Batch (80%% tiny / 20%% heavy, Tesla T4) ===\n");
    printf("  1. Stock cuBLAS FP32 (128 launches)       : %5.2f ms | %6.2f TFLOPS | 1.00x\n",
           ms_cb, total_flops / (ms_cb * 1e9));
    printf("  2. libood Persistent Dual-INT8 (1 launch) : %5.2f ms | %6.2f TOPS   | %.2fx | rel_err=%.2e\n",
           ms_d8, total_flops / (ms_d8 * 1e9), ms_cb / ms_d8, err_d8 / (ref_max + 1e-9));
    printf("  3. libood Persistent Pure INT8 (1 launch) : %5.2f ms | %6.2f TOPS   | %.2fx\n",
           ms_i8, total_flops / (ms_i8 * 1e9), ms_cb / ms_i8);

    for (int i = 0; i < B; i++) {
        cudaFree(dA[i]); cudaFree(dB[i]); cudaFree(dC_ref[i]); cudaFree(dC_ood[i]);
        cudaFree(dAh[i]); cudaFree(dAl[i]); cudaFree(dBh[i]); cudaFree(dBl[i]);
    }
    cudaFree(d_tasks); cudaFree(d_cursor);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

int main() {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    bench_dense(handle, 2048, 20);
    bench_dense(handle, 4096, 10);
    bench_ragged_wmma(handle);
    CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
}
