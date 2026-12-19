#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include "ood.h"
#include "ood_gemm.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/*
 * AVX-512 VNNI INT16xINT16->INT32 8x32 Micro-Kernel (_mm512_dpwssd_epi32)
 *
 * Each _mm512_dpwssd_epi32 computes 16 int32 lanes, each summing 2 pairs of int16:
 *   c[l] += a[2p]*b[2p, l] + a[2p+1]*b[2p+1, l]
 * So 1 instruction = 32 MACs = 64 OPs (2x FP32 FMA throughput!).
 *
 * Layout:
 *   packA: [kc/2][8][2 int16]  (each pair of k packed into one int32 for broadcast)
 *   packB: [kc/2][2 ZMMs][16 lanes x 2 int16] = [kc/2][64 int16]
 */
#define I16_MR 8
#define I16_NR 32
#define I16_KC 256
#define I16_MC 64
#define I16_NC 256

static void pack_A_i16(int mc, int kc, const int16_t *A, int lda, int32_t *packA) {
    int k2 = kc / 2;
    for (int i = 0; i < mc; i += I16_MR) {
        int mr = (mc - i < I16_MR) ? (mc - i) : I16_MR;
        int32_t *dst = packA + (size_t)(i / I16_MR) * (size_t)k2 * I16_MR;
        for (int p = 0; p < k2; p++) {
            for (int r = 0; r < mr; r++) {
                const int16_t *ap = A + (size_t)(i + r) * lda + 2 * p;
                uint32_t pair = (uint16_t)ap[0] | ((uint32_t)(uint16_t)ap[1] << 16);
                dst[r] = (int32_t)pair;
            }
            for (int r = mr; r < I16_MR; r++) dst[r] = 0;
            dst += I16_MR;
        }
    }
}

static void pack_B_i16(int kc, int nc, const int16_t *B, int ldb, int32_t *packB) {
    int k2 = kc / 2;
    for (int j = 0; j < nc; j += I16_NR) {
        int nr = (nc - j < I16_NR) ? (nc - j) : I16_NR;
        int32_t *dst = packB + (size_t)(j / I16_NR) * (size_t)k2 * I16_NR;
        for (int p = 0; p < k2; p++) {
            const int16_t *b0 = B + (size_t)(2 * p + 0) * ldb + j;
            const int16_t *b1 = B + (size_t)(2 * p + 1) * ldb + j;
            for (int c = 0; c < nr; c++) {
                uint32_t pair = (uint16_t)b0[c] | ((uint32_t)(uint16_t)b1[c] << 16);
                dst[c] = (int32_t)pair;
            }
            for (int c = nr; c < I16_NR; c++) dst[c] = 0;
            dst += I16_NR;
        }
    }
}

static void uk_vnni_i16_8x32(int k2, const int32_t *pa, const int32_t *pb,
                             int32_t *C, int ldc, int mr, int nr, int accum) {
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
    __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512();
    __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512();
    __m512i c60 = _mm512_setzero_si512(), c61 = _mm512_setzero_si512();
    __m512i c70 = _mm512_setzero_si512(), c71 = _mm512_setzero_si512();

    for (int p = 0; p < k2; p++) {
        __m512i b0 = _mm512_loadu_si512((const void *)pb);
        __m512i b1 = _mm512_loadu_si512((const void *)(pb + 16));
        __m512i a;
        a = _mm512_set1_epi32(pa[0]); c00 = _mm512_dpwssd_epi32(c00, a, b0); c01 = _mm512_dpwssd_epi32(c01, a, b1);
        a = _mm512_set1_epi32(pa[1]); c10 = _mm512_dpwssd_epi32(c10, a, b0); c11 = _mm512_dpwssd_epi32(c11, a, b1);
        a = _mm512_set1_epi32(pa[2]); c20 = _mm512_dpwssd_epi32(c20, a, b0); c21 = _mm512_dpwssd_epi32(c21, a, b1);
        a = _mm512_set1_epi32(pa[3]); c30 = _mm512_dpwssd_epi32(c30, a, b0); c31 = _mm512_dpwssd_epi32(c31, a, b1);
        a = _mm512_set1_epi32(pa[4]); c40 = _mm512_dpwssd_epi32(c40, a, b0); c41 = _mm512_dpwssd_epi32(c41, a, b1);
        a = _mm512_set1_epi32(pa[5]); c50 = _mm512_dpwssd_epi32(c50, a, b0); c51 = _mm512_dpwssd_epi32(c51, a, b1);
        a = _mm512_set1_epi32(pa[6]); c60 = _mm512_dpwssd_epi32(c60, a, b0); c61 = _mm512_dpwssd_epi32(c61, a, b1);
        a = _mm512_set1_epi32(pa[7]); c70 = _mm512_dpwssd_epi32(c70, a, b0); c71 = _mm512_dpwssd_epi32(c71, a, b1);
        pa += I16_MR;
        pb += I16_NR;
    }

    __m512i acc[8][2] = {
        {c00, c01}, {c10, c11}, {c20, c21}, {c30, c31},
        {c40, c41}, {c50, c51}, {c60, c61}, {c70, c71}
    };
    if (nr == I16_NR) {
        for (int r = 0; r < mr; r++) {
            int32_t *cr = C + (size_t)r * ldc;
            if (accum) {
                acc[r][0] = _mm512_add_epi32(_mm512_loadu_si512((const void *)cr), acc[r][0]);
                acc[r][1] = _mm512_add_epi32(_mm512_loadu_si512((const void *)(cr + 16)), acc[r][1]);
            }
            _mm512_storeu_si512((void *)cr, acc[r][0]);
            _mm512_storeu_si512((void *)(cr + 16), acc[r][1]);
        }
    }
}

typedef struct {
    int M, N, K;
    const int16_t *A, *B;
    int32_t *C;
    int n_ntiles;
    int accum;
} i16_gemm_ctx_t;

static _Thread_local int32_t *t_pa16 = NULL;
static _Thread_local int32_t *t_pb16 = NULL;

static void i16_tile_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    i16_gemm_ctx_t *g = (i16_gemm_ctx_t *)vctx;
    if (!t_pa16) (void)posix_memalign((void **)&t_pa16, 64, (size_t)I16_MC * (I16_KC / 2) * sizeof(int32_t));
    if (!t_pb16) (void)posix_memalign((void **)&t_pb16, 64, (size_t)I16_NC * (I16_KC / 2) * sizeof(int32_t));
    for (size_t t = begin; t < end; t++) {
        int ti = (int)(t / (size_t)g->n_ntiles);
        int tj = (int)(t % (size_t)g->n_ntiles);
        int i0 = ti * I16_MC, j0 = tj * I16_NC;
        int mc = (g->M - i0 < I16_MC) ? (g->M - i0) : I16_MC;
        int nc = (g->N - j0 < I16_NC) ? (g->N - j0) : I16_NC;
        for (int p0 = 0; p0 < g->K; p0 += I16_KC) {
            int kc = (g->K - p0 < I16_KC) ? (g->K - p0) : I16_KC;
            int k2 = kc / 2;
            pack_A_i16(mc, kc, g->A + (size_t)i0 * g->K + p0, g->K, t_pa16);
            pack_B_i16(kc, nc, g->B + (size_t)p0 * g->N + j0, g->N, t_pb16);
            int do_acc = (p0 > 0) || g->accum;
            for (int jr = 0; jr < nc; jr += I16_NR) {
                int nr = (nc - jr < I16_NR) ? (nc - jr) : I16_NR;
                const int32_t *pb = t_pb16 + (size_t)(jr / I16_NR) * (size_t)k2 * I16_NR;
                for (int ir = 0; ir < mc; ir += I16_MR) {
                    int mr = (mc - ir < I16_MR) ? (mc - ir) : I16_MR;
                    const int32_t *pa = t_pa16 + (size_t)(ir / I16_MR) * (size_t)k2 * I16_MR;
                    uk_vnni_i16_8x32(k2, pa, pb, g->C + (size_t)(i0 + ir) * g->N + (j0 + jr), g->N, mr, nr, do_acc);
                }
            }
        }
    }
}

static void run_i16_gemm(ood_cpu_pool_t *pool, int M, int N, int K,
                         const int16_t *A, const int16_t *B, int32_t *C, int accum) {
    int n_mtiles = (M + I16_MC - 1) / I16_MC;
    int n_ntiles = (N + I16_NC - 1) / I16_NC;
    i16_gemm_ctx_t ctx = { M, N, K, A, B, C, n_ntiles, accum };
    ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 1, .expected_skew = 0 };
    ood_cpu_parallel_for(pool, (size_t)n_mtiles * (size_t)n_ntiles, &dopts, i16_tile_worker, &ctx);
}

/* Split FP32 into Dual-INT16 (hi16, lo16) with 24-bit fixed-point mantissa (exact FP32 density: 2x16=32 bits)
 * Scale factor: S = 1 / 128.0 per hi-unit (max_val <= 1.0 -> hi in [-1024, 1024], lo in [-2048, 2047] so K=1024 never overflows int32!) */
static void split_fp32_to_dual_i16(const float *src, int16_t *hi, int16_t *lo, size_t n,
                                   double *out_scale_hi, double *out_scale_lo) {
    /* Q11 hi (step 2^-11) + Q22 lo (step 2^-22):
     * |hi| <= 1024, |lo| <= 1024 => sum_{k=1..1024} 1024*1024 = 1.07e9 < INT32_MAX (2.14e9), ZERO overflow!
     * Total linear precision: 22 fractional bits (~23 bits signed, matching FP32 mantissa!) */
    const double S_HI = 2048.0;   /* 2^11 */
    const double S_LO = 2048.0;   /* 2^11 sub-step -> total 2^22 */
    *out_scale_hi = 1.0 / S_HI;
    *out_scale_lo = 1.0 / (S_HI * S_LO);
    for (size_t i = 0; i < n; i++) {
        double v = (double)src[i];
        double q_hi = round(v * S_HI);
        double rem  = v - q_hi / S_HI;
        double q_lo = round(rem * (S_HI * S_LO));
        hi[i] = (int16_t)q_hi;
        lo[i] = (int16_t)q_lo;
    }
}

static void bench_shape(ood_cpu_pool_t *pool, int M, int N, int K, int iters) {
    size_t szA = (size_t)M * K, szB = (size_t)K * N, szC = (size_t)M * N;
    float *Af = aligned_alloc(64, (szA * 4 + 63) & ~63ULL);
    float *Bf = aligned_alloc(64, (szB * 4 + 63) & ~63ULL);
    float *Cf = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);
    float *C_dual = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);
    float *C_i16f = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);

    int16_t *A_hi = aligned_alloc(64, (szA * 2 + 63) & ~63ULL);
    int16_t *A_lo = aligned_alloc(64, (szA * 2 + 63) & ~63ULL);
    int16_t *B_hi = aligned_alloc(64, (szB * 2 + 63) & ~63ULL);
    int16_t *B_lo = aligned_alloc(64, (szB * 2 + 63) & ~63ULL);
    int32_t *C_hh = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);
    int32_t *C_hl = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);

    uint32_t x = 0x12345678u;
    for (size_t i = 0; i < szA; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; Af[i] = ((float)(x & 0xFFFFu) / 65536.0f) - 0.5f; }
    for (size_t i = 0; i < szB; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; Bf[i] = ((float)(x & 0xFFFFu) / 65536.0f) - 0.5f; }

    double shi, slo;
    split_fp32_to_dual_i16(Af, A_hi, A_lo, szA, &shi, &slo);
    split_fp32_to_dual_i16(Bf, B_hi, B_lo, szB, &shi, &slo);

    double flops = 2.0 * (double)M * (double)N * (double)K;

    /* 1. FP32 AVX-512 FMA baseline */
    ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, M, N, K, 1.0f, Af, K, Bf, N, 0.0f, Cf, N);
    double t0 = now_ms();
    for (int it = 0; it < iters; it++)
        ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, M, N, K, 1.0f, Af, K, Bf, N, 0.0f, Cf, N);
    double dt_fp32 = (now_ms() - t0) / iters;

    /* 2. Pure INT16xINT16->INT32 VNNI (1 pass) */
    run_i16_gemm(pool, M, N, K, A_hi, B_hi, C_hh, 0);
    t0 = now_ms();
    for (int it = 0; it < iters; it++)
        run_i16_gemm(pool, M, N, K, A_hi, B_hi, C_hh, 0);
    double dt_i16 = (now_ms() - t0) / iters;
    double err_i16 = 0.0;
    for (size_t i = 0; i < szC; i++) {
        C_i16f[i] = (float)((double)C_hh[i] * shi * shi);
        double e = fabs((double)C_i16f[i] - (double)Cf[i]);
        if (e > err_i16) err_i16 = e;
    }

    /* 3. Asymmetric Dual-INT16(A) x INT16(B) (2 passes: A_hi*B_hi + A_lo*B_hi) */
    t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        run_i16_gemm(pool, M, N, K, A_hi, B_hi, C_hh, 0);
        run_i16_gemm(pool, M, N, K, A_lo, B_hi, C_hl, 0);
    }
    double dt_asym = (now_ms() - t0) / iters;

    /* 4. Full Dual-INT16 x Dual-INT16 (3 passes: hh + hl + lh, full 32-bit density!) */
    t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        run_i16_gemm(pool, M, N, K, A_hi, B_hi, C_hh, 0);
        run_i16_gemm(pool, M, N, K, A_hi, B_lo, C_hl, 0);
        run_i16_gemm(pool, M, N, K, A_lo, B_hi, C_hl, 1);
    }
    double dt_dual = (now_ms() - t0) / iters;
    double err_dual = 0.0;
    for (size_t i = 0; i < szC; i++) {
        C_dual[i] = (float)((double)C_hh[i] * (shi * shi) + (double)C_hl[i] * (shi * slo));
        double e = fabs((double)C_dual[i] - (double)Cf[i]);
        if (e > err_dual) err_dual = e;
    }

    printf("\n=== Shape %dx%dx%d (2-Core Xeon 6985P-C AVX-512 VNNI) ===\n", M, N, K);
    printf("  1. FP32 AVX-512 FMA              : %6.2f ms | %6.1f GFLOPS (1.00x) | ref\n",
           dt_fp32, flops / (dt_fp32 * 1e6));
    printf("  2. Pure INT16 VNNI (1-pass)      : %6.2f ms | %6.1f GOPS   (%.2fx) | max_err=%.2e\n",
           dt_i16, flops / (dt_i16 * 1e6), dt_fp32 / dt_i16, err_i16);
    printf("  3. Dual-I16(A) x I16(B) (2-pass) : %6.2f ms | %6.1f GOPS   (%.2fx) | (32b act x 16b wt)\n",
           dt_asym, flops / (dt_asym * 1e6), dt_fp32 / dt_asym);
    printf("  4. Dual-I16 x Dual-I16  (3-pass) : %6.2f ms | %6.1f GOPS   (%.2fx) | max_err=%.2e\n",
           dt_dual, flops / (dt_dual * 1e6), dt_fp32 / dt_dual, err_dual);

    free(Af); free(Bf); free(Cf); free(C_dual); free(C_i16f);
    free(A_hi); free(A_lo); free(B_hi); free(B_lo); free(C_hh); free(C_hl);
}

int main(void) {
    ood_cpu_config_t cfg = { .num_threads = 0, .deque_capacity = 1024, .spin_iters = 4000 };
    ood_cpu_pool_t *pool = ood_cpu_create(&cfg);
    bench_shape(pool, 1024, 1024, 1024, 5);
    bench_shape(pool,  512,  512,  512, 10);
    ood_cpu_destroy(pool);
    return 0;
}
