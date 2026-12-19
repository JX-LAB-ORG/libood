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

/* ============================================================================
 * 1. AVX-512 INT8 VNNI (_mm512_dpbusd_epi32): u8 x i8 -> i32
 *    1 instruction = 16 lanes x 4 MACs = 64 MACs = 128 OPs (4x FP32 FMA!)
 *    Exact signed i8 x i8 via a_u8 = a_i8 ^ 0x80 (= a_i8 + 128), subtracting
 *    128 * sum_k(B[k, j]) once at epilogue.
 * ============================================================================ */
#define I8_MR 8
#define I8_NR 32
#define I8_KC 256
#define I8_MC 64
#define I8_NC 256

static void pack_A_u8(int mc, int kc, const int8_t *A, int lda, int32_t *packA) {
    int k4 = kc / 4;
    for (int i = 0; i < mc; i += I8_MR) {
        int mr = (mc - i < I8_MR) ? (mc - i) : I8_MR;
        int32_t *dst = packA + (size_t)(i / I8_MR) * (size_t)k4 * I8_MR;
        for (int p = 0; p < k4; p++) {
            for (int r = 0; r < mr; r++) {
                const uint8_t *ap = (const uint8_t *)(A + (size_t)(i + r) * lda + 4 * p);
                uint32_t quad = ((uint32_t)(ap[0] ^ 0x80u)) |
                                ((uint32_t)(ap[1] ^ 0x80u) << 8) |
                                ((uint32_t)(ap[2] ^ 0x80u) << 16) |
                                ((uint32_t)(ap[3] ^ 0x80u) << 24);
                dst[r] = (int32_t)quad;
            }
            for (int r = mr; r < I8_MR; r++) dst[r] = 0;
            dst += I8_MR;
        }
    }
}

static void pack_B_i8(int kc, int nc, const int8_t *B, int ldb, int32_t *packB, int32_t *colsum) {
    int k4 = kc / 4;
    memset(colsum, 0, (size_t)nc * sizeof(int32_t));
    for (int j = 0; j < nc; j += I8_NR) {
        int nr = (nc - j < I8_NR) ? (nc - j) : I8_NR;
        int32_t *dst = packB + (size_t)(j / I8_NR) * (size_t)k4 * I8_NR;
        for (int p = 0; p < k4; p++) {
            const int8_t *b0 = B + (size_t)(4 * p + 0) * ldb + j;
            const int8_t *b1 = B + (size_t)(4 * p + 1) * ldb + j;
            const int8_t *b2 = B + (size_t)(4 * p + 2) * ldb + j;
            const int8_t *b3 = B + (size_t)(4 * p + 3) * ldb + j;
            for (int c = 0; c < nr; c++) {
                colsum[j + c] += (int32_t)b0[c] + (int32_t)b1[c] + (int32_t)b2[c] + (int32_t)b3[c];
                uint32_t quad = ((uint32_t)(uint8_t)b0[c]) |
                                ((uint32_t)(uint8_t)b1[c] << 8) |
                                ((uint32_t)(uint8_t)b2[c] << 16) |
                                ((uint32_t)(uint8_t)b3[c] << 24);
                dst[c] = (int32_t)quad;
            }
            for (int c = nr; c < I8_NR; c++) dst[c] = 0;
            dst += I8_NR;
        }
    }
    for (int c = 0; c < nc; c++) colsum[c] *= 128;
}

static void uk_vnni_i8_8x32(int k4, const int32_t *pa, const int32_t *pb,
                            const int32_t *cs, int32_t *C, int ldc, int mr, int nr, int accum) {
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
    __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512();
    __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512();
    __m512i c60 = _mm512_setzero_si512(), c61 = _mm512_setzero_si512();
    __m512i c70 = _mm512_setzero_si512(), c71 = _mm512_setzero_si512();

    for (int p = 0; p < k4; p++) {
        __m512i b0 = _mm512_loadu_si512((const void *)pb);
        __m512i b1 = _mm512_loadu_si512((const void *)(pb + 16));
        __m512i a;
        a = _mm512_set1_epi32(pa[0]); c00 = _mm512_dpbusd_epi32(c00, a, b0); c01 = _mm512_dpbusd_epi32(c01, a, b1);
        a = _mm512_set1_epi32(pa[1]); c10 = _mm512_dpbusd_epi32(c10, a, b0); c11 = _mm512_dpbusd_epi32(c11, a, b1);
        a = _mm512_set1_epi32(pa[2]); c20 = _mm512_dpbusd_epi32(c20, a, b0); c21 = _mm512_dpbusd_epi32(c21, a, b1);
        a = _mm512_set1_epi32(pa[3]); c30 = _mm512_dpbusd_epi32(c30, a, b0); c31 = _mm512_dpbusd_epi32(c31, a, b1);
        a = _mm512_set1_epi32(pa[4]); c40 = _mm512_dpbusd_epi32(c40, a, b0); c41 = _mm512_dpbusd_epi32(c41, a, b1);
        a = _mm512_set1_epi32(pa[5]); c50 = _mm512_dpbusd_epi32(c50, a, b0); c51 = _mm512_dpbusd_epi32(c51, a, b1);
        a = _mm512_set1_epi32(pa[6]); c60 = _mm512_dpbusd_epi32(c60, a, b0); c61 = _mm512_dpbusd_epi32(c61, a, b1);
        a = _mm512_set1_epi32(pa[7]); c70 = _mm512_dpbusd_epi32(c70, a, b0); c71 = _mm512_dpbusd_epi32(c71, a, b1);
        pa += I8_MR;
        pb += I8_NR;
    }

    __m512i acc[8][2] = {
        {c00, c01}, {c10, c11}, {c20, c21}, {c30, c31},
        {c40, c41}, {c50, c51}, {c60, c61}, {c70, c71}
    };
    if (nr == I8_NR) {
        __m512i cs0 = _mm512_loadu_si512((const void *)cs);
        __m512i cs1 = _mm512_loadu_si512((const void *)(cs + 16));
        for (int r = 0; r < mr; r++) {
            int32_t *cr = C + (size_t)r * ldc;
            __m512i v0 = _mm512_sub_epi32(acc[r][0], cs0);
            __m512i v1 = _mm512_sub_epi32(acc[r][1], cs1);
            if (accum) {
                v0 = _mm512_add_epi32(_mm512_loadu_si512((const void *)cr), v0);
                v1 = _mm512_add_epi32(_mm512_loadu_si512((const void *)(cr + 16)), v1);
            }
            _mm512_storeu_si512((void *)cr, v0);
            _mm512_storeu_si512((void *)(cr + 16), v1);
        }
    }
}

typedef struct {
    int M, N, K;
    const int8_t *A, *B;
    int32_t *C;
    int n_ntiles;
    int accum;
} i8_gemm_ctx_t;

static _Thread_local int32_t *t_pa8 = NULL;
static _Thread_local int32_t *t_pb8 = NULL;
static _Thread_local int32_t *t_cs8 = NULL;

static void i8_tile_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    i8_gemm_ctx_t *g = (i8_gemm_ctx_t *)vctx;
    if (!t_pa8) (void)posix_memalign((void **)&t_pa8, 64, (size_t)I8_MC * (I8_KC / 4) * sizeof(int32_t));
    if (!t_pb8) (void)posix_memalign((void **)&t_pb8, 64, (size_t)I8_NC * (I8_KC / 4) * sizeof(int32_t));
    if (!t_cs8) (void)posix_memalign((void **)&t_cs8, 64, (size_t)I8_NC * sizeof(int32_t));
    for (size_t t = begin; t < end; t++) {
        int ti = (int)(t / (size_t)g->n_ntiles);
        int tj = (int)(t % (size_t)g->n_ntiles);
        int i0 = ti * I8_MC, j0 = tj * I8_NC;
        int mc = (g->M - i0 < I8_MC) ? (g->M - i0) : I8_MC;
        int nc = (g->N - j0 < I8_NC) ? (g->N - j0) : I8_NC;
        for (int p0 = 0; p0 < g->K; p0 += I8_KC) {
            int kc = (g->K - p0 < I8_KC) ? (g->K - p0) : I8_KC;
            int k4 = kc / 4;
            pack_A_u8(mc, kc, g->A + (size_t)i0 * g->K + p0, g->K, t_pa8);
            pack_B_i8(kc, nc, g->B + (size_t)p0 * g->N + j0, g->N, t_pb8, t_cs8);
            int do_acc = (p0 > 0) || g->accum;
            for (int jr = 0; jr < nc; jr += I8_NR) {
                int nr = (nc - jr < I8_NR) ? (nc - jr) : I8_NR;
                const int32_t *pb = t_pb8 + (size_t)(jr / I8_NR) * (size_t)k4 * I8_NR;
                for (int ir = 0; ir < mc; ir += I8_MR) {
                    int mr = (mc - ir < I8_MR) ? (mc - ir) : I8_MR;
                    const int32_t *pa = t_pa8 + (size_t)(ir / I8_MR) * (size_t)k4 * I8_MR;
                    uk_vnni_i8_8x32(k4, pa, pb, t_cs8 + jr,
                                    g->C + (size_t)(i0 + ir) * g->N + (j0 + jr), g->N, mr, nr, do_acc);
                }
            }
        }
    }
}

static void run_i8_gemm(ood_cpu_pool_t *pool, int M, int N, int K,
                        const int8_t *A, const int8_t *B, int32_t *C, int accum) {
    int n_mtiles = (M + I8_MC - 1) / I8_MC;
    int n_ntiles = (N + I8_NC - 1) / I8_NC;
    i8_gemm_ctx_t ctx = { M, N, K, A, B, C, n_ntiles, accum };
    ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 1, .expected_skew = 0 };
    ood_cpu_parallel_for(pool, (size_t)n_mtiles * (size_t)n_ntiles, &dopts, i8_tile_worker, &ctx);
}

/* ============================================================================
 * 2. AVX-512 BF16 (_mm512_dpbf16_ps): bf16 x bf16 -> fp32
 *    1 instruction = 16 lanes x 2 MACs = 32 MACs = 64 OPs (2x FP32 FMA!)
 * ============================================================================ */
#define BF_MR 8
#define BF_NR 32
#define BF_KC 256
#define BF_MC 64
#define BF_NC 256

static inline uint16_t fp32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void pack_A_bf16(int mc, int kc, const uint16_t *A, int lda, uint32_t *packA) {
    int k2 = kc / 2;
    for (int i = 0; i < mc; i += BF_MR) {
        int mr = (mc - i < BF_MR) ? (mc - i) : BF_MR;
        uint32_t *dst = packA + (size_t)(i / BF_MR) * (size_t)k2 * BF_MR;
        for (int p = 0; p < k2; p++) {
            for (int r = 0; r < mr; r++) {
                const uint16_t *ap = A + (size_t)(i + r) * lda + 2 * p;
                dst[r] = (uint32_t)ap[0] | ((uint32_t)ap[1] << 16);
            }
            for (int r = mr; r < BF_MR; r++) dst[r] = 0;
            dst += BF_MR;
        }
    }
}

static void pack_B_bf16(int kc, int nc, const uint16_t *B, int ldb, uint32_t *packB) {
    int k2 = kc / 2;
    for (int j = 0; j < nc; j += BF_NR) {
        int nr = (nc - j < BF_NR) ? (nc - j) : BF_NR;
        uint32_t *dst = packB + (size_t)(j / BF_NR) * (size_t)k2 * BF_NR;
        for (int p = 0; p < k2; p++) {
            const uint16_t *b0 = B + (size_t)(2 * p + 0) * ldb + j;
            const uint16_t *b1 = B + (size_t)(2 * p + 1) * ldb + j;
            for (int c = 0; c < nr; c++) {
                dst[c] = (uint32_t)b0[c] | ((uint32_t)b1[c] << 16);
            }
            for (int c = nr; c < BF_NR; c++) dst[c] = 0;
            dst += BF_NR;
        }
    }
}

static void uk_bf16_8x32(int k2, const uint32_t *pa, const uint32_t *pb,
                         float *C, int ldc, int mr, int nr, int accum) {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();

    for (int p = 0; p < k2; p++) {
        __m512bh b0 = (__m512bh)_mm512_loadu_si512((const void *)pb);
        __m512bh b1 = (__m512bh)_mm512_loadu_si512((const void *)(pb + 16));
        __m512bh a;
        a = (__m512bh)_mm512_set1_epi32((int)pa[0]); c00 = _mm512_dpbf16_ps(c00, a, b0); c01 = _mm512_dpbf16_ps(c01, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[1]); c10 = _mm512_dpbf16_ps(c10, a, b0); c11 = _mm512_dpbf16_ps(c11, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[2]); c20 = _mm512_dpbf16_ps(c20, a, b0); c21 = _mm512_dpbf16_ps(c21, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[3]); c30 = _mm512_dpbf16_ps(c30, a, b0); c31 = _mm512_dpbf16_ps(c31, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[4]); c40 = _mm512_dpbf16_ps(c40, a, b0); c41 = _mm512_dpbf16_ps(c41, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[5]); c50 = _mm512_dpbf16_ps(c50, a, b0); c51 = _mm512_dpbf16_ps(c51, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[6]); c60 = _mm512_dpbf16_ps(c60, a, b0); c61 = _mm512_dpbf16_ps(c61, a, b1);
        a = (__m512bh)_mm512_set1_epi32((int)pa[7]); c70 = _mm512_dpbf16_ps(c70, a, b0); c71 = _mm512_dpbf16_ps(c71, a, b1);
        pa += BF_MR;
        pb += BF_NR;
    }

    __m512 acc[8][2] = {
        {c00, c01}, {c10, c11}, {c20, c21}, {c30, c31},
        {c40, c41}, {c50, c51}, {c60, c61}, {c70, c71}
    };
    if (nr == BF_NR) {
        for (int r = 0; r < mr; r++) {
            float *cr = C + (size_t)r * ldc;
            if (accum) {
                acc[r][0] = _mm512_add_ps(_mm512_loadu_ps(cr), acc[r][0]);
                acc[r][1] = _mm512_add_ps(_mm512_loadu_ps(cr + 16), acc[r][1]);
            }
            _mm512_storeu_ps(cr, acc[r][0]);
            _mm512_storeu_ps(cr + 16, acc[r][1]);
        }
    }
}

typedef struct {
    int M, N, K;
    const uint16_t *A, *B;
    float *C;
    int n_ntiles;
    int accum;
} bf16_gemm_ctx_t;

static _Thread_local uint32_t *t_pabf = NULL;
static _Thread_local uint32_t *t_pbbf = NULL;

static void bf16_tile_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    bf16_gemm_ctx_t *g = (bf16_gemm_ctx_t *)vctx;
    if (!t_pabf) (void)posix_memalign((void **)&t_pabf, 64, (size_t)BF_MC * (BF_KC / 2) * sizeof(uint32_t));
    if (!t_pbbf) (void)posix_memalign((void **)&t_pbbf, 64, (size_t)BF_NC * (BF_KC / 2) * sizeof(uint32_t));
    for (size_t t = begin; t < end; t++) {
        int ti = (int)(t / (size_t)g->n_ntiles);
        int tj = (int)(t % (size_t)g->n_ntiles);
        int i0 = ti * BF_MC, j0 = tj * BF_NC;
        int mc = (g->M - i0 < BF_MC) ? (g->M - i0) : BF_MC;
        int nc = (g->N - j0 < BF_NC) ? (g->N - j0) : BF_NC;
        for (int p0 = 0; p0 < g->K; p0 += BF_KC) {
            int kc = (g->K - p0 < BF_KC) ? (g->K - p0) : BF_KC;
            int k2 = kc / 2;
            pack_A_bf16(mc, kc, g->A + (size_t)i0 * g->K + p0, g->K, t_pabf);
            pack_B_bf16(kc, nc, g->B + (size_t)p0 * g->N + j0, g->N, t_pbbf);
            int do_acc = (p0 > 0) || g->accum;
            for (int jr = 0; jr < nc; jr += BF_NR) {
                int nr = (nc - jr < BF_NR) ? (nc - jr) : BF_NR;
                const uint32_t *pb = t_pbbf + (size_t)(jr / BF_NR) * (size_t)k2 * BF_NR;
                for (int ir = 0; ir < mc; ir += BF_MR) {
                    int mr = (mc - ir < BF_MR) ? (mc - ir) : BF_MR;
                    const uint32_t *pa = t_pabf + (size_t)(ir / BF_MR) * (size_t)k2 * BF_MR;
                    uk_bf16_8x32(k2, pa, pb, g->C + (size_t)(i0 + ir) * g->N + (j0 + jr), g->N, mr, nr, do_acc);
                }
            }
        }
    }
}

static void run_bf16_gemm(ood_cpu_pool_t *pool, int M, int N, int K,
                          const uint16_t *A, const uint16_t *B, float *C, int accum) {
    int n_mtiles = (M + BF_MC - 1) / BF_MC;
    int n_ntiles = (N + BF_NC - 1) / BF_NC;
    bf16_gemm_ctx_t ctx = { M, N, K, A, B, C, n_ntiles, accum };
    ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 1, .expected_skew = 0 };
    ood_cpu_parallel_for(pool, (size_t)n_mtiles * (size_t)n_ntiles, &dopts, bf16_tile_worker, &ctx);
}

/* Split FP32 in [-0.5, 0.5] into Dual-INT8 (hi8, lo8):
 * S_HI = 128.0 -> hi in [-64, 64]
 * S_LO = 128.0 -> lo in [-64, 64] (total 14 fractional bits!) */
static void split_fp32_to_dual_i8(const float *src, int8_t *hi, int8_t *lo, size_t n,
                                  double *out_shi, double *out_slo) {
    const double S_HI = 128.0;
    const double S_LO = 128.0;
    *out_shi = 1.0 / S_HI;
    *out_slo = 1.0 / (S_HI * S_LO);
    for (size_t i = 0; i < n; i++) {
        double v = (double)src[i];
        double qh = round(v * S_HI);
        if (qh > 127.0) qh = 127.0;
        if (qh < -128.0) qh = -128.0;
        double rem = v - qh / S_HI;
        double ql = round(rem * (S_HI * S_LO));
        if (ql > 127.0) ql = 127.0;
        if (ql < -128.0) ql = -128.0;
        hi[i] = (int8_t)qh;
        lo[i] = (int8_t)ql;
    }
}

/* Split FP32 into Dual-BF16 (hi_bf16 + lo_bf16 = 32 bits, ~16-bit mantissa) */
static void split_fp32_to_dual_bf16(const float *src, uint16_t *hi, uint16_t *lo, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint16_t h = fp32_to_bf16_rne(src[i]);
        float rem = src[i] - bf16_to_fp32(h);
        uint16_t l = fp32_to_bf16_rne(rem);
        hi[i] = h;
        lo[i] = l;
    }
}

static void bench_shape(ood_cpu_pool_t *pool, int M, int N, int K, int iters) {
    size_t szA = (size_t)M * K, szB = (size_t)K * N, szC = (size_t)M * N;
    float *Af = aligned_alloc(64, (szA * 4 + 63) & ~63ULL);
    float *Bf = aligned_alloc(64, (szB * 4 + 63) & ~63ULL);
    float *Cf = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);
    float *C_bf = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);

    int8_t *A8_hi = aligned_alloc(64, (szA + 63) & ~63ULL);
    int8_t *A8_lo = aligned_alloc(64, (szA + 63) & ~63ULL);
    int8_t *B8_hi = aligned_alloc(64, (szB + 63) & ~63ULL);
    int8_t *B8_lo = aligned_alloc(64, (szB + 63) & ~63ULL);
    int32_t *C_hh = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);
    int32_t *C_hl = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);

    uint16_t *Abf_hi = aligned_alloc(64, (szA * 2 + 63) & ~63ULL);
    uint16_t *Abf_lo = aligned_alloc(64, (szA * 2 + 63) & ~63ULL);
    uint16_t *Bbf_hi = aligned_alloc(64, (szB * 2 + 63) & ~63ULL);
    uint16_t *Bbf_lo = aligned_alloc(64, (szB * 2 + 63) & ~63ULL);

    uint32_t x = 0x12345678u;
    for (size_t i = 0; i < szA; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; Af[i] = ((float)(x & 0xFFFFu) / 65536.0f) - 0.5f; }
    for (size_t i = 0; i < szB; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; Bf[i] = ((float)(x & 0xFFFFu) / 65536.0f) - 0.5f; }

    double shi, slo;
    split_fp32_to_dual_i8(Af, A8_hi, A8_lo, szA, &shi, &slo);
    split_fp32_to_dual_i8(Bf, B8_hi, B8_lo, szB, &shi, &slo);
    split_fp32_to_dual_bf16(Af, Abf_hi, Abf_lo, szA);
    split_fp32_to_dual_bf16(Bf, Bbf_hi, Bbf_lo, szB);

    double flops = 2.0 * (double)M * (double)N * (double)K;

    /* 1. FP32 AVX-512 FMA baseline */
    ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, M, N, K, 1.0f, Af, K, Bf, N, 0.0f, Cf, N);
    double t0 = now_ms();
    for (int it = 0; it < iters; it++)
        ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, M, N, K, 1.0f, Af, K, Bf, N, 0.0f, Cf, N);
    double dt_fp32 = (now_ms() - t0) / iters;

    /* 2. Pure BF16 (1-pass, _mm512_dpbf16_ps) */
    run_bf16_gemm(pool, M, N, K, Abf_hi, Bbf_hi, C_bf, 0);
    t0 = now_ms();
    for (int it = 0; it < iters; it++)
        run_bf16_gemm(pool, M, N, K, Abf_hi, Bbf_hi, C_bf, 0);
    double dt_bf16 = (now_ms() - t0) / iters;
    double err_bf16 = 0.0;
    for (size_t i = 0; i < szC; i++) {
        double e = fabs((double)C_bf[i] - (double)Cf[i]);
        if (e > err_bf16) err_bf16 = e;
    }

    /* 3. Dual-BF16 (3-pass, 32-bit density, fp32-class precision) */
    t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        run_bf16_gemm(pool, M, N, K, Abf_hi, Bbf_hi, C_bf, 0);
        run_bf16_gemm(pool, M, N, K, Abf_hi, Bbf_lo, C_bf, 1);
        run_bf16_gemm(pool, M, N, K, Abf_lo, Bbf_hi, C_bf, 1);
    }
    double dt_dbf16 = (now_ms() - t0) / iters;
    double err_dbf16 = 0.0;
    for (size_t i = 0; i < szC; i++) {
        double e = fabs((double)C_bf[i] - (double)Cf[i]);
        if (e > err_dbf16) err_dbf16 = e;
    }

    /* 4. Pure INT8 VNNI (1-pass, _mm512_dpbusd_epi32) */
    run_i8_gemm(pool, M, N, K, A8_hi, B8_hi, C_hh, 0);
    t0 = now_ms();
    for (int it = 0; it < iters; it++)
        run_i8_gemm(pool, M, N, K, A8_hi, B8_hi, C_hh, 0);
    double dt_i8 = (now_ms() - t0) / iters;
    double err_i8 = 0.0;
    for (size_t i = 0; i < szC; i++) {
        double v = (double)C_hh[i] * shi * shi;
        double e = fabs(v - (double)Cf[i]);
        if (e > err_i8) err_i8 = e;
    }

    /* 5. Dual-INT8(A) x INT8(B) (2-pass) */
    t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        run_i8_gemm(pool, M, N, K, A8_hi, B8_hi, C_hh, 0);
        run_i8_gemm(pool, M, N, K, A8_lo, B8_hi, C_hl, 0);
    }
    double dt_di8_2 = (now_ms() - t0) / iters;

    /* 6. Dual-INT8 x Dual-INT8 (3-pass, 16-bit density) */
    t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        run_i8_gemm(pool, M, N, K, A8_hi, B8_hi, C_hh, 0);
        run_i8_gemm(pool, M, N, K, A8_hi, B8_lo, C_hl, 0);
        run_i8_gemm(pool, M, N, K, A8_lo, B8_hi, C_hl, 1);
    }
    double dt_di8_3 = (now_ms() - t0) / iters;
    double err_di8_3 = 0.0;
    for (size_t i = 0; i < szC; i++) {
        double v = (double)C_hh[i] * (shi * shi) + (double)C_hl[i] * (shi * slo);
        double e = fabs(v - (double)Cf[i]);
        if (e > err_di8_3) err_di8_3 = e;
    }

    printf("\n=== Shape %dx%dx%d (iters=%d) ===\n", M, N, K, iters);
    printf("  1. FP32 AVX-512 FMA           : %6.2f ms | %7.1f GFLOPS | 1.00x | ref\n",
           dt_fp32, flops / (dt_fp32 * 1e6));
    printf("  2. Pure BF16 (1-pass)         : %6.2f ms | %7.1f GOPS   | %.2fx | max_err=%.2e\n",
           dt_bf16, flops / (dt_bf16 * 1e6), dt_fp32 / dt_bf16, err_bf16);
    printf("  3. Dual-BF16 (3-pass, 32b)    : %6.2f ms | %7.1f GOPS   | %.2fx | max_err=%.2e\n",
           dt_dbf16, flops / (dt_dbf16 * 1e6), dt_fp32 / dt_dbf16, err_dbf16);
    printf("  4. Pure INT8 VNNI (1-pass)    : %6.2f ms | %7.1f GOPS   | %.2fx | max_err=%.2e\n",
           dt_i8, flops / (dt_i8 * 1e6), dt_fp32 / dt_i8, err_i8);
    printf("  5. Dual-INT8(A)xI8(B) (2-pass): %6.2f ms | %7.1f GOPS   | %.2fx |\n",
           dt_di8_2, flops / (dt_di8_2 * 1e6), dt_fp32 / dt_di8_2);
    printf("  6. Dual-INT8 x Dual-I8 (3-p)  : %6.2f ms | %7.1f GOPS   | %.2fx | max_err=%.2e\n",
           dt_di8_3, flops / (dt_di8_3 * 1e6), dt_fp32 / dt_di8_3, err_di8_3);

    free(Af); free(Bf); free(Cf); free(C_bf);
    free(A8_hi); free(A8_lo); free(B8_hi); free(B8_lo); free(C_hh); free(C_hl);
    free(Abf_hi); free(Abf_lo); free(Bbf_hi); free(Bbf_lo);
}

int main(void) {
    ood_cpu_config_t cfg = { .num_threads = 0, .deque_capacity = 1024, .spin_iters = 4000 };
    ood_cpu_pool_t *pool = ood_cpu_create(&cfg);
    bench_shape(pool, 1024, 1024, 1024, 10);
    bench_shape(pool,  512,  512,  512, 40);
    ood_cpu_destroy(pool);
    return 0;
}
