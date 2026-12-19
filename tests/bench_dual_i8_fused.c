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

#define MR 8
#define NR 32
#define MC 64
#define NC 256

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

static void pack_A_u8(int mc, int K, const int8_t *A, int lda, int32_t *packA) {
    int k4 = K / 4;
    for (int i = 0; i < mc; i += MR) {
        int32_t *dst = packA + (size_t)(i / MR) * (size_t)k4 * MR;
        for (int p = 0; p < k4; p++) {
            for (int r = 0; r < MR; r++) {
                uint32_t q;
                memcpy(&q, A + (size_t)(i + r) * lda + 4 * p, 4);
                dst[r] = (int32_t)(q ^ 0x80808080u);
            }
            dst += MR;
        }
    }
}

static void pack_B_i8_full(int K, int N, const int8_t *B, int ldb, int32_t *packB, int32_t *colsum) {
    int k4 = K / 4;
    memset(colsum, 0, (size_t)N * sizeof(int32_t));
    for (int j = 0; j < N; j += NR) {
        int32_t *dst = packB + (size_t)(j / NR) * (size_t)k4 * NR;
        for (int p = 0; p < k4; p++) {
            const int8_t *b0 = B + (size_t)(4 * p + 0) * ldb + j;
            const int8_t *b1 = B + (size_t)(4 * p + 1) * ldb + j;
            const int8_t *b2 = B + (size_t)(4 * p + 2) * ldb + j;
            const int8_t *b3 = B + (size_t)(4 * p + 3) * ldb + j;
            for (int c = 0; c < NR; c++) {
                colsum[j + c] += (int32_t)b0[c] + (int32_t)b1[c] + (int32_t)b2[c] + (int32_t)b3[c];
                uint32_t quad = ((uint32_t)(uint8_t)b0[c]) |
                                ((uint32_t)(uint8_t)b1[c] << 8) |
                                ((uint32_t)(uint8_t)b2[c] << 16) |
                                ((uint32_t)(uint8_t)b3[c] << 24);
                dst[c] = (int32_t)quad;
            }
            dst += NR;
        }
    }
    for (int c = 0; c < N; c++) colsum[c] *= 128;
}

/* Raw 1-pass micro-kernel (accumulates into 16 ZMMs, stores to C_out or adds) */
static inline void uk_i8_raw_8x32(int k4, const int32_t *pa, const int32_t *pb,
                                  const int32_t *cs, int32_t *C, int ldc, int accum) {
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
        pa += MR; pb += NR;
    }
    __m512i acc[8][2] = {{c00,c01},{c10,c11},{c20,c21},{c30,c31},{c40,c41},{c50,c51},{c60,c61},{c70,c71}};
    __m512i cs0 = _mm512_loadu_si512((const void *)cs);
    __m512i cs1 = _mm512_loadu_si512((const void *)(cs + 16));
    for (int r = 0; r < MR; r++) {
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

/* ============================================================================
 * FUSED Single-Core Causal 3-Pass Dual-INT8 8x32 Micro-Kernel:
 *   Computes hh = A_hi*B_hi, hl = A_hi*B_lo + A_lo*B_hi entirely inside L1/regs,
 *   fuses C_f32 = hh * s_hh + hl * s_hl in AVX-512 registers, writes C ONCE!
 *   Zero intermediate RAM buffers, zero cross-core barriers, zero cache bounce!
 * ============================================================================ */
static void uk_dual_i8_fused_8x32(
    int k4,
    const int32_t *pa_hi, const int32_t *pa_lo,
    const int32_t *pb_hi, const int32_t *pb_lo,
    const int32_t *cs_hi, const int32_t *cs_lo,
    float s_hh, float s_hl,
    float *C, int ldc
) {
    /* Pass 1: hh = A_hi * B_hi */
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
    __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512();
    __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512();
    __m512i c60 = _mm512_setzero_si512(), c61 = _mm512_setzero_si512();
    __m512i c70 = _mm512_setzero_si512(), c71 = _mm512_setzero_si512();

    const int32_t *pa = pa_hi, *pb = pb_hi;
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
        pa += MR; pb += NR;
    }

    /* Keep 1KB hh tile hot on stack in L1D */
    __m512i cs_h0 = _mm512_loadu_si512((const void *)cs_hi);
    __m512i cs_h1 = _mm512_loadu_si512((const void *)(cs_hi + 16));
    __m512i hh_buf[8][2];
    hh_buf[0][0] = _mm512_sub_epi32(c00, cs_h0); hh_buf[0][1] = _mm512_sub_epi32(c01, cs_h1);
    hh_buf[1][0] = _mm512_sub_epi32(c10, cs_h0); hh_buf[1][1] = _mm512_sub_epi32(c11, cs_h1);
    hh_buf[2][0] = _mm512_sub_epi32(c20, cs_h0); hh_buf[2][1] = _mm512_sub_epi32(c21, cs_h1);
    hh_buf[3][0] = _mm512_sub_epi32(c30, cs_h0); hh_buf[3][1] = _mm512_sub_epi32(c31, cs_h1);
    hh_buf[4][0] = _mm512_sub_epi32(c40, cs_h0); hh_buf[4][1] = _mm512_sub_epi32(c41, cs_h1);
    hh_buf[5][0] = _mm512_sub_epi32(c50, cs_h0); hh_buf[5][1] = _mm512_sub_epi32(c51, cs_h1);
    hh_buf[6][0] = _mm512_sub_epi32(c60, cs_h0); hh_buf[6][1] = _mm512_sub_epi32(c61, cs_h1);
    hh_buf[7][0] = _mm512_sub_epi32(c70, cs_h0); hh_buf[7][1] = _mm512_sub_epi32(c71, cs_h1);

    /* Pass 2 + Pass 3 accumulated directly into the SAME 16 ZMM registers!
     * First: A_lo * B_hi (reuses hot pb_hi in L1/L2!) */
    c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = _mm512_setzero_si512();
    c40 = c41 = c50 = c51 = c60 = c61 = c70 = c71 = _mm512_setzero_si512();
    pa = pa_lo; pb = pb_hi;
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
        pa += MR; pb += NR;
    }

    /* Next: A_hi * B_lo (accumulates straight on top of c00..c71!) */
    pa = pa_hi; pb = pb_lo;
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
        pa += MR; pb += NR;
    }

    __m512i hl[8][2] = {{c00,c01},{c10,c11},{c20,c21},{c30,c31},{c40,c41},{c50,c51},{c60,c61},{c70,c71}};
    __m512i cs_both0 = _mm512_add_epi32(cs_h0, _mm512_loadu_si512((const void *)cs_lo));
    __m512i cs_both1 = _mm512_add_epi32(cs_h1, _mm512_loadu_si512((const void *)(cs_lo + 16)));
    __m512 vs_hh = _mm512_set1_ps(s_hh);
    __m512 vs_hl = _mm512_set1_ps(s_hl);

    for (int r = 0; r < MR; r++) {
        float *cr = C + (size_t)r * ldc;
        __m512 f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(hl[r][0], cs_both0)), vs_hl,
                                    _mm512_mul_ps(_mm512_cvtepi32_ps(hh_buf[r][0]), vs_hh));
        __m512 f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(hl[r][1], cs_both1)), vs_hl,
                                    _mm512_mul_ps(_mm512_cvtepi32_ps(hh_buf[r][1]), vs_hh));
        _mm512_storeu_ps(cr, f0);
        _mm512_storeu_ps(cr + 16, f1);
    }
}

/* Unfused worker (1 pass per dispatch) */
typedef struct {
    int M, N, K;
    const int8_t *A;
    const int32_t *packB;
    const int32_t *colsum;
    int32_t *C;
    int n_ntiles, accum;
} unfused_ctx_t;

static _Thread_local int32_t *t_pa_hi = NULL;
static _Thread_local int32_t *t_pa_lo = NULL;

static void unfused_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    unfused_ctx_t *g = (unfused_ctx_t *)vctx;
    int k4 = g->K / 4;
    if (!t_pa_hi) (void)posix_memalign((void **)&t_pa_hi, 64, (size_t)MC * (size_t)k4 * sizeof(int32_t));
    for (size_t t = begin; t < end; t++) {
        int ti = (int)(t / (size_t)g->n_ntiles);
        int tj = (int)(t % (size_t)g->n_ntiles);
        int i0 = ti * MC, j0 = tj * NC;
        pack_A_u8(MC, g->K, g->A + (size_t)i0 * g->K, g->K, t_pa_hi);
        for (int jr = 0; jr < NC; jr += NR) {
            const int32_t *pb = g->packB + (size_t)((j0 + jr) / NR) * (size_t)k4 * NR;
            for (int ir = 0; ir < MC; ir += MR) {
                const int32_t *pa = t_pa_hi + (size_t)(ir / MR) * (size_t)k4 * MR;
                uk_i8_raw_8x32(k4, pa, pb, g->colsum + j0 + jr,
                               g->C + (size_t)(i0 + ir) * g->N + (j0 + jr), g->N, g->accum);
            }
        }
    }
}

/* Fused worker (all 3 passes + merge inside ONE single-core causal tile!) */
typedef struct {
    int M, N, K;
    const int8_t *A_hi, *A_lo;
    const int32_t *pB_hi, *pB_lo;
    const int32_t *cs_hi, *cs_lo;
    float s_hh, s_hl;
    float *C;
    int n_ntiles;
} fused_ctx_t;

static void fused_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    fused_ctx_t *g = (fused_ctx_t *)vctx;
    int k4 = g->K / 4;
    if (!t_pa_hi) (void)posix_memalign((void **)&t_pa_hi, 64, (size_t)MC * (size_t)k4 * sizeof(int32_t));
    if (!t_pa_lo) (void)posix_memalign((void **)&t_pa_lo, 64, (size_t)MC * (size_t)k4 * sizeof(int32_t));
    for (size_t t = begin; t < end; t++) {
        int ti = (int)(t / (size_t)g->n_ntiles);
        int tj = (int)(t % (size_t)g->n_ntiles);
        int i0 = ti * MC, j0 = tj * NC;
        /* Pack A_hi and A_lo ONCE for this tile */
        pack_A_u8(MC, g->K, g->A_hi + (size_t)i0 * g->K, g->K, t_pa_hi);
        pack_A_u8(MC, g->K, g->A_lo + (size_t)i0 * g->K, g->K, t_pa_lo);
        for (int jr = 0; jr < NC; jr += NR) {
            size_t b_off = (size_t)((j0 + jr) / NR) * (size_t)k4 * NR;
            const int32_t *pb_hi = g->pB_hi + b_off;
            const int32_t *pb_lo = g->pB_lo + b_off;
            const int32_t *cs_hi = g->cs_hi + j0 + jr;
            const int32_t *cs_lo = g->cs_lo + j0 + jr;
            for (int ir = 0; ir < MC; ir += MR) {
                size_t a_off = (size_t)(ir / MR) * (size_t)k4 * MR;
                uk_dual_i8_fused_8x32(k4, t_pa_hi + a_off, t_pa_lo + a_off,
                                      pb_hi, pb_lo, cs_hi, cs_lo,
                                      g->s_hh, g->s_hl,
                                      g->C + (size_t)(i0 + ir) * g->N + (j0 + jr), g->N);
            }
        }
    }
}

static void bench_shape(ood_cpu_pool_t *pool, int M, int N, int K, int iters) {
    size_t szA = (size_t)M * K, szB = (size_t)K * N, szC = (size_t)M * N;
    float *Af = aligned_alloc(64, (szA * 4 + 63) & ~63ULL);
    float *Bf = aligned_alloc(64, (szB * 4 + 63) & ~63ULL);
    float *Cf = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);
    float *C_unf = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);
    float *C_fus = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);

    int8_t *A_hi = aligned_alloc(64, (szA + 63) & ~63ULL);
    int8_t *A_lo = aligned_alloc(64, (szA + 63) & ~63ULL);
    int8_t *B_hi = aligned_alloc(64, (szB + 63) & ~63ULL);
    int8_t *B_lo = aligned_alloc(64, (szB + 63) & ~63ULL);
    int32_t *pB_hi = aligned_alloc(64, (szB + 63) & ~63ULL);
    int32_t *pB_lo = aligned_alloc(64, (szB + 63) & ~63ULL);
    int32_t *cs_hi = aligned_alloc(64, ((size_t)N * 4 + 63) & ~63ULL);
    int32_t *cs_lo = aligned_alloc(64, ((size_t)N * 4 + 63) & ~63ULL);
    int32_t *C_hh = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);
    int32_t *C_hl = aligned_alloc(64, (szC * 4 + 63) & ~63ULL);

    uint32_t x = 0x12345678u;
    for (size_t i = 0; i < szA; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; Af[i] = ((float)(x & 0xFFFFu) / 65536.0f) - 0.5f; }
    for (size_t i = 0; i < szB; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; Bf[i] = ((float)(x & 0xFFFFu) / 65536.0f) - 0.5f; }

    double shi, slo;
    split_fp32_to_dual_i8(Af, A_hi, A_lo, szA, &shi, &slo);
    split_fp32_to_dual_i8(Bf, B_hi, B_lo, szB, &shi, &slo);
    pack_B_i8_full(K, N, B_hi, N, pB_hi, cs_hi);
    pack_B_i8_full(K, N, B_lo, N, pB_lo, cs_lo);

    float s_hh = (float)(shi * shi);
    float s_hl = (float)(shi * slo);
    double flops = 2.0 * (double)M * (double)N * (double)K;
    ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 1, .expected_skew = 0 };
    size_t ntiles = (size_t)(M / MC) * (size_t)(N / NC);

    /* 1. FP32 AVX-512 FMA baseline */
    ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, M, N, K, 1.0f, Af, K, Bf, N, 0.0f, Cf, N);
    double t0 = now_ms();
    for (int it = 0; it < iters; it++)
        ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, M, N, K, 1.0f, Af, K, Bf, N, 0.0f, Cf, N);
    double dt_fp32 = (now_ms() - t0) / iters;

    /* 2. Unfused 3-pass Dual-INT8 (3 barriers + RAM C_hh/C_hl + merge) */
    unfused_ctx_t u1 = { M, N, K, A_hi, pB_hi, cs_hi, C_hh, N / NC, 0 };
    unfused_ctx_t u2 = { M, N, K, A_hi, pB_lo, cs_lo, C_hl, N / NC, 0 };
    unfused_ctx_t u3 = { M, N, K, A_lo, pB_hi, cs_hi, C_hl, N / NC, 1 };
    ood_cpu_parallel_for(pool, ntiles, &dopts, unfused_worker, &u1);
    t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        ood_cpu_parallel_for(pool, ntiles, &dopts, unfused_worker, &u1);
        ood_cpu_parallel_for(pool, ntiles, &dopts, unfused_worker, &u2);
        ood_cpu_parallel_for(pool, ntiles, &dopts, unfused_worker, &u3);
        for (size_t i = 0; i < szC; i++)
            C_unf[i] = (float)C_hh[i] * s_hh + (float)C_hl[i] * s_hl;
    }
    double dt_unf = (now_ms() - t0) / iters;

    /* 3. Fused Single-Core Causal Tile Dual-INT8 (1 dispatch, 0 mid-barriers, 0 C_hh/C_hl RAM!) */
    fused_ctx_t fctx = { M, N, K, A_hi, A_lo, pB_hi, pB_lo, cs_hi, cs_lo, s_hh, s_hl, C_fus, N / NC };
    ood_cpu_parallel_for(pool, ntiles, &dopts, fused_worker, &fctx);
    t0 = now_ms();
    for (int it = 0; it < iters; it++)
        ood_cpu_parallel_for(pool, ntiles, &dopts, fused_worker, &fctx);
    double dt_fus = (now_ms() - t0) / iters;

    double diff_uf = 0.0, err_fp32 = 0.0;
    for (size_t i = 0; i < szC; i++) {
        double d = fabs((double)C_fus[i] - (double)C_unf[i]);
        if (d > diff_uf) diff_uf = d;
        double e = fabs((double)C_fus[i] - (double)Cf[i]);
        if (e > err_fp32) err_fp32 = e;
    }

    printf("\n=== Shape %dx%dx%d (Prepacked B, iters=%d) ===\n", M, N, K, iters);
    printf("  1. FP32 AVX-512 FMA               : %5.2f ms | %6.1f GFLOPS | 1.00x\n",
           dt_fp32, flops / (dt_fp32 * 1e6));
    printf("  2. Dual-I8 Unfused (3 barriers)   : %5.2f ms | %6.1f GOPS   | %.2fx\n",
           dt_unf, flops / (dt_unf * 1e6), dt_fp32 / dt_unf);
    printf("  3. Dual-I8 Fused Causal Tile (1x) : %5.2f ms | %6.1f GOPS   | %.2fx (vs Unfused: %.2fx)\n",
           dt_fus, flops / (dt_fus * 1e6), dt_fp32 / dt_fus, dt_unf / dt_fus);
    printf("  [VERIFY] Fused vs Unfused max_diff=%.2e | vs FP32 max_err=%.2e\n", diff_uf, err_fp32);

    free(Af); free(Bf); free(Cf); free(C_unf); free(C_fus);
    free(A_hi); free(A_lo); free(B_hi); free(B_lo);
    free(pB_hi); free(pB_lo); free(cs_hi); free(cs_lo); free(C_hh); free(C_hl);
}

int main(void) {
    ood_cpu_config_t cfg = { .num_threads = 0, .deque_capacity = 1024, .spin_iters = 4000 };
    ood_cpu_pool_t *pool = ood_cpu_create(&cfg);
    bench_shape(pool, 1024, 1024, 1024, 15);
    bench_shape(pool,  512,  512,  512, 60);
    ood_cpu_destroy(pool);
    return 0;
}
