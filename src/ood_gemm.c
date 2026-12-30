#include <math.h>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif
/*
 * libood — Super-SIMD AVX-512 8x32 Micro-Kernel + Chase-Lev Dynamic Tile GEMM
 */
#include "ood_gemm.h"
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

/* Cache-blocking tuned for AVX-512 (48KB L1d, 1-2MB L2):
 *   MR=8, NR=32 (16 ZMM accumulators, 0 register spills)
 *   KC=256 => B micro-panel 256*32*4 = 32 KB (fits in L1d)
 */
#define OOD_MR 8
#define OOD_NR 32
#define OOD_KC 256
#define OOD_MC 64
#define OOD_NC 256

/* --- SIMD Transpose Helpers (FP32) --- */
#if defined(__AVX2__) || defined(__AVX512F__)
static inline void ood_transpose_8x8_f32_store(
    const float *r0, const float *r1, const float *r2, const float *r3,
    const float *r4, const float *r5, const float *r6, const float *r7,
    float *dst, size_t dst_stride
) {
    __m256 x0 = _mm256_loadu_ps(r0), x1 = _mm256_loadu_ps(r1);
    __m256 x2 = _mm256_loadu_ps(r2), x3 = _mm256_loadu_ps(r3);
    __m256 x4 = _mm256_loadu_ps(r4), x5 = _mm256_loadu_ps(r5);
    __m256 x6 = _mm256_loadu_ps(r6), x7 = _mm256_loadu_ps(r7);
    __m256 t0 = _mm256_unpacklo_ps(x0, x1), t1 = _mm256_unpackhi_ps(x0, x1);
    __m256 t2 = _mm256_unpacklo_ps(x2, x3), t3 = _mm256_unpackhi_ps(x2, x3);
    __m256 t4 = _mm256_unpacklo_ps(x4, x5), t5 = _mm256_unpackhi_ps(x4, x5);
    __m256 t6 = _mm256_unpacklo_ps(x6, x7), t7 = _mm256_unpackhi_ps(x6, x7);
    __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    _mm256_storeu_ps(dst + 0 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
}
#elif defined(__aarch64__)
static inline void ood_transpose_4x4_f32_store(
    const float *r0, const float *r1, const float *r2, const float *r3,
    float *dst, size_t dst_stride
) {
    float32x4_t x0 = vld1q_f32(r0), x1 = vld1q_f32(r1);
    float32x4_t x2 = vld1q_f32(r2), x3 = vld1q_f32(r3);
    float32x4_t t0 = vtrn1q_f32(x0, x1), t1 = vtrn2q_f32(x0, x1);
    float32x4_t t2 = vtrn1q_f32(x2, x3), t3 = vtrn2q_f32(x2, x3);
    vst1q_f32(dst + 0 * dst_stride, vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
    vst1q_f32(dst + 1 * dst_stride, vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
    vst1q_f32(dst + 2 * dst_stride, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
    vst1q_f32(dst + 3 * dst_stride, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
}
#endif

/* --- Panel Packers --- */
static void pack_A_panel(int mc, int kc, const float *A, int lda,
                         ood_gemm_trans_t transA, float *packA) {
    for (int i = 0; i < mc; i += OOD_MR) {
        int mr = (mc - i < OOD_MR) ? (mc - i) : OOD_MR;
        float *dst = packA + (size_t)i * (size_t)kc;
        if (transA == OOD_GEMM_NO_TRANS) {
            if (mr == OOD_MR) {
                const float *a0 = A + (size_t)(i + 0) * lda;
                const float *a1 = A + (size_t)(i + 1) * lda;
                const float *a2 = A + (size_t)(i + 2) * lda;
                const float *a3 = A + (size_t)(i + 3) * lda;
                const float *a4 = A + (size_t)(i + 4) * lda;
                const float *a5 = A + (size_t)(i + 5) * lda;
                const float *a6 = A + (size_t)(i + 6) * lda;
                const float *a7 = A + (size_t)(i + 7) * lda;
                int p = 0;
#if defined(__AVX2__) || defined(__AVX512F__)
                for (; p + 8 <= kc; p += 8) {
                    ood_transpose_8x8_f32_store(a0 + p, a1 + p, a2 + p, a3 + p,
                                                a4 + p, a5 + p, a6 + p, a7 + p,
                                                dst, OOD_MR);
                    dst += 8 * OOD_MR;
                }
#elif defined(__aarch64__)
                for (; p + 4 <= kc; p += 4) {
                    ood_transpose_4x4_f32_store(a0 + p, a1 + p, a2 + p, a3 + p, dst,     OOD_MR);
                    ood_transpose_4x4_f32_store(a4 + p, a5 + p, a6 + p, a7 + p, dst + 4, OOD_MR);
                    dst += 4 * OOD_MR;
                }
#endif
                for (; p < kc; p++) {
                    dst[0] = a0[p]; dst[1] = a1[p]; dst[2] = a2[p]; dst[3] = a3[p];
                    dst[4] = a4[p]; dst[5] = a5[p]; dst[6] = a6[p]; dst[7] = a7[p];
                    dst += OOD_MR;
                }
            } else {
                for (int p = 0; p < kc; p++) {
                    for (int r = 0; r < mr; r++) dst[r] = A[(size_t)(i + r) * lda + p];
                    for (int r = mr; r < OOD_MR; r++) dst[r] = 0.0f;
                    dst += OOD_MR;
                }
            }
        } else {
            /* A is K x M stored with stride lda */
            for (int p = 0; p < kc; p++) {
                const float *row = A + (size_t)p * lda + i;
                for (int r = 0; r < mr; r++) dst[r] = row[r];
                for (int r = mr; r < OOD_MR; r++) dst[r] = 0.0f;
                dst += OOD_MR;
            }
        }
    }
}

static void pack_B_panel(int kc, int nc, const float *B, int ldb,
                         ood_gemm_trans_t transB, float *packB) {
    for (int j = 0; j < nc; j += OOD_NR) {
        int nr = (nc - j < OOD_NR) ? (nc - j) : OOD_NR;
        float *dst = packB + (size_t)j * (size_t)kc;
        if (transB == OOD_GEMM_NO_TRANS) {
            if (nr == OOD_NR) {
                for (int p = 0; p < kc; p++) {
                    memcpy(dst, B + (size_t)p * ldb + j, OOD_NR * sizeof(float));
                    dst += OOD_NR;
                }
            } else {
                for (int p = 0; p < kc; p++) {
                    memcpy(dst, B + (size_t)p * ldb + j, (size_t)nr * sizeof(float));
                    memset(dst + nr, 0, (size_t)(OOD_NR - nr) * sizeof(float));
                    dst += OOD_NR;
                }
            }
        } else {
            /* B is N x K stored with stride ldb: tile 8x8 (AVX2/AVX-512) or 4x4 (NEON) */
            int p = 0;
#if defined(__AVX2__) || defined(__AVX512F__)
            if (nr == OOD_NR) {
                for (; p + 8 <= kc; p += 8) {
                    for (int c0 = 0; c0 < OOD_NR; c0 += 8) {
                        const float *b0 = B + (size_t)(j + c0 + 0) * ldb + p;
                        const float *b1 = B + (size_t)(j + c0 + 1) * ldb + p;
                        const float *b2 = B + (size_t)(j + c0 + 2) * ldb + p;
                        const float *b3 = B + (size_t)(j + c0 + 3) * ldb + p;
                        const float *b4 = B + (size_t)(j + c0 + 4) * ldb + p;
                        const float *b5 = B + (size_t)(j + c0 + 5) * ldb + p;
                        const float *b6 = B + (size_t)(j + c0 + 6) * ldb + p;
                        const float *b7 = B + (size_t)(j + c0 + 7) * ldb + p;
                        ood_transpose_8x8_f32_store(b0, b1, b2, b3, b4, b5, b6, b7,
                                                    dst + c0, OOD_NR);
                    }
                    dst += 8 * OOD_NR;
                }
            }
#elif defined(__aarch64__)
            if (nr == OOD_NR) {
                for (; p + 4 <= kc; p += 4) {
                    for (int c0 = 0; c0 < OOD_NR; c0 += 4) {
                        const float *b0 = B + (size_t)(j + c0 + 0) * ldb + p;
                        const float *b1 = B + (size_t)(j + c0 + 1) * ldb + p;
                        const float *b2 = B + (size_t)(j + c0 + 2) * ldb + p;
                        const float *b3 = B + (size_t)(j + c0 + 3) * ldb + p;
                        ood_transpose_4x4_f32_store(b0, b1, b2, b3, dst + c0, OOD_NR);
                    }
                    dst += 4 * OOD_NR;
                }
            }
#endif
            for (; p < kc; p++) {
                for (int c = 0; c < nr; c++) dst[c] = B[(size_t)(j + c) * ldb + p];
                for (int c = nr; c < OOD_NR; c++) dst[c] = 0.0f;
                dst += OOD_NR;
            }
        }
    }
}

/* --- 8x32 Micro-Kernel --- */
static void microkernel_8x32(int kc, float alpha, const float *pa, const float *pb,
                             float beta, float *C, int ldc, int mr, int nr) {
#if defined(__AVX512F__)
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();

    int p = 0;
    for (; p + 2 <= kc; p += 2) {
        _mm_prefetch((const char *)(pb + 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(pb + 144), _MM_HINT_T0);
        __m512 b0 = _mm512_loadu_ps(pb);
        __m512 b1 = _mm512_loadu_ps(pb + 16);
        __m512 a;
        a = _mm512_set1_ps(pa[0]); c00 = _mm512_fmadd_ps(a, b0, c00); c01 = _mm512_fmadd_ps(a, b1, c01);
        a = _mm512_set1_ps(pa[1]); c10 = _mm512_fmadd_ps(a, b0, c10); c11 = _mm512_fmadd_ps(a, b1, c11);
        a = _mm512_set1_ps(pa[2]); c20 = _mm512_fmadd_ps(a, b0, c20); c21 = _mm512_fmadd_ps(a, b1, c21);
        a = _mm512_set1_ps(pa[3]); c30 = _mm512_fmadd_ps(a, b0, c30); c31 = _mm512_fmadd_ps(a, b1, c31);
        a = _mm512_set1_ps(pa[4]); c40 = _mm512_fmadd_ps(a, b0, c40); c41 = _mm512_fmadd_ps(a, b1, c41);
        a = _mm512_set1_ps(pa[5]); c50 = _mm512_fmadd_ps(a, b0, c50); c51 = _mm512_fmadd_ps(a, b1, c51);
        a = _mm512_set1_ps(pa[6]); c60 = _mm512_fmadd_ps(a, b0, c60); c61 = _mm512_fmadd_ps(a, b1, c61);
        a = _mm512_set1_ps(pa[7]); c70 = _mm512_fmadd_ps(a, b0, c70); c71 = _mm512_fmadd_ps(a, b1, c71);

        __m512 b2 = _mm512_loadu_ps(pb + OOD_NR);
        __m512 b3 = _mm512_loadu_ps(pb + OOD_NR + 16);
        a = _mm512_set1_ps(pa[OOD_MR + 0]); c00 = _mm512_fmadd_ps(a, b2, c00); c01 = _mm512_fmadd_ps(a, b3, c01);
        a = _mm512_set1_ps(pa[OOD_MR + 1]); c10 = _mm512_fmadd_ps(a, b2, c10); c11 = _mm512_fmadd_ps(a, b3, c11);
        a = _mm512_set1_ps(pa[OOD_MR + 2]); c20 = _mm512_fmadd_ps(a, b2, c20); c21 = _mm512_fmadd_ps(a, b3, c21);
        a = _mm512_set1_ps(pa[OOD_MR + 3]); c30 = _mm512_fmadd_ps(a, b2, c30); c31 = _mm512_fmadd_ps(a, b3, c31);
        a = _mm512_set1_ps(pa[OOD_MR + 4]); c40 = _mm512_fmadd_ps(a, b2, c40); c41 = _mm512_fmadd_ps(a, b3, c41);
        a = _mm512_set1_ps(pa[OOD_MR + 5]); c50 = _mm512_fmadd_ps(a, b2, c50); c51 = _mm512_fmadd_ps(a, b3, c51);
        a = _mm512_set1_ps(pa[OOD_MR + 6]); c60 = _mm512_fmadd_ps(a, b2, c60); c61 = _mm512_fmadd_ps(a, b3, c61);
        a = _mm512_set1_ps(pa[OOD_MR + 7]); c70 = _mm512_fmadd_ps(a, b2, c70); c71 = _mm512_fmadd_ps(a, b3, c71);
        pa += 2 * OOD_MR;
        pb += 2 * OOD_NR;
    }
    for (; p < kc; p++) {
        __m512 b0 = _mm512_loadu_ps(pb);
        __m512 b1 = _mm512_loadu_ps(pb + 16);
        __m512 a;
        a = _mm512_set1_ps(pa[0]); c00 = _mm512_fmadd_ps(a, b0, c00); c01 = _mm512_fmadd_ps(a, b1, c01);
        a = _mm512_set1_ps(pa[1]); c10 = _mm512_fmadd_ps(a, b0, c10); c11 = _mm512_fmadd_ps(a, b1, c11);
        a = _mm512_set1_ps(pa[2]); c20 = _mm512_fmadd_ps(a, b0, c20); c21 = _mm512_fmadd_ps(a, b1, c21);
        a = _mm512_set1_ps(pa[3]); c30 = _mm512_fmadd_ps(a, b0, c30); c31 = _mm512_fmadd_ps(a, b1, c31);
        a = _mm512_set1_ps(pa[4]); c40 = _mm512_fmadd_ps(a, b0, c40); c41 = _mm512_fmadd_ps(a, b1, c41);
        a = _mm512_set1_ps(pa[5]); c50 = _mm512_fmadd_ps(a, b0, c50); c51 = _mm512_fmadd_ps(a, b1, c51);
        a = _mm512_set1_ps(pa[6]); c60 = _mm512_fmadd_ps(a, b0, c60); c61 = _mm512_fmadd_ps(a, b1, c61);
        a = _mm512_set1_ps(pa[7]); c70 = _mm512_fmadd_ps(a, b0, c70); c71 = _mm512_fmadd_ps(a, b1, c71);
        pa += OOD_MR;
        pb += OOD_NR;
    }

    __m512 va = _mm512_set1_ps(alpha);
    __m512 vb = _mm512_set1_ps(beta);
    __m512 acc[8][2] = {
        { _mm512_mul_ps(c00, va), _mm512_mul_ps(c01, va) },
        { _mm512_mul_ps(c10, va), _mm512_mul_ps(c11, va) },
        { _mm512_mul_ps(c20, va), _mm512_mul_ps(c21, va) },
        { _mm512_mul_ps(c30, va), _mm512_mul_ps(c31, va) },
        { _mm512_mul_ps(c40, va), _mm512_mul_ps(c41, va) },
        { _mm512_mul_ps(c50, va), _mm512_mul_ps(c51, va) },
        { _mm512_mul_ps(c60, va), _mm512_mul_ps(c61, va) },
        { _mm512_mul_ps(c70, va), _mm512_mul_ps(c71, va) }
    };

    if (nr == OOD_NR) {
        if (beta == 0.0f) {
            for (int r = 0; r < mr; r++) {
                float *cr = C + (size_t)r * ldc;
                _mm512_storeu_ps(cr, acc[r][0]);
                _mm512_storeu_ps(cr + 16, acc[r][1]);
            }
        } else {
            for (int r = 0; r < mr; r++) {
                float *cr = C + (size_t)r * ldc;
                __m512 o0 = _mm512_loadu_ps(cr);
                __m512 o1 = _mm512_loadu_ps(cr + 16);
                _mm512_storeu_ps(cr, _mm512_fmadd_ps(vb, o0, acc[r][0]));
                _mm512_storeu_ps(cr + 16, _mm512_fmadd_ps(vb, o1, acc[r][1]));
            }
        }
    } else {
        __mmask16 m0 = (nr >= 16) ? 0xFFFFu : (uint16_t)((1u << nr) - 1u);
        __mmask16 m1 = (nr > 16)  ? (uint16_t)((1u << (nr - 16)) - 1u) : 0u;
        for (int r = 0; r < mr; r++) {
            float *cr = C + (size_t)r * ldc;
            if (beta == 0.0f) {
                if (m0) _mm512_mask_storeu_ps(cr, m0, acc[r][0]);
                if (m1) _mm512_mask_storeu_ps(cr + 16, m1, acc[r][1]);
            } else {
                if (m0) {
                    __m512 o0 = _mm512_maskz_loadu_ps(m0, cr);
                    _mm512_mask_storeu_ps(cr, m0, _mm512_fmadd_ps(vb, o0, acc[r][0]));
                }
                if (m1) {
                    __m512 o1 = _mm512_maskz_loadu_ps(m1, cr + 16);
                    _mm512_mask_storeu_ps(cr + 16, m1, _mm512_fmadd_ps(vb, o1, acc[r][1]));
                }
            }
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 va = _mm256_set1_ps(alpha);
    __m256 vb = _mm256_set1_ps(beta);
    for (int c0 = 0; c0 < nr; c0 += 16) {
        int rem = nr - c0;
        for (int r0 = 0; r0 < mr; r0 += 4) {
            int r_lim = (mr - r0 < 4) ? (mr - r0) : 4;
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            const float *pa_p = pa + r0;
            const float *pb_p = pb + c0;
            for (int p = 0; p < kc; p++) {
                __m256 b0 = _mm256_loadu_ps(pb_p);
                __m256 b1 = _mm256_loadu_ps(pb_p + 8);
                __m256 a0 = _mm256_broadcast_ss(pa_p + 0);
                c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
                __m256 a1 = _mm256_broadcast_ss(pa_p + 1);
                c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
                __m256 a2 = _mm256_broadcast_ss(pa_p + 2);
                c20 = _mm256_fmadd_ps(a2, b0, c20); c21 = _mm256_fmadd_ps(a2, b1, c21);
                __m256 a3 = _mm256_broadcast_ss(pa_p + 3);
                c30 = _mm256_fmadd_ps(a3, b0, c30); c31 = _mm256_fmadd_ps(a3, b1, c31);
                pa_p += OOD_MR;
                pb_p += OOD_NR;
            }
            __m256 acc[4][2] = { {c00, c01}, {c10, c11}, {c20, c21}, {c30, c31} };
            if (rem >= 16) {
                for (int r = 0; r < r_lim; r++) {
                    float *cr = C + (size_t)(r0 + r) * ldc + c0;
                    __m256 v0 = _mm256_mul_ps(acc[r][0], va);
                    __m256 v1 = _mm256_mul_ps(acc[r][1], va);
                    if (beta != 0.0f) {
                        v0 = _mm256_fmadd_ps(vb, _mm256_loadu_ps(cr), v0);
                        v1 = _mm256_fmadd_ps(vb, _mm256_loadu_ps(cr + 8), v1);
                    }
                    _mm256_storeu_ps(cr, v0);
                    _mm256_storeu_ps(cr + 8, v1);
                }
            } else {
                for (int r = 0; r < r_lim; r++) {
                    float tmp[16];
                    _mm256_storeu_ps(tmp,     _mm256_mul_ps(acc[r][0], va));
                    _mm256_storeu_ps(tmp + 8, _mm256_mul_ps(acc[r][1], va));
                    float *cr = C + (size_t)(r0 + r) * ldc + c0;
                    for (int c = 0; c < rem; c++) {
                        cr[c] = (beta == 0.0f) ? tmp[c] : (beta * cr[c] + tmp[c]);
                    }
                }
            }
        }
    }
#elif defined(__aarch64__)
    /* Process 8 columns at a time (8x8 = 16 NEON accumulators, 2x K-unroll + prefetch, zero spills) */
    for (int c0 = 0; c0 < nr; c0 += 8) {
        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
        float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
        float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
        float32x4_t c40 = vdupq_n_f32(0.0f), c41 = vdupq_n_f32(0.0f);
        float32x4_t c50 = vdupq_n_f32(0.0f), c51 = vdupq_n_f32(0.0f);
        float32x4_t c60 = vdupq_n_f32(0.0f), c61 = vdupq_n_f32(0.0f);
        float32x4_t c70 = vdupq_n_f32(0.0f), c71 = vdupq_n_f32(0.0f);
        const float *pa_p = pa;
        const float *pb_p = pb + c0;
        int p = 0;
        for (; p + 1 < kc; p += 2) {
            __builtin_prefetch(pb_p + 64, 0, 3);
            __builtin_prefetch(pa_p + 32, 0, 3);
            float32x4_t a0 = vld1q_f32(pa_p), a1 = vld1q_f32(pa_p + 4);
            float32x4_t b0 = vld1q_f32(pb_p), b1 = vld1q_f32(pb_p + 4);
            c00 = vfmaq_laneq_f32(c00, b0, a0, 0); c01 = vfmaq_laneq_f32(c01, b1, a0, 0);
            c10 = vfmaq_laneq_f32(c10, b0, a0, 1); c11 = vfmaq_laneq_f32(c11, b1, a0, 1);
            c20 = vfmaq_laneq_f32(c20, b0, a0, 2); c21 = vfmaq_laneq_f32(c21, b1, a0, 2);
            c30 = vfmaq_laneq_f32(c30, b0, a0, 3); c31 = vfmaq_laneq_f32(c31, b1, a0, 3);
            c40 = vfmaq_laneq_f32(c40, b0, a1, 0); c41 = vfmaq_laneq_f32(c41, b1, a1, 0);
            c50 = vfmaq_laneq_f32(c50, b0, a1, 1); c51 = vfmaq_laneq_f32(c51, b1, a1, 1);
            c60 = vfmaq_laneq_f32(c60, b0, a1, 2); c61 = vfmaq_laneq_f32(c61, b1, a1, 2);
            c70 = vfmaq_laneq_f32(c70, b0, a1, 3); c71 = vfmaq_laneq_f32(c71, b1, a1, 3);
            pa_p += OOD_MR; pb_p += OOD_NR;

            a0 = vld1q_f32(pa_p); a1 = vld1q_f32(pa_p + 4);
            b0 = vld1q_f32(pb_p); b1 = vld1q_f32(pb_p + 4);
            c00 = vfmaq_laneq_f32(c00, b0, a0, 0); c01 = vfmaq_laneq_f32(c01, b1, a0, 0);
            c10 = vfmaq_laneq_f32(c10, b0, a0, 1); c11 = vfmaq_laneq_f32(c11, b1, a0, 1);
            c20 = vfmaq_laneq_f32(c20, b0, a0, 2); c21 = vfmaq_laneq_f32(c21, b1, a0, 2);
            c30 = vfmaq_laneq_f32(c30, b0, a0, 3); c31 = vfmaq_laneq_f32(c31, b1, a0, 3);
            c40 = vfmaq_laneq_f32(c40, b0, a1, 0); c41 = vfmaq_laneq_f32(c41, b1, a1, 0);
            c50 = vfmaq_laneq_f32(c50, b0, a1, 1); c51 = vfmaq_laneq_f32(c51, b1, a1, 1);
            c60 = vfmaq_laneq_f32(c60, b0, a1, 2); c61 = vfmaq_laneq_f32(c61, b1, a1, 2);
            c70 = vfmaq_laneq_f32(c70, b0, a1, 3); c71 = vfmaq_laneq_f32(c71, b1, a1, 3);
            pa_p += OOD_MR; pb_p += OOD_NR;
        }
        for (; p < kc; p++) {
            float32x4_t a0 = vld1q_f32(pa_p), a1 = vld1q_f32(pa_p + 4);
            float32x4_t b0 = vld1q_f32(pb_p), b1 = vld1q_f32(pb_p + 4);
            c00 = vfmaq_laneq_f32(c00, b0, a0, 0); c01 = vfmaq_laneq_f32(c01, b1, a0, 0);
            c10 = vfmaq_laneq_f32(c10, b0, a0, 1); c11 = vfmaq_laneq_f32(c11, b1, a0, 1);
            c20 = vfmaq_laneq_f32(c20, b0, a0, 2); c21 = vfmaq_laneq_f32(c21, b1, a0, 2);
            c30 = vfmaq_laneq_f32(c30, b0, a0, 3); c31 = vfmaq_laneq_f32(c31, b1, a0, 3);
            c40 = vfmaq_laneq_f32(c40, b0, a1, 0); c41 = vfmaq_laneq_f32(c41, b1, a1, 0);
            c50 = vfmaq_laneq_f32(c50, b0, a1, 1); c51 = vfmaq_laneq_f32(c51, b1, a1, 1);
            c60 = vfmaq_laneq_f32(c60, b0, a1, 2); c61 = vfmaq_laneq_f32(c61, b1, a1, 2);
            c70 = vfmaq_laneq_f32(c70, b0, a1, 3); c71 = vfmaq_laneq_f32(c71, b1, a1, 3);
            pa_p += OOD_MR; pb_p += OOD_NR;
        }
        float32x4_t va = vdupq_n_f32(alpha);
        float32x4_t vb = vdupq_n_f32(beta);
        float32x4_t acc[8][2] = {
            {c00, c01}, {c10, c11}, {c20, c21}, {c30, c31},
            {c40, c41}, {c50, c51}, {c60, c61}, {c70, c71}
        };
        int rem = nr - c0;
        if (rem >= 8) {
            for (int r = 0; r < mr; r++) {
                float *cr = C + (size_t)r * ldc + c0;
                float32x4_t r0 = vmulq_f32(acc[r][0], va);
                float32x4_t r1 = vmulq_f32(acc[r][1], va);
                if (beta != 0.0f) {
                    r0 = vfmaq_f32(r0, vb, vld1q_f32(cr));
                    r1 = vfmaq_f32(r1, vb, vld1q_f32(cr + 4));
                }
                vst1q_f32(cr, r0);
                vst1q_f32(cr + 4, r1);
            }
        } else {
            for (int r = 0; r < mr; r++) {
                float tmp[8];
                vst1q_f32(tmp, vmulq_f32(acc[r][0], va));
                vst1q_f32(tmp + 4, vmulq_f32(acc[r][1], va));
                float *cr = C + (size_t)r * ldc + c0;
                for (int c = 0; c < rem; c++) {
                    cr[c] = (beta == 0.0f) ? tmp[c] : (beta * cr[c] + tmp[c]);
                }
            }
        }
    }
#else
    float acc[OOD_MR][OOD_NR];
    memset(acc, 0, sizeof(acc));
    for (int p = 0; p < kc; p++) {
        for (int r = 0; r < mr; r++) {
            float a = pa[r];
            for (int c = 0; c < nr; c++) acc[r][c] += a * pb[c];
        }
        pa += OOD_MR;
        pb += OOD_NR;
    }
    for (int r = 0; r < mr; r++) {
        float *cr = C + (size_t)r * ldc;
        for (int c = 0; c < nr; c++) {
            cr[c] = (beta == 0.0f) ? (alpha * acc[r][c]) : (beta * cr[c] + alpha * acc[r][c]);
        }
    }
#endif
}

/* Thread-local reusable packing scratch to avoid malloc/free per GEMM (with thread-exit cleanup) */
typedef struct {
    float *packA;
    float *packB;
} ood_gemm_tls_pack_t;

static _Thread_local float *t_packA = NULL;
static _Thread_local float *t_packB = NULL;
static _Thread_local ood_gemm_tls_pack_t *t_pack_owner = NULL;
static pthread_key_t  g_gemm_tls_key;
static pthread_once_t g_gemm_tls_once = PTHREAD_ONCE_INIT;

static void gemm_tls_pack_dtor(void *ptr) {
    ood_gemm_tls_pack_t *p = (ood_gemm_tls_pack_t *)ptr;
    if (!p) return;
    free(p->packA);
    free(p->packB);
    free(p);
}

static void gemm_tls_key_init(void) {
    pthread_key_create(&g_gemm_tls_key, gemm_tls_pack_dtor);
}

static int ensure_tls_pack(void) {
    if (__builtin_expect(t_packA != NULL && t_packB != NULL, 1)) return 1;
    pthread_once(&g_gemm_tls_once, gemm_tls_key_init);
    if (!t_pack_owner) {
        t_pack_owner = (ood_gemm_tls_pack_t *)calloc(1, sizeof(ood_gemm_tls_pack_t));
        if (!t_pack_owner) return 0;
        pthread_setspecific(g_gemm_tls_key, t_pack_owner);
    }
    if (!t_packA) {
        if (posix_memalign((void **)&t_packA, 64, (size_t)OOD_MC * OOD_KC * sizeof(float)) != 0)
            t_packA = NULL;
        t_pack_owner->packA = t_packA;
    }
    if (!t_packB) {
        if (posix_memalign((void **)&t_packB, 64, (size_t)OOD_KC * OOD_NC * sizeof(float)) != 0)
            t_packB = NULL;
        t_pack_owner->packB = t_packB;
    }
    return (t_packA != NULL && t_packB != NULL);
}

/* Compute one macro-tile C[i0..i0+mc, j0..j0+nc] across all K blocks */
static void gemm_macro_tile(
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    int i0, int mc, int j0, int nc, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc
) {
    if (!ensure_tls_pack()) return;
    float *packA = t_packA;
    float *packB = t_packB;

    for (int p0 = 0; p0 < K; p0 += OOD_KC) {
        int kc = (K - p0 < OOD_KC) ? (K - p0) : OOD_KC;
        float cur_beta = (p0 == 0) ? beta : 1.0f;

        const float *Ap = (transA == OOD_GEMM_NO_TRANS)
            ? (A + (size_t)i0 * lda + p0)
            : (A + (size_t)p0 * lda + i0);
        const float *Bp = (transB == OOD_GEMM_NO_TRANS)
            ? (B + (size_t)p0 * ldb + j0)
            : (B + (size_t)j0 * ldb + p0);

        pack_A_panel(mc, kc, Ap, lda, transA, packA);
        pack_B_panel(kc, nc, Bp, ldb, transB, packB);

        for (int jr = 0; jr < nc; jr += OOD_NR) {
            int nr = (nc - jr < OOD_NR) ? (nc - jr) : OOD_NR;
            const float *pb = packB + (size_t)jr * (size_t)kc;
            for (int ir = 0; ir < mc; ir += OOD_MR) {
                int mr = (mc - ir < OOD_MR) ? (mc - ir) : OOD_MR;
                const float *pa = packA + (size_t)ir * (size_t)kc;
                microkernel_8x32(kc, alpha, pa, pb, cur_beta,
                                 C + (size_t)(i0 + ir) * ldc + (j0 + jr), ldc, mr, nr);
            }
        }
    }
}

typedef struct {
    ood_gemm_trans_t transA, transB;
    int M, N, K;
    int n_mtiles, n_ntiles;
    float alpha, beta;
    const float *A; int lda;
    const float *B; int ldb;
    float *C;       int ldc;
} ood_gemm_par_ctx_t;

static void gemm_tile_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    ood_gemm_par_ctx_t *g = (ood_gemm_par_ctx_t *)vctx;
    for (size_t t = begin; t < end; t++) {
        int ti = (int)(t / (size_t)g->n_ntiles);
        int tj = (int)(t % (size_t)g->n_ntiles);
        int i0 = ti * OOD_MC;
        int j0 = tj * OOD_NC;
        int mc = (g->M - i0 < OOD_MC) ? (g->M - i0) : OOD_MC;
        int nc = (g->N - j0 < OOD_NC) ? (g->N - j0) : OOD_NC;
        gemm_macro_tile(g->transA, g->transB, i0, mc, j0, nc, g->K,
                        g->alpha, g->A, g->lda, g->B, g->ldb, g->beta, g->C, g->ldc);
    }
}

/* Tall-skinny fast path (M <= 8, NoTrans/NoTrans): direct AVX-512 over N tiles, zero A-pack */
typedef struct {
    int M, N, K;
    float alpha, beta;
    const float *A; int lda;
    const float *B; int ldb;
    float *C;       int ldc;
    int tile_n;
} ood_gemm_skinny_ctx_t;

static void gemm_skinny_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    ood_gemm_skinny_ctx_t *g = (ood_gemm_skinny_ctx_t *)vctx;
    for (size_t t = begin; t < end; t++) {
        int j0 = (int)t * g->tile_n;
        int nc = (g->N - j0 < g->tile_n) ? (g->N - j0) : g->tile_n;
#if defined(__AVX512F__)
        __m512 va = _mm512_set1_ps(g->alpha);
        __m512 vb = _mm512_set1_ps(g->beta);
        for (int jj = 0; jj < nc; jj += 32) {
            int j = j0 + jj;
            int rem = nc - jj;
            int nr = rem < 32 ? rem : 32;
            __m512 c0[8], c1[8];
            for (int r = 0; r < g->M; r++) {
                c0[r] = _mm512_setzero_ps();
                c1[r] = _mm512_setzero_ps();
            }
            if (nr == 32) {
                for (int p = 0; p < g->K; p++) {
                    const float *bp = g->B + (size_t)p * g->ldb + j;
                    __m512 b0 = _mm512_loadu_ps(bp);
                    __m512 b1 = _mm512_loadu_ps(bp + 16);
                    for (int r = 0; r < g->M; r++) {
                        __m512 a = _mm512_set1_ps(g->A[(size_t)r * g->lda + p]);
                        c0[r] = _mm512_fmadd_ps(a, b0, c0[r]);
                        c1[r] = _mm512_fmadd_ps(a, b1, c1[r]);
                    }
                }
                for (int r = 0; r < g->M; r++) {
                    float *cr = g->C + (size_t)r * g->ldc + j;
                    __m512 r0 = _mm512_mul_ps(c0[r], va);
                    __m512 r1 = _mm512_mul_ps(c1[r], va);
                    if (g->beta != 0.0f) {
                        r0 = _mm512_fmadd_ps(vb, _mm512_loadu_ps(cr), r0);
                        r1 = _mm512_fmadd_ps(vb, _mm512_loadu_ps(cr + 16), r1);
                    }
                    _mm512_storeu_ps(cr, r0);
                    _mm512_storeu_ps(cr + 16, r1);
                }
            } else {
                __mmask16 m0 = (nr >= 16) ? 0xFFFFu : (uint16_t)((1u << nr) - 1u);
                __mmask16 m1 = (nr > 16)  ? (uint16_t)((1u << (nr - 16)) - 1u) : 0u;
                for (int p = 0; p < g->K; p++) {
                    const float *bp = g->B + (size_t)p * g->ldb + j;
                    __m512 b0 = m0 ? _mm512_maskz_loadu_ps(m0, bp) : _mm512_setzero_ps();
                    __m512 b1 = m1 ? _mm512_maskz_loadu_ps(m1, bp + 16) : _mm512_setzero_ps();
                    for (int r = 0; r < g->M; r++) {
                        __m512 a = _mm512_set1_ps(g->A[(size_t)r * g->lda + p]);
                        c0[r] = _mm512_fmadd_ps(a, b0, c0[r]);
                        c1[r] = _mm512_fmadd_ps(a, b1, c1[r]);
                    }
                }
                for (int r = 0; r < g->M; r++) {
                    float *cr = g->C + (size_t)r * g->ldc + j;
                    if (m0) {
                        __m512 r0 = _mm512_mul_ps(c0[r], va);
                        if (g->beta != 0.0f) r0 = _mm512_fmadd_ps(vb, _mm512_maskz_loadu_ps(m0, cr), r0);
                        _mm512_mask_storeu_ps(cr, m0, r0);
                    }
                    if (m1) {
                        __m512 r1 = _mm512_mul_ps(c1[r], va);
                        if (g->beta != 0.0f) r1 = _mm512_fmadd_ps(vb, _mm512_maskz_loadu_ps(m1, cr + 16), r1);
                        _mm512_mask_storeu_ps(cr + 16, m1, r1);
                    }
                }
            }
        }
#elif defined(__aarch64__)
        float32x4_t va = vdupq_n_f32(g->alpha);
        float32x4_t vb = vdupq_n_f32(g->beta);
        int jj = 0;
        for (; jj + 16 <= nc; jj += 16) {
            int j = j0 + jj;
            float32x4_t c0[8], c1[8], c2[8], c3[8];
            for (int r = 0; r < g->M; r++) {
                c0[r] = vdupq_n_f32(0.0f); c1[r] = vdupq_n_f32(0.0f);
                c2[r] = vdupq_n_f32(0.0f); c3[r] = vdupq_n_f32(0.0f);
            }
            for (int p = 0; p < g->K; p++) {
                const float *bp = g->B + (size_t)p * g->ldb + j;
                float32x4_t b0 = vld1q_f32(bp);
                float32x4_t b1 = vld1q_f32(bp + 4);
                float32x4_t b2 = vld1q_f32(bp + 8);
                float32x4_t b3 = vld1q_f32(bp + 12);
                for (int r = 0; r < g->M; r++) {
                    float a = g->A[(size_t)r * g->lda + p];
                    c0[r] = vfmaq_n_f32(c0[r], b0, a);
                    c1[r] = vfmaq_n_f32(c1[r], b1, a);
                    c2[r] = vfmaq_n_f32(c2[r], b2, a);
                    c3[r] = vfmaq_n_f32(c3[r], b3, a);
                }
            }
            for (int r = 0; r < g->M; r++) {
                float *cr = g->C + (size_t)r * g->ldc + j;
                float32x4_t r0 = vmulq_f32(c0[r], va);
                float32x4_t r1 = vmulq_f32(c1[r], va);
                float32x4_t r2 = vmulq_f32(c2[r], va);
                float32x4_t r3 = vmulq_f32(c3[r], va);
                if (g->beta != 0.0f) {
                    r0 = vfmaq_f32(r0, vb, vld1q_f32(cr));
                    r1 = vfmaq_f32(r1, vb, vld1q_f32(cr + 4));
                    r2 = vfmaq_f32(r2, vb, vld1q_f32(cr + 8));
                    r3 = vfmaq_f32(r3, vb, vld1q_f32(cr + 12));
                }
                vst1q_f32(cr,      r0);
                vst1q_f32(cr + 4,  r1);
                vst1q_f32(cr + 8,  r2);
                vst1q_f32(cr + 12, r3);
            }
        }
        for (; jj < nc; jj++) {
            int j = j0 + jj;
            for (int r = 0; r < g->M; r++) {
                float acc = 0.0f;
                for (int p = 0; p < g->K; p++)
                    acc += g->A[(size_t)r * g->lda + p] * g->B[(size_t)p * g->ldb + j];
                float *cr = g->C + (size_t)r * g->ldc + j;
                *cr = (g->beta == 0.0f) ? (g->alpha * acc) : (g->beta * (*cr) + g->alpha * acc);
            }
        }
#else
        for (int r = 0; r < g->M; r++) {
            float *cr = g->C + (size_t)r * g->ldc + j0;
            for (int jj = 0; jj < nc; jj++) {
                float acc = 0.0f;
                for (int p = 0; p < g->K; p++)
                    acc += g->A[(size_t)r * g->lda + p] * g->B[(size_t)p * g->ldb + j0 + jj];
                cr[jj] = (g->beta == 0.0f) ? (g->alpha * acc) : (g->beta * cr[jj] + g->alpha * acc);
            }
        }
#endif
    }
}


/* ============================================================================
 * Zero-Pack Register-Resident Tiny-GEMM Fast Path (NoTrans / NoTrans)
 * Eliminates pack_A/pack_B, TLS alloc, and pool overhead for tiny matrices:
 *   - 4x4x4 exact SSE/FMA straight-line kernel (graphics/physics mat4xmat4)
 *   - M <= 32, N <= 64, K <= 128 direct AVX-512 8x16 / 8x32 zero-pack kernel
 * ============================================================================ */
#if defined(__AVX512F__)
static inline void gemm_tiny_4x4x4(
    float alpha, const float *A, int lda, const float *B, int ldb,
    float beta, float *C, int ldc
) {
    __m128 b0 = _mm_loadu_ps(B + 0 * ldb);
    __m128 b1 = _mm_loadu_ps(B + 1 * ldb);
    __m128 b2 = _mm_loadu_ps(B + 2 * ldb);
    __m128 b3 = _mm_loadu_ps(B + 3 * ldb);
    __m128 va = _mm_set1_ps(alpha);
    __m128 vb = _mm_set1_ps(beta);

    for (int r = 0; r < 4; r++) {
        const float *ar = A + (size_t)r * lda;
        __m128 c = _mm_mul_ps(_mm_broadcast_ss(ar + 0), b0);
        c = _mm_fmadd_ps(_mm_broadcast_ss(ar + 1), b1, c);
        c = _mm_fmadd_ps(_mm_broadcast_ss(ar + 2), b2, c);
        c = _mm_fmadd_ps(_mm_broadcast_ss(ar + 3), b3, c);
        if (alpha != 1.0f) c = _mm_mul_ps(c, va);
        float *cr = C + (size_t)r * ldc;
        if (beta != 0.0f) c = _mm_fmadd_ps(vb, _mm_loadu_ps(cr), c);
        _mm_storeu_ps(cr, c);
    }
}

static inline void gemm_tiny_8x8x8(
    float alpha, const float *A, int lda, const float *B, int ldb,
    float beta, float *C, int ldc
) {
    __m256 b0 = _mm256_loadu_ps(B + 0 * ldb);
    __m256 b1 = _mm256_loadu_ps(B + 1 * ldb);
    __m256 b2 = _mm256_loadu_ps(B + 2 * ldb);
    __m256 b3 = _mm256_loadu_ps(B + 3 * ldb);
    __m256 b4 = _mm256_loadu_ps(B + 4 * ldb);
    __m256 b5 = _mm256_loadu_ps(B + 5 * ldb);
    __m256 b6 = _mm256_loadu_ps(B + 6 * ldb);
    __m256 b7 = _mm256_loadu_ps(B + 7 * ldb);
    __m256 va = _mm256_set1_ps(alpha);
    __m256 vb = _mm256_set1_ps(beta);

    for (int r = 0; r < 8; r++) {
        const float *ar = A + (size_t)r * lda;
        __m256 c = _mm256_mul_ps(_mm256_broadcast_ss(ar + 0), b0);
        c = _mm256_fmadd_ps(_mm256_broadcast_ss(ar + 1), b1, c);
        c = _mm256_fmadd_ps(_mm256_broadcast_ss(ar + 2), b2, c);
        c = _mm256_fmadd_ps(_mm256_broadcast_ss(ar + 3), b3, c);
        c = _mm256_fmadd_ps(_mm256_broadcast_ss(ar + 4), b4, c);
        c = _mm256_fmadd_ps(_mm256_broadcast_ss(ar + 5), b5, c);
        c = _mm256_fmadd_ps(_mm256_broadcast_ss(ar + 6), b6, c);
        c = _mm256_fmadd_ps(_mm256_broadcast_ss(ar + 7), b7, c);
        if (alpha != 1.0f) c = _mm256_mul_ps(c, va);
        float *cr = C + (size_t)r * ldc;
        if (beta != 0.0f) c = _mm256_fmadd_ps(vb, _mm256_loadu_ps(cr), c);
        _mm256_storeu_ps(cr, c);
    }
}

static void gemm_tiny_zeropack_avx512(
    int M, int N, int K,
    float alpha, const float *A, int lda, const float *B, int ldb,
    float beta, float *C, int ldc
) {
    __m512 va = _mm512_set1_ps(alpha);
    __m512 vb = _mm512_set1_ps(beta);

    for (int j = 0; j < N; ) {
        int rem_n = N - j;
        if (rem_n >= 32) {
            /* 8x32 zero-pack direct */
            for (int i = 0; i < M; i += 8) {
                int mr = (M - i < 8) ? (M - i) : 8;
                if (mr == 8) {
                    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
                    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
                    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
                    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
                    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
                    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
                    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
                    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();
                    const float *a0 = A + (size_t)(i + 0) * lda;
                    const float *a1 = A + (size_t)(i + 1) * lda;
                    const float *a2 = A + (size_t)(i + 2) * lda;
                    const float *a3 = A + (size_t)(i + 3) * lda;
                    const float *a4 = A + (size_t)(i + 4) * lda;
                    const float *a5 = A + (size_t)(i + 5) * lda;
                    const float *a6 = A + (size_t)(i + 6) * lda;
                    const float *a7 = A + (size_t)(i + 7) * lda;
                    for (int p = 0; p < K; p++) {
                        const float *bp = B + (size_t)p * ldb + j;
                        __m512 b0 = _mm512_loadu_ps(bp);
                        __m512 b1 = _mm512_loadu_ps(bp + 16);
                        __m512 a;
                        a = _mm512_set1_ps(a0[p]); c00 = _mm512_fmadd_ps(a, b0, c00); c01 = _mm512_fmadd_ps(a, b1, c01);
                        a = _mm512_set1_ps(a1[p]); c10 = _mm512_fmadd_ps(a, b0, c10); c11 = _mm512_fmadd_ps(a, b1, c11);
                        a = _mm512_set1_ps(a2[p]); c20 = _mm512_fmadd_ps(a, b0, c20); c21 = _mm512_fmadd_ps(a, b1, c21);
                        a = _mm512_set1_ps(a3[p]); c30 = _mm512_fmadd_ps(a, b0, c30); c31 = _mm512_fmadd_ps(a, b1, c31);
                        a = _mm512_set1_ps(a4[p]); c40 = _mm512_fmadd_ps(a, b0, c40); c41 = _mm512_fmadd_ps(a, b1, c41);
                        a = _mm512_set1_ps(a5[p]); c50 = _mm512_fmadd_ps(a, b0, c50); c51 = _mm512_fmadd_ps(a, b1, c51);
                        a = _mm512_set1_ps(a6[p]); c60 = _mm512_fmadd_ps(a, b0, c60); c61 = _mm512_fmadd_ps(a, b1, c61);
                        a = _mm512_set1_ps(a7[p]); c70 = _mm512_fmadd_ps(a, b0, c70); c71 = _mm512_fmadd_ps(a, b1, c71);
                    }
                    __m512 acc[8][2] = {{c00,c01},{c10,c11},{c20,c21},{c30,c31},{c40,c41},{c50,c51},{c60,c61},{c70,c71}};
                    for (int r = 0; r < 8; r++) {
                        float *cr = C + (size_t)(i + r) * ldc + j;
                        __m512 r0 = (alpha == 1.0f) ? acc[r][0] : _mm512_mul_ps(acc[r][0], va);
                        __m512 r1 = (alpha == 1.0f) ? acc[r][1] : _mm512_mul_ps(acc[r][1], va);
                        if (beta != 0.0f) {
                            r0 = _mm512_fmadd_ps(vb, _mm512_loadu_ps(cr), r0);
                            r1 = _mm512_fmadd_ps(vb, _mm512_loadu_ps(cr + 16), r1);
                        }
                        _mm512_storeu_ps(cr, r0);
                        _mm512_storeu_ps(cr + 16, r1);
                    }
                } else {
                    __m512 c0[8], c1[8];
                    for (int r = 0; r < mr; r++) { c0[r] = _mm512_setzero_ps(); c1[r] = _mm512_setzero_ps(); }
                    for (int p = 0; p < K; p++) {
                        const float *bp = B + (size_t)p * ldb + j;
                        __m512 b0 = _mm512_loadu_ps(bp);
                        __m512 b1 = _mm512_loadu_ps(bp + 16);
                        for (int r = 0; r < mr; r++) {
                            __m512 a = _mm512_set1_ps(A[(size_t)(i + r) * lda + p]);
                            c0[r] = _mm512_fmadd_ps(a, b0, c0[r]);
                            c1[r] = _mm512_fmadd_ps(a, b1, c1[r]);
                        }
                    }
                    for (int r = 0; r < mr; r++) {
                        float *cr = C + (size_t)(i + r) * ldc + j;
                        __m512 r0 = (alpha == 1.0f) ? c0[r] : _mm512_mul_ps(c0[r], va);
                        __m512 r1 = (alpha == 1.0f) ? c1[r] : _mm512_mul_ps(c1[r], va);
                        if (beta != 0.0f) {
                            r0 = _mm512_fmadd_ps(vb, _mm512_loadu_ps(cr), r0);
                            r1 = _mm512_fmadd_ps(vb, _mm512_loadu_ps(cr + 16), r1);
                        }
                        _mm512_storeu_ps(cr, r0);
                        _mm512_storeu_ps(cr + 16, r1);
                    }
                }
            }
            j += 32;
        } else {
            int nr = (rem_n >= 16) ? 16 : rem_n;
            __mmask16 m0 = (nr == 16) ? 0xFFFFu : (uint16_t)((1u << nr) - 1u);
            for (int i = 0; i < M; i += 8) {
                int mr = (M - i < 8) ? (M - i) : 8;
                if (mr == 8 && nr == 16) {
                    __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
                    __m512 c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
                    __m512 c4 = _mm512_setzero_ps(), c5 = _mm512_setzero_ps();
                    __m512 c6 = _mm512_setzero_ps(), c7 = _mm512_setzero_ps();
                    const float *a0 = A + (size_t)(i + 0) * lda;
                    const float *a1 = A + (size_t)(i + 1) * lda;
                    const float *a2 = A + (size_t)(i + 2) * lda;
                    const float *a3 = A + (size_t)(i + 3) * lda;
                    const float *a4 = A + (size_t)(i + 4) * lda;
                    const float *a5 = A + (size_t)(i + 5) * lda;
                    const float *a6 = A + (size_t)(i + 6) * lda;
                    const float *a7 = A + (size_t)(i + 7) * lda;
                    for (int p = 0; p < K; p++) {
                        __m512 b0 = _mm512_loadu_ps(B + (size_t)p * ldb + j);
                        c0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[p]), b0, c0);
                        c1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[p]), b0, c1);
                        c2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[p]), b0, c2);
                        c3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[p]), b0, c3);
                        c4 = _mm512_fmadd_ps(_mm512_set1_ps(a4[p]), b0, c4);
                        c5 = _mm512_fmadd_ps(_mm512_set1_ps(a5[p]), b0, c5);
                        c6 = _mm512_fmadd_ps(_mm512_set1_ps(a6[p]), b0, c6);
                        c7 = _mm512_fmadd_ps(_mm512_set1_ps(a7[p]), b0, c7);
                    }
                    __m512 acc[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
                    for (int r = 0; r < 8; r++) {
                        float *cr = C + (size_t)(i + r) * ldc + j;
                        __m512 r0 = (alpha == 1.0f) ? acc[r] : _mm512_mul_ps(acc[r], va);
                        if (beta != 0.0f) r0 = _mm512_fmadd_ps(vb, _mm512_loadu_ps(cr), r0);
                        _mm512_storeu_ps(cr, r0);
                    }
                } else {
                    __m512 c0[8];
                    for (int r = 0; r < mr; r++) c0[r] = _mm512_setzero_ps();
                    for (int p = 0; p < K; p++) {
                        __m512 b0 = _mm512_maskz_loadu_ps(m0, B + (size_t)p * ldb + j);
                        for (int r = 0; r < mr; r++)
                            c0[r] = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)(i + r) * lda + p]), b0, c0[r]);
                    }
                    for (int r = 0; r < mr; r++) {
                        float *cr = C + (size_t)(i + r) * ldc + j;
                        __m512 r0 = (alpha == 1.0f) ? c0[r] : _mm512_mul_ps(c0[r], va);
                        if (beta != 0.0f) r0 = _mm512_fmadd_ps(vb, _mm512_maskz_loadu_ps(m0, cr), r0);
                        _mm512_mask_storeu_ps(cr, m0, r0);
                    }
                }
            }
            j += nr;
        }
    }
}
#endif

void ood_gemm_f32(
    ood_cpu_pool_t *pool,
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || alpha == 0.0f) {
        for (int i = 0; i < M; i++) {
            float *cr = C + (size_t)i * ldc;
            if (beta == 0.0f) memset(cr, 0, (size_t)N * sizeof(float));
            else if (beta != 1.0f) for (int j = 0; j < N; j++) cr[j] *= beta;
        }
        return;
    }

#if defined(__AVX512F__)
    /* Zero-pack register-resident tiny-GEMM fast paths */
    if (transA == OOD_GEMM_NO_TRANS && transB == OOD_GEMM_NO_TRANS) {
        if (M == 4 && N == 4 && K == 4) {
            gemm_tiny_4x4x4(alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
        if (M == 8 && N == 8 && K == 8) {
            gemm_tiny_8x8x8(alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
        if (M <= 16 && N <= 16 && K <= 32) {
            gemm_tiny_zeropack_avx512(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
    }
#endif

    uint64_t flops = 2ULL * (uint64_t)M * (uint64_t)N * (uint64_t)K;
    int use_par = (pool != NULL && ood_cpu_num_threads(pool) >= 2 && flops >= 262144ULL);

    /* Fast path for Tall-Skinny / LLM Decode (M <= 8, NoTrans/NoTrans) */
    if (M <= 8 && transA == OOD_GEMM_NO_TRANS && transB == OOD_GEMM_NO_TRANS) {
        int tile_n = 64;
        size_t n_tiles = (size_t)((N + tile_n - 1) / tile_n);
        ood_gemm_skinny_ctx_t sctx = {
            .M = M, .N = N, .K = K, .alpha = alpha, .beta = beta,
            .A = A, .lda = lda, .B = B, .ldb = ldb, .C = C, .ldc = ldc,
            .tile_n = tile_n
        };
        if (use_par && n_tiles >= 2) {
            ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 1, .expected_skew = 0 };
            ood_cpu_parallel_for(pool, n_tiles, &dopts, gemm_skinny_worker, &sctx);
        } else {
            gemm_skinny_worker(0, 0, n_tiles, &sctx);
        }
        return;
    }

    int n_mtiles = (M + OOD_MC - 1) / OOD_MC;
    int n_ntiles = (N + OOD_NC - 1) / OOD_NC;
    size_t total_tiles = (size_t)n_mtiles * (size_t)n_ntiles;

    ood_gemm_par_ctx_t gctx = {
        .transA = transA, .transB = transB,
        .M = M, .N = N, .K = K,
        .n_mtiles = n_mtiles, .n_ntiles = n_ntiles,
        .alpha = alpha, .beta = beta,
        .A = A, .lda = lda, .B = B, .ldb = ldb, .C = C, .ldc = ldc
    };

    if (use_par && total_tiles >= 2) {
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 1, .expected_skew = 0 };
        ood_cpu_parallel_for(pool, total_tiles, &dopts, gemm_tile_worker, &gctx);
    } else {
        gemm_tile_worker(0, 0, total_tiles, &gctx);
    }
}

typedef struct {
    const ood_gemm_desc_t *descs;
} ood_gemm_batch_ctx_t;

static void gemm_batch_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    ood_gemm_batch_ctx_t *b = (ood_gemm_batch_ctx_t *)vctx;
    for (size_t i = begin; i < end; i++) {
        const ood_gemm_desc_t *d = &b->descs[i];
        ood_gemm_f32(NULL, d->transA, d->transB, d->M, d->N, d->K,
                     d->alpha, d->A, d->lda, d->B, d->ldb, d->beta, d->C, d->ldc);
    }
}

void ood_gemm_batch_f32(
    ood_cpu_pool_t *pool,
    const ood_gemm_desc_t *descs,
    size_t batch_count
) {
    if (!descs || batch_count == 0) return;
    ood_gemm_batch_ctx_t bctx = { .descs = descs };
    if (pool && ood_cpu_num_threads(pool) >= 2 && batch_count >= 2) {
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 1, .expected_skew = 1 };
        ood_cpu_parallel_for(pool, batch_count, &dopts, gemm_batch_worker, &bctx);
    } else {
        gemm_batch_worker(0, 0, batch_count, &bctx);
    }
}

/* ============================================================================
 * Prepacked AVX-512 INT8 VNNI (vpdpbusd) & Single-Core Causal Fused Dual-INT8
 *   - Supports arbitrary M, N, K (including M=1 LLM Decode & M=128 Prefill)
 *   - Zero intermediate RAM buffers, zero mid-barriers, zero libm dependency
 * ============================================================================ */
#define OOD_I8_MR 8
#define OOD_I8_NR 32
#define OOD_I8_MC 64
#define OOD_I8_NC 256

static inline int ood_round_clamp_i8(double x) {
    int v = (x >= 0.0) ? (int)(x + 0.5) : (int)(x - 0.5);
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    return v;
}

void ood_quantize_dual_i8(
    const float *src, size_t n,
    int8_t *hi, int8_t *lo,
    float *out_scale_hi, float *out_scale_lo
) {
    float amax = 0.0f;
    size_t i = 0;
#if defined(__AVX512F__)
    __m512 vmax = _mm512_setzero_ps();
    __m512i sign_mask = _mm512_set1_epi32(0x7fffffff);
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(src + i);
        __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), sign_mask));
        vmax = _mm512_max_ps(vmax, av);
    }
    amax = _mm512_reduce_max_ps(vmax);
#elif defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vabsq_f32(vld1q_f32(src + i));
        vmax = vmaxq_f32(vmax, v);
    }
    amax = vmaxvq_f32(vmax);
#endif
    for (; i < n; i++) {
        float v = src[i] < 0.0f ? -src[i] : src[i];
        if (v > amax) amax = v;
    }
    if (amax < 1e-12f) {
        memset(hi, 0, n);
        if (lo) memset(lo, 0, n);
        *out_scale_hi = 1.0f;
        if (out_scale_lo) *out_scale_lo = 1.0f;
        return;
    }
    /* hi in [-127, 127], rem in [-0.5/127*amax, +0.5/127*amax] -> lo in [-64, 64] */
    double s_hi_d = (double)amax / 127.0;
    double inv_hi_d = 127.0 / (double)amax;
    double s_lo_d = s_hi_d / 128.0;
    double inv_lo_d = 128.0 / s_hi_d;
    float s_hi = (float)s_hi_d;
    float inv_hi = (float)inv_hi_d;
    float inv_lo = (float)inv_lo_d;
    (void)inv_hi; (void)inv_lo;
    *out_scale_hi = s_hi;
    if (out_scale_lo) *out_scale_lo = (float)s_lo_d;

    i = 0;
    if (lo) {
#if defined(__AVX512F__)
        __m512 vinv_hi = _mm512_set1_ps(inv_hi);
        __m512 vs_hi   = _mm512_set1_ps(s_hi);
        __m512 vinv_lo = _mm512_set1_ps(inv_lo);
        __m512 vmin_c  = _mm512_set1_ps(-127.0f);
        __m512 vmax_c  = _mm512_set1_ps(127.0f);
        for (; i + 16 <= n; i += 16) {
            __m512 v   = _mm512_loadu_ps(src + i);
            __m512 qhf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, vinv_hi), vmin_c), vmax_c);
            __m512i qhi = _mm512_cvtps_epi32(qhf);
            _mm_storeu_si128((__m128i *)(hi + i), _mm512_cvtepi32_epi8(qhi));
            __m512 rem = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(qhi), vs_hi, v);
            __m512 qlf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(rem, vinv_lo), vmin_c), vmax_c);
            __m512i qli = _mm512_cvtps_epi32(qlf);
            _mm_storeu_si128((__m128i *)(lo + i), _mm512_cvtepi32_epi8(qli));
        }
#elif defined(__aarch64__)
        float32x4_t vinv_hi = vdupq_n_f32(inv_hi);
        float32x4_t vs_hi   = vdupq_n_f32(s_hi);
        float32x4_t vinv_lo = vdupq_n_f32(inv_lo);
        float32x4_t vmin_c  = vdupq_n_f32(-127.0f);
        float32x4_t vmax_c  = vdupq_n_f32(127.0f);
        for (; i + 4 <= n; i += 4) {
            float32x4_t v   = vld1q_f32(src + i);
            float32x4_t qhf = vminq_f32(vmaxq_f32(vmulq_f32(v, vinv_hi), vmin_c), vmax_c);
            int32x4_t   qhi = vcvtnq_s32_f32(qhf);
            int16x4_t   qh16 = vmovn_s32(qhi);
            int8x8_t    qh8  = vmovn_s16(vcombine_s16(qh16, qh16));
            vst1_lane_u32((uint32_t *)(hi + i), vreinterpret_u32_s8(qh8), 0);
            float32x4_t rem = vfmsq_f32(v, vcvtq_f32_s32(qhi), vs_hi);
            float32x4_t qlf = vminq_f32(vmaxq_f32(vmulq_f32(rem, vinv_lo), vmin_c), vmax_c);
            int32x4_t   qli = vcvtnq_s32_f32(qlf);
            int16x4_t   ql16 = vmovn_s32(qli);
            int8x8_t    ql8  = vmovn_s16(vcombine_s16(ql16, ql16));
            vst1_lane_u32((uint32_t *)(lo + i), vreinterpret_u32_s8(ql8), 0);
        }
#endif
        for (; i < n; i++) {
            double v = (double)src[i];
            int qh = ood_round_clamp_i8(v * inv_hi_d);
            double rem = v - (double)qh * s_hi_d;
            int ql = ood_round_clamp_i8(rem * inv_lo_d);
            hi[i] = (int8_t)qh;
            lo[i] = (int8_t)ql;
        }
    } else {
#if defined(__AVX512F__)
        __m512 vinv_hi = _mm512_set1_ps(inv_hi);
        __m512 vmin_c  = _mm512_set1_ps(-127.0f);
        __m512 vmax_c  = _mm512_set1_ps(127.0f);
        for (; i + 16 <= n; i += 16) {
            __m512 v   = _mm512_loadu_ps(src + i);
            __m512 qhf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, vinv_hi), vmin_c), vmax_c);
            __m512i qhi = _mm512_cvtps_epi32(qhf);
            _mm_storeu_si128((__m128i *)(hi + i), _mm512_cvtepi32_epi8(qhi));
        }
#elif defined(__aarch64__)
        float32x4_t vinv_hi = vdupq_n_f32(inv_hi);
        float32x4_t vmin_c  = vdupq_n_f32(-127.0f);
        float32x4_t vmax_c  = vdupq_n_f32(127.0f);
        for (; i + 4 <= n; i += 4) {
            float32x4_t v   = vld1q_f32(src + i);
            float32x4_t qhf = vminq_f32(vmaxq_f32(vmulq_f32(v, vinv_hi), vmin_c), vmax_c);
            int32x4_t   qhi = vcvtnq_s32_f32(qhf);
            int16x4_t   qh16 = vmovn_s32(qhi);
            int8x8_t    qh8  = vmovn_s16(vcombine_s16(qh16, qh16));
            vst1_lane_u32((uint32_t *)(hi + i), vreinterpret_u32_s8(qh8), 0);
        }
#endif
        for (; i < n; i++) {
            hi[i] = (int8_t)ood_round_clamp_i8((double)src[i] * inv_hi_d);
        }
    }
}

int ood_gemm_i8_pack_b(int K, int N, const int8_t *B, int ldb, ood_gemm_i8_bpack_t *out) {
    int K_pad = (K + 3) & ~3;
    int N_pad = (N + OOD_I8_NR - 1) & ~(OOD_I8_NR - 1);
    int k4 = K_pad / 4;
    int32_t *data = NULL, *colsum = NULL;
    if (posix_memalign((void **)&data, 64, (size_t)N_pad * (size_t)k4 * sizeof(int32_t)) != 0) return -1;
    if (posix_memalign((void **)&colsum, 64, (size_t)N_pad * sizeof(int32_t)) != 0) { free(data); return -1; }
    memset(colsum, 0, (size_t)N_pad * sizeof(int32_t));

    for (int j = 0; j < N_pad; j += OOD_I8_NR) {
        int32_t *dst = data + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        for (int p = 0; p < k4; p++) {
            int k0 = 4 * p;
            for (int c = 0; c < OOD_I8_NR; c++) {
                int jj = j + c;
                if (jj >= N) {
                    dst[c] = 0;
                    continue;
                }
                int8_t v0 = (k0 + 0 < K) ? B[(size_t)(k0 + 0) * ldb + jj] : 0;
                int8_t v1 = (k0 + 1 < K) ? B[(size_t)(k0 + 1) * ldb + jj] : 0;
                int8_t v2 = (k0 + 2 < K) ? B[(size_t)(k0 + 2) * ldb + jj] : 0;
                int8_t v3 = (k0 + 3 < K) ? B[(size_t)(k0 + 3) * ldb + jj] : 0;
                colsum[jj] += (int32_t)v0 + (int32_t)v1 + (int32_t)v2 + (int32_t)v3;
                uint32_t quad = ((uint32_t)(uint8_t)v0) |
                                ((uint32_t)(uint8_t)v1 << 8) |
                                ((uint32_t)(uint8_t)v2 << 16) |
                                ((uint32_t)(uint8_t)v3 << 24);
                dst[c] = (int32_t)quad;
            }
            dst += OOD_I8_NR;
        }
    }
    for (int j = 0; j < N_pad; j++) colsum[j] *= 128;

    out->K = K; out->N = N;
    out->K_pad = K_pad; out->N_pad = N_pad;
    out->data = data; out->colsum = colsum;
    out->col_scale = NULL;
    return 0;
}

int ood_gemm_i8_pack_b_f32_pc(
    int K, int N, ood_gemm_trans_t transB,
    const float *B, int ldb,
    ood_gemm_i8_bpack_t *out
) {
    int K_pad = (K + 3) & ~3;
    int N_pad = (N + OOD_I8_NR - 1) & ~(OOD_I8_NR - 1);
    int k4 = K_pad / 4;
    int32_t *data = NULL, *colsum = NULL;
    float *col_scale = NULL;
    if (posix_memalign((void **)&data, 64, (size_t)N_pad * (size_t)k4 * sizeof(int32_t)) != 0) return -1;
    if (posix_memalign((void **)&colsum, 64, (size_t)N_pad * sizeof(int32_t)) != 0) { free(data); return -1; }
    if (posix_memalign((void **)&col_scale, 64, (size_t)N_pad * sizeof(float)) != 0) { free(data); free(colsum); return -1; }
    memset(colsum, 0, (size_t)N_pad * sizeof(int32_t));
    memset(col_scale, 0, (size_t)N_pad * sizeof(float));

    float *inv_scales = (float *)malloc((size_t)N_pad * sizeof(float));
    if (!inv_scales) { free(data); free(colsum); free(col_scale); return -1; }

    /* Compute per-output-channel absmax and inverse scale */
    for (int jj = 0; jj < N; jj++) {
        float amax = 0.0f;
        if (transB == OOD_GEMM_TRANS) {
            const float *row = B + (size_t)jj * ldb;
            for (int k = 0; k < K; k++) {
                float v = row[k] < 0.0f ? -row[k] : row[k];
                if (v > amax) amax = v;
            }
        } else {
            for (int k = 0; k < K; k++) {
                float v = B[(size_t)k * ldb + jj];
                if (v < 0.0f) v = -v;
                if (v > amax) amax = v;
            }
        }
        if (amax < 1e-12f) {
            col_scale[jj] = 0.0f;
            inv_scales[jj] = 0.0f;
        } else {
            col_scale[jj] = amax / 127.0f;
            inv_scales[jj] = 127.0f / amax;
        }
    }
    for (int jj = N; jj < N_pad; jj++) {
        col_scale[jj] = 0.0f;
        inv_scales[jj] = 0.0f;
    }

    for (int j = 0; j < N_pad; j += OOD_I8_NR) {
        int32_t *dst = data + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        for (int p = 0; p < k4; p++) {
            int k0 = 4 * p;
            for (int c = 0; c < OOD_I8_NR; c++) {
                int jj = j + c;
                if (jj >= N) {
                    dst[c] = 0;
                    continue;
                }
                float inv = inv_scales[jj];
                float f0, f1, f2, f3;
                if (transB == OOD_GEMM_TRANS) {
                    const float *row = B + (size_t)jj * ldb;
                    f0 = (k0 + 0 < K) ? row[k0 + 0] : 0.0f;
                    f1 = (k0 + 1 < K) ? row[k0 + 1] : 0.0f;
                    f2 = (k0 + 2 < K) ? row[k0 + 2] : 0.0f;
                    f3 = (k0 + 3 < K) ? row[k0 + 3] : 0.0f;
                } else {
                    f0 = (k0 + 0 < K) ? B[(size_t)(k0 + 0) * ldb + jj] : 0.0f;
                    f1 = (k0 + 1 < K) ? B[(size_t)(k0 + 1) * ldb + jj] : 0.0f;
                    f2 = (k0 + 2 < K) ? B[(size_t)(k0 + 2) * ldb + jj] : 0.0f;
                    f3 = (k0 + 3 < K) ? B[(size_t)(k0 + 3) * ldb + jj] : 0.0f;
                }
                int8_t v0 = (int8_t)ood_round_clamp_i8((double)(f0 * inv));
                int8_t v1 = (int8_t)ood_round_clamp_i8((double)(f1 * inv));
                int8_t v2 = (int8_t)ood_round_clamp_i8((double)(f2 * inv));
                int8_t v3 = (int8_t)ood_round_clamp_i8((double)(f3 * inv));
                colsum[jj] += (int32_t)v0 + (int32_t)v1 + (int32_t)v2 + (int32_t)v3;
                uint32_t quad = ((uint32_t)(uint8_t)v0) |
                                ((uint32_t)(uint8_t)v1 << 8) |
                                ((uint32_t)(uint8_t)v2 << 16) |
                                ((uint32_t)(uint8_t)v3 << 24);
                dst[c] = (int32_t)quad;
            }
            dst += OOD_I8_NR;
        }
    }
    for (int j = 0; j < N_pad; j++) colsum[j] *= 128;
    free(inv_scales);

    out->K = K; out->N = N;
    out->K_pad = K_pad; out->N_pad = N_pad;
    out->data = data; out->colsum = colsum;
    out->col_scale = col_scale;
    return 0;
}

void ood_gemm_i8_free_b(ood_gemm_i8_bpack_t *bp) {
    if (!bp) return;
    free(bp->data);
    free(bp->colsum);
    free(bp->col_scale);
    memset(bp, 0, sizeof(*bp));
}

void ood_quantize_rows_i8(
    const float *A, int M, int K, int lda,
    int8_t *A_i8, float *row_scales
) {
    for (int m = 0; m < M; m++) {
        const float *src = A + (size_t)m * lda;
        int8_t *dst = A_i8 + (size_t)m * K;
        float amax = 0.0f;
        int k = 0;
#if defined(__AVX512F__)
        __m512 vmax = _mm512_setzero_ps();
        __m512i sign_mask = _mm512_set1_epi32(0x7fffffff);
        for (; k + 16 <= K; k += 16) {
            __m512 v = _mm512_loadu_ps(src + k);
            __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), sign_mask));
            vmax = _mm512_max_ps(vmax, av);
        }
        amax = _mm512_reduce_max_ps(vmax);
#endif
        for (; k < K; k++) {
            float v = src[k] < 0.0f ? -src[k] : src[k];
            if (v > amax) amax = v;
        }
        if (amax < 1e-12f) {
            row_scales[m] = 0.0f;
            memset(dst, 0, (size_t)K);
            continue;
        }
        row_scales[m] = amax / 127.0f;
        float inv = 127.0f / amax;
        k = 0;
#if defined(__AVX512F__)
        __m512 vinv = _mm512_set1_ps(inv);
        __m512 vmin = _mm512_set1_ps(-127.0f);
        __m512 vmax_c = _mm512_set1_ps(127.0f);
        for (; k + 16 <= K; k += 16) {
            __m512 v = _mm512_mul_ps(_mm512_loadu_ps(src + k), vinv);
            v = _mm512_min_ps(_mm512_max_ps(v, vmin), vmax_c);
            __m512i vi = _mm512_cvtps_epi32(v);
            __m128i vb = _mm512_cvtepi32_epi8(vi);
            _mm_storeu_si128((__m128i *)(dst + k), vb);
        }
#endif
        for (; k < K; k++) {
            dst[k] = (int8_t)ood_round_clamp_i8((double)(src[k] * inv));
        }
    }
}

static void ood_pack_A_u8_strip(int mc, int K, int K_pad, const int8_t *A, int lda, int32_t *packA) {
    int k4 = K_pad / 4;
    for (int i = 0; i < mc; i += OOD_I8_MR) {
        int mr = (mc - i < OOD_I8_MR) ? (mc - i) : OOD_I8_MR;
        int32_t *dst = packA + (size_t)(i / OOD_I8_MR) * (size_t)k4 * OOD_I8_MR;
        for (int p = 0; p < k4; p++) {
            int k0 = 4 * p;
            if (k0 + 4 <= K) {
                for (int r = 0; r < mr; r++) {
                    uint32_t q;
                    memcpy(&q, A + (size_t)(i + r) * lda + k0, 4);
                    dst[r] = (int32_t)(q ^ 0x80808080u);
                }
            } else {
                for (int r = 0; r < mr; r++) {
                    const int8_t *ar = A + (size_t)(i + r) * lda;
                    uint8_t u0 = (k0 + 0 < K) ? (uint8_t)(ar[k0 + 0] ^ 0x80u) : 0x80u;
                    uint8_t u1 = (k0 + 1 < K) ? (uint8_t)(ar[k0 + 1] ^ 0x80u) : 0x80u;
                    uint8_t u2 = (k0 + 2 < K) ? (uint8_t)(ar[k0 + 2] ^ 0x80u) : 0x80u;
                    uint8_t u3 = (k0 + 3 < K) ? (uint8_t)(ar[k0 + 3] ^ 0x80u) : 0x80u;
                    dst[r] = (int32_t)((uint32_t)u0 | ((uint32_t)u1 << 8) | ((uint32_t)u2 << 16) | ((uint32_t)u3 << 24));
                }
            }
            for (int r = mr; r < OOD_I8_MR; r++) dst[r] = (int32_t)0x80808080u;
            dst += OOD_I8_MR;
        }
    }
}

typedef struct {
    int32_t *pa_hi;
    int32_t *pa_lo;
    size_t   cap_hi;
    size_t   cap_lo;
} ood_gemm_i8_tls_t;

static _Thread_local int32_t          *t_i8_pa_hi = NULL;
static _Thread_local int32_t          *t_i8_pa_lo = NULL;
static _Thread_local ood_gemm_i8_tls_t *t_i8_tls  = NULL;
static pthread_key_t                   g_gemm_i8_tls_key;
static pthread_once_t                  g_gemm_i8_tls_once = PTHREAD_ONCE_INIT;

static void gemm_i8_tls_dtor(void *ptr) {
    ood_gemm_i8_tls_t *t = (ood_gemm_i8_tls_t *)ptr;
    if (!t) return;
    free(t->pa_hi);
    free(t->pa_lo);
    free(t);
}

static void gemm_i8_tls_key_init(void) {
    pthread_key_create(&g_gemm_i8_tls_key, gemm_i8_tls_dtor);
}

static int ensure_tls_i8_pack(size_t need_elems, int need_lo) {
    if (!t_i8_tls) {
        pthread_once(&g_gemm_i8_tls_once, gemm_i8_tls_key_init);
        t_i8_tls = (ood_gemm_i8_tls_t *)calloc(1, sizeof(ood_gemm_i8_tls_t));
        if (!t_i8_tls) return 0;
        pthread_setspecific(g_gemm_i8_tls_key, t_i8_tls);
    }
    if (t_i8_tls->cap_hi < need_elems) {
        free(t_i8_tls->pa_hi);
        t_i8_tls->pa_hi = NULL;
        t_i8_tls->cap_hi = 0;
        if (posix_memalign((void **)&t_i8_tls->pa_hi, 64, need_elems * sizeof(int32_t)) != 0) return 0;
        t_i8_tls->cap_hi = need_elems;
        t_i8_pa_hi = t_i8_tls->pa_hi;
    }
    if (need_lo && t_i8_tls->cap_lo < need_elems) {
        free(t_i8_tls->pa_lo);
        t_i8_tls->pa_lo = NULL;
        t_i8_tls->cap_lo = 0;
        if (posix_memalign((void **)&t_i8_tls->pa_lo, 64, need_elems * sizeof(int32_t)) != 0) return 0;
        t_i8_tls->cap_lo = need_elems;
        t_i8_pa_lo = t_i8_tls->pa_lo;
    }
    return 1;
}

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
static inline void uk_vnni_i8_f32_8x32(
    int k4, const int32_t *pa, const int32_t *pb, const int32_t *cs,
    float scale, float beta, const float *row_scales, const float *col_scales,
    float *C, int ldc, int mr, int nr
) {
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
    __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512();
    __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512();
    __m512i c60 = _mm512_setzero_si512(), c61 = _mm512_setzero_si512();
    __m512i c70 = _mm512_setzero_si512(), c71 = _mm512_setzero_si512();

    if (mr == 1) {
        /* 2-way K-unrolled independent accumulators + SW prefetch to hide vpdpbusd 5-cycle latency */
        __m512i d00 = _mm512_setzero_si512(), d01 = _mm512_setzero_si512();
        int p = 0;
        for (; p + 2 <= k4; p += 2) {
            _mm_prefetch((const char *)(pb + 128), _MM_HINT_T0);
            _mm_prefetch((const char *)(pb + 144), _MM_HINT_T0);
            __m512i a0 = _mm512_set1_epi32(pa[0]);
            __m512i b00 = _mm512_loadu_si512((const void *)pb);
            __m512i b01 = _mm512_loadu_si512((const void *)(pb + 16));
            c00 = _mm512_dpbusd_epi32(c00, a0, b00);
            c01 = _mm512_dpbusd_epi32(c01, a0, b01);

            __m512i a1 = _mm512_set1_epi32(pa[OOD_I8_MR]);
            __m512i b10 = _mm512_loadu_si512((const void *)(pb + OOD_I8_NR));
            __m512i b11 = _mm512_loadu_si512((const void *)(pb + OOD_I8_NR + 16));
            d00 = _mm512_dpbusd_epi32(d00, a1, b10);
            d01 = _mm512_dpbusd_epi32(d01, a1, b11);

            pa += 2 * OOD_I8_MR;
            pb += 2 * OOD_I8_NR;
        }
        for (; p < k4; p++) {
            __m512i b0 = _mm512_loadu_si512((const void *)pb);
            __m512i b1 = _mm512_loadu_si512((const void *)(pb + 16));
            __m512i a = _mm512_set1_epi32(pa[0]);
            c00 = _mm512_dpbusd_epi32(c00, a, b0);
            c01 = _mm512_dpbusd_epi32(c01, a, b1);
            pa += OOD_I8_MR; pb += OOD_I8_NR;
        }
        c00 = _mm512_add_epi32(c00, d00);
        c01 = _mm512_add_epi32(c01, d01);
    } else {
        int p = 0;
        for (; p + 2 <= k4; p += 2) {
            _mm_prefetch((const char *)(pb + 128), _MM_HINT_T0);
            _mm_prefetch((const char *)(pb + 144), _MM_HINT_T0);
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

            __m512i b2 = _mm512_loadu_si512((const void *)(pb + OOD_I8_NR));
            __m512i b3 = _mm512_loadu_si512((const void *)(pb + OOD_I8_NR + 16));
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 0]); c00 = _mm512_dpbusd_epi32(c00, a, b2); c01 = _mm512_dpbusd_epi32(c01, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 1]); c10 = _mm512_dpbusd_epi32(c10, a, b2); c11 = _mm512_dpbusd_epi32(c11, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 2]); c20 = _mm512_dpbusd_epi32(c20, a, b2); c21 = _mm512_dpbusd_epi32(c21, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 3]); c30 = _mm512_dpbusd_epi32(c30, a, b2); c31 = _mm512_dpbusd_epi32(c31, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 4]); c40 = _mm512_dpbusd_epi32(c40, a, b2); c41 = _mm512_dpbusd_epi32(c41, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 5]); c50 = _mm512_dpbusd_epi32(c50, a, b2); c51 = _mm512_dpbusd_epi32(c51, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 6]); c60 = _mm512_dpbusd_epi32(c60, a, b2); c61 = _mm512_dpbusd_epi32(c61, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 7]); c70 = _mm512_dpbusd_epi32(c70, a, b2); c71 = _mm512_dpbusd_epi32(c71, a, b3);
            pa += 2 * OOD_I8_MR; pb += 2 * OOD_I8_NR;
        }
        for (; p < k4; p++) {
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
            pa += OOD_I8_MR; pb += OOD_I8_NR;
        }
    }

    __m512i acc[8][2] = {{c00,c01},{c10,c11},{c20,c21},{c30,c31},{c40,c41},{c50,c51},{c60,c61},{c70,c71}};
    __m512i cs0 = _mm512_loadu_si512((const void *)cs);
    __m512i cs1 = _mm512_loadu_si512((const void *)(cs + 16));

    if (row_scales && col_scales) {
        __m512 vc0 = _mm512_loadu_ps(col_scales);
        __m512 vc1 = _mm512_loadu_ps(col_scales + 16);
        if (nr == OOD_I8_NR) {
            for (int r = 0; r < mr; r++) {
                float *cr = C + (size_t)r * ldc;
                __m512 vr = _mm512_set1_ps(row_scales[r]);
                __m512 s0 = _mm512_mul_ps(vr, vc0);
                __m512 s1 = _mm512_mul_ps(vr, vc1);
                _mm512_storeu_ps(cr,      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][0], cs0)), s0));
                _mm512_storeu_ps(cr + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][1], cs1)), s1));
            }
        } else {
            __mmask16 m0 = (nr >= 16) ? 0xFFFFu : (uint16_t)((1u << nr) - 1u);
            __mmask16 m1 = (nr > 16)  ? (uint16_t)((1u << (nr - 16)) - 1u) : 0u;
            for (int r = 0; r < mr; r++) {
                float *cr = C + (size_t)r * ldc;
                __m512 vr = _mm512_set1_ps(row_scales[r]);
                if (m0) _mm512_mask_storeu_ps(cr,      m0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][0], cs0)), _mm512_mul_ps(vr, vc0)));
                if (m1) _mm512_mask_storeu_ps(cr + 16, m1, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][1], cs1)), _mm512_mul_ps(vr, vc1)));
            }
        }
        return;
    }

    __m512 vs = _mm512_set1_ps(scale);
    if (nr == OOD_I8_NR) {
        if (beta == 0.0f) {
            for (int r = 0; r < mr; r++) {
                float *cr = C + (size_t)r * ldc;
                _mm512_storeu_ps(cr,      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][0], cs0)), vs));
                _mm512_storeu_ps(cr + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][1], cs1)), vs));
            }
        } else {
            __m512 vb = _mm512_set1_ps(beta);
            for (int r = 0; r < mr; r++) {
                float *cr = C + (size_t)r * ldc;
                __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][0], cs0)), vs);
                __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][1], cs1)), vs);
                _mm512_storeu_ps(cr,      _mm512_fmadd_ps(vb, _mm512_loadu_ps(cr),      f0));
                _mm512_storeu_ps(cr + 16, _mm512_fmadd_ps(vb, _mm512_loadu_ps(cr + 16), f1));
            }
        }
    } else {
        __mmask16 m0 = (nr >= 16) ? 0xFFFFu : (uint16_t)((1u << nr) - 1u);
        __mmask16 m1 = (nr > 16)  ? (uint16_t)((1u << (nr - 16)) - 1u) : 0u;
        __m512 vb = _mm512_set1_ps(beta);
        for (int r = 0; r < mr; r++) {
            float *cr = C + (size_t)r * ldc;
            if (m0) {
                __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][0], cs0)), vs);
                if (beta != 0.0f) f0 = _mm512_fmadd_ps(vb, _mm512_maskz_loadu_ps(m0, cr), f0);
                _mm512_mask_storeu_ps(cr, m0, f0);
            }
            if (m1) {
                __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][1], cs1)), vs);
                if (beta != 0.0f) f1 = _mm512_fmadd_ps(vb, _mm512_maskz_loadu_ps(m1, cr + 16), f1);
                _mm512_mask_storeu_ps(cr + 16, m1, f1);
            }
        }
    }
}

static inline void uk_dual_i8_fused_f32_8x32(
    int k4,
    const int32_t *pa_hi, const int32_t *pa_lo,
    const int32_t *pb_hi, const int32_t *pb_lo,
    const int32_t *cs_hi, const int32_t *cs_lo,
    float s_hh, float s_hl, float beta,
    float *C, int ldc, int mr, int nr
) {
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
    __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512();
    __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512();
    __m512i c60 = _mm512_setzero_si512(), c61 = _mm512_setzero_si512();
    __m512i c70 = _mm512_setzero_si512(), c71 = _mm512_setzero_si512();

    /* Pass 1: A_hi * B_hi */
    const int32_t *pa = pa_hi, *pb = pb_hi;
    if (mr == 1) {
        __m512i d00 = _mm512_setzero_si512(), d01 = _mm512_setzero_si512();
        int p = 0;
        for (; p + 2 <= k4; p += 2) {
            _mm_prefetch((const char *)(pb + 128), _MM_HINT_T0);
            __m512i a0 = _mm512_set1_epi32(pa[0]);
            c00 = _mm512_dpbusd_epi32(c00, a0, _mm512_loadu_si512((const void *)pb));
            c01 = _mm512_dpbusd_epi32(c01, a0, _mm512_loadu_si512((const void *)(pb + 16)));
            __m512i a1 = _mm512_set1_epi32(pa[OOD_I8_MR]);
            d00 = _mm512_dpbusd_epi32(d00, a1, _mm512_loadu_si512((const void *)(pb + OOD_I8_NR)));
            d01 = _mm512_dpbusd_epi32(d01, a1, _mm512_loadu_si512((const void *)(pb + OOD_I8_NR + 16)));
            pa += 2 * OOD_I8_MR; pb += 2 * OOD_I8_NR;
        }
        for (; p < k4; p++) {
            __m512i a = _mm512_set1_epi32(pa[0]);
            c00 = _mm512_dpbusd_epi32(c00, a, _mm512_loadu_si512((const void *)pb));
            c01 = _mm512_dpbusd_epi32(c01, a, _mm512_loadu_si512((const void *)(pb + 16)));
            pa += OOD_I8_MR; pb += OOD_I8_NR;
        }
        c00 = _mm512_add_epi32(c00, d00);
        c01 = _mm512_add_epi32(c01, d01);
    } else {
        int p = 0;
        for (; p + 2 <= k4; p += 2) {
            _mm_prefetch((const char *)(pb + 128), _MM_HINT_T0);
            _mm_prefetch((const char *)(pb + 144), _MM_HINT_T0);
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
            __m512i b2 = _mm512_loadu_si512((const void *)(pb + OOD_I8_NR));
            __m512i b3 = _mm512_loadu_si512((const void *)(pb + OOD_I8_NR + 16));
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 0]); c00 = _mm512_dpbusd_epi32(c00, a, b2); c01 = _mm512_dpbusd_epi32(c01, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 1]); c10 = _mm512_dpbusd_epi32(c10, a, b2); c11 = _mm512_dpbusd_epi32(c11, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 2]); c20 = _mm512_dpbusd_epi32(c20, a, b2); c21 = _mm512_dpbusd_epi32(c21, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 3]); c30 = _mm512_dpbusd_epi32(c30, a, b2); c31 = _mm512_dpbusd_epi32(c31, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 4]); c40 = _mm512_dpbusd_epi32(c40, a, b2); c41 = _mm512_dpbusd_epi32(c41, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 5]); c50 = _mm512_dpbusd_epi32(c50, a, b2); c51 = _mm512_dpbusd_epi32(c51, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 6]); c60 = _mm512_dpbusd_epi32(c60, a, b2); c61 = _mm512_dpbusd_epi32(c61, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 7]); c70 = _mm512_dpbusd_epi32(c70, a, b2); c71 = _mm512_dpbusd_epi32(c71, a, b3);
            pa += 2 * OOD_I8_MR; pb += 2 * OOD_I8_NR;
        }
        for (; p < k4; p++) {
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
            pa += OOD_I8_MR; pb += OOD_I8_NR;
        }
    }

    _Alignas(64) int32_t hh_mem[8][32];
    {
        __m512i cs_h0 = _mm512_loadu_si512((const void *)cs_hi);
        __m512i cs_h1 = _mm512_loadu_si512((const void *)(cs_hi + 16));
        _mm512_store_si512((void *)&hh_mem[0][0],  _mm512_sub_epi32(c00, cs_h0));
        _mm512_store_si512((void *)&hh_mem[0][16], _mm512_sub_epi32(c01, cs_h1));
        _mm512_store_si512((void *)&hh_mem[1][0],  _mm512_sub_epi32(c10, cs_h0));
        _mm512_store_si512((void *)&hh_mem[1][16], _mm512_sub_epi32(c11, cs_h1));
        _mm512_store_si512((void *)&hh_mem[2][0],  _mm512_sub_epi32(c20, cs_h0));
        _mm512_store_si512((void *)&hh_mem[2][16], _mm512_sub_epi32(c21, cs_h1));
        _mm512_store_si512((void *)&hh_mem[3][0],  _mm512_sub_epi32(c30, cs_h0));
        _mm512_store_si512((void *)&hh_mem[3][16], _mm512_sub_epi32(c31, cs_h1));
        _mm512_store_si512((void *)&hh_mem[4][0],  _mm512_sub_epi32(c40, cs_h0));
        _mm512_store_si512((void *)&hh_mem[4][16], _mm512_sub_epi32(c41, cs_h1));
        _mm512_store_si512((void *)&hh_mem[5][0],  _mm512_sub_epi32(c50, cs_h0));
        _mm512_store_si512((void *)&hh_mem[5][16], _mm512_sub_epi32(c51, cs_h1));
        _mm512_store_si512((void *)&hh_mem[6][0],  _mm512_sub_epi32(c60, cs_h0));
        _mm512_store_si512((void *)&hh_mem[6][16], _mm512_sub_epi32(c61, cs_h1));
        _mm512_store_si512((void *)&hh_mem[7][0],  _mm512_sub_epi32(c70, cs_h0));
        _mm512_store_si512((void *)&hh_mem[7][16], _mm512_sub_epi32(c71, cs_h1));
    }
    /* Release all 16 ZMM registers before Pass 2 & Pass 3 so inner loops have zero spills */
    __asm__ __volatile__("" : "+m"(hh_mem));

    /* Pass 2 (A_lo * B_hi) + Pass 3 (A_hi * B_lo) accumulated straight in ZMM regs */
    c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = _mm512_setzero_si512();
    c40 = c41 = c50 = c51 = c60 = c61 = c70 = c71 = _mm512_setzero_si512();

    pa = pa_lo; pb = pb_hi;
    if (mr == 1) {
        __m512i d00 = _mm512_setzero_si512(), d01 = _mm512_setzero_si512();
        int p = 0;
        for (; p + 2 <= k4; p += 2) {
            __m512i a0 = _mm512_set1_epi32(pa[0]);
            c00 = _mm512_dpbusd_epi32(c00, a0, _mm512_loadu_si512((const void *)pb));
            c01 = _mm512_dpbusd_epi32(c01, a0, _mm512_loadu_si512((const void *)(pb + 16)));
            __m512i a1 = _mm512_set1_epi32(pa[OOD_I8_MR]);
            d00 = _mm512_dpbusd_epi32(d00, a1, _mm512_loadu_si512((const void *)(pb + OOD_I8_NR)));
            d01 = _mm512_dpbusd_epi32(d01, a1, _mm512_loadu_si512((const void *)(pb + OOD_I8_NR + 16)));
            pa += 2 * OOD_I8_MR; pb += 2 * OOD_I8_NR;
        }
        for (; p < k4; p++) {
            __m512i a = _mm512_set1_epi32(pa[0]);
            c00 = _mm512_dpbusd_epi32(c00, a, _mm512_loadu_si512((const void *)pb));
            c01 = _mm512_dpbusd_epi32(c01, a, _mm512_loadu_si512((const void *)(pb + 16)));
            pa += OOD_I8_MR; pb += OOD_I8_NR;
        }
        pa = pa_hi; pb = pb_lo;
        p = 0;
        for (; p + 2 <= k4; p += 2) {
            _mm_prefetch((const char *)(pb + 128), _MM_HINT_T0);
            __m512i a0 = _mm512_set1_epi32(pa[0]);
            c00 = _mm512_dpbusd_epi32(c00, a0, _mm512_loadu_si512((const void *)pb));
            c01 = _mm512_dpbusd_epi32(c01, a0, _mm512_loadu_si512((const void *)(pb + 16)));
            __m512i a1 = _mm512_set1_epi32(pa[OOD_I8_MR]);
            d00 = _mm512_dpbusd_epi32(d00, a1, _mm512_loadu_si512((const void *)(pb + OOD_I8_NR)));
            d01 = _mm512_dpbusd_epi32(d01, a1, _mm512_loadu_si512((const void *)(pb + OOD_I8_NR + 16)));
            pa += 2 * OOD_I8_MR; pb += 2 * OOD_I8_NR;
        }
        for (; p < k4; p++) {
            __m512i a = _mm512_set1_epi32(pa[0]);
            c00 = _mm512_dpbusd_epi32(c00, a, _mm512_loadu_si512((const void *)pb));
            c01 = _mm512_dpbusd_epi32(c01, a, _mm512_loadu_si512((const void *)(pb + 16)));
            pa += OOD_I8_MR; pb += OOD_I8_NR;
        }
        c00 = _mm512_add_epi32(c00, d00);
        c01 = _mm512_add_epi32(c01, d01);
    } else {
        for (int p = 0; p + 2 <= k4; p += 2) {
            _mm_prefetch((const char *)(pb + 128), _MM_HINT_T0);
            _mm_prefetch((const char *)(pb + 144), _MM_HINT_T0);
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
            __m512i b2 = _mm512_loadu_si512((const void *)(pb + OOD_I8_NR));
            __m512i b3 = _mm512_loadu_si512((const void *)(pb + OOD_I8_NR + 16));
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 0]); c00 = _mm512_dpbusd_epi32(c00, a, b2); c01 = _mm512_dpbusd_epi32(c01, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 1]); c10 = _mm512_dpbusd_epi32(c10, a, b2); c11 = _mm512_dpbusd_epi32(c11, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 2]); c20 = _mm512_dpbusd_epi32(c20, a, b2); c21 = _mm512_dpbusd_epi32(c21, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 3]); c30 = _mm512_dpbusd_epi32(c30, a, b2); c31 = _mm512_dpbusd_epi32(c31, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 4]); c40 = _mm512_dpbusd_epi32(c40, a, b2); c41 = _mm512_dpbusd_epi32(c41, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 5]); c50 = _mm512_dpbusd_epi32(c50, a, b2); c51 = _mm512_dpbusd_epi32(c51, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 6]); c60 = _mm512_dpbusd_epi32(c60, a, b2); c61 = _mm512_dpbusd_epi32(c61, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 7]); c70 = _mm512_dpbusd_epi32(c70, a, b2); c71 = _mm512_dpbusd_epi32(c71, a, b3);
            pa += 2 * OOD_I8_MR; pb += 2 * OOD_I8_NR;
        }
        if (k4 & 1) {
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
        }
        pa = pa_hi; pb = pb_lo;
        for (int p = 0; p + 2 <= k4; p += 2) {
            _mm_prefetch((const char *)(pb + 128), _MM_HINT_T0);
            _mm_prefetch((const char *)(pb + 144), _MM_HINT_T0);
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
            __m512i b2 = _mm512_loadu_si512((const void *)(pb + OOD_I8_NR));
            __m512i b3 = _mm512_loadu_si512((const void *)(pb + OOD_I8_NR + 16));
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 0]); c00 = _mm512_dpbusd_epi32(c00, a, b2); c01 = _mm512_dpbusd_epi32(c01, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 1]); c10 = _mm512_dpbusd_epi32(c10, a, b2); c11 = _mm512_dpbusd_epi32(c11, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 2]); c20 = _mm512_dpbusd_epi32(c20, a, b2); c21 = _mm512_dpbusd_epi32(c21, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 3]); c30 = _mm512_dpbusd_epi32(c30, a, b2); c31 = _mm512_dpbusd_epi32(c31, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 4]); c40 = _mm512_dpbusd_epi32(c40, a, b2); c41 = _mm512_dpbusd_epi32(c41, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 5]); c50 = _mm512_dpbusd_epi32(c50, a, b2); c51 = _mm512_dpbusd_epi32(c51, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 6]); c60 = _mm512_dpbusd_epi32(c60, a, b2); c61 = _mm512_dpbusd_epi32(c61, a, b3);
            a = _mm512_set1_epi32(pa[OOD_I8_MR + 7]); c70 = _mm512_dpbusd_epi32(c70, a, b2); c71 = _mm512_dpbusd_epi32(c71, a, b3);
            pa += 2 * OOD_I8_MR; pb += 2 * OOD_I8_NR;
        }
        if (k4 & 1) {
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
        }
    }

    __m512i cs_b0 = _mm512_add_epi32(_mm512_loadu_si512((const void *)cs_hi),
                                     _mm512_loadu_si512((const void *)cs_lo));
    __m512i cs_b1 = _mm512_add_epi32(_mm512_loadu_si512((const void *)(cs_hi + 16)),
                                     _mm512_loadu_si512((const void *)(cs_lo + 16)));
    __m512 vs_hh = _mm512_set1_ps(s_hh);
    __m512 vs_hl = _mm512_set1_ps(s_hl);

    if (nr == OOD_I8_NR && mr == OOD_I8_MR) {
        if (beta == 0.0f) {
            #define OOD_DUAL_STORE_ROW(R, H0, H1) do { \
                float *cr_ = C + (size_t)(R) * ldc; \
                __m512 hh0_ = _mm512_cvtepi32_ps(_mm512_load_si512((const void *)&hh_mem[R][0])); \
                __m512 hh1_ = _mm512_cvtepi32_ps(_mm512_load_si512((const void *)&hh_mem[R][16])); \
                _mm512_storeu_ps(cr_,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(H0, cs_b0)), vs_hl, _mm512_mul_ps(hh0_, vs_hh))); \
                _mm512_storeu_ps(cr_ + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(H1, cs_b1)), vs_hl, _mm512_mul_ps(hh1_, vs_hh))); \
            } while (0)
            OOD_DUAL_STORE_ROW(0, c00, c01); OOD_DUAL_STORE_ROW(1, c10, c11);
            OOD_DUAL_STORE_ROW(2, c20, c21); OOD_DUAL_STORE_ROW(3, c30, c31);
            OOD_DUAL_STORE_ROW(4, c40, c41); OOD_DUAL_STORE_ROW(5, c50, c51);
            OOD_DUAL_STORE_ROW(6, c60, c61); OOD_DUAL_STORE_ROW(7, c70, c71);
            #undef OOD_DUAL_STORE_ROW
        } else {
            __m512 vb = _mm512_set1_ps(beta);
            #define OOD_DUAL_ACC_ROW(R, H0, H1) do { \
                float *cr_ = C + (size_t)(R) * ldc; \
                __m512 hh0_ = _mm512_cvtepi32_ps(_mm512_load_si512((const void *)&hh_mem[R][0])); \
                __m512 hh1_ = _mm512_cvtepi32_ps(_mm512_load_si512((const void *)&hh_mem[R][16])); \
                __m512 f0_ = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(H0, cs_b0)), vs_hl, _mm512_mul_ps(hh0_, vs_hh)); \
                __m512 f1_ = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(H1, cs_b1)), vs_hl, _mm512_mul_ps(hh1_, vs_hh)); \
                _mm512_storeu_ps(cr_,      _mm512_fmadd_ps(vb, _mm512_loadu_ps(cr_),      f0_)); \
                _mm512_storeu_ps(cr_ + 16, _mm512_fmadd_ps(vb, _mm512_loadu_ps(cr_ + 16), f1_)); \
            } while (0)
            OOD_DUAL_ACC_ROW(0, c00, c01); OOD_DUAL_ACC_ROW(1, c10, c11);
            OOD_DUAL_ACC_ROW(2, c20, c21); OOD_DUAL_ACC_ROW(3, c30, c31);
            OOD_DUAL_ACC_ROW(4, c40, c41); OOD_DUAL_ACC_ROW(5, c50, c51);
            OOD_DUAL_ACC_ROW(6, c60, c61); OOD_DUAL_ACC_ROW(7, c70, c71);
            #undef OOD_DUAL_ACC_ROW
        }
    } else {
        __m512i hl[8][2] = {{c00,c01},{c10,c11},{c20,c21},{c30,c31},{c40,c41},{c50,c51},{c60,c61},{c70,c71}};
        __mmask16 m0 = (nr >= 16) ? 0xFFFFu : (uint16_t)((1u << nr) - 1u);
        __mmask16 m1 = (nr > 16)  ? (uint16_t)((1u << (nr - 16)) - 1u) : 0u;
        __m512 vb = _mm512_set1_ps(beta);
        for (int r = 0; r < mr; r++) {
            float *cr = C + (size_t)r * ldc;
            if (m0) {
                __m512 hh0 = _mm512_cvtepi32_ps(_mm512_load_si512((const void *)&hh_mem[r][0]));
                __m512 f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(hl[r][0], cs_b0)), vs_hl,
                                            _mm512_mul_ps(hh0, vs_hh));
                if (beta != 0.0f) f0 = _mm512_fmadd_ps(vb, _mm512_maskz_loadu_ps(m0, cr), f0);
                _mm512_mask_storeu_ps(cr, m0, f0);
            }
            if (m1) {
                __m512 hh1 = _mm512_cvtepi32_ps(_mm512_load_si512((const void *)&hh_mem[r][16]));
                __m512 f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(hl[r][1], cs_b1)), vs_hl,
                                            _mm512_mul_ps(hh1, vs_hh));
                if (beta != 0.0f) f1 = _mm512_fmadd_ps(vb, _mm512_maskz_loadu_ps(m1, cr + 16), f1);
                _mm512_mask_storeu_ps(cr + 16, m1, f1);
            }
        }
    }
}
#endif

#if defined(__AVX2__) && !(defined(__AVX512VNNI__) && defined(__AVX512F__))
/* AVX2 / AVX-VNNI 4x16 INT8 -> FP32 microkernel (zero stack spills, 8 YMM acc) */
static inline void uk_avx2_i8_f32_8x32(
    int k4,
    const int32_t *pa_hi,
    const int32_t *pb_hi,
    const int32_t *cs_hi,
    float s_hh, float beta,
    const float *rs_f, const float *cs_f,
    float *cptr, int ldc, int mr, int nr
) {
#if !defined(__AVXVNNI__)
    const __m256i v_ones  = _mm256_set1_epi16(1);
    (void)cs_hi;
#define OOD_AVX2_SDOT4(acc, a_s, a_abs, b) do { \
    __m256i _bs  = _mm256_sign_epi8((b), (a_s)); \
    __m256i _p16 = _mm256_maddubs_epi16((a_abs), _bs); \
    (acc) = _mm256_add_epi32((acc), _mm256_madd_epi16(_p16, v_ones)); \
} while (0)
#endif
    for (int c0 = 0; c0 < nr; c0 += 16) {
        int rem_c = nr - c0;
#if defined(__AVXVNNI__)
        __m256i vcs0 = _mm256_loadu_si256((const __m256i *)(cs_hi + c0));
        __m256i vcs1 = _mm256_loadu_si256((const __m256i *)(cs_hi + c0 + 8));
#endif
        for (int r0 = 0; r0 < mr; r0 += 4) {
            int rem_r = (mr - r0 < 4) ? (mr - r0) : 4;
            const int32_t *pah = pa_hi + r0;
            const int32_t *pbh = pb_hi + c0;

            __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
            __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
            __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
            __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();

            if (rem_r == 4) {
                for (int p = 0; p < k4; p++) {
                    __m256i b0 = _mm256_loadu_si256((const __m256i *)pbh);
                    __m256i b1 = _mm256_loadu_si256((const __m256i *)(pbh + 8));
#if defined(__AVXVNNI__)
                    __m256i a0 = _mm256_set1_epi32(pah[0]);
                    c00 = _mm256_dpbusd_epi32(c00, a0, b0); c01 = _mm256_dpbusd_epi32(c01, a0, b1);
                    __m256i a1 = _mm256_set1_epi32(pah[1]);
                    c10 = _mm256_dpbusd_epi32(c10, a1, b0); c11 = _mm256_dpbusd_epi32(c11, a1, b1);
                    __m256i a2 = _mm256_set1_epi32(pah[2]);
                    c20 = _mm256_dpbusd_epi32(c20, a2, b0); c21 = _mm256_dpbusd_epi32(c21, a2, b1);
                    __m256i a3 = _mm256_set1_epi32(pah[3]);
                    c30 = _mm256_dpbusd_epi32(c30, a3, b0); c31 = _mm256_dpbusd_epi32(c31, a3, b1);
#else
                    __m256i as0 = _mm256_set1_epi32((int)((uint32_t)pah[0] ^ 0x80808080u));
                    __m256i aa0 = _mm256_abs_epi8(as0);
                    OOD_AVX2_SDOT4(c00, as0, aa0, b0); OOD_AVX2_SDOT4(c01, as0, aa0, b1);

                    __m256i as1 = _mm256_set1_epi32((int)((uint32_t)pah[1] ^ 0x80808080u));
                    __m256i aa1 = _mm256_abs_epi8(as1);
                    OOD_AVX2_SDOT4(c10, as1, aa1, b0); OOD_AVX2_SDOT4(c11, as1, aa1, b1);

                    __m256i as2 = _mm256_set1_epi32((int)((uint32_t)pah[2] ^ 0x80808080u));
                    __m256i aa2 = _mm256_abs_epi8(as2);
                    OOD_AVX2_SDOT4(c20, as2, aa2, b0); OOD_AVX2_SDOT4(c21, as2, aa2, b1);

                    __m256i as3 = _mm256_set1_epi32((int)((uint32_t)pah[3] ^ 0x80808080u));
                    __m256i aa3 = _mm256_abs_epi8(as3);
                    OOD_AVX2_SDOT4(c30, as3, aa3, b0); OOD_AVX2_SDOT4(c31, as3, aa3, b1);
#endif
                    pah += OOD_I8_MR;
                    pbh += OOD_I8_NR;
                }
            } else {
                for (int p = 0; p < k4; p++) {
                    __m256i b0 = _mm256_loadu_si256((const __m256i *)pbh);
                    __m256i b1 = _mm256_loadu_si256((const __m256i *)(pbh + 8));
#if defined(__AVXVNNI__)
                    __m256i a0 = _mm256_set1_epi32(pah[0]);
                    c00 = _mm256_dpbusd_epi32(c00, a0, b0); c01 = _mm256_dpbusd_epi32(c01, a0, b1);
                    if (rem_r > 1) { __m256i a1 = _mm256_set1_epi32(pah[1]); c10 = _mm256_dpbusd_epi32(c10, a1, b0); c11 = _mm256_dpbusd_epi32(c11, a1, b1); }
                    if (rem_r > 2) { __m256i a2 = _mm256_set1_epi32(pah[2]); c20 = _mm256_dpbusd_epi32(c20, a2, b0); c21 = _mm256_dpbusd_epi32(c21, a2, b1); }
#else
                    __m256i as0 = _mm256_set1_epi32((int)((uint32_t)pah[0] ^ 0x80808080u));
                    __m256i aa0 = _mm256_abs_epi8(as0);
                    OOD_AVX2_SDOT4(c00, as0, aa0, b0); OOD_AVX2_SDOT4(c01, as0, aa0, b1);
                    if (rem_r > 1) {
                        __m256i as1 = _mm256_set1_epi32((int)((uint32_t)pah[1] ^ 0x80808080u));
                        __m256i aa1 = _mm256_abs_epi8(as1);
                        OOD_AVX2_SDOT4(c10, as1, aa1, b0); OOD_AVX2_SDOT4(c11, as1, aa1, b1);
                    }
                    if (rem_r > 2) {
                        __m256i as2 = _mm256_set1_epi32((int)((uint32_t)pah[2] ^ 0x80808080u));
                        __m256i aa2 = _mm256_abs_epi8(as2);
                        OOD_AVX2_SDOT4(c20, as2, aa2, b0); OOD_AVX2_SDOT4(c21, as2, aa2, b1);
                    }
#endif
                    pah += OOD_I8_MR;
                    pbh += OOD_I8_NR;
                }
            }

            const __m256 v_shh  = _mm256_set1_ps(s_hh);
            const __m256 v_beta = _mm256_set1_ps(beta);
            __m256i accs[4][2] = { {c00, c01}, {c10, c11}, {c20, c21}, {c30, c31} };
            for (int rr = 0; rr < rem_r; rr++) {
                float *crow = cptr + (size_t)(r0 + rr) * ldc + c0;
#if defined(__AVXVNNI__)
                __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(accs[rr][0], vcs0));
                __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(accs[rr][1], vcs1));
#else
                __m256 f0 = _mm256_cvtepi32_ps(accs[rr][0]);
                __m256 f1 = _mm256_cvtepi32_ps(accs[rr][1]);
#endif
                if (rs_f && cs_f) {
                    __m256 vrs = _mm256_set1_ps(rs_f[r0 + rr]);
                    f0 = _mm256_mul_ps(f0, _mm256_mul_ps(vrs, _mm256_loadu_ps(cs_f + c0)));
                    f1 = _mm256_mul_ps(f1, _mm256_mul_ps(vrs, _mm256_loadu_ps(cs_f + c0 + 8)));
                } else {
                    f0 = _mm256_mul_ps(f0, v_shh);
                    f1 = _mm256_mul_ps(f1, v_shh);
                }
                if (rem_c >= 16) {
                    if (beta != 0.0f) {
                        f0 = _mm256_add_ps(f0, _mm256_mul_ps(_mm256_loadu_ps(crow),     v_beta));
                        f1 = _mm256_add_ps(f1, _mm256_mul_ps(_mm256_loadu_ps(crow + 8), v_beta));
                    }
                    _mm256_storeu_ps(crow,     f0);
                    _mm256_storeu_ps(crow + 8, f1);
                } else {
                    float tmp[16];
                    _mm256_storeu_ps(tmp,     f0);
                    _mm256_storeu_ps(tmp + 8, f1);
                    if (beta != 0.0f) {
                        for (int j = 0; j < rem_c; j++) crow[j] = tmp[j] + beta * crow[j];
                    } else {
                        memcpy(crow, tmp, (size_t)rem_c * sizeof(float));
                    }
                }
            }
        }
    }
}

/* AVX2 / AVX-VNNI 2-pass 4x16 Dual-INT8 -> FP32 microkernel (zero inner-loop spills) */
static inline void uk_avx2_dual_i8_f32_8x32(
    int k4,
    const int32_t *pa_hi, const int32_t *pa_lo,
    const int32_t *pb_hi, const int32_t *pb_lo,
    const int32_t *cs_hi, const int32_t *cs_lo,
    float s_hh, float s_hl, float beta,
    float *cptr, int ldc, int mr, int nr
) {
#if !defined(__AVXVNNI__)
    const __m256i v_ones  = _mm256_set1_epi16(1);
    (void)cs_hi; (void)cs_lo;
#endif
    for (int c0 = 0; c0 < nr; c0 += 16) {
        int rem_c = nr - c0;
#if defined(__AVXVNNI__)
        __m256i vcsh0 = _mm256_loadu_si256((const __m256i *)(cs_hi + c0));
        __m256i vcsh1 = _mm256_loadu_si256((const __m256i *)(cs_hi + c0 + 8));
        __m256i vcsl0 = _mm256_add_epi32(vcsh0, _mm256_loadu_si256((const __m256i *)(cs_lo + c0)));
        __m256i vcsl1 = _mm256_add_epi32(vcsh1, _mm256_loadu_si256((const __m256i *)(cs_lo + c0 + 8)));
#endif
        for (int r0 = 0; r0 < mr; r0 += 4) {
            int rem_r = (mr - r0 < 4) ? (mr - r0) : 4;
            int32_t hh_mem[4][16] __attribute__((aligned(32)));

            /* Pass 1: HH = Ah * Bh (8 YMM acc, zero inner spills) */
            {
                const int32_t *pah = pa_hi + r0;
                const int32_t *pbh = pb_hi + c0;
                __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
                __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
                __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
                __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
                if (rem_r == 4) {
                    for (int p = 0; p < k4; p++) {
                        __m256i b0 = _mm256_loadu_si256((const __m256i *)pbh);
                        __m256i b1 = _mm256_loadu_si256((const __m256i *)(pbh + 8));
#if defined(__AVXVNNI__)
                        __m256i a0 = _mm256_set1_epi32(pah[0]); c00 = _mm256_dpbusd_epi32(c00, a0, b0); c01 = _mm256_dpbusd_epi32(c01, a0, b1);
                        __m256i a1 = _mm256_set1_epi32(pah[1]); c10 = _mm256_dpbusd_epi32(c10, a1, b0); c11 = _mm256_dpbusd_epi32(c11, a1, b1);
                        __m256i a2 = _mm256_set1_epi32(pah[2]); c20 = _mm256_dpbusd_epi32(c20, a2, b0); c21 = _mm256_dpbusd_epi32(c21, a2, b1);
                        __m256i a3 = _mm256_set1_epi32(pah[3]); c30 = _mm256_dpbusd_epi32(c30, a3, b0); c31 = _mm256_dpbusd_epi32(c31, a3, b1);
#else
                        __m256i as0 = _mm256_set1_epi32((int)((uint32_t)pah[0] ^ 0x80808080u)); __m256i aa0 = _mm256_abs_epi8(as0);
                        OOD_AVX2_SDOT4(c00, as0, aa0, b0); OOD_AVX2_SDOT4(c01, as0, aa0, b1);
                        __m256i as1 = _mm256_set1_epi32((int)((uint32_t)pah[1] ^ 0x80808080u)); __m256i aa1 = _mm256_abs_epi8(as1);
                        OOD_AVX2_SDOT4(c10, as1, aa1, b0); OOD_AVX2_SDOT4(c11, as1, aa1, b1);
                        __m256i as2 = _mm256_set1_epi32((int)((uint32_t)pah[2] ^ 0x80808080u)); __m256i aa2 = _mm256_abs_epi8(as2);
                        OOD_AVX2_SDOT4(c20, as2, aa2, b0); OOD_AVX2_SDOT4(c21, as2, aa2, b1);
                        __m256i as3 = _mm256_set1_epi32((int)((uint32_t)pah[3] ^ 0x80808080u)); __m256i aa3 = _mm256_abs_epi8(as3);
                        OOD_AVX2_SDOT4(c30, as3, aa3, b0); OOD_AVX2_SDOT4(c31, as3, aa3, b1);
#endif
                        pah += OOD_I8_MR; pbh += OOD_I8_NR;
                    }
                } else {
                    for (int p = 0; p < k4; p++) {
                        __m256i b0 = _mm256_loadu_si256((const __m256i *)pbh);
                        __m256i b1 = _mm256_loadu_si256((const __m256i *)(pbh + 8));
#if defined(__AVXVNNI__)
                        __m256i a0 = _mm256_set1_epi32(pah[0]); c00 = _mm256_dpbusd_epi32(c00, a0, b0); c01 = _mm256_dpbusd_epi32(c01, a0, b1);
                        if (rem_r > 1) { __m256i a1 = _mm256_set1_epi32(pah[1]); c10 = _mm256_dpbusd_epi32(c10, a1, b0); c11 = _mm256_dpbusd_epi32(c11, a1, b1); }
                        if (rem_r > 2) { __m256i a2 = _mm256_set1_epi32(pah[2]); c20 = _mm256_dpbusd_epi32(c20, a2, b0); c21 = _mm256_dpbusd_epi32(c21, a2, b1); }
#else
                        __m256i as0 = _mm256_set1_epi32((int)((uint32_t)pah[0] ^ 0x80808080u)); __m256i aa0 = _mm256_abs_epi8(as0);
                        OOD_AVX2_SDOT4(c00, as0, aa0, b0); OOD_AVX2_SDOT4(c01, as0, aa0, b1);
                        if (rem_r > 1) { __m256i as1 = _mm256_set1_epi32((int)((uint32_t)pah[1] ^ 0x80808080u)); __m256i aa1 = _mm256_abs_epi8(as1); OOD_AVX2_SDOT4(c10, as1, aa1, b0); OOD_AVX2_SDOT4(c11, as1, aa1, b1); }
                        if (rem_r > 2) { __m256i as2 = _mm256_set1_epi32((int)((uint32_t)pah[2] ^ 0x80808080u)); __m256i aa2 = _mm256_abs_epi8(as2); OOD_AVX2_SDOT4(c20, as2, aa2, b0); OOD_AVX2_SDOT4(c21, as2, aa2, b1); }
#endif
                        pah += OOD_I8_MR; pbh += OOD_I8_NR;
                    }
                }
                _mm256_store_si256((__m256i *)&hh_mem[0][0], c00); _mm256_store_si256((__m256i *)&hh_mem[0][8], c01);
                _mm256_store_si256((__m256i *)&hh_mem[1][0], c10); _mm256_store_si256((__m256i *)&hh_mem[1][8], c11);
                _mm256_store_si256((__m256i *)&hh_mem[2][0], c20); _mm256_store_si256((__m256i *)&hh_mem[2][8], c21);
                _mm256_store_si256((__m256i *)&hh_mem[3][0], c30); _mm256_store_si256((__m256i *)&hh_mem[3][8], c31);
                __asm__ __volatile__("" : "+m"(hh_mem));
            }

            /* Pass 2: HL = Al * Bh + Ah * Bl (8 YMM acc, zero inner spills) */
            __m256i l00 = _mm256_setzero_si256(), l01 = _mm256_setzero_si256();
            __m256i l10 = _mm256_setzero_si256(), l11 = _mm256_setzero_si256();
            __m256i l20 = _mm256_setzero_si256(), l21 = _mm256_setzero_si256();
            __m256i l30 = _mm256_setzero_si256(), l31 = _mm256_setzero_si256();
            {
                const int32_t *pah = pa_hi + r0, *pal = pa_lo + r0;
                const int32_t *pbh = pb_hi + c0, *pbl = pb_lo + c0;
                if (rem_r == 4) {
                    for (int p = 0; p < k4; p++) {
                        __m256i bh0 = _mm256_loadu_si256((const __m256i *)pbh);
                        __m256i bh1 = _mm256_loadu_si256((const __m256i *)(pbh + 8));
#if defined(__AVXVNNI__)
                        __m256i al0 = _mm256_set1_epi32(pal[0]); l00 = _mm256_dpbusd_epi32(l00, al0, bh0); l01 = _mm256_dpbusd_epi32(l01, al0, bh1);
                        __m256i al1 = _mm256_set1_epi32(pal[1]); l10 = _mm256_dpbusd_epi32(l10, al1, bh0); l11 = _mm256_dpbusd_epi32(l11, al1, bh1);
                        __m256i al2 = _mm256_set1_epi32(pal[2]); l20 = _mm256_dpbusd_epi32(l20, al2, bh0); l21 = _mm256_dpbusd_epi32(l21, al2, bh1);
                        __m256i al3 = _mm256_set1_epi32(pal[3]); l30 = _mm256_dpbusd_epi32(l30, al3, bh0); l31 = _mm256_dpbusd_epi32(l31, al3, bh1);
                        __m256i bl0 = _mm256_loadu_si256((const __m256i *)pbl);
                        __m256i bl1 = _mm256_loadu_si256((const __m256i *)(pbl + 8));
                        __m256i ah0 = _mm256_set1_epi32(pah[0]); l00 = _mm256_dpbusd_epi32(l00, ah0, bl0); l01 = _mm256_dpbusd_epi32(l01, ah0, bl1);
                        __m256i ah1 = _mm256_set1_epi32(pah[1]); l10 = _mm256_dpbusd_epi32(l10, ah1, bl0); l11 = _mm256_dpbusd_epi32(l11, ah1, bl1);
                        __m256i ah2 = _mm256_set1_epi32(pah[2]); l20 = _mm256_dpbusd_epi32(l20, ah2, bl0); l21 = _mm256_dpbusd_epi32(l21, ah2, bl1);
                        __m256i ah3 = _mm256_set1_epi32(pah[3]); l30 = _mm256_dpbusd_epi32(l30, ah3, bl0); l31 = _mm256_dpbusd_epi32(l31, ah3, bl1);
#else
                        __m256i als0 = _mm256_set1_epi32((int)((uint32_t)pal[0] ^ 0x80808080u)); __m256i ala0 = _mm256_abs_epi8(als0);
                        OOD_AVX2_SDOT4(l00, als0, ala0, bh0); OOD_AVX2_SDOT4(l01, als0, ala0, bh1);
                        __m256i als1 = _mm256_set1_epi32((int)((uint32_t)pal[1] ^ 0x80808080u)); __m256i ala1 = _mm256_abs_epi8(als1);
                        OOD_AVX2_SDOT4(l10, als1, ala1, bh0); OOD_AVX2_SDOT4(l11, als1, ala1, bh1);
                        __m256i als2 = _mm256_set1_epi32((int)((uint32_t)pal[2] ^ 0x80808080u)); __m256i ala2 = _mm256_abs_epi8(als2);
                        OOD_AVX2_SDOT4(l20, als2, ala2, bh0); OOD_AVX2_SDOT4(l21, als2, ala2, bh1);
                        __m256i als3 = _mm256_set1_epi32((int)((uint32_t)pal[3] ^ 0x80808080u)); __m256i ala3 = _mm256_abs_epi8(als3);
                        OOD_AVX2_SDOT4(l30, als3, ala3, bh0); OOD_AVX2_SDOT4(l31, als3, ala3, bh1);

                        __m256i bl0 = _mm256_loadu_si256((const __m256i *)pbl);
                        __m256i bl1 = _mm256_loadu_si256((const __m256i *)(pbl + 8));
                        __m256i ahs0 = _mm256_set1_epi32((int)((uint32_t)pah[0] ^ 0x80808080u)); __m256i aha0 = _mm256_abs_epi8(ahs0);
                        OOD_AVX2_SDOT4(l00, ahs0, aha0, bl0); OOD_AVX2_SDOT4(l01, ahs0, aha0, bl1);
                        __m256i ahs1 = _mm256_set1_epi32((int)((uint32_t)pah[1] ^ 0x80808080u)); __m256i aha1 = _mm256_abs_epi8(ahs1);
                        OOD_AVX2_SDOT4(l10, ahs1, aha1, bl0); OOD_AVX2_SDOT4(l11, ahs1, aha1, bl1);
                        __m256i ahs2 = _mm256_set1_epi32((int)((uint32_t)pah[2] ^ 0x80808080u)); __m256i aha2 = _mm256_abs_epi8(ahs2);
                        OOD_AVX2_SDOT4(l20, ahs2, aha2, bl0); OOD_AVX2_SDOT4(l21, ahs2, aha2, bl1);
                        __m256i ahs3 = _mm256_set1_epi32((int)((uint32_t)pah[3] ^ 0x80808080u)); __m256i aha3 = _mm256_abs_epi8(ahs3);
                        OOD_AVX2_SDOT4(l30, ahs3, aha3, bl0); OOD_AVX2_SDOT4(l31, ahs3, aha3, bl1);
#endif
                        pah += OOD_I8_MR; pal += OOD_I8_MR; pbh += OOD_I8_NR; pbl += OOD_I8_NR;
                    }
                } else {
                    for (int p = 0; p < k4; p++) {
                        __m256i bh0 = _mm256_loadu_si256((const __m256i *)pbh);
                        __m256i bh1 = _mm256_loadu_si256((const __m256i *)(pbh + 8));
                        __m256i bl0 = _mm256_loadu_si256((const __m256i *)pbl);
                        __m256i bl1 = _mm256_loadu_si256((const __m256i *)(pbl + 8));
#if defined(__AVXVNNI__)
                        __m256i al0 = _mm256_set1_epi32(pal[0]), ah0 = _mm256_set1_epi32(pah[0]);
                        l00 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(l00, al0, bh0), ah0, bl0);
                        l01 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(l01, al0, bh1), ah0, bl1);
                        if (rem_r > 1) { __m256i al1 = _mm256_set1_epi32(pal[1]), ah1 = _mm256_set1_epi32(pah[1]); l10 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(l10, al1, bh0), ah1, bl0); l11 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(l11, al1, bh1), ah1, bl1); }
                        if (rem_r > 2) { __m256i al2 = _mm256_set1_epi32(pal[2]), ah2 = _mm256_set1_epi32(pah[2]); l20 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(l20, al2, bh0), ah2, bl0); l21 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(l21, al2, bh1), ah2, bl1); }
#else
                        __m256i als0 = _mm256_set1_epi32((int)((uint32_t)pal[0] ^ 0x80808080u)); __m256i ala0 = _mm256_abs_epi8(als0);
                        __m256i ahs0 = _mm256_set1_epi32((int)((uint32_t)pah[0] ^ 0x80808080u)); __m256i aha0 = _mm256_abs_epi8(ahs0);
                        OOD_AVX2_SDOT4(l00, als0, ala0, bh0); OOD_AVX2_SDOT4(l01, als0, ala0, bh1);
                        OOD_AVX2_SDOT4(l00, ahs0, aha0, bl0); OOD_AVX2_SDOT4(l01, ahs0, aha0, bl1);
                        if (rem_r > 1) {
                            __m256i als1 = _mm256_set1_epi32((int)((uint32_t)pal[1] ^ 0x80808080u)); __m256i ala1 = _mm256_abs_epi8(als1);
                            __m256i ahs1 = _mm256_set1_epi32((int)((uint32_t)pah[1] ^ 0x80808080u)); __m256i aha1 = _mm256_abs_epi8(ahs1);
                            OOD_AVX2_SDOT4(l10, als1, ala1, bh0); OOD_AVX2_SDOT4(l11, als1, ala1, bh1);
                            OOD_AVX2_SDOT4(l10, ahs1, aha1, bl0); OOD_AVX2_SDOT4(l11, ahs1, aha1, bl1);
                        }
                        if (rem_r > 2) {
                            __m256i als2 = _mm256_set1_epi32((int)((uint32_t)pal[2] ^ 0x80808080u)); __m256i ala2 = _mm256_abs_epi8(als2);
                            __m256i ahs2 = _mm256_set1_epi32((int)((uint32_t)pah[2] ^ 0x80808080u)); __m256i aha2 = _mm256_abs_epi8(ahs2);
                            OOD_AVX2_SDOT4(l20, als2, ala2, bh0); OOD_AVX2_SDOT4(l21, als2, ala2, bh1);
                            OOD_AVX2_SDOT4(l20, ahs2, aha2, bl0); OOD_AVX2_SDOT4(l21, ahs2, aha2, bl1);
                        }
#endif
                        pah += OOD_I8_MR; pal += OOD_I8_MR; pbh += OOD_I8_NR; pbl += OOD_I8_NR;
                    }
                }
            }

            const __m256 v_shh  = _mm256_set1_ps(s_hh);
            const __m256 v_shl  = _mm256_set1_ps(s_hl);
            const __m256 v_beta = _mm256_set1_ps(beta);
            __m256i hl_arr[4][2] = { {l00, l01}, {l10, l11}, {l20, l21}, {l30, l31} };
            for (int rr = 0; rr < rem_r; rr++) {
                float *crow = cptr + (size_t)(r0 + rr) * ldc + c0;
                __m256i hh0 = _mm256_load_si256((const __m256i *)&hh_mem[rr][0]);
                __m256i hh1 = _mm256_load_si256((const __m256i *)&hh_mem[rr][8]);
#if defined(__AVXVNNI__)
                __m256 fh0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(hh0, vcsh0));
                __m256 fh1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(hh1, vcsh1));
                __m256 fl0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(hl_arr[rr][0], vcsl0));
                __m256 fl1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(hl_arr[rr][1], vcsl1));
#else
                __m256 fh0 = _mm256_cvtepi32_ps(hh0);
                __m256 fh1 = _mm256_cvtepi32_ps(hh1);
                __m256 fl0 = _mm256_cvtepi32_ps(hl_arr[rr][0]);
                __m256 fl1 = _mm256_cvtepi32_ps(hl_arr[rr][1]);
#endif
                __m256 r_0 = _mm256_add_ps(_mm256_mul_ps(fh0, v_shh), _mm256_mul_ps(fl0, v_shl));
                __m256 r_1 = _mm256_add_ps(_mm256_mul_ps(fh1, v_shh), _mm256_mul_ps(fl1, v_shl));
                if (rem_c >= 16) {
                    if (beta != 0.0f) {
                        r_0 = _mm256_add_ps(r_0, _mm256_mul_ps(_mm256_loadu_ps(crow),     v_beta));
                        r_1 = _mm256_add_ps(r_1, _mm256_mul_ps(_mm256_loadu_ps(crow + 8), v_beta));
                    }
                    _mm256_storeu_ps(crow,     r_0);
                    _mm256_storeu_ps(crow + 8, r_1);
                } else {
                    float tmp[16];
                    _mm256_storeu_ps(tmp,     r_0);
                    _mm256_storeu_ps(tmp + 8, r_1);
                    if (beta != 0.0f) {
                        for (int j = 0; j < rem_c; j++) crow[j] = tmp[j] + beta * crow[j];
                    } else {
                        memcpy(crow, tmp, (size_t)rem_c * sizeof(float));
                    }
                }
            }
        }
    }
#if !defined(__AVXVNNI__)
#undef OOD_AVX2_SDOT4
#endif
}
#endif

typedef struct {
    int M, N, K;
    const int8_t *A_hi, *A_lo;
    int lda;
    const ood_gemm_i8_bpack_t *B_hi, *B_lo;
    float s_hh, s_hl, beta;
    const float *row_scales;
    float *C;
    int ldc;
    int n_ntiles;
    int dual;
} ood_i8_par_ctx_t;

#if defined(__aarch64__)
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1UL << 10)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM   (1UL << 13)
#endif
#define OOD_ARM_CAP_FP16    (1u << 0)
#define OOD_ARM_CAP_DOTPROD (1u << 1)
#define OOD_ARM_CAP_I8MM    (1u << 2)
static __attribute__((unused)) pthread_once_t g_arm64_cap_once = PTHREAD_ONCE_INIT;
static __attribute__((unused)) unsigned int   g_arm64_caps     = 0u;
static __attribute__((unused)) void ood_arm64_probe_caps_once(void) {
    unsigned long hwcap = getauxval(AT_HWCAP);
#ifdef AT_HWCAP2
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
#else
    unsigned long hwcap2 = getauxval(26UL);
#endif
    unsigned int mask = 0u;
    if (hwcap  & HWCAP_ASIMDHP) mask |= OOD_ARM_CAP_FP16;
    if (hwcap  & HWCAP_ASIMDDP) mask |= OOD_ARM_CAP_DOTPROD;
    if (hwcap2 & HWCAP2_I8MM)   mask |= OOD_ARM_CAP_I8MM;
    g_arm64_caps = mask;
}
static inline unsigned int ood_arm64_runtime_caps(void) {
    pthread_once(&g_arm64_cap_once, ood_arm64_probe_caps_once);
    return g_arm64_caps;
}
#endif

static inline int32x4_t ood_arm64_sdot_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    /* ARMv8.0-A baseline NEON (Cortex-A53/A57/A72): overflow-free 16-MAC s8*s8->s32 dot */
    int16x8_t p_lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    int16x8_t p_hi = vmull_high_s8(a, b);
    int32x4_t s_lo = vpaddlq_s16(p_lo);
    int32x4_t s_hi = vpaddlq_s16(p_hi);
    return vaddq_s32(acc, vpaddq_s32(s_lo, s_hi));
#endif
}

#if !defined(__ARM_FEATURE_MATMUL_INT8) && !defined(__ARM_FEATURE_DOTPROD)
/* 2x-accumulated ARMv8.0-A NEON 32-MAC s8*s8->s32 dot (cuts reduction overhead by 33%;
 * 100% overflow-free for streaming [-127, 127] since 2 * 127 * 127 = 32258 < 32767) */
static inline int32x4_t ood_arm64_sdot2_127_s32(
    int32x4_t acc, int8x16_t a0, int8x16_t b0, int8x16_t a1, int8x16_t b1
) {
    int16x8_t p_lo = vmlal_s8(vmull_s8(vget_low_s8(a0), vget_low_s8(b0)), vget_low_s8(a1), vget_low_s8(b1));
    int16x8_t p_hi = vmlal_high_s8(vmull_high_s8(a0, b0), a1, b1);
    int32x4_t s_lo = vpaddlq_s16(p_lo);
    int32x4_t s_hi = vpaddlq_s16(p_hi);
    return vaddq_s32(acc, vpaddq_s32(s_lo, s_hi));
}
#endif

#if defined(__linux__) && !defined(__ARM_FEATURE_MATMUL_INT8) && \
    ((defined(__GNUC__) && __GNUC__ >= 10) || (defined(__clang__) && __clang_major__ >= 11))
/* Runtime-dispatched ARMv8.6-A hardware usdot (+i8mm) microkernel */
static __attribute__((noinline, target("arch=armv8.2-a+i8mm"))) void uk_arm64_i8_f32_8x32_i8mm_rt(
    int k4, int dual,
    const int32_t *pa_hi, const int32_t *pa_lo,
    const int32_t *pb_hi, const int32_t *pb_lo,
    const int32_t *cs_hi, const int32_t *cs_lo,
    float s_hh, float s_hl, float beta,
    const float *rs_f, const float *cs_f,
    float *cptr, int ldc, int mr, int nr
) {
#define OOD_USDOT_RT(ACC, U, S) __asm__("usdot %0.4s, %1.16b, %2.16b" : "+w"(ACC) : "w"(U), "w"(S))
    if (!dual) {
        for (int c0 = 0; c0 < nr; c0 += 16) {
            int rem_c = nr - c0;
            int32x4_t vcs[4] = { vld1q_s32(cs_hi + c0), vld1q_s32(cs_hi + c0 + 4), vld1q_s32(cs_hi + c0 + 8), vld1q_s32(cs_hi + c0 + 12) };
            for (int r0 = 0; r0 < mr; r0 += 4) {
                int rem_r = (mr - r0 < 4) ? (mr - r0) : 4;
                int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
                int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
                int32x4_t a20 = vdupq_n_s32(0), a21 = vdupq_n_s32(0), a22 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
                int32x4_t a30 = vdupq_n_s32(0), a31 = vdupq_n_s32(0), a32 = vdupq_n_s32(0), a33 = vdupq_n_s32(0);
                const int32_t *pah = pa_hi + r0, *pbh = pb_hi + c0;
                for (int p = 0; p < k4; p++) {
                    int8x16_t bh0 = vreinterpretq_s8_s32(vld1q_s32(pbh)),     bh1 = vreinterpretq_s8_s32(vld1q_s32(pbh + 4));
                    int8x16_t bh2 = vreinterpretq_s8_s32(vld1q_s32(pbh + 8)), bh3 = vreinterpretq_s8_s32(vld1q_s32(pbh + 12));
                    uint8x16_t u0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[0]));
                    OOD_USDOT_RT(a00, u0, bh0); OOD_USDOT_RT(a01, u0, bh1); OOD_USDOT_RT(a02, u0, bh2); OOD_USDOT_RT(a03, u0, bh3);
                    if (rem_r > 1) { uint8x16_t u1 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[1])); OOD_USDOT_RT(a10, u1, bh0); OOD_USDOT_RT(a11, u1, bh1); OOD_USDOT_RT(a12, u1, bh2); OOD_USDOT_RT(a13, u1, bh3); }
                    if (rem_r > 2) { uint8x16_t u2 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[2])); OOD_USDOT_RT(a20, u2, bh0); OOD_USDOT_RT(a21, u2, bh1); OOD_USDOT_RT(a22, u2, bh2); OOD_USDOT_RT(a23, u2, bh3); }
                    if (rem_r > 3) { uint8x16_t u3 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[3])); OOD_USDOT_RT(a30, u3, bh0); OOD_USDOT_RT(a31, u3, bh1); OOD_USDOT_RT(a32, u3, bh2); OOD_USDOT_RT(a33, u3, bh3); }
                    pah += OOD_I8_MR; pbh += OOD_I8_NR;
                }
                int32x4_t rows[4][4] = { {a00, a01, a02, a03}, {a10, a11, a12, a13}, {a20, a21, a22, a23}, {a30, a31, a32, a33} };
                for (int rr = 0; rr < rem_r; rr++) {
                    float *crow = cptr + (size_t)(r0 + rr) * ldc + c0;
                    float out_buf[16];
                    for (int cc = 0; cc < 4; cc++) {
                        float32x4_t fh = vcvtq_f32_s32(vsubq_s32(rows[rr][cc], vcs[cc]));
                        float32x4_t res = (rs_f && cs_f)
                            ? vmulq_f32(fh, vmulq_n_f32(vld1q_f32(cs_f + c0 + cc * 4), rs_f[r0 + rr]))
                            : vmulq_n_f32(fh, s_hh);
                        if (rem_c >= 16) {
                            if (beta != 0.0f) res = vfmaq_n_f32(res, vld1q_f32(crow + cc * 4), beta);
                            vst1q_f32(crow + cc * 4, res);
                        } else { vst1q_f32(out_buf + cc * 4, res); }
                    }
                    if (rem_c < 16) {
                        if (beta != 0.0f) { for (int j = 0; j < rem_c; j++) crow[j] = out_buf[j] + beta * crow[j]; }
                        else { memcpy(crow, out_buf, (size_t)rem_c * sizeof(float)); }
                    }
                }
            }
        }
        return;
    }
    (void)rs_f; (void)cs_f;
    for (int c0 = 0; c0 < nr; c0 += 8) {
        int rem_c = nr - c0;
        int32x4_t vcsh[2] = { vld1q_s32(cs_hi + c0), vld1q_s32(cs_hi + c0 + 4) };
        int32x4_t vcsl[2] = { vaddq_s32(vcsh[0], vld1q_s32(cs_lo + c0)), vaddq_s32(vcsh[1], vld1q_s32(cs_lo + c0 + 4)) };
        for (int r0 = 0; r0 < mr; r0 += 4) {
            int rem_r = (mr - r0 < 4) ? (mr - r0) : 4;
            int32x4_t ah00 = vdupq_n_s32(0), ah01 = vdupq_n_s32(0), ah10 = vdupq_n_s32(0), ah11 = vdupq_n_s32(0);
            int32x4_t ah20 = vdupq_n_s32(0), ah21 = vdupq_n_s32(0), ah30 = vdupq_n_s32(0), ah31 = vdupq_n_s32(0);
            int32x4_t al00 = vdupq_n_s32(0), al01 = vdupq_n_s32(0), al10 = vdupq_n_s32(0), al11 = vdupq_n_s32(0);
            int32x4_t al20 = vdupq_n_s32(0), al21 = vdupq_n_s32(0), al30 = vdupq_n_s32(0), al31 = vdupq_n_s32(0);
            const int32_t *pah = pa_hi + r0, *pal = pa_lo + r0, *pbh = pb_hi + c0, *pbl = pb_lo + c0;
            for (int p = 0; p < k4; p++) {
                int8x16_t bh0 = vreinterpretq_s8_s32(vld1q_s32(pbh)), bh1 = vreinterpretq_s8_s32(vld1q_s32(pbh + 4));
                int8x16_t bl0 = vreinterpretq_s8_s32(vld1q_s32(pbl)), bl1 = vreinterpretq_s8_s32(vld1q_s32(pbl + 4));
                uint8x16_t uh0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[0])), ul0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pal[0]));
                OOD_USDOT_RT(ah00, uh0, bh0); OOD_USDOT_RT(ah01, uh0, bh1); OOD_USDOT_RT(al00, ul0, bh0); OOD_USDOT_RT(al00, uh0, bl0); OOD_USDOT_RT(al01, ul0, bh1); OOD_USDOT_RT(al01, uh0, bl1);
                if (rem_r > 1) { uint8x16_t uh1 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[1])), ul1 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pal[1])); OOD_USDOT_RT(ah10, uh1, bh0); OOD_USDOT_RT(ah11, uh1, bh1); OOD_USDOT_RT(al10, ul1, bh0); OOD_USDOT_RT(al10, uh1, bl0); OOD_USDOT_RT(al11, ul1, bh1); OOD_USDOT_RT(al11, uh1, bl1); }
                if (rem_r > 2) { uint8x16_t uh2 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[2])), ul2 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pal[2])); OOD_USDOT_RT(ah20, uh2, bh0); OOD_USDOT_RT(ah21, uh2, bh1); OOD_USDOT_RT(al20, ul2, bh0); OOD_USDOT_RT(al20, uh2, bl0); OOD_USDOT_RT(al21, ul2, bh1); OOD_USDOT_RT(al21, uh2, bl1); }
                if (rem_r > 3) { uint8x16_t uh3 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[3])), ul3 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pal[3])); OOD_USDOT_RT(ah30, uh3, bh0); OOD_USDOT_RT(ah31, uh3, bh1); OOD_USDOT_RT(al30, ul3, bh0); OOD_USDOT_RT(al30, uh3, bl0); OOD_USDOT_RT(al31, ul3, bh1); OOD_USDOT_RT(al31, uh3, bl1); }
                pah += OOD_I8_MR; pal += OOD_I8_MR; pbh += OOD_I8_NR; pbl += OOD_I8_NR;
            }
            int32x4_t ah_r[4][2] = { {ah00, ah01}, {ah10, ah11}, {ah20, ah21}, {ah30, ah31} };
            int32x4_t al_r[4][2] = { {al00, al01}, {al10, al11}, {al20, al21}, {al30, al31} };
            for (int rr = 0; rr < rem_r; rr++) {
                float *crow = cptr + (size_t)(r0 + rr) * ldc + c0;
                float out_buf[8];
                for (int cc = 0; cc < 2; cc++) {
                    float32x4_t fh = vcvtq_f32_s32(vsubq_s32(ah_r[rr][cc], vcsh[cc]));
                    float32x4_t fl = vcvtq_f32_s32(vsubq_s32(al_r[rr][cc], vcsl[cc]));
                    float32x4_t res = vfmaq_n_f32(vmulq_n_f32(fh, s_hh), fl, s_hl);
                    if (rem_c >= 8) {
                        if (beta != 0.0f) res = vfmaq_n_f32(res, vld1q_f32(crow + cc * 4), beta);
                        vst1q_f32(crow + cc * 4, res);
                    } else { vst1q_f32(out_buf + cc * 4, res); }
                }
                if (rem_c < 8) {
                    if (beta != 0.0f) { for (int j = 0; j < rem_c; j++) crow[j] = out_buf[j] + beta * crow[j]; }
                    else { memcpy(crow, out_buf, (size_t)rem_c * sizeof(float)); }
                }
            }
        }
    }
#undef OOD_USDOT_RT
}
#endif

#if defined(__linux__) && !defined(__ARM_FEATURE_MATMUL_INT8) && !defined(__ARM_FEATURE_DOTPROD) && \
    ((defined(__GNUC__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 10))
/* Runtime-dispatched ARMv8.2-A hardware sdot (+dotprod) microkernel */
static __attribute__((noinline, target("arch=armv8.2-a+dotprod"))) void uk_arm64_i8_f32_8x32_dp_rt(
    int k4, int dual,
    const int32_t *pa_hi, const int32_t *pa_lo,
    const int32_t *pb_hi, const int32_t *pb_lo,
    float s_hh, float s_hl, float beta,
    const float *rs_f, const float *cs_f,
    float *cptr, int ldc, int mr, int nr
) {
#define OOD_SDOT_RT(ACC, A, B) __asm__("sdot %0.4s, %1.16b, %2.16b" : "+w"(ACC) : "w"(A), "w"(B))
    if (!dual) {
        for (int c0 = 0; c0 < nr; c0 += 16) {
            int rem_c = nr - c0;
            for (int r0 = 0; r0 < mr; r0 += 4) {
                int rem_r = (mr - r0 < 4) ? (mr - r0) : 4;
                int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
                int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
                int32x4_t a20 = vdupq_n_s32(0), a21 = vdupq_n_s32(0), a22 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
                int32x4_t a30 = vdupq_n_s32(0), a31 = vdupq_n_s32(0), a32 = vdupq_n_s32(0), a33 = vdupq_n_s32(0);
                const int32_t *pah = pa_hi + r0, *pbh = pb_hi + c0;
                for (int p = 0; p < k4; p++) {
                    int8x16_t bh0 = vreinterpretq_s8_s32(vld1q_s32(pbh)),     bh1 = vreinterpretq_s8_s32(vld1q_s32(pbh + 4));
                    int8x16_t bh2 = vreinterpretq_s8_s32(vld1q_s32(pbh + 8)), bh3 = vreinterpretq_s8_s32(vld1q_s32(pbh + 12));
                    int8x16_t s0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[0] ^ 0x80808080u));
                    OOD_SDOT_RT(a00, s0, bh0); OOD_SDOT_RT(a01, s0, bh1); OOD_SDOT_RT(a02, s0, bh2); OOD_SDOT_RT(a03, s0, bh3);
                    if (rem_r > 1) { int8x16_t s1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[1] ^ 0x80808080u)); OOD_SDOT_RT(a10, s1, bh0); OOD_SDOT_RT(a11, s1, bh1); OOD_SDOT_RT(a12, s1, bh2); OOD_SDOT_RT(a13, s1, bh3); }
                    if (rem_r > 2) { int8x16_t s2 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[2] ^ 0x80808080u)); OOD_SDOT_RT(a20, s2, bh0); OOD_SDOT_RT(a21, s2, bh1); OOD_SDOT_RT(a22, s2, bh2); OOD_SDOT_RT(a23, s2, bh3); }
                    if (rem_r > 3) { int8x16_t s3 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[3] ^ 0x80808080u)); OOD_SDOT_RT(a30, s3, bh0); OOD_SDOT_RT(a31, s3, bh1); OOD_SDOT_RT(a32, s3, bh2); OOD_SDOT_RT(a33, s3, bh3); }
                    pah += OOD_I8_MR; pbh += OOD_I8_NR;
                }
                int32x4_t rows[4][4] = { {a00, a01, a02, a03}, {a10, a11, a12, a13}, {a20, a21, a22, a23}, {a30, a31, a32, a33} };
                for (int rr = 0; rr < rem_r; rr++) {
                    float *crow = cptr + (size_t)(r0 + rr) * ldc + c0;
                    float out_buf[16];
                    for (int cc = 0; cc < 4; cc++) {
                        float32x4_t fh = vcvtq_f32_s32(rows[rr][cc]);
                        float32x4_t res = (rs_f && cs_f)
                            ? vmulq_f32(fh, vmulq_n_f32(vld1q_f32(cs_f + c0 + cc * 4), rs_f[r0 + rr]))
                            : vmulq_n_f32(fh, s_hh);
                        if (rem_c >= 16) {
                            if (beta != 0.0f) res = vfmaq_n_f32(res, vld1q_f32(crow + cc * 4), beta);
                            vst1q_f32(crow + cc * 4, res);
                        } else { vst1q_f32(out_buf + cc * 4, res); }
                    }
                    if (rem_c < 16) {
                        if (beta != 0.0f) { for (int j = 0; j < rem_c; j++) crow[j] = out_buf[j] + beta * crow[j]; }
                        else { memcpy(crow, out_buf, (size_t)rem_c * sizeof(float)); }
                    }
                }
            }
        }
        return;
    }
    (void)rs_f; (void)cs_f;
    for (int c0 = 0; c0 < nr; c0 += 8) {
        int rem_c = nr - c0;
        for (int r0 = 0; r0 < mr; r0 += 4) {
            int rem_r = (mr - r0 < 4) ? (mr - r0) : 4;
            int32x4_t ah00 = vdupq_n_s32(0), ah01 = vdupq_n_s32(0), ah10 = vdupq_n_s32(0), ah11 = vdupq_n_s32(0);
            int32x4_t ah20 = vdupq_n_s32(0), ah21 = vdupq_n_s32(0), ah30 = vdupq_n_s32(0), ah31 = vdupq_n_s32(0);
            int32x4_t al00 = vdupq_n_s32(0), al01 = vdupq_n_s32(0), al10 = vdupq_n_s32(0), al11 = vdupq_n_s32(0);
            int32x4_t al20 = vdupq_n_s32(0), al21 = vdupq_n_s32(0), al30 = vdupq_n_s32(0), al31 = vdupq_n_s32(0);
            const int32_t *pah = pa_hi + r0, *pal = pa_lo + r0, *pbh = pb_hi + c0, *pbl = pb_lo + c0;
            for (int p = 0; p < k4; p++) {
                int8x16_t bh0 = vreinterpretq_s8_s32(vld1q_s32(pbh)), bh1 = vreinterpretq_s8_s32(vld1q_s32(pbh + 4));
                int8x16_t bl0 = vreinterpretq_s8_s32(vld1q_s32(pbl)), bl1 = vreinterpretq_s8_s32(vld1q_s32(pbl + 4));
                int8x16_t sh0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[0] ^ 0x80808080u));
                int8x16_t sl0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[0] ^ 0x80808080u));
                OOD_SDOT_RT(ah00, sh0, bh0); OOD_SDOT_RT(ah01, sh0, bh1); OOD_SDOT_RT(al00, sl0, bh0); OOD_SDOT_RT(al00, sh0, bl0); OOD_SDOT_RT(al01, sl0, bh1); OOD_SDOT_RT(al01, sh0, bl1);
                if (rem_r > 1) { int8x16_t sh1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[1] ^ 0x80808080u)), sl1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[1] ^ 0x80808080u)); OOD_SDOT_RT(ah10, sh1, bh0); OOD_SDOT_RT(ah11, sh1, bh1); OOD_SDOT_RT(al10, sl1, bh0); OOD_SDOT_RT(al10, sh1, bl0); OOD_SDOT_RT(al11, sl1, bh1); OOD_SDOT_RT(al11, sh1, bl1); }
                if (rem_r > 2) { int8x16_t sh2 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[2] ^ 0x80808080u)), sl2 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[2] ^ 0x80808080u)); OOD_SDOT_RT(ah20, sh2, bh0); OOD_SDOT_RT(ah21, sh2, bh1); OOD_SDOT_RT(al20, sl2, bh0); OOD_SDOT_RT(al20, sh2, bl0); OOD_SDOT_RT(al21, sl2, bh1); OOD_SDOT_RT(al21, sh2, bl1); }
                if (rem_r > 3) { int8x16_t sh3 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[3] ^ 0x80808080u)), sl3 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[3] ^ 0x80808080u)); OOD_SDOT_RT(ah30, sh3, bh0); OOD_SDOT_RT(ah31, sh3, bh1); OOD_SDOT_RT(al30, sl3, bh0); OOD_SDOT_RT(al30, sh3, bl0); OOD_SDOT_RT(al31, sl3, bh1); OOD_SDOT_RT(al31, sh3, bl1); }
                pah += OOD_I8_MR; pal += OOD_I8_MR; pbh += OOD_I8_NR; pbl += OOD_I8_NR;
            }
            int32x4_t ah_r[4][2] = { {ah00, ah01}, {ah10, ah11}, {ah20, ah21}, {ah30, ah31} };
            int32x4_t al_r[4][2] = { {al00, al01}, {al10, al11}, {al20, al21}, {al30, al31} };
            for (int rr = 0; rr < rem_r; rr++) {
                float *crow = cptr + (size_t)(r0 + rr) * ldc + c0;
                float out_buf[8];
                for (int cc = 0; cc < 2; cc++) {
                    float32x4_t res = vfmaq_n_f32(vmulq_n_f32(vcvtq_f32_s32(ah_r[rr][cc]), s_hh), vcvtq_f32_s32(al_r[rr][cc]), s_hl);
                    if (rem_c >= 8) {
                        if (beta != 0.0f) res = vfmaq_n_f32(res, vld1q_f32(crow + cc * 4), beta);
                        vst1q_f32(crow + cc * 4, res);
                    } else { vst1q_f32(out_buf + cc * 4, res); }
                }
                if (rem_c < 8) {
                    if (beta != 0.0f) { for (int j = 0; j < rem_c; j++) crow[j] = out_buf[j] + beta * crow[j]; }
                    else { memcpy(crow, out_buf, (size_t)rem_c * sizeof(float)); }
                }
            }
        }
    }
#undef OOD_SDOT_RT
}
#endif

static inline void uk_arm64_i8_f32_8x32(
    int k4, int dual,
    const int32_t *pa_hi, const int32_t *pa_lo,
    const int32_t *pb_hi, const int32_t *pb_lo,
    const int32_t *cs_hi, const int32_t *cs_lo,
    float s_hh, float s_hl, float beta,
    const float *rs_f, const float *cs_f,
    float *cptr, int ldc, int mr, int nr
) {
#if defined(__linux__) && !defined(__ARM_FEATURE_MATMUL_INT8) && \
    ((defined(__GNUC__) && __GNUC__ >= 10) || (defined(__clang__) && __clang_major__ >= 11))
    if (ood_arm64_runtime_caps() & OOD_ARM_CAP_I8MM) {
        uk_arm64_i8_f32_8x32_i8mm_rt(k4, dual, pa_hi, pa_lo, pb_hi, pb_lo, cs_hi, cs_lo,
                                     s_hh, s_hl, beta, rs_f, cs_f, cptr, ldc, mr, nr);
        return;
    }
#endif
#if defined(__linux__) && !defined(__ARM_FEATURE_MATMUL_INT8) && !defined(__ARM_FEATURE_DOTPROD) && \
    ((defined(__GNUC__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 10))
    if (ood_arm64_runtime_caps() & OOD_ARM_CAP_DOTPROD) {
        uk_arm64_i8_f32_8x32_dp_rt(k4, dual, pa_hi, pa_lo, pb_hi, pb_lo,
                                   s_hh, s_hl, beta, rs_f, cs_f, cptr, ldc, mr, nr);
        return;
    }
#endif
#if !defined(__ARM_FEATURE_MATMUL_INT8)
    (void)cs_hi; (void)cs_lo;
#endif
    /* Streaming callers pass rs_f == NULL && cs_f == NULL and clamp all values to [-127, 127],
     * enabling overflow-free 2x vmull_s8+vmlal_s8 accumulation on generic ARMv8.0-A NEON. */
#if !defined(__ARM_FEATURE_MATMUL_INT8) && !defined(__ARM_FEATURE_DOTPROD)
    int safe_127 = (rs_f == NULL && cs_f == NULL) ? 1 : 0;
#endif
    if (!dual) {
        /* Single I8: 4x16 register-resident (16 acc + 4 B + 1 A = 21 NEON regs, zero spills) */
        for (int c0 = 0; c0 < nr; c0 += 16) {
            int rem_c = nr - c0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
            int32x4_t vcs0 = vld1q_s32(cs_hi + c0),     vcs1 = vld1q_s32(cs_hi + c0 + 4);
            int32x4_t vcs2 = vld1q_s32(cs_hi + c0 + 8), vcs3 = vld1q_s32(cs_hi + c0 + 12);
#endif
            for (int r0 = 0; r0 < mr; r0 += 4) {
                int rem_r = (mr - r0 < 4) ? (mr - r0) : 4;
                int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
                int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
                int32x4_t a20 = vdupq_n_s32(0), a21 = vdupq_n_s32(0), a22 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
                int32x4_t a30 = vdupq_n_s32(0), a31 = vdupq_n_s32(0), a32 = vdupq_n_s32(0), a33 = vdupq_n_s32(0);
                const int32_t *pah = pa_hi + r0;
                const int32_t *pbh = pb_hi + c0;

                if (rem_r == 4) {
                    int p = 0;
#if !defined(__ARM_FEATURE_MATMUL_INT8) && !defined(__ARM_FEATURE_DOTPROD)
                    if (safe_127) {
                        for (; p + 1 < k4; p += 2) {
                            const int32_t *pah1 = pah + OOD_I8_MR;
                            const int32_t *pbh1 = pbh + OOD_I8_NR;
                            int8x16_t s0_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[0] ^ 0x80808080u));
                            int8x16_t s0_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah1[0] ^ 0x80808080u));
                            int8x16_t s1_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[1] ^ 0x80808080u));
                            int8x16_t s1_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah1[1] ^ 0x80808080u));
                            int8x16_t s2_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[2] ^ 0x80808080u));
                            int8x16_t s2_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah1[2] ^ 0x80808080u));
                            int8x16_t s3_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[3] ^ 0x80808080u));
                            int8x16_t s3_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah1[3] ^ 0x80808080u));
                            int8x16_t b0_0 = vreinterpretq_s8_s32(vld1q_s32(pbh)),     b0_1 = vreinterpretq_s8_s32(vld1q_s32(pbh1));
                            a00 = ood_arm64_sdot2_127_s32(a00, s0_0, b0_0, s0_1, b0_1);
                            a10 = ood_arm64_sdot2_127_s32(a10, s1_0, b0_0, s1_1, b0_1);
                            a20 = ood_arm64_sdot2_127_s32(a20, s2_0, b0_0, s2_1, b0_1);
                            a30 = ood_arm64_sdot2_127_s32(a30, s3_0, b0_0, s3_1, b0_1);
                            int8x16_t b1_0 = vreinterpretq_s8_s32(vld1q_s32(pbh + 4)), b1_1 = vreinterpretq_s8_s32(vld1q_s32(pbh1 + 4));
                            a01 = ood_arm64_sdot2_127_s32(a01, s0_0, b1_0, s0_1, b1_1);
                            a11 = ood_arm64_sdot2_127_s32(a11, s1_0, b1_0, s1_1, b1_1);
                            a21 = ood_arm64_sdot2_127_s32(a21, s2_0, b1_0, s2_1, b1_1);
                            a31 = ood_arm64_sdot2_127_s32(a31, s3_0, b1_0, s3_1, b1_1);
                            int8x16_t b2_0 = vreinterpretq_s8_s32(vld1q_s32(pbh + 8)), b2_1 = vreinterpretq_s8_s32(vld1q_s32(pbh1 + 8));
                            a02 = ood_arm64_sdot2_127_s32(a02, s0_0, b2_0, s0_1, b2_1);
                            a12 = ood_arm64_sdot2_127_s32(a12, s1_0, b2_0, s1_1, b2_1);
                            a22 = ood_arm64_sdot2_127_s32(a22, s2_0, b2_0, s2_1, b2_1);
                            a32 = ood_arm64_sdot2_127_s32(a32, s3_0, b2_0, s3_1, b2_1);
                            int8x16_t b3_0 = vreinterpretq_s8_s32(vld1q_s32(pbh + 12)), b3_1 = vreinterpretq_s8_s32(vld1q_s32(pbh1 + 12));
                            a03 = ood_arm64_sdot2_127_s32(a03, s0_0, b3_0, s0_1, b3_1);
                            a13 = ood_arm64_sdot2_127_s32(a13, s1_0, b3_0, s1_1, b3_1);
                            a23 = ood_arm64_sdot2_127_s32(a23, s2_0, b3_0, s2_1, b3_1);
                            a33 = ood_arm64_sdot2_127_s32(a33, s3_0, b3_0, s3_1, b3_1);
                            pah += 2 * OOD_I8_MR; pbh += 2 * OOD_I8_NR;
                        }
                    }
#endif
                    for (; p < k4; p++) {
                        int8x16_t bh0 = vreinterpretq_s8_s32(vld1q_s32(pbh)),     bh1 = vreinterpretq_s8_s32(vld1q_s32(pbh + 4));
                        int8x16_t bh2 = vreinterpretq_s8_s32(vld1q_s32(pbh + 8)), bh3 = vreinterpretq_s8_s32(vld1q_s32(pbh + 12));
#if defined(__ARM_FEATURE_MATMUL_INT8)
                        uint8x16_t u0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[0]));
                        a00 = vusdotq_s32(a00, u0, bh0); a01 = vusdotq_s32(a01, u0, bh1); a02 = vusdotq_s32(a02, u0, bh2); a03 = vusdotq_s32(a03, u0, bh3);
                        uint8x16_t u1 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[1]));
                        a10 = vusdotq_s32(a10, u1, bh0); a11 = vusdotq_s32(a11, u1, bh1); a12 = vusdotq_s32(a12, u1, bh2); a13 = vusdotq_s32(a13, u1, bh3);
                        uint8x16_t u2 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[2]));
                        a20 = vusdotq_s32(a20, u2, bh0); a21 = vusdotq_s32(a21, u2, bh1); a22 = vusdotq_s32(a22, u2, bh2); a23 = vusdotq_s32(a23, u2, bh3);
                        uint8x16_t u3 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[3]));
                        a30 = vusdotq_s32(a30, u3, bh0); a31 = vusdotq_s32(a31, u3, bh1); a32 = vusdotq_s32(a32, u3, bh2); a33 = vusdotq_s32(a33, u3, bh3);
#else
                        int8x16_t s0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[0] ^ 0x80808080u));
                        a00 = ood_arm64_sdot_s32(a00, s0, bh0); a01 = ood_arm64_sdot_s32(a01, s0, bh1); a02 = ood_arm64_sdot_s32(a02, s0, bh2); a03 = ood_arm64_sdot_s32(a03, s0, bh3);
                        int8x16_t s1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[1] ^ 0x80808080u));
                        a10 = ood_arm64_sdot_s32(a10, s1, bh0); a11 = ood_arm64_sdot_s32(a11, s1, bh1); a12 = ood_arm64_sdot_s32(a12, s1, bh2); a13 = ood_arm64_sdot_s32(a13, s1, bh3);
                        int8x16_t s2 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[2] ^ 0x80808080u));
                        a20 = ood_arm64_sdot_s32(a20, s2, bh0); a21 = ood_arm64_sdot_s32(a21, s2, bh1); a22 = ood_arm64_sdot_s32(a22, s2, bh2); a23 = ood_arm64_sdot_s32(a23, s2, bh3);
                        int8x16_t s3 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[3] ^ 0x80808080u));
                        a30 = ood_arm64_sdot_s32(a30, s3, bh0); a31 = ood_arm64_sdot_s32(a31, s3, bh1); a32 = ood_arm64_sdot_s32(a32, s3, bh2); a33 = ood_arm64_sdot_s32(a33, s3, bh3);
#endif
                        pah += OOD_I8_MR; pbh += OOD_I8_NR;
                    }
                } else {
                    for (int p = 0; p < k4; p++) {
                        int8x16_t bh0 = vreinterpretq_s8_s32(vld1q_s32(pbh)),     bh1 = vreinterpretq_s8_s32(vld1q_s32(pbh + 4));
                        int8x16_t bh2 = vreinterpretq_s8_s32(vld1q_s32(pbh + 8)), bh3 = vreinterpretq_s8_s32(vld1q_s32(pbh + 12));
#if defined(__ARM_FEATURE_MATMUL_INT8)
                        uint8x16_t u0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[0]));
                        a00 = vusdotq_s32(a00, u0, bh0); a01 = vusdotq_s32(a01, u0, bh1); a02 = vusdotq_s32(a02, u0, bh2); a03 = vusdotq_s32(a03, u0, bh3);
                        if (rem_r > 1) { uint8x16_t u1 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[1])); a10 = vusdotq_s32(a10, u1, bh0); a11 = vusdotq_s32(a11, u1, bh1); a12 = vusdotq_s32(a12, u1, bh2); a13 = vusdotq_s32(a13, u1, bh3); }
                        if (rem_r > 2) { uint8x16_t u2 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[2])); a20 = vusdotq_s32(a20, u2, bh0); a21 = vusdotq_s32(a21, u2, bh1); a22 = vusdotq_s32(a22, u2, bh2); a23 = vusdotq_s32(a23, u2, bh3); }
#else
                        int8x16_t s0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[0] ^ 0x80808080u));
                        a00 = ood_arm64_sdot_s32(a00, s0, bh0); a01 = ood_arm64_sdot_s32(a01, s0, bh1); a02 = ood_arm64_sdot_s32(a02, s0, bh2); a03 = ood_arm64_sdot_s32(a03, s0, bh3);
                        if (rem_r > 1) { int8x16_t s1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[1] ^ 0x80808080u)); a10 = ood_arm64_sdot_s32(a10, s1, bh0); a11 = ood_arm64_sdot_s32(a11, s1, bh1); a12 = ood_arm64_sdot_s32(a12, s1, bh2); a13 = ood_arm64_sdot_s32(a13, s1, bh3); }
                        if (rem_r > 2) { int8x16_t s2 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[2] ^ 0x80808080u)); a20 = ood_arm64_sdot_s32(a20, s2, bh0); a21 = ood_arm64_sdot_s32(a21, s2, bh1); a22 = ood_arm64_sdot_s32(a22, s2, bh2); a23 = ood_arm64_sdot_s32(a23, s2, bh3); }
#endif
                        pah += OOD_I8_MR; pbh += OOD_I8_NR;
                    }
                }

                int32x4_t rows[4][4] = { {a00, a01, a02, a03}, {a10, a11, a12, a13}, {a20, a21, a22, a23}, {a30, a31, a32, a33} };
#if defined(__ARM_FEATURE_MATMUL_INT8)
                int32x4_t vcs[4] = { vcs0, vcs1, vcs2, vcs3 };
#endif
                for (int rr = 0; rr < rem_r; rr++) {
                    float *crow = cptr + (size_t)(r0 + rr) * ldc + c0;
                    float out_buf[16];
                    for (int cc = 0; cc < 4; cc++) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
                        float32x4_t fh = vcvtq_f32_s32(vsubq_s32(rows[rr][cc], vcs[cc]));
#else
                        float32x4_t fh = vcvtq_f32_s32(rows[rr][cc]);
#endif
                        float32x4_t res = (rs_f && cs_f)
                            ? vmulq_f32(fh, vmulq_n_f32(vld1q_f32(cs_f + c0 + cc * 4), rs_f[r0 + rr]))
                            : vmulq_n_f32(fh, s_hh);
                        if (rem_c >= 16) {
                            if (beta != 0.0f) res = vfmaq_n_f32(res, vld1q_f32(crow + cc * 4), beta);
                            vst1q_f32(crow + cc * 4, res);
                        } else {
                            vst1q_f32(out_buf + cc * 4, res);
                        }
                    }
                    if (rem_c < 16) {
                        if (beta != 0.0f) {
                            for (int j = 0; j < rem_c; j++) crow[j] = out_buf[j] + beta * crow[j];
                        } else {
                            memcpy(crow, out_buf, (size_t)rem_c * sizeof(float));
                        }
                    }
                }
            }
        }
        return;
    }

    /* Dual-INT8: 4x8 single-pass register-resident (8 ah + 8 al + 4 B + 2 A = 22 NEON regs, zero spills) */
    (void)rs_f; (void)cs_f;
    for (int c0 = 0; c0 < nr; c0 += 8) {
        int rem_c = nr - c0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
        int32x4_t vcsh0 = vld1q_s32(cs_hi + c0), vcsh1 = vld1q_s32(cs_hi + c0 + 4);
        int32x4_t vcsl0 = vaddq_s32(vcsh0, vld1q_s32(cs_lo + c0));
        int32x4_t vcsl1 = vaddq_s32(vcsh1, vld1q_s32(cs_lo + c0 + 4));
#endif
        for (int r0 = 0; r0 < mr; r0 += 4) {
            int rem_r = (mr - r0 < 4) ? (mr - r0) : 4;
            int32x4_t ah00 = vdupq_n_s32(0), ah01 = vdupq_n_s32(0);
            int32x4_t ah10 = vdupq_n_s32(0), ah11 = vdupq_n_s32(0);
            int32x4_t ah20 = vdupq_n_s32(0), ah21 = vdupq_n_s32(0);
            int32x4_t ah30 = vdupq_n_s32(0), ah31 = vdupq_n_s32(0);
            int32x4_t al00 = vdupq_n_s32(0), al01 = vdupq_n_s32(0);
            int32x4_t al10 = vdupq_n_s32(0), al11 = vdupq_n_s32(0);
            int32x4_t al20 = vdupq_n_s32(0), al21 = vdupq_n_s32(0);
            int32x4_t al30 = vdupq_n_s32(0), al31 = vdupq_n_s32(0);
            const int32_t *pah = pa_hi + r0, *pal = pa_lo + r0;
            const int32_t *pbh = pb_hi + c0, *pbl = pb_lo + c0;

            if (rem_r == 4) {
                int p = 0;
#if !defined(__ARM_FEATURE_MATMUL_INT8) && !defined(__ARM_FEATURE_DOTPROD)
                if (safe_127) {
                    /* DualI8 HL = Al*Bh + Ah*Bl is ALREADY a 2-term sum -> use sdot2_127 directly!
                     * And HH accumulates 2 consecutive p steps via sdot2_127 (cuts DualI8 instr by 33%). */
                    for (; p + 1 < k4; p += 2) {
                        const int32_t *pah1 = pah + OOD_I8_MR, *pal1 = pal + OOD_I8_MR;
                        const int32_t *pbh1 = pbh + OOD_I8_NR, *pbl1 = pbl + OOD_I8_NR;
                        int8x16_t bh0_0 = vreinterpretq_s8_s32(vld1q_s32(pbh)),     bh1_0 = vreinterpretq_s8_s32(vld1q_s32(pbh + 4));
                        int8x16_t bl0_0 = vreinterpretq_s8_s32(vld1q_s32(pbl)),     bl1_0 = vreinterpretq_s8_s32(vld1q_s32(pbl + 4));
                        int8x16_t bh0_1 = vreinterpretq_s8_s32(vld1q_s32(pbh1)),    bh1_1 = vreinterpretq_s8_s32(vld1q_s32(pbh1 + 4));
                        int8x16_t bl0_1 = vreinterpretq_s8_s32(vld1q_s32(pbl1)),    bl1_1 = vreinterpretq_s8_s32(vld1q_s32(pbl1 + 4));

                        int8x16_t sh0_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[0]  ^ 0x80808080u));
                        int8x16_t sl0_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[0]  ^ 0x80808080u));
                        int8x16_t sh0_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah1[0] ^ 0x80808080u));
                        int8x16_t sl0_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal1[0] ^ 0x80808080u));
                        ah00 = ood_arm64_sdot2_127_s32(ah00, sh0_0, bh0_0, sh0_1, bh0_1);
                        ah01 = ood_arm64_sdot2_127_s32(ah01, sh0_0, bh1_0, sh0_1, bh1_1);
                        al00 = ood_arm64_sdot2_127_s32(al00, sl0_0, bh0_0, sh0_0, bl0_0);
                        al00 = ood_arm64_sdot2_127_s32(al00, sl0_1, bh0_1, sh0_1, bl0_1);
                        al01 = ood_arm64_sdot2_127_s32(al01, sl0_0, bh1_0, sh0_0, bl1_0);
                        al01 = ood_arm64_sdot2_127_s32(al01, sl0_1, bh1_1, sh0_1, bl1_1);

                        int8x16_t sh1_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[1]  ^ 0x80808080u));
                        int8x16_t sl1_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[1]  ^ 0x80808080u));
                        int8x16_t sh1_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah1[1] ^ 0x80808080u));
                        int8x16_t sl1_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal1[1] ^ 0x80808080u));
                        ah10 = ood_arm64_sdot2_127_s32(ah10, sh1_0, bh0_0, sh1_1, bh0_1);
                        ah11 = ood_arm64_sdot2_127_s32(ah11, sh1_0, bh1_0, sh1_1, bh1_1);
                        al10 = ood_arm64_sdot2_127_s32(al10, sl1_0, bh0_0, sh1_0, bl0_0);
                        al10 = ood_arm64_sdot2_127_s32(al10, sl1_1, bh0_1, sh1_1, bl0_1);
                        al11 = ood_arm64_sdot2_127_s32(al11, sl1_0, bh1_0, sh1_0, bl1_0);
                        al11 = ood_arm64_sdot2_127_s32(al11, sl1_1, bh1_1, sh1_1, bl1_1);

                        int8x16_t sh2_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[2]  ^ 0x80808080u));
                        int8x16_t sl2_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[2]  ^ 0x80808080u));
                        int8x16_t sh2_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah1[2] ^ 0x80808080u));
                        int8x16_t sl2_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal1[2] ^ 0x80808080u));
                        ah20 = ood_arm64_sdot2_127_s32(ah20, sh2_0, bh0_0, sh2_1, bh0_1);
                        ah21 = ood_arm64_sdot2_127_s32(ah21, sh2_0, bh1_0, sh2_1, bh1_1);
                        al20 = ood_arm64_sdot2_127_s32(al20, sl2_0, bh0_0, sh2_0, bl0_0);
                        al20 = ood_arm64_sdot2_127_s32(al20, sl2_1, bh0_1, sh2_1, bl0_1);
                        al21 = ood_arm64_sdot2_127_s32(al21, sl2_0, bh1_0, sh2_0, bl1_0);
                        al21 = ood_arm64_sdot2_127_s32(al21, sl2_1, bh1_1, sh2_1, bl1_1);

                        int8x16_t sh3_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[3]  ^ 0x80808080u));
                        int8x16_t sl3_0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[3]  ^ 0x80808080u));
                        int8x16_t sh3_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah1[3] ^ 0x80808080u));
                        int8x16_t sl3_1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal1[3] ^ 0x80808080u));
                        ah30 = ood_arm64_sdot2_127_s32(ah30, sh3_0, bh0_0, sh3_1, bh0_1);
                        ah31 = ood_arm64_sdot2_127_s32(ah31, sh3_0, bh1_0, sh3_1, bh1_1);
                        al30 = ood_arm64_sdot2_127_s32(al30, sl3_0, bh0_0, sh3_0, bl0_0);
                        al30 = ood_arm64_sdot2_127_s32(al30, sl3_1, bh0_1, sh3_1, bl0_1);
                        al31 = ood_arm64_sdot2_127_s32(al31, sl3_0, bh1_0, sh3_0, bl1_0);
                        al31 = ood_arm64_sdot2_127_s32(al31, sl3_1, bh1_1, sh3_1, bl1_1);

                        pah += 2 * OOD_I8_MR; pal += 2 * OOD_I8_MR; pbh += 2 * OOD_I8_NR; pbl += 2 * OOD_I8_NR;
                    }
                }
#endif
                for (; p < k4; p++) {
                    int8x16_t bh0 = vreinterpretq_s8_s32(vld1q_s32(pbh)), bh1 = vreinterpretq_s8_s32(vld1q_s32(pbh + 4));
                    int8x16_t bl0 = vreinterpretq_s8_s32(vld1q_s32(pbl)), bl1 = vreinterpretq_s8_s32(vld1q_s32(pbl + 4));
#if defined(__ARM_FEATURE_MATMUL_INT8)
                    uint8x16_t uh0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[0])), ul0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pal[0]));
                    ah00 = vusdotq_s32(ah00, uh0, bh0); ah01 = vusdotq_s32(ah01, uh0, bh1);
                    al00 = vusdotq_s32(vusdotq_s32(al00, ul0, bh0), uh0, bl0); al01 = vusdotq_s32(vusdotq_s32(al01, ul0, bh1), uh0, bl1);
                    uint8x16_t uh1 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[1])), ul1 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pal[1]));
                    ah10 = vusdotq_s32(ah10, uh1, bh0); ah11 = vusdotq_s32(ah11, uh1, bh1);
                    al10 = vusdotq_s32(vusdotq_s32(al10, ul1, bh0), uh1, bl0); al11 = vusdotq_s32(vusdotq_s32(al11, ul1, bh1), uh1, bl1);
                    uint8x16_t uh2 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[2])), ul2 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pal[2]));
                    ah20 = vusdotq_s32(ah20, uh2, bh0); ah21 = vusdotq_s32(ah21, uh2, bh1);
                    al20 = vusdotq_s32(vusdotq_s32(al20, ul2, bh0), uh2, bl0); al21 = vusdotq_s32(vusdotq_s32(al21, ul2, bh1), uh2, bl1);
                    uint8x16_t uh3 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[3])), ul3 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pal[3]));
                    ah30 = vusdotq_s32(ah30, uh3, bh0); ah31 = vusdotq_s32(ah31, uh3, bh1);
                    al30 = vusdotq_s32(vusdotq_s32(al30, ul3, bh0), uh3, bl0); al31 = vusdotq_s32(vusdotq_s32(al31, ul3, bh1), uh3, bl1);
#else
                    int8x16_t sh0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[0] ^ 0x80808080u)), sl0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[0] ^ 0x80808080u));
                    ah00 = ood_arm64_sdot_s32(ah00, sh0, bh0); ah01 = ood_arm64_sdot_s32(ah01, sh0, bh1);
                    al00 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al00, sl0, bh0), sh0, bl0); al01 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al01, sl0, bh1), sh0, bl1);
                    int8x16_t sh1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[1] ^ 0x80808080u)), sl1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[1] ^ 0x80808080u));
                    ah10 = ood_arm64_sdot_s32(ah10, sh1, bh0); ah11 = ood_arm64_sdot_s32(ah11, sh1, bh1);
                    al10 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al10, sl1, bh0), sh1, bl0); al11 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al11, sl1, bh1), sh1, bl1);
                    int8x16_t sh2 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[2] ^ 0x80808080u)), sl2 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[2] ^ 0x80808080u));
                    ah20 = ood_arm64_sdot_s32(ah20, sh2, bh0); ah21 = ood_arm64_sdot_s32(ah21, sh2, bh1);
                    al20 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al20, sl2, bh0), sh2, bl0); al21 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al21, sl2, bh1), sh2, bl1);
                    int8x16_t sh3 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[3] ^ 0x80808080u)), sl3 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[3] ^ 0x80808080u));
                    ah30 = ood_arm64_sdot_s32(ah30, sh3, bh0); ah31 = ood_arm64_sdot_s32(ah31, sh3, bh1);
                    al30 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al30, sl3, bh0), sh3, bl0); al31 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al31, sl3, bh1), sh3, bl1);
#endif
                    pah += OOD_I8_MR; pal += OOD_I8_MR; pbh += OOD_I8_NR; pbl += OOD_I8_NR;
                }
            } else {
                for (int p = 0; p < k4; p++) {
                    int8x16_t bh0 = vreinterpretq_s8_s32(vld1q_s32(pbh)), bh1 = vreinterpretq_s8_s32(vld1q_s32(pbh + 4));
                    int8x16_t bl0 = vreinterpretq_s8_s32(vld1q_s32(pbl)), bl1 = vreinterpretq_s8_s32(vld1q_s32(pbl + 4));
#if defined(__ARM_FEATURE_MATMUL_INT8)
                    uint8x16_t uh0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[0])), ul0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pal[0]));
                    ah00 = vusdotq_s32(ah00, uh0, bh0); ah01 = vusdotq_s32(ah01, uh0, bh1);
                    al00 = vusdotq_s32(vusdotq_s32(al00, ul0, bh0), uh0, bl0); al01 = vusdotq_s32(vusdotq_s32(al01, ul0, bh1), uh0, bl1);
                    if (rem_r > 1) { uint8x16_t uh1 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[1])), ul1 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pal[1])); ah10 = vusdotq_s32(ah10, uh1, bh0); ah11 = vusdotq_s32(ah11, uh1, bh1); al10 = vusdotq_s32(vusdotq_s32(al10, ul1, bh0), uh1, bl0); al11 = vusdotq_s32(vusdotq_s32(al11, ul1, bh1), uh1, bl1); }
                    if (rem_r > 2) { uint8x16_t uh2 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pah[2])), ul2 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)pal[2])); ah20 = vusdotq_s32(ah20, uh2, bh0); ah21 = vusdotq_s32(ah21, uh2, bh1); al20 = vusdotq_s32(vusdotq_s32(al20, ul2, bh0), uh2, bl0); al21 = vusdotq_s32(vusdotq_s32(al21, ul2, bh1), uh2, bl1); }
#else
                    int8x16_t sh0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[0] ^ 0x80808080u)), sl0 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[0] ^ 0x80808080u));
                    ah00 = ood_arm64_sdot_s32(ah00, sh0, bh0); ah01 = ood_arm64_sdot_s32(ah01, sh0, bh1);
                    al00 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al00, sl0, bh0), sh0, bl0); al01 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al01, sl0, bh1), sh0, bl1);
                    if (rem_r > 1) { int8x16_t sh1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[1] ^ 0x80808080u)), sl1 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[1] ^ 0x80808080u)); ah10 = ood_arm64_sdot_s32(ah10, sh1, bh0); ah11 = ood_arm64_sdot_s32(ah11, sh1, bh1); al10 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al10, sl1, bh0), sh1, bl0); al11 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al11, sl1, bh1), sh1, bl1); }
                    if (rem_r > 2) { int8x16_t sh2 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pah[2] ^ 0x80808080u)), sl2 = vreinterpretq_s8_u32(vdupq_n_u32((uint32_t)pal[2] ^ 0x80808080u)); ah20 = ood_arm64_sdot_s32(ah20, sh2, bh0); ah21 = ood_arm64_sdot_s32(ah21, sh2, bh1); al20 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al20, sl2, bh0), sh2, bl0); al21 = ood_arm64_sdot_s32(ood_arm64_sdot_s32(al21, sl2, bh1), sh2, bl1); }
#endif
                    pah += OOD_I8_MR; pal += OOD_I8_MR; pbh += OOD_I8_NR; pbl += OOD_I8_NR;
                }
            }

            int32x4_t ah_r[4][2] = { {ah00, ah01}, {ah10, ah11}, {ah20, ah21}, {ah30, ah31} };
            int32x4_t al_r[4][2] = { {al00, al01}, {al10, al11}, {al20, al21}, {al30, al31} };
#if defined(__ARM_FEATURE_MATMUL_INT8)
            int32x4_t vcsh[2] = { vcsh0, vcsh1 }, vcsl[2] = { vcsl0, vcsl1 };
#endif
            for (int rr = 0; rr < rem_r; rr++) {
                float *crow = cptr + (size_t)(r0 + rr) * ldc + c0;
                float out_buf[8];
                for (int cc = 0; cc < 2; cc++) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
                    float32x4_t fh = vcvtq_f32_s32(vsubq_s32(ah_r[rr][cc], vcsh[cc]));
                    float32x4_t fl = vcvtq_f32_s32(vsubq_s32(al_r[rr][cc], vcsl[cc]));
#else
                    float32x4_t fh = vcvtq_f32_s32(ah_r[rr][cc]);
                    float32x4_t fl = vcvtq_f32_s32(al_r[rr][cc]);
#endif
                    float32x4_t res = vfmaq_n_f32(vmulq_n_f32(fh, s_hh), fl, s_hl);
                    if (rem_c >= 8) {
                        if (beta != 0.0f) res = vfmaq_n_f32(res, vld1q_f32(crow + cc * 4), beta);
                        vst1q_f32(crow + cc * 4, res);
                    } else {
                        vst1q_f32(out_buf + cc * 4, res);
                    }
                }
                if (rem_c < 8) {
                    if (beta != 0.0f) {
                        for (int j = 0; j < rem_c; j++) crow[j] = out_buf[j] + beta * crow[j];
                    } else {
                        memcpy(crow, out_buf, (size_t)rem_c * sizeof(float));
                    }
                }
            }
        }
    }
}
#endif

static void ood_i8_tile_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    ood_i8_par_ctx_t *g = (ood_i8_par_ctx_t *)vctx;
    int k4 = g->B_hi->K_pad / 4;
    size_t need = (size_t)OOD_I8_MC * (size_t)k4;
    if (!ensure_tls_i8_pack(need, g->dual)) return;

    int last_ti = -1;
    for (size_t t = begin; t < end; t++) {
        int ti = (int)(t / (size_t)g->n_ntiles);
        int tj = (int)(t % (size_t)g->n_ntiles);
        int i0 = ti * OOD_I8_MC;
        int j0 = tj * OOD_I8_NC;
        int mc = (g->M - i0 < OOD_I8_MC) ? (g->M - i0) : OOD_I8_MC;
        int nc = (g->N - j0 < OOD_I8_NC) ? (g->N - j0) : OOD_I8_NC;

        /* v0.7.5: Deduplicate A-strip packing across consecutive N-tiles of same M-strip */
        if (ti != last_ti) {
            ood_pack_A_u8_strip(mc, g->K, g->B_hi->K_pad, g->A_hi + (size_t)i0 * g->lda, g->lda, t_i8_pa_hi);
            if (g->dual)
                ood_pack_A_u8_strip(mc, g->K, g->B_hi->K_pad, g->A_lo + (size_t)i0 * g->lda, g->lda, t_i8_pa_lo);
            last_ti = ti;
        }

        const float *b_col_scales = g->B_hi->col_scale;
        for (int jr = 0; jr < nc; jr += OOD_I8_NR) {
            int nr = (nc - jr < OOD_I8_NR) ? (nc - jr) : OOD_I8_NR;
            size_t b_off = (size_t)((j0 + jr) / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
            const int32_t *pb_hi = g->B_hi->data + b_off;
            const int32_t *cs_hi = g->B_hi->colsum + j0 + jr;
            const float *cs_f = b_col_scales ? (b_col_scales + j0 + jr) : NULL;
            for (int ir = 0; ir < mc; ir += OOD_I8_MR) {
                int mr = (mc - ir < OOD_I8_MR) ? (mc - ir) : OOD_I8_MR;
                size_t a_off = (size_t)(ir / OOD_I8_MR) * (size_t)k4 * OOD_I8_MR;
                float *cptr = g->C + (size_t)(i0 + ir) * g->ldc + (j0 + jr);
                const float *rs_f = g->row_scales ? (g->row_scales + i0 + ir) : NULL;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
                if (!g->dual) {
                    uk_vnni_i8_f32_8x32(k4, t_i8_pa_hi + a_off, pb_hi, cs_hi,
                                       g->s_hh, g->beta, rs_f, cs_f, cptr, g->ldc, mr, nr);
                } else {
                    const int32_t *pb_lo = g->B_lo->data + b_off;
                    const int32_t *cs_lo = g->B_lo->colsum + j0 + jr;
                    uk_dual_i8_fused_f32_8x32(k4, t_i8_pa_hi + a_off, t_i8_pa_lo + a_off,
                                              pb_hi, pb_lo, cs_hi, cs_lo,
                                              g->s_hh, g->s_hl, g->beta, cptr, g->ldc, mr, nr);
                }
#elif defined(__AVX2__)
                if (!g->dual) {
                    uk_avx2_i8_f32_8x32(k4, t_i8_pa_hi + a_off, pb_hi, cs_hi,
                                        g->s_hh, g->beta, rs_f, cs_f, cptr, g->ldc, mr, nr);
                } else {
                    const int32_t *pb_lo = g->B_lo->data + b_off;
                    const int32_t *cs_lo = g->B_lo->colsum + j0 + jr;
                    uk_avx2_dual_i8_f32_8x32(k4, t_i8_pa_hi + a_off, t_i8_pa_lo + a_off,
                                             pb_hi, pb_lo, cs_hi, cs_lo,
                                             g->s_hh, g->s_hl, g->beta, cptr, g->ldc, mr, nr);
                }
#elif defined(__aarch64__)
                const int32_t *pb_lo_base = g->dual ? (g->B_lo->data + b_off) : NULL;
                const int32_t *cs_lo_base = g->dual ? (g->B_lo->colsum + j0 + jr) : NULL;
                uk_arm64_i8_f32_8x32(k4, g->dual, t_i8_pa_hi + a_off, t_i8_pa_lo + a_off,
                                     pb_hi, pb_lo_base, cs_hi, cs_lo_base,
                                     g->s_hh, g->s_hl, g->beta, rs_f, cs_f, cptr, g->ldc, mr, nr);
#else
                /* Portable scalar fallback */
                for (int r = 0; r < mr; r++) {
                    for (int c = 0; c < nr; c++) {
                        int32_t acc_hh = -cs_hi[c], acc_hl = 0;
                        const int32_t *pah = t_i8_pa_hi + a_off;
                        const int32_t *pal = t_i8_pa_lo + a_off;
                        const int32_t *pbh = pb_hi;
                        const int32_t *pbl = g->dual ? (g->B_lo->data + b_off) : NULL;
                        for (int p = 0; p < k4; p++) {
                            uint32_t ah = (uint32_t)pah[r], bh = (uint32_t)pbh[c];
                            for (int b = 0; b < 4; b++) {
                                uint8_t uah = (uint8_t)(ah >> (8 * b));
                                int8_t  sbh = (int8_t)(bh >> (8 * b));
                                acc_hh += (int32_t)uah * (int32_t)sbh;
                                if (g->dual) {
                                    uint8_t ual = (uint8_t)((uint32_t)pal[r] >> (8 * b));
                                    int8_t  sbl = (int8_t)((uint32_t)pbl[c] >> (8 * b));
                                    acc_hl += (int32_t)ual * (int32_t)sbh + (int32_t)uah * (int32_t)sbl;
                                }
                            }
                            pah += OOD_I8_MR; pbh += OOD_I8_NR;
                            if (g->dual) { pal += OOD_I8_MR; pbl += OOD_I8_NR; }
                        }
                        float val;
                        if (g->dual) {
                            acc_hl -= (cs_hi[c] + g->B_lo->colsum[j0 + jr + c]);
                            val = (float)acc_hh * g->s_hh + (float)acc_hl * g->s_hl;
                        } else if (rs_f && cs_f) {
                            val = (float)acc_hh * (rs_f[r] * cs_f[c]);
                        } else {
                            val = (float)acc_hh * g->s_hh;
                        }
                        if (g->beta != 0.0f) val += g->beta * cptr[(size_t)r * g->ldc + c];
                        cptr[(size_t)r * g->ldc + c] = val;
                    }
                }
#endif
            }
        }
    }
}

static size_t ood_i8_choose_grain(size_t total, uint32_t nt) {
    if (nt <= 1 || total <= (size_t)nt * 4) return 1;
    size_t g = total / ((size_t)nt * 4);
    return g > 1 ? g : 1;
}

void ood_gemm_i8_prepacked_ex(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const int8_t *A, int lda,
    const ood_gemm_i8_bpack_t *B_pack,
    float scale, float beta,
    float *C_f32, int ldc
) {
    if (M <= 0 || N <= 0 || K <= 0 || !B_pack || !B_pack->data) return;
    int n_mtiles = (M + OOD_I8_MC - 1) / OOD_I8_MC;
    int n_ntiles = (N + OOD_I8_NC - 1) / OOD_I8_NC;
    size_t total = (size_t)n_mtiles * (size_t)n_ntiles;
    ood_i8_par_ctx_t ctx = { M, N, K, A, NULL, lda, B_pack, NULL, scale, 0.0f, beta, NULL, C_f32, ldc, n_ntiles, 0 };
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1;
    if (pool && nt >= 2 && total >= 2) {
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = ood_i8_choose_grain(total, nt), .expected_skew = 0 };
        ood_cpu_parallel_for(pool, total, &dopts, ood_i8_tile_worker, &ctx);
    } else {
        ood_i8_tile_worker(0, 0, total, &ctx);
    }
}

void ood_gemm_i8_prepacked(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const int8_t *A, int lda,
    const ood_gemm_i8_bpack_t *B_pack,
    float scale,
    float *C_f32, int ldc
) {
    ood_gemm_i8_prepacked_ex(pool, M, N, K, A, lda, B_pack, scale, 0.0f, C_f32, ldc);
}

void ood_gemm_i8_prepacked_pc(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const int8_t *A_i8, int lda,
    const float *row_scales,
    const ood_gemm_i8_bpack_t *B_pack,
    float *C_f32, int ldc
) {
    if (M <= 0 || N <= 0 || K <= 0 || !B_pack || !B_pack->data || !B_pack->col_scale || !row_scales) return;
    int n_mtiles = (M + OOD_I8_MC - 1) / OOD_I8_MC;
    int n_ntiles = (N + OOD_I8_NC - 1) / OOD_I8_NC;
    size_t total = (size_t)n_mtiles * (size_t)n_ntiles;
    ood_i8_par_ctx_t ctx = { M, N, K, A_i8, NULL, lda, B_pack, NULL, 1.0f, 0.0f, 0.0f, row_scales, C_f32, ldc, n_ntiles, 0 };
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1;
    if (pool && nt >= 2 && total >= 2) {
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = ood_i8_choose_grain(total, nt), .expected_skew = 0 };
        ood_cpu_parallel_for(pool, total, &dopts, ood_i8_tile_worker, &ctx);
    } else {
        ood_i8_tile_worker(0, 0, total, &ctx);
    }
}

void ood_gemm_dual_i8_fused_ex(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const int8_t *A_hi, const int8_t *A_lo, int lda,
    const ood_gemm_i8_bpack_t *B_hi_pack,
    const ood_gemm_i8_bpack_t *B_lo_pack,
    float s_hh, float s_hl, float beta,
    float *C_f32, int ldc
) {
    if (M <= 0 || N <= 0 || K <= 0 || !B_hi_pack || !B_lo_pack) return;
    int n_mtiles = (M + OOD_I8_MC - 1) / OOD_I8_MC;
    int n_ntiles = (N + OOD_I8_NC - 1) / OOD_I8_NC;
    size_t total = (size_t)n_mtiles * (size_t)n_ntiles;
    ood_i8_par_ctx_t ctx = { M, N, K, A_hi, A_lo, lda, B_hi_pack, B_lo_pack, s_hh, s_hl, beta, NULL, C_f32, ldc, n_ntiles, 1 };
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1;
    if (pool && nt >= 2 && total >= 2) {
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = ood_i8_choose_grain(total, nt), .expected_skew = 0 };
        ood_cpu_parallel_for(pool, total, &dopts, ood_i8_tile_worker, &ctx);
    } else {
        ood_i8_tile_worker(0, 0, total, &ctx);
    }
}

void ood_gemm_dual_i8_fused(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const int8_t *A_hi, const int8_t *A_lo, int lda,
    const ood_gemm_i8_bpack_t *B_hi_pack,
    const ood_gemm_i8_bpack_t *B_lo_pack,
    float s_hh, float s_hl,
    float *C_f32, int ldc
) {
    ood_gemm_dual_i8_fused_ex(pool, M, N, K, A_hi, A_lo, lda, B_hi_pack, B_lo_pack, s_hh, s_hl, 0.0f, C_f32, ldc);
}

/* =========================================================================
 * v0.7.6: Persistent Big-CPU Zero-Pack VNNI GEMV & Fused GeGLU Primitives
 * ========================================================================= */
void ood_quantize_vec_u8(
    const float *x, int K,
    uint32_t *dst_u8_quads,
    float *out_scale
) {
    int K_pad = (K + 3) & ~3;
    int k4 = K_pad / 4;
    float amax = 0.0f;
    int k = 0;
#if defined(__AVX512F__)
    __m512 vmax = _mm512_setzero_ps();
    __m512i smask = _mm512_set1_epi32(0x7fffffff);
    for (; k + 16 <= K; k += 16) {
        __m512 v = _mm512_loadu_ps(x + k);
        __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), smask));
        vmax = _mm512_max_ps(vmax, av);
    }
    amax = _mm512_reduce_max_ps(vmax);
#endif
    for (; k < K; k++) {
        float v = x[k] < 0.0f ? -x[k] : x[k];
        if (v > amax) amax = v;
    }
    if (amax < 1e-12f) {
        *out_scale = 0.0f;
        for (int p = 0; p < k4; p++) dst_u8_quads[p] = 0x80808080u;
        return;
    }
    *out_scale = amax / 127.0f;
    float inv = 127.0f / amax;
    uint8_t *dst_b = (uint8_t *)dst_u8_quads;
    k = 0;
#if defined(__AVX512F__)
    __m512 vinv = _mm512_set1_ps(inv);
    __m512 vmin = _mm512_set1_ps(-127.0f);
    __m512 vmax_c = _mm512_set1_ps(127.0f);
    __m128i vxor = _mm_set1_epi8((char)0x80);
    for (; k + 16 <= K; k += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + k), vinv);
        v = _mm512_min_ps(_mm512_max_ps(v, vmin), vmax_c);
        __m128i vb = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(v));
        vb = _mm_xor_si128(vb, vxor);
        _mm_storeu_si128((__m128i *)(dst_b + k), vb);
    }
#endif
    for (; k < K; k++) {
        int q = ood_round_clamp_i8((double)(x[k] * inv));
        dst_b[k] = (uint8_t)((int8_t)q ^ 0x80u);
    }
    for (; k < K_pad; k++) dst_b[k] = 0x80u;
}

static inline float ood_gelu_tanh_f32(float x) {
    const float c = 0.7978845608f;
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

void ood_gemv_i8_slice_pc(
    int K, int j_begin, int j_end,
    const uint32_t *a_u8_quads, float a_scale,
    const ood_gemm_i8_bpack_t *B_pack,
    float *Y
) {
    (void)K;
    if (j_begin >= j_end) return;
    int k4 = B_pack->K_pad / 4;
    int N = B_pack->N;
    if (j_end > N) j_end = N;

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    __m512 va_s = _mm512_set1_ps(a_scale);
    int j = j_begin;
    /* 64-col dual-panel 2-way K-unrolled fast path (8 ZMM accumulators) */
    for (; j + 64 <= j_end; j += 64) {
        const int32_t *pb0 = B_pack->data + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        const int32_t *pb1 = pb0 + (size_t)k4 * OOD_I8_NR;
        __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
        __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
        __m512i d00 = _mm512_setzero_si512(), d01 = _mm512_setzero_si512();
        __m512i d10 = _mm512_setzero_si512(), d11 = _mm512_setzero_si512();
        int p = 0;
        for (; p + 2 <= k4; p += 2) {
            _mm_prefetch((const char *)(pb0 + 128), _MM_HINT_T0);
            _mm_prefetch((const char *)(pb1 + 128), _MM_HINT_T0);
            __m512i a0 = _mm512_set1_epi32((int32_t)a_u8_quads[p]);
            c00 = _mm512_dpbusd_epi32(c00, a0, _mm512_loadu_si512((const void *)pb0));
            c01 = _mm512_dpbusd_epi32(c01, a0, _mm512_loadu_si512((const void *)(pb0 + 16)));
            c10 = _mm512_dpbusd_epi32(c10, a0, _mm512_loadu_si512((const void *)pb1));
            c11 = _mm512_dpbusd_epi32(c11, a0, _mm512_loadu_si512((const void *)(pb1 + 16)));

            __m512i a1 = _mm512_set1_epi32((int32_t)a_u8_quads[p + 1]);
            d00 = _mm512_dpbusd_epi32(d00, a1, _mm512_loadu_si512((const void *)(pb0 + 32)));
            d01 = _mm512_dpbusd_epi32(d01, a1, _mm512_loadu_si512((const void *)(pb0 + 48)));
            d10 = _mm512_dpbusd_epi32(d10, a1, _mm512_loadu_si512((const void *)(pb1 + 32)));
            d11 = _mm512_dpbusd_epi32(d11, a1, _mm512_loadu_si512((const void *)(pb1 + 48)));
            pb0 += 64; pb1 += 64;
        }
        for (; p < k4; p++) {
            __m512i a0 = _mm512_set1_epi32((int32_t)a_u8_quads[p]);
            c00 = _mm512_dpbusd_epi32(c00, a0, _mm512_loadu_si512((const void *)pb0));
            c01 = _mm512_dpbusd_epi32(c01, a0, _mm512_loadu_si512((const void *)(pb0 + 16)));
            c10 = _mm512_dpbusd_epi32(c10, a0, _mm512_loadu_si512((const void *)pb1));
            c11 = _mm512_dpbusd_epi32(c11, a0, _mm512_loadu_si512((const void *)(pb1 + 16)));
            pb0 += 32; pb1 += 32;
        }
        c00 = _mm512_sub_epi32(_mm512_add_epi32(c00, d00), _mm512_loadu_si512((const void *)(B_pack->colsum + j)));
        c01 = _mm512_sub_epi32(_mm512_add_epi32(c01, d01), _mm512_loadu_si512((const void *)(B_pack->colsum + j + 16)));
        c10 = _mm512_sub_epi32(_mm512_add_epi32(c10, d10), _mm512_loadu_si512((const void *)(B_pack->colsum + j + 32)));
        c11 = _mm512_sub_epi32(_mm512_add_epi32(c11, d11), _mm512_loadu_si512((const void *)(B_pack->colsum + j + 48)));

        _mm512_storeu_ps(Y + j,      _mm512_mul_ps(_mm512_cvtepi32_ps(c00), _mm512_mul_ps(va_s, _mm512_loadu_ps(B_pack->col_scale + j))));
        _mm512_storeu_ps(Y + j + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(c01), _mm512_mul_ps(va_s, _mm512_loadu_ps(B_pack->col_scale + j + 16))));
        _mm512_storeu_ps(Y + j + 32, _mm512_mul_ps(_mm512_cvtepi32_ps(c10), _mm512_mul_ps(va_s, _mm512_loadu_ps(B_pack->col_scale + j + 32))));
        _mm512_storeu_ps(Y + j + 48, _mm512_mul_ps(_mm512_cvtepi32_ps(c11), _mm512_mul_ps(va_s, _mm512_loadu_ps(B_pack->col_scale + j + 48))));
    }
    /* Remaining 32-col panel */
    for (; j < j_end; j += 32) {
        int nr = (j_end - j < 32) ? (j_end - j) : 32;
        const int32_t *pb0 = B_pack->data + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
        for (int p = 0; p < k4; p++) {
            __m512i a0 = _mm512_set1_epi32((int32_t)a_u8_quads[p]);
            c00 = _mm512_dpbusd_epi32(c00, a0, _mm512_loadu_si512((const void *)pb0));
            c01 = _mm512_dpbusd_epi32(c01, a0, _mm512_loadu_si512((const void *)(pb0 + 16)));
            pb0 += 32;
        }
        c00 = _mm512_sub_epi32(c00, _mm512_loadu_si512((const void *)(B_pack->colsum + j)));
        c01 = _mm512_sub_epi32(c01, _mm512_loadu_si512((const void *)(B_pack->colsum + j + 16)));
        __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(c00), _mm512_mul_ps(va_s, _mm512_loadu_ps(B_pack->col_scale + j)));
        __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(c01), _mm512_mul_ps(va_s, _mm512_loadu_ps(B_pack->col_scale + j + 16)));
        if (nr == 32) {
            _mm512_storeu_ps(Y + j, f0);
            _mm512_storeu_ps(Y + j + 16, f1);
        } else {
            __mmask16 m0 = (nr >= 16) ? 0xFFFFu : (uint16_t)((1u << nr) - 1u);
            __mmask16 m1 = (nr > 16)  ? (uint16_t)((1u << (nr - 16)) - 1u) : 0u;
            if (m0) _mm512_mask_storeu_ps(Y + j, m0, f0);
            if (m1) _mm512_mask_storeu_ps(Y + j + 16, m1, f1);
        }
    }
#else
    for (int j = j_begin; j < j_end; j += 32) {
        int nr = (j_end - j < 32) ? (j_end - j) : 32;
        const int32_t *pb0 = B_pack->data + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        for (int c = 0; c < nr; c++) {
            int32_t acc = -B_pack->colsum[j + c];
            const int32_t *pb = pb0;
            for (int p = 0; p < k4; p++) {
                uint32_t a = a_u8_quads[p], b = (uint32_t)pb[c];
                for (int q = 0; q < 4; q++) {
                    acc += (int32_t)(uint8_t)(a >> (8 * q)) * (int32_t)(int8_t)(b >> (8 * q));
                }
                pb += 32;
            }
            Y[j + c] = (float)acc * (a_scale * B_pack->col_scale[j + c]);
        }
    }
#endif
}

void ood_gemv_i8_geglu_slice_pc(
    int K, int j_begin, int j_end,
    const uint32_t *a_u8_quads, float a_scale,
    const ood_gemm_i8_bpack_t *B_gate,
    const ood_gemm_i8_bpack_t *B_up,
    float *Y_ff
) {
    (void)K;
    if (j_begin >= j_end) return;
    int k4 = B_gate->K_pad / 4; (void)k4;
    int N = B_gate->N;
    if (j_end > N) j_end = N;

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    __m512 va_s = _mm512_set1_ps(a_scale);
    float g_buf[32], u_buf[32];
    for (int j = j_begin; j < j_end; j += 32) {
        int nr = (j_end - j < 32) ? (j_end - j) : 32;
        const int32_t *pg = B_gate->data + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        const int32_t *pu = B_up->data   + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        __m512i g0 = _mm512_setzero_si512(), g1 = _mm512_setzero_si512();
        __m512i u0 = _mm512_setzero_si512(), u1 = _mm512_setzero_si512();
        __m512i dg0 = _mm512_setzero_si512(), dg1 = _mm512_setzero_si512();
        __m512i du0 = _mm512_setzero_si512(), du1 = _mm512_setzero_si512();
        int p = 0;
        for (; p + 2 <= k4; p += 2) {
            _mm_prefetch((const char *)(pg + 128), _MM_HINT_T0);
            _mm_prefetch((const char *)(pu + 128), _MM_HINT_T0);
            __m512i a0 = _mm512_set1_epi32((int32_t)a_u8_quads[p]);
            g0 = _mm512_dpbusd_epi32(g0, a0, _mm512_loadu_si512((const void *)pg));
            g1 = _mm512_dpbusd_epi32(g1, a0, _mm512_loadu_si512((const void *)(pg + 16)));
            u0 = _mm512_dpbusd_epi32(u0, a0, _mm512_loadu_si512((const void *)pu));
            u1 = _mm512_dpbusd_epi32(u1, a0, _mm512_loadu_si512((const void *)(pu + 16)));

            __m512i a1 = _mm512_set1_epi32((int32_t)a_u8_quads[p + 1]);
            dg0 = _mm512_dpbusd_epi32(dg0, a1, _mm512_loadu_si512((const void *)(pg + 32)));
            dg1 = _mm512_dpbusd_epi32(dg1, a1, _mm512_loadu_si512((const void *)(pg + 48)));
            du0 = _mm512_dpbusd_epi32(du0, a1, _mm512_loadu_si512((const void *)(pu + 32)));
            du1 = _mm512_dpbusd_epi32(du1, a1, _mm512_loadu_si512((const void *)(pu + 48)));
            pg += 64; pu += 64;
        }
        for (; p < k4; p++) {
            __m512i a0 = _mm512_set1_epi32((int32_t)a_u8_quads[p]);
            g0 = _mm512_dpbusd_epi32(g0, a0, _mm512_loadu_si512((const void *)pg));
            g1 = _mm512_dpbusd_epi32(g1, a0, _mm512_loadu_si512((const void *)(pg + 16)));
            u0 = _mm512_dpbusd_epi32(u0, a0, _mm512_loadu_si512((const void *)pu));
            u1 = _mm512_dpbusd_epi32(u1, a0, _mm512_loadu_si512((const void *)(pu + 16)));
            pg += 32; pu += 32;
        }
        g0 = _mm512_sub_epi32(_mm512_add_epi32(g0, dg0), _mm512_loadu_si512((const void *)(B_gate->colsum + j)));
        g1 = _mm512_sub_epi32(_mm512_add_epi32(g1, dg1), _mm512_loadu_si512((const void *)(B_gate->colsum + j + 16)));
        u0 = _mm512_sub_epi32(_mm512_add_epi32(u0, du0), _mm512_loadu_si512((const void *)(B_up->colsum + j)));
        u1 = _mm512_sub_epi32(_mm512_add_epi32(u1, du1), _mm512_loadu_si512((const void *)(B_up->colsum + j + 16)));

        _mm512_storeu_ps(g_buf,      _mm512_mul_ps(_mm512_cvtepi32_ps(g0), _mm512_mul_ps(va_s, _mm512_loadu_ps(B_gate->col_scale + j))));
        _mm512_storeu_ps(g_buf + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(g1), _mm512_mul_ps(va_s, _mm512_loadu_ps(B_gate->col_scale + j + 16))));
        _mm512_storeu_ps(u_buf,      _mm512_mul_ps(_mm512_cvtepi32_ps(u0), _mm512_mul_ps(va_s, _mm512_loadu_ps(B_up->col_scale + j))));
        _mm512_storeu_ps(u_buf + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(u1), _mm512_mul_ps(va_s, _mm512_loadu_ps(B_up->col_scale + j + 16))));

        for (int c = 0; c < nr; c++) {
            Y_ff[j + c] = ood_gelu_tanh_f32(g_buf[c]) * u_buf[c];
        }
    }
#else
    float g_tmp[32], u_tmp[32];
    for (int j = j_begin; j < j_end; j += 32) {
        int nr = (j_end - j < 32) ? (j_end - j) : 32;
        ood_gemv_i8_slice_pc(K, j, j + nr, a_u8_quads, a_scale, B_gate, g_tmp - j);
        ood_gemv_i8_slice_pc(K, j, j + nr, a_u8_quads, a_scale, B_up,   u_tmp - j);
        for (int c = 0; c < nr; c++) Y_ff[j + c] = ood_gelu_tanh_f32(g_tmp[c]) * u_tmp[c];
    }
#endif
}

/* =========================================================================
 * v0.7.7: Persistent Big-CPU Prefill (Parallel Fused Quant+Pack + Sliced VNNI + GeGLU)
 * ========================================================================= */
void ood_quantize_pack_A_u8_strips(
    const float *A, int M, int K, int lda,
    int strip_begin, int strip_end,
    int32_t *A_u8_packed, float *row_scales
) {
    int K_pad = (K + 3) & ~3;
    int k4 = K_pad / 4;
    for (int s = strip_begin; s < strip_end; s++) {
        int r0 = s * OOD_I8_MR;
        int mr = (M - r0 < OOD_I8_MR) ? (M - r0) : OOD_I8_MR;
        if (mr <= 0) continue;
        int32_t *dst = A_u8_packed + (size_t)s * (size_t)k4 * OOD_I8_MR;
        uint8_t row_buf[8][16384]; /* max K=16384; fallback if larger */
        int use_stack = (K_pad <= 16384);
        uint8_t *heap_buf = NULL;
        if (!use_stack) heap_buf = (uint8_t *)malloc((size_t)OOD_I8_MR * (size_t)K_pad);

        for (int r = 0; r < mr; r++) {
            const float *src = A + (size_t)(r0 + r) * lda;
            uint8_t *rb = use_stack ? row_buf[r] : (heap_buf + (size_t)r * K_pad);
            float amax = 0.0f;
            int k = 0;
#if defined(__AVX512F__)
            __m512 vmax = _mm512_setzero_ps();
            __m512i smask = _mm512_set1_epi32(0x7fffffff);
            for (; k + 16 <= K; k += 16) {
                __m512 v = _mm512_loadu_ps(src + k);
                __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), smask));
                vmax = _mm512_max_ps(vmax, av);
            }
            amax = _mm512_reduce_max_ps(vmax);
#endif
            for (; k < K; k++) {
                float v = src[k] < 0.0f ? -src[k] : src[k];
                if (v > amax) amax = v;
            }
            if (amax < 1e-12f) {
                row_scales[r0 + r] = 0.0f;
                memset(rb, 0x80, (size_t)K_pad);
            } else {
                row_scales[r0 + r] = amax / 127.0f;
                float inv = 127.0f / amax;
                k = 0;
#if defined(__AVX512F__)
                __m512 vinv = _mm512_set1_ps(inv);
                __m512 vmin = _mm512_set1_ps(-127.0f);
                __m512 vmax_c = _mm512_set1_ps(127.0f);
                __m128i vxor = _mm_set1_epi8((char)0x80);
                for (; k + 16 <= K; k += 16) {
                    __m512 v = _mm512_mul_ps(_mm512_loadu_ps(src + k), vinv);
                    v = _mm512_min_ps(_mm512_max_ps(v, vmin), vmax_c);
                    __m128i vb = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(v));
                    vb = _mm_xor_si128(vb, vxor);
                    _mm_storeu_si128((__m128i *)(rb + k), vb);
                }
#endif
                for (; k < K; k++) {
                    rb[k] = (uint8_t)((int8_t)ood_round_clamp_i8((double)(src[k] * inv)) ^ 0x80u);
                }
                for (; k < K_pad; k++) rb[k] = 0x80u;
            }
        }
        for (int p = 0; p < k4; p++) {
            int k0 = 4 * p;
            for (int r = 0; r < mr; r++) {
                const uint8_t *rb = use_stack ? row_buf[r] : (heap_buf + (size_t)r * K_pad);
                uint32_t q;
                memcpy(&q, rb + k0, 4);
                dst[r] = (int32_t)q;
            }
            for (int r = mr; r < OOD_I8_MR; r++) dst[r] = (int32_t)0x80808080u;
            dst += OOD_I8_MR;
        }
        free(heap_buf);
    }
}

void ood_gemm_i8_packed_slice_pc(
    int M, int K, int j_begin, int j_end,
    const int32_t *A_u8_packed, const float *row_scales,
    const ood_gemm_i8_bpack_t *B_pack,
    float *C_f32, int ldc
) {
    (void)K;
    if (M <= 0 || j_begin >= j_end) return;
    int k4 = B_pack->K_pad / 4;
    int N = B_pack->N;
    if (j_end > N) j_end = N;
    int n_mr = (M + OOD_I8_MR - 1) / OOD_I8_MR;

    for (int j = j_begin; j < j_end; j += OOD_I8_NR) {
        int nr = (j_end - j < OOD_I8_NR) ? (j_end - j) : OOD_I8_NR;
        const int32_t *pb = B_pack->data + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        const int32_t *cs = B_pack->colsum + j;
        const float   *cs_f = B_pack->col_scale + j;
        for (int s = 0; s < n_mr; s++) {
            int r0 = s * OOD_I8_MR;
            int mr = (M - r0 < OOD_I8_MR) ? (M - r0) : OOD_I8_MR;
            const int32_t *pa = A_u8_packed + (size_t)s * (size_t)k4 * OOD_I8_MR;
            float *cptr = C_f32 + (size_t)r0 * ldc + j;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
            uk_vnni_i8_f32_8x32(k4, pa, pb, cs, 1.0f, 0.0f, row_scales + r0, cs_f, cptr, ldc, mr, nr);
#else
            for (int r = 0; r < mr; r++) {
                for (int c = 0; c < nr; c++) {
                    int32_t acc = -cs[c];
                    const int32_t *pah = pa, *pbh = pb;
                    for (int p = 0; p < k4; p++) {
                        uint32_t a = (uint32_t)pah[r], b = (uint32_t)pbh[c];
                        for (int q = 0; q < 4; q++) {
                            acc += (int32_t)(uint8_t)(a >> (8 * q)) * (int32_t)(int8_t)(b >> (8 * q));
                        }
                        pah += OOD_I8_MR; pbh += OOD_I8_NR;
                    }
                    cptr[(size_t)r * ldc + c] = (float)acc * (row_scales[r0 + r] * cs_f[c]);
                }
            }
#endif
        }
    }
}

void ood_gemm_i8_geglu_packed_slice_pc(
    int M, int K, int j_begin, int j_end,
    const int32_t *A_u8_packed, const float *row_scales,
    const ood_gemm_i8_bpack_t *B_gate,
    const ood_gemm_i8_bpack_t *B_up,
    float *Y_ff, int ldy
) {
    (void)K;
    if (M <= 0 || j_begin >= j_end) return;
    int k4 = B_gate->K_pad / 4; (void)k4;
    int N = B_gate->N;
    if (j_end > N) j_end = N;
    int n_mr = (M + OOD_I8_MR - 1) / OOD_I8_MR;

    float g_tile[OOD_I8_MR * OOD_I8_NR];
    float u_tile[OOD_I8_MR * OOD_I8_NR];

    for (int j = j_begin; j < j_end; j += OOD_I8_NR) {
        int nr = (j_end - j < OOD_I8_NR) ? (j_end - j) : OOD_I8_NR;
        size_t b_off = (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        const int32_t *pg = B_gate->data + b_off;
        const int32_t *pu = B_up->data   + b_off;
        const int32_t *cg = B_gate->colsum + j;
        const int32_t *cu = B_up->colsum   + j;
        const float   *sg = B_gate->col_scale + j;
        const float   *su = B_up->col_scale   + j;

        for (int s = 0; s < n_mr; s++) {
            int r0 = s * OOD_I8_MR;
            int mr = (M - r0 < OOD_I8_MR) ? (M - r0) : OOD_I8_MR;
            const int32_t *pa = A_u8_packed + (size_t)s * (size_t)k4 * OOD_I8_MR;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
            uk_vnni_i8_f32_8x32(k4, pa, pg, cg, 1.0f, 0.0f, row_scales + r0, sg, g_tile, OOD_I8_NR, mr, nr);
            uk_vnni_i8_f32_8x32(k4, pa, pu, cu, 1.0f, 0.0f, row_scales + r0, su, u_tile, OOD_I8_NR, mr, nr);
#else
            for (int r = 0; r < mr; r++) {
                for (int c = 0; c < nr; c++) {
                    int32_t ag = -cg[c], au = -cu[c];
                    const int32_t *pah = pa, *pgh = pg, *puh = pu;
                    for (int p = 0; p < k4; p++) {
                        uint32_t a = (uint32_t)pah[r], bg = (uint32_t)pgh[c], bu = (uint32_t)puh[c];
                        for (int q = 0; q < 4; q++) {
                            int32_t ua = (int32_t)(uint8_t)(a >> (8 * q));
                            ag += ua * (int32_t)(int8_t)(bg >> (8 * q));
                            au += ua * (int32_t)(int8_t)(bu >> (8 * q));
                        }
                        pah += OOD_I8_MR; pgh += OOD_I8_NR; puh += OOD_I8_NR;
                    }
                    g_tile[r * OOD_I8_NR + c] = (float)ag * (row_scales[r0 + r] * sg[c]);
                    u_tile[r * OOD_I8_NR + c] = (float)au * (row_scales[r0 + r] * su[c]);
                }
            }
#endif
            for (int r = 0; r < mr; r++) {
                float *dst = Y_ff + (size_t)(r0 + r) * ldy + j;
                const float *gr = g_tile + r * OOD_I8_NR;
                const float *ur = u_tile + r * OOD_I8_NR;
                for (int c = 0; c < nr; c++) {
                    dst[c] = ood_gelu_tanh_f32(gr[c]) * ur[c];
                }
            }
        }
    }
}

/* =========================================================================
 * v0.8.0: Group-Wise Q4_0 (32-group, 0.625 B/weight) AVX-512 VNNI Kernels
 * ========================================================================= */

static inline uint16_t ood_f32_to_f16_scalar(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (uint32_t)(1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13);
    return (uint16_t)h;
}

static inline float ood_fp16_to_f32_scalar(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            x = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

int ood_gemm_q4_pack_b_f32(
    int K, int N,
    const float *B, int ldb,
    ood_gemm_trans_t tb,
    ood_gemm_q4_bpack_t *out
) {
    if (!B || !out || K <= 0 || N <= 0) return -1;
    int K_groups = (K + 31) / 32;
    int N_panels = (N + 15) / 16;
    size_t total_blocks = (size_t)N_panels * (size_t)K_groups;
    size_t alloc_bytes  = ((total_blocks * sizeof(ood_q4_block16_t)) + 63u) & ~(size_t)63u;
    ood_q4_block16_t *blocks = (ood_q4_block16_t *)aligned_alloc(64, alloc_bytes);
    if (!blocks) return -1;
    memset(blocks, 0, alloc_bytes);

    for (int np = 0; np < N_panels; np++) {
        int n_base = np * 16;
        for (int kg = 0; kg < K_groups; kg++) {
            int k_base = kg * 32;
            ood_q4_block16_t *blk = &blocks[(size_t)np * (size_t)K_groups + (size_t)kg];
            for (int col = 0; col < 16; col++) {
                int j = n_base + col;
                if (j >= N) {
                    /* Pad column with zero weights (u4 = 8 => q4 = 0) */
                    blk->scales_f16[col] = 0u;
                    blk->col_sums[col]   = 0;
                    for (int g = 0; g < 4; g++) {
                        for (int r = 0; r < 4; r++) {
                            blk->nibbles[g][col * 4 + r] = 0x88u;
                        }
                    }
                    continue;
                }

                float vals[32];
                float amax = 0.0f;
                for (int r = 0; r < 32; r++) {
                    int k = k_base + r;
                    float v = 0.0f;
                    if (k < K) {
                        v = (tb == OOD_GEMM_NO_TRANS) ? B[(size_t)k * (size_t)ldb + (size_t)j]
                                                      : B[(size_t)j * (size_t)ldb + (size_t)k];
                    }
                    vals[r] = v;
                    float av = (v < 0.0f) ? -v : v;
                    if (av > amax) amax = av;
                }

                float scale = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
                float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                uint16_t s16 = ood_f32_to_f16_scalar(scale);
                blk->scales_f16[col] = s16;

                int8_t q[32];
                int32_t csum = 0;
                for (int r = 0; r < 32; r++) {
                    float qf = vals[r] * inv_s;
                    int qi = (int)(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
                    if (qi > 7) qi = 7;
                    if (qi < -8) qi = -8;
                    q[r] = (int8_t)qi;
                    csum += qi;
                }
                blk->col_sums[col] = (int16_t)csum;

                for (int g = 0; g < 4; g++) {
                    for (int r = 0; r < 4; r++) {
                        uint8_t lo = (uint8_t)(q[g * 4 + r] + 8);
                        uint8_t hi = (uint8_t)(q[16 + g * 4 + r] + 8);
                        blk->nibbles[g][col * 4 + r] = (uint8_t)((hi << 4) | (lo & 0x0Fu));
                    }
                }
            }
        }
    }

    out->blocks   = blocks;
    out->K        = K;
    out->N        = N;
    out->K_groups = K_groups;
    out->N_panels = N_panels;
    return 0;
}

void ood_gemm_q4_free_b(ood_gemm_q4_bpack_t *bp) {
    if (!bp) return;
    free(bp->blocks);
    memset(bp, 0, sizeof(*bp));
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512F__)
static inline __m512 ood_q4_panel16_dot_vnni(
    const uint32_t *a32, int K_groups,
    const ood_q4_block16_t *blk
) {
    const __m512i v_mask0f = _mm512_set1_epi8(0x0F);
    const __m512i v_eight  = _mm512_set1_epi8(8);
    __m512 acc_f = _mm512_setzero_ps();

    for (int kg = 0; kg < K_groups; kg++) {
        if (kg + 2 < K_groups) {
            _mm_prefetch((const char *)&blk[kg + 2], _MM_HINT_T0);
            _mm_prefetch((const char *)&blk[kg + 2] + 128, _MM_HINT_T0);
            _mm_prefetch((const char *)&blk[kg + 2] + 256, _MM_HINT_T0);
        }
        const ood_q4_block16_t *b = &blk[kg];
        const uint32_t *ag = a32 + (size_t)kg * 8u;

        __m512i g_acc = _mm512_setzero_si512();

        __m512i p0 = _mm512_load_si512((const void *)b->nibbles[0]);
        __m512i p1 = _mm512_load_si512((const void *)b->nibbles[1]);
        __m512i p2 = _mm512_load_si512((const void *)b->nibbles[2]);
        __m512i p3 = _mm512_load_si512((const void *)b->nibbles[3]);

        __m512i w0_lo = _mm512_sub_epi8(_mm512_and_si512(p0, v_mask0f), v_eight);
        __m512i w0_hi = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(p0, 4), v_mask0f), v_eight);
        g_acc = _mm512_dpbusd_epi32(g_acc, _mm512_set1_epi32((int)ag[0]), w0_lo);
        g_acc = _mm512_dpbusd_epi32(g_acc, _mm512_set1_epi32((int)ag[4]), w0_hi);

        __m512i w1_lo = _mm512_sub_epi8(_mm512_and_si512(p1, v_mask0f), v_eight);
        __m512i w1_hi = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(p1, 4), v_mask0f), v_eight);
        g_acc = _mm512_dpbusd_epi32(g_acc, _mm512_set1_epi32((int)ag[1]), w1_lo);
        g_acc = _mm512_dpbusd_epi32(g_acc, _mm512_set1_epi32((int)ag[5]), w1_hi);

        __m512i w2_lo = _mm512_sub_epi8(_mm512_and_si512(p2, v_mask0f), v_eight);
        __m512i w2_hi = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(p2, 4), v_mask0f), v_eight);
        g_acc = _mm512_dpbusd_epi32(g_acc, _mm512_set1_epi32((int)ag[2]), w2_lo);
        g_acc = _mm512_dpbusd_epi32(g_acc, _mm512_set1_epi32((int)ag[6]), w2_hi);

        __m512i w3_lo = _mm512_sub_epi8(_mm512_and_si512(p3, v_mask0f), v_eight);
        __m512i w3_hi = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(p3, 4), v_mask0f), v_eight);
        g_acc = _mm512_dpbusd_epi32(g_acc, _mm512_set1_epi32((int)ag[3]), w3_lo);
        g_acc = _mm512_dpbusd_epi32(g_acc, _mm512_set1_epi32((int)ag[7]), w3_hi);

        /* Subtract 128 * col_sums[0..15] to undo u8 XOR-0x80 offset */
        __m256i cs16 = _mm256_loadu_si256((const __m256i *)b->col_sums);
        __m512i cs32 = _mm512_slli_epi32(_mm512_cvtepi16_epi32(cs16), 7);
        g_acc = _mm512_sub_epi32(g_acc, cs32);

        __m256i s16 = _mm256_loadu_si256((const __m256i *)b->scales_f16);
        __m512  sf  = _mm512_cvtph_ps(s16);
        acc_f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(g_acc), sf, acc_f);
    }
    return acc_f;
}

static inline void ood_q4_dual_panel32_dot_vnni(
    const uint32_t *a32, int K_groups,
    const ood_q4_block16_t *blk0,
    const ood_q4_block16_t *blk1,
    __m512 *out0, __m512 *out1
) {
    const __m512i v_mask0f = _mm512_set1_epi8(0x0F);
    const __m512i v_eight  = _mm512_set1_epi8(8);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    for (int kg = 0; kg < K_groups; kg++) {
        if (kg + 2 < K_groups) {
            _mm_prefetch((const char *)&blk0[kg + 2], _MM_HINT_T0);
            _mm_prefetch((const char *)&blk0[kg + 2] + 192, _MM_HINT_T0);
            _mm_prefetch((const char *)&blk1[kg + 2], _MM_HINT_T0);
            _mm_prefetch((const char *)&blk1[kg + 2] + 192, _MM_HINT_T0);
        }
        const ood_q4_block16_t *b0 = &blk0[kg];
        const ood_q4_block16_t *b1 = &blk1[kg];
        const uint32_t *ag = a32 + (size_t)kg * 8u;

        __m512i g0 = _mm512_setzero_si512();
        __m512i g1 = _mm512_setzero_si512();

        for (int g = 0; g < 4; g++) {
            __m512i a_lo = _mm512_set1_epi32((int)ag[g]);
            __m512i a_hi = _mm512_set1_epi32((int)ag[g + 4]);

            __m512i p0 = _mm512_load_si512((const void *)b0->nibbles[g]);
            __m512i p1 = _mm512_load_si512((const void *)b1->nibbles[g]);

            g0 = _mm512_dpbusd_epi32(g0, a_lo, _mm512_sub_epi8(_mm512_and_si512(p0, v_mask0f), v_eight));
            g1 = _mm512_dpbusd_epi32(g1, a_lo, _mm512_sub_epi8(_mm512_and_si512(p1, v_mask0f), v_eight));
            g0 = _mm512_dpbusd_epi32(g0, a_hi, _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(p0, 4), v_mask0f), v_eight));
            g1 = _mm512_dpbusd_epi32(g1, a_hi, _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(p1, 4), v_mask0f), v_eight));
        }

        __m512i cs0 = _mm512_slli_epi32(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)b0->col_sums)), 7);
        __m512i cs1 = _mm512_slli_epi32(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)b1->col_sums)), 7);
        g0 = _mm512_sub_epi32(g0, cs0);
        g1 = _mm512_sub_epi32(g1, cs1);

        __m512 s0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)b0->scales_f16));
        __m512 s1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)b1->scales_f16));
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(g0), s0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(g1), s1, acc1);
    }
    *out0 = acc0;
    *out1 = acc1;
}
#endif

static inline float ood_q4_gelu_tanh_f32(float x) {
    float x3 = x * x * x;
    float t  = tanhf(0.7978845608f * (x + 0.044715f * x3));
    return 0.5f * x * (1.0f + t);
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
static inline void ood_q4_panel16_dot_neon_i8mm(
    const uint32_t *a32, int K_groups,
    const ood_q4_block16_t *blk,
    float sa, int rem, float *out_f32
) {
    float32x4_t f0 = vdupq_n_f32(0.0f);
    float32x4_t f1 = vdupq_n_f32(0.0f);
    float32x4_t f2 = vdupq_n_f32(0.0f);
    float32x4_t f3 = vdupq_n_f32(0.0f);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const int8x16_t  v8      = vdupq_n_s8(8);

    for (int kg = 0; kg < K_groups; kg++) {
        const uint32_t *ag = a32 + (size_t)kg * 8u;
        int32x4_t d0 = vdupq_n_s32(0);
        int32x4_t d1 = vdupq_n_s32(0);
        int32x4_t d2 = vdupq_n_s32(0);
        int32x4_t d3 = vdupq_n_s32(0);

        for (int g = 0; g < 4; g++) {
            uint8x16_t a_lo = vreinterpretq_u8_u32(vdupq_n_u32(ag[g]));
            uint8x16_t a_hi = vreinterpretq_u8_u32(vdupq_n_u32(ag[4 + g]));
            const uint8_t *nb = blk[kg].nibbles[g];

            uint8x16_t p0 = vld1q_u8(nb + 0);
            uint8x16_t p1 = vld1q_u8(nb + 16);
            uint8x16_t p2 = vld1q_u8(nb + 32);
            uint8x16_t p3 = vld1q_u8(nb + 48);

            d0 = vusdotq_s32(d0, a_lo, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask_0f)), v8));
            d0 = vusdotq_s32(d0, a_hi, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), v8));
            d1 = vusdotq_s32(d1, a_lo, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask_0f)), v8));
            d1 = vusdotq_s32(d1, a_hi, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), v8));
            d2 = vusdotq_s32(d2, a_lo, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p2, mask_0f)), v8));
            d2 = vusdotq_s32(d2, a_hi, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), v8));
            d3 = vusdotq_s32(d3, a_lo, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p3, mask_0f)), v8));
            d3 = vusdotq_s32(d3, a_hi, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), v8));
        }

        int16x8_t cs01 = vld1q_s16(&blk[kg].col_sums[0]);
        int16x8_t cs23 = vld1q_s16(&blk[kg].col_sums[8]);
        d0 = vsubq_s32(d0, vshlq_n_s32(vmovl_s16(vget_low_s16(cs01)), 7));
        d1 = vsubq_s32(d1, vshlq_n_s32(vmovl_s16(vget_high_s16(cs01)), 7));
        d2 = vsubq_s32(d2, vshlq_n_s32(vmovl_s16(vget_low_s16(cs23)), 7));
        d3 = vsubq_s32(d3, vshlq_n_s32(vmovl_s16(vget_high_s16(cs23)), 7));

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t sc0 = vcvt_f32_f16(vld1_f16((const __fp16 *)&blk[kg].scales_f16[0]));
        float32x4_t sc1 = vcvt_f32_f16(vld1_f16((const __fp16 *)&blk[kg].scales_f16[4]));
        float32x4_t sc2 = vcvt_f32_f16(vld1_f16((const __fp16 *)&blk[kg].scales_f16[8]));
        float32x4_t sc3 = vcvt_f32_f16(vld1_f16((const __fp16 *)&blk[kg].scales_f16[12]));
#else
        float sc_arr[16];
        for (int c = 0; c < 16; c++) sc_arr[c] = ood_fp16_to_f32_scalar(blk[kg].scales_f16[c]);
        float32x4_t sc0 = vld1q_f32(sc_arr + 0);
        float32x4_t sc1 = vld1q_f32(sc_arr + 4);
        float32x4_t sc2 = vld1q_f32(sc_arr + 8);
        float32x4_t sc3 = vld1q_f32(sc_arr + 12);
#endif
        f0 = vfmaq_f32(f0, vcvtq_f32_s32(d0), sc0);
        f1 = vfmaq_f32(f1, vcvtq_f32_s32(d1), sc1);
        f2 = vfmaq_f32(f2, vcvtq_f32_s32(d2), sc2);
        f3 = vfmaq_f32(f3, vcvtq_f32_s32(d3), sc3);
    }

    float32x4_t vsa = vdupq_n_f32(sa);
    f0 = vmulq_f32(f0, vsa);
    f1 = vmulq_f32(f1, vsa);
    f2 = vmulq_f32(f2, vsa);
    f3 = vmulq_f32(f3, vsa);
    if (rem >= 16) {
        vst1q_f32(out_f32 + 0,  f0);
        vst1q_f32(out_f32 + 4,  f1);
        vst1q_f32(out_f32 + 8,  f2);
        vst1q_f32(out_f32 + 12, f3);
    } else {
        float tmp[16];
        vst1q_f32(tmp + 0,  f0);
        vst1q_f32(tmp + 4,  f1);
        vst1q_f32(tmp + 8,  f2);
        vst1q_f32(tmp + 12, f3);
        for (int c = 0; c < rem; c++) out_f32[c] = tmp[c];
    }
}
#endif

void ood_gemv_q4_slice_pc(
    int K, int j_begin, int j_end,
    const uint8_t *a_u8, float sa,
    const ood_gemm_q4_bpack_t *B_pack,
    float *c_f32
) {
    if (!a_u8 || !B_pack || !c_f32 || j_begin >= j_end) return;
    (void)K;
    const int K_groups = B_pack->K_groups;
    const int N        = B_pack->N;
    if (j_end > N) j_end = N;

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512F__)
    const uint32_t *a32 = (const uint32_t *)a_u8;
    const __m512 vsa = _mm512_set1_ps(sa);
    int j = j_begin;
    for (; j + 32 <= j_end; j += 32) {
        int np0 = j >> 4;
        const ood_q4_block16_t *blk0 = &B_pack->blocks[(size_t)np0 * (size_t)K_groups];
        const ood_q4_block16_t *blk1 = &B_pack->blocks[(size_t)(np0 + 1) * (size_t)K_groups];
        __m512 v0, v1;
        ood_q4_dual_panel32_dot_vnni(a32, K_groups, blk0, blk1, &v0, &v1);
        _mm512_storeu_ps(c_f32 + j,      _mm512_mul_ps(v0, vsa));
        _mm512_storeu_ps(c_f32 + j + 16, _mm512_mul_ps(v1, vsa));
    }
    for (; j < j_end; j += 16) {
        int np = j >> 4;
        const ood_q4_block16_t *blk = &B_pack->blocks[(size_t)np * (size_t)K_groups];
        __m512 v = _mm512_mul_ps(ood_q4_panel16_dot_vnni(a32, K_groups, blk), vsa);
        int rem = j_end - j;
        if (rem >= 16) {
            _mm512_storeu_ps(c_f32 + j, v);
        } else {
            __mmask16 km = (__mmask16)((1u << (unsigned)rem) - 1u);
            _mm512_mask_storeu_ps(c_f32 + j, km, v);
        }
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    const uint32_t *a32 = (const uint32_t *)a_u8;
    for (int j = j_begin; j < j_end; j += 16) {
        int np = j >> 4;
        int rem = j_end - j;
        const ood_q4_block16_t *blk = &B_pack->blocks[(size_t)np * (size_t)K_groups];
        ood_q4_panel16_dot_neon_i8mm(a32, K_groups, blk, sa, rem, c_f32 + j);
    }
#elif defined(__aarch64__)
    const uint32_t *a32 = (const uint32_t *)a_u8;
    const uint8x16_t v_mask = vdupq_n_u8(0x0Fu);
    const int8x16_t  v_8    = vdupq_n_s8(8);
    const uint8x16_t v_80   = vdupq_n_u8(0x80u);
    for (int j = j_begin; j < j_end; j += 16) {
        int np = j >> 4;
        int rem = j_end - j;
        const ood_q4_block16_t *blk = &B_pack->blocks[(size_t)np * (size_t)K_groups];
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
        for (int kg = 0; kg < K_groups; kg++) {
            const ood_q4_block16_t *b = &blk[kg];
            const uint32_t *ag = a32 + (size_t)kg * 8u;
            int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
            int32x4_t d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
            for (int g = 0; g < 4; g++) {
                int8x16_t al = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(vdupq_n_u32(ag[g])),     v_80));
                int8x16_t ah = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(vdupq_n_u32(ag[g + 4])), v_80));
                const uint8_t *nb = b->nibbles[g];
                uint8x16_t n0 = vld1q_u8(nb +  0);
                uint8x16_t n1 = vld1q_u8(nb + 16);
                uint8x16_t n2 = vld1q_u8(nb + 32);
                uint8x16_t n3 = vld1q_u8(nb + 48);
                d0 = ood_arm64_sdot_s32(d0, al, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(n0, v_mask)), v_8));
                d0 = ood_arm64_sdot_s32(d0, ah, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(n0, 4)),    v_8));
                d1 = ood_arm64_sdot_s32(d1, al, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(n1, v_mask)), v_8));
                d1 = ood_arm64_sdot_s32(d1, ah, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(n1, 4)),    v_8));
                d2 = ood_arm64_sdot_s32(d2, al, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(n2, v_mask)), v_8));
                d2 = ood_arm64_sdot_s32(d2, ah, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(n2, 4)),    v_8));
                d3 = ood_arm64_sdot_s32(d3, al, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(n3, v_mask)), v_8));
                d3 = ood_arm64_sdot_s32(d3, ah, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(n3, 4)),    v_8));
            }
            float sc[16];
            for (int c = 0; c < 16; c++) sc[c] = ood_fp16_to_f32_scalar(b->scales_f16[c]);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(d0), vld1q_f32(sc +  0));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(d1), vld1q_f32(sc +  4));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(d2), vld1q_f32(sc +  8));
            acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(d3), vld1q_f32(sc + 12));
        }
        float out[16];
        vst1q_f32(out +  0, vmulq_n_f32(acc0, sa));
        vst1q_f32(out +  4, vmulq_n_f32(acc1, sa));
        vst1q_f32(out +  8, vmulq_n_f32(acc2, sa));
        vst1q_f32(out + 12, vmulq_n_f32(acc3, sa));
        int cnt = rem < 16 ? rem : 16;
        memcpy(c_f32 + j, out, (size_t)cnt * sizeof(float));
    }
#else
    for (int j = j_begin; j < j_end; j++) {
        int np  = j >> 4;
        int col = j & 15;
        const ood_q4_block16_t *blk = &B_pack->blocks[(size_t)np * (size_t)K_groups];
        float acc = 0.0f;
        for (int kg = 0; kg < K_groups; kg++) {
            int32_t dot = 0;
            const uint8_t *ag = a_u8 + (size_t)kg * 32u;
            for (int g = 0; g < 4; g++) {
                for (int r = 0; r < 4; r++) {
                    uint8_t byte = blk[kg].nibbles[g][col * 4 + r];
                    int32_t w_lo = (int32_t)(byte & 0x0Fu) - 8;
                    int32_t w_hi = (int32_t)(byte >> 4) - 8;
                    dot += (int32_t)ag[g * 4 + r] * w_lo + (int32_t)ag[16 + g * 4 + r] * w_hi;
                }
            }
            dot -= 128 * (int32_t)blk[kg].col_sums[col];
            acc += (float)dot * ood_fp16_to_f32_scalar(blk[kg].scales_f16[col]);
        }
        c_f32[j] = acc * sa;
    }
#endif
}

void ood_gemv_q4_geglu_slice_pc(
    int K, int j_begin, int j_end,
    const uint8_t *a_u8, float sa,
    const ood_gemm_q4_bpack_t *B_gate,
    const ood_gemm_q4_bpack_t *B_up,
    float *y_ff
) {
    if (!a_u8 || !B_gate || !B_up || !y_ff || j_begin >= j_end) return;
    (void)K;
    const int K_groups = B_gate->K_groups; (void)K_groups;
    const int N        = B_gate->N;
    if (j_end > N) j_end = N;

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512F__)
    const uint32_t *a32 = (const uint32_t *)a_u8;
    const __m512 vsa = _mm512_set1_ps(sa);
    for (int j = j_begin; j < j_end; j += 16) {
        int np = j >> 4;
        const ood_q4_block16_t *bg = &B_gate->blocks[(size_t)np * (size_t)K_groups];
        const ood_q4_block16_t *bu = &B_up->blocks[(size_t)np * (size_t)K_groups];
        __m512 vg, vu;
        ood_q4_dual_panel32_dot_vnni(a32, K_groups, bg, bu, &vg, &vu);
        vg = _mm512_mul_ps(vg, vsa);
        vu = _mm512_mul_ps(vu, vsa);
        _Alignas(64) float gf[16], uf[16];
        _mm512_store_ps(gf, vg);
        _mm512_store_ps(uf, vu);
        int rem = j_end - j;
        if (rem > 16) rem = 16;
        for (int r = 0; r < rem; r++) {
            y_ff[j + r] = ood_q4_gelu_tanh_f32(gf[r]) * uf[r];
        }
    }
#else
    (void)K;
    for (int j = j_begin; j < j_end; j += 16) {
        int lim = (j + 16 < j_end) ? (j + 16) : j_end;
        float gf[16], uf[16];
        ood_gemv_q4_slice_pc(K, j, lim, a_u8, sa, B_gate, gf - j);
        ood_gemv_q4_slice_pc(K, j, lim, a_u8, sa, B_up,   uf - j);
        for (int r = 0; r < lim - j; r++) {
            y_ff[j + r] = ood_q4_gelu_tanh_f32(gf[r]) * uf[r];
        }
    }
#endif
}

typedef struct {
    int                        M, N, K, lda, ldc;
    const float               *A;
    const ood_gemm_q4_bpack_t *B_pack;
    float                     *C;
} ood_q4_par_ctx_t;

static void ood_q4_par_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    const ood_q4_par_ctx_t *ctx = (const ood_q4_par_ctx_t *)vctx;
    int K_pad = ((ctx->K + 31) / 32) * 32;
    uint8_t *a_u8 = (uint8_t *)aligned_alloc(64, (size_t)K_pad);
    if (!a_u8) return;
    if (ctx->M == 1) {
        int j0 = (int)begin * 16;
        int j1 = (int)end * 16;
        if (j1 > ctx->N) j1 = ctx->N;
        float sa = 0.0f;
        memset(a_u8, 0x80, (size_t)K_pad);
        ood_quantize_vec_u8(ctx->A, ctx->K, (uint32_t *)a_u8, &sa);
        ood_gemv_q4_slice_pc(ctx->K, j0, j1, a_u8, sa, ctx->B_pack, ctx->C);
    } else {
        for (size_t m = begin; m < end; m++) {
            float sa = 0.0f;
            memset(a_u8, 0x80, (size_t)K_pad);
            ood_quantize_vec_u8(ctx->A + m * (size_t)ctx->lda, ctx->K, (uint32_t *)a_u8, &sa);
            ood_gemv_q4_slice_pc(ctx->K, 0, ctx->N, a_u8, sa, ctx->B_pack, ctx->C + m * (size_t)ctx->ldc);
        }
    }
    free(a_u8);
}

void ood_gemm_q4_prepacked(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const float *A, int lda,
    const ood_gemm_q4_bpack_t *B_pack,
    float *C, int ldc
) {
    if (!A || !B_pack || !C || M <= 0 || N <= 0 || K <= 0) return;
    ood_q4_par_ctx_t ctx = { .M = M, .N = N, .K = K, .lda = lda, .ldc = ldc,
                             .A = A, .B_pack = B_pack, .C = C };
    ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STATIC, .grain_size = 1, .expected_skew = 0 };
    if (M == 1) {
        size_t panels = (size_t)B_pack->N_panels;
        ood_cpu_parallel_for(pool, panels, &dopts, ood_q4_par_worker, &ctx);
    } else {
        ood_cpu_parallel_for(pool, (size_t)M, &dopts, ood_q4_par_worker, &ctx);
    }
}

/* =========================================================================
 * v0.9.0 1-Bit Boolean GEMM: C[M, N_words] = A[M, K_words] (bool) B[K, N_words]
 * AVX-512 VPTERNLOGQ (0xFE = a|b|c) fuses 2 rows of B per instruction,
 * 4-row unrolled with tzcnt zero-bit skipping + Big-CPU multi-threaded rows.
 * ========================================================================= */
typedef struct {
    int             M;
    int             N_words;
    int             K;
    int             K_words;
    const uint64_t *A_bits;
    int             lda_words;
    const uint64_t *B_bits;
    int             ldb_words;
    uint64_t       *C_bits;
    int             ldc_words;
} ood_bool_gemm_ctx_t;

static inline void ood_bool_or_rows_1(uint64_t *dst, const uint64_t *b0, int n_words) {
    int w = 0;
#if defined(__AVX512F__)
    for (; w + 8 <= n_words; w += 8) {
        __m512i vc = _mm512_loadu_si512((const void *)(dst + w));
        __m512i v0 = _mm512_loadu_si512((const void *)(b0 + w));
        _mm512_storeu_si512((void *)(dst + w), _mm512_or_si512(vc, v0));
    }
#elif defined(__AVX2__)
    for (; w + 4 <= n_words; w += 4) {
        __m256i vc = _mm256_loadu_si256((const __m256i *)(dst + w));
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(b0 + w));
        _mm256_storeu_si256((__m256i *)(dst + w), _mm256_or_si256(vc, v0));
    }
#elif defined(__ARM_NEON)
    for (; w + 2 <= n_words; w += 2) {
        uint64x2_t vc = vld1q_u64(dst + w);
        uint64x2_t v0 = vld1q_u64(b0 + w);
        vst1q_u64(dst + w, vorrq_u64(vc, v0));
    }
#endif
    for (; w < n_words; w++) dst[w] |= b0[w];
}

static inline void ood_bool_or_rows_4(uint64_t *dst,
                                      const uint64_t *b0, const uint64_t *b1,
                                      const uint64_t *b2, const uint64_t *b3,
                                      int n_words) {
    int w = 0;
#if defined(__AVX512F__)
    for (; w + 8 <= n_words; w += 8) {
        __m512i vc = _mm512_loadu_si512((const void *)(dst + w));
        __m512i v0 = _mm512_loadu_si512((const void *)(b0 + w));
        __m512i v1 = _mm512_loadu_si512((const void *)(b1 + w));
        __m512i v2 = _mm512_loadu_si512((const void *)(b2 + w));
        __m512i v3 = _mm512_loadu_si512((const void *)(b3 + w));
        /* VPTERNLOGQ imm8=0xFE computes (a | b | c) in a single instruction */
        vc = _mm512_ternarylogic_epi64(vc, v0, v1, 0xFE);
        vc = _mm512_ternarylogic_epi64(vc, v2, v3, 0xFE);
        _mm512_storeu_si512((void *)(dst + w), vc);
    }
#elif defined(__AVX2__)
    for (; w + 4 <= n_words; w += 4) {
        __m256i vc = _mm256_loadu_si256((const __m256i *)(dst + w));
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(b0 + w));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(b1 + w));
        __m256i v2 = _mm256_loadu_si256((const __m256i *)(b2 + w));
        __m256i v3 = _mm256_loadu_si256((const __m256i *)(b3 + w));
        vc = _mm256_or_si256(vc, _mm256_or_si256(v0, v1));
        vc = _mm256_or_si256(vc, _mm256_or_si256(v2, v3));
        _mm256_storeu_si256((__m256i *)(dst + w), vc);
    }
#elif defined(__ARM_NEON)
    for (; w + 2 <= n_words; w += 2) {
        uint64x2_t vc = vld1q_u64(dst + w);
        uint64x2_t v0 = vld1q_u64(b0 + w);
        uint64x2_t v1 = vld1q_u64(b1 + w);
        uint64x2_t v2 = vld1q_u64(b2 + w);
        uint64x2_t v3 = vld1q_u64(b3 + w);
        vc = vorrq_u64(vc, vorrq_u64(v0, v1));
        vc = vorrq_u64(vc, vorrq_u64(v2, v3));
        vst1q_u64(dst + w, vc);
    }
#endif
    for (; w < n_words; w++) {
        dst[w] |= (b0[w] | b1[w] | b2[w] | b3[w]);
    }
}

static void ood_gemm_bool_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    const ood_bool_gemm_ctx_t *ctx = (const ood_bool_gemm_ctx_t *)vctx;
    const int n_words  = ctx->N_words;
    const int k_words  = ctx->K_words;
    const int K        = ctx->K;
    const int lda      = ctx->lda_words;
    const int ldb      = ctx->ldb_words;
    const int ldc      = ctx->ldc_words;
    const uint64_t *A  = ctx->A_bits;
    const uint64_t *B  = ctx->B_bits;
    uint64_t       *C  = ctx->C_bits;

    int k_buf[64];
    for (uint64_t row = begin; row < end; row++) {
        uint64_t *c_row = C + (size_t)row * (size_t)ldc;
        memset(c_row, 0, (size_t)n_words * sizeof(uint64_t));

        const uint64_t *a_row = A + (size_t)row * (size_t)lda;
        int n_k = 0;

        for (int kw = 0; kw < k_words; kw++) {
            uint64_t bits = a_row[kw];
            if (bits == 0ULL) continue;
            int base_k = kw << 6;
            if (base_k + 64 > K) {
                int rem = K - base_k;
                if (rem <= 0) break;
                if (rem < 64) bits &= ((1ULL << rem) - 1ULL);
            }
            while (bits) {
                int tz = __builtin_ctzll(bits);
                bits &= (bits - 1ULL);
                k_buf[n_k++] = base_k + tz;
                if (n_k == 64) {
                    for (int p = 0; p < 64; p += 4) {
                        ood_bool_or_rows_4(c_row,
                                           B + (size_t)k_buf[p]     * (size_t)ldb,
                                           B + (size_t)k_buf[p + 1] * (size_t)ldb,
                                           B + (size_t)k_buf[p + 2] * (size_t)ldb,
                                           B + (size_t)k_buf[p + 3] * (size_t)ldb,
                                           n_words);
                    }
                    n_k = 0;
                }
            }
        }
        int p = 0;
        for (; p + 4 <= n_k; p += 4) {
            ood_bool_or_rows_4(c_row,
                               B + (size_t)k_buf[p]     * (size_t)ldb,
                               B + (size_t)k_buf[p + 1] * (size_t)ldb,
                               B + (size_t)k_buf[p + 2] * (size_t)ldb,
                               B + (size_t)k_buf[p + 3] * (size_t)ldb,
                               n_words);
        }
        for (; p < n_k; p++) {
            ood_bool_or_rows_1(c_row, B + (size_t)k_buf[p] * (size_t)ldb, n_words);
        }
    }
}

void ood_gemm_bool(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const uint64_t *A_bits, int lda_words,
    const uint64_t *B_bits, int ldb_words,
    uint64_t *C_bits, int ldc_words
) {
    if (M <= 0 || N <= 0 || K <= 0 || !A_bits || !B_bits || !C_bits) return;
    int n_words = (N + 63) / 64;
    int k_words = (K + 63) / 64;
    ood_bool_gemm_ctx_t ctx = {
        .M = M, .N_words = n_words, .K = K, .K_words = k_words,
        .A_bits = A_bits, .lda_words = lda_words,
        .B_bits = B_bits, .ldb_words = ldb_words,
        .C_bits = C_bits, .ldc_words = ldc_words
    };
    if (pool && ood_cpu_num_threads(pool) > 1u && M >= 8) {
        ood_dispatch_opts_t opts = { .policy = OOD_POLICY_AUTO, .grain_size = 4, .expected_skew = 0 };
        ood_cpu_parallel_for(pool, (size_t)M, &opts, ood_gemm_bool_worker, &ctx);
    } else {
        ood_gemm_bool_worker(0, 0, (size_t)M, &ctx);
    }
}

/* =========================================================================
 * General-Purpose IEEE-754 FP16 (uint16_t) -> Dual-INT8 Quantizer & GEMM
 * ========================================================================= */
void ood_quantize_f16_dual_i8(
    const uint16_t *src_f16, size_t n,
    int8_t *hi, int8_t *lo,
    float *out_scale_hi, float *out_scale_lo
) {
    float amax = 0.0f;
    size_t i = 0;
#if defined(__AVX512F__)
    __m512 vmax = _mm512_setzero_ps();
    __m512i sign_mask = _mm512_set1_epi32(0x7fffffff);
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(src_f16 + i)));
        __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), sign_mask));
        vmax = _mm512_max_ps(vmax, av);
    }
    amax = _mm512_reduce_max_ps(vmax);
#endif
    for (; i < n; i++) {
        float v = ood_fp16_to_f32_scalar(src_f16[i]);
        if (v < 0.0f) v = -v;
        if (v > amax) amax = v;
    }
    if (amax < 1e-12f) {
        memset(hi, 0, n);
        if (lo) memset(lo, 0, n);
        *out_scale_hi = 1.0f;
        if (out_scale_lo) *out_scale_lo = 1.0f;
        return;
    }
    double s_hi_d = (double)amax / 127.0;
    double inv_hi_d = 127.0 / (double)amax;
    double s_lo_d = s_hi_d / 128.0;
    double inv_lo_d = 128.0 / s_hi_d;
    float s_hi = (float)s_hi_d;
    float inv_hi = (float)inv_hi_d;
    float inv_lo = (float)inv_lo_d;
    (void)inv_hi; (void)inv_lo;
    *out_scale_hi = s_hi;
    if (out_scale_lo) *out_scale_lo = (float)s_lo_d;

    i = 0;
    if (lo) {
#if defined(__AVX512F__)
        __m512 vinv_hi = _mm512_set1_ps(inv_hi);
        __m512 vs_hi   = _mm512_set1_ps(s_hi);
        __m512 vinv_lo = _mm512_set1_ps(inv_lo);
        __m512 vmin_c  = _mm512_set1_ps(-127.0f);
        __m512 vmax_c  = _mm512_set1_ps(127.0f);
        for (; i + 16 <= n; i += 16) {
            __m512 v   = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(src_f16 + i)));
            __m512 qhf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, vinv_hi), vmin_c), vmax_c);
            __m512i qhi = _mm512_cvtps_epi32(qhf);
            _mm_storeu_si128((__m128i *)(hi + i), _mm512_cvtepi32_epi8(qhi));
            __m512 rem = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(qhi), vs_hi, v);
            __m512 qlf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(rem, vinv_lo), vmin_c), vmax_c);
            __m512i qli = _mm512_cvtps_epi32(qlf);
            _mm_storeu_si128((__m128i *)(lo + i), _mm512_cvtepi32_epi8(qli));
        }
#endif
        for (; i < n; i++) {
            double v = (double)ood_fp16_to_f32_scalar(src_f16[i]);
            int qh = ood_round_clamp_i8(v * inv_hi_d);
            double rem = v - (double)qh * s_hi_d;
            int ql = ood_round_clamp_i8(rem * inv_lo_d);
            hi[i] = (int8_t)qh;
            lo[i] = (int8_t)ql;
        }
    } else {
#if defined(__AVX512F__)
        __m512 vinv_hi = _mm512_set1_ps(inv_hi);
        __m512 vmin_c  = _mm512_set1_ps(-127.0f);
        __m512 vmax_c  = _mm512_set1_ps(127.0f);
        for (; i + 16 <= n; i += 16) {
            __m512 v   = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(src_f16 + i)));
            __m512 qhf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, vinv_hi), vmin_c), vmax_c);
            __m512i qhi = _mm512_cvtps_epi32(qhf);
            _mm_storeu_si128((__m128i *)(hi + i), _mm512_cvtepi32_epi8(qhi));
        }
#endif
        for (; i < n; i++) {
            hi[i] = (int8_t)ood_round_clamp_i8((double)ood_fp16_to_f32_scalar(src_f16[i]) * inv_hi_d);
        }
    }
}

/* =========================================================================
 * Zero-Prepack Streaming FP32 -> Dual-INT8/INT8 Fused GEMM Pipeline
 * ("One Fused Line": slices FP32 directly into L1/L2-hot VNNI/i8mm quads)
 * ========================================================================= */
#define OOD_SI8_KC 256
#define OOD_SI8_MC 64
#define OOD_SI8_NC 256

typedef struct {
    int32_t *pa_hi;
    int32_t *pa_lo;
    int32_t *pb_hi;
    int32_t *pb_lo;
    int32_t *cs_hi;
    int32_t *cs_lo;
} ood_si8_tls_t;

static _Thread_local ood_si8_tls_t *t_si8_tls = NULL;
static pthread_key_t                g_si8_tls_key;
static pthread_once_t               g_si8_tls_once = PTHREAD_ONCE_INIT;

static void ood_si8_tls_dtor(void *ptr) {
    ood_si8_tls_t *t = (ood_si8_tls_t *)ptr;
    if (!t) return;
    free(t->pa_hi); free(t->pa_lo);
    free(t->pb_hi); free(t->pb_lo);
    free(t->cs_hi); free(t->cs_lo);
    free(t);
}

static void ood_si8_tls_key_init(void) {
    pthread_key_create(&g_si8_tls_key, ood_si8_tls_dtor);
}

static ood_si8_tls_t *ood_si8_get_tls(void) {
    if (__builtin_expect(t_si8_tls != NULL, 1)) return t_si8_tls;
    pthread_once(&g_si8_tls_once, ood_si8_tls_key_init);
    ood_si8_tls_t *t = (ood_si8_tls_t *)calloc(1, sizeof(ood_si8_tls_t));
    if (!t) return NULL;
    size_t k4max = OOD_SI8_KC / 4;
    if (posix_memalign((void **)&t->pa_hi, 64, (size_t)OOD_SI8_MC * k4max * sizeof(int32_t)) != 0 ||
        posix_memalign((void **)&t->pa_lo, 64, (size_t)OOD_SI8_MC * k4max * sizeof(int32_t)) != 0 ||
        posix_memalign((void **)&t->pb_hi, 64, (size_t)OOD_SI8_NC * k4max * sizeof(int32_t)) != 0 ||
        posix_memalign((void **)&t->pb_lo, 64, (size_t)OOD_SI8_NC * k4max * sizeof(int32_t)) != 0 ||
        posix_memalign((void **)&t->cs_hi, 64, (size_t)OOD_SI8_NC * sizeof(int32_t)) != 0 ||
        posix_memalign((void **)&t->cs_lo, 64, (size_t)OOD_SI8_NC * sizeof(int32_t)) != 0) {
        ood_si8_tls_dtor(t);
        return NULL;
    }
    pthread_setspecific(g_si8_tls_key, t);
    t_si8_tls = t;
    return t;
}

/* Fused FP32 -> VNNI-packed B panel [kc x nc] directly into (pb_hi, pb_lo, cs_hi, cs_lo).
 * Zero intermediate int8_t array, zero global B copy. */
static void ood_stream_pack_B_f32_i8(
    int kc, int nc, ood_gemm_trans_t transB,
    const float *B, int ldb, int dual,
    int32_t *pb_hi, int32_t *pb_lo,
    int32_t *cs_hi, int32_t *cs_lo,
    float *out_sb_hi, float *out_sb_lo
) {
    int k_pad = (kc + 3) & ~3;
    int k4 = k_pad / 4;
    int nc_pad = (nc + OOD_I8_NR - 1) & ~(OOD_I8_NR - 1);

    /* Pass 1: Panel absmax (AVX-512 vectorized) */
    float amax = 0.0f;
#if defined(__AVX512F__)
    __m512 vmax = _mm512_setzero_ps();
    __m512i smask = _mm512_set1_epi32(0x7fffffff);
    if (transB == OOD_GEMM_NO_TRANS) {
        for (int k = 0; k < kc; k++) {
            const float *row = B + (size_t)k * ldb;
            int j = 0;
            for (; j + 16 <= nc; j += 16) {
                __m512 v = _mm512_loadu_ps(row + j);
                vmax = _mm512_max_ps(vmax, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), smask)));
            }
            for (; j < nc; j++) {
                float a = row[j] < 0.0f ? -row[j] : row[j];
                if (a > amax) amax = a;
            }
        }
    } else {
        for (int j = 0; j < nc; j++) {
            const float *row = B + (size_t)j * ldb;
            int k = 0;
            for (; k + 16 <= kc; k += 16) {
                __m512 v = _mm512_loadu_ps(row + k);
                vmax = _mm512_max_ps(vmax, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), smask)));
            }
            for (; k < kc; k++) {
                float a = row[k] < 0.0f ? -row[k] : row[k];
                if (a > amax) amax = a;
            }
        }
    }
    float vmx = _mm512_reduce_max_ps(vmax);
    if (vmx > amax) amax = vmx;
#elif defined(__AVX2__)
    __m256 vmax = _mm256_setzero_ps();
    __m256 smask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    if (transB == OOD_GEMM_NO_TRANS) {
        for (int k = 0; k < kc; k++) {
            const float *row = B + (size_t)k * ldb;
            int j = 0;
            for (; j + 8 <= nc; j += 8) vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(row + j), smask));
            for (; j < nc; j++) { float a = row[j] < 0.0f ? -row[j] : row[j]; if (a > amax) amax = a; }
        }
    } else {
        for (int j = 0; j < nc; j++) {
            const float *row = B + (size_t)j * ldb;
            int k = 0;
            for (; k + 8 <= kc; k += 8) vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(row + k), smask));
            for (; k < kc; k++) { float a = row[k] < 0.0f ? -row[k] : row[k]; if (a > amax) amax = a; }
        }
    }
    __m128 vhi = _mm256_extractf128_ps(vmax, 1);
    __m128 vm4 = _mm_max_ps(_mm256_castps256_ps128(vmax), vhi);
    vm4 = _mm_max_ps(vm4, _mm_movehl_ps(vm4, vm4));
    vm4 = _mm_max_ss(vm4, _mm_shuffle_ps(vm4, vm4, 1));
    float vmx = _mm_cvtss_f32(vm4);
    if (vmx > amax) amax = vmx;
#elif defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    if (transB == OOD_GEMM_NO_TRANS) {
        for (int k = 0; k < kc; k++) {
            const float *row = B + (size_t)k * ldb;
            int j = 0;
            for (; j + 4 <= nc; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(row + j)));
            for (; j < nc; j++) { float a = row[j] < 0.0f ? -row[j] : row[j]; if (a > amax) amax = a; }
        }
    } else {
        for (int j = 0; j < nc; j++) {
            const float *row = B + (size_t)j * ldb;
            int k = 0;
            for (; k + 4 <= kc; k += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(row + k)));
            for (; k < kc; k++) { float a = row[k] < 0.0f ? -row[k] : row[k]; if (a > amax) amax = a; }
        }
    }
    float vmx = vmaxvq_f32(vmax);
    if (vmx > amax) amax = vmx;
#else
    if (transB == OOD_GEMM_NO_TRANS) {
        for (int k = 0; k < kc; k++) {
            const float *row = B + (size_t)k * ldb;
            for (int j = 0; j < nc; j++) {
                float a = row[j] < 0.0f ? -row[j] : row[j];
                if (a > amax) amax = a;
            }
        }
    } else {
        for (int j = 0; j < nc; j++) {
            const float *row = B + (size_t)j * ldb;
            for (int k = 0; k < kc; k++) {
                float a = row[k] < 0.0f ? -row[k] : row[k];
                if (a > amax) amax = a;
            }
        }
    }
#endif

    memset(cs_hi, 0, (size_t)nc_pad * sizeof(int32_t));
    if (dual) memset(cs_lo, 0, (size_t)nc_pad * sizeof(int32_t));
    if (amax < 1e-12f) {
        memset(pb_hi, 0, (size_t)nc_pad * (size_t)k4 * sizeof(int32_t));
        if (dual) memset(pb_lo, 0, (size_t)nc_pad * (size_t)k4 * sizeof(int32_t));
        *out_sb_hi = 0.0f;
        *out_sb_lo = 0.0f;
        return;
    }

    float s_hi   = amax / 127.0f;
    float inv_hi = 127.0f / amax;
    float s_lo   = s_hi / 128.0f;
    float inv_lo = 128.0f / s_hi;
    *out_sb_hi = s_hi;
    *out_sb_lo = s_lo;

    /* Pass 2: Register-fused quantize + 4-byte VNNI quad pack + colsum */
#if defined(__AVX512F__)
    if (transB == OOD_GEMM_NO_TRANS) {
        __m512 vinv_hi = _mm512_set1_ps(inv_hi);
        __m512 vs_hi   = _mm512_set1_ps(s_hi);
        __m512 vinv_lo = _mm512_set1_ps(inv_lo);
        __m512 vmin_c  = _mm512_set1_ps(-127.0f);
        __m512 vmax_c  = _mm512_set1_ps(127.0f);
        __m512i vmask8 = _mm512_set1_epi32(0xFF);
        for (int j = 0; j < nc_pad; j += OOD_I8_NR) {
            int nr = (nc - j < OOD_I8_NR) ? (nc - j) : OOD_I8_NR;
            int32_t *dh = pb_hi + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
            int32_t *dl = dual ? (pb_lo + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR) : NULL;
            __m512i ch0 = _mm512_setzero_si512(), ch1 = _mm512_setzero_si512();
            __m512i cl0 = _mm512_setzero_si512(), cl1 = _mm512_setzero_si512();
            __mmask16 m0 = (nr >= 16) ? 0xFFFFu : (uint16_t)((1u << nr) - 1u);
            __mmask16 m1 = (nr > 16)  ? (uint16_t)((1u << (nr - 16)) - 1u) : 0u;
            for (int p = 0; p < k4; p++) {
                int k0 = 4 * p;
                const float *r0 = (k0 + 0 < kc) ? (B + (size_t)(k0 + 0) * ldb + j) : NULL;
                const float *r1 = (k0 + 1 < kc) ? (B + (size_t)(k0 + 1) * ldb + j) : NULL;
                const float *r2 = (k0 + 2 < kc) ? (B + (size_t)(k0 + 2) * ldb + j) : NULL;
                const float *r3 = (k0 + 3 < kc) ? (B + (size_t)(k0 + 3) * ldb + j) : NULL;

                /* Half 0: cols 0..15 */
                __m512 f0 = r0 ? _mm512_maskz_loadu_ps(m0, r0) : _mm512_setzero_ps();
                __m512 f1 = r1 ? _mm512_maskz_loadu_ps(m0, r1) : _mm512_setzero_ps();
                __m512 f2 = r2 ? _mm512_maskz_loadu_ps(m0, r2) : _mm512_setzero_ps();
                __m512 f3 = r3 ? _mm512_maskz_loadu_ps(m0, r3) : _mm512_setzero_ps();
                __m512i q0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f0, vinv_hi), vmin_c), vmax_c));
                __m512i q1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f1, vinv_hi), vmin_c), vmax_c));
                __m512i q2 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f2, vinv_hi), vmin_c), vmax_c));
                __m512i q3 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f3, vinv_hi), vmin_c), vmax_c));
                ch0 = _mm512_add_epi32(ch0, _mm512_add_epi32(_mm512_add_epi32(q0, q1), _mm512_add_epi32(q2, q3)));
                __m512i qh = _mm512_or_si512(
                    _mm512_or_si512(_mm512_and_si512(q0, vmask8), _mm512_slli_epi32(_mm512_and_si512(q1, vmask8), 8)),
                    _mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(q2, vmask8), 16), _mm512_slli_epi32(_mm512_and_si512(q3, vmask8), 24)));
                _mm512_storeu_si512((void *)dh, qh);
                if (dual) {
                    __m512i l0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(q0), vs_hi, f0), vinv_lo), vmin_c), vmax_c));
                    __m512i l1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(q1), vs_hi, f1), vinv_lo), vmin_c), vmax_c));
                    __m512i l2 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(q2), vs_hi, f2), vinv_lo), vmin_c), vmax_c));
                    __m512i l3 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(q3), vs_hi, f3), vinv_lo), vmin_c), vmax_c));
                    cl0 = _mm512_add_epi32(cl0, _mm512_add_epi32(_mm512_add_epi32(l0, l1), _mm512_add_epi32(l2, l3)));
                    __m512i ql = _mm512_or_si512(
                        _mm512_or_si512(_mm512_and_si512(l0, vmask8), _mm512_slli_epi32(_mm512_and_si512(l1, vmask8), 8)),
                        _mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(l2, vmask8), 16), _mm512_slli_epi32(_mm512_and_si512(l3, vmask8), 24)));
                    _mm512_storeu_si512((void *)dl, ql);
                }

                /* Half 1: cols 16..31 */
                if (m1) {
                    __m512 g0 = r0 ? _mm512_maskz_loadu_ps(m1, r0 + 16) : _mm512_setzero_ps();
                    __m512 g1 = r1 ? _mm512_maskz_loadu_ps(m1, r1 + 16) : _mm512_setzero_ps();
                    __m512 g2 = r2 ? _mm512_maskz_loadu_ps(m1, r2 + 16) : _mm512_setzero_ps();
                    __m512 g3 = r3 ? _mm512_maskz_loadu_ps(m1, r3 + 16) : _mm512_setzero_ps();
                    __m512i r_q0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(g0, vinv_hi), vmin_c), vmax_c));
                    __m512i r_q1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(g1, vinv_hi), vmin_c), vmax_c));
                    __m512i r_q2 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(g2, vinv_hi), vmin_c), vmax_c));
                    __m512i r_q3 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(g3, vinv_hi), vmin_c), vmax_c));
                    ch1 = _mm512_add_epi32(ch1, _mm512_add_epi32(_mm512_add_epi32(r_q0, r_q1), _mm512_add_epi32(r_q2, r_q3)));
                    __m512i qh1 = _mm512_or_si512(
                        _mm512_or_si512(_mm512_and_si512(r_q0, vmask8), _mm512_slli_epi32(_mm512_and_si512(r_q1, vmask8), 8)),
                        _mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(r_q2, vmask8), 16), _mm512_slli_epi32(_mm512_and_si512(r_q3, vmask8), 24)));
                    _mm512_storeu_si512((void *)(dh + 16), qh1);
                    if (dual) {
                        __m512i l0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(r_q0), vs_hi, g0), vinv_lo), vmin_c), vmax_c));
                        __m512i l1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(r_q1), vs_hi, g1), vinv_lo), vmin_c), vmax_c));
                        __m512i l2 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(r_q2), vs_hi, g2), vinv_lo), vmin_c), vmax_c));
                        __m512i l3 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(r_q3), vs_hi, g3), vinv_lo), vmin_c), vmax_c));
                        cl1 = _mm512_add_epi32(cl1, _mm512_add_epi32(_mm512_add_epi32(l0, l1), _mm512_add_epi32(l2, l3)));
                        __m512i ql1 = _mm512_or_si512(
                            _mm512_or_si512(_mm512_and_si512(l0, vmask8), _mm512_slli_epi32(_mm512_and_si512(l1, vmask8), 8)),
                            _mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(l2, vmask8), 16), _mm512_slli_epi32(_mm512_and_si512(l3, vmask8), 24)));
                        _mm512_storeu_si512((void *)(dl + 16), ql1);
                    }
                } else {
                    _mm512_storeu_si512((void *)(dh + 16), _mm512_setzero_si512());
                    if (dual) _mm512_storeu_si512((void *)(dl + 16), _mm512_setzero_si512());
                }
                dh += OOD_I8_NR;
                if (dl) dl += OOD_I8_NR;
            }
            _mm512_storeu_si512((void *)(cs_hi + j),      _mm512_slli_epi32(ch0, 7));
            _mm512_storeu_si512((void *)(cs_hi + j + 16), _mm512_slli_epi32(ch1, 7));
            if (dual) {
                _mm512_storeu_si512((void *)(cs_lo + j),      _mm512_slli_epi32(cl0, 7));
                _mm512_storeu_si512((void *)(cs_lo + j + 16), _mm512_slli_epi32(cl1, 7));
            }
        }
        return;
    } else {
        /* TransB AVX-512 path: sequential 16-float loads along K from B[jj, k..k+16] */
        __m512 vinv_hi = _mm512_set1_ps(inv_hi);
        __m512 vs_hi   = _mm512_set1_ps(s_hi);
        __m512 vinv_lo = _mm512_set1_ps(inv_lo);
        __m512 vmin_c  = _mm512_set1_ps(-127.0f);
        __m512 vmax_c  = _mm512_set1_ps(127.0f);
        for (int j = 0; j < nc_pad; j += OOD_I8_NR) {
            int32_t *panel_h = pb_hi + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
            int32_t *panel_l = dual ? (pb_lo + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR) : NULL;
            for (int c = 0; c < OOD_I8_NR; c++) {
                int jj = j + c;
                if (jj >= nc) {
                    for (int p = 0; p < k4; p++) {
                        panel_h[(size_t)p * OOD_I8_NR + c] = 0;
                        if (panel_l) panel_l[(size_t)p * OOD_I8_NR + c] = 0;
                    }
                    continue;
                }
                const float *brow = B + (size_t)jj * ldb;
                __m512i vsh = _mm512_setzero_si512();
                __m512i vsl = _mm512_setzero_si512();
                int k = 0;
                for (; k + 16 <= kc; k += 16) {
                    int p0 = k / 4;
                    __m512 v = _mm512_loadu_ps(brow + k);
                    __m512i qhi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, vinv_hi), vmin_c), vmax_c));
                    vsh = _mm512_add_epi32(vsh, qhi);
                    __m128i b4 = _mm512_cvtepi32_epi8(qhi);
                    panel_h[(size_t)(p0 + 0) * OOD_I8_NR + c] = _mm_cvtsi128_si32(b4);
                    panel_h[(size_t)(p0 + 1) * OOD_I8_NR + c] = _mm_extract_epi32(b4, 1);
                    panel_h[(size_t)(p0 + 2) * OOD_I8_NR + c] = _mm_extract_epi32(b4, 2);
                    panel_h[(size_t)(p0 + 3) * OOD_I8_NR + c] = _mm_extract_epi32(b4, 3);
                    if (dual) {
                        __m512 rem = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(qhi), vs_hi, v);
                        __m512i qli = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(rem, vinv_lo), vmin_c), vmax_c));
                        vsl = _mm512_add_epi32(vsl, qli);
                        __m128i l4 = _mm512_cvtepi32_epi8(qli);
                        panel_l[(size_t)(p0 + 0) * OOD_I8_NR + c] = _mm_cvtsi128_si32(l4);
                        panel_l[(size_t)(p0 + 1) * OOD_I8_NR + c] = _mm_extract_epi32(l4, 1);
                        panel_l[(size_t)(p0 + 2) * OOD_I8_NR + c] = _mm_extract_epi32(l4, 2);
                        panel_l[(size_t)(p0 + 3) * OOD_I8_NR + c] = _mm_extract_epi32(l4, 3);
                    }
                }
                int32_t sh_sum = _mm512_reduce_add_epi32(vsh);
                int32_t sl_sum = dual ? _mm512_reduce_add_epi32(vsl) : 0;
                for (int p = k / 4; p < k4; p++) {
                    int k0 = 4 * p;
                    uint32_t qh = 0u, ql = 0u;
                    for (int b = 0; b < 4; b++) {
                        int kk = k0 + b;
                        float f = (kk < kc) ? brow[kk] : 0.0f;
                        int ih = ood_round_clamp_i8((double)(f * inv_hi));
                        sh_sum += ih;
                        qh |= ((uint32_t)(uint8_t)(int8_t)ih) << (8 * b);
                        if (dual) {
                            int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo));
                            sl_sum += il;
                            ql |= ((uint32_t)(uint8_t)(int8_t)il) << (8 * b);
                        }
                    }
                    panel_h[(size_t)p * OOD_I8_NR + c] = (int32_t)qh;
                    if (panel_l) panel_l[(size_t)p * OOD_I8_NR + c] = (int32_t)ql;
                }
                cs_hi[jj] = sh_sum * 128;
                if (dual) cs_lo[jj] = sl_sum * 128;
            }
        }
        return;
    }
#elif defined(__aarch64__)
    float32x4_t vinv_hi = vdupq_n_f32(inv_hi);
    float32x4_t vs_hi   = vdupq_n_f32(s_hi);
    float32x4_t vinv_lo = vdupq_n_f32(inv_lo);
    float32x4_t vmin_c  = vdupq_n_f32(-127.0f);
    float32x4_t vmax_c  = vdupq_n_f32(127.0f);
    if (transB == OOD_GEMM_TRANS) {
        for (int j = 0; j < nc_pad; j += OOD_I8_NR) {
            int32_t *panel_h = pb_hi + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
            int32_t *panel_l = dual ? (pb_lo + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR) : NULL;
            for (int c = 0; c < OOD_I8_NR; c++) {
                int jj = j + c;
                if (jj >= nc) {
                    for (int p = 0; p < k4; p++) {
                        panel_h[(size_t)p * OOD_I8_NR + c] = 0;
                        if (panel_l) panel_l[(size_t)p * OOD_I8_NR + c] = 0;
                    }
                    continue;
                }
                const float *brow = B + (size_t)jj * ldb;
                int32x4_t vsh = vdupq_n_s32(0), vsl = vdupq_n_s32(0);
                int k = 0;
                for (; k + 4 <= kc; k += 4) {
                    int p = k / 4;
                    float32x4_t v = vld1q_f32(brow + k);
                    int32x4_t qhi = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v, vinv_hi), vmin_c), vmax_c));
                    vsh = vaddq_s32(vsh, qhi);
                    int16x4_t h16 = vqmovn_s32(qhi);
                    int8x8_t  h8  = vqmovn_s16(vcombine_s16(h16, h16));
                    panel_h[(size_t)p * OOD_I8_NR + c] = vget_lane_s32(vreinterpret_s32_s8(h8), 0);
                    if (dual) {
                        float32x4_t rem = vfmsq_f32(v, vcvtq_f32_s32(qhi), vs_hi);
                        int32x4_t qli = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(rem, vinv_lo), vmin_c), vmax_c));
                        vsl = vaddq_s32(vsl, qli);
                        int16x4_t l16 = vqmovn_s32(qli);
                        int8x8_t  l8  = vqmovn_s16(vcombine_s16(l16, l16));
                        panel_l[(size_t)p * OOD_I8_NR + c] = vget_lane_s32(vreinterpret_s32_s8(l8), 0);
                    }
                }
                int32_t sh_sum = vaddvq_s32(vsh);
                int32_t sl_sum = dual ? vaddvq_s32(vsl) : 0;
                for (int p = k / 4; p < k4; p++) {
                    int k0 = 4 * p;
                    uint32_t qh = 0u, ql = 0u;
                    for (int b = 0; b < 4; b++) {
                        int kk = k0 + b;
                        float f = (kk < kc) ? brow[kk] : 0.0f;
                        int ih = ood_round_clamp_i8((double)(f * inv_hi));
                        sh_sum += ih;
                        qh |= ((uint32_t)(uint8_t)(int8_t)ih) << (8 * b);
                        if (dual) {
                            int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo));
                            sl_sum += il;
                            ql |= ((uint32_t)(uint8_t)(int8_t)il) << (8 * b);
                        }
                    }
                    panel_h[(size_t)p * OOD_I8_NR + c] = (int32_t)qh;
                    if (panel_l) panel_l[(size_t)p * OOD_I8_NR + c] = (int32_t)ql;
                }
                cs_hi[jj] = sh_sum * 128;
                if (dual) cs_lo[jj] = sl_sum * 128;
            }
        }
        return;
    }
#endif

#if defined(__AVX2__) && !defined(__AVX512F__)
    if (transB == OOD_GEMM_NO_TRANS) {
        __m256 vinv_hi = _mm256_set1_ps(inv_hi);
        __m256 vs_hi   = _mm256_set1_ps(s_hi);
        __m256 vinv_lo = _mm256_set1_ps(inv_lo);
        __m256 vmin_c  = _mm256_set1_ps(-127.0f);
        __m256 vmax_c  = _mm256_set1_ps(127.0f);
        __m256i vmask8 = _mm256_set1_epi32(0xFF);
        for (int j = 0; j < nc_pad; j += OOD_I8_NR) {
            int nr = (nc - j < OOD_I8_NR) ? (nc - j) : OOD_I8_NR;
            int32_t *dh = pb_hi + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
            int32_t *dl = dual ? (pb_lo + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR) : NULL;
            if (nr == OOD_I8_NR) {
                __m256i ch[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                __m256i cl[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                for (int p = 0; p < k4; p++) {
                    int k0 = 4 * p;
                    const float *r0 = (k0 + 0 < kc) ? (B + (size_t)(k0 + 0) * ldb + j) : NULL;
                    const float *r1 = (k0 + 1 < kc) ? (B + (size_t)(k0 + 1) * ldb + j) : NULL;
                    const float *r2 = (k0 + 2 < kc) ? (B + (size_t)(k0 + 2) * ldb + j) : NULL;
                    const float *r3 = (k0 + 3 < kc) ? (B + (size_t)(k0 + 3) * ldb + j) : NULL;
                    for (int g = 0; g < 4; g++) {
                        int off = g * 8;
                        __m256 f0 = r0 ? _mm256_loadu_ps(r0 + off) : _mm256_setzero_ps();
                        __m256 f1 = r1 ? _mm256_loadu_ps(r1 + off) : _mm256_setzero_ps();
                        __m256 f2 = r2 ? _mm256_loadu_ps(r2 + off) : _mm256_setzero_ps();
                        __m256 f3 = r3 ? _mm256_loadu_ps(r3 + off) : _mm256_setzero_ps();
                        __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f0, vinv_hi), vmin_c), vmax_c));
                        __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f1, vinv_hi), vmin_c), vmax_c));
                        __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f2, vinv_hi), vmin_c), vmax_c));
                        __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f3, vinv_hi), vmin_c), vmax_c));
                        ch[g] = _mm256_add_epi32(ch[g], _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
                        __m256i qh = _mm256_or_si256(
                            _mm256_or_si256(_mm256_and_si256(q0, vmask8), _mm256_slli_epi32(_mm256_and_si256(q1, vmask8), 8)),
                            _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(q2, vmask8), 16), _mm256_slli_epi32(_mm256_and_si256(q3, vmask8), 24)));
                        _mm256_storeu_si256((__m256i *)(dh + off), qh);
                        if (dual) {
                            __m256i l0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f0, _mm256_mul_ps(_mm256_cvtepi32_ps(q0), vs_hi)), vinv_lo), vmin_c), vmax_c));
                            __m256i l1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f1, _mm256_mul_ps(_mm256_cvtepi32_ps(q1), vs_hi)), vinv_lo), vmin_c), vmax_c));
                            __m256i l2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f2, _mm256_mul_ps(_mm256_cvtepi32_ps(q2), vs_hi)), vinv_lo), vmin_c), vmax_c));
                            __m256i l3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f3, _mm256_mul_ps(_mm256_cvtepi32_ps(q3), vs_hi)), vinv_lo), vmin_c), vmax_c));
                            cl[g] = _mm256_add_epi32(cl[g], _mm256_add_epi32(_mm256_add_epi32(l0, l1), _mm256_add_epi32(l2, l3)));
                            __m256i ql = _mm256_or_si256(
                                _mm256_or_si256(_mm256_and_si256(l0, vmask8), _mm256_slli_epi32(_mm256_and_si256(l1, vmask8), 8)),
                                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(l2, vmask8), 16), _mm256_slli_epi32(_mm256_and_si256(l3, vmask8), 24)));
                            _mm256_storeu_si256((__m256i *)(dl + off), ql);
                        }
                    }
                    dh += OOD_I8_NR;
                    if (dl) dl += OOD_I8_NR;
                }
                for (int g = 0; g < 4; g++) {
                    _mm256_storeu_si256((__m256i *)(cs_hi + j + g * 8), _mm256_slli_epi32(ch[g], 7));
                    if (dual) _mm256_storeu_si256((__m256i *)(cs_lo + j + g * 8), _mm256_slli_epi32(cl[g], 7));
                }
            } else {
                for (int c = 0; c < OOD_I8_NR; c++) {
                    int jj = j + c;
                    if (jj >= nc) {
                        for (int p = 0; p < k4; p++) { dh[(size_t)p * OOD_I8_NR + c] = 0; if (dl) dl[(size_t)p * OOD_I8_NR + c] = 0; }
                        continue;
                    }
                    int32_t sh_sum = 0, sl_sum = 0;
                    for (int p = 0; p < k4; p++) {
                        int k0 = 4 * p; uint32_t qh = 0u, ql = 0u;
                        for (int b = 0; b < 4; b++) {
                            int kk = k0 + b; float f = (kk < kc) ? B[(size_t)kk * ldb + jj] : 0.0f;
                            int ih = ood_round_clamp_i8((double)(f * inv_hi)); sh_sum += ih; qh |= ((uint32_t)(uint8_t)(int8_t)ih) << (8 * b);
                            if (dual) { int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo)); sl_sum += il; ql |= ((uint32_t)(uint8_t)(int8_t)il) << (8 * b); }
                        }
                        dh[(size_t)p * OOD_I8_NR + c] = (int32_t)qh;
                        if (dl) dl[(size_t)p * OOD_I8_NR + c] = (int32_t)ql;
                    }
                    cs_hi[jj] = sh_sum * 128; if (dual) cs_lo[jj] = sl_sum * 128;
                }
            }
        }
        return;
    } else {
        __m256 vinv_hi = _mm256_set1_ps(inv_hi);
        __m256 vs_hi   = _mm256_set1_ps(s_hi);
        __m256 vinv_lo = _mm256_set1_ps(inv_lo);
        __m256 vmin_c  = _mm256_set1_ps(-127.0f);
        __m256 vmax_c  = _mm256_set1_ps(127.0f);
        for (int j = 0; j < nc_pad; j += OOD_I8_NR) {
            int32_t *panel_h = pb_hi + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
            int32_t *panel_l = dual ? (pb_lo + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR) : NULL;
            for (int c = 0; c < OOD_I8_NR; c++) {
                int jj = j + c;
                if (jj >= nc) {
                    for (int p = 0; p < k4; p++) { panel_h[(size_t)p * OOD_I8_NR + c] = 0; if (panel_l) panel_l[(size_t)p * OOD_I8_NR + c] = 0; }
                    continue;
                }
                const float *brow = B + (size_t)jj * ldb;
                __m256i vsh = _mm256_setzero_si256(), vsl = _mm256_setzero_si256();
                int k = 0;
                for (; k + 8 <= kc; k += 8) {
                    int p0 = k / 4;
                    __m256 v = _mm256_loadu_ps(brow + k);
                    __m256i qhi = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, vinv_hi), vmin_c), vmax_c));
                    vsh = _mm256_add_epi32(vsh, qhi);
                    __m128i qlo4 = _mm256_castsi256_si128(qhi), qhi4 = _mm256_extracti128_si256(qhi, 1);
                    __m128i p16 = _mm_packs_epi32(qlo4, qhi4);
                    __m128i p8  = _mm_packs_epi16(p16, p16);
                    panel_h[(size_t)(p0 + 0) * OOD_I8_NR + c] = _mm_cvtsi128_si32(p8);
                    panel_h[(size_t)(p0 + 1) * OOD_I8_NR + c] = _mm_extract_epi32(p8, 1);
                    if (dual) {
                        __m256 rem = _mm256_sub_ps(v, _mm256_mul_ps(_mm256_cvtepi32_ps(qhi), vs_hi));
                        __m256i qli = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(rem, vinv_lo), vmin_c), vmax_c));
                        vsl = _mm256_add_epi32(vsl, qli);
                        __m128i llo4 = _mm256_castsi256_si128(qli), lhi4 = _mm256_extracti128_si256(qli, 1);
                        __m128i lp16 = _mm_packs_epi32(llo4, lhi4);
                        __m128i lp8  = _mm_packs_epi16(lp16, lp16);
                        panel_l[(size_t)(p0 + 0) * OOD_I8_NR + c] = _mm_cvtsi128_si32(lp8);
                        panel_l[(size_t)(p0 + 1) * OOD_I8_NR + c] = _mm_extract_epi32(lp8, 1);
                    }
                }
                __m128i sh4 = _mm_add_epi32(_mm256_castsi256_si128(vsh), _mm256_extracti128_si256(vsh, 1));
                sh4 = _mm_add_epi32(sh4, _mm_srli_si128(sh4, 8)); sh4 = _mm_add_epi32(sh4, _mm_srli_si128(sh4, 4));
                int32_t sh_sum = _mm_cvtsi128_si32(sh4);
                int32_t sl_sum = 0;
                if (dual) {
                    __m128i sl4 = _mm_add_epi32(_mm256_castsi256_si128(vsl), _mm256_extracti128_si256(vsl, 1));
                    sl4 = _mm_add_epi32(sl4, _mm_srli_si128(sl4, 8)); sl4 = _mm_add_epi32(sl4, _mm_srli_si128(sl4, 4));
                    sl_sum = _mm_cvtsi128_si32(sl4);
                }
                for (int p = k / 4; p < k4; p++) {
                    int k0 = 4 * p; uint32_t qh = 0u, ql = 0u;
                    for (int b = 0; b < 4; b++) {
                        int kk = k0 + b; float f = (kk < kc) ? brow[kk] : 0.0f;
                        int ih = ood_round_clamp_i8((double)(f * inv_hi)); sh_sum += ih; qh |= ((uint32_t)(uint8_t)(int8_t)ih) << (8 * b);
                        if (dual) { int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo)); sl_sum += il; ql |= ((uint32_t)(uint8_t)(int8_t)il) << (8 * b); }
                    }
                    panel_h[(size_t)p * OOD_I8_NR + c] = (int32_t)qh;
                    if (panel_l) panel_l[(size_t)p * OOD_I8_NR + c] = (int32_t)ql;
                }
                cs_hi[jj] = sh_sum * 128;
                if (dual) cs_lo[jj] = sl_sum * 128;
            }
        }
        return;
    }
#endif

    /* Non-AVX-512 fallback path: pack directly */
    for (int j = 0; j < nc_pad; j += OOD_I8_NR) {
        int32_t *panel_h = pb_hi + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        int32_t *panel_l = dual ? (pb_lo + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR) : NULL;
        for (int c = 0; c < OOD_I8_NR; c++) {
            int jj = j + c;
            if (jj >= nc) {
                for (int p = 0; p < k4; p++) {
                    panel_h[(size_t)p * OOD_I8_NR + c] = 0;
                    if (panel_l) panel_l[(size_t)p * OOD_I8_NR + c] = 0;
                }
                continue;
            }
            int32_t sh_sum = 0, sl_sum = 0;
            for (int p = 0; p < k4; p++) {
                int k0 = 4 * p;
                uint32_t qh = 0u, ql = 0u;
                for (int b = 0; b < 4; b++) {
                    int kk = k0 + b;
                    float f = 0.0f;
                    if (kk < kc) {
                        f = (transB == OOD_GEMM_TRANS) ? B[(size_t)jj * ldb + kk] : B[(size_t)kk * ldb + jj];
                    }
                    int ih = ood_round_clamp_i8((double)(f * inv_hi));
                    sh_sum += ih;
                    qh |= ((uint32_t)(uint8_t)(int8_t)ih) << (8 * b);
                    if (dual) {
                        int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo));
                        sl_sum += il;
                        ql |= ((uint32_t)(uint8_t)(int8_t)il) << (8 * b);
                    }
                }
                panel_h[(size_t)p * OOD_I8_NR + c] = (int32_t)qh;
                if (panel_l) panel_l[(size_t)p * OOD_I8_NR + c] = (int32_t)ql;
            }
            cs_hi[jj] = sh_sum * 128;
            if (dual) cs_lo[jj] = sl_sum * 128;
        }
    }
}

/* Fused FP32 -> XOR-0x80 VNNI-packed A panel [mc x kc] directly into (pa_hi, pa_lo) */
static void ood_stream_pack_A_f32_i8(
    int mc, int kc, ood_gemm_trans_t transA,
    const float *A, int lda, int dual,
    int32_t *pa_hi, int32_t *pa_lo,
    float *out_sa_hi, float *out_sa_lo
) {
    int k_pad = (kc + 3) & ~3;
    int k4 = k_pad / 4;
    float amax = 0.0f;
#if defined(__AVX512F__)
    __m512 vmax = _mm512_setzero_ps();
    __m512i smask = _mm512_set1_epi32(0x7fffffff);
    if (transA == OOD_GEMM_NO_TRANS) {
        for (int i = 0; i < mc; i++) {
            const float *row = A + (size_t)i * lda;
            int k = 0;
            for (; k + 16 <= kc; k += 16) {
                __m512 v = _mm512_loadu_ps(row + k);
                vmax = _mm512_max_ps(vmax, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), smask)));
            }
            for (; k < kc; k++) {
                float a = row[k] < 0.0f ? -row[k] : row[k];
                if (a > amax) amax = a;
            }
        }
    } else {
        for (int k = 0; k < kc; k++) {
            const float *row = A + (size_t)k * lda;
            int i = 0;
            for (; i + 16 <= mc; i += 16) {
                __m512 v = _mm512_loadu_ps(row + i);
                vmax = _mm512_max_ps(vmax, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), smask)));
            }
            for (; i < mc; i++) {
                float a = row[i] < 0.0f ? -row[i] : row[i];
                if (a > amax) amax = a;
            }
        }
    }
    float vmx = _mm512_reduce_max_ps(vmax);
    if (vmx > amax) amax = vmx;
#elif defined(__AVX2__)
    __m256 vmax = _mm256_setzero_ps();
    __m256 smask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    if (transA == OOD_GEMM_NO_TRANS) {
        for (int i = 0; i < mc; i++) {
            const float *row = A + (size_t)i * lda;
            int k = 0;
            for (; k + 8 <= kc; k += 8) vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(row + k), smask));
            for (; k < kc; k++) { float a = row[k] < 0.0f ? -row[k] : row[k]; if (a > amax) amax = a; }
        }
    } else {
        for (int k = 0; k < kc; k++) {
            const float *row = A + (size_t)k * lda;
            int i = 0;
            for (; i + 8 <= mc; i += 8) vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(row + i), smask));
            for (; i < mc; i++) { float a = row[i] < 0.0f ? -row[i] : row[i]; if (a > amax) amax = a; }
        }
    }
    __m128 vhi = _mm256_extractf128_ps(vmax, 1);
    __m128 vm4 = _mm_max_ps(_mm256_castps256_ps128(vmax), vhi);
    vm4 = _mm_max_ps(vm4, _mm_movehl_ps(vm4, vm4));
    vm4 = _mm_max_ss(vm4, _mm_shuffle_ps(vm4, vm4, 1));
    float vmx = _mm_cvtss_f32(vm4);
    if (vmx > amax) amax = vmx;
#elif defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    if (transA == OOD_GEMM_NO_TRANS) {
        for (int i = 0; i < mc; i++) {
            const float *row = A + (size_t)i * lda;
            int k = 0;
            for (; k + 4 <= kc; k += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(row + k)));
            for (; k < kc; k++) { float a = row[k] < 0.0f ? -row[k] : row[k]; if (a > amax) amax = a; }
        }
    } else {
        for (int k = 0; k < kc; k++) {
            const float *row = A + (size_t)k * lda;
            int i = 0;
            for (; i + 4 <= mc; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(row + i)));
            for (; i < mc; i++) { float a = row[i] < 0.0f ? -row[i] : row[i]; if (a > amax) amax = a; }
        }
    }
    float vmx = vmaxvq_f32(vmax);
    if (vmx > amax) amax = vmx;
#else
    if (transA == OOD_GEMM_NO_TRANS) {
        for (int i = 0; i < mc; i++) {
            const float *row = A + (size_t)i * lda;
            for (int k = 0; k < kc; k++) {
                float a = row[k] < 0.0f ? -row[k] : row[k];
                if (a > amax) amax = a;
            }
        }
    } else {
        for (int k = 0; k < kc; k++) {
            const float *row = A + (size_t)k * lda;
            for (int i = 0; i < mc; i++) {
                float a = row[i] < 0.0f ? -row[i] : row[i];
                if (a > amax) amax = a;
            }
        }
    }
#endif

    int mc_pad = (mc + OOD_I8_MR - 1) & ~(OOD_I8_MR - 1);
    if (amax < 1e-12f) {
        size_t nwords = (size_t)mc_pad * (size_t)k4;
        for (size_t w = 0; w < nwords; w++) pa_hi[w] = (int32_t)0x80808080u;
        if (dual) for (size_t w = 0; w < nwords; w++) pa_lo[w] = (int32_t)0x80808080u;
        *out_sa_hi = 0.0f;
        *out_sa_lo = 0.0f;
        return;
    }

    float s_hi   = amax / 127.0f;
    float inv_hi = 127.0f / amax;
    float s_lo   = s_hi / 128.0f;
    float inv_lo = 128.0f / s_hi;
    *out_sa_hi = s_hi;
    *out_sa_lo = s_lo;

    for (int i = 0; i < mc; i += OOD_I8_MR) {
        int mr = (mc - i < OOD_I8_MR) ? (mc - i) : OOD_I8_MR;
        int32_t *dh = pa_hi + (size_t)(i / OOD_I8_MR) * (size_t)k4 * OOD_I8_MR;
        int32_t *dl = dual ? (pa_lo + (size_t)(i / OOD_I8_MR) * (size_t)k4 * OOD_I8_MR) : NULL;
#if defined(__AVX512F__)
        if (transA == OOD_GEMM_NO_TRANS) {
            __m512 vinv_hi = _mm512_set1_ps(inv_hi);
            __m512 vs_hi   = _mm512_set1_ps(s_hi);
            __m512 vinv_lo = _mm512_set1_ps(inv_lo);
            __m512 vmin_c  = _mm512_set1_ps(-127.0f);
            __m512 vmax_c  = _mm512_set1_ps(127.0f);
            __m128i vxor80 = _mm_set1_epi32((int)0x80808080u);
            for (int r = 0; r < mr; r++) {
                const float *arow = A + (size_t)(i + r) * lda;
                int k = 0;
                for (; k + 16 <= kc; k += 16) {
                    int p0 = k / 4;
                    __m512 v = _mm512_loadu_ps(arow + k);
                    __m512i qhi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, vinv_hi), vmin_c), vmax_c));
                    __m128i b4 = _mm_xor_si128(_mm512_cvtepi32_epi8(qhi), vxor80);
                    dh[(size_t)(p0 + 0) * OOD_I8_MR + r] = _mm_cvtsi128_si32(b4);
                    dh[(size_t)(p0 + 1) * OOD_I8_MR + r] = _mm_extract_epi32(b4, 1);
                    dh[(size_t)(p0 + 2) * OOD_I8_MR + r] = _mm_extract_epi32(b4, 2);
                    dh[(size_t)(p0 + 3) * OOD_I8_MR + r] = _mm_extract_epi32(b4, 3);
                    if (dual) {
                        __m512 rem = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(qhi), vs_hi, v);
                        __m512i qli = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(rem, vinv_lo), vmin_c), vmax_c));
                        __m128i l4 = _mm_xor_si128(_mm512_cvtepi32_epi8(qli), vxor80);
                        dl[(size_t)(p0 + 0) * OOD_I8_MR + r] = _mm_cvtsi128_si32(l4);
                        dl[(size_t)(p0 + 1) * OOD_I8_MR + r] = _mm_extract_epi32(l4, 1);
                        dl[(size_t)(p0 + 2) * OOD_I8_MR + r] = _mm_extract_epi32(l4, 2);
                        dl[(size_t)(p0 + 3) * OOD_I8_MR + r] = _mm_extract_epi32(l4, 3);
                    }
                }
                for (int p = k / 4; p < k4; p++) {
                    int k0 = 4 * p;
                    uint32_t qh = 0u, ql = 0u;
                    for (int b = 0; b < 4; b++) {
                        int kk = k0 + b;
                        if (kk < kc) {
                            float f = arow[kk];
                            int ih = ood_round_clamp_i8((double)(f * inv_hi));
                            qh |= ((uint32_t)(uint8_t)((int8_t)ih ^ (int8_t)0x80)) << (8 * b);
                            if (dual) {
                                int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo));
                                ql |= ((uint32_t)(uint8_t)((int8_t)il ^ (int8_t)0x80)) << (8 * b);
                            }
                        } else {
                            qh |= 0x80u << (8 * b);
                            ql |= 0x80u << (8 * b);
                        }
                    }
                    dh[(size_t)p * OOD_I8_MR + r] = (int32_t)qh;
                    if (dl) dl[(size_t)p * OOD_I8_MR + r] = (int32_t)ql;
                }
            }
            if (mr < OOD_I8_MR) {
                for (int p = 0; p < k4; p++) {
                    for (int r = mr; r < OOD_I8_MR; r++) {
                        dh[(size_t)p * OOD_I8_MR + r] = (int32_t)0x80808080u;
                        if (dl) dl[(size_t)p * OOD_I8_MR + r] = (int32_t)0x80808080u;
                    }
                }
            }
            continue;
        } else if (transA == OOD_GEMM_TRANS && mr == OOD_I8_MR) {
            /* TransA AVX2/AVX-512 path: load 8 consecutive M-elements per K-row */
            __m256 vinv_hi = _mm256_set1_ps(inv_hi);
            __m256 vs_hi   = _mm256_set1_ps(s_hi);
            __m256 vinv_lo = _mm256_set1_ps(inv_lo);
            __m256 vmin_c  = _mm256_set1_ps(-127.0f);
            __m256 vmax_c  = _mm256_set1_ps(127.0f);
            __m256i vmask8 = _mm256_set1_epi32(0xFF);
            __m256i vxor80 = _mm256_set1_epi32((int)0x80808080u);
            for (int p = 0; p < k4; p++) {
                int k0 = 4 * p;
                __m256 f0 = (k0 + 0 < kc) ? _mm256_loadu_ps(A + (size_t)(k0 + 0) * lda + i) : _mm256_setzero_ps();
                __m256 f1 = (k0 + 1 < kc) ? _mm256_loadu_ps(A + (size_t)(k0 + 1) * lda + i) : _mm256_setzero_ps();
                __m256 f2 = (k0 + 2 < kc) ? _mm256_loadu_ps(A + (size_t)(k0 + 2) * lda + i) : _mm256_setzero_ps();
                __m256 f3 = (k0 + 3 < kc) ? _mm256_loadu_ps(A + (size_t)(k0 + 3) * lda + i) : _mm256_setzero_ps();
                __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f0, vinv_hi), vmin_c), vmax_c));
                __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f1, vinv_hi), vmin_c), vmax_c));
                __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f2, vinv_hi), vmin_c), vmax_c));
                __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f3, vinv_hi), vmin_c), vmax_c));
                __m256i qh = _mm256_xor_si256(_mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(q0, vmask8), _mm256_slli_epi32(_mm256_and_si256(q1, vmask8), 8)),
                    _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(q2, vmask8), 16), _mm256_slli_epi32(_mm256_and_si256(q3, vmask8), 24))), vxor80);
                _mm256_storeu_si256((__m256i *)(dh + (size_t)p * OOD_I8_MR), qh);
                if (dual) {
                    __m256i l0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(q0), vs_hi, f0), vinv_lo), vmin_c), vmax_c));
                    __m256i l1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(q1), vs_hi, f1), vinv_lo), vmin_c), vmax_c));
                    __m256i l2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(q2), vs_hi, f2), vinv_lo), vmin_c), vmax_c));
                    __m256i l3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(q3), vs_hi, f3), vinv_lo), vmin_c), vmax_c));
                    __m256i ql = _mm256_xor_si256(_mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(l0, vmask8), _mm256_slli_epi32(_mm256_and_si256(l1, vmask8), 8)),
                        _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(l2, vmask8), 16), _mm256_slli_epi32(_mm256_and_si256(l3, vmask8), 24))), vxor80);
                    _mm256_storeu_si256((__m256i *)(dl + (size_t)p * OOD_I8_MR), ql);
                }
            }
            continue;
        }
#elif defined(__AVX2__)
        if (transA == OOD_GEMM_NO_TRANS) {
            __m256 vinv_hi = _mm256_set1_ps(inv_hi);
            __m256 vs_hi   = _mm256_set1_ps(s_hi);
            __m256 vinv_lo = _mm256_set1_ps(inv_lo);
            __m256 vmin_c  = _mm256_set1_ps(-127.0f);
            __m256 vmax_c  = _mm256_set1_ps(127.0f);
            __m128i vxor80 = _mm_set1_epi32((int)0x80808080u);
            for (int r = 0; r < mr; r++) {
                const float *arow = A + (size_t)(i + r) * lda;
                int k = 0;
                for (; k + 8 <= kc; k += 8) {
                    int p0 = k / 4;
                    __m256 v = _mm256_loadu_ps(arow + k);
                    __m256i qhi = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, vinv_hi), vmin_c), vmax_c));
                    __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(qhi), _mm256_extracti128_si256(qhi, 1));
                    __m128i b4  = _mm_xor_si128(_mm_packs_epi16(p16, p16), vxor80);
                    dh[(size_t)(p0 + 0) * OOD_I8_MR + r] = _mm_cvtsi128_si32(b4);
                    dh[(size_t)(p0 + 1) * OOD_I8_MR + r] = _mm_extract_epi32(b4, 1);
                    if (dual) {
                        __m256 rem = _mm256_sub_ps(v, _mm256_mul_ps(_mm256_cvtepi32_ps(qhi), vs_hi));
                        __m256i qli = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(rem, vinv_lo), vmin_c), vmax_c));
                        __m128i lp16 = _mm_packs_epi32(_mm256_castsi256_si128(qli), _mm256_extracti128_si256(qli, 1));
                        __m128i l4   = _mm_xor_si128(_mm_packs_epi16(lp16, lp16), vxor80);
                        dl[(size_t)(p0 + 0) * OOD_I8_MR + r] = _mm_cvtsi128_si32(l4);
                        dl[(size_t)(p0 + 1) * OOD_I8_MR + r] = _mm_extract_epi32(l4, 1);
                    }
                }
                for (int p = k / 4; p < k4; p++) {
                    int k0 = 4 * p; uint32_t qh = 0u, ql = 0u;
                    for (int b = 0; b < 4; b++) {
                        int kk = k0 + b;
                        if (kk < kc) {
                            float f = arow[kk];
                            int ih = ood_round_clamp_i8((double)(f * inv_hi));
                            qh |= ((uint32_t)(uint8_t)((int8_t)ih ^ (int8_t)0x80)) << (8 * b);
                            if (dual) { int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo)); ql |= ((uint32_t)(uint8_t)((int8_t)il ^ (int8_t)0x80)) << (8 * b); }
                        } else { qh |= 0x80u << (8 * b); ql |= 0x80u << (8 * b); }
                    }
                    dh[(size_t)p * OOD_I8_MR + r] = (int32_t)qh;
                    if (dl) dl[(size_t)p * OOD_I8_MR + r] = (int32_t)ql;
                }
            }
            if (mr < OOD_I8_MR) {
                for (int p = 0; p < k4; p++)
                    for (int r = mr; r < OOD_I8_MR; r++) {
                        dh[(size_t)p * OOD_I8_MR + r] = (int32_t)0x80808080u;
                        if (dl) dl[(size_t)p * OOD_I8_MR + r] = (int32_t)0x80808080u;
                    }
            }
            continue;
        } else if (transA == OOD_GEMM_TRANS && mr == OOD_I8_MR) {
            __m256 vinv_hi = _mm256_set1_ps(inv_hi);
            __m256 vs_hi   = _mm256_set1_ps(s_hi);
            __m256 vinv_lo = _mm256_set1_ps(inv_lo);
            __m256 vmin_c  = _mm256_set1_ps(-127.0f);
            __m256 vmax_c  = _mm256_set1_ps(127.0f);
            __m256i vmask8 = _mm256_set1_epi32(0xFF);
            __m256i vxor80 = _mm256_set1_epi32((int)0x80808080u);
            for (int p = 0; p < k4; p++) {
                int k0 = 4 * p;
                __m256 f0 = (k0 + 0 < kc) ? _mm256_loadu_ps(A + (size_t)(k0 + 0) * lda + i) : _mm256_setzero_ps();
                __m256 f1 = (k0 + 1 < kc) ? _mm256_loadu_ps(A + (size_t)(k0 + 1) * lda + i) : _mm256_setzero_ps();
                __m256 f2 = (k0 + 2 < kc) ? _mm256_loadu_ps(A + (size_t)(k0 + 2) * lda + i) : _mm256_setzero_ps();
                __m256 f3 = (k0 + 3 < kc) ? _mm256_loadu_ps(A + (size_t)(k0 + 3) * lda + i) : _mm256_setzero_ps();
                __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f0, vinv_hi), vmin_c), vmax_c));
                __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f1, vinv_hi), vmin_c), vmax_c));
                __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f2, vinv_hi), vmin_c), vmax_c));
                __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f3, vinv_hi), vmin_c), vmax_c));
                __m256i qh = _mm256_xor_si256(_mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(q0, vmask8), _mm256_slli_epi32(_mm256_and_si256(q1, vmask8), 8)),
                    _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(q2, vmask8), 16), _mm256_slli_epi32(_mm256_and_si256(q3, vmask8), 24))), vxor80);
                _mm256_storeu_si256((__m256i *)(dh + (size_t)p * OOD_I8_MR), qh);
                if (dual) {
                    __m256i l0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f0, _mm256_mul_ps(_mm256_cvtepi32_ps(q0), vs_hi)), vinv_lo), vmin_c), vmax_c));
                    __m256i l1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f1, _mm256_mul_ps(_mm256_cvtepi32_ps(q1), vs_hi)), vinv_lo), vmin_c), vmax_c));
                    __m256i l2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f2, _mm256_mul_ps(_mm256_cvtepi32_ps(q2), vs_hi)), vinv_lo), vmin_c), vmax_c));
                    __m256i l3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f3, _mm256_mul_ps(_mm256_cvtepi32_ps(q3), vs_hi)), vinv_lo), vmin_c), vmax_c));
                    __m256i ql = _mm256_xor_si256(_mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(l0, vmask8), _mm256_slli_epi32(_mm256_and_si256(l1, vmask8), 8)),
                        _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(l2, vmask8), 16), _mm256_slli_epi32(_mm256_and_si256(l3, vmask8), 24))), vxor80);
                    _mm256_storeu_si256((__m256i *)(dl + (size_t)p * OOD_I8_MR), ql);
                }
            }
            continue;
        }
#elif defined(__aarch64__)
        if (transA == OOD_GEMM_NO_TRANS) {
            float32x4_t vinv_hi = vdupq_n_f32(inv_hi);
            float32x4_t vs_hi   = vdupq_n_f32(s_hi);
            float32x4_t vinv_lo = vdupq_n_f32(inv_lo);
            float32x4_t vmin_c  = vdupq_n_f32(-127.0f);
            float32x4_t vmax_c  = vdupq_n_f32(127.0f);
            for (int r = 0; r < mr; r++) {
                const float *arow = A + (size_t)(i + r) * lda;
                int k = 0;
                for (; k + 4 <= kc; k += 4) {
                    int p = k / 4;
                    float32x4_t v = vld1q_f32(arow + k);
                    int32x4_t qhi = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v, vinv_hi), vmin_c), vmax_c));
                    int16x4_t h16 = vqmovn_s32(qhi);
                    int8x8_t  h8  = vqmovn_s16(vcombine_s16(h16, h16));
                    uint32_t w = (uint32_t)vget_lane_s32(vreinterpret_s32_s8(h8), 0) ^ 0x80808080u;
                    dh[(size_t)p * OOD_I8_MR + r] = (int32_t)w;
                    if (dual) {
                        float32x4_t rem = vfmsq_f32(v, vcvtq_f32_s32(qhi), vs_hi);
                        int32x4_t qli = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(rem, vinv_lo), vmin_c), vmax_c));
                        int16x4_t l16 = vqmovn_s32(qli);
                        int8x8_t  l8  = vqmovn_s16(vcombine_s16(l16, l16));
                        uint32_t wl = (uint32_t)vget_lane_s32(vreinterpret_s32_s8(l8), 0) ^ 0x80808080u;
                        dl[(size_t)p * OOD_I8_MR + r] = (int32_t)wl;
                    }
                }
                for (int p = k / 4; p < k4; p++) {
                    int k0 = 4 * p;
                    uint32_t qh = 0u, ql = 0u;
                    for (int b = 0; b < 4; b++) {
                        int kk = k0 + b;
                        if (kk < kc) {
                            float f = arow[kk];
                            int ih = ood_round_clamp_i8((double)(f * inv_hi));
                            qh |= ((uint32_t)(uint8_t)((int8_t)ih ^ (int8_t)0x80)) << (8 * b);
                            if (dual) {
                                int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo));
                                ql |= ((uint32_t)(uint8_t)((int8_t)il ^ (int8_t)0x80)) << (8 * b);
                            }
                        } else {
                            qh |= 0x80u << (8 * b);
                            ql |= 0x80u << (8 * b);
                        }
                    }
                    dh[(size_t)p * OOD_I8_MR + r] = (int32_t)qh;
                    if (dl) dl[(size_t)p * OOD_I8_MR + r] = (int32_t)ql;
                }
            }
            if (mr < OOD_I8_MR) {
                for (int p = 0; p < k4; p++) {
                    for (int r = mr; r < OOD_I8_MR; r++) {
                        dh[(size_t)p * OOD_I8_MR + r] = (int32_t)0x80808080u;
                        if (dl) dl[(size_t)p * OOD_I8_MR + r] = (int32_t)0x80808080u;
                    }
                }
            }
            continue;
        }
#endif
        for (int p = 0; p < k4; p++) {
            int k0 = 4 * p;
            for (int r = 0; r < mr; r++) {
                uint32_t qh = 0u, ql = 0u;
                for (int b = 0; b < 4; b++) {
                    int kk = k0 + b;
                    if (kk < kc) {
                        float f = (transA == OOD_GEMM_NO_TRANS) ? A[(size_t)(i + r) * lda + kk] : A[(size_t)kk * lda + (i + r)];
                        int ih = ood_round_clamp_i8((double)(f * inv_hi));
                        qh |= ((uint32_t)(uint8_t)((int8_t)ih ^ (int8_t)0x80)) << (8 * b);
                        if (dual) {
                            int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo));
                            ql |= ((uint32_t)(uint8_t)((int8_t)il ^ (int8_t)0x80)) << (8 * b);
                        }
                    } else {
                        qh |= 0x80u << (8 * b);
                        ql |= 0x80u << (8 * b);
                    }
                }
                dh[r] = (int32_t)qh;
                if (dl) dl[r] = (int32_t)ql;
            }
            for (int r = mr; r < OOD_I8_MR; r++) {
                dh[r] = (int32_t)0x80808080u;
                if (dl) dl[r] = (int32_t)0x80808080u;
            }
            dh += OOD_I8_MR;
            if (dl) dl += OOD_I8_MR;
        }
    }
}

/* Register-fused FP16 -> VNNI-packed B panel [kc x nc] directly into (pb_hi, pb_lo, cs_hi, cs_lo) */
static void ood_stream_pack_B_f16_i8(
    int kc, int nc, ood_gemm_trans_t transB,
    const uint16_t *B, int ldb,
    int32_t *pb_hi, int32_t *pb_lo,
    int32_t *cs_hi, int32_t *cs_lo,
    float *out_sb_hi, float *out_sb_lo
) {
    int k_pad = (kc + 3) & ~3;
    int k4 = k_pad / 4;
    int nc_pad = (nc + OOD_I8_NR - 1) & ~(OOD_I8_NR - 1);

    float amax = 0.0f;
#if defined(__AVX512F__) && defined(__F16C__)
    __m512 vmax = _mm512_setzero_ps();
    __m512i smask = _mm512_set1_epi32(0x7fffffff);
    if (transB == OOD_GEMM_NO_TRANS) {
        for (int k = 0; k < kc; k++) {
            const uint16_t *row = B + (size_t)k * ldb;
            int j = 0;
            for (; j + 16 <= nc; j += 16) {
                __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + j)));
                vmax = _mm512_max_ps(vmax, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), smask)));
            }
            for (; j < nc; j++) { float a = ood_fp16_to_f32_scalar(row[j]); if (a < 0.0f) a = -a; if (a > amax) amax = a; }
        }
    } else {
        for (int j = 0; j < nc; j++) {
            const uint16_t *row = B + (size_t)j * ldb;
            int k = 0;
            for (; k + 16 <= kc; k += 16) {
                __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + k)));
                vmax = _mm512_max_ps(vmax, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), smask)));
            }
            for (; k < kc; k++) { float a = ood_fp16_to_f32_scalar(row[k]); if (a < 0.0f) a = -a; if (a > amax) amax = a; }
        }
    }
    float vmx = _mm512_reduce_max_ps(vmax);
    if (vmx > amax) amax = vmx;
#else
    if (transB == OOD_GEMM_NO_TRANS) {
        for (int k = 0; k < kc; k++) {
            const uint16_t *row = B + (size_t)k * ldb;
            for (int j = 0; j < nc; j++) { float a = ood_fp16_to_f32_scalar(row[j]); if (a < 0.0f) a = -a; if (a > amax) amax = a; }
        }
    } else {
        for (int j = 0; j < nc; j++) {
            const uint16_t *row = B + (size_t)j * ldb;
            for (int k = 0; k < kc; k++) { float a = ood_fp16_to_f32_scalar(row[k]); if (a < 0.0f) a = -a; if (a > amax) amax = a; }
        }
    }
#endif

    memset(cs_hi, 0, (size_t)nc_pad * sizeof(int32_t));
    memset(cs_lo, 0, (size_t)nc_pad * sizeof(int32_t));
    if (amax < 1e-12f) {
        memset(pb_hi, 0, (size_t)nc_pad * (size_t)k4 * sizeof(int32_t));
        memset(pb_lo, 0, (size_t)nc_pad * (size_t)k4 * sizeof(int32_t));
        *out_sb_hi = 0.0f;
        *out_sb_lo = 0.0f;
        return;
    }

    float s_hi   = amax / 127.0f;
    float inv_hi = 127.0f / amax;
    float s_lo   = s_hi / 128.0f;
    float inv_lo = 128.0f / s_hi;
    *out_sb_hi = s_hi;
    *out_sb_lo = s_lo;

#if defined(__AVX512F__) && defined(__F16C__)
    __m512 vinv_hi = _mm512_set1_ps(inv_hi);
    __m512 vs_hi   = _mm512_set1_ps(s_hi);
    __m512 vinv_lo = _mm512_set1_ps(inv_lo);
    __m512 vmin_c  = _mm512_set1_ps(-127.0f);
    __m512 vmax_c  = _mm512_set1_ps(127.0f);
    if (transB == OOD_GEMM_NO_TRANS) {
        __m512i vmask8 = _mm512_set1_epi32(0xFF);
        for (int j = 0; j < nc_pad; j += OOD_I8_NR) {
            int nr = (nc - j < OOD_I8_NR) ? (nc - j) : OOD_I8_NR;
            int32_t *dh = pb_hi + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
            int32_t *dl = pb_lo + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
            __m512i ch0 = _mm512_setzero_si512(), ch1 = _mm512_setzero_si512();
            __m512i cl0 = _mm512_setzero_si512(), cl1 = _mm512_setzero_si512();
            int full0 = (nr >= 16), full1 = (nr >= 32);
            for (int p = 0; p < k4; p++) {
                int k0 = 4 * p;
                const uint16_t *r0 = (k0 + 0 < kc) ? (B + (size_t)(k0 + 0) * ldb + j) : NULL;
                const uint16_t *r1 = (k0 + 1 < kc) ? (B + (size_t)(k0 + 1) * ldb + j) : NULL;
                const uint16_t *r2 = (k0 + 2 < kc) ? (B + (size_t)(k0 + 2) * ldb + j) : NULL;
                const uint16_t *r3 = (k0 + 3 < kc) ? (B + (size_t)(k0 + 3) * ldb + j) : NULL;

                __m512 f0, f1, f2, f3;
                if (full0) {
                    f0 = r0 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)r0)) : _mm512_setzero_ps();
                    f1 = r1 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)r1)) : _mm512_setzero_ps();
                    f2 = r2 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)r2)) : _mm512_setzero_ps();
                    f3 = r3 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)r3)) : _mm512_setzero_ps();
                } else {
                    float t0[16] = {0}, t1[16] = {0}, t2[16] = {0}, t3[16] = {0};
                    for (int c = 0; c < nr; c++) {
                        if (r0) t0[c] = ood_fp16_to_f32_scalar(r0[c]);
                        if (r1) t1[c] = ood_fp16_to_f32_scalar(r1[c]);
                        if (r2) t2[c] = ood_fp16_to_f32_scalar(r2[c]);
                        if (r3) t3[c] = ood_fp16_to_f32_scalar(r3[c]);
                    }
                    f0 = _mm512_loadu_ps(t0); f1 = _mm512_loadu_ps(t1);
                    f2 = _mm512_loadu_ps(t2); f3 = _mm512_loadu_ps(t3);
                }
                __m512i q0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f0, vinv_hi), vmin_c), vmax_c));
                __m512i q1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f1, vinv_hi), vmin_c), vmax_c));
                __m512i q2 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f2, vinv_hi), vmin_c), vmax_c));
                __m512i q3 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(f3, vinv_hi), vmin_c), vmax_c));
                ch0 = _mm512_add_epi32(ch0, _mm512_add_epi32(_mm512_add_epi32(q0, q1), _mm512_add_epi32(q2, q3)));
                __m512i qh = _mm512_or_si512(
                    _mm512_or_si512(_mm512_and_si512(q0, vmask8), _mm512_slli_epi32(_mm512_and_si512(q1, vmask8), 8)),
                    _mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(q2, vmask8), 16), _mm512_slli_epi32(_mm512_and_si512(q3, vmask8), 24)));
                _mm512_storeu_si512((void *)dh, qh);
                __m512i l0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(q0), vs_hi, f0), vinv_lo), vmin_c), vmax_c));
                __m512i l1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(q1), vs_hi, f1), vinv_lo), vmin_c), vmax_c));
                __m512i l2 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(q2), vs_hi, f2), vinv_lo), vmin_c), vmax_c));
                __m512i l3 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(q3), vs_hi, f3), vinv_lo), vmin_c), vmax_c));
                cl0 = _mm512_add_epi32(cl0, _mm512_add_epi32(_mm512_add_epi32(l0, l1), _mm512_add_epi32(l2, l3)));
                __m512i ql = _mm512_or_si512(
                    _mm512_or_si512(_mm512_and_si512(l0, vmask8), _mm512_slli_epi32(_mm512_and_si512(l1, vmask8), 8)),
                    _mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(l2, vmask8), 16), _mm512_slli_epi32(_mm512_and_si512(l3, vmask8), 24)));
                _mm512_storeu_si512((void *)dl, ql);

                if (nr > 16) {
                    __m512 g0, g1, g2, g3;
                    if (full1) {
                        g0 = r0 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(r0 + 16))) : _mm512_setzero_ps();
                        g1 = r1 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(r1 + 16))) : _mm512_setzero_ps();
                        g2 = r2 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(r2 + 16))) : _mm512_setzero_ps();
                        g3 = r3 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(r3 + 16))) : _mm512_setzero_ps();
                    } else {
                        float t0[16] = {0}, t1[16] = {0}, t2[16] = {0}, t3[16] = {0};
                        for (int c = 0; c < nr - 16; c++) {
                            if (r0) t0[c] = ood_fp16_to_f32_scalar(r0[16 + c]);
                            if (r1) t1[c] = ood_fp16_to_f32_scalar(r1[16 + c]);
                            if (r2) t2[c] = ood_fp16_to_f32_scalar(r2[16 + c]);
                            if (r3) t3[c] = ood_fp16_to_f32_scalar(r3[16 + c]);
                        }
                        g0 = _mm512_loadu_ps(t0); g1 = _mm512_loadu_ps(t1);
                        g2 = _mm512_loadu_ps(t2); g3 = _mm512_loadu_ps(t3);
                    }
                    __m512i rq0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(g0, vinv_hi), vmin_c), vmax_c));
                    __m512i rq1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(g1, vinv_hi), vmin_c), vmax_c));
                    __m512i rq2 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(g2, vinv_hi), vmin_c), vmax_c));
                    __m512i rq3 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(g3, vinv_hi), vmin_c), vmax_c));
                    ch1 = _mm512_add_epi32(ch1, _mm512_add_epi32(_mm512_add_epi32(rq0, rq1), _mm512_add_epi32(rq2, rq3)));
                    __m512i qh1 = _mm512_or_si512(
                        _mm512_or_si512(_mm512_and_si512(rq0, vmask8), _mm512_slli_epi32(_mm512_and_si512(rq1, vmask8), 8)),
                        _mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(rq2, vmask8), 16), _mm512_slli_epi32(_mm512_and_si512(rq3, vmask8), 24)));
                    _mm512_storeu_si512((void *)(dh + 16), qh1);
                    __m512i rl0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(rq0), vs_hi, g0), vinv_lo), vmin_c), vmax_c));
                    __m512i rl1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(rq1), vs_hi, g1), vinv_lo), vmin_c), vmax_c));
                    __m512i rl2 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(rq2), vs_hi, g2), vinv_lo), vmin_c), vmax_c));
                    __m512i rl3 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(rq3), vs_hi, g3), vinv_lo), vmin_c), vmax_c));
                    cl1 = _mm512_add_epi32(cl1, _mm512_add_epi32(_mm512_add_epi32(rl0, rl1), _mm512_add_epi32(rl2, rl3)));
                    __m512i ql1 = _mm512_or_si512(
                        _mm512_or_si512(_mm512_and_si512(rl0, vmask8), _mm512_slli_epi32(_mm512_and_si512(rl1, vmask8), 8)),
                        _mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(rl2, vmask8), 16), _mm512_slli_epi32(_mm512_and_si512(rl3, vmask8), 24)));
                    _mm512_storeu_si512((void *)(dl + 16), ql1);
                } else {
                    _mm512_storeu_si512((void *)(dh + 16), _mm512_setzero_si512());
                    _mm512_storeu_si512((void *)(dl + 16), _mm512_setzero_si512());
                }
                dh += OOD_I8_NR; dl += OOD_I8_NR;
            }
            _mm512_storeu_si512((void *)(cs_hi + j),      _mm512_slli_epi32(ch0, 7));
            _mm512_storeu_si512((void *)(cs_hi + j + 16), _mm512_slli_epi32(ch1, 7));
            _mm512_storeu_si512((void *)(cs_lo + j),      _mm512_slli_epi32(cl0, 7));
            _mm512_storeu_si512((void *)(cs_lo + j + 16), _mm512_slli_epi32(cl1, 7));
        }
        return;
    } else {
        for (int j = 0; j < nc_pad; j += OOD_I8_NR) {
            int32_t *panel_h = pb_hi + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
            int32_t *panel_l = pb_lo + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
            for (int c = 0; c < OOD_I8_NR; c++) {
                int jj = j + c;
                if (jj >= nc) {
                    for (int p = 0; p < k4; p++) {
                        panel_h[(size_t)p * OOD_I8_NR + c] = 0;
                        panel_l[(size_t)p * OOD_I8_NR + c] = 0;
                    }
                    continue;
                }
                const uint16_t *brow = B + (size_t)jj * ldb;
                __m512i vsh = _mm512_setzero_si512(), vsl = _mm512_setzero_si512();
                int k = 0;
                for (; k + 16 <= kc; k += 16) {
                    int p0 = k / 4;
                    __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(brow + k)));
                    __m512i qhi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, vinv_hi), vmin_c), vmax_c));
                    vsh = _mm512_add_epi32(vsh, qhi);
                    __m128i b4 = _mm512_cvtepi32_epi8(qhi);
                    panel_h[(size_t)(p0 + 0) * OOD_I8_NR + c] = _mm_cvtsi128_si32(b4);
                    panel_h[(size_t)(p0 + 1) * OOD_I8_NR + c] = _mm_extract_epi32(b4, 1);
                    panel_h[(size_t)(p0 + 2) * OOD_I8_NR + c] = _mm_extract_epi32(b4, 2);
                    panel_h[(size_t)(p0 + 3) * OOD_I8_NR + c] = _mm_extract_epi32(b4, 3);
                    __m512 rem = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(qhi), vs_hi, v);
                    __m512i qli = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(rem, vinv_lo), vmin_c), vmax_c));
                    vsl = _mm512_add_epi32(vsl, qli);
                    __m128i l4 = _mm512_cvtepi32_epi8(qli);
                    panel_l[(size_t)(p0 + 0) * OOD_I8_NR + c] = _mm_cvtsi128_si32(l4);
                    panel_l[(size_t)(p0 + 1) * OOD_I8_NR + c] = _mm_extract_epi32(l4, 1);
                    panel_l[(size_t)(p0 + 2) * OOD_I8_NR + c] = _mm_extract_epi32(l4, 2);
                    panel_l[(size_t)(p0 + 3) * OOD_I8_NR + c] = _mm_extract_epi32(l4, 3);
                }
                int32_t sh_sum = _mm512_reduce_add_epi32(vsh);
                int32_t sl_sum = _mm512_reduce_add_epi32(vsl);
                for (int p = k / 4; p < k4; p++) {
                    int k0 = 4 * p;
                    uint32_t qh = 0u, ql = 0u;
                    for (int b = 0; b < 4; b++) {
                        int kk = k0 + b;
                        float f = (kk < kc) ? ood_fp16_to_f32_scalar(brow[kk]) : 0.0f;
                        int ih = ood_round_clamp_i8((double)(f * inv_hi));
                        int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo));
                        sh_sum += ih; sl_sum += il;
                        qh |= ((uint32_t)(uint8_t)(int8_t)ih) << (8 * b);
                        ql |= ((uint32_t)(uint8_t)(int8_t)il) << (8 * b);
                    }
                    panel_h[(size_t)p * OOD_I8_NR + c] = (int32_t)qh;
                    panel_l[(size_t)p * OOD_I8_NR + c] = (int32_t)ql;
                }
                cs_hi[jj] = sh_sum * 128;
                cs_lo[jj] = sl_sum * 128;
            }
        }
        return;
    }
#endif

    for (int j = 0; j < nc_pad; j += OOD_I8_NR) {
        int32_t *panel_h = pb_hi + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        int32_t *panel_l = pb_lo + (size_t)(j / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
        for (int c = 0; c < OOD_I8_NR; c++) {
            int jj = j + c;
            if (jj >= nc) {
                for (int p = 0; p < k4; p++) {
                    panel_h[(size_t)p * OOD_I8_NR + c] = 0;
                    panel_l[(size_t)p * OOD_I8_NR + c] = 0;
                }
                continue;
            }
            int32_t sh_sum = 0, sl_sum = 0;
            for (int p = 0; p < k4; p++) {
                int k0 = 4 * p;
                uint32_t qh = 0u, ql = 0u;
                for (int b = 0; b < 4; b++) {
                    int kk = k0 + b;
                    float f = 0.0f;
                    if (kk < kc) {
                        uint16_t h = (transB == OOD_GEMM_TRANS) ? B[(size_t)jj * ldb + kk] : B[(size_t)kk * ldb + jj];
                        f = ood_fp16_to_f32_scalar(h);
                    }
                    int ih = ood_round_clamp_i8((double)(f * inv_hi));
                    int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo));
                    sh_sum += ih; sl_sum += il;
                    qh |= ((uint32_t)(uint8_t)(int8_t)ih) << (8 * b);
                    ql |= ((uint32_t)(uint8_t)(int8_t)il) << (8 * b);
                }
                panel_h[(size_t)p * OOD_I8_NR + c] = (int32_t)qh;
                panel_l[(size_t)p * OOD_I8_NR + c] = (int32_t)ql;
            }
            cs_hi[jj] = sh_sum * 128;
            cs_lo[jj] = sl_sum * 128;
        }
    }
}

/* Register-fused FP16 -> XOR-0x80 VNNI-packed A panel [mc x kc] directly into (pa_hi, pa_lo) */
static void ood_stream_pack_A_f16_i8(
    int mc, int kc, ood_gemm_trans_t transA,
    const uint16_t *A, int lda,
    int32_t *pa_hi, int32_t *pa_lo,
    float *out_sa_hi, float *out_sa_lo
) {
    int k_pad = (kc + 3) & ~3;
    int k4 = k_pad / 4;
    float amax = 0.0f;
#if defined(__AVX512F__) && defined(__F16C__)
    __m512 vmax = _mm512_setzero_ps();
    __m512i smask = _mm512_set1_epi32(0x7fffffff);
    if (transA == OOD_GEMM_NO_TRANS) {
        for (int i = 0; i < mc; i++) {
            const uint16_t *row = A + (size_t)i * lda;
            int k = 0;
            for (; k + 16 <= kc; k += 16) {
                __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + k)));
                vmax = _mm512_max_ps(vmax, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), smask)));
            }
            for (; k < kc; k++) { float a = ood_fp16_to_f32_scalar(row[k]); if (a < 0.0f) a = -a; if (a > amax) amax = a; }
        }
    } else {
        for (int k = 0; k < kc; k++) {
            const uint16_t *row = A + (size_t)k * lda;
            int i = 0;
            for (; i + 16 <= mc; i += 16) {
                __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + i)));
                vmax = _mm512_max_ps(vmax, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), smask)));
            }
            for (; i < mc; i++) { float a = ood_fp16_to_f32_scalar(row[i]); if (a < 0.0f) a = -a; if (a > amax) amax = a; }
        }
    }
    float vmx = _mm512_reduce_max_ps(vmax);
    if (vmx > amax) amax = vmx;
#else
    if (transA == OOD_GEMM_NO_TRANS) {
        for (int i = 0; i < mc; i++) {
            const uint16_t *row = A + (size_t)i * lda;
            for (int k = 0; k < kc; k++) { float a = ood_fp16_to_f32_scalar(row[k]); if (a < 0.0f) a = -a; if (a > amax) amax = a; }
        }
    } else {
        for (int k = 0; k < kc; k++) {
            const uint16_t *row = A + (size_t)k * lda;
            for (int i = 0; i < mc; i++) { float a = ood_fp16_to_f32_scalar(row[i]); if (a < 0.0f) a = -a; if (a > amax) amax = a; }
        }
    }
#endif

    int mc_pad = (mc + OOD_I8_MR - 1) & ~(OOD_I8_MR - 1);
    if (amax < 1e-12f) {
        size_t nwords = (size_t)mc_pad * (size_t)k4;
        for (size_t w = 0; w < nwords; w++) { pa_hi[w] = (int32_t)0x80808080u; pa_lo[w] = (int32_t)0x80808080u; }
        *out_sa_hi = 0.0f;
        *out_sa_lo = 0.0f;
        return;
    }

    float s_hi   = amax / 127.0f;
    float inv_hi = 127.0f / amax;
    float s_lo   = s_hi / 128.0f;
    float inv_lo = 128.0f / s_hi;
    *out_sa_hi = s_hi;
    *out_sa_lo = s_lo;

    for (int i = 0; i < mc; i += OOD_I8_MR) {
        int mr = (mc - i < OOD_I8_MR) ? (mc - i) : OOD_I8_MR;
        int32_t *dh = pa_hi + (size_t)(i / OOD_I8_MR) * (size_t)k4 * OOD_I8_MR;
        int32_t *dl = pa_lo + (size_t)(i / OOD_I8_MR) * (size_t)k4 * OOD_I8_MR;
#if defined(__AVX512F__) && defined(__F16C__)
        if (transA == OOD_GEMM_NO_TRANS) {
            __m512 vinv_hi = _mm512_set1_ps(inv_hi);
            __m512 vs_hi   = _mm512_set1_ps(s_hi);
            __m512 vinv_lo = _mm512_set1_ps(inv_lo);
            __m512 vmin_c  = _mm512_set1_ps(-127.0f);
            __m512 vmax_c  = _mm512_set1_ps(127.0f);
            __m128i vxor80 = _mm_set1_epi32((int)0x80808080u);
            for (int r = 0; r < mr; r++) {
                const uint16_t *arow = A + (size_t)(i + r) * lda;
                int k = 0;
                for (; k + 16 <= kc; k += 16) {
                    int p0 = k / 4;
                    __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(arow + k)));
                    __m512i qhi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, vinv_hi), vmin_c), vmax_c));
                    __m128i b4 = _mm_xor_si128(_mm512_cvtepi32_epi8(qhi), vxor80);
                    dh[(size_t)(p0 + 0) * OOD_I8_MR + r] = _mm_cvtsi128_si32(b4);
                    dh[(size_t)(p0 + 1) * OOD_I8_MR + r] = _mm_extract_epi32(b4, 1);
                    dh[(size_t)(p0 + 2) * OOD_I8_MR + r] = _mm_extract_epi32(b4, 2);
                    dh[(size_t)(p0 + 3) * OOD_I8_MR + r] = _mm_extract_epi32(b4, 3);
                    __m512 rem = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(qhi), vs_hi, v);
                    __m512i qli = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(rem, vinv_lo), vmin_c), vmax_c));
                    __m128i l4 = _mm_xor_si128(_mm512_cvtepi32_epi8(qli), vxor80);
                    dl[(size_t)(p0 + 0) * OOD_I8_MR + r] = _mm_cvtsi128_si32(l4);
                    dl[(size_t)(p0 + 1) * OOD_I8_MR + r] = _mm_extract_epi32(l4, 1);
                    dl[(size_t)(p0 + 2) * OOD_I8_MR + r] = _mm_extract_epi32(l4, 2);
                    dl[(size_t)(p0 + 3) * OOD_I8_MR + r] = _mm_extract_epi32(l4, 3);
                }
                for (int p = k / 4; p < k4; p++) {
                    int k0 = 4 * p;
                    uint32_t qh = 0u, ql = 0u;
                    for (int b = 0; b < 4; b++) {
                        int kk = k0 + b;
                        if (kk < kc) {
                            float f = ood_fp16_to_f32_scalar(arow[kk]);
                            int ih = ood_round_clamp_i8((double)(f * inv_hi));
                            int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo));
                            qh |= ((uint32_t)(uint8_t)((int8_t)ih ^ (int8_t)0x80)) << (8 * b);
                            ql |= ((uint32_t)(uint8_t)((int8_t)il ^ (int8_t)0x80)) << (8 * b);
                        } else {
                            qh |= 0x80u << (8 * b); ql |= 0x80u << (8 * b);
                        }
                    }
                    dh[(size_t)p * OOD_I8_MR + r] = (int32_t)qh;
                    dl[(size_t)p * OOD_I8_MR + r] = (int32_t)ql;
                }
            }
            if (mr < OOD_I8_MR) {
                for (int p = 0; p < k4; p++) {
                    for (int r = mr; r < OOD_I8_MR; r++) {
                        dh[(size_t)p * OOD_I8_MR + r] = (int32_t)0x80808080u;
                        dl[(size_t)p * OOD_I8_MR + r] = (int32_t)0x80808080u;
                    }
                }
            }
            continue;
        } else if (transA == OOD_GEMM_TRANS && mr == OOD_I8_MR) {
            __m256 vinv_hi = _mm256_set1_ps(inv_hi);
            __m256 vs_hi   = _mm256_set1_ps(s_hi);
            __m256 vinv_lo = _mm256_set1_ps(inv_lo);
            __m256 vmin_c  = _mm256_set1_ps(-127.0f);
            __m256 vmax_c  = _mm256_set1_ps(127.0f);
            __m256i vmask8 = _mm256_set1_epi32(0xFF);
            __m256i vxor80 = _mm256_set1_epi32((int)0x80808080u);
            for (int p = 0; p < k4; p++) {
                int k0 = 4 * p;
                __m256 f0 = (k0 + 0 < kc) ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(A + (size_t)(k0 + 0) * lda + i))) : _mm256_setzero_ps();
                __m256 f1 = (k0 + 1 < kc) ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(A + (size_t)(k0 + 1) * lda + i))) : _mm256_setzero_ps();
                __m256 f2 = (k0 + 2 < kc) ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(A + (size_t)(k0 + 2) * lda + i))) : _mm256_setzero_ps();
                __m256 f3 = (k0 + 3 < kc) ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(A + (size_t)(k0 + 3) * lda + i))) : _mm256_setzero_ps();
                __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f0, vinv_hi), vmin_c), vmax_c));
                __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f1, vinv_hi), vmin_c), vmax_c));
                __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f2, vinv_hi), vmin_c), vmax_c));
                __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f3, vinv_hi), vmin_c), vmax_c));
                __m256i qh = _mm256_xor_si256(_mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(q0, vmask8), _mm256_slli_epi32(_mm256_and_si256(q1, vmask8), 8)),
                    _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(q2, vmask8), 16), _mm256_slli_epi32(_mm256_and_si256(q3, vmask8), 24))), vxor80);
                _mm256_storeu_si256((__m256i *)(dh + (size_t)p * OOD_I8_MR), qh);
                __m256i l0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(q0), vs_hi, f0), vinv_lo), vmin_c), vmax_c));
                __m256i l1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(q1), vs_hi, f1), vinv_lo), vmin_c), vmax_c));
                __m256i l2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(q2), vs_hi, f2), vinv_lo), vmin_c), vmax_c));
                __m256i l3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(q3), vs_hi, f3), vinv_lo), vmin_c), vmax_c));
                __m256i ql = _mm256_xor_si256(_mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(l0, vmask8), _mm256_slli_epi32(_mm256_and_si256(l1, vmask8), 8)),
                    _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(l2, vmask8), 16), _mm256_slli_epi32(_mm256_and_si256(l3, vmask8), 24))), vxor80);
                _mm256_storeu_si256((__m256i *)(dl + (size_t)p * OOD_I8_MR), ql);
            }
            continue;
        }
#endif
        for (int p = 0; p < k4; p++) {
            int k0 = 4 * p;
            for (int r = 0; r < mr; r++) {
                uint32_t qh = 0u, ql = 0u;
                for (int b = 0; b < 4; b++) {
                    int kk = k0 + b;
                    if (kk < kc) {
                        uint16_t h = (transA == OOD_GEMM_NO_TRANS) ? A[(size_t)(i + r) * lda + kk] : A[(size_t)kk * lda + (i + r)];
                        float f = ood_fp16_to_f32_scalar(h);
                        int ih = ood_round_clamp_i8((double)(f * inv_hi));
                        int il = ood_round_clamp_i8((double)((f - (float)ih * s_hi) * inv_lo));
                        qh |= ((uint32_t)(uint8_t)((int8_t)ih ^ (int8_t)0x80)) << (8 * b);
                        ql |= ((uint32_t)(uint8_t)((int8_t)il ^ (int8_t)0x80)) << (8 * b);
                    } else {
                        qh |= 0x80u << (8 * b); ql |= 0x80u << (8 * b);
                    }
                }
                dh[r] = (int32_t)qh; dl[r] = (int32_t)ql;
            }
            for (int r = mr; r < OOD_I8_MR; r++) {
                dh[r] = (int32_t)0x80808080u; dl[r] = (int32_t)0x80808080u;
            }
            dh += OOD_I8_MR; dl += OOD_I8_MR;
        }
    }
}

typedef struct {
    ood_gemm_trans_t transA, transB;
    int M, N, K;
    float alpha, beta;
    const void *A; int lda;
    const void *B; int ldb;
    float *C; int ldc;
    int nc_step;
    int dual;
    int is_f16;
} ood_si8_stream_ctx_t;

static void ood_si8_stream_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    const ood_si8_stream_ctx_t *g = (const ood_si8_stream_ctx_t *)vctx;
    ood_si8_tls_t *tls = ood_si8_get_tls();
    if (!tls) return;

    for (size_t tj = begin; tj < end; tj++) {
        int j0 = (int)tj * g->nc_step;
        int nc = (g->N - j0 < g->nc_step) ? (g->N - j0) : g->nc_step;
        for (int k0 = 0; k0 < g->K; k0 += OOD_SI8_KC) {
            int kc = (g->K - k0 < OOD_SI8_KC) ? (g->K - k0) : OOD_SI8_KC;
            int k4 = ((kc + 3) & ~3) / 4;
            float k_beta = (k0 == 0) ? g->beta : 1.0f;

            float sb_hi = 0.0f, sb_lo = 0.0f;
            if (!g->is_f16) {
                const float *Bf = (const float *)g->B;
                const float *Bsub = (g->transB == OOD_GEMM_NO_TRANS)
                    ? (Bf + (size_t)k0 * g->ldb + j0)
                    : (Bf + (size_t)j0 * g->ldb + k0);
                ood_stream_pack_B_f32_i8(kc, nc, g->transB, Bsub, g->ldb, g->dual,
                                         tls->pb_hi, tls->pb_lo, tls->cs_hi, tls->cs_lo,
                                         &sb_hi, &sb_lo);
            } else {
                const uint16_t *Bh = (const uint16_t *)g->B;
                const uint16_t *Bsub = (g->transB == OOD_GEMM_NO_TRANS)
                    ? (Bh + (size_t)k0 * g->ldb + j0)
                    : (Bh + (size_t)j0 * g->ldb + k0);
                ood_stream_pack_B_f16_i8(kc, nc, g->transB, Bsub, g->ldb,
                                         tls->pb_hi, tls->pb_lo, tls->cs_hi, tls->cs_lo,
                                         &sb_hi, &sb_lo);
            }

            for (int i0 = 0; i0 < g->M; i0 += OOD_SI8_MC) {
                int mc = (g->M - i0 < OOD_SI8_MC) ? (g->M - i0) : OOD_SI8_MC;
                float sa_hi = 0.0f, sa_lo = 0.0f;
                if (!g->is_f16) {
                    const float *Af = (const float *)g->A;
                    const float *Asub = (g->transA == OOD_GEMM_NO_TRANS)
                        ? (Af + (size_t)i0 * g->lda + k0)
                        : (Af + (size_t)k0 * g->lda + i0);
                    ood_stream_pack_A_f32_i8(mc, kc, g->transA, Asub, g->lda, g->dual,
                                             tls->pa_hi, tls->pa_lo, &sa_hi, &sa_lo);
                } else {
                    const uint16_t *Ah = (const uint16_t *)g->A;
                    const uint16_t *Asub = (g->transA == OOD_GEMM_NO_TRANS)
                        ? (Ah + (size_t)i0 * g->lda + k0)
                        : (Ah + (size_t)k0 * g->lda + i0);
                    ood_stream_pack_A_f16_i8(mc, kc, g->transA, Asub, g->lda,
                                             tls->pa_hi, tls->pa_lo, &sa_hi, &sa_lo);
                }
                float s_hh = sa_hi * sb_hi * g->alpha;
                float s_hl = sa_hi * sb_lo * g->alpha;

                for (int jr = 0; jr < nc; jr += OOD_I8_NR) {
                    int nr = (nc - jr < OOD_I8_NR) ? (nc - jr) : OOD_I8_NR;
                    size_t b_off = (size_t)(jr / OOD_I8_NR) * (size_t)k4 * OOD_I8_NR;
                    const int32_t *pb_h = tls->pb_hi + b_off;
                    const int32_t *pb_l = tls->pb_lo + b_off;
                    const int32_t *cs_h = tls->cs_hi + jr;
                    const int32_t *cs_l = tls->cs_lo + jr;
                    for (int ir = 0; ir < mc; ir += OOD_I8_MR) {
                        int mr = (mc - ir < OOD_I8_MR) ? (mc - ir) : OOD_I8_MR;
                        size_t a_off = (size_t)(ir / OOD_I8_MR) * (size_t)k4 * OOD_I8_MR;
                        float *cptr = g->C + (size_t)(i0 + ir) * g->ldc + (j0 + jr);
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
                        if (!g->dual) {
                            uk_vnni_i8_f32_8x32(k4, tls->pa_hi + a_off, pb_h, cs_h,
                                               s_hh, k_beta, NULL, NULL, cptr, g->ldc, mr, nr);
                        } else {
                            uk_dual_i8_fused_f32_8x32(k4, tls->pa_hi + a_off, tls->pa_lo + a_off,
                                                      pb_h, pb_l, cs_h, cs_l,
                                                      s_hh, s_hl, k_beta, cptr, g->ldc, mr, nr);
                        }
#elif defined(__AVX2__)
                        if (!g->dual) {
                            uk_avx2_i8_f32_8x32(k4, tls->pa_hi + a_off, pb_h, cs_h,
                                                s_hh, k_beta, NULL, NULL, cptr, g->ldc, mr, nr);
                        } else {
                            uk_avx2_dual_i8_f32_8x32(k4, tls->pa_hi + a_off, tls->pa_lo + a_off,
                                                     pb_h, pb_l, cs_h, cs_l,
                                                     s_hh, s_hl, k_beta, cptr, g->ldc, mr, nr);
                        }
#elif defined(__aarch64__)
                        uk_arm64_i8_f32_8x32(k4, g->dual, tls->pa_hi + a_off, tls->pa_lo + a_off,
                                             pb_h, pb_l, cs_h, cs_l,
                                             s_hh, s_hl, k_beta, NULL, NULL, cptr, g->ldc, mr, nr);
#else
                        for (int r = 0; r < mr; r++) {
                            for (int c = 0; c < nr; c++) {
                                int32_t acc_hh = -cs_h[c], acc_hl = 0;
                                const int32_t *pah = tls->pa_hi + a_off;
                                const int32_t *pal = tls->pa_lo + a_off;
                                const int32_t *pbh = pb_h, *pbl = pb_l;
                                for (int p = 0; p < k4; p++) {
                                    uint32_t ah = (uint32_t)pah[r], bh = (uint32_t)pbh[c];
                                    for (int b = 0; b < 4; b++) {
                                        uint8_t uah = (uint8_t)(ah >> (8 * b));
                                        int8_t  sbh = (int8_t)(bh >> (8 * b));
                                        acc_hh += (int32_t)uah * (int32_t)sbh;
                                        if (g->dual) {
                                            uint8_t ual = (uint8_t)((uint32_t)pal[r] >> (8 * b));
                                            int8_t  sbl = (int8_t)((uint32_t)pbl[c] >> (8 * b));
                                            acc_hl += (int32_t)ual * (int32_t)sbh + (int32_t)uah * (int32_t)sbl;
                                        }
                                    }
                                    pah += OOD_I8_MR; pbh += OOD_I8_NR;
                                    if (g->dual) { pal += OOD_I8_MR; pbl += OOD_I8_NR; }
                                }
                                float val = g->dual
                                    ? ((float)acc_hh * s_hh + (float)(acc_hl - cs_h[c] - cs_l[c]) * s_hl)
                                    : ((float)acc_hh * s_hh);
                                if (k_beta != 0.0f) val += k_beta * cptr[(size_t)r * g->ldc + c];
                                cptr[(size_t)r * g->ldc + c] = val;
                            }
                        }
#endif
                    }
                }
            }
        }
    }
}

static inline int ood_has_hw_i8_dot(void) {
#if (defined(__AVX512VNNI__) && defined(__AVX512F__)) || defined(__AVXVNNI__) || \
    (defined(__aarch64__) && (defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_DOTPROD)))
    return 1;
#elif defined(__aarch64__) && defined(__linux__)
    return (ood_arm64_runtime_caps() & (OOD_ARM_CAP_I8MM | OOD_ARM_CAP_DOTPROD)) ? 1 : 0;
#else
    return 0;
#endif
}

static void ood_gemm_stream_dispatch(
    ood_cpu_pool_t *pool,
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha, const void *A, int lda, const void *B, int ldb,
    float beta, float *C, int ldc,
    int dual, int is_f16
) {
    if (M <= 0 || N <= 0) return;
    /* Anti-regression: 3-term Dual-INT8 (Ah*Bh + Al*Bh + Ah*Bl) without hardware VNNI/DotProd/I8MM
     * is physically capped at ~1/3 of native FP32 FMA throughput while also having lower precision.
     * Route Dual-INT8 directly to exact native FP32 / FP16 on non-VNNI CPUs (unless forced). */
    if (dual && !ood_has_hw_i8_dot()) {
        const char *fe = getenv("OOD_FORCE_EMULATED_DUAL_I8");
        if (!fe || fe[0] != '1') {
            if (is_f16) {
                ood_gemm_f16_native(pool, transA, transB, M, N, K, alpha,
                                    (const uint16_t *)A, lda, (const uint16_t *)B, ldb, beta, C, ldc);
            } else {
                ood_gemm_f32(pool, transA, transB, M, N, K, alpha,
                             (const float *)A, lda, (const float *)B, ldb, beta, C, ldc);
            }
            return;
        }
    }
    if (K <= 0 || alpha == 0.0f) {
        for (int i = 0; i < M; i++) {
            float *cr = C + (size_t)i * ldc;
            if (beta == 0.0f) memset(cr, 0, (size_t)N * sizeof(float));
            else if (beta != 1.0f) for (int j = 0; j < N; j++) cr[j] *= beta;
        }
        return;
    }
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;
    int nc_step = OOD_SI8_NC;
    if (nt > 1u && N < (int)nt * OOD_SI8_NC) {
        int fair = (N + (int)nt - 1) / (int)nt;
        fair = (fair + 31) & ~31;
        if (fair < 64) fair = 64;
        if (fair > OOD_SI8_NC) fair = OOD_SI8_NC;
        nc_step = fair;
    }
    size_t n_ntiles = (size_t)((N + nc_step - 1) / nc_step);
    ood_si8_stream_ctx_t ctx = {
        .transA = transA, .transB = transB,
        .M = M, .N = N, .K = K,
        .alpha = alpha, .beta = beta,
        .A = A, .lda = lda, .B = B, .ldb = ldb, .C = C, .ldc = ldc,
        .nc_step = nc_step, .dual = dual, .is_f16 = is_f16
    };
    if (pool && nt >= 2u && n_ntiles >= 2u) {
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STATIC, .grain_size = 1, .expected_skew = 0 };
        ood_cpu_parallel_for(pool, n_ntiles, &dopts, ood_si8_stream_worker, &ctx);
    } else {
        ood_si8_stream_worker(0, 0, n_ntiles, &ctx);
    }
}

void ood_gemm_f32_dual_i8_stream(
    ood_cpu_pool_t *pool,
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc,
    int dual
) {
    ood_gemm_stream_dispatch(pool, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, dual, 0);
}

/* =========================================================================
 * Native FP16 Streaming GEMM Pipeline (Zero-Quantization, K-Chunked FP32 Acc)
 *
 * Used automatically by ood_gemm_f16() on devices without native INT8 dot
 * product (e.g. ARMv8.2-FP16 without i8mm/dotprod, AVX-512-FP16 without VNNI,
 * AVX2+F16C, or generic NEON/scalar CPUs), eliminating both quantization
 * overhead and the scalar Dual-INT8 fallback.
 * Reuses ood_si8_tls_t's 64B-aligned pa_hi (16 KB) & pb_hi (64 KB) panels.
 * ========================================================================= */
#define OOD_F16_MC   64
#define OOD_F16_KC   128
#define OOD_F16_NC   256
#define OOD_F16_MR   8
#define OOD_F16_NR   32
#define OOD_F16_KSUB 32

#if defined(__SSE2__) || defined(__AVX2__) || defined(__AVX512F__)
static inline void ood_transpose_8x8_u16_store(
    const uint16_t *r0, const uint16_t *r1, const uint16_t *r2, const uint16_t *r3,
    const uint16_t *r4, const uint16_t *r5, const uint16_t *r6, const uint16_t *r7,
    uint16_t *dst, size_t dst_stride
) {
    __m128i x0 = _mm_loadu_si128((const __m128i *)r0);
    __m128i x1 = _mm_loadu_si128((const __m128i *)r1);
    __m128i x2 = _mm_loadu_si128((const __m128i *)r2);
    __m128i x3 = _mm_loadu_si128((const __m128i *)r3);
    __m128i x4 = _mm_loadu_si128((const __m128i *)r4);
    __m128i x5 = _mm_loadu_si128((const __m128i *)r5);
    __m128i x6 = _mm_loadu_si128((const __m128i *)r6);
    __m128i x7 = _mm_loadu_si128((const __m128i *)r7);
    __m128i a0 = _mm_unpacklo_epi16(x0, x1), a1 = _mm_unpackhi_epi16(x0, x1);
    __m128i a2 = _mm_unpacklo_epi16(x2, x3), a3 = _mm_unpackhi_epi16(x2, x3);
    __m128i a4 = _mm_unpacklo_epi16(x4, x5), a5 = _mm_unpackhi_epi16(x4, x5);
    __m128i a6 = _mm_unpacklo_epi16(x6, x7), a7 = _mm_unpackhi_epi16(x6, x7);
    __m128i b0 = _mm_unpacklo_epi32(a0, a2), b1 = _mm_unpackhi_epi32(a0, a2);
    __m128i b2 = _mm_unpacklo_epi32(a1, a3), b3 = _mm_unpackhi_epi32(a1, a3);
    __m128i b4 = _mm_unpacklo_epi32(a4, a6), b5 = _mm_unpackhi_epi32(a4, a6);
    __m128i b6 = _mm_unpacklo_epi32(a5, a7), b7 = _mm_unpackhi_epi32(a5, a7);
    _mm_storeu_si128((__m128i *)(dst + 0 * dst_stride), _mm_unpacklo_epi64(b0, b4));
    _mm_storeu_si128((__m128i *)(dst + 1 * dst_stride), _mm_unpackhi_epi64(b0, b4));
    _mm_storeu_si128((__m128i *)(dst + 2 * dst_stride), _mm_unpacklo_epi64(b1, b5));
    _mm_storeu_si128((__m128i *)(dst + 3 * dst_stride), _mm_unpackhi_epi64(b1, b5));
    _mm_storeu_si128((__m128i *)(dst + 4 * dst_stride), _mm_unpacklo_epi64(b2, b6));
    _mm_storeu_si128((__m128i *)(dst + 5 * dst_stride), _mm_unpackhi_epi64(b2, b6));
    _mm_storeu_si128((__m128i *)(dst + 6 * dst_stride), _mm_unpacklo_epi64(b3, b7));
    _mm_storeu_si128((__m128i *)(dst + 7 * dst_stride), _mm_unpackhi_epi64(b3, b7));
}
#elif defined(__aarch64__)
static inline void ood_transpose_8x8_u16_store(
    const uint16_t *r0, const uint16_t *r1, const uint16_t *r2, const uint16_t *r3,
    const uint16_t *r4, const uint16_t *r5, const uint16_t *r6, const uint16_t *r7,
    uint16_t *dst, size_t dst_stride
) {
    uint16x8_t x0 = vld1q_u16(r0), x1 = vld1q_u16(r1);
    uint16x8_t x2 = vld1q_u16(r2), x3 = vld1q_u16(r3);
    uint16x8_t x4 = vld1q_u16(r4), x5 = vld1q_u16(r5);
    uint16x8_t x6 = vld1q_u16(r6), x7 = vld1q_u16(r7);
    uint32x4_t a0 = vreinterpretq_u32_u16(vtrn1q_u16(x0, x1));
    uint32x4_t a1 = vreinterpretq_u32_u16(vtrn2q_u16(x0, x1));
    uint32x4_t a2 = vreinterpretq_u32_u16(vtrn1q_u16(x2, x3));
    uint32x4_t a3 = vreinterpretq_u32_u16(vtrn2q_u16(x2, x3));
    uint32x4_t a4 = vreinterpretq_u32_u16(vtrn1q_u16(x4, x5));
    uint32x4_t a5 = vreinterpretq_u32_u16(vtrn2q_u16(x4, x5));
    uint32x4_t a6 = vreinterpretq_u32_u16(vtrn1q_u16(x6, x7));
    uint32x4_t a7 = vreinterpretq_u32_u16(vtrn2q_u16(x6, x7));
    uint64x2_t b0 = vreinterpretq_u64_u32(vtrn1q_u32(a0, a2));
    uint64x2_t b1 = vreinterpretq_u64_u32(vtrn1q_u32(a1, a3));
    uint64x2_t b2 = vreinterpretq_u64_u32(vtrn2q_u32(a0, a2));
    uint64x2_t b3 = vreinterpretq_u64_u32(vtrn2q_u32(a1, a3));
    uint64x2_t b4 = vreinterpretq_u64_u32(vtrn1q_u32(a4, a6));
    uint64x2_t b5 = vreinterpretq_u64_u32(vtrn1q_u32(a5, a7));
    uint64x2_t b6 = vreinterpretq_u64_u32(vtrn2q_u32(a4, a6));
    uint64x2_t b7 = vreinterpretq_u64_u32(vtrn2q_u32(a5, a7));
    vst1q_u16(dst + 0 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(b0, b4)));
    vst1q_u16(dst + 1 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(b1, b5)));
    vst1q_u16(dst + 2 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(b2, b6)));
    vst1q_u16(dst + 3 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(b3, b7)));
    vst1q_u16(dst + 4 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(b0, b4)));
    vst1q_u16(dst + 5 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(b1, b5)));
    vst1q_u16(dst + 6 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(b2, b6)));
    vst1q_u16(dst + 7 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(b3, b7)));
}
#endif

static void ood_stream_pack_B_f16_native(
    int kc, int nc, ood_gemm_trans_t transB,
    const uint16_t *B, int ldb,
    uint16_t *pb
) {
    for (int jr = 0; jr < nc; jr += OOD_F16_NR) {
        int nr = (nc - jr < OOD_F16_NR) ? (nc - jr) : OOD_F16_NR;
        uint16_t *dst = pb + (size_t)(jr / OOD_F16_NR) * (size_t)kc * OOD_F16_NR;
        if (transB == OOD_GEMM_NO_TRANS) {
            for (int k = 0; k < kc; k++) {
                const uint16_t *brow = B + (size_t)k * ldb + jr;
                memcpy(dst, brow, (size_t)nr * sizeof(uint16_t));
                if (nr < OOD_F16_NR) memset(dst + nr, 0, (size_t)(OOD_F16_NR - nr) * sizeof(uint16_t));
                dst += OOD_F16_NR;
            }
        } else {
            int k = 0;
#if defined(__SSE2__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__aarch64__)
            if (nr == OOD_F16_NR) {
                for (; k + 8 <= kc; k += 8) {
                    for (int c0 = 0; c0 < OOD_F16_NR; c0 += 8) {
                        const uint16_t *b0 = B + (size_t)(jr + c0 + 0) * ldb + k;
                        const uint16_t *b1 = B + (size_t)(jr + c0 + 1) * ldb + k;
                        const uint16_t *b2 = B + (size_t)(jr + c0 + 2) * ldb + k;
                        const uint16_t *b3 = B + (size_t)(jr + c0 + 3) * ldb + k;
                        const uint16_t *b4 = B + (size_t)(jr + c0 + 4) * ldb + k;
                        const uint16_t *b5 = B + (size_t)(jr + c0 + 5) * ldb + k;
                        const uint16_t *b6 = B + (size_t)(jr + c0 + 6) * ldb + k;
                        const uint16_t *b7 = B + (size_t)(jr + c0 + 7) * ldb + k;
                        ood_transpose_8x8_u16_store(b0, b1, b2, b3, b4, b5, b6, b7,
                                                    dst + c0, OOD_F16_NR);
                    }
                    dst += 8 * OOD_F16_NR;
                }
            }
#endif
            for (; k < kc; k++) {
                for (int c = 0; c < nr; c++) {
                    dst[c] = B[(size_t)(jr + c) * ldb + k];
                }
                for (int c = nr; c < OOD_F16_NR; c++) dst[c] = 0u;
                dst += OOD_F16_NR;
            }
        }
    }
}

static void ood_stream_pack_A_f16_native(
    int mc, int kc, ood_gemm_trans_t transA,
    const uint16_t *A, int lda,
    uint16_t *pa
) {
    for (int ir = 0; ir < mc; ir += OOD_F16_MR) {
        int mr = (mc - ir < OOD_F16_MR) ? (mc - ir) : OOD_F16_MR;
        uint16_t *dst = pa + (size_t)(ir / OOD_F16_MR) * (size_t)kc * OOD_F16_MR;
        if (transA == OOD_GEMM_TRANS) {
            for (int k = 0; k < kc; k++) {
                const uint16_t *arow = A + (size_t)k * lda + ir;
                memcpy(dst, arow, (size_t)mr * sizeof(uint16_t));
                if (mr < OOD_F16_MR) memset(dst + mr, 0, (size_t)(OOD_F16_MR - mr) * sizeof(uint16_t));
                dst += OOD_F16_MR;
            }
        } else {
            int k = 0;
#if defined(__SSE2__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__aarch64__)
            if (mr == OOD_F16_MR) {
                const uint16_t *a0 = A + (size_t)(ir + 0) * lda;
                const uint16_t *a1 = A + (size_t)(ir + 1) * lda;
                const uint16_t *a2 = A + (size_t)(ir + 2) * lda;
                const uint16_t *a3 = A + (size_t)(ir + 3) * lda;
                const uint16_t *a4 = A + (size_t)(ir + 4) * lda;
                const uint16_t *a5 = A + (size_t)(ir + 5) * lda;
                const uint16_t *a6 = A + (size_t)(ir + 6) * lda;
                const uint16_t *a7 = A + (size_t)(ir + 7) * lda;
                for (; k + 8 <= kc; k += 8) {
                    ood_transpose_8x8_u16_store(a0 + k, a1 + k, a2 + k, a3 + k,
                                                a4 + k, a5 + k, a6 + k, a7 + k,
                                                dst, OOD_F16_MR);
                    dst += 8 * OOD_F16_MR;
                }
            }
#endif
            for (; k < kc; k++) {
                for (int r = 0; r < mr; r++) {
                    dst[r] = A[(size_t)(ir + r) * lda + k];
                }
                for (int r = mr; r < OOD_F16_MR; r++) dst[r] = 0u;
                dst += OOD_F16_MR;
            }
        }
    }
}

static inline void uk_f16_native_f32_8x32(
    int kc,
    const uint16_t *pa,
    const uint16_t *pb,
    float alpha, float beta,
    float *C, int ldc,
    int mr, int nr
) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    /* ARMv8.2-FP16: 8x16 native vfmaq_laneq_f16 (2x FP32 throughput, 16+3 NEON regs)
     * with K_sub=32 chunked FP32 accumulation to prevent FP16 overflow/truncation. */
    float32x4_t valpha = vdupq_n_f32(alpha);
    float32x4_t vbeta  = vdupq_n_f32(beta);
    for (int c0 = 0; c0 < nr; c0 += 16) {
        _Alignas(16) float acc_f32[8][16];
        memset(acc_f32, 0, sizeof(acc_f32));
        for (int p0 = 0; p0 < kc; p0 += OOD_F16_KSUB) {
            int p_end = (p0 + OOD_F16_KSUB < kc) ? (p0 + OOD_F16_KSUB) : kc;
            float16x8_t h00 = vdupq_n_f16((float16_t)0.0f), h01 = vdupq_n_f16((float16_t)0.0f);
            float16x8_t h10 = vdupq_n_f16((float16_t)0.0f), h11 = vdupq_n_f16((float16_t)0.0f);
            float16x8_t h20 = vdupq_n_f16((float16_t)0.0f), h21 = vdupq_n_f16((float16_t)0.0f);
            float16x8_t h30 = vdupq_n_f16((float16_t)0.0f), h31 = vdupq_n_f16((float16_t)0.0f);
            float16x8_t h40 = vdupq_n_f16((float16_t)0.0f), h41 = vdupq_n_f16((float16_t)0.0f);
            float16x8_t h50 = vdupq_n_f16((float16_t)0.0f), h51 = vdupq_n_f16((float16_t)0.0f);
            float16x8_t h60 = vdupq_n_f16((float16_t)0.0f), h61 = vdupq_n_f16((float16_t)0.0f);
            float16x8_t h70 = vdupq_n_f16((float16_t)0.0f), h71 = vdupq_n_f16((float16_t)0.0f);
            const float16_t *pa_p = (const float16_t *)pa + (size_t)p0 * OOD_F16_MR;
            const float16_t *pb_p = (const float16_t *)pb + (size_t)p0 * OOD_F16_NR + c0;
            for (int p = p0; p < p_end; p++) {
                float16x8_t a0 = vld1q_f16(pa_p);
                float16x8_t b0 = vld1q_f16(pb_p);
                float16x8_t b1 = vld1q_f16(pb_p + 8);
                h00 = vfmaq_laneq_f16(h00, b0, a0, 0); h01 = vfmaq_laneq_f16(h01, b1, a0, 0);
                h10 = vfmaq_laneq_f16(h10, b0, a0, 1); h11 = vfmaq_laneq_f16(h11, b1, a0, 1);
                h20 = vfmaq_laneq_f16(h20, b0, a0, 2); h21 = vfmaq_laneq_f16(h21, b1, a0, 2);
                h30 = vfmaq_laneq_f16(h30, b0, a0, 3); h31 = vfmaq_laneq_f16(h31, b1, a0, 3);
                h40 = vfmaq_laneq_f16(h40, b0, a0, 4); h41 = vfmaq_laneq_f16(h41, b1, a0, 4);
                h50 = vfmaq_laneq_f16(h50, b0, a0, 5); h51 = vfmaq_laneq_f16(h51, b1, a0, 5);
                h60 = vfmaq_laneq_f16(h60, b0, a0, 6); h61 = vfmaq_laneq_f16(h61, b1, a0, 6);
                h70 = vfmaq_laneq_f16(h70, b0, a0, 7); h71 = vfmaq_laneq_f16(h71, b1, a0, 7);
                pa_p += OOD_F16_MR;
                pb_p += OOD_F16_NR;
            }
            #define OOD_ARM_F16_ACC(R, H0, H1) do { \
                float *ar_ = acc_f32[R]; \
                vst1q_f32(ar_ +  0, vaddq_f32(vld1q_f32(ar_ +  0), vcvt_f32_f16(vget_low_f16(H0)))); \
                vst1q_f32(ar_ +  4, vaddq_f32(vld1q_f32(ar_ +  4), vcvt_high_f32_f16(H0))); \
                vst1q_f32(ar_ +  8, vaddq_f32(vld1q_f32(ar_ +  8), vcvt_f32_f16(vget_low_f16(H1)))); \
                vst1q_f32(ar_ + 12, vaddq_f32(vld1q_f32(ar_ + 12), vcvt_high_f32_f16(H1))); \
            } while (0)
            OOD_ARM_F16_ACC(0, h00, h01); OOD_ARM_F16_ACC(1, h10, h11);
            OOD_ARM_F16_ACC(2, h20, h21); OOD_ARM_F16_ACC(3, h30, h31);
            OOD_ARM_F16_ACC(4, h40, h41); OOD_ARM_F16_ACC(5, h50, h51);
            OOD_ARM_F16_ACC(6, h60, h61); OOD_ARM_F16_ACC(7, h70, h71);
            #undef OOD_ARM_F16_ACC
        }
        int rem = nr - c0;
        if (rem >= 16) {
            for (int r = 0; r < mr; r++) {
                float *cr = C + (size_t)r * ldc + c0;
                float32x4_t r0 = vmulq_f32(vld1q_f32(acc_f32[r] +  0), valpha);
                float32x4_t r1 = vmulq_f32(vld1q_f32(acc_f32[r] +  4), valpha);
                float32x4_t r2 = vmulq_f32(vld1q_f32(acc_f32[r] +  8), valpha);
                float32x4_t r3 = vmulq_f32(vld1q_f32(acc_f32[r] + 12), valpha);
                if (beta != 0.0f) {
                    r0 = vfmaq_f32(r0, vbeta, vld1q_f32(cr +  0));
                    r1 = vfmaq_f32(r1, vbeta, vld1q_f32(cr +  4));
                    r2 = vfmaq_f32(r2, vbeta, vld1q_f32(cr +  8));
                    r3 = vfmaq_f32(r3, vbeta, vld1q_f32(cr + 12));
                }
                vst1q_f32(cr +  0, r0);
                vst1q_f32(cr +  4, r1);
                vst1q_f32(cr +  8, r2);
                vst1q_f32(cr + 12, r3);
            }
        } else {
            for (int r = 0; r < mr; r++) {
                float *cr = C + (size_t)r * ldc + c0;
                for (int c = 0; c < rem; c++) {
                    float val = acc_f32[r][c] * alpha;
                    cr[c] = (beta == 0.0f) ? val : (beta * cr[c] + val);
                }
            }
        }
    }
#elif defined(__AVX512FP16__)
    /* x86 AVX-512-FP16: 8x32 native _mm512_fmadd_ph (32 FMAs/inst) + K_sub=32 FP32 acc.
     * 16 scalar ZMM FP32 accumulators + 8 ZMM FP16 accumulators + 2 temps = 26/32 ZMM (zero spills, zero rep stos). */
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
    __m512 a40 = _mm512_setzero_ps(), a41 = _mm512_setzero_ps();
    __m512 a50 = _mm512_setzero_ps(), a51 = _mm512_setzero_ps();
    __m512 a60 = _mm512_setzero_ps(), a61 = _mm512_setzero_ps();
    __m512 a70 = _mm512_setzero_ps(), a71 = _mm512_setzero_ps();
    for (int p0 = 0; p0 < kc; p0 += OOD_F16_KSUB) {
        int p_end = (p0 + OOD_F16_KSUB < kc) ? (p0 + OOD_F16_KSUB) : kc;
        __m512h h0 = _mm512_setzero_ph(), h1 = _mm512_setzero_ph();
        __m512h h2 = _mm512_setzero_ph(), h3 = _mm512_setzero_ph();
        __m512h h4 = _mm512_setzero_ph(), h5 = _mm512_setzero_ph();
        __m512h h6 = _mm512_setzero_ph(), h7 = _mm512_setzero_ph();
        const _Float16 *pa_p = (const _Float16 *)pa + (size_t)p0 * OOD_F16_MR;
        const _Float16 *pb_p = (const _Float16 *)pb + (size_t)p0 * OOD_F16_NR;
        for (int p = p0; p < p_end; p++) {
            __m512h bv = _mm512_loadu_ph(pb_p);
            h0 = _mm512_fmadd_ph(_mm512_set1_ph(pa_p[0]), bv, h0);
            h1 = _mm512_fmadd_ph(_mm512_set1_ph(pa_p[1]), bv, h1);
            h2 = _mm512_fmadd_ph(_mm512_set1_ph(pa_p[2]), bv, h2);
            h3 = _mm512_fmadd_ph(_mm512_set1_ph(pa_p[3]), bv, h3);
            h4 = _mm512_fmadd_ph(_mm512_set1_ph(pa_p[4]), bv, h4);
            h5 = _mm512_fmadd_ph(_mm512_set1_ph(pa_p[5]), bv, h5);
            h6 = _mm512_fmadd_ph(_mm512_set1_ph(pa_p[6]), bv, h6);
            h7 = _mm512_fmadd_ph(_mm512_set1_ph(pa_p[7]), bv, h7);
            pa_p += OOD_F16_MR;
            pb_p += OOD_F16_NR;
        }
        #define OOD_FP16_CVT_ACC(A0, A1, H) do { \
            __m512i hi_ = _mm512_castph_si512(H); \
            A0 = _mm512_add_ps(A0, _mm512_cvtph_ps(_mm512_castsi512_si256(hi_))); \
            A1 = _mm512_add_ps(A1, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(hi_, 1))); \
        } while (0)
        OOD_FP16_CVT_ACC(a00, a01, h0); OOD_FP16_CVT_ACC(a10, a11, h1);
        OOD_FP16_CVT_ACC(a20, a21, h2); OOD_FP16_CVT_ACC(a30, a31, h3);
        OOD_FP16_CVT_ACC(a40, a41, h4); OOD_FP16_CVT_ACC(a50, a51, h5);
        OOD_FP16_CVT_ACC(a60, a61, h6); OOD_FP16_CVT_ACC(a70, a71, h7);
        #undef OOD_FP16_CVT_ACC
    }
    __m512 valpha = _mm512_set1_ps(alpha);
    __m512 vbeta  = _mm512_set1_ps(beta);
    if (nr == OOD_F16_NR && mr == OOD_F16_MR) {
        if (beta == 0.0f) {
            #define OOD_F16_ST0(R, A0, A1) do { \
                float *cr_ = C + (size_t)(R) * ldc; \
                _mm512_storeu_ps(cr_,      _mm512_mul_ps(A0, valpha)); \
                _mm512_storeu_ps(cr_ + 16, _mm512_mul_ps(A1, valpha)); \
            } while (0)
            OOD_F16_ST0(0, a00, a01); OOD_F16_ST0(1, a10, a11);
            OOD_F16_ST0(2, a20, a21); OOD_F16_ST0(3, a30, a31);
            OOD_F16_ST0(4, a40, a41); OOD_F16_ST0(5, a50, a51);
            OOD_F16_ST0(6, a60, a61); OOD_F16_ST0(7, a70, a71);
            #undef OOD_F16_ST0
        } else {
            #define OOD_F16_STB(R, A0, A1) do { \
                float *cr_ = C + (size_t)(R) * ldc; \
                _mm512_storeu_ps(cr_,      _mm512_fmadd_ps(vbeta, _mm512_loadu_ps(cr_),      _mm512_mul_ps(A0, valpha))); \
                _mm512_storeu_ps(cr_ + 16, _mm512_fmadd_ps(vbeta, _mm512_loadu_ps(cr_ + 16), _mm512_mul_ps(A1, valpha))); \
            } while (0)
            OOD_F16_STB(0, a00, a01); OOD_F16_STB(1, a10, a11);
            OOD_F16_STB(2, a20, a21); OOD_F16_STB(3, a30, a31);
            OOD_F16_STB(4, a40, a41); OOD_F16_STB(5, a50, a51);
            OOD_F16_STB(6, a60, a61); OOD_F16_STB(7, a70, a71);
            #undef OOD_F16_STB
        }
    } else {
        __m512 acc_lo[8] = { a00, a10, a20, a30, a40, a50, a60, a70 };
        __m512 acc_hi[8] = { a01, a11, a21, a31, a41, a51, a61, a71 };
        __mmask16 m0 = (nr >= 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << nr) - 1u);
        __mmask16 m1 = (nr > 16)  ? (__mmask16)((1u << (nr - 16)) - 1u) : (__mmask16)0u;
        for (int r = 0; r < mr; r++) {
            float *cr = C + (size_t)r * ldc;
            __m512 r0 = _mm512_mul_ps(acc_lo[r], valpha);
            __m512 r1 = _mm512_mul_ps(acc_hi[r], valpha);
            if (beta != 0.0f) {
                r0 = _mm512_fmadd_ps(vbeta, _mm512_maskz_loadu_ps(m0, cr), r0);
                if (m1) r1 = _mm512_fmadd_ps(vbeta, _mm512_maskz_loadu_ps(m1, cr + 16), r1);
            }
            _mm512_mask_storeu_ps(cr, m0, r0);
            if (m1) _mm512_mask_storeu_ps(cr + 16, m1, r1);
        }
    }
#elif defined(__AVX512F__)
    /* x86 AVX-512F (Zen 4 / Ice Lake / Skylake-X without AVX-512-FP16):
     * 8x32 in-register _mm512_cvtph_ps + _mm_permute_ps/_mm512_broadcastss_ps + _mm512_fmadd_ps.
     * 16 scalar ZMM accumulators + 2 B + 3 A/perm temps = 21/32 ZMM (zero spills, zero store-fwd stall). */
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
    __m512 a40 = _mm512_setzero_ps(), a41 = _mm512_setzero_ps();
    __m512 a50 = _mm512_setzero_ps(), a51 = _mm512_setzero_ps();
    __m512 a60 = _mm512_setzero_ps(), a61 = _mm512_setzero_ps();
    __m512 a70 = _mm512_setzero_ps(), a71 = _mm512_setzero_ps();
    const uint16_t *pa_p = pa;
    const uint16_t *pb_p = pb;
    for (int p = 0; p < kc; p++) {
        _mm_prefetch((const char *)(pb_p + 128), _MM_HINT_T0);
        __m256 af8 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)pa_p));
        __m128 alo = _mm256_castps256_ps128(af8);
        __m128 ahi = _mm256_extractf128_ps(af8, 1);
        __m512 b0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb_p));
        __m512 b1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(pb_p + 16)));
        __m512 ar;
        ar = _mm512_broadcastss_ps(alo);                            a00 = _mm512_fmadd_ps(ar, b0, a00); a01 = _mm512_fmadd_ps(ar, b1, a01);
        ar = _mm512_broadcastss_ps(_mm_permute_ps(alo, 0x55));      a10 = _mm512_fmadd_ps(ar, b0, a10); a11 = _mm512_fmadd_ps(ar, b1, a11);
        ar = _mm512_broadcastss_ps(_mm_permute_ps(alo, 0xAA));      a20 = _mm512_fmadd_ps(ar, b0, a20); a21 = _mm512_fmadd_ps(ar, b1, a21);
        ar = _mm512_broadcastss_ps(_mm_permute_ps(alo, 0xFF));      a30 = _mm512_fmadd_ps(ar, b0, a30); a31 = _mm512_fmadd_ps(ar, b1, a31);
        ar = _mm512_broadcastss_ps(ahi);                            a40 = _mm512_fmadd_ps(ar, b0, a40); a41 = _mm512_fmadd_ps(ar, b1, a41);
        ar = _mm512_broadcastss_ps(_mm_permute_ps(ahi, 0x55));      a50 = _mm512_fmadd_ps(ar, b0, a50); a51 = _mm512_fmadd_ps(ar, b1, a51);
        ar = _mm512_broadcastss_ps(_mm_permute_ps(ahi, 0xAA));      a60 = _mm512_fmadd_ps(ar, b0, a60); a61 = _mm512_fmadd_ps(ar, b1, a61);
        ar = _mm512_broadcastss_ps(_mm_permute_ps(ahi, 0xFF));      a70 = _mm512_fmadd_ps(ar, b0, a70); a71 = _mm512_fmadd_ps(ar, b1, a71);
        pa_p += OOD_F16_MR;
        pb_p += OOD_F16_NR;
    }
    __m512 valpha = _mm512_set1_ps(alpha);
    __m512 vbeta  = _mm512_set1_ps(beta);
    if (nr == OOD_F16_NR && mr == OOD_F16_MR) {
        if (beta == 0.0f) {
            #define OOD_F16F_ST0(R, A0, A1) do { \
                float *cr_ = C + (size_t)(R) * ldc; \
                _mm512_storeu_ps(cr_,      _mm512_mul_ps(A0, valpha)); \
                _mm512_storeu_ps(cr_ + 16, _mm512_mul_ps(A1, valpha)); \
            } while (0)
            OOD_F16F_ST0(0, a00, a01); OOD_F16F_ST0(1, a10, a11);
            OOD_F16F_ST0(2, a20, a21); OOD_F16F_ST0(3, a30, a31);
            OOD_F16F_ST0(4, a40, a41); OOD_F16F_ST0(5, a50, a51);
            OOD_F16F_ST0(6, a60, a61); OOD_F16F_ST0(7, a70, a71);
            #undef OOD_F16F_ST0
        } else {
            #define OOD_F16F_STB(R, A0, A1) do { \
                float *cr_ = C + (size_t)(R) * ldc; \
                _mm512_storeu_ps(cr_,      _mm512_fmadd_ps(vbeta, _mm512_loadu_ps(cr_),      _mm512_mul_ps(A0, valpha))); \
                _mm512_storeu_ps(cr_ + 16, _mm512_fmadd_ps(vbeta, _mm512_loadu_ps(cr_ + 16), _mm512_mul_ps(A1, valpha))); \
            } while (0)
            OOD_F16F_STB(0, a00, a01); OOD_F16F_STB(1, a10, a11);
            OOD_F16F_STB(2, a20, a21); OOD_F16F_STB(3, a30, a31);
            OOD_F16F_STB(4, a40, a41); OOD_F16F_STB(5, a50, a51);
            OOD_F16F_STB(6, a60, a61); OOD_F16F_STB(7, a70, a71);
            #undef OOD_F16F_STB
        }
    } else {
        __m512 acc_lo[8] = { a00, a10, a20, a30, a40, a50, a60, a70 };
        __m512 acc_hi[8] = { a01, a11, a21, a31, a41, a51, a61, a71 };
        __mmask16 m0 = (nr >= 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << nr) - 1u);
        __mmask16 m1 = (nr > 16)  ? (__mmask16)((1u << (nr - 16)) - 1u) : (__mmask16)0u;
        for (int r = 0; r < mr; r++) {
            float *cr = C + (size_t)r * ldc;
            __m512 r0 = _mm512_mul_ps(acc_lo[r], valpha);
            __m512 r1 = _mm512_mul_ps(acc_hi[r], valpha);
            if (beta != 0.0f) {
                r0 = _mm512_fmadd_ps(vbeta, _mm512_maskz_loadu_ps(m0, cr), r0);
                if (m1) r1 = _mm512_fmadd_ps(vbeta, _mm512_maskz_loadu_ps(m1, cr + 16), r1);
            }
            _mm512_mask_storeu_ps(cr, m0, r0);
            if (m1) _mm512_mask_storeu_ps(cr + 16, m1, r1);
        }
    }
#elif defined(__AVX2__) && defined(__F16C__)
    /* AVX2+F16C: in-register FP16->FP32 conversion + 4x16 AVX2 FMA (zero register spills, zero store-fwd stall). */
    __m256 valpha = _mm256_set1_ps(alpha);
    __m256 vbeta  = _mm256_set1_ps(beta);
    for (int c0 = 0; c0 < nr; c0 += 16) {
        int rem = nr - c0;
        for (int r0 = 0; r0 < mr; r0 += 4) {
            int r_lim = (mr - r0 < 4) ? (mr - r0) : 4;
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            const uint16_t *pa_p = pa + r0;
            const uint16_t *pb_p = pb + c0;
            for (int p = 0; p < kc; p++) {
                __m128 af4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)pa_p));
                __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)pb_p));
                __m256 b1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(pb_p + 8)));
                __m256 a0 = _mm256_broadcastss_ps(af4);
                __m256 a1 = _mm256_broadcastss_ps(_mm_permute_ps(af4, 0x55));
                __m256 a2 = _mm256_broadcastss_ps(_mm_permute_ps(af4, 0xAA));
                __m256 a3 = _mm256_broadcastss_ps(_mm_permute_ps(af4, 0xFF));
                c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
                c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
                c20 = _mm256_fmadd_ps(a2, b0, c20); c21 = _mm256_fmadd_ps(a2, b1, c21);
                c30 = _mm256_fmadd_ps(a3, b0, c30); c31 = _mm256_fmadd_ps(a3, b1, c31);
                pa_p += OOD_F16_MR;
                pb_p += OOD_F16_NR;
            }
            __m256 acc[4][2] = { {c00, c01}, {c10, c11}, {c20, c21}, {c30, c31} };
            if (rem >= 16) {
                for (int r = 0; r < r_lim; r++) {
                    float *cr = C + (size_t)(r0 + r) * ldc + c0;
                    __m256 v0 = _mm256_mul_ps(acc[r][0], valpha);
                    __m256 v1 = _mm256_mul_ps(acc[r][1], valpha);
                    if (beta != 0.0f) {
                        v0 = _mm256_fmadd_ps(vbeta, _mm256_loadu_ps(cr), v0);
                        v1 = _mm256_fmadd_ps(vbeta, _mm256_loadu_ps(cr + 8), v1);
                    }
                    _mm256_storeu_ps(cr, v0);
                    _mm256_storeu_ps(cr + 8, v1);
                }
            } else {
                for (int r = 0; r < r_lim; r++) {
                    float tmp[16];
                    _mm256_storeu_ps(tmp,     _mm256_mul_ps(acc[r][0], valpha));
                    _mm256_storeu_ps(tmp + 8, _mm256_mul_ps(acc[r][1], valpha));
                    float *cr = C + (size_t)(r0 + r) * ldc + c0;
                    for (int c = 0; c < rem; c++) {
                        cr[c] = (beta == 0.0f) ? tmp[c] : (beta * cr[c] + tmp[c]);
                    }
                }
            }
        }
    }
#elif defined(__aarch64__)
    /* ARMv8.0-A NEON without FP16 vector arithmetic: convert on the fly to 8x8 FP32 NEON. */
    float32x4_t valpha = vdupq_n_f32(alpha);
    float32x4_t vbeta  = vdupq_n_f32(beta);
    for (int c0 = 0; c0 < nr; c0 += 8) {
        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
        float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
        float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
        float32x4_t c40 = vdupq_n_f32(0.0f), c41 = vdupq_n_f32(0.0f);
        float32x4_t c50 = vdupq_n_f32(0.0f), c51 = vdupq_n_f32(0.0f);
        float32x4_t c60 = vdupq_n_f32(0.0f), c61 = vdupq_n_f32(0.0f);
        float32x4_t c70 = vdupq_n_f32(0.0f), c71 = vdupq_n_f32(0.0f);
        const uint16_t *pa_p = pa;
        const uint16_t *pb_p = pb + c0;
        for (int p = 0; p < kc; p++) {
            float32x4_t a0 = vcvt_f32_f16(vld1_f16((const __fp16 *)pa_p));
            float32x4_t a1 = vcvt_f32_f16(vld1_f16((const __fp16 *)(pa_p + 4)));
            float32x4_t b0 = vcvt_f32_f16(vld1_f16((const __fp16 *)pb_p));
            float32x4_t b1 = vcvt_f32_f16(vld1_f16((const __fp16 *)(pb_p + 4)));
            c00 = vfmaq_laneq_f32(c00, b0, a0, 0); c01 = vfmaq_laneq_f32(c01, b1, a0, 0);
            c10 = vfmaq_laneq_f32(c10, b0, a0, 1); c11 = vfmaq_laneq_f32(c11, b1, a0, 1);
            c20 = vfmaq_laneq_f32(c20, b0, a0, 2); c21 = vfmaq_laneq_f32(c21, b1, a0, 2);
            c30 = vfmaq_laneq_f32(c30, b0, a0, 3); c31 = vfmaq_laneq_f32(c31, b1, a0, 3);
            c40 = vfmaq_laneq_f32(c40, b0, a1, 0); c41 = vfmaq_laneq_f32(c41, b1, a1, 0);
            c50 = vfmaq_laneq_f32(c50, b0, a1, 1); c51 = vfmaq_laneq_f32(c51, b1, a1, 1);
            c60 = vfmaq_laneq_f32(c60, b0, a1, 2); c61 = vfmaq_laneq_f32(c61, b1, a1, 2);
            c70 = vfmaq_laneq_f32(c70, b0, a1, 3); c71 = vfmaq_laneq_f32(c71, b1, a1, 3);
            pa_p += OOD_F16_MR;
            pb_p += OOD_F16_NR;
        }
        float32x4_t acc[8][2] = {
            {c00, c01}, {c10, c11}, {c20, c21}, {c30, c31},
            {c40, c41}, {c50, c51}, {c60, c61}, {c70, c71}
        };
        int rem = nr - c0;
        if (rem >= 8) {
            for (int r = 0; r < mr; r++) {
                float *cr = C + (size_t)r * ldc + c0;
                float32x4_t r0 = vmulq_f32(acc[r][0], valpha);
                float32x4_t r1 = vmulq_f32(acc[r][1], valpha);
                if (beta != 0.0f) {
                    r0 = vfmaq_f32(r0, vbeta, vld1q_f32(cr));
                    r1 = vfmaq_f32(r1, vbeta, vld1q_f32(cr + 4));
                }
                vst1q_f32(cr, r0);
                vst1q_f32(cr + 4, r1);
            }
        } else {
            for (int r = 0; r < mr; r++) {
                float tmp[8];
                vst1q_f32(tmp,     vmulq_f32(acc[r][0], valpha));
                vst1q_f32(tmp + 4, vmulq_f32(acc[r][1], valpha));
                float *cr = C + (size_t)r * ldc + c0;
                for (int c = 0; c < rem; c++) {
                    cr[c] = (beta == 0.0f) ? tmp[c] : (beta * cr[c] + tmp[c]);
                }
            }
        }
    }
#else
    float acc[OOD_F16_MR][OOD_F16_NR];
    memset(acc, 0, sizeof(acc));
    for (int p = 0; p < kc; p++) {
        float bf[OOD_F16_NR];
        const uint16_t *pa_p = pa + (size_t)p * OOD_F16_MR;
        const uint16_t *pb_p = pb + (size_t)p * OOD_F16_NR;
        for (int c = 0; c < nr; c++) bf[c] = ood_fp16_to_f32_scalar(pb_p[c]);
        for (int r = 0; r < mr; r++) {
            float a = ood_fp16_to_f32_scalar(pa_p[r]);
            for (int c = 0; c < nr; c++) acc[r][c] += a * bf[c];
        }
    }
    for (int r = 0; r < mr; r++) {
        float *cr = C + (size_t)r * ldc;
        for (int c = 0; c < nr; c++) {
            float val = acc[r][c] * alpha;
            cr[c] = (beta == 0.0f) ? val : (beta * cr[c] + val);
        }
    }
#endif
}

typedef struct {
    ood_gemm_trans_t transA, transB;
    int M, N, K;
    float alpha, beta;
    const uint16_t *A; int lda;
    const uint16_t *B; int ldb;
    float *C; int ldc;
    int nc_step;
} ood_f16_native_ctx_t;

#if !defined(__AVX512FP16__) && !(defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC))
/* Pack-time FP16->FP32 conversion for CPUs without native FP16 FMA (Zen 4, Ice Lake, AVX2+F16C, ARMv8.0-A):
 * amortizes vcvtph2ps / vcvt_f32_f16 once per panel so the inner microkernel runs pure 2x-unrolled FMA
 * (zero vcvtph2ps / vpermilps Port-5 bottleneck inside the K loop). */
static void ood_pack_B_f16_to_f32(
    int kc, int nc, ood_gemm_trans_t transB,
    const uint16_t *B, int ldb,
    float *packB
) {
    for (int jr = 0; jr < nc; jr += OOD_NR) {
        int nr = (nc - jr < OOD_NR) ? (nc - jr) : OOD_NR;
        float *dst = packB + (size_t)jr * (size_t)kc;
        if (transB == OOD_GEMM_NO_TRANS) {
            for (int k = 0; k < kc; k++) {
                const uint16_t *brow = B + (size_t)k * ldb + jr;
                int c = 0;
#if defined(__AVX512F__)
                if (nr == OOD_NR) {
                    _mm512_storeu_ps(dst,      _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)brow)));
                    _mm512_storeu_ps(dst + 16, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(brow + 16))));
                    c = OOD_NR;
                } else {
                    for (; c + 16 <= nr; c += 16)
                        _mm512_storeu_ps(dst + c, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(brow + c))));
                }
#elif defined(__AVX2__) && defined(__F16C__)
                for (; c + 8 <= nr; c += 8)
                    _mm256_storeu_ps(dst + c, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(brow + c))));
#elif defined(__aarch64__)
                for (; c + 4 <= nr; c += 4)
                    vst1q_f32(dst + c, vcvt_f32_f16(vld1_f16((const __fp16 *)(brow + c))));
#endif
                for (; c < nr; c++) dst[c] = ood_fp16_to_f32_scalar(brow[c]);
                for (; c < OOD_NR; c++) dst[c] = 0.0f;
                dst += OOD_NR;
            }
        } else {
            int k = 0;
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__F16C__)) || defined(__aarch64__)
            if (nr == OOD_NR) {
                _Alignas(64) uint16_t tmp8[8 * 8];
                for (; k + 8 <= kc; k += 8) {
                    for (int c0 = 0; c0 < OOD_NR; c0 += 8) {
                        const uint16_t *b0 = B + (size_t)(jr + c0 + 0) * ldb + k;
                        const uint16_t *b1 = B + (size_t)(jr + c0 + 1) * ldb + k;
                        const uint16_t *b2 = B + (size_t)(jr + c0 + 2) * ldb + k;
                        const uint16_t *b3 = B + (size_t)(jr + c0 + 3) * ldb + k;
                        const uint16_t *b4 = B + (size_t)(jr + c0 + 4) * ldb + k;
                        const uint16_t *b5 = B + (size_t)(jr + c0 + 5) * ldb + k;
                        const uint16_t *b6 = B + (size_t)(jr + c0 + 6) * ldb + k;
                        const uint16_t *b7 = B + (size_t)(jr + c0 + 7) * ldb + k;
                        ood_transpose_8x8_u16_store(b0, b1, b2, b3, b4, b5, b6, b7, tmp8, 8);
                        for (int r = 0; r < 8; r++) {
                            float *out = dst + (size_t)r * OOD_NR + c0;
#if defined(__AVX2__) || defined(__AVX512F__)
                            _mm256_storeu_ps(out, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(tmp8 + r * 8))));
#else
                            vst1q_f32(out,     vcvt_f32_f16(vld1_f16((const __fp16 *)(tmp8 + r * 8))));
                            vst1q_f32(out + 4, vcvt_f32_f16(vld1_f16((const __fp16 *)(tmp8 + r * 8 + 4))));
#endif
                        }
                    }
                    dst += 8 * OOD_NR;
                }
            }
#endif
            for (; k < kc; k++) {
                for (int c = 0; c < nr; c++) dst[c] = ood_fp16_to_f32_scalar(B[(size_t)(jr + c) * ldb + k]);
                for (int c = nr; c < OOD_NR; c++) dst[c] = 0.0f;
                dst += OOD_NR;
            }
        }
    }
}

static void ood_pack_A_f16_to_f32(
    int mc, int kc, ood_gemm_trans_t transA,
    const uint16_t *A, int lda,
    float *packA
) {
    for (int ir = 0; ir < mc; ir += OOD_MR) {
        int mr = (mc - ir < OOD_MR) ? (mc - ir) : OOD_MR;
        float *dst = packA + (size_t)ir * (size_t)kc;
        if (transA == OOD_GEMM_TRANS) {
            for (int k = 0; k < kc; k++) {
                const uint16_t *arow = A + (size_t)k * lda + ir;
                int r = 0;
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__F16C__))
                if (mr == OOD_MR) {
                    _mm256_storeu_ps(dst, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)arow)));
                    r = OOD_MR;
                }
#elif defined(__aarch64__)
                if (mr == OOD_MR) {
                    vst1q_f32(dst,     vcvt_f32_f16(vld1_f16((const __fp16 *)arow)));
                    vst1q_f32(dst + 4, vcvt_f32_f16(vld1_f16((const __fp16 *)(arow + 4))));
                    r = OOD_MR;
                }
#endif
                for (; r < mr; r++) dst[r] = ood_fp16_to_f32_scalar(arow[r]);
                for (; r < OOD_MR; r++) dst[r] = 0.0f;
                dst += OOD_MR;
            }
        } else {
            int k = 0;
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__F16C__)) || defined(__aarch64__)
            if (mr == OOD_MR) {
                const uint16_t *a0 = A + (size_t)(ir + 0) * lda;
                const uint16_t *a1 = A + (size_t)(ir + 1) * lda;
                const uint16_t *a2 = A + (size_t)(ir + 2) * lda;
                const uint16_t *a3 = A + (size_t)(ir + 3) * lda;
                const uint16_t *a4 = A + (size_t)(ir + 4) * lda;
                const uint16_t *a5 = A + (size_t)(ir + 5) * lda;
                const uint16_t *a6 = A + (size_t)(ir + 6) * lda;
                const uint16_t *a7 = A + (size_t)(ir + 7) * lda;
                _Alignas(64) uint16_t tmp8[8 * 8];
                for (; k + 8 <= kc; k += 8) {
                    ood_transpose_8x8_u16_store(a0 + k, a1 + k, a2 + k, a3 + k,
                                                a4 + k, a5 + k, a6 + k, a7 + k, tmp8, 8);
                    for (int r = 0; r < 8; r++) {
#if defined(__AVX2__) || defined(__AVX512F__)
                        _mm256_storeu_ps(dst + r * OOD_MR, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(tmp8 + r * 8))));
#else
                        vst1q_f32(dst + r * OOD_MR,     vcvt_f32_f16(vld1_f16((const __fp16 *)(tmp8 + r * 8))));
                        vst1q_f32(dst + r * OOD_MR + 4, vcvt_f32_f16(vld1_f16((const __fp16 *)(tmp8 + r * 8 + 4))));
#endif
                    }
                    dst += 8 * OOD_MR;
                }
            }
#endif
            for (; k < kc; k++) {
                for (int r = 0; r < mr; r++) dst[r] = ood_fp16_to_f32_scalar(A[(size_t)(ir + r) * lda + k]);
                for (int r = mr; r < OOD_MR; r++) dst[r] = 0.0f;
                dst += OOD_MR;
            }
        }
    }
}
#endif

#if defined(__aarch64__) && defined(__linux__) && !defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && \
    ((defined(__GNUC__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 10))
/* Runtime-dispatched ARMv8.2-A native FP16 (fmla.8h, 8 MACs/instr = 2x FP32) microkernel */
static __attribute__((noinline, target("arch=armv8.2-a+fp16"))) void uk_f16_native_f32_8x32_arm64_rt(
    int kc, const uint16_t *pa, const uint16_t *pb,
    float alpha, float beta, float *C, int ldc, int mr, int nr
) {
#define OOD_F16_FMLA_LANE(H, B, A, L) __asm__("fmla %0.8h, %1.8h, %2.h[" #L "]" : "+w"(H) : "w"(B), "x"(A))
#define OOD_F16_ADD_TO_F32(A0, A1, H) do { \
    float32x4_t _lo, _hi; \
    __asm__("fcvtl  %0.4s, %1.4h" : "=w"(_lo) : "w"(H)); \
    __asm__("fcvtl2 %0.4s, %1.8h" : "=w"(_hi) : "w"(H)); \
    (A0) = vaddq_f32((A0), _lo); \
    (A1) = vaddq_f32((A1), _hi); \
} while (0)
    float32x4_t valpha = vdupq_n_f32(alpha);
    float32x4_t vbeta  = vdupq_n_f32(beta);
    for (int c0 = 0; c0 < nr; c0 += 16) {
        int rem_c = nr - c0;
        float32x4_t acc[8][4];
        for (int r = 0; r < 8; r++)
            for (int q = 0; q < 4; q++) acc[r][q] = vdupq_n_f32(0.0f);
        for (int p0 = 0; p0 < kc; p0 += 32) {
            int p_end = (p0 + 32 < kc) ? (p0 + 32) : kc;
            uint16x8_t h00 = vdupq_n_u16(0), h01 = vdupq_n_u16(0);
            uint16x8_t h10 = vdupq_n_u16(0), h11 = vdupq_n_u16(0);
            uint16x8_t h20 = vdupq_n_u16(0), h21 = vdupq_n_u16(0);
            uint16x8_t h30 = vdupq_n_u16(0), h31 = vdupq_n_u16(0);
            uint16x8_t h40 = vdupq_n_u16(0), h41 = vdupq_n_u16(0);
            uint16x8_t h50 = vdupq_n_u16(0), h51 = vdupq_n_u16(0);
            uint16x8_t h60 = vdupq_n_u16(0), h61 = vdupq_n_u16(0);
            uint16x8_t h70 = vdupq_n_u16(0), h71 = vdupq_n_u16(0);
            const uint16_t *pa_p = pa + (size_t)p0 * OOD_F16_MR;
            const uint16_t *pb_p = pb + (size_t)p0 * OOD_F16_NR + c0;
            for (int p = p0; p < p_end; p++) {
                uint16x8_t av = vld1q_u16(pa_p);
                uint16x8_t b0 = vld1q_u16(pb_p);
                uint16x8_t b1 = vld1q_u16(pb_p + 8);
                OOD_F16_FMLA_LANE(h00, b0, av, 0); OOD_F16_FMLA_LANE(h01, b1, av, 0);
                OOD_F16_FMLA_LANE(h10, b0, av, 1); OOD_F16_FMLA_LANE(h11, b1, av, 1);
                OOD_F16_FMLA_LANE(h20, b0, av, 2); OOD_F16_FMLA_LANE(h21, b1, av, 2);
                OOD_F16_FMLA_LANE(h30, b0, av, 3); OOD_F16_FMLA_LANE(h31, b1, av, 3);
                OOD_F16_FMLA_LANE(h40, b0, av, 4); OOD_F16_FMLA_LANE(h41, b1, av, 4);
                OOD_F16_FMLA_LANE(h50, b0, av, 5); OOD_F16_FMLA_LANE(h51, b1, av, 5);
                OOD_F16_FMLA_LANE(h60, b0, av, 6); OOD_F16_FMLA_LANE(h61, b1, av, 6);
                OOD_F16_FMLA_LANE(h70, b0, av, 7); OOD_F16_FMLA_LANE(h71, b1, av, 7);
                pa_p += OOD_F16_MR; pb_p += OOD_F16_NR;
            }
            OOD_F16_ADD_TO_F32(acc[0][0], acc[0][1], h00); OOD_F16_ADD_TO_F32(acc[0][2], acc[0][3], h01);
            OOD_F16_ADD_TO_F32(acc[1][0], acc[1][1], h10); OOD_F16_ADD_TO_F32(acc[1][2], acc[1][3], h11);
            OOD_F16_ADD_TO_F32(acc[2][0], acc[2][1], h20); OOD_F16_ADD_TO_F32(acc[2][2], acc[2][3], h21);
            OOD_F16_ADD_TO_F32(acc[3][0], acc[3][1], h30); OOD_F16_ADD_TO_F32(acc[3][2], acc[3][3], h31);
            OOD_F16_ADD_TO_F32(acc[4][0], acc[4][1], h40); OOD_F16_ADD_TO_F32(acc[4][2], acc[4][3], h41);
            OOD_F16_ADD_TO_F32(acc[5][0], acc[5][1], h50); OOD_F16_ADD_TO_F32(acc[5][2], acc[5][3], h51);
            OOD_F16_ADD_TO_F32(acc[6][0], acc[6][1], h60); OOD_F16_ADD_TO_F32(acc[6][2], acc[6][3], h61);
            OOD_F16_ADD_TO_F32(acc[7][0], acc[7][1], h70); OOD_F16_ADD_TO_F32(acc[7][2], acc[7][3], h71);
        }
        for (int r = 0; r < mr; r++) {
            float *cr = C + (size_t)r * ldc + c0;
            if (rem_c >= 16) {
                for (int q = 0; q < 4; q++) {
                    float32x4_t res = vmulq_f32(acc[r][q], valpha);
                    if (beta != 0.0f) res = vfmaq_f32(res, vbeta, vld1q_f32(cr + q * 4));
                    vst1q_f32(cr + q * 4, res);
                }
            } else {
                float tmp[16];
                for (int q = 0; q < 4; q++) vst1q_f32(tmp + q * 4, vmulq_f32(acc[r][q], valpha));
                for (int c = 0; c < rem_c; c++) cr[c] = (beta == 0.0f) ? tmp[c] : (beta * cr[c] + tmp[c]);
            }
        }
    }
#undef OOD_F16_FMLA_LANE
#undef OOD_F16_ADD_TO_F32
}
#endif

static void ood_f16_native_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    const ood_f16_native_ctx_t *g = (const ood_f16_native_ctx_t *)vctx;
#if defined(__AVX512FP16__) || (defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC))
    ood_si8_tls_t *tls = ood_si8_get_tls();
    if (!tls) return;
    /* Reuse 64B-aligned pa_hi (16 KB = 64*128*2B) and pb_hi (64 KB = 256*128*2B) */
    uint16_t *pa = (uint16_t *)(void *)tls->pa_hi;
    uint16_t *pb = (uint16_t *)(void *)tls->pb_hi;

    for (size_t tj = begin; tj < end; tj++) {
        int j0 = (int)tj * g->nc_step;
        int nc = (g->N - j0 < g->nc_step) ? (g->N - j0) : g->nc_step;
        for (int k0 = 0; k0 < g->K; k0 += OOD_F16_KC) {
            int kc = (g->K - k0 < OOD_F16_KC) ? (g->K - k0) : OOD_F16_KC;
            float k_beta = (k0 == 0) ? g->beta : 1.0f;

            const uint16_t *Bsub = (g->transB == OOD_GEMM_NO_TRANS)
                ? (g->B + (size_t)k0 * g->ldb + j0)
                : (g->B + (size_t)j0 * g->ldb + k0);
            ood_stream_pack_B_f16_native(kc, nc, g->transB, Bsub, g->ldb, pb);

            for (int i0 = 0; i0 < g->M; i0 += OOD_F16_MC) {
                int mc = (g->M - i0 < OOD_F16_MC) ? (g->M - i0) : OOD_F16_MC;
                const uint16_t *Asub = (g->transA == OOD_GEMM_NO_TRANS)
                    ? (g->A + (size_t)i0 * g->lda + k0)
                    : (g->A + (size_t)k0 * g->lda + i0);
                ood_stream_pack_A_f16_native(mc, kc, g->transA, Asub, g->lda, pa);

                for (int jr = 0; jr < nc; jr += OOD_F16_NR) {
                    int nr = (nc - jr < OOD_F16_NR) ? (nc - jr) : OOD_F16_NR;
                    const uint16_t *pb_strip = pb + (size_t)(jr / OOD_F16_NR) * (size_t)kc * OOD_F16_NR;
                    for (int ir = 0; ir < mc; ir += OOD_F16_MR) {
                        int mr = (mc - ir < OOD_F16_MR) ? (mc - ir) : OOD_F16_MR;
                        const uint16_t *pa_strip = pa + (size_t)(ir / OOD_F16_MR) * (size_t)kc * OOD_F16_MR;
                        float *cptr = g->C + (size_t)(i0 + ir) * g->ldc + (j0 + jr);
                        uk_f16_native_f32_8x32(kc, pa_strip, pb_strip, g->alpha, k_beta, cptr, g->ldc, mr, nr);
                    }
                }
            }
        }
    }
#else
#if defined(__aarch64__) && defined(__linux__) &&     ((defined(__GNUC__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 10))
    if (ood_arm64_runtime_caps() & OOD_ARM_CAP_FP16) {
        ood_si8_tls_t *tls = ood_si8_get_tls();
        if (!tls) return;
        uint16_t *pa = (uint16_t *)(void *)tls->pa_hi;
        uint16_t *pb = (uint16_t *)(void *)tls->pb_hi;
        for (size_t tj = begin; tj < end; tj++) {
            int j0 = (int)tj * g->nc_step;
            int nc = (g->N - j0 < g->nc_step) ? (g->N - j0) : g->nc_step;
            for (int k0 = 0; k0 < g->K; k0 += OOD_F16_KC) {
                int kc = (g->K - k0 < OOD_F16_KC) ? (g->K - k0) : OOD_F16_KC;
                float k_beta = (k0 == 0) ? g->beta : 1.0f;
                const uint16_t *Bsub = (g->transB == OOD_GEMM_NO_TRANS)
                    ? (g->B + (size_t)k0 * g->ldb + j0)
                    : (g->B + (size_t)j0 * g->ldb + k0);
                ood_stream_pack_B_f16_native(kc, nc, g->transB, Bsub, g->ldb, pb);
                for (int i0 = 0; i0 < g->M; i0 += OOD_F16_MC) {
                    int mc = (g->M - i0 < OOD_F16_MC) ? (g->M - i0) : OOD_F16_MC;
                    const uint16_t *Asub = (g->transA == OOD_GEMM_NO_TRANS)
                        ? (g->A + (size_t)i0 * g->lda + k0)
                        : (g->A + (size_t)k0 * g->lda + i0);
                    ood_stream_pack_A_f16_native(mc, kc, g->transA, Asub, g->lda, pa);
                    for (int jr = 0; jr < nc; jr += OOD_F16_NR) {
                        int nr = (nc - jr < OOD_F16_NR) ? (nc - jr) : OOD_F16_NR;
                        const uint16_t *pb_strip = pb + (size_t)(jr / OOD_F16_NR) * (size_t)kc * OOD_F16_NR;
                        for (int ir = 0; ir < mc; ir += OOD_F16_MR) {
                            int mr = (mc - ir < OOD_F16_MR) ? (mc - ir) : OOD_F16_MR;
                            const uint16_t *pa_strip = pa + (size_t)(ir / OOD_F16_MR) * (size_t)kc * OOD_F16_MR;
                            float *cptr = g->C + (size_t)(i0 + ir) * g->ldc + (j0 + jr);
                            uk_f16_native_f32_8x32_arm64_rt(kc, pa_strip, pb_strip, g->alpha, k_beta, cptr, g->ldc, mr, nr);
                        }
                    }
                }
            }
        }
        return;
    }
#endif
    /* No hardware FP16 FMA (Zen 4 / Ice Lake / AVX2+F16C / ARMv8.0-A):
     * convert FP16->FP32 once during panel packing into TLS FP32 scratch and run microkernel_8x32. */
    if (!ensure_tls_pack()) return;
    float *packA = t_packA;
    float *packB = t_packB;
    (void)ood_stream_pack_B_f16_native;
    (void)ood_stream_pack_A_f16_native;
    (void)uk_f16_native_f32_8x32;

    for (size_t tj = begin; tj < end; tj++) {
        int j0 = (int)tj * g->nc_step;
        int nc = (g->N - j0 < g->nc_step) ? (g->N - j0) : g->nc_step;
        for (int k0 = 0; k0 < g->K; k0 += OOD_KC) {
            int kc = (g->K - k0 < OOD_KC) ? (g->K - k0) : OOD_KC;
            float k_beta = (k0 == 0) ? g->beta : 1.0f;

            const uint16_t *Bsub = (g->transB == OOD_GEMM_NO_TRANS)
                ? (g->B + (size_t)k0 * g->ldb + j0)
                : (g->B + (size_t)j0 * g->ldb + k0);
            ood_pack_B_f16_to_f32(kc, nc, g->transB, Bsub, g->ldb, packB);

            for (int i0 = 0; i0 < g->M; i0 += OOD_MC) {
                int mc = (g->M - i0 < OOD_MC) ? (g->M - i0) : OOD_MC;
                const uint16_t *Asub = (g->transA == OOD_GEMM_NO_TRANS)
                    ? (g->A + (size_t)i0 * g->lda + k0)
                    : (g->A + (size_t)k0 * g->lda + i0);
                ood_pack_A_f16_to_f32(mc, kc, g->transA, Asub, g->lda, packA);

                for (int jr = 0; jr < nc; jr += OOD_NR) {
                    int nr = (nc - jr < OOD_NR) ? (nc - jr) : OOD_NR;
                    const float *pb_strip = packB + (size_t)jr * (size_t)kc;
                    for (int ir = 0; ir < mc; ir += OOD_MR) {
                        int mr = (mc - ir < OOD_MR) ? (mc - ir) : OOD_MR;
                        const float *pa_strip = packA + (size_t)ir * (size_t)kc;
                        float *cptr = g->C + (size_t)(i0 + ir) * g->ldc + (j0 + jr);
                        microkernel_8x32(kc, g->alpha, pa_strip, pb_strip, k_beta, cptr, g->ldc, mr, nr);
                    }
                }
            }
        }
    }
#endif
}

static void ood_gemm_f16_native_dispatch(
    ood_cpu_pool_t *pool,
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha,
    const uint16_t *A_f16, int lda,
    const uint16_t *B_f16, int ldb,
    float beta,
    float *C_f32, int ldc
) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || alpha == 0.0f) {
        for (int i = 0; i < M; i++) {
            float *cr = C_f32 + (size_t)i * ldc;
            if (beta == 0.0f) memset(cr, 0, (size_t)N * sizeof(float));
            else if (beta != 1.0f) for (int j = 0; j < N; j++) cr[j] *= beta;
        }
        return;
    }
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;
    int nc_step = OOD_F16_NC;
    if (nt > 1u && N < (int)nt * OOD_F16_NC) {
        int fair = (N + (int)nt - 1) / (int)nt;
        fair = (fair + 31) & ~31;
        if (fair < 64) fair = 64;
        if (fair > OOD_F16_NC) fair = OOD_F16_NC;
        nc_step = fair;
    }
    size_t n_ntiles = (size_t)((N + nc_step - 1) / nc_step);
    ood_f16_native_ctx_t ctx = {
        .transA = transA, .transB = transB,
        .M = M, .N = N, .K = K,
        .alpha = alpha, .beta = beta,
        .A = A_f16, .lda = lda, .B = B_f16, .ldb = ldb, .C = C_f32, .ldc = ldc,
        .nc_step = nc_step
    };
    if (pool && nt >= 2u && n_ntiles >= 2u) {
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STATIC, .grain_size = 1, .expected_skew = 0 };
        ood_cpu_parallel_for(pool, n_ntiles, &dopts, ood_f16_native_worker, &ctx);
    } else {
        ood_f16_native_worker(0, 0, n_ntiles, &ctx);
    }
}

void ood_gemm_f16_native(
    ood_cpu_pool_t *pool,
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha,
    const uint16_t *A_f16, int lda,
    const uint16_t *B_f16, int ldb,
    float beta,
    float *C_f32, int ldc
) {
    ood_gemm_f16_native_dispatch(pool, transA, transB, M, N, K, alpha, A_f16, lda, B_f16, ldb, beta, C_f32, ldc);
}

void ood_gemm_f16(
    ood_cpu_pool_t *pool,
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha,
    const uint16_t *A_f16, int lda,
    const uint16_t *B_f16, int ldb,
    float beta,
    float *C_f32, int ldc
) {
#if defined(OOD_GEMM_FORCE_NATIVE_F16) || defined(__AVX512FP16__) || \
    (defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC))
    ood_gemm_f16_native_dispatch(pool, transA, transB, M, N, K, alpha, A_f16, lda, B_f16, ldb, beta, C_f32, ldc);
#elif (defined(__AVX512VNNI__) && defined(__AVX512F__)) || \
      (defined(__aarch64__) && (defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_DOTPROD)))
    ood_gemm_stream_dispatch(pool, transA, transB, M, N, K, alpha, A_f16, lda, B_f16, ldb, beta, C_f32, ldc, 1, 1);
#elif defined(__aarch64__) && defined(__linux__)
    {
        unsigned int acaps = ood_arm64_runtime_caps();
        if (!(acaps & OOD_ARM_CAP_FP16) && (acaps & (OOD_ARM_CAP_I8MM | OOD_ARM_CAP_DOTPROD))) {
            ood_gemm_stream_dispatch(pool, transA, transB, M, N, K, alpha, A_f16, lda, B_f16, ldb, beta, C_f32, ldc, 1, 1);
            return;
        }
    }
    ood_gemm_f16_native_dispatch(pool, transA, transB, M, N, K, alpha, A_f16, lda, B_f16, ldb, beta, C_f32, ldc);
#else
    ood_gemm_f16_native_dispatch(pool, transA, transB, M, N, K, alpha, A_f16, lda, B_f16, ldb, beta, C_f32, ldc);
#endif
}


/* =========================================================================
 * v0.9.6: <1ms Startup Real-GEMM Channel Probe & N-Lane Multi-Channel GEMM
 * ========================================================================= */
static inline double ood_gemm_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static pthread_once_t          g_gemm_probe_once = PTHREAD_ONCE_INIT;
static ood_gemm_probe_result_t g_gemm_probe_cached;

static void ood_gemm_probe_run_once(void) {
    const int P = 128;
    const int REPS = 2;
    const double ops = (double)REPS * 2.0 * (double)P * (double)P * (double)P;
    static _Alignas(64) float    Af[128 * 128], Bf[128 * 128], Cf[128 * 128];
    static _Alignas(64) uint16_t Ah[128 * 128], Bh[128 * 128];
    for (int i = 0; i < P * P; i++) {
        float va = ((float)((i * 37) % 101) - 50.0f) * 0.02f;
        float vb = ((float)((i * 53) % 101) - 50.0f) * 0.02f;
        Af[i] = va; Bf[i] = vb;
        Ah[i] = ood_f32_to_f16_scalar(va);
        Bh[i] = ood_f32_to_f16_scalar(vb);
    }

    double t_all0 = ood_gemm_now_ms();
    /* Per-channel warmup so TLS scratch / icache / SIMD freq are steady-state */
    ood_gemm_f32(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, P, P, P, 1.0f, Af, P, Bf, P, 0.0f, Cf, P);
    double t0 = ood_gemm_now_ms();
    for (int r = 0; r < REPS; r++)
        ood_gemm_f32(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, P, P, P, 1.0f, Af, P, Bf, P, 0.0f, Cf, P);
    double dt_f32 = ood_gemm_now_ms() - t0;

    ood_gemm_f16_native(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, P, P, P, 1.0f, Ah, P, Bh, P, 0.0f, Cf, P);
    t0 = ood_gemm_now_ms();
    for (int r = 0; r < REPS; r++)
        ood_gemm_f16_native(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, P, P, P, 1.0f, Ah, P, Bh, P, 0.0f, Cf, P);
    double dt_f16 = ood_gemm_now_ms() - t0;

    ood_gemm_f32_dual_i8_stream(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, P, P, P, 1.0f, Af, P, Bf, P, 0.0f, Cf, P, 1);
    t0 = ood_gemm_now_ms();
    for (int r = 0; r < REPS; r++)
        ood_gemm_f32_dual_i8_stream(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, P, P, P, 1.0f, Af, P, Bf, P, 0.0f, Cf, P, 1);
    double dt_dual = ood_gemm_now_ms() - t0;

    ood_gemm_f32_dual_i8_stream(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, P, P, P, 1.0f, Af, P, Bf, P, 0.0f, Cf, P, 0);
    t0 = ood_gemm_now_ms();
    for (int r = 0; r < REPS; r++)
        ood_gemm_f32_dual_i8_stream(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, P, P, P, 1.0f, Af, P, Bf, P, 0.0f, Cf, P, 0);
    double dt_i8 = ood_gemm_now_ms() - t0;

    if (dt_f32  < 1e-4) dt_f32  = 1e-4;
    if (dt_f16  < 1e-4) dt_f16  = 1e-4;
    if (dt_dual < 1e-4) dt_dual = 1e-4;
    if (dt_i8   < 1e-4) dt_i8   = 1e-4;

    g_gemm_probe_cached.gops_fp32        = ops / (dt_f32  * 1e6);
    g_gemm_probe_cached.gops_fp16_native = ops / (dt_f16  * 1e6);
    g_gemm_probe_cached.gops_dual_i8     = ops / (dt_dual * 1e6);
    g_gemm_probe_cached.gops_i8          = ops / (dt_i8   * 1e6);
    g_gemm_probe_cached.best_f32_channel = (g_gemm_probe_cached.gops_dual_i8 > g_gemm_probe_cached.gops_fp32)
        ? OOD_GEMM_CH_DUAL_I8 : OOD_GEMM_CH_FP32;
    g_gemm_probe_cached.best_f16_channel = (g_gemm_probe_cached.gops_fp16_native >= g_gemm_probe_cached.gops_dual_i8)
        ? OOD_GEMM_CH_FP16_NATIVE : OOD_GEMM_CH_DUAL_I8;
    g_gemm_probe_cached.best_i8_channel  = (g_gemm_probe_cached.gops_i8 >= g_gemm_probe_cached.gops_fp32)
        ? OOD_GEMM_CH_I8 : OOD_GEMM_CH_FP32;
    g_gemm_probe_cached.probe_ms = ood_gemm_now_ms() - t_all0;
}

void ood_gemm_probe_channels(ood_gemm_probe_result_t *out) {
    pthread_once(&g_gemm_probe_once, ood_gemm_probe_run_once);
    if (out) *out = g_gemm_probe_cached;
}

typedef struct {
    ood_gemm_trans_t               transA, transB;
    int                            M, N, K;
    float                          alpha, beta;
    const float                   *A_f32;
    const uint16_t                *A_f16;
    int                            lda;
    const float                   *B_f32;
    const uint16_t                *B_f16;
    int                            ldb;
    float                         *C_f32;
    int                            ldc;
    const ood_gemm_channel_desc_t *descs;
    ood_gemm_probe_result_t        probe;
} ood_gemm_mc_ctx_t;

static void ood_gemm_mc_lane_fn(uint32_t lane_id, size_t begin, size_t end, void *vctx) {
    const ood_gemm_mc_ctx_t *g = (const ood_gemm_mc_ctx_t *)vctx;
    int j0 = (int)begin;
    int nc = (int)(end - begin);
    if (nc <= 0) return;

    const ood_gemm_channel_desc_t *d = &g->descs[lane_id];
    ood_gemm_channel_t ch = d->channel;
    if (ch == OOD_GEMM_CH_AUTO) {
        if (g->A_f16 && g->B_f16) ch = g->probe.best_f16_channel;
        else                      ch = g->probe.best_f32_channel;
    }

    float *C_sub = g->C_f32 + j0;
    if (ch == OOD_GEMM_CH_CUSTOM && d->custom_fn) {
        d->custom_fn(lane_id, g->M, nc, g->K, j0, g->transA, g->transB,
                     g->alpha, g->beta,
                     g->A_f32, g->A_f16, g->lda,
                     g->B_f32, g->B_f16, g->ldb,
                     g->C_f32, g->ldc, d->user_ctx);
        return;
    }

    if (ch == OOD_GEMM_CH_FP16_NATIVE && g->A_f16 && g->B_f16) {
        const uint16_t *B_sub = (g->transB == OOD_GEMM_NO_TRANS)
            ? (g->B_f16 + j0) : (g->B_f16 + (size_t)j0 * (size_t)g->ldb);
        ood_gemm_f16_native(NULL, g->transA, g->transB, g->M, nc, g->K,
                            g->alpha, g->A_f16, g->lda, B_sub, g->ldb,
                            g->beta, C_sub, g->ldc);
    } else if (ch == OOD_GEMM_CH_DUAL_I8) {
        if (g->A_f16 && g->B_f16 && !(g->A_f32 && g->B_f32)) {
            const uint16_t *B_sub = (g->transB == OOD_GEMM_NO_TRANS)
                ? (g->B_f16 + j0) : (g->B_f16 + (size_t)j0 * (size_t)g->ldb);
            ood_gemm_stream_dispatch(NULL, g->transA, g->transB, g->M, nc, g->K,
                                     g->alpha, g->A_f16, g->lda, B_sub, g->ldb,
                                     g->beta, C_sub, g->ldc, 1, 1);
        } else if (g->A_f32 && g->B_f32) {
            const float *B_sub = (g->transB == OOD_GEMM_NO_TRANS)
                ? (g->B_f32 + j0) : (g->B_f32 + (size_t)j0 * (size_t)g->ldb);
            ood_gemm_f32_dual_i8_stream(NULL, g->transA, g->transB, g->M, nc, g->K,
                                        g->alpha, g->A_f32, g->lda, B_sub, g->ldb,
                                        g->beta, C_sub, g->ldc, 1);
        }
    } else if (ch == OOD_GEMM_CH_I8 && g->A_f32 && g->B_f32) {
        const float *B_sub = (g->transB == OOD_GEMM_NO_TRANS)
            ? (g->B_f32 + j0) : (g->B_f32 + (size_t)j0 * (size_t)g->ldb);
        ood_gemm_f32_dual_i8_stream(NULL, g->transA, g->transB, g->M, nc, g->K,
                                    g->alpha, g->A_f32, g->lda, B_sub, g->ldb,
                                    g->beta, C_sub, g->ldc, 0);
    } else if (g->A_f32 && g->B_f32) {
        const float *B_sub = (g->transB == OOD_GEMM_NO_TRANS)
            ? (g->B_f32 + j0) : (g->B_f32 + (size_t)j0 * (size_t)g->ldb);
        ood_gemm_f32(NULL, g->transA, g->transB, g->M, nc, g->K,
                     g->alpha, g->A_f32, g->lda, B_sub, g->ldb,
                     g->beta, C_sub, g->ldc);
    } else if (g->A_f16 && g->B_f16) {
        const uint16_t *B_sub = (g->transB == OOD_GEMM_NO_TRANS)
            ? (g->B_f16 + j0) : (g->B_f16 + (size_t)j0 * (size_t)g->ldb);
        ood_gemm_f16_native(NULL, g->transA, g->transB, g->M, nc, g->K,
                            g->alpha, g->A_f16, g->lda, B_sub, g->ldb,
                            g->beta, C_sub, g->ldc);
    }
}

ood_status_t ood_gemm_multichannel(
    ood_cpu_pool_t                *pool,
    ood_gemm_trans_t               transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha,
    const float *A_f32, const uint16_t *A_f16, int lda,
    const float *B_f32, const uint16_t *B_f16, int ldb,
    float beta,
    float *C_f32, int ldc,
    const ood_gemm_channel_desc_t *lanes,
    uint32_t                       num_lanes,
    ood_mchan_stats_t             *out_stats
) {
    if (!C_f32 || !lanes || num_lanes == 0u || num_lanes > OOD_MCHAN_MAX_LANES) {
        return OOD_ERR_INVALID_ARG;
    }
    if (M <= 0 || N <= 0) return OOD_OK;
    if (K <= 0 || alpha == 0.0f) {
        for (int i = 0; i < M; i++) {
            float *cr = C_f32 + (size_t)i * (size_t)ldc;
            if (beta == 0.0f) memset(cr, 0, (size_t)N * sizeof(float));
            else if (beta != 1.0f) for (int j = 0; j < N; j++) cr[j] *= beta;
        }
        return OOD_OK;
    }

    ood_gemm_probe_result_t probe;
    ood_gemm_probe_channels(&probe);

    ood_gemm_mc_ctx_t ctx = {
        .transA = transA, .transB = transB,
        .M = M, .N = N, .K = K,
        .alpha = alpha, .beta = beta,
        .A_f32 = A_f32, .A_f16 = A_f16, .lda = lda,
        .B_f32 = B_f32, .B_f16 = B_f16, .ldb = ldb,
        .C_f32 = C_f32, .ldc = ldc,
        .descs = lanes, .probe = probe
    };

    ood_mchan_lane_t mlanes[OOD_MCHAN_MAX_LANES];
    double lane_gops[OOD_MCHAN_MAX_LANES];
    double max_gops = 0.0;
    for (uint32_t i = 0; i < num_lanes; i++) {
        double gops = lanes[i].initial_gops;
        if (gops <= 0.0) {
            ood_gemm_channel_t ch = lanes[i].channel;
            if (ch == OOD_GEMM_CH_AUTO) ch = (A_f16 && B_f16) ? probe.best_f16_channel : probe.best_f32_channel;
            if      (ch == OOD_GEMM_CH_FP16_NATIVE) gops = probe.gops_fp16_native;
            else if (ch == OOD_GEMM_CH_DUAL_I8)     gops = probe.gops_dual_i8;
            else if (ch == OOD_GEMM_CH_I8)          gops = probe.gops_i8;
            else if (ch == OOD_GEMM_CH_FP32)        gops = probe.gops_fp32;
        }
        lane_gops[i] = gops;
        if (gops > max_gops) max_gops = gops;
    }

    double ops_per_col = 2.0 * (double)M * (double)K;
    for (uint32_t i = 0; i < num_lanes; i++) {
        double gops = lane_gops[i];
        size_t def_min = ((size_t)N >= (size_t)num_lanes * 1024u) ? 128u : 256u;
        size_t def_max = 256u;
        if ((size_t)N < (size_t)num_lanes * 256u) {
            size_t fair = ((size_t)N + num_lanes - 1u) / num_lanes;
            fair = (fair + 31u) & ~(size_t)31u; /* align to NR=32 */
            if (fair < 32u) fair = 32u;
            if (fair > 256u) fair = 256u;
            def_min = fair;
            def_max = fair;
        }
        /* Scale default chunk size down proportionally for slower lanes to avoid tail stalls */
        if (max_gops > 0.0 && gops > 0.0 && gops < max_gops * 0.90) {
            double ratio = gops / max_gops;
            size_t scaled = (size_t)((double)def_max * ratio);
            scaled = (scaled + 16u) & ~(size_t)31u;
            if (scaled < 32u) scaled = 32u;
            if (scaled > def_max) scaled = def_max;
            def_max = scaled;
            if (def_min > def_max) def_min = def_max;
        }
        mlanes[i].fn           = ood_gemm_mc_lane_fn;
        mlanes[i].user_ctx     = &ctx;
        mlanes[i].min_chunk    = lanes[i].min_tile_n ? (size_t)lanes[i].min_tile_n : def_min;
        mlanes[i].max_chunk    = lanes[i].max_tile_n ? (size_t)lanes[i].max_tile_n : def_max;
        mlanes[i].initial_rate = (gops > 0.0 && ops_per_col > 0.0) ? ((gops * 1e6) / ops_per_col) : 0.0;
    }

    return ood_mchan_run(pool, (size_t)N, mlanes, num_lanes, out_stats);
}
