#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "ood.h"
#include "ood_gemm.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static uint16_t f32_to_f16_rtne(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (round_bit && ((mant & 0xFFFu) != 0u || (h & 1u))) h++;
    return (uint16_t)h;
}

static int verify_case(ood_cpu_pool_t *pool, int M, int N, int K,
                       ood_gemm_trans_t ta, ood_gemm_trans_t tb,
                       int lda_pad, int ldb_pad, int ldc_pad,
                       float alpha, float beta) {
    int lda = ((ta == OOD_GEMM_TRANS) ? M : K) + lda_pad;
    int ldb = ((tb == OOD_GEMM_TRANS) ? K : N) + ldb_pad;
    int ldc = N + ldc_pad;
    int rowsA = (ta == OOD_GEMM_TRANS) ? K : M;
    int rowsB = (tb == OOD_GEMM_TRANS) ? N : K;

    size_t nA = (size_t)rowsA * (size_t)lda;
    size_t nB = (size_t)rowsB * (size_t)ldb;
    size_t nC = (size_t)M * (size_t)ldc;

    float *A = (float *)calloc(nA, sizeof(float));
    float *B = (float *)calloc(nB, sizeof(float));
    uint16_t *Ah = (uint16_t *)calloc(nA, sizeof(uint16_t));
    uint16_t *Bh = (uint16_t *)calloc(nB, sizeof(uint16_t));
    float *C_ref = (float *)calloc(nC, sizeof(float));
    float *C_dual = (float *)calloc(nC, sizeof(float));
    float *C_i8 = (float *)calloc(nC, sizeof(float));
    float *C_f16 = (float *)calloc(nC, sizeof(float));

    for (size_t i = 0; i < nA; i++) {
        float v = ((float)((int)((i * 2654435761u) >> 20) % 201) - 100.0f) * 0.01f;
        A[i] = v;
        Ah[i] = f32_to_f16_rtne(v);
    }
    for (size_t i = 0; i < nB; i++) {
        float v = ((float)((int)((i * 2246822519u) >> 20) % 201) - 100.0f) * 0.01f;
        B[i] = v;
        Bh[i] = f32_to_f16_rtne(v);
    }
    for (size_t i = 0; i < nC; i++) {
        float v = ((float)((int)((i * 3266489917u) >> 20) % 201) - 100.0f) * 0.01f;
        C_ref[i] = C_dual[i] = C_i8[i] = C_f16[i] = v;
    }

    ood_gemm_f32(pool, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_ref, ldc);
    ood_gemm_f32_dual_i8_stream(pool, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_dual, ldc, 1);
    ood_gemm_f32_dual_i8_stream(pool, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_i8, ldc, 0);
    ood_gemm_f16(pool, ta, tb, M, N, K, alpha, Ah, lda, Bh, ldb, beta, C_f16, ldc);

    float e_dual = 0.0f, e_i8 = 0.0f, e_f16 = 0.0f;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float r = C_ref[(size_t)i * ldc + j];
            float d1 = fabsf(C_dual[(size_t)i * ldc + j] - r);
            float d2 = fabsf(C_i8[(size_t)i * ldc + j] - r);
            float d3 = fabsf(C_f16[(size_t)i * ldc + j] - r);
            if (d1 > e_dual) e_dual = d1;
            if (d2 > e_i8)   e_i8   = d2;
            if (d3 > e_f16)  e_f16  = d3;
        }
    }

    int ok = (e_dual < 0.05f) && (e_f16 < 0.06f) && (e_i8 < 1.0f);
    if (!ok) {
        fprintf(stderr, "FAIL %dx%dx%d (%c%c) e_dual=%.4e e_f16=%.4e e_i8=%.4e\n",
                M, N, K, (ta == OOD_GEMM_TRANS ? 'T' : 'N'),
                (tb == OOD_GEMM_TRANS ? 'T' : 'N'), e_dual, e_f16, e_i8);
    }

    free(A); free(B); free(Ah); free(Bh);
    free(C_ref); free(C_dual); free(C_i8); free(C_f16);
    return ok ? 0 : 1;
}

int main(void) {
    ood_cpu_pool_t *pool = ood_cpu_create(NULL);
    printf("=== libood Zero-Prepack Streaming FP32/FP16 GEMM Regression Suite (threads=%u) ===\n",
           ood_cpu_num_threads(pool));

    ood_gemm_trans_t ts[2] = { OOD_GEMM_NO_TRANS, OOD_GEMM_TRANS };
    int fails = 0;
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            fails += verify_case(pool, 77, 131, 99,  ts[a], ts[b], 5, 7, 3, -0.75f, 1.25f);
            fails += verify_case(pool, 16, 33,  263, ts[a], ts[b], 0, 0, 0,  1.00f, 0.00f);
            fails += verify_case(pool, 32, 48,  64,  ts[a], ts[b], 2, 4, 2,  0.00f, 0.50f);
        }
    }
    if (fails) {
        ood_cpu_destroy(pool);
        return 1;
    }
    printf("[Test 1: 12/12 NN/NT/TN/TT + Odd Dims + Strided ld + alpha/beta] PASS\n");

    /* Quick 512^3 FP32 vs Dual-I8 Stream vs I8 Stream vs FP16 Stream check */
    const int M = 512, N = 512, K = 512;
    size_t sz = (size_t)M * N;
    float *A = (float *)aligned_alloc(64, sz * 4);
    float *B = (float *)aligned_alloc(64, sz * 4);
    uint16_t *Ah = (uint16_t *)aligned_alloc(64, sz * 2);
    uint16_t *Bh = (uint16_t *)aligned_alloc(64, sz * 2);
    float *C0 = (float *)aligned_alloc(64, sz * 4);
    float *C1 = (float *)aligned_alloc(64, sz * 4);
    float *C2 = (float *)aligned_alloc(64, sz * 4);
    float *C3 = (float *)aligned_alloc(64, sz * 4);
    for (size_t i = 0; i < sz; i++) {
        float va = ((float)((int)((i * 2654435761u) >> 20) % 201) - 100.0f) * 0.01f;
        float vb = ((float)((int)((i * 2246822519u) >> 20) % 201) - 100.0f) * 0.01f;
        A[i] = va; B[i] = vb;
        Ah[i] = f32_to_f16_rtne(va); Bh[i] = f32_to_f16_rtne(vb);
    }

    double t0 = now_ms();
    ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_TRANS, M, N, K, 1.0f, A, K, B, K, 0.0f, C0, N);
    double t_fp32 = now_ms() - t0;

    t0 = now_ms();
    ood_gemm_f32_dual_i8_stream(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_TRANS, M, N, K, 1.0f, A, K, B, K, 0.0f, C1, N, 1);
    double t_dual = now_ms() - t0;

    t0 = now_ms();
    ood_gemm_f32_dual_i8_stream(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_TRANS, M, N, K, 1.0f, A, K, B, K, 0.0f, C2, N, 0);
    double t_i8 = now_ms() - t0;

    t0 = now_ms();
    ood_gemm_f16(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_TRANS, M, N, K, 1.0f, Ah, K, Bh, K, 0.0f, C3, N);
    double t_f16 = now_ms() - t0;

    float e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    for (size_t i = 0; i < sz; i++) {
        float d1 = fabsf(C1[i] - C0[i]); if (d1 > e1) e1 = d1;
        float d2 = fabsf(C2[i] - C0[i]); if (d2 > e2) e2 = d2;
        float d3 = fabsf(C3[i] - C0[i]); if (d3 > e3) e3 = d3;
    }
    printf("[Test 2: 512^3 NT One-Shot] FP32=%.2fms | DualStream=%.2fms (%.2fx, err=%.2e) | FP16Stream=%.2fms (%.2fx, err=%.2e) | I8Stream=%.2fms (%.2fx, err=%.2e)\n",
           t_fp32, t_dual, t_fp32 / t_dual, e1, t_f16, t_fp32 / t_f16, e3, t_i8, t_fp32 / t_i8, e2);

    int ok = (e1 < 0.05f && e3 < 0.06f && e2 < 1.2f);
    free(A); free(B); free(Ah); free(Bh);
    free(C0); free(C1); free(C2); free(C3);
    ood_cpu_destroy(pool);
    if (!ok) { fprintf(stderr, "FAIL 512^3 error bound\n"); return 1; }
    printf("ALL STREAMING GEMM TESTS PASSED!\n");
    return 0;
}
