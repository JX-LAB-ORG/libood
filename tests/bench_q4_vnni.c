/*
 * libood v0.8.0 - Group-Wise Q4_0 (32-group, 0.625 B/w) AVX-512 VNNI Benchmark & Exactness Suite
 *
 * Benchmarks real Gemma-3-1B-IT Decode shapes (M=1) comparing:
 *   1. libood AVX-512 FP32 (4.000 B/w)
 *   2. libood Per-Channel INT8 VNNI (1.000 B/w)
 *   3. libood Group-Wise Q4_0 INT4 VNNI (0.625 B/w, 320B AoSoA blocks)
 * Also tests Fused Q4_0 GeGLU (Gate+Up+GeLU*Up) and verifies numerical accuracy vs FP32.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ood.h"
#include "ood_cpu.h"
#include "ood_gemm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint32_t lcg(uint32_t *s) {
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

static void fill_normal_like(float *dst, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        /* Sum of 4 uniforms -> bell-shaped ~N(0, 0.5^2) realistic LLM weights */
        float u = 0.0f;
        for (int k = 0; k < 4; k++) u += ((float)(lcg(&s) >> 8) / 16777216.0f) - 0.5f;
        dst[i] = u * 0.4f;
    }
}

static double rel_l2_err(const float *ref, const float *got, int n) {
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    return sqrt(num / (den + 1e-12));
}

typedef struct {
    int                        K, N, iters;
    const uint8_t             *a_u8;
    float                      sa;
    const ood_gemm_i8_bpack_t *bp_i8;
    const ood_gemm_q4_bpack_t *bp_q4;
    const ood_gemm_q4_bpack_t *bp_q4_up;
    float                     *c;
    int                        mode; /* 0=i8, 1=q4, 2=q4_geglu */
    ood_wave_t                 wave;
} wave_gemv_ctx_t;

static void wave_gemv_worker(uint32_t slot, uint32_t nslots, void *vctx) {
    wave_gemv_ctx_t *ctx = (wave_gemv_ctx_t *)vctx;
    int step = (ctx->mode == 0) ? 32 : 16;
    int blocks = (ctx->N + step - 1) / step;
    int b0 = (blocks * (int)slot) / (int)nslots;
    int b1 = (blocks * (int)(slot + 1u)) / (int)nslots;
    int j0 = b0 * step;
    int j1 = b1 * step;
    if (j1 > ctx->N) j1 = ctx->N;

    uint32_t sense = 0;
    for (int it = 0; it < ctx->iters; it++) {
        if (j0 < j1) {
            if (ctx->mode == 0) {
                ood_gemv_i8_slice_pc(ctx->K, j0, j1, (const uint32_t *)ctx->a_u8, ctx->sa, ctx->bp_i8, ctx->c);
            } else if (ctx->mode == 1) {
                ood_gemv_q4_slice_pc(ctx->K, j0, j1, ctx->a_u8, ctx->sa, ctx->bp_q4, ctx->c);
            } else {
                ood_gemv_q4_geglu_slice_pc(ctx->K, j0, j1, ctx->a_u8, ctx->sa, ctx->bp_q4, ctx->bp_q4_up, ctx->c);
            }
        }
        ood_wave_sync(&ctx->wave, &sense);
    }
}

static void bench_shape(ood_cpu_pool_t *pool, const char *name, int K, int N, int iters) {
    uint32_t nt = ood_cpu_num_threads(pool);
    float *A = (float *)aligned_alloc(64, (size_t)K * sizeof(float));
    float *B = (float *)aligned_alloc(64, (size_t)N * (size_t)K * sizeof(float));
    float *C_f32 = (float *)aligned_alloc(64, (size_t)N * sizeof(float));
    float *C_i8  = (float *)aligned_alloc(64, (size_t)N * sizeof(float));
    float *C_q4  = (float *)aligned_alloc(64, (size_t)N * sizeof(float));

    fill_normal_like(A, (size_t)K, 0x1111u ^ (uint32_t)K);
    fill_normal_like(B, (size_t)N * (size_t)K, 0x2222u ^ (uint32_t)N);

    /* Reference FP32: C = A[1xK] * B^T[KxN] (B stored [N x K]) */
    double t0 = now_ms();
    int f32_it = (iters > 20) ? 20 : iters;
    for (int it = 0; it < f32_it; it++) {
        ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_TRANS, 1, N, K, 1.0f, A, K, B, K, 0.0f, C_f32, N);
    }
    double ms_f32 = (now_ms() - t0) / (double)f32_it;

    /* Pack INT8 (Per-Channel) and Q4_0 (32-group) */
    ood_gemm_i8_bpack_t bp_i8 = {0};
    ood_gemm_q4_bpack_t bp_q4 = {0};
    ood_gemm_i8_pack_b_f32_pc(K, N, OOD_GEMM_TRANS, B, K, &bp_i8);
    ood_gemm_q4_pack_b_f32(K, N, B, K, OOD_GEMM_TRANS, &bp_q4);

    int K_pad = ((K + 31) / 32) * 32;
    uint8_t *a_u8 = (uint8_t *)aligned_alloc(64, (size_t)K_pad);
    memset(a_u8, 0x80, (size_t)K_pad);
    float sa = 0.0f;
    ood_quantize_vec_u8(A, K, (uint32_t *)a_u8, &sa);

    /* Warmup + Bench INT8 Persistent Wave */
    wave_gemv_ctx_t w_i8 = { .K = K, .N = N, .iters = iters, .a_u8 = a_u8, .sa = sa,
                             .bp_i8 = &bp_i8, .c = C_i8, .mode = 0 };
    ood_wave_init(&w_i8.wave, nt);
    ood_cpu_launch_persistent(pool, wave_gemv_worker, &w_i8); /* warmup */
    ood_wave_init(&w_i8.wave, nt);
    double t1 = now_ms();
    ood_cpu_launch_persistent(pool, wave_gemv_worker, &w_i8);
    double ms_i8 = (now_ms() - t1) / (double)iters;

    /* Warmup + Bench Q4_0 Persistent Wave */
    wave_gemv_ctx_t w_q4 = { .K = K, .N = N, .iters = iters, .a_u8 = a_u8, .sa = sa,
                             .bp_q4 = &bp_q4, .c = C_q4, .mode = 1 };
    ood_wave_init(&w_q4.wave, nt);
    ood_cpu_launch_persistent(pool, wave_gemv_worker, &w_q4); /* warmup */
    ood_wave_init(&w_q4.wave, nt);
    double t2 = now_ms();
    ood_cpu_launch_persistent(pool, wave_gemv_worker, &w_q4);
    double ms_q4 = (now_ms() - t2) / (double)iters;

    double err_i8 = rel_l2_err(C_f32, C_i8, N);
    double err_q4 = rel_l2_err(C_f32, C_q4, N);
    double bw_q4  = ((double)bp_q4.N_panels * (double)bp_q4.K_groups * (double)sizeof(ood_q4_block16_t) / 1e9) / (ms_q4 / 1e3);

    printf("  %-22s (%4dx%-6d) | FP32=%6.3f ms | INT8=%6.3f ms (err=%.3f) | Q4_0=%6.3f ms (err=%.3f) | Q4/INT8=%4.2fx | Q4/FP32=%5.2fx | %5.1f GB/s\n",
           name, K, N, ms_f32, ms_i8, err_i8, ms_q4, err_q4, ms_i8 / ms_q4, ms_f32 / ms_q4, bw_q4);

    ood_gemm_i8_free_b(&bp_i8);
    ood_gemm_q4_free_b(&bp_q4);
    free(A); free(B); free(C_f32); free(C_i8); free(C_q4); free(a_u8);
}

static void bench_geglu(ood_cpu_pool_t *pool, int K, int N, int iters) {
    uint32_t nt = ood_cpu_num_threads(pool);
    float *A  = (float *)aligned_alloc(64, (size_t)K * sizeof(float));
    float *Bg = (float *)aligned_alloc(64, (size_t)N * (size_t)K * sizeof(float));
    float *Bu = (float *)aligned_alloc(64, (size_t)N * (size_t)K * sizeof(float));
    float *G_ref = (float *)aligned_alloc(64, (size_t)N * sizeof(float));
    float *U_ref = (float *)aligned_alloc(64, (size_t)N * sizeof(float));
    float *Y_ref = (float *)aligned_alloc(64, (size_t)N * sizeof(float));
    float *Y_q4  = (float *)aligned_alloc(64, (size_t)N * sizeof(float));

    fill_normal_like(A,  (size_t)K, 0x3333u);
    fill_normal_like(Bg, (size_t)N * (size_t)K, 0x4444u);
    fill_normal_like(Bu, (size_t)N * (size_t)K, 0x5555u);

    ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_TRANS, 1, N, K, 1.0f, A, K, Bg, K, 0.0f, G_ref, N);
    ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_TRANS, 1, N, K, 1.0f, A, K, Bu, K, 0.0f, U_ref, N);
    for (int i = 0; i < N; i++) {
        float x = G_ref[i];
        float g = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        Y_ref[i] = g * U_ref[i];
    }

    ood_gemm_q4_bpack_t bpg = {0}, bpu = {0};
    ood_gemm_q4_pack_b_f32(K, N, Bg, K, OOD_GEMM_TRANS, &bpg);
    ood_gemm_q4_pack_b_f32(K, N, Bu, K, OOD_GEMM_TRANS, &bpu);

    int K_pad = ((K + 31) / 32) * 32;
    uint8_t *a_u8 = (uint8_t *)aligned_alloc(64, (size_t)K_pad);
    memset(a_u8, 0x80, (size_t)K_pad);
    float sa = 0.0f;
    ood_quantize_vec_u8(A, K, (uint32_t *)a_u8, &sa);

    wave_gemv_ctx_t wg = { .K = K, .N = N, .iters = iters, .a_u8 = a_u8, .sa = sa,
                           .bp_q4 = &bpg, .bp_q4_up = &bpu, .c = Y_q4, .mode = 2 };
    ood_wave_init(&wg.wave, nt);
    ood_cpu_launch_persistent(pool, wave_gemv_worker, &wg);
    ood_wave_init(&wg.wave, nt);
    double t0 = now_ms();
    ood_cpu_launch_persistent(pool, wave_gemv_worker, &wg);
    double ms_q4 = (now_ms() - t0) / (double)iters;

    double err = rel_l2_err(Y_ref, Y_q4, N);
    printf("  %-22s (%4dx%-6d) | Fused Q4_0 GeGLU=%6.3f ms | rel_err vs FP32=%.3f | %s\n",
           "Gemma3 Fused GeGLU", K, N, ms_q4, err, (err < 0.16) ? "[PASS]" : "[CHECK]");

    ood_gemm_q4_free_b(&bpg); ood_gemm_q4_free_b(&bpu);
    free(A); free(Bg); free(Bu); free(G_ref); free(U_ref); free(Y_ref); free(Y_q4); free(a_u8);
}

int main(void) {
    ood_cpu_config_t cfg = { .num_threads = 0, .deque_capacity = 512, .spin_iters = 4000 };
    ood_cpu_pool_t *pool = ood_cpu_create(&cfg);
    uint32_t nt = ood_cpu_num_threads(pool);

    printf("=============================================================================================================================\n");
    printf("  libood v0.8.0 Group-Wise Q4_0 (32-group, 0.625 B/w) AVX-512 VNNI Decode Benchmark (%u threads, Persistent Wave)\n", nt);
    printf("=============================================================================================================================\n");
    bench_shape(pool, "Gemma3 QKV",      1152,  1536, 200);
    bench_shape(pool, "Gemma3 FFN Gate", 1152,  6912, 100);
    bench_shape(pool, "Gemma3 FFN Down", 6912,  1152, 100);
    bench_shape(pool, "Gemma3 lm_head*", 1152, 65536,  20);
    printf("-----------------------------------------------------------------------------------------------------------------------------\n");
    bench_geglu(pool, 1152, 6912, 100);
    printf("=============================================================================================================================\n");

    ood_cpu_destroy(pool);
    return 0;
}
