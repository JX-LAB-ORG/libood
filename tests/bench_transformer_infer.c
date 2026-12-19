#define _POSIX_C_SOURCE 200809L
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
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* 1B-class Transformer Block (LLaMA/Qwen-style):
 *   d_model = 2048, d_ff = 5632
 *   Projections per layer:
 *     1. QKV_proj : [seq, 2048] x [2048, 3072] (GQA 2:1, Q=2048, K=512, V=512)
 *     2. O_proj   : [seq, 2048] x [2048, 2048]
 *     3. Gate+Up  : [seq, 2048] x [2048, 11264]
 *     4. Down     : [seq, 5632] x [5632, 2048]
 *   Total MatMul params/layer = 2048*(3072+2048+11264+5632) = 45.1M weights/layer (~720M in 16 layers) */
typedef struct {
    int K, N;
    float *W_f32;
    ood_gemm_i8_bpack_t W_hi, W_lo;
    float s_hi, s_lo;
} linear_layer_t;

static void init_linear(linear_layer_t *L, int K, int N, uint32_t *rng) {
    L->K = K; L->N = N;
    size_t sz = (size_t)K * (size_t)N;
    L->W_f32 = aligned_alloc(64, (sz * 4 + 63) & ~63ULL);
    int8_t *whi = aligned_alloc(64, (sz + 63) & ~63ULL);
    int8_t *wlo = aligned_alloc(64, (sz + 63) & ~63ULL);
    uint32_t x = *rng;
    float inv = 1.0f / sqrtf((float)K);
    for (size_t i = 0; i < sz; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        L->W_f32[i] = (((float)(x & 0xFFFFu) / 32768.0f) - 1.0f) * inv;
    }
    *rng = x;
    ood_quantize_dual_i8(L->W_f32, sz, whi, wlo, &L->s_hi, &L->s_lo);
    ood_gemm_i8_pack_b(K, N, whi, N, &L->W_hi);
    ood_gemm_i8_pack_b(K, N, wlo, N, &L->W_lo);
    free(whi); free(wlo);
}

static void free_linear(linear_layer_t *L) {
    free(L->W_f32);
    ood_gemm_i8_free_b(&L->W_hi);
    ood_gemm_i8_free_b(&L->W_lo);
}

static void bench_seq(ood_cpu_pool_t *pool, linear_layer_t layers[4], int seq, int iters, const char *label) {
    int max_in = 5632, max_out = 11264;
    float *X    = aligned_alloc(64, ((size_t)seq * max_in * 4 + 63) & ~63ULL);
    float *Y_fp = aligned_alloc(64, ((size_t)seq * max_out * 4 + 63) & ~63ULL);
    float *Y_d8 = aligned_alloc(64, ((size_t)seq * max_out * 4 + 63) & ~63ULL);
    float *Y_i8 = aligned_alloc(64, ((size_t)seq * max_out * 4 + 63) & ~63ULL);
    int8_t *X_hi = aligned_alloc(64, ((size_t)seq * max_in + 63) & ~63ULL);
    int8_t *X_lo = aligned_alloc(64, ((size_t)seq * max_in + 63) & ~63ULL);

    uint32_t rng = 0xCAFEBABEu;
    for (size_t i = 0; i < (size_t)seq * max_in; i++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        X[i] = ((float)(rng & 0xFFFFu) / 32768.0f) - 1.0f;
    }

    double total_flops = 0.0;
    for (int l = 0; l < 4; l++) total_flops += 2.0 * (double)seq * layers[l].K * layers[l].N;

    /* 1. FP32 AVX-512 FMA */
    for (int l = 0; l < 4; l++)
        ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, seq, layers[l].N, layers[l].K,
                     1.0f, X, layers[l].K, layers[l].W_f32, layers[l].N, 0.0f, Y_fp, layers[l].N);
    double t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        for (int l = 0; l < 4; l++)
            ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, seq, layers[l].N, layers[l].K,
                         1.0f, X, layers[l].K, layers[l].W_f32, layers[l].N, 0.0f, Y_fp, layers[l].N);
    }
    double dt_fp32 = (now_ms() - t0) / iters;

    /* 2. Dual-INT8 Fused Single-Core Causal Tile (includes online activation quantization!) */
    float x_shi = 0.0f, x_slo = 0.0f;
    for (int l = 0; l < 4; l++) {
        ood_quantize_dual_i8(X, (size_t)seq * layers[l].K, X_hi, X_lo, &x_shi, &x_slo);
        ood_gemm_dual_i8_fused(pool, seq, layers[l].N, layers[l].K, X_hi, X_lo, layers[l].K,
                               &layers[l].W_hi, &layers[l].W_lo,
                               x_shi * layers[l].s_hi, x_shi * layers[l].s_lo, Y_d8, layers[l].N);
    }
    t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        for (int l = 0; l < 4; l++) {
            ood_quantize_dual_i8(X, (size_t)seq * layers[l].K, X_hi, X_lo, &x_shi, &x_slo);
            ood_gemm_dual_i8_fused(pool, seq, layers[l].N, layers[l].K, X_hi, X_lo, layers[l].K,
                                   &layers[l].W_hi, &layers[l].W_lo,
                                   x_shi * layers[l].s_hi, x_shi * layers[l].s_lo, Y_d8, layers[l].N);
        }
    }
    double dt_d8 = (now_ms() - t0) / iters;

    /* 3. Pure INT8 VNNI (includes online activation quantization!) */
    for (int l = 0; l < 4; l++) {
        ood_quantize_dual_i8(X, (size_t)seq * layers[l].K, X_hi, X_lo, &x_shi, &x_slo);
        ood_gemm_i8_prepacked(pool, seq, layers[l].N, layers[l].K, X_hi, layers[l].K,
                              &layers[l].W_hi, x_shi * layers[l].s_hi, Y_i8, layers[l].N);
    }
    t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        for (int l = 0; l < 4; l++) {
            ood_quantize_dual_i8(X, (size_t)seq * layers[l].K, X_hi, X_lo, &x_shi, &x_slo);
            ood_gemm_i8_prepacked(pool, seq, layers[l].N, layers[l].K, X_hi, layers[l].K,
                                  &layers[l].W_hi, x_shi * layers[l].s_hi, Y_i8, layers[l].N);
        }
    }
    double dt_i8 = (now_ms() - t0) / iters;

    /* Verify numerical error on last projection (Down: [seq, 2048]) */
    double err_d8 = 0.0, err_i8 = 0.0, ref_max = 0.0;
    size_t nchk = (size_t)seq * layers[3].N;
    for (size_t i = 0; i < nchk; i++) {
        double r = fabs((double)Y_fp[i]); if (r > ref_max) ref_max = r;
        double e1 = fabs((double)Y_d8[i] - (double)Y_fp[i]); if (e1 > err_d8) err_d8 = e1;
        double e2 = fabs((double)Y_i8[i] - (double)Y_fp[i]); if (e2 > err_i8) err_i8 = e2;
    }

    /* 16-layer 1B model tok/s estimate */
    double tok_fp = (seq * 1000.0) / (dt_fp32 * 16.0);
    double tok_d8 = (seq * 1000.0) / (dt_d8   * 16.0);
    double tok_i8 = (seq * 1000.0) / (dt_i8   * 16.0);

    printf("\n=== 1B Transformer Block (%s, seq=%d, 2-Core Xeon 6985P-C) ===\n", label, seq);
    printf("  1. FP32 AVX-512 FMA    : %6.2f ms/layer | %6.1f GFLOPS | 16L≈%6.1f tok/s | 1.00x\n",
           dt_fp32, total_flops / (dt_fp32 * 1e6), tok_fp);
    printf("  2. Dual-INT8 Fused     : %6.2f ms/layer | %6.1f GOPS   | 16L≈%6.1f tok/s | %.2fx | rel_err=%.2e\n",
           dt_d8, total_flops / (dt_d8 * 1e6), tok_d8, dt_fp32 / dt_d8, err_d8 / (ref_max + 1e-9));
    printf("  3. Pure INT8 VNNI      : %6.2f ms/layer | %6.1f GOPS   | 16L≈%6.1f tok/s | %.2fx | rel_err=%.2e\n",
           dt_i8, total_flops / (dt_i8 * 1e6), tok_i8, dt_fp32 / dt_i8, err_i8 / (ref_max + 1e-9));

    free(X); free(Y_fp); free(Y_d8); free(Y_i8); free(X_hi); free(X_lo);
}

int main(void) {
    ood_cpu_config_t cfg = { .num_threads = 0, .deque_capacity = 1024, .spin_iters = 4000 };
    ood_cpu_pool_t *pool = ood_cpu_create(&cfg);

    uint32_t rng = 0x12345678u;
    linear_layer_t layers[4];
    init_linear(&layers[0], 2048,  3072, &rng); /* QKV */
    init_linear(&layers[1], 2048,  2048, &rng); /* O */
    init_linear(&layers[2], 2048, 11264, &rng); /* Gate+Up */
    init_linear(&layers[3], 5632,  2048, &rng); /* Down */

    bench_seq(pool, layers, 128,  5, "Prefill");
    bench_seq(pool, layers,   1, 20, "Decode");

    for (int l = 0; l < 4; l++) free_linear(&layers[l]);
    ood_cpu_destroy(pool);
    return 0;
}
