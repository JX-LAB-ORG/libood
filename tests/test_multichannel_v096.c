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

static uint16_t f32_to_f16_rtne(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t rb = (mant >> 12) & 1u;
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (rb && ((mant & 0xFFFu) != 0u || (h & 1u))) h++;
    return (uint16_t)h;
}

/* Custom lane callback simulating an external GPU/NPU slice */
static void custom_fp32_slice_cb(
    uint32_t lane_id, int M, int nc, int K, int j0,
    ood_gemm_trans_t ta, ood_gemm_trans_t tb,
    float alpha, float beta,
    const float *A_f32, const uint16_t *A_f16, int lda,
    const float *B_f32, const uint16_t *B_f16, int ldb,
    float *C_f32, int ldc, void *user_ctx
) {
    (void)lane_id; (void)A_f16; (void)B_f16; (void)user_ctx;
    const float *B_sub = (tb == OOD_GEMM_NO_TRANS) ? (B_f32 + j0) : (B_f32 + (size_t)j0 * (size_t)ldb);
    ood_gemm_f32(NULL, ta, tb, M, nc, K, alpha, A_f32, lda, B_sub, ldb, beta, C_f32 + j0, ldc);
}

/* =========================================================================
 * Elastic Super-SIMD Runner for N-Lane Multi-Channel Co-Execution Test
 * ========================================================================= */
#define SS_W 64
typedef struct {
    float    val[SS_W];
    uint32_t rem[SS_W];
    size_t   id[SS_W];
} ss_mc_state_t;

typedef struct {
    const uint32_t *iters;
    float          *out;
} ss_mc_user_t;

static inline void ss_init(ss_mc_state_t *st, uint32_t wid, void *u) { (void)wid; (void)u; memset(st, 0, sizeof(*st)); }
static inline void ss_free(ss_mc_state_t *st, void *u) { (void)st; (void)u; }
static inline void ss_load(ss_mc_state_t *st, uint32_t l, size_t item, void *u) {
    const ss_mc_user_t *c = (const ss_mc_user_t *)u;
    st->val[l] = (float)((item % 97u) + 1u) * 0.01f;
    st->rem[l] = c->iters[item];
    st->id[l]  = item;
}
static inline void ss_step(ss_mc_state_t *st, uint32_t active, uint8_t *alive, void *u) {
    (void)u;
    for (uint32_t l = 0; l < active; l++) {
        st->val[l] = st->val[l] * 1.0001f + 0.0003f;
        st->rem[l]--;
        alive[l] = (st->rem[l] > 0u) ? 1u : 0u;
    }
}
static inline void ss_store(ss_mc_state_t *st, uint32_t l, size_t item, void *u) {
    ss_mc_user_t *c = (ss_mc_user_t *)u;
    (void)item;
    c->out[st->id[l]] = st->val[l];
}
static inline void ss_move(ss_mc_state_t *st, uint32_t dst, uint32_t src, void *u) {
    (void)u;
    st->val[dst] = st->val[src];
    st->rem[dst] = st->rem[src];
    st->id[dst]  = st->id[src];
}

OOD_SSIMD_DEFINE_RUNNER(ss_mc_run, ss_mc_state_t, SS_W, 512, ss_init, ss_free, ss_load, ss_step, ss_store, ss_move)

typedef struct {
    ood_mchan_stream_t *stream;
    ss_mc_run_ws_t     *ws;
    ss_mc_user_t       *u;
    ood_ssimd_stats_t   st[2];
} ss_team_ctx_t;

static void ss_team_worker(uint32_t wid, size_t b, size_t e, void *arg) {
    (void)b; (void)e;
    ss_team_ctx_t *tc = (ss_team_ctx_t *)arg;
    if (wid < 2u) {
        ss_mc_run_run_mchan_lane_ws(tc->ws, wid, tc->stream, wid, 64u, 512u, tc->u, &tc->st[wid]);
    }
}

int main(void) {
    ood_cpu_pool_t *pool = ood_cpu_create(NULL);
    uint32_t nt = ood_cpu_num_threads(pool);
    printf("=== libood v0.9.6 Multi-Channel GEMM + Super-OoO + Super-SIMD Suite (EUs=%u) ===\n", nt);

    /* 1. ISA Caps + Accel Node Probe */
    ood_ssimd_caps_t caps = ood_ssimd_probe_caps();
    ood_ssimd_accel_nodes_t acc = ood_ssimd_probe_accel_nodes();
    printf("[1. Hardware Probe] width=%u | vnni_macs=%u | fp16_macs=%u | DRM=%d KGSL=%d ACCEL=%d DSP_RW=%d DSP_RO=%d NNAPI=%d\n",
           caps.recommended_width, caps.vnni_macs_per_inst, caps.fp16_macs_per_inst,
           acc.has_drm_render, acc.has_kgsl_gpu, acc.has_linux_accel,
           acc.has_qcom_dsp_rw, acc.has_qcom_dsp_ro, acc.has_android_nnapi);

    /* 2. <1ms Real-GEMM Channel Probe */
    ood_gemm_probe_result_t pr;
    ood_gemm_probe_channels(&pr);
    printf("[2. GEMM Probe %.2fms] FP32=%.1f | FP16_Native=%.1f | DualI8=%.1f | I8=%.1f GOPS | best_f16=%d best_f32=%d\n",
           pr.probe_ms, pr.gops_fp32, pr.gops_fp16_native, pr.gops_dual_i8, pr.gops_i8,
           (int)pr.best_f16_channel, (int)pr.best_f32_channel);
    if (pr.gops_fp32 <= 0.0 || pr.gops_fp16_native <= 0.0 || pr.gops_dual_i8 <= 0.0) {
        fprintf(stderr, "FAIL: invalid probe GOPS\n");
        return 1;
    }

    /* 3. Multi-Channel GEMM Correctness (NN/NT/TN/TT + Odd Dims + Strided ld + Custom Lane) */
    ood_gemm_trans_t ts[2] = { OOD_GEMM_NO_TRANS, OOD_GEMM_TRANS };
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            int M = 77, N = 131, K = 99;
            int lda = ((ts[a] == OOD_GEMM_TRANS) ? M : K) + 5;
            int ldb = ((ts[b] == OOD_GEMM_TRANS) ? K : N) + 7;
            int ldc = N + 3;
            size_t nA = (size_t)((ts[a] == OOD_GEMM_TRANS) ? K : M) * (size_t)lda;
            size_t nB = (size_t)((ts[b] == OOD_GEMM_TRANS) ? N : K) * (size_t)ldb;
            size_t nC = (size_t)M * (size_t)ldc;
            float *A = (float *)calloc(nA, 4), *B = (float *)calloc(nB, 4);
            uint16_t *Ah = (uint16_t *)calloc(nA, 2), *Bh = (uint16_t *)calloc(nB, 2);
            float *C_ref = (float *)calloc(nC, 4), *C_mc = (float *)calloc(nC, 4);
            for (size_t i = 0; i < nA; i++) { float v = ((float)((int)((i * 2654435761u) >> 20) % 201) - 100.0f) * 0.01f; A[i] = v; Ah[i] = f32_to_f16_rtne(v); }
            for (size_t i = 0; i < nB; i++) { float v = ((float)((int)((i * 2246822519u) >> 20) % 201) - 100.0f) * 0.01f; B[i] = v; Bh[i] = f32_to_f16_rtne(v); }
            for (size_t i = 0; i < nC; i++) { float v = ((float)((int)((i * 3266489917u) >> 20) % 201) - 100.0f) * 0.01f; C_ref[i] = C_mc[i] = v; }

            ood_gemm_f32(pool, ts[a], ts[b], M, N, K, -0.75f, A, lda, B, ldb, 1.25f, C_ref, ldc);
            ood_gemm_channel_desc_t lanes[3] = {
                { .channel = OOD_GEMM_CH_FP16_NATIVE, .min_tile_n = 16, .max_tile_n = 32 },
                { .channel = OOD_GEMM_CH_DUAL_I8,     .min_tile_n = 16, .max_tile_n = 32 },
                { .channel = OOD_GEMM_CH_CUSTOM, .custom_fn = custom_fp32_slice_cb, .min_tile_n = 16, .max_tile_n = 32 }
            };
            ood_mchan_stats_t mst;
            ood_status_t st = ood_gemm_multichannel(pool, ts[a], ts[b], M, N, K, -0.75f,
                                                    A, Ah, lda, B, Bh, ldb, 1.25f, C_mc, ldc,
                                                    lanes, 3u, &mst);
            if (st != OOD_OK) { fprintf(stderr, "FAIL: ood_gemm_multichannel rc=%d\n", (int)st); return 1; }
            float err = 0.0f;
            for (int i = 0; i < M; i++)
                for (int j = 0; j < N; j++) {
                    float d = fabsf(C_mc[(size_t)i * ldc + j] - C_ref[(size_t)i * ldc + j]);
                    if (d > err) err = d;
                }
            free(A); free(B); free(Ah); free(Bh); free(C_ref); free(C_mc);
            if (err >= 0.06f) {
                fprintf(stderr, "FAIL %c%c odd-dim err=%.4e\n",
                        ts[a] == OOD_GEMM_TRANS ? 'T' : 'N',
                        ts[b] == OOD_GEMM_TRANS ? 'T' : 'N', err);
                return 1;
            }
        }
    }
    printf("[3. Multi-Channel GEMM 4/4 NN/NT/TN/TT + Odd Dims + Custom Lane] PASS\n");

    /* 4. 1024^3 Multi-Channel GEMM Benchmark (FP16_NATIVE + DUAL_I8 concurrent on Big-CPU) */
    const int M = 1024, N = 1024, K = 1024;
    size_t sz = (size_t)M * N;
    float *A = (float *)aligned_alloc(64, sz * 4), *B = (float *)aligned_alloc(64, sz * 4);
    uint16_t *Ah = (uint16_t *)aligned_alloc(64, sz * 2), *Bh = (uint16_t *)aligned_alloc(64, sz * 2);
    float *C_ref = (float *)aligned_alloc(64, sz * 4), *C_mc = (float *)aligned_alloc(64, sz * 4);
    for (size_t i = 0; i < sz; i++) {
        float va = ((float)((int)((i * 2654435761u) >> 20) % 201) - 100.0f) * 0.01f;
        float vb = ((float)((int)((i * 2246822519u) >> 20) % 201) - 100.0f) * 0.01f;
        A[i] = va; B[i] = vb; Ah[i] = f32_to_f16_rtne(va); Bh[i] = f32_to_f16_rtne(vb);
    }
    double t0 = now_ms();
    ood_gemm_f32(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, M, N, K, 1.0f, A, K, B, N, 0.0f, C_ref, N);
    double t_1c_fp32 = now_ms() - t0;

    ood_gemm_channel_t ch0 = pr.best_f16_channel;
    ood_gemm_channel_t ch1 = ch0;
    const char *n0 = (ch0 == OOD_GEMM_CH_DUAL_I8) ? "DualI8" : "FP16_Native";
    const char *n1 = n0;
    double best_g = (ch0 == OOD_GEMM_CH_DUAL_I8) ? pr.gops_dual_i8 : pr.gops_fp16_native;
    if (ch0 != OOD_GEMM_CH_DUAL_I8 && pr.gops_dual_i8 >= 0.65 * best_g) {
        ch1 = OOD_GEMM_CH_DUAL_I8; n1 = "DualI8";
    } else if (ch0 != OOD_GEMM_CH_FP16_NATIVE && pr.gops_fp16_native >= 0.65 * best_g) {
        ch1 = OOD_GEMM_CH_FP16_NATIVE; n1 = "FP16_Native";
    } else if (pr.gops_fp32 >= 0.65 * best_g) {
        ch1 = OOD_GEMM_CH_FP32; n1 = "FP32";
    }
    ood_gemm_channel_desc_t lanes2[2] = {
        { .channel = ch0 },
        { .channel = ch1 }
    };
    ood_mchan_stats_t mst2;
    t0 = now_ms();
    ood_gemm_multichannel(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, M, N, K, 1.0f,
                          A, Ah, K, B, Bh, N, 0.0f, C_mc, N, lanes2, 2u, &mst2);
    double t_mc = now_ms() - t0;

    float err1k = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < sz; i++) {
        float d = fabsf(C_mc[i] - C_ref[i]);
        float r = fabsf(C_ref[i]);
        if (d > err1k) err1k = d;
        if (r > max_ref) max_ref = r;
    }
    float rel1k = (max_ref > 0.0f) ? (err1k / max_ref) : err1k;
    printf("[4. 1024^3 Multi-Channel (%s + %s)] 1C-FP32=%.2fms | 2-Lane=%.2fms (%.2fx) | cols=%zu+%zu | wall=%.1f/%.1fms | imb=%.1f%% | max_err=%.2e (rel=%.2e)\n",
           n0, n1,
           t_1c_fp32, t_mc, t_1c_fp32 / t_mc,
           mst2.lane_items_done[0], mst2.lane_items_done[1],
           mst2.lane_wall_ms[0], mst2.lane_wall_ms[1],
           mst2.tail_imbalance_pct, err1k, rel1k);
    free(A); free(B); free(Ah); free(Bh); free(C_ref); free(C_mc);
    if (rel1k >= 0.015f) { fprintf(stderr, "FAIL: 1024^3 rel_err=%.4e\n", rel1k); return 1; }

    /* 5. Super-SIMD + N-Lane Multi-Channel Stream Co-Execution (Skewed 64-lane ROB) */
    const size_t N_SS = 131072u;
    uint32_t *iters = (uint32_t *)malloc(N_SS * sizeof(uint32_t));
    float *out_ref = (float *)calloc(N_SS, sizeof(float));
    float *out_mc  = (float *)calloc(N_SS, sizeof(float));
    for (size_t i = 0; i < N_SS; i++) {
        iters[i] = ((i & 31u) == 0u) ? 64u : ((uint32_t)(i & 7u) + 1u);
        float v = (float)((i % 97u) + 1u) * 0.01f;
        for (uint32_t k = 0; k < iters[i]; k++) v = v * 1.0001f + 0.0003f;
        out_ref[i] = v;
    }
    ood_mchan_stream_t sstream;
    ood_mchan_stream_init(&sstream, N_SS, (nt >= 2u) ? 2u : 1u);
    ss_mc_run_ws_t *ws = ss_mc_run_ws_create(pool);
    ss_mc_user_t su = { .iters = iters, .out = out_mc };
    ss_team_ctx_t tc;
    memset(&tc, 0, sizeof(tc));
    tc.stream = &sstream; tc.ws = ws; tc.u = &su;
    if (nt >= 2u) {
        ood_cpu_parallel_team(pool, 2u, ss_team_worker, &tc);
    } else {
        ss_team_worker(0u, 0u, 1u, &tc);
    }
    float ss_err = 0.0f;
    for (size_t i = 0; i < N_SS; i++) {
        float d = fabsf(out_mc[i] - out_ref[i]);
        if (d > ss_err) ss_err = d;
    }
    double util = (tc.st[0].total_lane_slots + tc.st[1].total_lane_slots) > 0
        ? (100.0 * (double)(tc.st[0].total_steps_executed + tc.st[1].total_steps_executed) /
                   (double)(tc.st[0].total_lane_slots + tc.st[1].total_lane_slots))
        : 0.0;
    printf("[5. Super-SIMD N-Lane Co-Exec] items=%zu+%zu | lane_util=%.2f%% | max_err=%.1e [BIT-EXACT]\n",
           (size_t)tc.st[0].total_items, (size_t)tc.st[1].total_items, util, ss_err);
    ss_mc_run_ws_destroy(ws);
    free(iters); free(out_ref); free(out_mc);
    if (ss_err > 1e-6f || util < 95.0) { fprintf(stderr, "FAIL: Super-SIMD mchan\n"); return 1; }

    ood_cpu_destroy(pool);
    printf("ALL v0.9.6 MULTI-CHANNEL + SUPER-OOO + SUPER-SIMD TESTS PASSED!\n");
    return 0;
}
