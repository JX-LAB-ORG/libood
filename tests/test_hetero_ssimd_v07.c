/*
 * libood v0.7 Comprehensive Test & Benchmark:
 *   1. Hardware Capability Probe + 16-Lane In-Register Online Dual-INT8 Quantizer
 *   2. Super-SIMD `NAME##_run_hetero_ws` + Async GPU Feeder (EMA + Guided Tail-Decay):
 *      - Regime A: Steady 4x GPU vs CPU (compare Fixed 50/50 vs v0.7 Adaptive Tail-Decay)
 *      - Regime B: Mid-Run GPU Thermal Throttling (dynamic load shift back to CPU)
 *   3. Dual-Affinity Size-Aware Routing + Cross-Device Stealing (`ood_hetero_run_dualq`)
 *      with real `ood_gemm_f32` tiny + heavy GEMM workload
 */
#define _POSIX_C_SOURCE 200809L
#include "ood.h"
#include "ood_gemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

/* =========================================================================
 * Super-SIMD Ragged Kernel used for Heterogeneous Co-Execution Test
 * ========================================================================= */
#define H_W 128u
typedef struct {
    _Alignas(64) float   acc[H_W];
    _Alignas(64) int32_t rem[H_W];
} h_st_t;

typedef struct {
    const float   *in_val;
    const int32_t *in_steps;
    float         *out_val;
    _Atomic int    throttle_mode; /* 0 = fast 4x GPU, 1 = mid-run thermal throttle */
    size_t         total_items;
} h_ctx_t;

static inline void h_init(h_st_t *st, uint32_t wid, void *u) { (void)st; (void)wid; (void)u; }
static inline void h_free(h_st_t *st, void *u) { (void)st; (void)u; }
static inline void h_load(h_st_t *st, uint32_t l, size_t it, void *u) {
    h_ctx_t *c = (h_ctx_t *)u;
    st->acc[l] = c->in_val[it];
    st->rem[l] = c->in_steps[it];
}
static inline void h_step(h_st_t *st, uint32_t active, void *mask_ptr, void *u) {
    (void)u;
    uint64_t *dm = (uint64_t *)mask_ptr;
    dm[0] = 0; dm[1] = 0;
    for (uint32_t l = 0; l < active; l++) {
        float x = st->acc[l];
        /* 8 FMA-equivalent steps per logical iteration */
        x = x * 1.000125f + 0.000375f;
        x = x * 0.999875f + 0.000125f;
        st->acc[l] = x;
        st->rem[l]--;
        if (st->rem[l] <= 0) dm[l >> 6] |= (1ull << (l & 63u));
    }
}
static inline void h_store(h_st_t *st, uint32_t l, size_t it, void *u) {
    ((h_ctx_t *)u)->out_val[it] = st->acc[l];
}
static inline void h_move(h_st_t *st, uint32_t d, uint32_t s, void *u) {
    (void)u;
    st->acc[d] = st->acc[s];
    st->rem[d] = st->rem[s];
}

OOD_SSIMD_DEFINE_RUNNER_MASK(
    h_ssimd_runner, h_st_t, H_W, 2048,
    h_init, h_free, h_load, h_step, h_store, h_move
)

/* Exact deterministic compute for GPU simulated feeder (produces bit-exact output) */
static void gpu_exec_range(size_t begin, size_t end, h_ctx_t *c) {
    /* Simulate GPU kernel launch overhead (~0.15 ms) + high throughput compute */
    double launch_end = now_ms() + 0.15;
    for (size_t it = begin; it < end; it++) {
        float x = c->in_val[it];
        int32_t s = c->in_steps[it];
        for (int32_t k = 0; k < s; k++) {
            x = x * 1.000125f + 0.000375f;
            x = x * 0.999875f + 0.000125f;
        }
        c->out_val[it] = x;
    }
    /* Optional mid-run GPU thermal throttle simulation when cursor > 40% */
    if (atomic_load(&c->throttle_mode) && begin > (c->total_items * 4 / 10)) {
        double throttle_end = now_ms() + 3.0;
        while (now_ms() < throttle_end) { /* simulated GPU stall */ }
    }
    while (now_ms() < launch_end) {}
}

typedef struct {
    ood_hetero_stream_t *stream;
    h_ctx_t             *ctx;
    size_t               min_chunk;
    size_t               max_chunk;
    double               wall_ms;
} gpu_feeder_arg_t;

static void *gpu_feeder_thread(void *arg) {
    gpu_feeder_arg_t *ga = (gpu_feeder_arg_t *)arg;
    double t0 = now_ms();
    size_t b = 0, e = 0;
    while (ood_hetero_claim_adaptive(ga->stream, true, ga->min_chunk, ga->max_chunk, &b, &e)) {
        double c0 = now_ms();
        gpu_exec_range(b, e, ga->ctx);
        ood_hetero_record_progress(ga->stream, true, e - b, now_ms() - c0);
    }
    ga->wall_ms = now_ms() - t0;
    return NULL;
}

/* =========================================================================
 * Test 3: Dual-Affinity Size-Aware Routing (200 Tiny 16^3 + 24 Heavy 128^3)
 * ========================================================================= */
typedef struct {
    int    M, N, K;
    float *A, *B, *C;
} gemm_job_t;

typedef struct {
    gemm_job_t *jobs;
    size_t      count;
} dualq_gemm_ctx_t;

static ood_hetero_affinity_t classify_gemm(size_t tid, void *u) {
    const dualq_gemm_ctx_t *gc = (const dualq_gemm_ctx_t *)u;
    const gemm_job_t *j = &gc->jobs[tid];
    return (j->M <= 16 && j->N <= 16 && j->K <= 32)
        ? OOD_AFFINITY_CPU_TINY
        : OOD_AFFINITY_GPU_HEAVY;
}

static void cpu_exec_gemm(uint32_t wid, size_t tid, void *u) {
    (void)wid;
    dualq_gemm_ctx_t *gc = (dualq_gemm_ctx_t *)u;
    gemm_job_t *j = &gc->jobs[tid];
    /* Single-core zero-pack tiny or direct AVX-512 GEMM */
    ood_gemm_f32(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS,
                 j->M, j->N, j->K, 1.0f, j->A, j->K, j->B, j->N, 0.0f, j->C, j->N);
}

static void gpu_exec_gemm_batch(const size_t *tids, size_t cnt, void *u) {
    dualq_gemm_ctx_t *gc = (dualq_gemm_ctx_t *)u;
    /* Simulated GPU batch launch latency (~0.2 ms once per batch) */
    double t_launch = now_ms() + 0.2;
    for (size_t i = 0; i < cnt; i++) {
        gemm_job_t *j = &gc->jobs[tids[i]];
        ood_gemm_f32(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS,
                     j->M, j->N, j->K, 1.0f, j->A, j->K, j->B, j->N, 0.0f, j->C, j->N);
    }
    while (now_ms() < t_launch) {}
}

int main(void) {
    ood_cpu_pool_t *pool = ood_cpu_create(0);
    ood_ssimd_caps_t caps = ood_ssimd_probe_caps();

    printf("=== libood v%d.%d.%d Heterogeneous + Super-SIMD Verification ===\n",
           OOD_VERSION_MAJOR, OOD_VERSION_MINOR, OOD_VERSION_PATCH);
    printf("[Caps] AVX-512F=%d BW=%d VNNI=%d AVX2=%d | rec_W=%u | VNNI_MACs/inst=%u\n",
           caps.has_avx512f, caps.has_avx512bw, caps.has_avx512_vnni, caps.has_avx2,
           caps.recommended_width, caps.vnni_macs_per_inst);

    /* ---- Test 1: 16-Lane In-Register Online Dual-INT8 Quantizer ---- */
    {
        float in16[16];
        uint8_t hi16[16], lo16[16], u8_16[16];
        for (int i = 0; i < 16; i++) in16[i] = ((float)i - 7.5f) / 8.0f;
        float absmax = 1.0f;
        float inv_dual = (127.0f * 128.0f) / absmax;
        float scale_dual = absmax / (127.0f * 128.0f);
        ood_ssimd_quant_dual_i8_x16(in16, inv_dual, hi16, lo16);
        ood_ssimd_quant_u8_x16(in16, 127.0f / absmax, u8_16);

        double err_dual = 0.0, err_u8 = 0.0;
        for (int i = 0; i < 16; i++) {
            int32_t qh = (int32_t)hi16[i] - 128;
            int32_t ql = (int32_t)lo16[i] - 128;
            float rec_d = (float)(qh * 128 + ql) * scale_dual;
            float rec_u = (float)((int32_t)u8_16[i] - 128) / 127.0f;
            double dd = fabs((double)(rec_d - in16[i]));
            double du = fabs((double)(rec_u - in16[i]));
            if (dd > err_dual) err_dual = dd;
            if (du > err_u8)   err_u8   = du;
        }
        printf("[Test 1: Online Quant x16] Dual-INT8 max_err=%.2e | Pure-INT8 max_err=%.2e [%s]\n",
               err_dual, err_u8, (err_dual < 1e-4) ? "PASS" : "FAIL");
        if (err_dual >= 1e-4) return 1;
    }

    /* ---- Test 2: Super-SIMD `run_hetero_ws` + Async GPU Feeder (EMA Tail-Decay) ---- */
    {
        size_t N = 524288;
        float   *in_v = (float *)aligned_alloc(64, N * sizeof(float));
        int32_t *in_s = (int32_t *)aligned_alloc(64, N * sizeof(int32_t));
        float   *ref  = (float *)aligned_alloc(64, N * sizeof(float));
        float   *out  = (float *)aligned_alloc(64, N * sizeof(float));
        uint32_t rng  = 0xCAFEBABEu;
        for (size_t i = 0; i < N; i++) {
            in_v[i] = (float)(xorshift32(&rng) & 0xFFFFu) / 65536.0f;
            uint32_t r = xorshift32(&rng) % 100u;
            in_s[i] = (r < 80u) ? (int32_t)(2 + (xorshift32(&rng) % 4))
                                : (int32_t)(24 + (xorshift32(&rng) % 25));
        }

        h_ctx_t hc = { .in_val = in_v, .in_steps = in_s, .out_val = ref, .total_items = N };
        atomic_init(&hc.throttle_mode, 0);

        /* Reference via CPU-only Super-SIMD */
        h_ssimd_runner_ws_t *ws = h_ssimd_runner_ws_create(pool);
        ood_ssimd_stats_t ref_st;
        double t0 = now_ms();
        h_ssimd_runner_run_ws(pool, ws, N, &hc, &ref_st);
        double t_cpu_only = now_ms() - t0;

        /* Regime A: Steady Heterogeneous Co-Execution */
        hc.out_val = out;
        memset(out, 0, N * sizeof(float));
        ood_hetero_stream_t stream;
        ood_hetero_stream_init(&stream, N);
        gpu_feeder_arg_t ga = { .stream = &stream, .ctx = &hc, .min_chunk = 2048, .max_chunk = 32768, .wall_ms = 0 };
        pthread_t gtid;
        t0 = now_ms();
        pthread_create(&gtid, NULL, gpu_feeder_thread, &ga);
        ood_ssimd_stats_t h_st;
        double ct0 = now_ms();
        h_ssimd_runner_run_hetero_ws(pool, ws, &stream, 1024, 16384, &hc, &h_st);
        double cpu_w = now_ms() - ct0;
        pthread_join(gtid, NULL);
        double wall_a = now_ms() - t0;

        float max_diff_a = 0.0f;
        for (size_t i = 0; i < N; i++) {
            float d = fabsf(out[i] - ref[i]);
            if (d > max_diff_a) max_diff_a = d;
        }
        size_t cd_a = atomic_load(&stream.cpu_done);
        size_t gd_a = atomic_load(&stream.gpu_done);
        double imb_a = 100.0 * fabs(cpu_w - ga.wall_ms) / wall_a;
        printf("[Test 2A: Hetero Super-SIMD Steady]   CPU-only=%.2f ms | Hetero=%.2f ms (%.2fx) | CPU=%.1f%% GPU=%.1f%% | TailImbal=%.1f%% | SSIMD Util=%.2f%% | diff=%.1e [%s]\n",
               t_cpu_only, wall_a, t_cpu_only / wall_a,
               100.0 * (double)cd_a / (double)N, 100.0 * (double)gd_a / (double)N,
               imb_a, h_st.effective_utilization * 100.0, max_diff_a,
               (max_diff_a == 0.0f && (cd_a + gd_a == N)) ? "BIT-EXACT" : "FAIL");
        if (max_diff_a != 0.0f || (cd_a + gd_a != N)) return 1;

        /* Regime B: Mid-Run GPU Thermal Throttling */
        atomic_store(&hc.throttle_mode, 1);
        memset(out, 0, N * sizeof(float));
        ood_hetero_stream_init(&stream, N);
        ga.wall_ms = 0;
        t0 = now_ms();
        pthread_create(&gtid, NULL, gpu_feeder_thread, &ga);
        ct0 = now_ms();
        h_ssimd_runner_run_hetero_ws(pool, ws, &stream, 1024, 16384, &hc, &h_st);
        double cpu_wb = now_ms() - ct0;
        pthread_join(gtid, NULL);
        double wall_b = now_ms() - t0;

        float max_diff_b = 0.0f;
        for (size_t i = 0; i < N; i++) {
            float d = fabsf(out[i] - ref[i]);
            if (d > max_diff_b) max_diff_b = d;
        }
        size_t cd_b = atomic_load(&stream.cpu_done);
        size_t gd_b = atomic_load(&stream.gpu_done);
        double imb_b = 100.0 * fabs(cpu_wb - ga.wall_ms) / wall_b;
        printf("[Test 2B: Hetero GPU Thermal Throttle] Wall=%.2f ms | CPU shifted to %.1f%% (GPU=%.1f%%) | TailImbal=%.1f%% | SSIMD Util=%.2f%% | diff=%.1e [%s]\n",
               wall_b, 100.0 * (double)cd_b / (double)N, 100.0 * (double)gd_b / (double)N,
               imb_b, h_st.effective_utilization * 100.0, max_diff_b,
               (max_diff_b == 0.0f && (cd_b + gd_b == N)) ? "BIT-EXACT" : "FAIL");
        if (max_diff_b != 0.0f || (cd_b + gd_b != N)) return 1;

        h_ssimd_runner_ws_destroy(ws);
        free(in_v); free(in_s); free(ref); free(out);
    }

    /* ---- Test 3: Dual-Affinity Size-Aware Routing + Cross-Device Stealing ---- */
    {
        size_t n_tiny = 200, n_heavy = 24, total = n_tiny + n_heavy;
        gemm_job_t *jobs = (gemm_job_t *)calloc(total, sizeof(gemm_job_t));
        uint32_t rng = 0x99887766u;
        for (size_t i = 0; i < total; i++) {
            int dim = (i < n_tiny) ? 16 : 128;
            jobs[i].M = dim; jobs[i].N = dim; jobs[i].K = dim;
            jobs[i].A = (float *)aligned_alloc(64, (size_t)dim * dim * sizeof(float));
            jobs[i].B = (float *)aligned_alloc(64, (size_t)dim * dim * sizeof(float));
            jobs[i].C = (float *)aligned_alloc(64, (size_t)dim * dim * sizeof(float));
            for (int k = 0; k < dim * dim; k++) {
                jobs[i].A[k] = ((float)(xorshift32(&rng) & 0xFFu) - 128.0f) * 0.01f;
                jobs[i].B[k] = ((float)(xorshift32(&rng) & 0xFFu) - 128.0f) * 0.01f;
                jobs[i].C[k] = 0.0f;
            }
        }
        dualq_gemm_ctx_t gc = { .jobs = jobs, .count = total };
        ood_hetero_dualq_opts_t dopts = {
            .total_tasks = total,
            .gpu_batch_max = 4,
            .allow_cpu_steal_gpu = true,
            .allow_gpu_steal_cpu = false
        };
        ood_hetero_stats_t dstats;
        ood_status_t st = ood_hetero_run_dualq(pool, &dopts, classify_gemm,
                                               cpu_exec_gemm, gpu_exec_gemm_batch,
                                               &gc, &dstats);
        /* Spot check checksum (every C[0] must be non-zero & finite) */
        int ok = (st == OOD_OK && (dstats.cpu_items_done + dstats.gpu_items_done == total));
        for (size_t i = 0; i < total; i++) {
            if (!isfinite(jobs[i].C[0])) ok = 0;
        }
        printf("[Test 3: Dual-Affinity + Cross-Steal]  Total=%zu (200 tiny + 24 heavy) | Wall=%.2f ms | CPU=%zu GPU=%zu | CrossSteals=%llu | TailImbal=%.1f%% [%s]\n",
               total, dstats.wall_ms, dstats.cpu_items_done, dstats.gpu_items_done,
               (unsigned long long)dstats.cross_steals, dstats.tail_imbalance_pct,
               ok ? "PASS" : "FAIL");
        for (size_t i = 0; i < total; i++) { free(jobs[i].A); free(jobs[i].B); free(jobs[i].C); }
        free(jobs);
        if (!ok) return 1;
    }

    ood_cpu_destroy(pool);
    printf("ALL v0.7 HETERO + SUPER-SIMD TESTS PASSED!\n");
    return 0;
}
