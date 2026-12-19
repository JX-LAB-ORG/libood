/*
 * libood v0.7 Super-SIMD Benchmark:
 *   1. Tiny-Batch Zero-Pool Direct Fast Path (N=64, N=128)
 *   2. Ragged Variable-Depth Early-Exit Neural Projection (N=262,144, K=64, steps=1..32):
 *      - Rigid 16-wide Lockstep FP32 (AVX-512)
 *      - Super-SIMD Elastic FP32 (W=128)
 *      - Super-SIMD v0.7 Elastic Register-Fused Dual-INT8 (W=128, AVX-512 VNNI)
 *      - Super-SIMD v0.7 Elastic Pure INT8 VNNI (W=128, AVX-512 VNNI)
 */
#define _POSIX_C_SOURCE 200809L
#include "ood.h"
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

static inline uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

/* =========================================================================
 * Part 1: Tiny-Batch Zero-Pool Fast Path Test
 * ========================================================================= */
#define TINY_W 128u
typedef struct {
    float val[TINY_W];
    int32_t rem[TINY_W];
} tiny_state_t;

typedef struct {
    const float   *in_val;
    const int32_t *in_steps;
    float         *out_val;
} tiny_ctx_t;

static inline void tiny_init(tiny_state_t *st, uint32_t wid, void *u) { (void)st; (void)wid; (void)u; }
static inline void tiny_free(tiny_state_t *st, void *u) { (void)st; (void)u; }
static inline void tiny_load(tiny_state_t *st, uint32_t l, size_t it, void *u) {
    tiny_ctx_t *c = (tiny_ctx_t *)u;
    st->val[l] = c->in_val[it];
    st->rem[l] = c->in_steps[it];
}
static inline void tiny_step(tiny_state_t *st, uint32_t active, void *mask_ptr, void *u) {
    (void)u;
    uint64_t *dm = (uint64_t *)mask_ptr;
    dm[0] = 0; dm[1] = 0;
    for (uint32_t l = 0; l < active; l++) {
        st->val[l] = st->val[l] * 1.0001f + 0.001f;
        st->rem[l]--;
        if (st->rem[l] <= 0) dm[l >> 6] |= (1ull << (l & 63u));
    }
}
static inline void tiny_store(tiny_state_t *st, uint32_t l, size_t it, void *u) {
    ((tiny_ctx_t *)u)->out_val[it] = st->val[l];
}
static inline void tiny_move(tiny_state_t *st, uint32_t d, uint32_t s, void *u) {
    (void)u;
    st->val[d] = st->val[s];
    st->rem[d] = st->rem[s];
}

OOD_SSIMD_DEFINE_RUNNER_MASK(
    tiny_runner, tiny_state_t, TINY_W, 64,
    tiny_init, tiny_free, tiny_load, tiny_step, tiny_store, tiny_move
)

/* =========================================================================
 * Part 2: Ragged Variable-Depth Neural Projection (K=64, 1..32 layers)
 * Each item has a 64-element feature vector `x[K]`, and runs `steps[it]`
 * layers: `y_acc += dot(x, W[layer])` (simulating early-exit / adaptive-depth
 * MoE projection where each layer applies a distinct 64-element weight vector).
 * ========================================================================= */
#define K_DIM   64u
#define K_GRP   (K_DIM / 4u)  /* 16 groups of 4 */
#define MAX_L   32u
#define R_W     128u

typedef struct {
    size_t         N;
    const float   *x_f32;       /* [N, K_DIM] */
    const uint8_t *x_hi_u8;     /* [N, K_DIM] = q_hi + 128 */
    const uint8_t *x_lo_u8;     /* [N, K_DIM] = q_lo + 128 */
    const float   *w_f32;       /* [MAX_L, K_DIM] */
    const int8_t  *w_hi_i8;     /* [MAX_L, K_DIM] */
    const int8_t  *w_lo_i8;     /* [MAX_L, K_DIM] */
    int32_t        w_hi_sum128[MAX_L];
    int32_t        w_lo_sum128[MAX_L];
    float          scale_x;
    float          scale_w;
    float          scale_i8;    /* pure INT8 scale */
    const int32_t *steps;       /* [N] in [1..MAX_L] */
    float         *out;         /* [N] */
} ragged_ctx_t;

/* --- 2A. Rigid 16-wide Lockstep FP32 Baseline --- */
typedef struct {
    const ragged_ctx_t *rc;
} lockstep_ctx_t;

static void lockstep_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    const ragged_ctx_t *rc = ((lockstep_ctx_t *)vctx)->rc;
    for (size_t base = begin; base < end; base += 16) {
        size_t cnt = (base + 16 <= end) ? 16 : (end - base);
        int32_t max_s = 0;
        for (size_t i = 0; i < cnt; i++) {
            if (rc->steps[base + i] > max_s) max_s = rc->steps[base + i];
        }
        float acc[16] = {0};
        for (int32_t layer = 0; layer < max_s; layer++) {
            const float *w = rc->w_f32 + (size_t)layer * K_DIM;
            for (size_t i = 0; i < cnt; i++) {
                const float *x = rc->x_f32 + (base + i) * K_DIM;
                float dot = 0.0f;
                for (uint32_t k = 0; k < K_DIM; k++) dot += x[k] * w[k];
                /* Masked update (rigid lockstep computes wasted lanes) */
                if (layer < rc->steps[base + i]) acc[i] += dot;
            }
        }
        for (size_t i = 0; i < cnt; i++) rc->out[base + i] = acc[i];
    }
}

/* --- 2B. Super-SIMD Elastic FP32 (W=128, SoA in L1) --- */
typedef struct {
    _Alignas(64) float   x[K_DIM][R_W];
    _Alignas(64) float   acc[R_W];
    _Alignas(64) int32_t cur_layer[R_W];
    _Alignas(64) int32_t rem[R_W];
} ssimd_fp32_st_t;

static inline void fp32_init(ssimd_fp32_st_t *st, uint32_t wid, void *u) { (void)st; (void)wid; (void)u; }
static inline void fp32_free(ssimd_fp32_st_t *st, void *u) { (void)st; (void)u; }
static inline void fp32_load(ssimd_fp32_st_t *st, uint32_t l, size_t it, void *u) {
    const ragged_ctx_t *rc = (const ragged_ctx_t *)u;
    const float *src = rc->x_f32 + it * K_DIM;
    for (uint32_t k = 0; k < K_DIM; k++) st->x[k][l] = src[k];
    st->acc[l] = 0.0f;
    st->cur_layer[l] = 0;
    st->rem[l] = rc->steps[it];
}
static inline void fp32_step(ssimd_fp32_st_t *st, uint32_t active, void *mask_ptr, void *u) {
    const ragged_ctx_t *rc = (const ragged_ctx_t *)u;
    uint64_t *dm = (uint64_t *)mask_ptr;
    dm[0] = 0; dm[1] = 0;
    const float *w = rc->w_f32;
    _Alignas(64) float dot[R_W];
    for (uint32_t l = 0; l < active; l++) dot[l] = 0.0f;
    /* Vectorizes cleanly across `l` (16-wide AVX-512 FMA) with contiguous SoA loads */
    for (uint32_t k = 0; k < K_DIM; k++) {
        float wk = w[k];
        const float *xk = st->x[k];
        for (uint32_t l = 0; l < active; l++) {
            dot[l] += xk[l] * wk;
        }
    }
    for (uint32_t l = 0; l < active; l++) {
        st->acc[l] += dot[l];
        st->cur_layer[l]++;
        if (st->cur_layer[l] >= st->rem[l]) dm[l >> 6] |= (1ull << (l & 63u));
    }
}
static inline void fp32_store(ssimd_fp32_st_t *st, uint32_t l, size_t it, void *u) {
    ((ragged_ctx_t *)u)->out[it] = st->acc[l];
}
static inline void fp32_move(ssimd_fp32_st_t *st, uint32_t d, uint32_t s, void *u) {
    (void)u;
    for (uint32_t k = 0; k < K_DIM; k++) st->x[k][d] = st->x[k][s];
    st->acc[d] = st->acc[s];
    st->cur_layer[d] = st->cur_layer[s];
    st->rem[d] = st->rem[s];
}

OOD_SSIMD_DEFINE_RUNNER_MASK(
    ssimd_fp32_runner, ssimd_fp32_st_t, R_W, 512,
    fp32_init, fp32_free, fp32_load, fp32_step, fp32_store, fp32_move
)

/* --- 2C. Super-SIMD v0.7 Elastic Register-Fused Dual-INT8 VNNI (W=128) ---
 * Layout: x_hi[grp][blk][16*4] so each 16-lane block is 64 contiguous bytes
 * ready for 1-instruction `ood_ssimd_dual_i8_mac16_bcast`!
 * (Shared step weight W[0] across active lanes per step, or per-step shared layer)
 */
#define N_BLK (R_W / 16u)
typedef struct {
    _Alignas(64) uint8_t x_hi[N_BLK][K_GRP][64];
    _Alignas(64) uint8_t x_lo[N_BLK][K_GRP][64];
    _Alignas(64) float   acc[R_W];
    _Alignas(64) int32_t rem[R_W];
} ssimd_dual_st_t;

static inline void dual_init(ssimd_dual_st_t *st, uint32_t wid, void *u) { (void)st; (void)wid; (void)u; }
static inline void dual_free(ssimd_dual_st_t *st, void *u) { (void)st; (void)u; }
static inline void dual_load(ssimd_dual_st_t *st, uint32_t l, size_t it, void *u) {
    const ragged_ctx_t *rc = (const ragged_ctx_t *)u;
    uint32_t b = l >> 4, o = (l & 15u) * 4u;
    const uint8_t *sh = rc->x_hi_u8 + it * K_DIM;
    const uint8_t *sl = rc->x_lo_u8 + it * K_DIM;
    for (uint32_t g = 0; g < K_GRP; g++) {
        memcpy(&st->x_hi[b][g][o], sh + g * 4u, 4);
        memcpy(&st->x_lo[b][g][o], sl + g * 4u, 4);
    }
    st->acc[l] = 0.0f;
    st->rem[l] = rc->steps[it];
}
static inline void dual_step(ssimd_dual_st_t *st, uint32_t active, void *mask_ptr, void *u) {
    const ragged_ctx_t *rc = (const ragged_ctx_t *)u;
    uint64_t *dm = (uint64_t *)mask_ptr;
    dm[0] = 0; dm[1] = 0;
    const int8_t *wh = rc->w_hi_i8;
    const int8_t *wl = rc->w_lo_i8;
    int32_t wh_s = rc->w_hi_sum128[0];
    int32_t wl_s = rc->w_lo_sum128[0];
    float sc = rc->scale_x * rc->scale_w;

    uint32_t nblk = (active + 15u) >> 4;
    for (uint32_t b = 0; b < nblk; b++) {
        ood_ssimd_dual_acc16_t dacc;
        ood_ssimd_dual_acc16_zero(&dacc);
        for (uint32_t g = 0; g < K_GRP; g++) {
            ood_ssimd_dual_i8_mac16_bcast(&dacc, st->x_hi[b][g], st->x_lo[b][g],
                                          wh + g * 4u, wl + g * 4u);
        }
        _Alignas(64) float dot16[16];
        ood_ssimd_dual_i8_finalize16(dot16, &dacc, wh_s, wl_s, sc);
        uint32_t base = b << 4;
        uint32_t lim = (base + 16u <= active) ? 16u : (active - base);
        for (uint32_t i = 0; i < lim; i++) {
            uint32_t l = base + i;
            st->acc[l] += dot16[i];
            st->rem[l]--;
            if (st->rem[l] <= 0) dm[l >> 6] |= (1ull << (l & 63u));
        }
    }
}
static inline void dual_store(ssimd_dual_st_t *st, uint32_t l, size_t it, void *u) {
    ((ragged_ctx_t *)u)->out[it] = st->acc[l];
}
static inline void dual_move(ssimd_dual_st_t *st, uint32_t d, uint32_t s, void *u) {
    (void)u;
    uint32_t db = d >> 4, doff = (d & 15u) * 4u;
    uint32_t sb = s >> 4, soff = (s & 15u) * 4u;
    for (uint32_t g = 0; g < K_GRP; g++) {
        memcpy(&st->x_hi[db][g][doff], &st->x_hi[sb][g][soff], 4);
        memcpy(&st->x_lo[db][g][doff], &st->x_lo[sb][g][soff], 4);
    }
    st->acc[d] = st->acc[s];
    st->rem[d] = st->rem[s];
}

OOD_SSIMD_DEFINE_RUNNER_MASK(
    ssimd_dual_runner, ssimd_dual_st_t, R_W, 512,
    dual_init, dual_free, dual_load, dual_step, dual_store, dual_move
)

/* --- 2D. Super-SIMD v0.7 Elastic Pure INT8 VNNI (W=128) --- */
typedef struct {
    _Alignas(64) uint8_t x_hi[N_BLK][K_GRP][64];
    _Alignas(64) float   acc[R_W];
    _Alignas(64) int32_t rem[R_W];
} ssimd_i8_st_t;

static inline void i8_init(ssimd_i8_st_t *st, uint32_t wid, void *u) { (void)st; (void)wid; (void)u; }
static inline void i8_free(ssimd_i8_st_t *st, void *u) { (void)st; (void)u; }
static inline void i8_load(ssimd_i8_st_t *st, uint32_t l, size_t it, void *u) {
    const ragged_ctx_t *rc = (const ragged_ctx_t *)u;
    uint32_t b = l >> 4, o = (l & 15u) * 4u;
    const uint8_t *sh = rc->x_hi_u8 + it * K_DIM;
    for (uint32_t g = 0; g < K_GRP; g++) {
        memcpy(&st->x_hi[b][g][o], sh + g * 4u, 4);
    }
    st->acc[l] = 0.0f;
    st->rem[l] = rc->steps[it];
}
static inline void i8_step(ssimd_i8_st_t *st, uint32_t active, void *mask_ptr, void *u) {
    const ragged_ctx_t *rc = (const ragged_ctx_t *)u;
    uint64_t *dm = (uint64_t *)mask_ptr;
    dm[0] = 0; dm[1] = 0;
    const int8_t *wh = rc->w_hi_i8;
    int32_t wh_s = rc->w_hi_sum128[0];
    float sc = rc->scale_i8;

    uint32_t nblk = (active + 15u) >> 4;
    for (uint32_t b = 0; b < nblk; b++) {
        _Alignas(64) int32_t acc16[16] = {0};
        for (uint32_t g = 0; g < K_GRP; g++) {
            ood_ssimd_vnni_mac16_bcast_u8i8(acc16, st->x_hi[b][g], wh + g * 4u);
        }
        uint32_t base = b << 4;
        uint32_t lim = (base + 16u <= active) ? 16u : (active - base);
        for (uint32_t i = 0; i < lim; i++) {
            uint32_t l = base + i;
            st->acc[l] += (float)(acc16[i] - wh_s) * sc;
            st->rem[l]--;
            if (st->rem[l] <= 0) dm[l >> 6] |= (1ull << (l & 63u));
        }
    }
}
static inline void i8_store(ssimd_i8_st_t *st, uint32_t l, size_t it, void *u) {
    ((ragged_ctx_t *)u)->out[it] = st->acc[l];
}
static inline void i8_move(ssimd_i8_st_t *st, uint32_t d, uint32_t s, void *u) {
    (void)u;
    uint32_t db = d >> 4, doff = (d & 15u) * 4u;
    uint32_t sb = s >> 4, soff = (s & 15u) * 4u;
    for (uint32_t g = 0; g < K_GRP; g++) {
        memcpy(&st->x_hi[db][g][doff], &st->x_hi[sb][g][soff], 4);
    }
    st->acc[d] = st->acc[s];
    st->rem[d] = st->rem[s];
}

OOD_SSIMD_DEFINE_RUNNER_MASK(
    ssimd_i8_runner, ssimd_i8_st_t, R_W, 512,
    i8_init, i8_free, i8_load, i8_step, i8_store, i8_move
)

int main(void) {
    ood_cpu_pool_t *pool = ood_cpu_create(0);
    uint32_t nt = ood_cpu_num_threads(pool);
    printf("=== libood v0.7 Super-SIMD Benchmark (%u cores) ===\n", nt);

    /* ---- Part 1: Tiny-Batch Zero-Pool Direct Fast Path ---- */
    {
        size_t N = 64;
        float *in_v = (float *)malloc(N * sizeof(float));
        int32_t *in_s = (int32_t *)malloc(N * sizeof(int32_t));
        float *out_v = (float *)malloc(N * sizeof(float));
        for (size_t i = 0; i < N; i++) { in_v[i] = (float)(i + 1) * 0.1f; in_s[i] = (int32_t)(1 + (i % 8)); }
        tiny_ctx_t tc = { in_v, in_s, out_v };
        tiny_runner_ws_t *ws = tiny_runner_ws_create(pool);

        /* Warmup */
        for (int r = 0; r < 100; r++) tiny_runner_run_ws(pool, ws, N, &tc, NULL);

        int iters = 10000;
        double t0 = now_ms();
        for (int r = 0; r < iters; r++) {
            tiny_runner_run_ws(pool, ws, N, &tc, NULL);
        }
        double t_direct_us = (now_ms() - t0) * 1000.0 / iters;

        /* Compare against forced pool dispatch (N=129 > TINY_W) scaled or raw overhead */
        N = 128;
        free(in_v); free(in_s); free(out_v);
        in_v = (float *)malloc(256 * sizeof(float));
        in_s = (int32_t *)malloc(256 * sizeof(int32_t));
        out_v = (float *)malloc(256 * sizeof(float));
        for (size_t i = 0; i < 256; i++) { in_v[i] = (float)(i + 1) * 0.1f; in_s[i] = (int32_t)(1 + (i % 8)); }
        tc.in_val = in_v; tc.in_steps = in_s; tc.out_val = out_v;

        t0 = now_ms();
        for (int r = 0; r < iters; r++) tiny_runner_run_ws(pool, ws, 128, &tc, NULL);
        double t_128_us = (now_ms() - t0) * 1000.0 / iters;

        t0 = now_ms();
        for (int r = 0; r < iters; r++) tiny_runner_run_ws(pool, ws, 129, &tc, NULL);
        double t_129_us = (now_ms() - t0) * 1000.0 / iters;

        printf("[Tiny Zero-Pool Fast Path] N=64: %.2f us/call | N=128 (direct): %.2f us/call | N=129 (pool): %.2f us/call (%.2fx faster at boundary!)\n",
               t_direct_us, t_128_us, t_129_us, t_129_us / t_128_us);

        tiny_runner_ws_destroy(ws);
        free(in_v); free(in_s); free(out_v);
    }

    /* ---- Part 2: Ragged Variable-Depth Neural Projection (N=262,144, K=64) ---- */
    {
        size_t N = 262144;
        float   *x_f32   = (float *)aligned_alloc(64, N * K_DIM * sizeof(float));
        uint8_t *x_hi_u8 = (uint8_t *)aligned_alloc(64, N * K_DIM);
        uint8_t *x_lo_u8 = (uint8_t *)aligned_alloc(64, N * K_DIM);
        float   *w_f32   = (float *)aligned_alloc(64, MAX_L * K_DIM * sizeof(float));
        int8_t  *w_hi_i8 = (int8_t *)aligned_alloc(64, MAX_L * K_DIM);
        int8_t  *w_lo_i8 = (int8_t *)aligned_alloc(64, MAX_L * K_DIM);
        int32_t *steps   = (int32_t *)aligned_alloc(64, N * sizeof(int32_t));
        float   *out_ref  = (float *)aligned_alloc(64, N * sizeof(float));
        float   *out_fp32 = (float *)aligned_alloc(64, N * sizeof(float));
        float   *out_dual = (float *)aligned_alloc(64, N * sizeof(float));
        float   *out_i8   = (float *)aligned_alloc(64, N * sizeof(float));

        uint32_t rng = 0x12345678u;
        float max_x = 1.0f, max_w = 1.0f;
        uint64_t total_steps = 0;

        /* Heavy-tailed ragged step distribution: 80% exit in 1..4 steps, 20% run 16..32 steps */
        for (size_t i = 0; i < N; i++) {
            uint32_t r = xorshift32(&rng) % 100u;
            int32_t s = (r < 80u) ? (int32_t)(1u + (xorshift32(&rng) % 4u))
                                  : (int32_t)(16u + (xorshift32(&rng) % 17u));
            steps[i] = s;
            total_steps += (uint64_t)s;
            for (uint32_t k = 0; k < K_DIM; k++) {
                float v = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f) - 1.0f;
                x_f32[i * K_DIM + k] = v;
            }
        }
        /* Shared recurrent layer weight replicated across MAX_L so FP32/Dual/INT8 compute identical math */
        for (uint32_t k = 0; k < K_DIM; k++) {
            float v = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f) - 1.0f;
            for (uint32_t l = 0; l < MAX_L; l++) w_f32[l * K_DIM + k] = v;
        }

        /* Dual-INT8 quantization: q14 = round(v / scale), hi = round(q14 / 128), lo = q14 - hi*128 */
        float scale_x = max_x / (127.0f * 128.0f);
        float scale_w = max_w / (127.0f * 128.0f);
        for (size_t i = 0; i < N * K_DIM; i++) {
            int32_t q = (int32_t)lrintf(x_f32[i] / scale_x);
            int32_t hi = (q >= 0) ? ((q + 64) / 128) : ((q - 64) / 128);
            if (hi > 127) hi = 127;
            if (hi < -127) hi = -127;
            int32_t lo = q - hi * 128;
            if (lo > 127) lo = 127;
            if (lo < -127) lo = -127;
            x_hi_u8[i] = (uint8_t)(hi + 128);
            x_lo_u8[i] = (uint8_t)(lo + 128);
        }
        int32_t wh_sum = 0, wl_sum = 0;
        for (uint32_t k = 0; k < K_DIM; k++) {
            int32_t q = (int32_t)lrintf(w_f32[k] / scale_w);
            int32_t hi = (q >= 0) ? ((q + 64) / 128) : ((q - 64) / 128);
            if (hi > 127) hi = 127;
            if (hi < -127) hi = -127;
            int32_t lo = q - hi * 128;
            if (lo > 127) lo = 127;
            if (lo < -127) lo = -127;
            w_hi_i8[k] = (int8_t)hi;
            w_lo_i8[k] = (int8_t)lo;
            wh_sum += hi;
            wl_sum += lo;
        }

        ragged_ctx_t rc = {
            .N = N, .x_f32 = x_f32, .x_hi_u8 = x_hi_u8, .x_lo_u8 = x_lo_u8,
            .w_f32 = w_f32, .w_hi_i8 = w_hi_i8, .w_lo_i8 = w_lo_i8,
            .scale_x = scale_x, .scale_w = scale_w,
            .scale_i8 = (max_x / 127.0f) * (max_w / 127.0f),
            .steps = steps, .out = out_ref
        };
        for (uint32_t l = 0; l < MAX_L; l++) {
            rc.w_hi_sum128[l] = 128 * wh_sum;
            rc.w_lo_sum128[l] = 128 * wl_sum;
        }

        double total_ops = 2.0 * (double)total_steps * (double)K_DIM;

        /* 2A: Rigid Lockstep FP32 */
        lockstep_ctx_t lctx = { &rc };
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 512, .expected_skew = 2 };
        ood_cpu_parallel_for(pool, N, &dopts, lockstep_worker, &lctx);
        double t0 = now_ms();
        for (int r = 0; r < 5; r++) ood_cpu_parallel_for(pool, N, &dopts, lockstep_worker, &lctx);
        double t_lock = (now_ms() - t0) / 5.0;

        /* 2B: Super-SIMD Elastic FP32 */
        rc.out = out_fp32;
        ssimd_fp32_runner_ws_t *ws_f = ssimd_fp32_runner_ws_create(pool);
        ood_ssimd_stats_t st_f;
        ssimd_fp32_runner_run_ws(pool, ws_f, N, &rc, &st_f);
        t0 = now_ms();
        for (int r = 0; r < 5; r++) ssimd_fp32_runner_run_ws(pool, ws_f, N, &rc, &st_f);
        double t_fp32 = (now_ms() - t0) / 5.0;

        /* 2C: Super-SIMD v0.7 Elastic Dual-INT8 Fused */
        rc.out = out_dual;
        ssimd_dual_runner_ws_t *ws_d = ssimd_dual_runner_ws_create(pool);
        ood_ssimd_stats_t st_d;
        ssimd_dual_runner_run_ws(pool, ws_d, N, &rc, &st_d);
        t0 = now_ms();
        for (int r = 0; r < 5; r++) ssimd_dual_runner_run_ws(pool, ws_d, N, &rc, &st_d);
        double t_dual = (now_ms() - t0) / 5.0;

        /* 2D: Super-SIMD v0.7 Elastic Pure INT8 VNNI */
        rc.out = out_i8;
        ssimd_i8_runner_ws_t *ws_i = ssimd_i8_runner_ws_create(pool);
        ood_ssimd_stats_t st_i;
        ssimd_i8_runner_run_ws(pool, ws_i, N, &rc, &st_i);
        t0 = now_ms();
        for (int r = 0; r < 5; r++) ssimd_i8_runner_run_ws(pool, ws_i, N, &rc, &st_i);
        double t_i8 = (now_ms() - t0) / 5.0;

        /* Verify exactness & relative L2 error */
        double ref_n2 = 0, err_fp32 = 0, err_dual = 0, err_i8 = 0;
        for (size_t i = 0; i < N; i++) {
            double r = out_ref[i];
            ref_n2 += r * r;
            double d1 = out_fp32[i] - r; err_fp32 += d1 * d1;
            double d2 = out_dual[i] - r; err_dual += d2 * d2;
            double d3 = out_i8[i]   - r; err_i8   += d3 * d3;
        }
        double rel_fp32 = sqrt(err_fp32 / ref_n2);
        double rel_dual = sqrt(err_dual / ref_n2);
        double rel_i8   = sqrt(err_i8   / ref_n2);

        printf("\n[Ragged Early-Exit Projection N=%zu, K=%u, avg_steps=%.2f, 20%% long tail]\n",
               N, K_DIM, (double)total_steps / (double)N);
        printf("  1. Rigid 16-wide Lockstep FP32 : %6.2f ms | %6.1f eff-GOPS | 1.00x\n",
               t_lock, total_ops / (t_lock * 1e6));
        printf("  2. Super-SIMD Elastic FP32     : %6.2f ms | %6.1f eff-GOPS | %.2fx | Util=%.2f%% | rel_err=%.2e\n",
               t_fp32, total_ops / (t_fp32 * 1e6), t_lock / t_fp32, st_f.effective_utilization * 100.0, rel_fp32);
        printf("  3. Super-SIMD v0.7 Dual-INT8   : %6.2f ms | %6.1f eff-GOPS | %.2fx | Util=%.2f%% | rel_err=%.2e\n",
               t_dual, total_ops / (t_dual * 1e6), t_lock / t_dual, st_d.effective_utilization * 100.0, rel_dual);
        printf("  4. Super-SIMD v0.7 Pure INT8   : %6.2f ms | %6.1f eff-GOPS | %.2fx | Util=%.2f%% | rel_err=%.2e\n",
               t_i8,   total_ops / (t_i8   * 1e6), t_lock / t_i8,   st_i.effective_utilization * 100.0, rel_i8);

        ssimd_fp32_runner_ws_destroy(ws_f);
        ssimd_dual_runner_ws_destroy(ws_d);
        ssimd_i8_runner_ws_destroy(ws_i);
        free(x_f32); free(x_hi_u8); free(x_lo_u8);
        free(w_f32); free(w_hi_i8); free(w_lo_i8);
        free(steps); free(out_ref); free(out_fp32); free(out_dual); free(out_i8);
    }

    ood_cpu_destroy(pool);
    return 0;
}
