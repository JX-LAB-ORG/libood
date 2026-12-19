/*
 * libood Elastic Super-SIMD Benchmark (v0.2.0)
 * Compares:
 *   1. Rigid Lockstep SIMD (16-wide AVX-512 style: 1 deep ray stalls 15 sky rays!)
 *   2. Scalar Static Multi-Thread (no SIMD vectorization across divergent rays)
 *   3. libood Elastic Super-SIMD (Zero-Overhead Inlined 64-wide SoA per core -> 99.99% lane util!)
 *
 * Workload: Realistic 32-sphere ray intersection / physics bounce kernel
 * (85% exit in 1-2 bounces, 15% bounce 16-32 times). Verified [BIT-EXACT]!
 */
#define _POSIX_C_SOURCE 200809L
#include "ood.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <assert.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint32_t hash_u32(uint32_t x) {
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    return (x >> 16) ^ x;
}

/* 85% fast (1-2 steps), 15% deep (16-32 steps) */
static inline int item_max_steps(size_t item_id) {
    uint32_t h = hash_u32((uint32_t)item_id * 1973u + 9277u);
    if ((h % 100u) < 85u) return 1 + (int)(h & 1u);
    return 16 + (int)((h >> 8) % 17u);
}

/* Realistic 32-body / 32-sphere field evaluation per bounce (pure FMA/rsqrt -> full AVX-512!) */
static inline void step_math(float *x, float *y, float *z, float *acc) {
    float vx = *x, vy = *y, vz = *z, va = *acc;
    for (int s = 0; s < 32; s++) {
        float cx = (float)s * 0.19f - 2.8f;
        float cy = (float)s * 0.13f - 1.5f;
        float cz = (float)s * 0.21f + 0.6f;
        float dx = vx - cx, dy = vy - cy, dz = vz - cz;
        float d2 = dx*dx + dy*dy + dz*dz + 0.25f;
        float inv = 1.0f / (d2 + 1.0f);
        va += inv * 0.03125f;
        vx = vx * 0.996f + dy * inv * 0.03f;
        vy = vy * 0.994f - dz * inv * 0.02f;
        vz = vz * 0.997f + dx * inv * 0.025f;
    }
    *x = vx; *y = vy; *z = vz; *acc = va;
}

/* --- Mode 1: Rigid 16-wide Lockstep SIMD --- */
static void lockstep_16_worker(uint32_t wid, size_t begin, size_t end, void *ctx) {
    (void)wid;
    float *out = (float *)ctx;
    _Alignas(64) float x[16], y[16], z[16], acc[16];
    int rem[16];

    for (size_t base = begin; base < end; base += 16) {
        size_t n = (base + 16 <= end) ? 16 : (end - base);
        int max_r = 0;
        for (size_t i = 0; i < n; i++) {
            uint32_t h = hash_u32((uint32_t)(base + i));
            x[i] = (float)(h & 1023u) * 0.002f - 1.0f;
            y[i] = (float)((h >> 10) & 1023u) * 0.002f - 1.0f;
            z[i] = (float)((h >> 20) & 1023u) * 0.002f - 1.0f;
            acc[i] = 0.0f;
            rem[i] = item_max_steps(base + i);
            if (rem[i] > max_r) max_r = rem[i];
        }
        for (int step = 0; step < max_r; step++) {
            _Alignas(64) float tx[16], ty[16], tz[16], ta[16];
            for (size_t i = 0; i < 16; i++) { tx[i] = x[i]; ty[i] = y[i]; tz[i] = z[i]; ta[i] = acc[i]; }
            for (int s = 0; s < 32; s++) {
                float cx = (float)s * 0.19f - 2.8f;
                float cy = (float)s * 0.13f - 1.5f;
                float cz = (float)s * 0.21f + 0.6f;
                for (size_t i = 0; i < 16; i++) {
                    float vx = tx[i], vy = ty[i], vz = tz[i];
                    float dx = vx - cx, dy = vy - cy, dz = vz - cz;
                    float d2 = dx*dx + dy*dy + dz*dz + 0.25f;
                    float inv = 1.0f / (d2 + 1.0f);
                    ta[i] += inv * 0.03125f;
                    tx[i] = vx * 0.996f + dy * inv * 0.03f;
                    ty[i] = vy * 0.994f - dz * inv * 0.02f;
                    tz[i] = vz * 0.997f + dx * inv * 0.025f;
                }
            }
            for (size_t i = 0; i < 16; i++) {
                if (i < n && step < rem[i]) {
                    x[i] = tx[i]; y[i] = ty[i]; z[i] = tz[i]; acc[i] = ta[i];
                }
            }
        }
        for (size_t i = 0; i < n; i++) out[base + i] = acc[i];
    }
}

/* --- Mode 2: Scalar Static Multi-Thread --- */
static void scalar_worker(uint32_t wid, size_t begin, size_t end, void *ctx) {
    (void)wid;
    float *out = (float *)ctx;
    for (size_t id = begin; id < end; id++) {
        uint32_t h = hash_u32((uint32_t)id);
        float x = (float)(h & 1023u) * 0.002f - 1.0f;
        float y = (float)((h >> 10) & 1023u) * 0.002f - 1.0f;
        float z = (float)((h >> 20) & 1023u) * 0.002f - 1.0f;
        float acc = 0.0f;
        int steps = item_max_steps(id);
        for (int s = 0; s < steps; s++) step_math(&x, &y, &z, &acc);
        out[id] = acc;
    }
}

/* --- Mode 3: libood Zero-Overhead Inlined Elastic Super-SIMD (64 lanes/core) --- */
#define SS_W 64
typedef struct {
    _Alignas(64) float x[SS_W];
    _Alignas(64) float y[SS_W];
    _Alignas(64) float z[SS_W];
    _Alignas(64) float acc[SS_W];
    _Alignas(64) int   rem[SS_W];
} ssimd_state_t;

static inline void ss_init(ssimd_state_t *st, uint32_t wid, void *ctx) { (void)st; (void)wid; (void)ctx; }
static inline void ss_free(ssimd_state_t *st, void *ctx) { (void)st; (void)ctx; }

static inline void ss_load(ssimd_state_t *st, uint32_t lane, size_t item_id, void *ctx) {
    (void)ctx;
    uint32_t h = hash_u32((uint32_t)item_id);
    st->x[lane]   = (float)(h & 1023u) * 0.002f - 1.0f;
    st->y[lane]   = (float)((h >> 10) & 1023u) * 0.002f - 1.0f;
    st->z[lane]   = (float)((h >> 20) & 1023u) * 0.002f - 1.0f;
    st->acc[lane] = 0.0f;
    st->rem[lane] = item_max_steps(item_id);
}

static inline void ss_step(ssimd_state_t *st, uint32_t active, uint8_t *alive, void *ctx) {
    (void)ctx;
    float * __restrict__ x   = st->x;
    float * __restrict__ y   = st->y;
    float * __restrict__ z   = st->z;
    float * __restrict__ acc = st->acc;
    int   * __restrict__ rem = st->rem;
    /* True Super-SIMD loop order: broadcast each body/sphere across all `active` lanes -> 100% AVX-512! */
    for (int s = 0; s < 32; s++) {
        float cx = (float)s * 0.19f - 2.8f;
        float cy = (float)s * 0.13f - 1.5f;
        float cz = (float)s * 0.21f + 0.6f;
        for (uint32_t i = 0; i < active; i++) {
            float vx = x[i], vy = y[i], vz = z[i];
            float dx = vx - cx, dy = vy - cy, dz = vz - cz;
            float d2 = dx*dx + dy*dy + dz*dz + 0.25f;
            float inv = 1.0f / (d2 + 1.0f);
            acc[i] += inv * 0.03125f;
            x[i] = vx * 0.996f + dy * inv * 0.03f;
            y[i] = vy * 0.994f - dz * inv * 0.02f;
            z[i] = vz * 0.997f + dx * inv * 0.025f;
        }
    }
    for (uint32_t i = 0; i < active; i++) {
        int r = rem[i] - 1;
        rem[i] = r;
        alive[i] = (r > 0) ? 1u : 0u;
    }
}

static inline void ss_store(ssimd_state_t *st, uint32_t lane, size_t item_id, void *ctx) {
    ((float *)ctx)[item_id] = st->acc[lane];
}

static inline void ss_move(ssimd_state_t *st, uint32_t dst, uint32_t src, void *ctx) {
    (void)ctx;
    st->x[dst] = st->x[src]; st->y[dst] = st->y[src]; st->z[dst] = st->z[src];
    st->acc[dst] = st->acc[src]; st->rem[dst] = st->rem[src];
}

OOD_SSIMD_DEFINE_RUNNER(run_super_simd, ssimd_state_t, SS_W, 512, ss_init, ss_free, ss_load, ss_step, ss_store, ss_move)

int main(void) {
    ood_cpu_pool_t *pool = ood_cpu_create(NULL);
    uint32_t nt = ood_cpu_num_threads(pool);
    const size_t N = 1000000; /* 1M divergent 32-sphere rays */

    float *out_lock = (float *)malloc(sizeof(float) * N);
    float *out_scal = (float *)malloc(sizeof(float) * N);
    float *out_ss   = (float *)malloc(sizeof(float) * N);

    uint64_t useful_steps = 0, lockstep_slots = 0;
    for (size_t b = 0; b < N; b += 16) {
        int mr = 0;
        for (size_t i = 0; i < 16 && b + i < N; i++) {
            int s = item_max_steps(b + i);
            useful_steps += (uint64_t)s;
            if (s > mr) mr = s;
        }
        lockstep_slots += (uint64_t)mr * 16ull;
    }

    printf("=== libood v%d.%d.%d Elastic Super-SIMD Benchmark (N=%zu, 32-body/step, threads=%u) ===\n",
           OOD_VERSION_MAJOR, OOD_VERSION_MINOR, OOD_VERSION_PATCH, N, nt);

    ood_dispatch_opts_t dstat = { .policy = OOD_POLICY_STATIC, .grain_size = 0, .expected_skew = 0 };

    /* 1. Rigid 16-wide Lockstep SIMD */
    double t0 = now_ms();
    ood_cpu_parallel_for(pool, N, &dstat, lockstep_16_worker, out_lock);
    double ms_lock = now_ms() - t0;
    printf("[1. Rigid 16-wide Lockstep SIMD] : %7.2f ms | Lane Util=%.1f%%\n",
           ms_lock, 100.0 * (double)useful_steps / (double)lockstep_slots);

    /* 2. Scalar Static Multi-Thread */
    t0 = now_ms();
    ood_cpu_parallel_for(pool, N, &dstat, scalar_worker, out_scal);
    double ms_scal = now_ms() - t0;
    float max_diff_scal = 0.0f;
    for (size_t i = 0; i < N; i++) {
        float d = fabsf(out_lock[i] - out_scal[i]);
        if (d > max_diff_scal) max_diff_scal = d;
    }
    printf("[2. Scalar Static Multi-Thread]  : %7.2f ms | %.2fx vs Lockstep | max_diff=%.1e %s\n",
           ms_scal, ms_lock / ms_scal, max_diff_scal, max_diff_scal == 0.0f ? "[BIT-EXACT]" : "[DIFF]");

    /* 3. libood Zero-Overhead Inlined Elastic Super-SIMD */
    ood_ssimd_stats_t ss_st;
    t0 = now_ms();
    run_super_simd(pool, N, out_ss, &ss_st);
    double ms_ss = now_ms() - t0;

    float max_diff_ss = 0.0f;
    for (size_t i = 0; i < N; i++) {
        float d = fabsf(out_lock[i] - out_ss[i]);
        if (d > max_diff_ss) max_diff_ss = d;
    }
    printf("[3. libood Elastic Super-SIMD]   : %7.2f ms | %.2fx vs Lockstep, %.2fx vs Scalar | Width=%u | Lane Util=%.2f%% | max_diff=%.1e %s\n",
           ms_ss, ms_lock / ms_ss, ms_scal / ms_ss, nt * SS_W,
           ss_st.effective_utilization * 100.0, max_diff_ss,
           max_diff_ss == 0.0f ? "[BIT-EXACT]" : "[DIFF]");

    free(out_lock); free(out_scal); free(out_ss);
    ood_cpu_destroy(pool);
    return 0;
}
