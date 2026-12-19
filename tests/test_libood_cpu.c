#define _POSIX_C_SOURCE 200809L
#include "ood.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <assert.h>
#include <stdatomic.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* --- Test 1: Heavily Skewed Workload (Chase-Lev Work-Stealing vs Static) --- */
typedef struct {
    uint64_t *out;
} skew_ctx_t;

static void skewed_kernel(uint32_t wid, size_t begin, size_t end, void *ctx) {
    (void)wid;
    skew_ctx_t *sc = (skew_ctx_t *)ctx;
    for (size_t i = begin; i < end; i++) {
        /* First 25% of indices are 30x heavier than remaining 75% */
        uint32_t iters = (i < 16384) ? 1200u : 40u;
        uint64_t acc = (uint64_t)i * 2654435761ull + 17ull;
        for (uint32_t k = 0; k < iters; k++) {
            acc = acc * 6364136223846793005ull + 1442695040888963407ull;
        }
        sc->out[i] = acc;
    }
}

/* --- Test 2: Uniform Workload (Anti-Regression AUTO Fast-Path) --- */
static void uniform_kernel(uint32_t wid, size_t begin, size_t end, void *ctx) {
    (void)wid;
    uint64_t *out = (uint64_t *)ctx;
    for (size_t i = begin; i < end; i++) {
        out[i] = (uint64_t)i * 3ull + 7ull;
    }
}

/* --- Test 3: Hot-Key Contention Reduction (ood_reducer vs _Atomic) --- */
#define HOT_KEYS 64
#define HOT_OPS  4000000

typedef struct {
    ood_reducer_t *red;
} hot_ood_ctx_t;

static void hot_ood_kernel(uint32_t wid, size_t begin, size_t end, void *ctx) {
    hot_ood_ctx_t *hc = (hot_ood_ctx_t *)ctx;
    uint64_t *shard = (uint64_t *)ood_reducer_shard(hc->red, wid);
    for (size_t i = begin; i < end; i++) {
        uint32_t key = (uint32_t)((i * 2654435761u) >> 26) & (HOT_KEYS - 1);
        shard[key] += (uint64_t)(i & 15) + 1ull;
    }
}

typedef struct {
    _Atomic uint64_t keys[HOT_KEYS];
} hot_atomic_ctx_t;

static void hot_atomic_kernel(uint32_t wid, size_t begin, size_t end, void *ctx) {
    (void)wid;
    hot_atomic_ctx_t *ac = (hot_atomic_ctx_t *)ctx;
    for (size_t i = begin; i < end; i++) {
        uint32_t key = (uint32_t)((i * 2654435761u) >> 26) & (HOT_KEYS - 1);
        atomic_fetch_add_explicit(&ac->keys[key], (uint64_t)(i & 15) + 1ull, memory_order_relaxed);
    }
}

int main(void) {
    ood_cpu_pool_t *pool = ood_cpu_create(NULL);
    assert(pool != NULL);
    uint32_t nt = ood_cpu_num_threads(pool);
    printf("=== libood v%d.%d.%d Self-Test Suite (CPU threads=%u) ===\n",
           OOD_VERSION_MAJOR, OOD_VERSION_MINOR, OOD_VERSION_PATCH, nt);

    /* 1. Skewed Workload Test */
    const size_t N = 65536;
    uint64_t *out_stat = (uint64_t *)calloc(N, sizeof(uint64_t));
    uint64_t *out_ood  = (uint64_t *)calloc(N, sizeof(uint64_t));
    skew_ctx_t sc_s = { out_stat }, sc_o = { out_ood };

    ood_dispatch_opts_t opt_stat = { .policy = OOD_POLICY_STATIC, .grain_size = 0, .expected_skew = 0 };
    ood_dispatch_opts_t opt_steal = { .policy = OOD_POLICY_AUTO, .grain_size = 256, .expected_skew = 2 };

    double t0 = now_ms();
    ood_cpu_parallel_for(pool, N, &opt_stat, skewed_kernel, &sc_s);
    double ms_stat = now_ms() - t0;

    t0 = now_ms();
    ood_cpu_parallel_for(pool, N, &opt_steal, skewed_kernel, &sc_o);
    double ms_ood = now_ms() - t0;

    assert(memcmp(out_stat, out_ood, N * sizeof(uint64_t)) == 0);
    ood_cpu_stats_t st;
    ood_cpu_get_stats(pool, &st);
    printf("[Test 1: Skewed Chase-Lev] Static=%.2f ms | libood=%.2f ms (%.2fx) | steals=%llu [BIT-EXACT]\n",
           ms_stat, ms_ood, ms_stat / ms_ood, (unsigned long long)st.total_steals);

    /* 2. Uniform Anti-Regression Test */
    ood_cpu_reset_stats(pool);
    ood_dispatch_opts_t opt_uni = { .policy = OOD_POLICY_AUTO, .grain_size = 0, .expected_skew = 0 };
    ood_cpu_parallel_for(pool, N, &opt_uni, uniform_kernel, out_ood);
    ood_cpu_get_stats(pool, &st);
    assert(st.static_fastpath_hits == 1 && st.steal_mode_hits == 0);
    for (size_t i = 0; i < N; i++) assert(out_ood[i] == (uint64_t)i * 3ull + 7ull);
    printf("[Test 2: Anti-Regression]  AUTO uniform hit static fast-path (%llu/%llu) [PASS]\n",
           (unsigned long long)st.static_fastpath_hits, (unsigned long long)st.total_dispatches);

    /* 3. Hot-Key Reduction Test */
    ood_reducer_t *red = ood_reducer_create(nt, sizeof(uint64_t), HOT_KEYS);
    assert(red != NULL);
    hot_ood_ctx_t hctx = { red };
    uint64_t res_ood[HOT_KEYS] = {0};

    t0 = now_ms();
    ood_reducer_zero(red);
    ood_cpu_parallel_for(pool, HOT_OPS, &opt_uni, hot_ood_kernel, &hctx);
    ood_reducer_finalize(red, res_ood, ood_merge_u64_add, NULL);
    double ms_red = now_ms() - t0;

    hot_atomic_ctx_t actx;
    for (int k = 0; k < HOT_KEYS; k++) atomic_init(&actx.keys[k], 0);
    t0 = now_ms();
    ood_cpu_parallel_for(pool, HOT_OPS, &opt_uni, hot_atomic_kernel, &actx);
    double ms_atom = now_ms() - t0;

    for (int k = 0; k < HOT_KEYS; k++) {
        assert(res_ood[k] == atomic_load(&actx.keys[k]));
    }
    printf("[Test 3: Hot-Key Reducer]  Atomic=%.2f ms | libood=%.2f ms (%.2fx) [BIT-EXACT]\n",
           ms_atom, ms_red, ms_atom / ms_red);

    /* 4. Cross-Driver GPU Capability Planner Test */
    ood_gpu_caps_t opencl_t0 = { OOD_GPU_TIER0_ATOMIC32, 16, 0, false, false, true, false };
    ood_gpu_caps_t mesa_t1   = { OOD_GPU_TIER1_SUBGROUP, 32, 32, true, true, true, false };
    ood_gpu_caps_t cuda_t2   = { OOD_GPU_TIER2_NATIVE,   40, 32, true, true, false, false };
    ood_gpu_caps_t soft_gpu  = { OOD_GPU_TIER1_SUBGROUP, 2, 8, true, true, true, true };

    ood_gpu_launch_plan_t p0 = ood_gpu_plan_launch(&opencl_t0, 4096, 2, 2);
    ood_gpu_launch_plan_t p1 = ood_gpu_plan_launch(&mesa_t1,   4096, 2, 2);
    ood_gpu_launch_plan_t p2 = ood_gpu_plan_launch(&cuda_t2,   4096, 0, 0);
    assert(p0.use_tile_steal == true  && p0.use_lane_regen == false); /* Tier 0 graceful fallback! */
    assert(p1.use_tile_steal == true  && p1.use_lane_regen == true);  /* Mesa Vulkan 1.1 subgroup regen! */
    assert(p2.use_tile_steal == false && p2.use_lane_regen == false);
    ood_gpu_launch_plan_t p3 = ood_gpu_plan_launch(&soft_gpu, 4096, 2, 2);
    assert(p3.use_tile_steal == false && p3.use_lane_regen == false); /* Uniform coherent -> zero-overhead static! */
    printf("[Test 4: GPU Tier Planner] Tier0(OpenCL/VK1.0)->TileSteal | Tier1(Mesa VK1.1)->LaneRegen | Uniform->Static [PASS]\n");

    ood_reducer_destroy(red);
    free(out_stat);
    free(out_ood);
    ood_cpu_destroy(pool);
    printf("ALL LIBOOD TESTS PASSED!\n");
    return 0;
}
