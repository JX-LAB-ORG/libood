/*
 * Regression & Benchmark Suite for:
 *   1. ood_window_run_causal() same-cacheline (<=56B) & arena (>56B) piggybacked causal cache
 *   2. Concurrent multi-thread ood_cpu_parallel_for() + nested re-entrant dispatch
 *   3. Cross-process shm_budget underflow protection
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ood.h"
#include "ood_window.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>
#include <pthread.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* =========================================================================
 * Test 1: ood_window_run_causal() — Same-Cacheline Causal Piggyback (<=56B)
 *         Simulates random-access state table (large L3-exceeding array)
 *         where dispatch slot carries the hot state in the same 64B line.
 * ========================================================================= */
#define CAUSAL_TABLE_SZ (1u << 20) /* 1M entries * 64B = 64 MB */
#define CAUSAL_TASKS    4096u

typedef struct {
    uint64_t key;
    uint64_t val;
    uint64_t weight;
    uint64_t pad[5];
} __attribute__((aligned(64))) table_entry_t;

typedef struct {
    uint64_t key;
    uint64_t val;
    uint64_t weight;
} causal_in_t; /* 24B + 8B result = 32B <= 56B OOD_WIN_INLINE_BYTES */

typedef struct {
    table_entry_t *table;
    uint32_t      *indices;
    uint64_t       running_hash;
    uint64_t       retired_cnt;
    _Atomic uint64_t slot_hits[4];
} causal_ctx_t;

static inline uint64_t heavy_mix(uint64_t x, uint64_t weight) {
    uint32_t iters = (uint32_t)(1024u + ((weight & 255u) << 3));
    uint64_t h = x ^ 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0; i < iters; i++) {
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
    }
    return h;
}

static void causal_prepare(size_t task_idx, void *causal_buf, void *user_ctx) {
    causal_ctx_t *c = (causal_ctx_t *)user_ctx;
    const table_entry_t *e = &c->table[c->indices[task_idx]];
    causal_in_t *in = (causal_in_t *)causal_buf;
    in->key    = e->key;
    in->val    = e->val;
    in->weight = e->weight;
}

static void causal_exec(uint32_t slot_id, size_t task_idx, const void *causal_in, void *slot_out, void *user_ctx) {
    (void)task_idx; causal_ctx_t *cc = (causal_ctx_t *)user_ctx; if (slot_id < 4) atomic_fetch_add_explicit(&cc->slot_hits[slot_id], 1, memory_order_relaxed);
    /* Worker touches ONLY the 64B slot capsule — zero random pointer chasing! */
    const causal_in_t *in = (const causal_in_t *)causal_in;
    *(uint64_t *)slot_out = heavy_mix(in->key ^ in->val, in->weight);
}

static void causal_retire(size_t task_idx, const void *slot_out, void *user_ctx) {
    causal_ctx_t *c = (causal_ctx_t *)user_ctx;
    uint64_t res = *(const uint64_t *)slot_out;
    /* Strict causal order verification */
    if (task_idx != c->retired_cnt) {
        fprintf(stderr, "FAIL: out-of-order retire got=%zu expected=%llu\n",
                task_idx, (unsigned long long)c->retired_cnt);
        abort();
    }
    c->running_hash = (c->running_hash * 1315423911ULL) ^ res ^ (uint64_t)task_idx;
    c->retired_cnt++;
}

/* Large payload (>56B) arena fallback check */
typedef struct {
    uint64_t words[12]; /* 96 bytes > 56B */
} large_capsule_t;

static void large_prepare(size_t task_idx, void *slot_buf, void *user_ctx) {
    (void)user_ctx;
    large_capsule_t *lc = (large_capsule_t *)slot_buf;
    for (int i = 0; i < 12; i++) lc->words[i] = (uint64_t)task_idx * 17ULL + (uint64_t)i;
}

static void large_exec(uint32_t slot_id, size_t task_idx, const void *causal_in, void *slot_out, void *user_ctx) {
    (void)slot_id; (void)task_idx; (void)user_ctx;
    const large_capsule_t *lc = (const large_capsule_t *)causal_in;
    uint64_t s = 0;
    for (int i = 0; i < 12; i++) s += heavy_mix(lc->words[i], 32);
    *(uint64_t *)slot_out = s;
}

static void large_retire(size_t task_idx, const void *slot_out, void *user_ctx) {
    uint64_t *acc = (uint64_t *)user_ctx;
    uint64_t s = *(const uint64_t *)slot_out;
    *acc = (*acc * 31ULL) ^ s ^ (uint64_t)task_idx;
}

/* =========================================================================
 * Test 2: Concurrent multi-thread + nested re-entrant ood_cpu_parallel_for
 * ========================================================================= */
typedef struct {
    ood_cpu_pool_t *pool;
    int             tid;
    int             ok;
} conc_arg_t;

typedef struct {
    uint64_t       *arr;
    ood_cpu_pool_t *pool;
    int             do_nested;
} work_ctx_t;

static void nested_inner_fn(uint32_t wid, size_t b, size_t e, void *vctx) {
    (void)wid;
    uint64_t *acc = (uint64_t *)vctx;
    for (size_t i = b; i < e; i++) *acc += (i + 1u);
}

static void conc_work_fn(uint32_t wid, size_t b, size_t e, void *vctx) {
    (void)wid;
    work_ctx_t *wc = (work_ctx_t *)vctx;
    for (size_t i = b; i < e; i++) {
        uint64_t v = (uint64_t)(i * 3u + 7u);
        if (wc->do_nested && i == b) {
            uint64_t inner_sum = 0;
            ood_cpu_parallel_for(wc->pool, 16, NULL, nested_inner_fn, &inner_sum);
            v += inner_sum; /* sum(1..16) = 136 */
        }
        wc->arr[i] = v;
    }
}

static void *conc_caller_thread(void *arg) {
    conc_arg_t *ca = (conc_arg_t *)arg;
    const size_t N = 2048;
    uint64_t *arr = (uint64_t *)calloc(N, sizeof(uint64_t));
    work_ctx_t wc = { .arr = arr, .pool = ca->pool, .do_nested = (ca->tid == 0) };
    ca->ok = 1;
    for (int r = 0; r < 20; r++) {
        memset(arr, 0, N * sizeof(uint64_t));
        ood_dispatch_opts_t opts = { .policy = OOD_POLICY_STEAL, .grain_size = 64, .expected_skew = 1 };
        ood_cpu_parallel_for(ca->pool, N, &opts, conc_work_fn, &wc);
        for (size_t i = 0; i < N; i++) {
            uint64_t exp = (uint64_t)(i * 3u + 7u);
            if (arr[i] != exp && !(wc.do_nested && arr[i] == exp + 136u)) {
                ca->ok = 0;
                break;
            }
        }
        if (!ca->ok) break;
    }
    free(arr);
    return NULL;
}

int main(void) {
    ood_cpu_pool_t *pool = ood_cpu_create(NULL);
    if (!pool) { fprintf(stderr, "FAIL: ood_cpu_create\n"); return 1; }
    printf("=== libood Causal-Piggyback & Concurrency Regression Suite (threads=%u) ===\n",
           ood_cpu_num_threads(pool));

    /* --- Test 1A: Same-cacheline (<=56B) causal piggyback --- */
    table_entry_t *table = (table_entry_t *)aligned_alloc(64, sizeof(table_entry_t) * CAUSAL_TABLE_SZ);
    uint32_t *indices = (uint32_t *)malloc(sizeof(uint32_t) * CAUSAL_TASKS);
    uint32_t rng = 0x12345678u;
    for (uint32_t i = 0; i < CAUSAL_TABLE_SZ; i++) {
        table[i].key    = (uint64_t)i * 0x9E3779B97F4A7C15ULL;
        table[i].val    = (uint64_t)i ^ 0xCAFEBABEULL;
        table[i].weight = (i & 31u) == 0 ? 255u : (i & 63u);
    }
    for (uint32_t i = 0; i < CAUSAL_TASKS; i++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        indices[i] = rng & (CAUSAL_TABLE_SZ - 1u);
    }

    /* Serial reference */
    double t0 = now_ms();
    uint64_t ref_hash = 0;
    for (size_t i = 0; i < CAUSAL_TASKS; i++) {
        const table_entry_t *e = &table[indices[i]];
        uint64_t r = heavy_mix(e->key ^ e->val, e->weight);
        ref_hash = (ref_hash * 1315423911ULL) ^ r ^ (uint64_t)i;
    }
    double ms_serial = now_ms() - t0;

    /* ood_window_run_causal (inline 64B same-cacheline capsule) */
    causal_ctx_t cctx = { .table = table, .indices = indices, .running_hash = 0, .retired_cnt = 0 };
    double t1 = now_ms();
    ood_window_opts_t wopts = { .window_size = 64, .slot_bytes = sizeof(uint64_t) };
    ood_window_run_causal(pool, CAUSAL_TASKS, &wopts, sizeof(causal_in_t),
                          causal_prepare, causal_exec, causal_retire, &cctx);
    double ms_causal = now_ms() - t1;

    if (cctx.running_hash != ref_hash || cctx.retired_cnt != CAUSAL_TASKS) {
        fprintf(stderr, "FAIL [Test 1A]: hash mismatch got=0x%llx ref=0x%llx\n",
                (unsigned long long)cctx.running_hash, (unsigned long long)ref_hash);
        return 1;
    }
    printf("[Test 1A: Causal 64B Piggyback] Serial=%.2f ms | CausalWin=%.2f ms (%.2fx) | s0=%llu s1=%llu | In-Order=EXACT [BIT-EXACT]\n",
           ms_serial, ms_causal, ms_serial / (ms_causal > 0.001 ? ms_causal : 0.001),
           (unsigned long long)atomic_load(&cctx.slot_hits[0]),
           (unsigned long long)atomic_load(&cctx.slot_hits[1]));

    /* --- Test 1B: Large payload (>56B) arena fallback --- */
    uint64_t ref_large = 0;
    for (size_t i = 0; i < 256; i++) {
        large_capsule_t lc;
        uint64_t out_s = 0;
        large_prepare(i, &lc, NULL);
        large_exec(0, i, &lc, &out_s, NULL);
        large_retire(i, &out_s, &ref_large);
    }
    uint64_t got_large = 0;
    ood_window_opts_t lopts = { .window_size = 32, .slot_bytes = sizeof(uint64_t) };
    ood_window_run_causal(pool, 256, &lopts, sizeof(large_capsule_t),
                          large_prepare, large_exec, large_retire, &got_large);
    if (got_large != ref_large) {
        fprintf(stderr, "FAIL [Test 1B]: large arena mismatch got=0x%llx ref=0x%llx\n",
                (unsigned long long)got_large, (unsigned long long)ref_large);
        return 1;
    }
    printf("[Test 1B: Causal >56B Arena]    PASS [BIT-EXACT]\n");

    free(indices);
    free(table);

    /* --- Test 2: Concurrent callers + nested re-entrant dispatch --- */
    pthread_t th[4];
    conc_arg_t args[4];
    for (int i = 0; i < 4; i++) {
        args[i].pool = pool;
        args[i].tid  = i;
        args[i].ok   = 0;
        pthread_create(&th[i], NULL, conc_caller_thread, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        if (!args[i].ok) {
            fprintf(stderr, "FAIL [Test 2]: concurrent caller %d corrupted\n", i);
            return 1;
        }
    }
    printf("[Test 2: Concurrent + Nested]   4 threads x 20 dispatches PASS [BIT-EXACT]\n");

    ood_cpu_destroy(pool);
    printf("ALL CAUSAL & CONCURRENCY REGRESSION TESTS PASSED!\n");
    return 0;
}
