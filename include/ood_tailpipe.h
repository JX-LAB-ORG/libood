/*
 * libood v0.9.5 - ood_tailpipe.h: Causal Latency-Hiding & Tail-Wall Deferral Pipeline
 *
 * Core insight:
 *   Hardware OoO ROBs (~500-800 uops) stall completely on long-latency walls (DRAM misses,
 *   cold scatter-writes, heavy tail checksums/flushes). In software macro-OoO, as long as
 *   causal order is preserved:
 *     1. Head Lookahead Prefetch (K steps ahead): hides cold-read DRAM latency via MLP.
 *     2. Tail-Wall Deferral (Mode A: 1-core batched write-prefetch flush; Mode B: 2-core
 *        asymmetric lock-free SPSC causal offload onto a resident Big-CPU EU — zero
 *        pthread_create / pthread_join): strips non-blocking tail walls off the critical
 *        path without breaking strict causal commit order.
 *
 *   Zero locks, zero per-item atomics, zero pthread_create, 100% [BIT-EXACT].
 */
#ifndef LIBOOD_OOD_TAILPIPE_H
#define LIBOOD_OOD_TAILPIPE_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <sched.h>

#ifndef LIBOOD_OOD_CPU_H
typedef struct ood_cpu_pool ood_cpu_pool_t;
typedef void (*ood_eu_fn)(void *user_ctx);
typedef struct {
    ood_cpu_pool_t               *pool;
    uint32_t                      eu_id;
    _Alignas(64) _Atomic uint32_t done;
    ood_eu_fn                     fn;
    void                         *user_ctx;
} ood_eu_task_t;
extern ood_cpu_pool_t *ood_cpu_global(void) __attribute__((weak));
extern bool            ood_cpu_try_spawn_eu(ood_cpu_pool_t *pool, ood_eu_fn fn, void *user_ctx, ood_eu_task_t *out_task) __attribute__((weak));
extern void            ood_cpu_wait_eu(ood_eu_task_t *task) __attribute__((weak));
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define OOD_TP_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(__arm__)
#define OOD_TP_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define OOD_TP_PAUSE() __asm__ __volatile__("" ::: "memory")
#endif

#ifndef OOD_TP_PREFETCH_R
#define OOD_TP_PREFETCH_R(addr) __builtin_prefetch((const void *)(addr), 0, 3)
#endif

#ifndef OOD_TP_PREFETCH_W
#define OOD_TP_PREFETCH_W(addr) __builtin_prefetch((const void *)(addr), 1, 3)
#endif

#define OOD_TAILPIPE_DEFINE_RUNNER(NAME, PKT_T, LOOKAHEAD, BATCH, RING_CAP, \
                                   PREFETCH_HEAD, COMPUTE_HOT, PREFETCH_TAIL, COMMIT_TAIL) \
\
typedef struct { \
    _Alignas(64) _Atomic size_t head; /* written by producer (Core 0), read by consumer */ \
    _Alignas(64) _Atomic size_t tail; /* written by consumer (EU 1), read by producer */ \
    _Alignas(64) _Atomic int    done; \
    void                       *ctx; \
    size_t                      total_n; \
    _Alignas(64) PKT_T          ring[RING_CAP]; \
} NAME##_spsc_t; \
\
static inline void NAME##_flush_batch(const PKT_T *buf, size_t cnt, void *ctx) { \
    const size_t k = (LOOKAHEAD); \
    const size_t warm = (cnt < k) ? cnt : k; \
    for (size_t j = 0; j < warm; j++) { \
        PREFETCH_TAIL(&buf[j], ctx); \
    } \
    for (size_t j = 0; j < cnt; j++) { \
        if (j + k < cnt) { \
            PREFETCH_TAIL(&buf[j + k], ctx); \
        } \
        COMMIT_TAIL(&buf[j], ctx); \
    } \
} \
\
/* Mode A: Single-Core Lookahead Prefetch + Deferred Tail-Batch Flush */ \
static inline void NAME##_run_1c(size_t n, void *ctx) { \
    if (n == 0) return; \
    _Alignas(64) PKT_T batch_buf[BATCH]; \
    const size_t k = (LOOKAHEAD); \
    const size_t warm = (n < k) ? n : k; \
    for (size_t i = 0; i < warm; i++) { \
        PREFETCH_HEAD(i, ctx); \
    } \
    size_t bcnt = 0; \
    for (size_t i = 0; i < n; i++) { \
        if (i + k < n) { \
            PREFETCH_HEAD(i + k, ctx); \
        } \
        COMPUTE_HOT(i, &batch_buf[bcnt++], ctx); \
        if (bcnt == (BATCH)) { \
            NAME##_flush_batch(batch_buf, bcnt, ctx); \
            bcnt = 0; \
            size_t next_i = i + 1; \
            size_t end_p = next_i + k; \
            if (end_p > n) end_p = n; \
            for (size_t p = next_i; p < end_p; p++) { \
                PREFETCH_HEAD(p, ctx); \
            } \
        } \
    } \
    if (bcnt > 0) { \
        NAME##_flush_batch(batch_buf, bcnt, ctx); \
    } \
} \
\
static void NAME##_consumer_eu(void *arg) { \
    NAME##_spsc_t *q = (NAME##_spsc_t *)arg; \
    void *ctx = q->ctx; \
    const size_t mask = (size_t)(RING_CAP) - 1u; \
    const size_t k = (LOOKAHEAD); \
    size_t tail = 0; \
    size_t cached_head = 0; \
    uint32_t cspins = 0u; \
    for (;;) { \
        if (tail == cached_head) { \
            cached_head = atomic_load_explicit(&q->head, memory_order_acquire); \
            if (tail == cached_head) { \
                if (atomic_load_explicit(&q->done, memory_order_acquire)) { \
                    cached_head = atomic_load_explicit(&q->head, memory_order_acquire); \
                    if (tail == cached_head) break; \
                } else { \
                    if (++cspins > 1024u) { sched_yield(); cspins = 0u; } \
                    else { OOD_TP_PAUSE(); } \
                    continue; \
                } \
            } \
        } \
        cspins = 0u; \
        size_t avail = cached_head - tail; \
        size_t chunk = (avail > (BATCH)) ? (BATCH) : avail; \
        size_t warm = (chunk < k) ? chunk : k; \
        for (size_t j = 0; j < warm; j++) { \
            PREFETCH_TAIL(&q->ring[(tail + j) & mask], ctx); \
        } \
        for (size_t j = 0; j < chunk; j++) { \
            if (j + k < chunk) { \
                PREFETCH_TAIL(&q->ring[(tail + j + k) & mask], ctx); \
            } \
            COMMIT_TAIL(&q->ring[(tail + j) & mask], ctx); \
        } \
        tail += chunk; \
        atomic_store_explicit(&q->tail, tail, memory_order_release); \
    } \
} \
\
/* Mode B: 2-Core Asymmetric Causal Offload onto Resident Big-CPU EU (zero pthread_create) */ \
static inline void NAME##_run_2c(size_t n, void *ctx) { \
    if (n == 0) return; \
    if (!ood_cpu_global || !ood_cpu_try_spawn_eu || !ood_cpu_wait_eu) { \
        NAME##_run_1c(n, ctx); \
        return; \
    } \
    NAME##_spsc_t *q = (NAME##_spsc_t *)aligned_alloc(64, sizeof(NAME##_spsc_t)); \
    if (!q) { \
        NAME##_run_1c(n, ctx); \
        return; \
    } \
    atomic_init(&q->head, 0); \
    atomic_init(&q->tail, 0); \
    atomic_init(&q->done, 0); \
    q->ctx = ctx; \
    q->total_n = n; \
    ood_eu_task_t eu_task; \
    if (!ood_cpu_try_spawn_eu(ood_cpu_global(), NAME##_consumer_eu, q, &eu_task)) { \
        free(q); \
        NAME##_run_1c(n, ctx); \
        return; \
    } \
    const size_t mask = (size_t)(RING_CAP) - 1u; \
    const size_t k = (LOOKAHEAD); \
    const size_t warm = (n < k) ? n : k; \
    for (size_t i = 0; i < warm; i++) { \
        PREFETCH_HEAD(i, ctx); \
    } \
    size_t head = 0; \
    size_t cached_tail = 0; \
    for (size_t i = 0; i < n; i++) { \
        if (i + k < n) { \
            PREFETCH_HEAD(i + k, ctx); \
        } \
        uint32_t pspins = 0u; \
        while ((head - cached_tail) >= (RING_CAP)) { \
            cached_tail = atomic_load_explicit(&q->tail, memory_order_acquire); \
            if ((head - cached_tail) >= (RING_CAP)) { \
                if (++pspins > 1024u) { sched_yield(); pspins = 0u; } \
                else { OOD_TP_PAUSE(); } \
            } \
        } \
        COMPUTE_HOT(i, &q->ring[head & mask], ctx); \
        head++; \
        if ((head & ((BATCH) - 1u)) == 0) { \
            atomic_store_explicit(&q->head, head, memory_order_release); \
        } \
    } \
    atomic_store_explicit(&q->head, head, memory_order_release); \
    atomic_store_explicit(&q->done, 1, memory_order_release); \
    ood_cpu_wait_eu(&eu_task); \
    free(q); \
}

#endif /* LIBOOD_OOD_TAILPIPE_H */
