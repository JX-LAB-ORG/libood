/*
 * libood v0.7.3 - CPU Out-of-Order Engine Implementation
 *
 * Microarchitecture ("One Big CPU" Clustered Execution):
 *   1. Chase-Lev Lock-Free Work-Stealing Deque (LIFO owner pop / FIFO thief steal)
 *   2. Clustered Wakeup (OOD_CLUSTER_SIZE = 8 workers / L3 CCD):
 *      - Zero-mutex Dekker seq_cst fast-path wake when cluster is hot-spinning (~15 ns vs ~10 us).
 *      - Per-cluster condvar eliminates 64-128 core thundering herd on cold wake.
 *   3. Adaptive Active-Width Dispatch:
 *      - Activates only the clusters/workers needed for the workload; idle clusters stay asleep
 *        with zero IPIs and zero cacheline traffic.
 *   4. Two-Level Topology-Aware Clustered Stealing:
 *      - Steals within the local L3/CCD cluster first; falls back to cross-cluster stealing only
 *        when the local cluster is drained.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "ood.h"

#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#include <sys/types.h>
#include <sys/mman.h>

#if defined(__x86_64__) || defined(__i386__)
#define OOD_CPU_PAUSE() __asm__ __volatile__("pause" ::: "memory")
#elif defined(__aarch64__) || defined(__arm__)
#define OOD_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define OOD_CPU_PAUSE() sched_yield()
#endif

#ifndef OOD_CLUSTER_SIZE
#define OOD_CLUSTER_SIZE 8u
#endif

typedef struct {
    size_t begin;
    size_t end;
} ood_chunk_t;

/* Cacheline-aligned Chase-Lev fixed-capacity lock-free work-stealing deque */
typedef struct {
    _Alignas(OOD_CACHELINE_SIZE) _Atomic int64_t top;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic int64_t bottom;
    _Alignas(OOD_CACHELINE_SIZE) ood_chunk_t    *buf;
    uint32_t                                     mask;
    uint32_t                                     cap;
    _Atomic uint64_t                             steal_count;
} ood_deque_t;

/* Cacheline-isolated execution cluster (matches ~8-core L3 CCD) */
typedef struct {
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t epoch;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint32_t sleeping;
    _Alignas(OOD_CACHELINE_SIZE) pthread_mutex_t  wake_mtx;
    pthread_cond_t                                wake_cv;
} ood_cluster_t;

static int deque_init(ood_deque_t *dq, uint32_t cap) {
    uint32_t p2 = 64;
    while (p2 < cap && p2 < (1u << 24)) p2 <<= 1;
    dq->buf = (ood_chunk_t *)aligned_alloc(OOD_CACHELINE_SIZE, sizeof(ood_chunk_t) * p2);
    if (!dq->buf) return -1;
    dq->cap = p2;
    dq->mask = p2 - 1;
    atomic_init(&dq->top, 0);
    atomic_init(&dq->bottom, 0);
    atomic_init(&dq->steal_count, 0);
    return 0;
}

static void deque_destroy(ood_deque_t *dq) {
    free(dq->buf);
    dq->buf = NULL;
}

static inline void deque_reset(ood_deque_t *dq) {
    atomic_store_explicit(&dq->top, 0, memory_order_relaxed);
    atomic_store_explicit(&dq->bottom, 0, memory_order_relaxed);
}

/* Push by owner thread (before or during dispatch) */
static inline bool deque_push(ood_deque_t *dq, ood_chunk_t item) {
    int64_t b = atomic_load_explicit(&dq->bottom, memory_order_relaxed);
    int64_t t = atomic_load_explicit(&dq->top, memory_order_acquire);
    if ((uint64_t)(b - t) >= (uint64_t)dq->cap) return false;
    dq->buf[(uint32_t)b & dq->mask] = item;
    atomic_thread_fence(memory_order_release);
    atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
    return true;
}

/* LIFO pop by owner thread (maximizes L1/L2 cache locality) */
static inline bool deque_pop(ood_deque_t *dq, ood_chunk_t *out) {
    int64_t b = atomic_load_explicit(&dq->bottom, memory_order_relaxed) - 1;
    atomic_store_explicit(&dq->bottom, b, memory_order_relaxed);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t t = atomic_load_explicit(&dq->top, memory_order_relaxed);
    if (t <= b) {
        ood_chunk_t item = dq->buf[(uint32_t)b & dq->mask];
        if (t == b) {
            if (!atomic_compare_exchange_strong_explicit(
                    &dq->top, &t, t + 1,
                    memory_order_seq_cst, memory_order_relaxed)) {
                atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
                return false;
            }
            atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
        }
        *out = item;
        return true;
    } else {
        atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
        return false;
    }
}

/* FIFO steal by idle thief thread (steals oldest/largest chunk from top) */
static inline bool deque_steal(ood_deque_t *dq, ood_chunk_t *out) {
    int64_t t = atomic_load_explicit(&dq->top, memory_order_acquire);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t b = atomic_load_explicit(&dq->bottom, memory_order_acquire);
    if (t < b) {
        ood_chunk_t item = dq->buf[(uint32_t)t & dq->mask];
        if (atomic_compare_exchange_strong_explicit(
                &dq->top, &t, t + 1,
                memory_order_seq_cst, memory_order_relaxed)) {
            *out = item;
            return true;
        }
    }
    return false;
}

/* Cross-process shared core-budget page (inherited across fork() via MAP_SHARED|MAP_ANONYMOUS) */
typedef struct {
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint32_t active_procs;
    uint32_t                                      hw_cores;
} ood_shm_budget_t;

static _Atomic uint64_t g_ood_fork_gen    = 0;
static pthread_once_t   g_ood_atfork_once = PTHREAD_ONCE_INIT;

static void ood_cpu_atfork_child(void) {
    atomic_fetch_add_explicit(&g_ood_fork_gen, 1, memory_order_relaxed);
}

static void ood_cpu_register_atfork(void) {
    pthread_atfork(NULL, NULL, ood_cpu_atfork_child);
}

static _Thread_local ood_cpu_pool_t *t_ood_in_pool = NULL;

static inline void ood_shm_budget_dec(ood_shm_budget_t *b) {
    if (!b) return;
    uint32_t cur = atomic_load_explicit(&b->active_procs, memory_order_relaxed);
    while (cur > 0u) {
        if (atomic_compare_exchange_weak_explicit(
                &b->active_procs, &cur, cur - 1u,
                memory_order_release, memory_order_relaxed)) {
            break;
        }
    }
}

struct ood_cpu_pool {
    uint32_t          num_threads;
    uint32_t          alloc_deques;
    uint32_t          num_clusters;
    uint32_t          spin_iters;
    pid_t             owner_pid;
    uint64_t          fork_gen;
    ood_shm_budget_t *shm_budget;
    pthread_t        *threads;
    ood_deque_t      *deques;
    ood_cluster_t    *clusters;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint32_t dispatch_busy;

    /* Current dispatch state (read-only by workers after cluster epoch release) */
    ood_range_fn      cur_fn;
    ood_epilogue_fn   cur_epilogue;
    void             *cur_ctx;
    size_t            cur_count;
    uint32_t          cur_active_nt;
    bool              cur_use_steal;

    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint32_t active_workers;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic bool     shutdown;

    /* Telemetry */
    _Atomic uint64_t  stat_dispatches;
    _Atomic uint64_t  stat_static_hits;
    _Atomic uint64_t  stat_steal_hits;
    _Atomic uint64_t  stat_steals;
};

static inline bool ood_dispatch_try_acquire(ood_cpu_pool_t *pool) {
    uint32_t expected = 0u;
    return atomic_compare_exchange_strong_explicit(
        &pool->dispatch_busy, &expected, 1u,
        memory_order_acquire, memory_order_relaxed);
}

static inline void ood_dispatch_acquire_wait(ood_cpu_pool_t *pool) {
    uint32_t spins = 0u;
    while (!ood_dispatch_try_acquire(pool)) {
        if (++spins > 1024u) { sched_yield(); spins = 0u; }
        else OOD_CPU_PAUSE();
    }
}

static inline void ood_dispatch_release(ood_cpu_pool_t *pool) {
    atomic_store_explicit(&pool->dispatch_busy, 0u, memory_order_release);
}

typedef struct {
    ood_cpu_pool_t *pool;
    uint32_t        worker_id;
} worker_arg_t;

static inline uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void execute_worker_job(ood_cpu_pool_t *pool, uint32_t wid) {
    ood_cpu_pool_t *prev_pool = t_ood_in_pool;
    t_ood_in_pool = pool;
    ood_range_fn fn = pool->cur_fn;
    void *ctx = pool->cur_ctx;
    uint32_t nt = pool->cur_active_nt;

    if (!pool->cur_use_steal) {
        /* Zero-overhead static partition fast-path */
        size_t n = pool->cur_count;
        size_t base = n / nt;
        size_t rem  = n % nt;
        size_t begin = wid * base + (wid < rem ? wid : rem);
        size_t end   = begin + base + (wid < rem ? 1 : 0);
        if (begin < end) fn(wid, begin, end, ctx);
        if (pool->cur_epilogue) pool->cur_epilogue(wid, ctx);
        t_ood_in_pool = prev_pool;
        return;
    }

    /* Two-Level Topology-Aware Clustered Chase-Lev Work-Stealing */
    ood_deque_t *my_dq = &pool->deques[wid];
    ood_chunk_t ch;
    uint32_t rng = 0x9E3779B9u ^ (wid * 2654435761u + 1u);
    uint64_t local_steals = 0;

    /* 1. Drain own deque LIFO */
    while (deque_pop(my_dq, &ch)) {
        fn(wid, ch.begin, ch.end, ctx);
    }

    /* 2. Steal FIFO: intra-cluster (same L3/CCD) first, then cross-cluster */
    if (nt > 1) {
        uint32_t my_cl    = wid / OOD_CLUSTER_SIZE;
        uint32_t cl_begin = my_cl * OOD_CLUSTER_SIZE;
        uint32_t cl_end   = cl_begin + OOD_CLUSTER_SIZE;
        if (cl_end > nt) cl_end = nt;
        uint32_t cl_len   = cl_end - cl_begin;
        uint32_t active_clusters = (nt + OOD_CLUSTER_SIZE - 1u) / OOD_CLUSTER_SIZE;

        bool found = true;
        while (found) {
            found = false;

            /* Level 1: Intra-cluster steal (preserves L3/CCD locality) */
            if (cl_len > 1) {
                uint32_t off = xorshift32(&rng) % cl_len;
                for (uint32_t i = 0; i < cl_len; i++) {
                    uint32_t victim = cl_begin + ((off + i) % cl_len);
                    if (victim == wid) continue;
                    if (deque_steal(&pool->deques[victim], &ch)) {
                        local_steals++;
                        fn(wid, ch.begin, ch.end, ctx);
                        found = true;
                        break;
                    }
                }
            }
            if (found) continue;

            /* Level 2: Cross-cluster steal (only after local cluster is drained) */
            if (active_clusters > 1) {
                uint32_t c_start = xorshift32(&rng) % active_clusters;
                for (uint32_t ci = 0; ci < active_clusters && !found; ci++) {
                    uint32_t c = (c_start + ci) % active_clusters;
                    if (c == my_cl) continue;
                    uint32_t cb = c * OOD_CLUSTER_SIZE;
                    uint32_t ce = cb + OOD_CLUSTER_SIZE;
                    if (ce > nt) ce = nt;
                    uint32_t clen = ce - cb;
                    uint32_t off = xorshift32(&rng) % clen;
                    for (uint32_t i = 0; i < clen; i++) {
                        uint32_t victim = cb + ((off + i) % clen);
                        if (deque_steal(&pool->deques[victim], &ch)) {
                            local_steals++;
                            fn(wid, ch.begin, ch.end, ctx);
                            found = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    if (local_steals > 0) {
        atomic_fetch_add_explicit(&pool->stat_steals, local_steals, memory_order_relaxed);
    }
    if (pool->cur_epilogue) pool->cur_epilogue(wid, ctx);
    t_ood_in_pool = prev_pool;
}

static void *worker_main(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    ood_cpu_pool_t *pool = wa->pool;
    uint32_t wid = wa->worker_id;
    free(wa);

    ood_cluster_t *cl = &pool->clusters[wid / OOD_CLUSTER_SIZE];
    uint64_t seen_epoch = 0;

    for (;;) {
        uint64_t ep = atomic_load_explicit(&cl->epoch, memory_order_acquire);
        if (ep == seen_epoch) {
            /* Hot spin for zero-mutex back-to-back dispatches */
            uint32_t spins = 0;
            while (ep == seen_epoch && spins < pool->spin_iters) {
                OOD_CPU_PAUSE();
                ep = atomic_load_explicit(&cl->epoch, memory_order_acquire);
                spins++;
            }
            if (ep == seen_epoch) {
                /* Dekker seq_cst sleep protocol: zero lost wakeups, zero mutex on hot path */
                pthread_mutex_lock(&cl->wake_mtx);
                atomic_fetch_add_explicit(&cl->sleeping, 1, memory_order_seq_cst);
                while ((ep = atomic_load_explicit(&cl->epoch, memory_order_seq_cst)) == seen_epoch &&
                       !atomic_load_explicit(&pool->shutdown, memory_order_acquire)) {
                    pthread_cond_wait(&cl->wake_cv, &cl->wake_mtx);
                }
                atomic_fetch_sub_explicit(&cl->sleeping, 1, memory_order_relaxed);
                pthread_mutex_unlock(&cl->wake_mtx);
            }
        }
        if (atomic_load_explicit(&pool->shutdown, memory_order_acquire)) break;
        seen_epoch = ep;

        /* Only workers inside [1, cur_active_nt) participate in this dispatch */
        if (wid < pool->cur_active_nt) {
            execute_worker_job(pool, wid);
            atomic_fetch_sub_explicit(&pool->active_workers, 1, memory_order_release);
        }
    }
    return NULL;
}

static void ood_cpu_reinit_after_fork(ood_cpu_pool_t *pool) {
    pool->owner_pid = getpid();
    pool->fork_gen  = atomic_load_explicit(&g_ood_fork_gen, memory_order_relaxed);
    atomic_init(&pool->dispatch_busy, 0u);
    atomic_init(&pool->active_workers, 0);
    atomic_init(&pool->shutdown, false);

    for (uint32_t c = 0; c < pool->num_clusters; c++) {
        atomic_init(&pool->clusters[c].epoch, 0);
        atomic_init(&pool->clusters[c].sleeping, 0);
        pthread_mutex_init(&pool->clusters[c].wake_mtx, NULL);
        pthread_cond_init(&pool->clusters[c].wake_cv, NULL);
    }
    for (uint32_t i = 0; i < pool->num_threads; i++) {
        deque_reset(&pool->deques[i]);
    }
    if (pool->num_threads > 1 && pool->threads) {
        for (uint32_t i = 1; i < pool->num_threads; i++) {
            worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(worker_arg_t));
            if (!wa) {
                pool->num_threads = i;
                break;
            }
            wa->pool = pool;
            wa->worker_id = i;
            if (pthread_create(&pool->threads[i - 1], NULL, worker_main, wa) != 0) {
                free(wa);
                pool->num_threads = i;
                break;
            }
        }
    }
}

static inline void ood_cpu_ensure_fork_safe(ood_cpu_pool_t *pool) {
    if (__builtin_expect(
            atomic_load_explicit(&g_ood_fork_gen, memory_order_relaxed) != pool->fork_gen, 0)) {
        ood_cpu_reinit_after_fork(pool);
    }
}

ood_cpu_pool_t *ood_cpu_create(const ood_cpu_config_t *cfg) {
    pthread_once(&g_ood_atfork_once, ood_cpu_register_atfork);
    uint32_t nt = (cfg && cfg->num_threads > 0) ? cfg->num_threads : 0;
    if (nt == 0) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        nt = (n > 0) ? (uint32_t)n : 1;
    }
    uint32_t dq_cap = (cfg && cfg->deque_capacity > 0) ? cfg->deque_capacity : 4096;
    uint32_t spins  = (cfg && cfg->spin_iters > 0) ? cfg->spin_iters : 4000;

    ood_cpu_pool_t *pool = (ood_cpu_pool_t *)aligned_alloc(OOD_CACHELINE_SIZE, sizeof(ood_cpu_pool_t));
    if (!pool) return NULL;
    memset(pool, 0, sizeof(*pool));

    uint32_t ncl = (nt + OOD_CLUSTER_SIZE - 1u) / OOD_CLUSTER_SIZE;
    pool->num_threads  = nt;
    pool->alloc_deques = nt;
    pool->num_clusters = ncl;
    pool->spin_iters   = spins;
    pool->owner_pid    = getpid();
    pool->fork_gen     = atomic_load_explicit(&g_ood_fork_gen, memory_order_relaxed);
    atomic_init(&pool->dispatch_busy, 0u);
    void *shm = mmap(NULL, sizeof(ood_shm_budget_t), PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shm != MAP_FAILED) {
        pool->shm_budget = (ood_shm_budget_t *)shm;
        atomic_init(&pool->shm_budget->active_procs, 0);
        pool->shm_budget->hw_cores = nt;
    } else {
        pool->shm_budget = NULL;
    }
    atomic_init(&pool->active_workers, 0);
    atomic_init(&pool->shutdown, false);
    atomic_init(&pool->stat_dispatches, 0);
    atomic_init(&pool->stat_static_hits, 0);
    atomic_init(&pool->stat_steal_hits, 0);
    atomic_init(&pool->stat_steals, 0);

    size_t cl_bytes = ((size_t)ncl * sizeof(ood_cluster_t) + OOD_CACHELINE_SIZE - 1u) & ~(size_t)(OOD_CACHELINE_SIZE - 1u);
    pool->clusters = (ood_cluster_t *)aligned_alloc(OOD_CACHELINE_SIZE, cl_bytes);
    if (!pool->clusters) {
        if (pool->shm_budget) munmap(pool->shm_budget, sizeof(ood_shm_budget_t));
        free(pool);
        return NULL;
    }
    for (uint32_t c = 0; c < ncl; c++) {
        atomic_init(&pool->clusters[c].epoch, 0);
        atomic_init(&pool->clusters[c].sleeping, 0);
        pthread_mutex_init(&pool->clusters[c].wake_mtx, NULL);
        pthread_cond_init(&pool->clusters[c].wake_cv, NULL);
    }

    size_t dq_bytes = ((size_t)nt * sizeof(ood_deque_t) + OOD_CACHELINE_SIZE - 1u) & ~(size_t)(OOD_CACHELINE_SIZE - 1u);
    pool->deques = (ood_deque_t *)aligned_alloc(OOD_CACHELINE_SIZE, dq_bytes);
    if (pool->deques) memset(pool->deques, 0, dq_bytes);
    if (!pool->deques) {
        for (uint32_t c = 0; c < ncl; c++) {
            pthread_cond_destroy(&pool->clusters[c].wake_cv);
            pthread_mutex_destroy(&pool->clusters[c].wake_mtx);
        }
        if (pool->shm_budget) munmap(pool->shm_budget, sizeof(ood_shm_budget_t));
        free(pool->clusters);
        free(pool);
        return NULL;
    }
    for (uint32_t i = 0; i < nt; i++) {
        if (deque_init(&pool->deques[i], dq_cap) != 0) {
            for (uint32_t j = 0; j < i; j++) deque_destroy(&pool->deques[j]);
            free(pool->deques);
            for (uint32_t c = 0; c < ncl; c++) {
                pthread_cond_destroy(&pool->clusters[c].wake_cv);
                pthread_mutex_destroy(&pool->clusters[c].wake_mtx);
            }
                if (pool->shm_budget) munmap(pool->shm_budget, sizeof(ood_shm_budget_t));
            free(pool->clusters);
            free(pool);
            return NULL;
        }
    }

    if (nt > 1) {
        pool->threads = (pthread_t *)calloc(nt - 1, sizeof(pthread_t));
        if (!pool->threads) {
            for (uint32_t i = 0; i < nt; i++) deque_destroy(&pool->deques[i]);
            free(pool->deques);
            for (uint32_t c = 0; c < ncl; c++) {
                pthread_cond_destroy(&pool->clusters[c].wake_cv);
                pthread_mutex_destroy(&pool->clusters[c].wake_mtx);
            }
                if (pool->shm_budget) munmap(pool->shm_budget, sizeof(ood_shm_budget_t));
            free(pool->clusters);
            free(pool);
            return NULL;
        }
        for (uint32_t i = 1; i < nt; i++) {
            worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(worker_arg_t));
            if (!wa) {
                pool->num_threads = i;
                break;
            }
            wa->pool = pool;
            wa->worker_id = i;
            if (pthread_create(&pool->threads[i - 1], NULL, worker_main, wa) != 0) {
                free(wa);
                pool->num_threads = i;
                break;
            }
        }
    }
    return pool;
}

void ood_cpu_destroy(ood_cpu_pool_t *pool) {
    if (!pool) return;
    bool is_owner = (atomic_load_explicit(&g_ood_fork_gen, memory_order_relaxed) == pool->fork_gen &&
                     getpid() == pool->owner_pid);
    if (is_owner) {
        atomic_store_explicit(&pool->shutdown, true, memory_order_seq_cst);
        for (uint32_t c = 0; c < pool->num_clusters; c++) {
            ood_cluster_t *cl = &pool->clusters[c];
            pthread_mutex_lock(&cl->wake_mtx);
            atomic_fetch_add_explicit(&cl->epoch, 1, memory_order_seq_cst);
            pthread_cond_broadcast(&cl->wake_cv);
            pthread_mutex_unlock(&cl->wake_mtx);
        }
        for (uint32_t i = 1; i < pool->num_threads; i++) {
            pthread_join(pool->threads[i - 1], NULL);
        }
        for (uint32_t c = 0; c < pool->num_clusters; c++) {
            pthread_cond_destroy(&pool->clusters[c].wake_cv);
            pthread_mutex_destroy(&pool->clusters[c].wake_mtx);
        }
    }
    free(pool->threads);
    for (uint32_t i = 0; i < pool->alloc_deques; i++) {
        deque_destroy(&pool->deques[i]);
    }
    free(pool->deques);
    free(pool->clusters);
    if (pool->shm_budget) {
        munmap(pool->shm_budget, sizeof(ood_shm_budget_t));
    }
    free(pool);
}

uint32_t ood_cpu_num_threads(const ood_cpu_pool_t *pool) {
    return pool ? pool->num_threads : 0;
}

uint32_t ood_cpu_available_threads(const ood_cpu_pool_t *pool) {
    if (!pool || pool->num_threads <= 1) return pool ? pool->num_threads : 0;
    if (!pool->shm_budget) return pool->num_threads;
    uint32_t active = atomic_load_explicit(&pool->shm_budget->active_procs, memory_order_relaxed);
    if (active == 0) return pool->num_threads;
    if (active >= pool->num_threads) return 1u;
    uint32_t nt = pool->num_threads / (active + 1u);
    return nt > 0 ? nt : 1u;
}

ood_status_t ood_cpu_parallel_team(
    ood_cpu_pool_t *pool,
    uint32_t        nthreads,
    ood_range_fn    fn,
    void           *user_ctx
) {
    if (!pool || !fn) return OOD_ERR_INVALID_ARG;
    ood_cpu_ensure_fork_safe(pool);

    if (t_ood_in_pool == pool) {
        fn(0, 0, 1, user_ctx);
        return OOD_OK;
    }

    ood_dispatch_acquire_wait(pool);
    uint32_t nt = (nthreads > 0 && nthreads <= pool->num_threads) ? nthreads : pool->num_threads;
    atomic_fetch_add_explicit(&pool->stat_dispatches, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&pool->stat_static_hits, 1, memory_order_relaxed);

    pid_t pre_pid = getpid();
    if (pool->shm_budget) {
        atomic_fetch_add_explicit(&pool->shm_budget->active_procs, 1, memory_order_acq_rel);
    }

    if (nt <= 1) {
        ood_cpu_pool_t *prev_pool = t_ood_in_pool;
        t_ood_in_pool = pool;
        fn(0, 0, 1, user_ctx);
        t_ood_in_pool = prev_pool;
        if (getpid() == pre_pid) {
            ood_shm_budget_dec(pool->shm_budget);
            ood_dispatch_release(pool);
        } else {
            atomic_init(&pool->dispatch_busy, 0u);
        }
        return OOD_OK;
    }

    pool->cur_fn        = fn;
    pool->cur_epilogue  = NULL;
    pool->cur_ctx       = user_ctx;
    pool->cur_count     = (size_t)nt;
    pool->cur_active_nt = nt;
    pool->cur_use_steal = false;

    atomic_store_explicit(&pool->active_workers, nt - 1, memory_order_release);

    uint32_t active_clusters = (nt + OOD_CLUSTER_SIZE - 1u) / OOD_CLUSTER_SIZE;
    for (uint32_t c = 0; c < active_clusters; c++) {
        ood_cluster_t *cl = &pool->clusters[c];
        atomic_fetch_add_explicit(&cl->epoch, 1, memory_order_seq_cst);
        if (atomic_load_explicit(&cl->sleeping, memory_order_seq_cst) > 0) {
            pthread_mutex_lock(&cl->wake_mtx);
            pthread_cond_broadcast(&cl->wake_cv);
            pthread_mutex_unlock(&cl->wake_mtx);
        }
    }

    execute_worker_job(pool, 0);

    if (getpid() == pre_pid) {
        uint32_t jspins = 0u;
        while (atomic_load_explicit(&pool->active_workers, memory_order_acquire) != 0) {
            if (++jspins > 1024u) { sched_yield(); jspins = 0u; }
            else OOD_CPU_PAUSE();
        }
        ood_shm_budget_dec(pool->shm_budget);
        ood_dispatch_release(pool);
    } else {
        atomic_init(&pool->dispatch_busy, 0u);
    }
    return OOD_OK;
}

ood_status_t ood_cpu_parallel_for_ex(
    ood_cpu_pool_t            *pool,
    size_t                     count,
    const ood_dispatch_opts_t *opts,
    ood_range_fn               fn,
    ood_epilogue_fn            epilogue,
    void                      *user_ctx
) {
    if (!pool || !fn) return OOD_ERR_INVALID_ARG;
    if (count == 0) return OOD_OK;

    ood_cpu_ensure_fork_safe(pool);

    if (t_ood_in_pool == pool) {
        atomic_fetch_add_explicit(&pool->stat_dispatches, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&pool->stat_static_hits, 1, memory_order_relaxed);
        fn(0, 0, count, user_ctx);
        if (epilogue) epilogue(0, user_ctx);
        return OOD_OK;
    }

    if (!ood_dispatch_try_acquire(pool)) {
        /* Pool EUs are already saturated by another active dispatch:
         * execute inline immediately on caller core (zero mutex blocking). */
        atomic_fetch_add_explicit(&pool->stat_dispatches, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&pool->stat_static_hits, 1, memory_order_relaxed);
        ood_cpu_pool_t *prev_pool = t_ood_in_pool;
        t_ood_in_pool = pool;
        fn(0, 0, count, user_ctx);
        if (epilogue) epilogue(0, user_ctx);
        t_ood_in_pool = prev_pool;
        return OOD_OK;
    }
    ood_policy_t policy = opts ? opts->policy : OOD_POLICY_AUTO;
    size_t grain = (opts && opts->grain_size > 0) ? opts->grain_size : 0;
    uint32_t skew = opts ? opts->expected_skew : 1;

    atomic_fetch_add_explicit(&pool->stat_dispatches, 1, memory_order_relaxed);

    pid_t pre_pid = getpid();
    uint32_t conc_procs = 1u;
    if (pool->shm_budget) {
        conc_procs = atomic_fetch_add_explicit(&pool->shm_budget->active_procs, 1, memory_order_acq_rel) + 1u;
        if (conc_procs == 0u) conc_procs = 1u;
    }

    uint32_t max_nt = pool->num_threads;
    /* Adaptive Active-Width + Cross-Process Core Budget:
     * Scale down active worker width when sibling forked processes are dispatching concurrently,
     * eliminating core oversubscription and spin-thrashing. */
    uint32_t nt = max_nt;
    if (!epilogue && max_nt > 1) {
        if (conc_procs > 1u) {
            uint32_t budget_nt = max_nt / conc_procs;
            if (budget_nt < 1u) budget_nt = 1u;
            if (budget_nt < nt) nt = budget_nt;
        }
        size_t min_per_worker = (grain > 0) ? grain : 2u;
        size_t needed = (count + min_per_worker - 1u) / min_per_worker;
        if (needed < 1u) needed = 1u;
        if (needed < (size_t)nt) nt = (uint32_t)needed;
    }

    if (nt <= 1 || count < (size_t)nt * 2u) {
        if (!epilogue || max_nt <= 1) {
            atomic_fetch_add_explicit(&pool->stat_static_hits, 1, memory_order_relaxed);
            ood_cpu_pool_t *prev_pool = t_ood_in_pool;
            t_ood_in_pool = pool;
            fn(0, 0, count, user_ctx);
            if (epilogue) epilogue(0, user_ctx);
            t_ood_in_pool = prev_pool;
            if (getpid() == pre_pid) {
                ood_shm_budget_dec(pool->shm_budget);
                ood_dispatch_release(pool);
            } else {
                atomic_init(&pool->dispatch_busy, 0u);
            }
            return OOD_OK;
        }
        nt = max_nt;
    }

    /* Anti-regression policy decision */
    bool use_steal = false;
    if (policy == OOD_POLICY_STEAL) {
        use_steal = true;
    } else if (policy == OOD_POLICY_STATIC) {
        use_steal = false;
    } else {
        /* AUTO: uniform workloads take zero-overhead static fast-path */
        use_steal = (skew >= 1 && count >= (size_t)nt * 16);
    }

    if (use_steal) {
        atomic_fetch_add_explicit(&pool->stat_steal_hits, 1, memory_order_relaxed);
        /* Target ~16 chunks per active worker for balanced stealing without excessive overhead */
        uint32_t target_chunks = nt * 16;
        if (grain == 0) {
            grain = (count + target_chunks - 1) / target_chunks;
            if (grain < 1) grain = 1;
        }
        /* Clamp total chunks to fit in worker deques */
        size_t max_total_chunks = (size_t)nt * (size_t)(pool->deques[0].cap - 1);
        if ((count + grain - 1) / grain > max_total_chunks) {
            grain = (count + max_total_chunks - 1) / max_total_chunks;
        }

        for (uint32_t i = 0; i < nt; i++) deque_reset(&pool->deques[i]);

        /* Distribute chunks across active worker deques in contiguous blocks for L3 locality */
        size_t total_chunks = (count + grain - 1) / grain;
        size_t chunks_per_w = (total_chunks + nt - 1) / nt;
        for (size_t c = 0; c < total_chunks; c++) {
            uint32_t owner = (uint32_t)(c / chunks_per_w);
            if (owner >= nt) owner = nt - 1;
            ood_chunk_t ch;
            ch.begin = c * grain;
            ch.end   = ch.begin + grain;
            if (ch.end > count) ch.end = count;
            deque_push(&pool->deques[owner], ch);
        }
    } else {
        atomic_fetch_add_explicit(&pool->stat_static_hits, 1, memory_order_relaxed);
    }

    pool->cur_fn        = fn;
    pool->cur_epilogue  = epilogue;
    pool->cur_ctx       = user_ctx;
    pool->cur_count     = count;
    pool->cur_active_nt = nt;
    pool->cur_use_steal = use_steal;

    atomic_store_explicit(&pool->active_workers, nt - 1, memory_order_release);

    /* Wake ONLY the active clusters covering [0, nt) using zero-mutex Dekker fast-path */
    uint32_t active_clusters = (nt + OOD_CLUSTER_SIZE - 1u) / OOD_CLUSTER_SIZE;
    for (uint32_t c = 0; c < active_clusters; c++) {
        ood_cluster_t *cl = &pool->clusters[c];
        atomic_fetch_add_explicit(&cl->epoch, 1, memory_order_seq_cst);
        if (atomic_load_explicit(&cl->sleeping, memory_order_seq_cst) > 0) {
            pthread_mutex_lock(&cl->wake_mtx);
            pthread_cond_broadcast(&cl->wake_cv);
            pthread_mutex_unlock(&cl->wake_mtx);
        }
    }

    /* Main thread participates as worker 0 */
    execute_worker_job(pool, 0);

    /* Wait for active peer workers to complete */
    if (getpid() == pre_pid) {
        uint32_t jspins = 0u;
        while (atomic_load_explicit(&pool->active_workers, memory_order_acquire) != 0) {
            if (++jspins > 1024u) { sched_yield(); jspins = 0u; }
            else OOD_CPU_PAUSE();
        }
        ood_shm_budget_dec(pool->shm_budget);
        ood_dispatch_release(pool);
    } else {
        atomic_init(&pool->dispatch_busy, 0u);
    }
    return OOD_OK;
}

ood_status_t ood_cpu_parallel_for(
    ood_cpu_pool_t            *pool,
    size_t                     count,
    const ood_dispatch_opts_t *opts,
    ood_range_fn               fn,
    void                      *user_ctx
) {
    return ood_cpu_parallel_for_ex(pool, count, opts, fn, NULL, user_ctx);
}

void ood_cpu_get_stats(const ood_cpu_pool_t *pool, ood_cpu_stats_t *out_stats) {
    if (!pool || !out_stats) return;
    out_stats->total_dispatches     = atomic_load_explicit(&pool->stat_dispatches, memory_order_relaxed);
    out_stats->static_fastpath_hits = atomic_load_explicit(&pool->stat_static_hits, memory_order_relaxed);
    out_stats->steal_mode_hits      = atomic_load_explicit(&pool->stat_steal_hits, memory_order_relaxed);
    out_stats->total_steals         = atomic_load_explicit(&pool->stat_steals, memory_order_relaxed);
}

void ood_cpu_reset_stats(ood_cpu_pool_t *pool) {
    if (!pool) return;
    atomic_store_explicit(&pool->stat_dispatches, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->stat_static_hits, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->stat_steal_hits, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->stat_steals, 0, memory_order_relaxed);
}

/* =========================================================================
 * v0.7.6: Persistent Big-CPU Wave & Lock-Free Scoreboard
 * ========================================================================= */
typedef struct {
    ood_persistent_fn fn;
    void             *user_ctx;
    uint32_t          num_slots;
} ood_persist_trampoline_t;

static void ood_persist_trampoline(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    (void)end;
    ood_persist_trampoline_t *t = (ood_persist_trampoline_t *)vctx;
    t->fn((uint32_t)begin, t->num_slots, t->user_ctx);
}

ood_status_t ood_cpu_launch_persistent(
    ood_cpu_pool_t    *pool,
    ood_persistent_fn  fn,
    void              *user_ctx
) {
    if (!fn) return OOD_ERR_INVALID_ARG;
    if (pool) ood_cpu_ensure_fork_safe(pool);
    if (!pool || ood_cpu_num_threads(pool) <= 1) {
        fn(0, 1, user_ctx);
        return OOD_OK;
    }
    uint32_t nt = ood_cpu_num_threads(pool);
    ood_persist_trampoline_t tramp = { fn, user_ctx, nt };
    return ood_cpu_parallel_team(pool, nt, ood_persist_trampoline, &tramp);
}

void ood_wave_init(ood_wave_t *w, uint32_t num_slots) {
    w->num_slots = num_slots;
    atomic_store_explicit(&w->arrived, 0u, memory_order_relaxed);
    atomic_store_explicit(&w->sense, 0u, memory_order_relaxed);
}

void ood_wave_sync(ood_wave_t *w, uint32_t *local_sense) {
    uint32_t nt = w->num_slots;
    if (nt <= 1) return;
    uint32_t next_sense = (*local_sense) ^ 1u;
    *local_sense = next_sense;
    if (atomic_fetch_add_explicit(&w->arrived, 1u, memory_order_acq_rel) == nt - 1u) {
        atomic_store_explicit(&w->arrived, 0u, memory_order_relaxed);
        atomic_store_explicit(&w->sense, next_sense, memory_order_release);
    } else {
        uint32_t spins = 0;
        while (atomic_load_explicit(&w->sense, memory_order_acquire) != next_sense) {
            if (++spins > 512u) {
                sched_yield();
                spins = 0;
            } else {
#if defined(__x86_64__) || defined(_M_X64)
                OOD_CPU_PAUSE();
#elif defined(__aarch64__)
                __asm__ __volatile__("yield" ::: "memory");
#endif
            }
        }
    }
}
