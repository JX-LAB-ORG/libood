/*
 * libood - CPU Out-of-Order Engine ("One Big CPU" Unified EU Chassis)
 *   - Process-wide unified Big-CPU pool (`ood_cpu_global`) with 1:1 CPU affinity takeover
 *   - Per-EU IDLE/BUSY state machine for zero-blocking multi-submitter concurrency
 *   - Chase-Lev Lock-Free Work-Stealing + Anti-Regression + Single-EU Async Offload
 */
#ifndef LIBOOD_OOD_CPU_H
#define LIBOOD_OOD_CPU_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ood_cpu_pool ood_cpu_pool_t;

/* Task range callback: executes indices [begin, end) on worker_id */
typedef void (*ood_range_fn)(uint32_t worker_id, size_t begin, size_t end, void *user_ctx);

/* Per-worker epilogue callback: runs once per worker right before barrier release */
typedef void (*ood_epilogue_fn)(uint32_t worker_id, void *user_ctx);

/* Persistent Big-CPU Execution Unit callback: runs once per slot for an entire multi-stage wave */
typedef void (*ood_persistent_fn)(uint32_t slot_id, uint32_t num_slots, void *user_ctx);

/* Single-EU asynchronous offload callback */
typedef void (*ood_eu_fn)(void *user_ctx);

/* Stack-allocatable handle for single-EU async offload (zero heap, zero pthread_create) */
typedef struct {
    ood_cpu_pool_t               *pool;
    uint32_t                      eu_id;
    _Alignas(64) _Atomic uint32_t done;
    ood_eu_fn                     fn;
    void                         *user_ctx;
} ood_eu_task_t;

/* Cache-line-aligned lock-free sense-reversing scoreboard for Persistent Big-CPU waves */
typedef struct {
    _Alignas(64) uint32_t num_slots;
    _Alignas(64) _Atomic uint32_t arrived;
    _Alignas(64) _Atomic uint32_t sense;
} ood_wave_t;

typedef struct {
    uint32_t     num_threads;      /* 0 = auto-detect available CPUs (sched_getaffinity) */
    uint32_t     deque_capacity;   /* Power of 2, 0 = default (4096 chunks per worker) */
    uint32_t     spin_iters;       /* Spin before futex/cond yield, 0 = default (4000) */
} ood_cpu_config_t;

typedef struct {
    ood_policy_t policy;           /* OOD_POLICY_AUTO / STATIC / STEAL */
    size_t       grain_size;       /* Min items per chunk, 0 = auto */
    uint32_t     expected_skew;    /* 0 = uniform, 1 = moderate, 2+ = heavy skew (hint for AUTO) */
} ood_dispatch_opts_t;

typedef struct {
    uint64_t total_dispatches;
    uint64_t static_fastpath_hits;
    uint64_t steal_mode_hits;
    uint64_t total_steals;
} ood_cpu_stats_t;

/* Process-wide unified Big-CPU pool (takes over all available CPUs 1:1, fork-safe singleton). */
ood_cpu_pool_t *ood_cpu_global(void);

ood_cpu_pool_t *ood_cpu_create(const ood_cpu_config_t *cfg);
void            ood_cpu_destroy(ood_cpu_pool_t *pool);
uint32_t        ood_cpu_num_threads(const ood_cpu_pool_t *pool);
uint32_t        ood_cpu_available_threads(const ood_cpu_pool_t *pool);

/*
 * Claim 1 currently-IDLE resident EU from the Big-CPU pool and run fn(user_ctx) asynchronously.
 * Returns true if dispatched (caller must later call ood_cpu_wait_eu), or false if no idle EU
 * is available. Zero pthread_create / pthread_join.
 */
bool ood_cpu_try_spawn_eu(
    ood_cpu_pool_t *pool,
    ood_eu_fn       fn,
    void           *user_ctx,
    ood_eu_task_t  *out_task
);
void ood_cpu_wait_eu(ood_eu_task_t *task);

/*
 * Launches an exact team of nthreads workers [0, nthreads), invoking fn(wid, wid, wid+1, user_ctx)
 * once per worker. Fork-safe and participates in cross-process core-budget tracking.
 */
ood_status_t ood_cpu_parallel_team(
    ood_cpu_pool_t *pool,
    uint32_t        nthreads,
    ood_range_fn    fn,
    void           *user_ctx
);

/*
 * Parallel-for over [0, count) using either static fast-path or Chase-Lev work-stealing.
 * Non-blocking multi-submitter: dynamically claims currently-IDLE EUs without stalling peers.
 */
ood_status_t ood_cpu_parallel_for(
    ood_cpu_pool_t            *pool,
    size_t                     count,
    const ood_dispatch_opts_t *opts,
    ood_range_fn               fn,
    void                      *user_ctx
);

/*
 * Single-pass parallel-for with per-worker epilogue (eliminates second barrier for drain/flush).
 */
ood_status_t ood_cpu_parallel_for_ex(
    ood_cpu_pool_t            *pool,
    size_t                     count,
    const ood_dispatch_opts_t *opts,
    ood_range_fn               fn,
    ood_epilogue_fn            epilogue,
    void                      *user_ctx
);

/*
 * Persistent Big-CPU Wave: launches all execution slots once for a multi-stage
 * dataflow computation (zero repeated parallel_for wake/join overhead).
 */
ood_status_t ood_cpu_launch_persistent(
    ood_cpu_pool_t    *pool,
    ood_persistent_fn  fn,
    void              *user_ctx
);

void ood_wave_init(ood_wave_t *w, uint32_t num_slots);
void ood_wave_sync(ood_wave_t *w, uint32_t *local_sense);

void ood_cpu_get_stats(const ood_cpu_pool_t *pool, ood_cpu_stats_t *out_stats);
void ood_cpu_reset_stats(ood_cpu_pool_t *pool);

#ifdef __cplusplus
}
#endif

#endif /* LIBOOD_OOD_CPU_H */
