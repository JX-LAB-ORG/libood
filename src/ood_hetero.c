/*
 * libood v0.7 - Heterogeneous Unified Dispatcher Implementation
 *   1. `ood_hetero_run`: Concurrent CPU Pool + Async GPU Feeder over one shared
 *      EMA + Guided Tail-Decay stream.
 *   2. `ood_hetero_run_dualq`: Dual-Affinity Size-Aware Routing (CPU-Tiny vs GPU-Heavy)
 *      with zero-wait cross-device work-stealing.
 */
#define _POSIX_C_SOURCE 200809L
#include "ood.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

static inline double hetero_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* =========================================================================
 * 1. Unified Adaptive Stream Orchestrator (`ood_hetero_run`)
 * ========================================================================= */
typedef struct {
    ood_hetero_stream_t     *stream;
    ood_hetero_cpu_range_fn  cpu_fn;
    ood_hetero_gpu_range_fn  gpu_fn;
    void                    *user_ctx;
    size_t                   cpu_min_chunk;
    size_t                   cpu_max_chunk;
    size_t                   gpu_min_chunk;
    size_t                   gpu_max_chunk;
    uint32_t                 gpu_wid;
    double                   gpu_wall_ms;
    double                   cpu_wall_ms;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t cpu_max_us;
} hetero_run_ctx_t;

static void *hetero_gpu_feeder_thread(void *arg) {
    hetero_run_ctx_t *rc = (hetero_run_ctx_t *)arg;
    double t_start = hetero_now_ms();
    size_t begin = 0, end = 0;
    while (ood_hetero_claim_adaptive(rc->stream, true, rc->gpu_min_chunk, rc->gpu_max_chunk, &begin, &end)) {
        double c0 = hetero_now_ms();
        rc->gpu_fn(begin, end, rc->user_ctx);
        double dt = hetero_now_ms() - c0;
        ood_hetero_record_progress(rc->stream, true, end - begin, dt);
    }
    rc->gpu_wall_ms = hetero_now_ms() - t_start;
    return NULL;
}

static inline void hetero_atomic_max_u64(_Atomic uint64_t *dst, uint64_t val) {
    uint64_t cur = atomic_load_explicit(dst, memory_order_relaxed);
    while (val > cur) {
        if (atomic_compare_exchange_weak_explicit(
                dst, &cur, val, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

static void hetero_cpu_worker_fn(uint32_t wid, size_t begin_idx, size_t end_idx, void *arg) {
    (void)begin_idx;
    (void)end_idx;
    hetero_run_ctx_t *rc = (hetero_run_ctx_t *)arg;
    double t0 = hetero_now_ms();
    size_t begin = 0, end = 0;
    while (ood_hetero_claim_adaptive(rc->stream, false, rc->cpu_min_chunk, rc->cpu_max_chunk, &begin, &end)) {
        double c0 = hetero_now_ms();
        rc->cpu_fn(wid, begin, end, rc->user_ctx);
        double dt = hetero_now_ms() - c0;
        ood_hetero_record_progress(rc->stream, false, end - begin, dt);
    }
    double el = hetero_now_ms() - t0;
    hetero_atomic_max_u64(&rc->cpu_max_us, (uint64_t)(el * 1000.0));
}

static void hetero_unified_worker_fn(uint32_t wid, size_t begin_idx, size_t end_idx, void *arg) {
    hetero_run_ctx_t *rc = (hetero_run_ctx_t *)arg;
    if (wid == rc->gpu_wid) {
        hetero_gpu_feeder_thread(rc);
    } else {
        hetero_cpu_worker_fn(wid, begin_idx, end_idx, rc);
    }
}

ood_status_t ood_hetero_run(
    ood_cpu_pool_t          *cpu_pool,
    const ood_hetero_opts_t *opts,
    ood_hetero_cpu_range_fn  cpu_fn,
    ood_hetero_gpu_range_fn  gpu_fn,
    void                    *user_ctx,
    ood_hetero_stats_t      *out_stats
) {
    if (!opts || (!cpu_fn && !gpu_fn)) return OOD_ERR_INVALID_ARG;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (opts->total_items == 0) return OOD_OK;

    size_t total = opts->total_items;
    size_t cpu_max = opts->cpu_chunk_size ? opts->cpu_chunk_size : 4096u;
    size_t gpu_max = opts->gpu_chunk_size ? opts->gpu_chunk_size : 65536u;
    size_t cpu_min = opts->cpu_min_chunk  ? opts->cpu_min_chunk  : 256u;
    size_t gpu_min = opts->gpu_min_chunk  ? opts->gpu_min_chunk  : 4096u;
    size_t gpu_thr = opts->gpu_min_items  ? opts->gpu_min_items  : 4096u;

    if (cpu_min > cpu_max) cpu_min = cpu_max;
    if (gpu_min > gpu_max) gpu_min = gpu_max;

    ood_hetero_stream_t stream;
    ood_hetero_stream_init(&stream, total);

    uint32_t nt = cpu_pool ? ood_cpu_num_threads(cpu_pool) : 1u;
    hetero_run_ctx_t rc = {
        .stream = &stream,
        .cpu_fn = cpu_fn,
        .gpu_fn = gpu_fn,
        .user_ctx = user_ctx,
        .cpu_min_chunk = cpu_min,
        .cpu_max_chunk = cpu_max,
        .gpu_min_chunk = gpu_min,
        .gpu_max_chunk = gpu_max,
        .gpu_wid = (nt >= 2u) ? (nt - 1u) : UINT32_MAX,
        .gpu_wall_ms = 0.0,
        .cpu_wall_ms = 0.0
    };
    atomic_init(&rc.cpu_max_us, 0u);

    bool use_gpu = (gpu_fn != NULL) && (!cpu_fn || total >= gpu_thr);
    double t0 = hetero_now_ms();

    if (use_gpu && cpu_fn != NULL && cpu_pool && nt >= 2u) {
        /* Unified Big-CPU persistent EU dispatch: zero pthread_create / pthread_join! */
        ood_cpu_parallel_team(cpu_pool, nt, hetero_unified_worker_fn, &rc);
        rc.cpu_wall_ms = (double)atomic_load_explicit(&rc.cpu_max_us, memory_order_relaxed) * 1e-3;
    } else {
        pthread_t gpu_tid;
        bool gpu_spawned = false;
        if (use_gpu && cpu_fn != NULL) {
            if (pthread_create(&gpu_tid, NULL, hetero_gpu_feeder_thread, &rc) == 0) {
                gpu_spawned = true;
            }
        }

        if (cpu_fn != NULL) {
            double ct0 = hetero_now_ms();
            if (!cpu_pool || nt <= 1u || total <= cpu_min) {
                hetero_cpu_worker_fn(0u, 0u, 1u, &rc);
            } else {
                ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STATIC, .grain_size = 1, .expected_skew = 0 };
                ood_cpu_parallel_for(cpu_pool, (size_t)nt, &dopts, hetero_cpu_worker_fn, &rc);
            }
            rc.cpu_wall_ms = hetero_now_ms() - ct0;
        } else if (use_gpu) {
            hetero_gpu_feeder_thread(&rc);
        }

        if (gpu_spawned) {
            pthread_join(gpu_tid, NULL);
        }
    }

    double wall_ms = hetero_now_ms() - t0;
    if (out_stats) {
        size_t cd = atomic_load_explicit(&stream.cpu_done, memory_order_relaxed);
        size_t gd = atomic_load_explicit(&stream.gpu_done, memory_order_relaxed);
        out_stats->cpu_items_done = cd;
        out_stats->gpu_items_done = gd;
        out_stats->cpu_chunks     = atomic_load_explicit(&stream.cpu_chunks, memory_order_relaxed);
        out_stats->gpu_chunks     = atomic_load_explicit(&stream.gpu_chunks, memory_order_relaxed);
        out_stats->cross_steals   = 0;
        out_stats->cpu_share_pct  = (total > 0) ? (100.0 * (double)cd / (double)total) : 0.0;
        out_stats->gpu_share_pct  = (total > 0) ? (100.0 * (double)gd / (double)total) : 0.0;
        out_stats->cpu_wall_ms    = rc.cpu_wall_ms;
        out_stats->gpu_wall_ms    = rc.gpu_wall_ms;
        out_stats->wall_ms        = wall_ms;
        double diff = fabs(rc.cpu_wall_ms - rc.gpu_wall_ms);
        out_stats->tail_imbalance_pct = (use_gpu && cpu_fn && wall_ms > 1e-6)
            ? (100.0 * diff / wall_ms) : 0.0;
    }
    return OOD_OK;
}

/* =========================================================================
 * 2. Dual-Affinity Size-Aware Routing + Cross-Device Stealing
 * ========================================================================= */
typedef struct {
    size_t                  *tiny_ids;
    size_t                   tiny_count;
    size_t                  *heavy_ids;
    size_t                   heavy_count;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic size_t tiny_head;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic size_t heavy_head;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic size_t cpu_done;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic size_t gpu_done;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t cpu_chunks;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t gpu_chunks;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t cross_steals;

    size_t                   gpu_batch_max;
    bool                     allow_cpu_steal_gpu;
    bool                     allow_gpu_steal_cpu;
    ood_hetero_task_exec_fn  cpu_task_fn;
    ood_hetero_gpu_batch_fn  gpu_batch_fn;
    void                    *user_ctx;
    uint32_t                 gpu_wid;
    double                   cpu_wall_ms;
    double                   gpu_wall_ms;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t cpu_max_us;
} dualq_ctx_t;

static void *dualq_gpu_feeder(void *arg) {
    dualq_ctx_t *dc = (dualq_ctx_t *)arg;
    double t0 = hetero_now_ms();
    size_t bmax = dc->gpu_batch_max;

    /* 1. Drain GPU-Heavy affinity queue first (adaptive tail-shrinking batch) */
    for (;;) {
        size_t cur = atomic_load_explicit(&dc->heavy_head, memory_order_relaxed);
        if (cur >= dc->heavy_count) break;
        size_t rem = dc->heavy_count - cur;
        size_t take = (rem > bmax) ? bmax : rem;
        /* Leave small tail chunks for smooth finish when CPU can also steal */
        if (dc->allow_cpu_steal_gpu && rem <= bmax * 2 && take > 4) {
            take = (rem + 1) / 2;
        }
        size_t base = atomic_fetch_add_explicit(&dc->heavy_head, take, memory_order_relaxed);
        if (base >= dc->heavy_count) break;
        size_t cnt = (base + take <= dc->heavy_count) ? take : (dc->heavy_count - base);
        dc->gpu_batch_fn(dc->heavy_ids + base, cnt, dc->user_ctx);
        atomic_fetch_add_explicit(&dc->gpu_done, cnt, memory_order_relaxed);
        atomic_fetch_add_explicit(&dc->gpu_chunks, 1, memory_order_relaxed);
    }

    /* 2. Optional cross-device steal from CPU-Tiny queue if allowed */
    if (dc->allow_gpu_steal_cpu) {
        for (;;) {
            size_t cur = atomic_load_explicit(&dc->tiny_head, memory_order_relaxed);
            if (cur >= dc->tiny_count) break;
            size_t rem = dc->tiny_count - cur;
            size_t take = (rem > bmax) ? bmax : rem;
            size_t base = atomic_fetch_add_explicit(&dc->tiny_head, take, memory_order_relaxed);
            if (base >= dc->tiny_count) break;
            size_t cnt = (base + take <= dc->tiny_count) ? take : (dc->tiny_count - base);
            dc->gpu_batch_fn(dc->tiny_ids + base, cnt, dc->user_ctx);
            atomic_fetch_add_explicit(&dc->gpu_done, cnt, memory_order_relaxed);
            atomic_fetch_add_explicit(&dc->gpu_chunks, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&dc->cross_steals, cnt, memory_order_relaxed);
        }
    }

    dc->gpu_wall_ms = hetero_now_ms() - t0;
    return NULL;
}

static void dualq_cpu_worker(uint32_t wid, size_t b, size_t e, void *arg) {
    (void)b; (void)e;
    dualq_ctx_t *dc = (dualq_ctx_t *)arg;
    double t0 = hetero_now_ms();

    /* 1. Drain CPU-Tiny affinity queue first (zero launch/PCIe overhead) */
    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&dc->tiny_head, 1, memory_order_relaxed);
        if (idx >= dc->tiny_count) break;
        dc->cpu_task_fn(wid, dc->tiny_ids[idx], dc->user_ctx);
        atomic_fetch_add_explicit(&dc->cpu_done, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&dc->cpu_chunks, 1, memory_order_relaxed);
    }

    /* 2. Cross-device steal from GPU-Heavy queue once CPU-Tiny queue is empty */
    if (dc->allow_cpu_steal_gpu) {
        for (;;) {
            size_t idx = atomic_fetch_add_explicit(&dc->heavy_head, 1, memory_order_relaxed);
            if (idx >= dc->heavy_count) break;
            dc->cpu_task_fn(wid, dc->heavy_ids[idx], dc->user_ctx);
            atomic_fetch_add_explicit(&dc->cpu_done, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&dc->cpu_chunks, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&dc->cross_steals, 1, memory_order_relaxed);
        }
    }
    double el = hetero_now_ms() - t0;
    hetero_atomic_max_u64(&dc->cpu_max_us, (uint64_t)(el * 1000.0));
}

static void dualq_unified_worker(uint32_t wid, size_t b, size_t e, void *arg) {
    dualq_ctx_t *dc = (dualq_ctx_t *)arg;
    if (wid == dc->gpu_wid) {
        dualq_gpu_feeder(dc);
        /* Once GPU work is drained, seamlessly help drain any leftover CPU-Tiny tasks */
        if (dc->cpu_task_fn) {
            for (;;) {
                size_t idx = atomic_fetch_add_explicit(&dc->tiny_head, 1, memory_order_relaxed);
                if (idx >= dc->tiny_count) break;
                dc->cpu_task_fn(wid, dc->tiny_ids[idx], dc->user_ctx);
                atomic_fetch_add_explicit(&dc->cpu_done, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&dc->cpu_chunks, 1, memory_order_relaxed);
            }
        }
    } else {
        dualq_cpu_worker(wid, b, e, dc);
    }
}

ood_status_t ood_hetero_run_dualq(
    ood_cpu_pool_t                *cpu_pool,
    const ood_hetero_dualq_opts_t *opts,
    ood_hetero_classify_fn         classify_fn,
    ood_hetero_task_exec_fn        cpu_task_fn,
    ood_hetero_gpu_batch_fn        gpu_batch_fn,
    void                          *user_ctx,
    ood_hetero_stats_t            *out_stats
) {
    if (!opts || !classify_fn || (!cpu_task_fn && !gpu_batch_fn)) return OOD_ERR_INVALID_ARG;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (opts->total_tasks == 0) return OOD_OK;

    size_t N = opts->total_tasks;
    size_t *tiny_ids  = (size_t *)malloc(N * sizeof(size_t));
    size_t *heavy_ids = (size_t *)malloc(N * sizeof(size_t));
    if (!tiny_ids || !heavy_ids) {
        free(tiny_ids);
        free(heavy_ids);
        return OOD_ERR_NOMEM;
    }

    size_t nt_cnt = 0, nh_cnt = 0;
    for (size_t i = 0; i < N; i++) {
        if (classify_fn(i, user_ctx) == OOD_AFFINITY_GPU_HEAVY && gpu_batch_fn != NULL) {
            heavy_ids[nh_cnt++] = i;
        } else {
            tiny_ids[nt_cnt++] = i;
        }
    }

    dualq_ctx_t dc;
    memset(&dc, 0, sizeof(dc));
    dc.tiny_ids            = tiny_ids;
    dc.tiny_count          = nt_cnt;
    dc.heavy_ids           = heavy_ids;
    dc.heavy_count         = nh_cnt;
    dc.gpu_batch_max       = opts->gpu_batch_max ? opts->gpu_batch_max : 16u;
    dc.allow_cpu_steal_gpu = opts->allow_cpu_steal_gpu && (cpu_task_fn != NULL);
    dc.allow_gpu_steal_cpu = opts->allow_gpu_steal_cpu && (gpu_batch_fn != NULL);
    dc.cpu_task_fn         = cpu_task_fn;
    dc.gpu_batch_fn        = gpu_batch_fn;
    dc.user_ctx            = user_ctx;
    atomic_init(&dc.tiny_head, 0);
    atomic_init(&dc.heavy_head, 0);
    atomic_init(&dc.cpu_done, 0);
    atomic_init(&dc.gpu_done, 0);
    atomic_init(&dc.cpu_chunks, 0);
    atomic_init(&dc.gpu_chunks, 0);
    atomic_init(&dc.cross_steals, 0);

    uint32_t nt = cpu_pool ? ood_cpu_num_threads(cpu_pool) : 1u;
    dc.gpu_wid = (nt >= 2u) ? (nt - 1u) : UINT32_MAX;
    atomic_init(&dc.cpu_max_us, 0u);

    double t0 = hetero_now_ms();
    bool need_gpu = (gpu_batch_fn != NULL) && (nh_cnt > 0 || dc.allow_gpu_steal_cpu);

    if (need_gpu && cpu_task_fn != NULL && cpu_pool && nt >= 2u) {
        /* Unified Big-CPU persistent EU dispatch: zero pthread_create / pthread_join! */
        ood_cpu_parallel_team(cpu_pool, nt, dualq_unified_worker, &dc);
        dc.cpu_wall_ms = (double)atomic_load_explicit(&dc.cpu_max_us, memory_order_relaxed) * 1e-3;
    } else {
        pthread_t gpu_tid;
        bool gpu_spawned = false;
        if (need_gpu && cpu_task_fn != NULL) {
            if (pthread_create(&gpu_tid, NULL, dualq_gpu_feeder, &dc) == 0) {
                gpu_spawned = true;
            }
        }

        if (cpu_task_fn != NULL) {
            double ct0 = hetero_now_ms();
            if (!cpu_pool || nt <= 1u) {
                dualq_cpu_worker(0u, 0u, 1u, &dc);
            } else {
                ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STATIC, .grain_size = 1, .expected_skew = 0 };
                ood_cpu_parallel_for(cpu_pool, (size_t)nt, &dopts, dualq_cpu_worker, &dc);
            }
            dc.cpu_wall_ms = hetero_now_ms() - ct0;
        } else if (need_gpu) {
            dualq_gpu_feeder(&dc);
        }

        if (gpu_spawned) {
            pthread_join(gpu_tid, NULL);
        }
    }

    double wall_ms = hetero_now_ms() - t0;
    if (out_stats) {
        size_t cd = atomic_load_explicit(&dc.cpu_done, memory_order_relaxed);
        size_t gd = atomic_load_explicit(&dc.gpu_done, memory_order_relaxed);
        out_stats->cpu_items_done = cd;
        out_stats->gpu_items_done = gd;
        out_stats->cpu_chunks     = atomic_load_explicit(&dc.cpu_chunks, memory_order_relaxed);
        out_stats->gpu_chunks     = atomic_load_explicit(&dc.gpu_chunks, memory_order_relaxed);
        out_stats->cross_steals   = atomic_load_explicit(&dc.cross_steals, memory_order_relaxed);
        out_stats->cpu_share_pct  = 100.0 * (double)cd / (double)N;
        out_stats->gpu_share_pct  = 100.0 * (double)gd / (double)N;
        out_stats->cpu_wall_ms    = dc.cpu_wall_ms;
        out_stats->gpu_wall_ms    = dc.gpu_wall_ms;
        out_stats->wall_ms        = wall_ms;
        double diff = fabs(dc.cpu_wall_ms - dc.gpu_wall_ms);
        out_stats->tail_imbalance_pct = (need_gpu && cpu_task_fn && wall_ms > 1e-6)
            ? (100.0 * diff / wall_ms) : 0.0;
    }

    free(tiny_ids);
    free(heavy_ids);
    return OOD_OK;
}
