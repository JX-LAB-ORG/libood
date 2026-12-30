/*
 * libood v0.7 - Heterogeneous Unified Super-SIMD Dispatcher (Unified CPU + GPU Heterogeneous Scheduler)
 *
 * Unifies CPU Elastic Super-SIMD workers and GPU Warp-Regen / Persistent Tensor-Core
 * workers onto shared lock-free streams with:
 *   1. Live Throughput EMA + Guided Tail-Decay Chunking:
 *      - Tracks real-time CPU vs GPU throughput (items/ms) via lock-free EMA.
 *      - Shrinks chunk size smoothly in the tail (`remaining * share / 2`) so CPU and GPU
 *        finish at the exact same millisecond (zero straggler tail latency), even under
 *        GPU thermal throttling or CPU background load.
 *   2. Dual-Affinity Size-Aware Routing + Cross-Device Work-Stealing:
 *      - Routes tiny / latency-sensitive tasks (e.g. <= 16x16x32 GEMM) to CPU (zero launch
 *        & PCIe overhead) and heavy throughput tasks to GPU.
 *      - Once either device drains its affinity queue, it steals from the other queue so
 *        neither device sits idle.
 *   3. Zero-Overhead Tiny Fast Path:
 *      - Bypasses GPU feeder thread spawning entirely when `total_items < gpu_min_items`.
 */
#ifndef LIBOOD_OOD_HETERO_H
#define LIBOOD_OOD_HETERO_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t   total_items;
    size_t   cpu_chunk_size;   /* Max chunk for CPU workers (0 = auto) */
    size_t   gpu_chunk_size;   /* Max chunk for GPU device (0 = auto) */
    size_t   cpu_min_chunk;    /* Tail-decay floor for CPU (0 = auto) */
    size_t   gpu_min_chunk;    /* Tail-decay floor for GPU (0 = auto) */
    size_t   gpu_min_items;    /* Below this total_items, skip GPU thread completely */
} ood_hetero_opts_t;

typedef struct {
    size_t   cpu_items_done;
    size_t   gpu_items_done;
    uint64_t cpu_chunks;
    uint64_t gpu_chunks;
    uint64_t cross_steals;
    double   cpu_share_pct;
    double   gpu_share_pct;
    double   cpu_wall_ms;
    double   gpu_wall_ms;
    double   wall_ms;
    double   tail_imbalance_pct; /* |cpu_wall_ms - gpu_wall_ms| / wall_ms * 100 */
} ood_hetero_stats_t;

typedef struct {
    size_t total_items;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic size_t   cursor;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic size_t   cpu_done;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic size_t   gpu_done;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t cpu_chunks;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t gpu_chunks;
    /* Lock-free EMA throughput in (items * 1024) / ms (fixed-point, 0 = unmeasured) */
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t cpu_rate_fp;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t gpu_rate_fp;
} ood_hetero_stream_t;

static inline void ood_hetero_stream_init(ood_hetero_stream_t *s, size_t total_items) {
    s->total_items = total_items;
    atomic_init(&s->cursor, 0);
    atomic_init(&s->cpu_done, 0);
    atomic_init(&s->gpu_done, 0);
    atomic_init(&s->cpu_chunks, 0);
    atomic_init(&s->gpu_chunks, 0);
    atomic_init(&s->cpu_rate_fp, 0);
    atomic_init(&s->gpu_rate_fp, 0);
}

/* Record completed chunk timing to update live EMA throughput (alpha = 0.25) */
static inline void ood_hetero_record_progress(
    ood_hetero_stream_t *s,
    bool                 is_gpu,
    size_t               items_done,
    double               elapsed_ms
) {
    if (items_done == 0) return;
    if (is_gpu) {
        atomic_fetch_add_explicit(&s->gpu_done, items_done, memory_order_relaxed);
        atomic_fetch_add_explicit(&s->gpu_chunks, 1, memory_order_relaxed);
    } else {
        atomic_fetch_add_explicit(&s->cpu_done, items_done, memory_order_relaxed);
        atomic_fetch_add_explicit(&s->cpu_chunks, 1, memory_order_relaxed);
    }
    if (elapsed_ms < 1e-4) elapsed_ms = 1e-4;
    uint64_t sample = (uint64_t)(((double)items_done * 1024.0) / elapsed_ms);
    if (sample == 0) sample = 1;
    _Atomic uint64_t *slot = is_gpu ? &s->gpu_rate_fp : &s->cpu_rate_fp;
    uint64_t prev = atomic_load_explicit(slot, memory_order_relaxed);
    uint64_t next = (prev == 0) ? sample : ((prev * 3ull + sample) >> 2);
    atomic_store_explicit(slot, next, memory_order_relaxed);
}

/* Lock-free fixed-chunk claim (v0.6 compatible) */
static inline bool ood_hetero_claim(
    ood_hetero_stream_t *s,
    size_t               chunk_size,
    size_t              *out_begin,
    size_t              *out_end
) {
    if (chunk_size == 0) chunk_size = 1;
    size_t base = atomic_fetch_add_explicit(&s->cursor, chunk_size, memory_order_relaxed);
    if (base >= s->total_items) return false;
    size_t end = base + chunk_size;
    if (end > s->total_items) end = s->total_items;
    *out_begin = base;
    *out_end   = end;
    return true;
}

/*
 * Lock-free EMA + Guided Tail-Decay Adaptive Claim:
 * Dynamically shrinks chunk size as `remaining -> 0` proportional to this device's
 * live share of total throughput, preventing slow-tail stragglers.
 */
static inline bool ood_hetero_claim_adaptive(
    ood_hetero_stream_t *s,
    bool                 is_gpu,
    size_t               min_chunk,
    size_t               max_chunk,
    size_t              *out_begin,
    size_t              *out_end
) {
    if (min_chunk == 0) min_chunk = 1;
    if (max_chunk < min_chunk) max_chunk = min_chunk;

    size_t cur = atomic_load_explicit(&s->cursor, memory_order_relaxed);
    while (cur < s->total_items) {
        size_t rem = s->total_items - cur;
        uint64_t r_cpu = atomic_load_explicit(&s->cpu_rate_fp, memory_order_relaxed);
        uint64_t r_gpu = atomic_load_explicit(&s->gpu_rate_fp, memory_order_relaxed);

        size_t want = max_chunk;
        if (r_cpu > 0 && r_gpu > 0) {
            double share = is_gpu
                ? ((double)r_gpu / (double)(r_cpu + r_gpu))
                : ((double)r_cpu / (double)(r_cpu + r_gpu));
            /* Guided tail decay: take at most half of this device's expected remaining share */
            size_t guided = (size_t)((double)rem * share * 0.5);
            if (guided < want) want = guided;
        } else {
            /* Cold-start guided decay before both devices have reported 1 sample */
            size_t guided = rem / 4;
            if (guided < want) want = guided;
        }
        if (want < min_chunk) want = min_chunk;
        if (want > rem)       want = rem;

        size_t next = cur + want;
        if (atomic_compare_exchange_weak_explicit(
                &s->cursor, &cur, next,
                memory_order_relaxed, memory_order_relaxed)) {
            *out_begin = cur;
            *out_end   = next;
            return true;
        }
    }
    return false;
}

/* Callbacks for unified concurrent CPU + GPU stream execution */
typedef void (*ood_hetero_cpu_range_fn)(uint32_t wid, size_t begin, size_t end, void *user_ctx);
typedef void (*ood_hetero_gpu_range_fn)(size_t begin, size_t end, void *user_ctx);

/*
 * Run a unified heterogeneous job concurrently across `cpu_pool` and an async GPU feeder.
 * - If `gpu_fn == NULL` or `total_items < opts->gpu_min_items`, runs zero-overhead CPU-only.
 * - Uses EMA + Guided Tail-Decay chunking so CPU and GPU finish together.
 */
ood_status_t ood_hetero_run(
    ood_cpu_pool_t          *cpu_pool,
    const ood_hetero_opts_t *opts,
    ood_hetero_cpu_range_fn  cpu_fn,
    ood_hetero_gpu_range_fn  gpu_fn,
    void                    *user_ctx,
    ood_hetero_stats_t      *out_stats
);

/* =========================================================================
 * Dual-Affinity Size-Aware Queue + Cross-Device Work-Stealing
 * ========================================================================= */
typedef enum {
    OOD_AFFINITY_CPU_TINY  = 0, /* Small / latency-sensitive: CPU runs first, zero PCIe */
    OOD_AFFINITY_GPU_HEAVY = 1  /* Heavy / compute-bound: GPU runs first */
} ood_hetero_affinity_t;

typedef ood_hetero_affinity_t (*ood_hetero_classify_fn)(size_t task_id, void *user_ctx);
typedef void (*ood_hetero_task_exec_fn)(uint32_t wid, size_t task_id, void *user_ctx);
typedef void (*ood_hetero_gpu_batch_fn)(const size_t *task_ids, size_t count, void *user_ctx);

typedef struct {
    size_t total_tasks;
    size_t gpu_batch_max;       /* Max tasks per GPU batch launch (0 = auto 16) */
    bool   allow_cpu_steal_gpu; /* If true, CPU steals heavy tasks after tiny queue empties */
    bool   allow_gpu_steal_cpu; /* If true, GPU steals tiny tasks if heavy queue empties early */
} ood_hetero_dualq_opts_t;

/*
 * Partition `total_tasks` into CPU-Tiny and GPU-Heavy affinity queues and execute
 * concurrently with zero-wait cross-device stealing.
 */
ood_status_t ood_hetero_run_dualq(
    ood_cpu_pool_t                *cpu_pool,
    const ood_hetero_dualq_opts_t *opts,
    ood_hetero_classify_fn         classify_fn,
    ood_hetero_task_exec_fn        cpu_task_fn,
    ood_hetero_gpu_batch_fn        gpu_batch_fn,
    void                          *user_ctx,
    ood_hetero_stats_t            *out_stats
);

/* =========================================================================
 * v0.9.6: N-Lane Multi-Channel Lock-Free EMA + Guided Tail-Decay Stream
 *
 * Generalizes 2-way CPU/GPU hetero scheduling to up to OOD_MCHAN_MAX_LANES
 * heterogeneous compute channels (e.g. Big-Core VNNI/i8mm, Little-Core FP16,
 * ARMv8.0 NEON INT8, Adreno/Vulkan GPU, Hexagon/Accel NPU) sharing one
 * lock-free cursor with live per-lane EMA throughput & synchronized tail finish.
 * ========================================================================= */
#define OOD_MCHAN_MAX_LANES 16u

typedef struct {
    _Alignas(OOD_CACHELINE_SIZE) _Atomic size_t   items_done;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t chunks;
    /* Fixed-point EMA throughput in (items * 1024) / ms (0 = unmeasured) */
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t rate_fp;
} ood_mchan_lane_state_t;

typedef struct {
    size_t   total_items;
    uint32_t num_lanes;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic size_t cursor;
    ood_mchan_lane_state_t lanes[OOD_MCHAN_MAX_LANES];
} ood_mchan_stream_t;

static inline void ood_mchan_stream_init(ood_mchan_stream_t *s, size_t total_items, uint32_t num_lanes) {
    if (num_lanes == 0u) num_lanes = 1u;
    if (num_lanes > OOD_MCHAN_MAX_LANES) num_lanes = OOD_MCHAN_MAX_LANES;
    s->total_items = total_items;
    s->num_lanes   = num_lanes;
    atomic_init(&s->cursor, 0u);
    for (uint32_t i = 0; i < OOD_MCHAN_MAX_LANES; i++) {
        atomic_init(&s->lanes[i].items_done, 0u);
        atomic_init(&s->lanes[i].chunks, 0u);
        atomic_init(&s->lanes[i].rate_fp, 0u);
    }
}

/* Optional: pre-seed a lane's initial throughput weight (e.g. from startup probe) */
static inline void ood_mchan_seed_rate(ood_mchan_stream_t *s, uint32_t lane_id, double items_per_ms) {
    if (!s || lane_id >= s->num_lanes || items_per_ms <= 0.0) return;
    uint64_t fp = (uint64_t)(items_per_ms * 1024.0);
    if (fp == 0u) fp = 1u;
    atomic_store_explicit(&s->lanes[lane_id].rate_fp, fp, memory_order_relaxed);
}

static inline void ood_mchan_record_progress(
    ood_mchan_stream_t *s,
    uint32_t            lane_id,
    size_t              items_done,
    double              elapsed_ms
) {
    if (!s || lane_id >= s->num_lanes || items_done == 0u) return;
    atomic_fetch_add_explicit(&s->lanes[lane_id].items_done, items_done, memory_order_relaxed);
    atomic_fetch_add_explicit(&s->lanes[lane_id].chunks, 1u, memory_order_relaxed);
    if (elapsed_ms < 1e-4) elapsed_ms = 1e-4;
    uint64_t sample = (uint64_t)(((double)items_done * 1024.0) / elapsed_ms);
    if (sample == 0u) sample = 1u;
    uint64_t prev = atomic_load_explicit(&s->lanes[lane_id].rate_fp, memory_order_relaxed);
    uint64_t next = (prev == 0u) ? sample : ((prev * 3ull + sample) >> 2);
    atomic_store_explicit(&s->lanes[lane_id].rate_fp, next, memory_order_relaxed);
}

/* Lock-free N-lane EMA + Guided Tail-Decay adaptive claim */
static inline bool ood_mchan_claim_adaptive(
    ood_mchan_stream_t *s,
    uint32_t            lane_id,
    size_t              min_chunk,
    size_t              max_chunk,
    size_t             *out_begin,
    size_t             *out_end
) {
    if (!s || lane_id >= s->num_lanes) return false;
    if (min_chunk == 0u) min_chunk = 1u;
    if (max_chunk < min_chunk) max_chunk = min_chunk;

    size_t cur = atomic_load_explicit(&s->cursor, memory_order_relaxed);
    while (cur < s->total_items) {
        size_t rem = s->total_items - cur;
        uint64_t r_me = atomic_load_explicit(&s->lanes[lane_id].rate_fp, memory_order_relaxed);
        uint64_t r_sum = 0u;
        uint32_t measured = 0u;
        for (uint32_t i = 0; i < s->num_lanes; i++) {
            uint64_t ri = atomic_load_explicit(&s->lanes[i].rate_fp, memory_order_relaxed);
            if (ri > 0u) { r_sum += ri; measured++; }
        }
        size_t want = max_chunk;
        if (r_me > 0u && r_sum > 0u && measured >= 2u) {
            double share = (double)r_me / (double)r_sum;
            size_t guided = (size_t)((double)rem * share * 0.5);
            if (guided < want) want = guided;
        } else {
            size_t div = (s->num_lanes > 1u) ? ((size_t)s->num_lanes * 2u) : 2u;
            size_t guided = rem / div;
            if (guided < want) want = guided;
        }
        if (want < min_chunk) want = min_chunk;
        if (want > rem)       want = rem;

        size_t next = cur + want;
        if (atomic_compare_exchange_weak_explicit(
                &s->cursor, &cur, next,
                memory_order_relaxed, memory_order_relaxed)) {
            *out_begin = cur;
            *out_end   = next;
            return true;
        }
    }
    return false;
}

typedef void (*ood_mchan_lane_fn)(uint32_t lane_id, size_t begin, size_t end, void *user_ctx);

typedef struct {
    ood_mchan_lane_fn fn;
    void             *user_ctx;
    size_t            min_chunk;      /* 0 = auto (1) */
    size_t            max_chunk;      /* 0 = auto */
    double            initial_rate;   /* Optional pre-seeded items/ms (0 = unseeded) */
} ood_mchan_lane_t;

typedef struct {
    uint32_t num_lanes;
    size_t   lane_items_done[OOD_MCHAN_MAX_LANES];
    uint64_t lane_chunks[OOD_MCHAN_MAX_LANES];
    double   lane_wall_ms[OOD_MCHAN_MAX_LANES];
    double   wall_ms;
    double   tail_imbalance_pct; /* (max_lane_ms - min_lane_ms) / wall_ms * 100 */
} ood_mchan_stats_t;

/* Execute `num_lanes` heterogeneous channels concurrently on the unified Big-CPU EU pool
 * (zero ad-hoc pthread_create) over one lock-free EMA + Guided Tail-Decay stream. */
ood_status_t ood_mchan_run(
    ood_cpu_pool_t          *pool,
    size_t                   total_items,
    const ood_mchan_lane_t  *lanes,
    uint32_t                 num_lanes,
    ood_mchan_stats_t       *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* LIBOOD_OOD_HETERO_H */
