/*
 * libood v0.7 - Software-Defined Elastic Super-SIMD Implementation
 */
#define _POSIX_C_SOURCE 200809L
#include "ood.h"

#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

typedef struct {
    size_t                   total_items;
    uint32_t                 lane_width;
    uint32_t                 fetch_batch;
    const ood_ssimd_ops_t   *ops;
    void                    *user_ctx;

    _Alignas(OOD_CACHELINE_SIZE) _Atomic size_t   global_cursor;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t stat_steps_exec;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t stat_lane_slots;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t stat_refills;
} ssimd_run_ctx_t;

static inline bool fetch_next_item(
    ssimd_run_ctx_t *rc,
    size_t          *local_cur,
    size_t          *local_end,
    size_t          *out_item
) {
    if (*local_cur < *local_end) {
        *out_item = (*local_cur)++;
        return true;
    }
    size_t base = atomic_fetch_add_explicit(&rc->global_cursor, (size_t)rc->fetch_batch, memory_order_relaxed);
    if (base >= rc->total_items) return false;
    size_t end = base + (size_t)rc->fetch_batch;
    if (end > rc->total_items) end = rc->total_items;
    *local_cur = base + 1;
    *local_end = end;
    *out_item = base;
    return true;
}

static void ssimd_worker_range(uint32_t wid, size_t begin, size_t end, void *ctx) {
    (void)begin;
    (void)end;
    ssimd_run_ctx_t *rc = (ssimd_run_ctx_t *)ctx;
    const ood_ssimd_ops_t *ops = rc->ops;
    uint32_t W = rc->lane_width;

    void *state = ops->alloc_state(wid, W, rc->user_ctx);
    if (!state) return;

    size_t  *lane_item = (size_t *)malloc(sizeof(size_t) * W);
    uint8_t *alive     = (uint8_t *)aligned_alloc(OOD_CACHELINE_SIZE, ((W + 63u) & ~63u));
    if (!lane_item || !alive) {
        free(lane_item);
        free(alive);
        ops->free_state(state, rc->user_ctx);
        return;
    }

    size_t local_cur = 0, local_end = 0;
    uint32_t active = 0;
    uint64_t loc_steps = 0, loc_slots = 0, loc_refills = 0;

    /* Initial fill of all W lanes */
    for (uint32_t i = 0; i < W; i++) {
        size_t item;
        if (fetch_next_item(rc, &local_cur, &local_end, &item)) {
            lane_item[active] = item;
            ops->load_lane(state, active, item, rc->user_ctx);
            active++;
            loc_refills++;
        } else {
            break;
        }
    }

    /* Elastic Super-SIMD main loop:
       100% of [0, active) lanes execute SIMD step without dead masked lanes! */
    while (active > 0) {
        ops->step_lanes(state, active, alive, rc->user_ctx);
        loc_steps += active;
        loc_slots += W;

        /* In-place refill or swap-remove compaction for terminated lanes */
        uint32_t i = 0;
        while (i < active) {
            if (alive[i]) {
                i++;
                continue;
            }
            /* Lane i finished: write back deterministically */
            ops->store_lane(state, i, lane_item[i], rc->user_ctx);

            /* Immediately refill lane i from global stream (0 compaction cost!) */
            size_t next_item;
            if (fetch_next_item(rc, &local_cur, &local_end, &next_item)) {
                lane_item[i] = next_item;
                ops->load_lane(state, i, next_item, rc->user_ctx);
                loc_refills++;
                i++;
            } else {
                /* Stream exhausted: tail drain via O(1) swap-with-last compaction */
                uint32_t last = active - 1;
                if (i != last) {
                    ops->move_lane(state, i, last, rc->user_ctx);
                    lane_item[i] = lane_item[last];
                    alive[i] = alive[last];
                }
                active--;
            }
        }
    }

    atomic_fetch_add_explicit(&rc->stat_steps_exec, loc_steps, memory_order_relaxed);
    atomic_fetch_add_explicit(&rc->stat_lane_slots, loc_slots, memory_order_relaxed);
    atomic_fetch_add_explicit(&rc->stat_refills, loc_refills, memory_order_relaxed);

    free(lane_item);
    free(alive);
    ops->free_state(state, rc->user_ctx);
}

ood_status_t ood_ssimd_run(
    ood_cpu_pool_t          *pool,
    size_t                   total_items,
    const ood_ssimd_opts_t  *opts,
    const ood_ssimd_ops_t   *ops,
    void                    *user_ctx,
    ood_ssimd_stats_t       *out_stats
) {
    if (!ops || !ops->alloc_state || !ops->free_state ||
        !ops->load_lane || !ops->step_lanes || !ops->store_lane || !ops->move_lane) {
        return OOD_ERR_INVALID_ARG;
    }
    if (total_items == 0) {
        if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
        return OOD_OK;
    }

    uint32_t W = (opts && opts->lane_width > 0) ? opts->lane_width : 64;
    uint32_t batch = (opts && opts->fetch_batch > 0) ? opts->fetch_batch : (W * 4);
    if (batch < 16) batch = 16;

    ssimd_run_ctx_t rc;
    rc.total_items = total_items;
    rc.lane_width  = W;
    rc.fetch_batch = batch;
    rc.ops         = ops;
    rc.user_ctx    = user_ctx;
    atomic_init(&rc.global_cursor, 0);
    atomic_init(&rc.stat_steps_exec, 0);
    atomic_init(&rc.stat_lane_slots, 0);
    atomic_init(&rc.stat_refills, 0);

    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;
    ood_status_t st = OOD_OK;

    /* v0.7 Tiny Zero-Pool Direct Fast Path */
    if (!pool || nt <= 1u || total_items <= (size_t)W) {
        ssimd_worker_range(0u, 0u, 1u, &rc);
    } else {
        /* Dispatch exactly 1 persistent Super-SIMD worker per CPU thread */
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STATIC, .grain_size = 1, .expected_skew = 0 };
        st = ood_cpu_parallel_for(pool, (size_t)nt, &dopts, ssimd_worker_range, &rc);
    }

    if (out_stats) {
        uint64_t exec  = atomic_load_explicit(&rc.stat_steps_exec, memory_order_relaxed);
        uint64_t slots = atomic_load_explicit(&rc.stat_lane_slots, memory_order_relaxed);
        out_stats->total_items          = total_items;
        out_stats->total_steps_executed = exec;
        out_stats->total_lane_slots     = slots;
        out_stats->total_refills        = atomic_load_explicit(&rc.stat_refills, memory_order_relaxed);
        out_stats->effective_utilization = (slots > 0) ? ((double)exec / (double)slots) : 0.0;
    }
    return st;
}
