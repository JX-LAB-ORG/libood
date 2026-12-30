/*
 * libood v0.5 - Wavefront Multi-Branch Bucketing Super-SIMD (Multi-Branch Wavefront Bucketing Super-SIMD)
 *
 * v0.5 Upgrade:
 *   - Eliminates global atomic cursor contention by dispatching item ranges via
 *     `ood_cpu_parallel_for(..., OOD_POLICY_STEAL)` (Chase-Lev lock-free deques).
 *   - Per-worker cacheline-aligned micro-buckets stay hot in L1 across chunks
 *     with ZERO atomic instructions in the classify/push/flush hot path!
 */
#ifndef LIBOOD_OOD_BUCKET_H
#define LIBOOD_OOD_BUCKET_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t total_items;
    uint64_t full_flushes;       /* Number of full-width W SIMD bucket flushes */
    uint64_t tail_flushes;       /* Number of partial tail flushes at end of stream */
    uint64_t total_exec_lanes;   /* Total lanes processed across all flushes */
    uint64_t total_slot_lanes;   /* Total W-wide slots allocated (full + tail) */
    double   simd_fill_ratio;    /* total_exec_lanes / total_slot_lanes */
} ood_bucket_stats_t;

/*
 * Zero-Overhead Inlined Wavefront Bucketing Runner Generator (v0.5 Chase-Lev Zero-Contention):
 *   - NAME:         Generated runner function name
 *   - BUCKET_T:     User SoA struct holding `W` lanes of homogeneous data
 *   - K:            Compile-time number of branch buckets (e.g. 4 materials / 8 entity types)
 *   - W:            Compile-time bucket width (e.g. 32 for 16KB/HT L1d, 64 for 48KB+ L1d)
 *   - FETCH_BATCH:  Chase-Lev chunk grain size (e.g. 1024 or 2048)
 *   - CLASSIFY_FN:  uint32_t CLASSIFY_FN(size_t item_id, void *user_ctx) -> returns bucket id in [0, K)
 *   - PUSH_FN:      void PUSH_FN(BUCKET_T *b, uint32_t slot, size_t item_id, void *user_ctx)
 *   - FLUSH_FN:     void FLUSH_FN(uint32_t wid, uint32_t bucket_id, BUCKET_T *b, uint32_t count, void *user_ctx)
 */
#define OOD_BUCKET_DEFINE_RUNNER(NAME, BUCKET_T, K, W, FETCH_BATCH, CLASSIFY_FN, PUSH_FN, FLUSH_FN) \
typedef struct { \
    _Alignas(64) BUCKET_T buckets[K]; \
    _Alignas(64) uint32_t counts[K]; \
    uint64_t loc_full; \
    uint64_t loc_tail; \
    uint64_t loc_exec; \
    uint64_t loc_slot; \
} NAME##_bwstate_t; \
typedef struct { \
    void             *user_ctx; \
    NAME##_bwstate_t *wstates; \
} NAME##_bctx_t; \
static void NAME##_bchunk_worker(uint32_t wid, size_t begin, size_t end, void *vctx) { \
    NAME##_bctx_t *rc = (NAME##_bctx_t *)vctx; \
    NAME##_bwstate_t *ws = &rc->wstates[wid]; \
    for (size_t id = begin; id < end; id++) { \
        uint32_t bk = CLASSIFY_FN(id, rc->user_ctx); \
        uint32_t slot = ws->counts[bk]; \
        PUSH_FN(&ws->buckets[bk], slot, id, rc->user_ctx); \
        slot++; \
        if (slot == (W)) { \
            FLUSH_FN(wid, bk, &ws->buckets[bk], (W), rc->user_ctx); \
            ws->counts[bk] = 0; \
            ws->loc_full++; ws->loc_exec += (W); ws->loc_slot += (W); \
        } else { \
            ws->counts[bk] = slot; \
        } \
    } \
} \
static void NAME##_bflush_worker(uint32_t wid, size_t begin, size_t end, void *vctx) { \
    NAME##_bctx_t *rc = (NAME##_bctx_t *)vctx; \
    for (size_t t = begin; t < end; t++) { \
    NAME##_bwstate_t *ws = &rc->wstates[t]; \
    for (uint32_t k = 0; k < (K); k++) { \
        if (ws->counts[k] > 0) { \
            FLUSH_FN(wid, k, &ws->buckets[k], ws->counts[k], rc->user_ctx); \
            ws->loc_tail++; ws->loc_exec += ws->counts[k]; ws->loc_slot += (W); \
            ws->counts[k] = 0; \
        } \
    } \
    } \
} \
static ood_status_t NAME(ood_cpu_pool_t *pool, size_t total_items, void *user_ctx, ood_bucket_stats_t *out_stats) { \
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats)); \
    uint32_t nt = ood_cpu_num_threads(pool); \
    size_t alloc_sz = ((sizeof(NAME##_bwstate_t) * (size_t)nt + 63u) & ~(size_t)63u); \
    NAME##_bwstate_t *wstates = (NAME##_bwstate_t *)aligned_alloc(64, alloc_sz); \
    if (!wstates) return OOD_ERR_NOMEM; \
    memset(wstates, 0, alloc_sz); \
    NAME##_bctx_t rc = { .user_ctx = user_ctx, .wstates = wstates }; \
    ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = (size_t)(FETCH_BATCH), .expected_skew = 1 }; \
    ood_status_t st = ood_cpu_parallel_for(pool, total_items, &dopts, NAME##_bchunk_worker, &rc); \
    ood_dispatch_opts_t fopts = { .policy = OOD_POLICY_STATIC, .grain_size = 1, .expected_skew = 0 }; \
    if (st == OOD_OK) st = ood_cpu_parallel_for(pool, (size_t)nt, &fopts, NAME##_bflush_worker, &rc); \
    if (out_stats) { \
        uint64_t fu = 0, ta = 0, ex = 0, sl = 0; \
        for (uint32_t t = 0; t < nt; t++) { \
            fu += wstates[t].loc_full; ta += wstates[t].loc_tail; \
            ex += wstates[t].loc_exec; sl += wstates[t].loc_slot; \
        } \
        out_stats->total_items      = total_items; \
        out_stats->full_flushes     = fu; \
        out_stats->tail_flushes     = ta; \
        out_stats->total_exec_lanes = ex; \
        out_stats->total_slot_lanes = sl; \
        out_stats->simd_fill_ratio  = (sl > 0) ? ((double)ex / (double)sl) : 0.0; \
    } \
    free(wstates); \
    return st; \
}

#ifdef __cplusplus
}
#endif

#endif /* LIBOOD_OOD_BUCKET_H */
