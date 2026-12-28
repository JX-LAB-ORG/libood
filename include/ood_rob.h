/*
 * libood v0.7.4 - ood_rob.h: Wide-Retire UDP-Style Macro-ROB + Adaptive Conflict Throttle
 *
 * "One Big CPU": Preserves 100% strict single-core sequential & lock semantics while executing
 *  across up to 256 cores as clustered execution units.
 *
 *   Step 0 (Zero-Regression Adaptive Probe — 64 head ops):
 *     - Core 0 executes [0, 64) directly in-place and measures ns/op.
 *     - Sub-threshold micro-ops (< OOD_ROB_MIN_NS_PER_OP) stay on direct in-place path (~1.00x floor).
 *
 *   For each sliding UDP micro-epoch [e0, e1):
 *     Phase 1 (Zero-Lock, Zero-Atomic, Zero-Copy Parallel Speculation):
 *       - Architectural objects[] is strictly READ-ONLY during Phase 1.
 *       - O(1) epoch reset via monotonic 32-bit `rob->gen++`.
 *       - Each worker emits compact causal packets + 1024-bit Read/Write Bloom Filters (128B)
 *         tracking external reads and writes.
 *
 *     Phase 2 (Wide Parallel Retire + Prefetched Post-Hoc Causal Reassembly):
 *       - Wide Retire Fast-Path: Any contiguous worker prefix [0, wide_end) whose 1024-bit
 *         Read/Write Bloom Filters prove zero cross-worker RAW and WAW overlap retires its
 *         shadow writes IN PARALLEL across `wide_end` cores (zero locks, 100% [BIT-EXACT]).
 *       - Remaining workers [wide_end, nt) reassemble in strict causal order with K=8 prefetch
 *         and Bloom-filtered read-check bypass; true RAW conflicts replay non-speculatively.
 *       - Adaptive Conflict Throttle: If an epoch hits >75% squash (pure RAW chain), the
 *         remaining stream seamlessly serializes in-place (~1.00x zero-regression floor).
 */
#ifndef LIBOOD_OOD_ROB_H
#define LIBOOD_OOD_ROB_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ood_cpu.h"
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef OOD_ROB_MAX_WORKERS
#define OOD_ROB_MAX_WORKERS 256u
#endif
#ifndef OOD_ROB_MAX_READS
#define OOD_ROB_MAX_READS 8u
#endif
#ifndef OOD_ROB_MAX_WRITES
#define OOD_ROB_MAX_WRITES 4u
#endif
#ifndef OOD_ROB_MAX_OBJ_BYTES
#define OOD_ROB_MAX_OBJ_BYTES 64u
#endif
#ifndef OOD_ROB_SLICE_OPS
#define OOD_ROB_SLICE_OPS 256u
#endif
#ifndef OOD_ROB_PROBE_OPS
#define OOD_ROB_PROBE_OPS 64u
#endif
#ifndef OOD_ROB_MIN_NS_PER_OP
#define OOD_ROB_MIN_NS_PER_OP 110u
#endif

#define OOD_ROB_BLOOM_WORDS 16u /* 1024-bit bloom filter (2 cachelines) */

typedef struct {
    uint32_t obj_id;
    uint64_t seen_ver;
} ood_rob_read_t;

typedef struct {
    uint32_t obj_id;
    uint8_t  data[OOD_ROB_MAX_OBJ_BYTES];
} ood_rob_write_t;

typedef struct {
    uint64_t        seq;
    uint32_t        local_idx;
    uint16_t        n_reads;
    uint16_t        n_writes;
    uint8_t         overflow;
    ood_rob_read_t  reads[OOD_ROB_MAX_READS];
    ood_rob_write_t writes[OOD_ROB_MAX_WRITES];
} ood_rob_pkt_t;

typedef struct {
    uint64_t total_ops;
    uint64_t committed_spec;
    uint64_t squashes;
    double   squash_rate;
    uint8_t  bypassed_to_direct;
} ood_rob_stats_t;

typedef struct {
    uint8_t       *local_state;   /* Thread-private forwarding values [num_objects * obj_stride] */
    uint64_t      *local_ver;     /* Thread-private producer version per object */
    uint32_t      *local_gen;     /* Generation tag for O(1) per-epoch reset */
    ood_rob_pkt_t *pkts;          /* Contiguous private packet log */
    size_t         pkt_cap;
    size_t         pkt_count;
    uint8_t        any_overflow;
    _Alignas(64) uint64_t r_bloom[OOD_ROB_BLOOM_WORDS]; /* External reads in this epoch */
    _Alignas(64) uint64_t w_bloom[OOD_ROB_BLOOM_WORDS]; /* All writes in this epoch */
} ood_rob_worker_buf_t;

typedef struct {
    void                 *objects;      /* Architectural object array (read-only in Phase 1) */
    size_t                obj_stride;   /* Bytes per object (<= OOD_ROB_MAX_OBJ_BYTES) */
    uint32_t              num_objects;
    uint32_t              gen;          /* Monotonic 32-bit epoch generation (O(1) reset) */

    uint64_t             *causal_ver;   /* Live causal producer version per object */
    ood_rob_worker_buf_t *wbufs;
    uint32_t              wbuf_cap;
} ood_rob_t;

typedef struct {
    ood_rob_t            *rob;
    ood_rob_worker_buf_t *wbuf;         /* NULL during direct fast-path or Phase-2 replay */
    ood_rob_pkt_t        *pkt;          /* Current packet being emitted (NULL when direct) */
    uint64_t              epoch_base;   /* ((uint64_t)gen) << 32 */
    uint64_t              prod_ver;     /* 0 in direct fast-path; non-zero in Phase-2 replay/spec */
    uint32_t              gen;
    /* Tomasulo retire-gate context (populated only during ood_rob_execute_tomasulo[_addr]) */
    void                 *tom_ctx;
    uint64_t              tom_seq;
    uint64_t             *tom_stk;
    uint32_t             *tom_top;
    uint32_t              tom_wid;
    uint32_t              tom_depth;
} ood_rob_ctx_t;

typedef void (*ood_rob_op_fn)(uint64_t seq, ood_rob_ctx_t *ctx, void *user_arg);

static inline uint64_t ood_rob_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline void ood_rob_bloom_set(uint64_t bloom[OOD_ROB_BLOOM_WORDS], uint32_t id) {
    uint32_t h = (id * 2654435761u) >> 22; /* 10-bit index [0..1023] */
    bloom[h >> 6] |= (1ULL << (h & 63u));
}

static inline bool ood_rob_bloom_disjoint(const uint64_t a[OOD_ROB_BLOOM_WORDS],
                                          const uint64_t b[OOD_ROB_BLOOM_WORDS]) {
    uint64_t acc = 0;
    for (uint32_t i = 0; i < OOD_ROB_BLOOM_WORDS; i++) {
        acc |= (a[i] & b[i]);
    }
    return acc == 0;
}

static inline void ood_rob_bloom_or(uint64_t dst[OOD_ROB_BLOOM_WORDS],
                                    const uint64_t src[OOD_ROB_BLOOM_WORDS]) {
    for (uint32_t i = 0; i < OOD_ROB_BLOOM_WORDS; i++) {
        dst[i] |= src[i];
    }
}

static inline int ood_rob_init(ood_rob_t *rob, void *objects, size_t obj_stride, uint32_t num_objects) {
    if (!rob || !objects || obj_stride == 0 || obj_stride > OOD_ROB_MAX_OBJ_BYTES || num_objects == 0) {
        return -1;
    }
    memset(rob, 0, sizeof(*rob));
    rob->objects     = objects;
    rob->obj_stride  = obj_stride;
    rob->num_objects = num_objects;
    rob->gen         = 0;
    rob->causal_ver  = (uint64_t *)calloc(num_objects, sizeof(uint64_t));
    if (!rob->causal_ver) return -1;
    return 0;
}

static inline void ood_rob_destroy(ood_rob_t *rob) {
    if (!rob) return;
    free(rob->causal_ver);
    for (uint32_t w = 0; w < rob->wbuf_cap; w++) {
        free(rob->wbufs[w].local_state);
        free(rob->wbufs[w].local_ver);
        free(rob->wbufs[w].local_gen);
        free(rob->wbufs[w].pkts);
    }
    free(rob->wbufs);
    memset(rob, 0, sizeof(*rob));
}

static inline int ood_rob_ensure_worker_buf(ood_rob_t *rob, uint32_t wid, size_t need_pkts) {
    if (wid >= rob->wbuf_cap) {
        uint32_t new_cap = rob->wbuf_cap ? rob->wbuf_cap : 16u;
        while (new_cap <= wid) new_cap <<= 1;
        if (new_cap > OOD_ROB_MAX_WORKERS) new_cap = OOD_ROB_MAX_WORKERS;
        size_t nw_bytes = ((size_t)new_cap * sizeof(ood_rob_worker_buf_t) + 63u) & ~(size_t)63u;
        ood_rob_worker_buf_t *nw = (ood_rob_worker_buf_t *)aligned_alloc(64, nw_bytes);
        if (nw) memset(nw, 0, nw_bytes);
        if (!nw) return -1;
        if (rob->wbufs) {
            memcpy(nw, rob->wbufs, (size_t)rob->wbuf_cap * sizeof(ood_rob_worker_buf_t));
            free(rob->wbufs);
        }
        rob->wbufs = nw;
        rob->wbuf_cap = new_cap;
    }
    ood_rob_worker_buf_t *wb = &rob->wbufs[wid];
    if (!wb->local_state) {
        wb->local_state = (uint8_t *)malloc((size_t)rob->num_objects * rob->obj_stride);
        wb->local_ver   = (uint64_t *)calloc(rob->num_objects, sizeof(uint64_t));
        wb->local_gen   = (uint32_t *)calloc(rob->num_objects, sizeof(uint32_t));
        if (!wb->local_state || !wb->local_ver || !wb->local_gen) return -1;
    }
    if (wb->pkt_cap < need_pkts) {
        size_t new_cap = wb->pkt_cap ? wb->pkt_cap : 512u;
        while (new_cap < need_pkts) new_cap <<= 1;
        ood_rob_pkt_t *np = (ood_rob_pkt_t *)realloc(wb->pkts, new_cap * sizeof(ood_rob_pkt_t));
        if (!np) return -1;
        wb->pkts    = np;
        wb->pkt_cap = new_cap;
    }
    return 0;
}

static inline uint64_t ood_rob_cver_get(const uint64_t *cver, uint32_t id, uint64_t epoch_base) {
    uint64_t v = cver[id];
    return ((v & 0xFFFFFFFF00000000ULL) == epoch_base) ? v : epoch_base;
}

/* ZERO-LOCK, ZERO-ATOMIC, ZERO-COPY read */
static inline void ood_rob_read(ood_rob_ctx_t *ctx, uint32_t obj_id, void *out_dst) {
    ood_rob_t *rob = ctx->rob;
    size_t sz = rob->obj_stride;

    if (!ctx->wbuf) {
        memcpy(out_dst, (const uint8_t *)rob->objects + (size_t)obj_id * sz, sz);
        return;
    }

    ood_rob_worker_buf_t *wb = ctx->wbuf;
    uint64_t seen_ver;
    if (wb->local_gen[obj_id] == ctx->gen) {
        memcpy(out_dst, wb->local_state + (size_t)obj_id * sz, sz);
        seen_ver = wb->local_ver[obj_id];
    } else {
        memcpy(out_dst, (const uint8_t *)rob->objects + (size_t)obj_id * sz, sz);
        seen_ver = ctx->epoch_base;
        ood_rob_bloom_set(wb->r_bloom, obj_id);
    }

    ood_rob_pkt_t *p = ctx->pkt;
    for (uint16_t i = 0; i < p->n_reads; i++) {
        if (p->reads[i].obj_id == obj_id) return;
    }
    if (p->n_reads < OOD_ROB_MAX_READS) {
        p->reads[p->n_reads].obj_id   = obj_id;
        p->reads[p->n_reads].seen_ver = seen_ver;
        p->n_reads++;
    } else {
        p->overflow = 1;
        wb->any_overflow = 1;
    }
}

/* ZERO-LOCK, ZERO-ATOMIC write into private forwarding buffer + packet log */
static inline void ood_rob_write(ood_rob_ctx_t *ctx, uint32_t obj_id, const void *src) {
    ood_rob_t *rob = ctx->rob;
    size_t sz = rob->obj_stride;

    if (!ctx->wbuf) {
        memcpy((uint8_t *)rob->objects + (size_t)obj_id * sz, src, sz);
        if (ctx->prod_ver) rob->causal_ver[obj_id] = ctx->prod_ver;
        return;
    }

    ood_rob_worker_buf_t *wb = ctx->wbuf;
    memcpy(wb->local_state + (size_t)obj_id * sz, src, sz);
    wb->local_gen[obj_id] = ctx->gen;
    wb->local_ver[obj_id] = ctx->prod_ver;
    ood_rob_bloom_set(wb->w_bloom, obj_id);

    ood_rob_pkt_t *p = ctx->pkt;
    for (uint16_t i = 0; i < p->n_writes; i++) {
        if (p->writes[i].obj_id == obj_id) {
            memcpy(p->writes[i].data, src, sz);
            return;
        }
    }
    if (p->n_writes < OOD_ROB_MAX_WRITES) {
        p->writes[p->n_writes].obj_id = obj_id;
        memcpy(p->writes[p->n_writes].data, src, sz);
        p->n_writes++;
    } else {
        p->overflow = 1;
        wb->any_overflow = 1;
    }
}

static inline uint32_t ood_disj_avail_cpus_(void) {
    long hw = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t n = (hw > 0) ? (uint32_t)hw : 1u;
#if defined(__linux__) && defined(CPU_COUNT)
    cpu_set_t cs;
    CPU_ZERO(&cs);
    if (sched_getaffinity(0, sizeof(cs), &cs) == 0) {
        int cnt = CPU_COUNT(&cs);
        if (cnt > 0 && (uint32_t)cnt < n) n = (uint32_t)cnt;
    }
#endif
    return n;
}

typedef struct {
    ood_rob_t     *rob;
    uint64_t       epoch_start;
    uint64_t       epoch_len;
    uint32_t       nt;
    uint32_t       gen;
    uint64_t       epoch_base;
    ood_rob_op_fn  op_fn;
    void          *user_arg;
} ood_rob_udp_ctx_t;

static void ood_rob_udp_phase1_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)begin; (void)end;
    ood_rob_udp_ctx_t *uc = (ood_rob_udp_ctx_t *)vctx;
    if (wid >= uc->nt) return;

    ood_rob_worker_buf_t *wb = &uc->rob->wbufs[wid];
    memset(wb->r_bloom, 0, sizeof(wb->r_bloom));
    memset(wb->w_bloom, 0, sizeof(wb->w_bloom));
    wb->any_overflow = 0;

    uint64_t chunk = (uc->epoch_len + uc->nt - 1u) / uc->nt;
    uint64_t rel0  = (uint64_t)wid * chunk;
    uint64_t rel1  = rel0 + chunk;
    if (rel0 >= uc->epoch_len) {
        wb->pkt_count = 0;
        return;
    }
    if (rel1 > uc->epoch_len) rel1 = uc->epoch_len;
    wb->pkt_count = (size_t)(rel1 - rel0);

    ood_rob_ctx_t ctx = {
        .rob        = uc->rob,
        .wbuf       = wb,
        .pkt        = NULL,
        .epoch_base = uc->epoch_base,
        .prod_ver   = 0,
        .gen        = uc->gen
    };

    for (uint64_t rel = rel0; rel < rel1; rel++) {
        ood_rob_pkt_t *p = &wb->pkts[rel - rel0];
        p->seq       = uc->epoch_start + rel;
        p->local_idx = (uint32_t)rel;
        p->n_reads   = 0;
        p->n_writes  = 0;
        p->overflow  = 0;
        ctx.pkt      = p;
        ctx.prod_ver = uc->epoch_base | (uint64_t)(rel + 1u);
        uc->op_fn(p->seq, &ctx, uc->user_arg);
    }
}

/* =========================================================================
 * libood v0.8.0 - Persistent Big-CPU Wave + Multi-Component Parallel Causal Replay
 *
 *   1. Single Persistent Launch: all epochs execute inside ONE `ood_cpu_launch_persistent`
 *      call coordinated by lock-free cache-line-aligned `ood_wave_sync` (zero per-epoch
 *      threadpool dispatch/wakeup overhead).
 *   2. Non-Contiguous Causal-Free Out-of-Order Parallel Retire (`par_mask`):
 *      any worker causally disjoint from prior writes and prior deferred reads commits
 *      concurrently regardless of program-order position.
 *   3. Multi-Component Parallel Causal Replay (`comp_id`):
 *      conflicting workers (`par_mask[w] == 0`) are clustered by 1024-bit Read|Write
 *      Bloom-filter disjointness into independent causal connected components and
 *      replayed IN PARALLEL across distinct cores (zero head-of-line stalling between
 *      unrelated hot spots / lag machines).
 *   4. Never-Degrade Elastic Big-OoO Window:
 *      shrinks speculative window on >50% conflict bursts and rebounds on <25%, never
 *      falling back to single-core serialization for the remainder of the stream.
 * ========================================================================= */
typedef struct {
    ood_rob_t     *rob;
    uint64_t       total_ops;
    uint64_t       epoch_win;
    uint64_t       min_win;
    uint32_t       nt;
    ood_rob_op_fn  op_fn;
    void          *user_arg;

    /* Dynamic per-epoch state (written by slot 0 between wave syncs) */
    uint64_t       e0;
    uint64_t       elen;
    uint64_t       cur_win;
    uint64_t       epoch_base;
    uint32_t       gen;
    uint32_t       n_comps;
    uint8_t        done;

    uint8_t        par_mask[OOD_ROB_MAX_WORKERS];
    int32_t        comp_id[OOD_ROB_MAX_WORKERS]; /* -1 if par_mask==1, else [0..n_comps-1] */

    /* Per-slot accumulators (cache-line padded to avoid false sharing) */
    struct {
        _Alignas(64) uint64_t spec_ok;
        uint64_t              squashes;
        uint64_t              epoch_squashes;
        _Atomic uint32_t      commit_gen;
    } slot_stats[OOD_ROB_MAX_WORKERS];

    ood_wave_t     wave;
} ood_rob_persist_ctx_t;

static void ood_rob_persistent_worker(uint32_t wid, uint32_t nslots, void *vctx) {
    ood_rob_persist_ctx_t *pc = (ood_rob_persist_ctx_t *)vctx;
    if (wid >= pc->nt) return;
    (void)nslots;

    ood_rob_t *rob = pc->rob;
    const size_t sz = rob->obj_stride;
    uint8_t *objs   = (uint8_t *)rob->objects;
    uint64_t *cver  = rob->causal_ver;
    const uint32_t nt = pc->nt;
    uint32_t sense = 0;

    /* Per-EU replicated epoch state: eliminates Slot-0-only serial stalls & 2 global barriers/epoch */
    uint64_t e0         = pc->e0;
    uint64_t elen       = pc->elen;
    uint64_t cur_win    = pc->cur_win;
    uint32_t gen        = pc->gen;
    uint64_t epoch_base = pc->epoch_base;

    pc->slot_stats[wid].spec_ok  = 0;
    pc->slot_stats[wid].squashes = 0;

    while (e0 < pc->total_ops) {
        /* --- Phase 1: Zero-Lock, Zero-Atomic Parallel Speculation --- */
        ood_rob_udp_ctx_t uc = {
            .rob = rob, .epoch_start = e0, .epoch_len = elen, .nt = nt,
            .gen = gen, .epoch_base = epoch_base, .op_fn = pc->op_fn, .user_arg = pc->user_arg
        };
        ood_rob_udp_phase1_worker(wid, 0, 0, &uc);
        ood_wave_sync(&pc->wave, &sense);

        /* --- Local Replicated Bloom Clustering (zero Slot-0 stall, zero Barrier 2!) --- */
        uint8_t local_par[OOD_ROB_MAX_WORKERS];
        int32_t local_comp[OOD_ROB_MAX_WORKERS];
        uint64_t all_prev_w[OOD_ROB_BLOOM_WORDS];
        uint64_t deferred_r[OOD_ROB_BLOOM_WORDS];
        uint64_t comp_rw[OOD_ROB_MAX_WORKERS][OOD_ROB_BLOOM_WORDS];
        memset(all_prev_w, 0, sizeof(all_prev_w));
        memset(deferred_r, 0, sizeof(deferred_r));
        bool seen_overflow = false;
        bool force_single_comp = false;
        uint32_t comp_count = 0u;

        for (uint32_t w = 0u; w < nt; w++) {
            ood_rob_worker_buf_t *wb = &rob->wbufs[w];
            if (wb->pkt_count == 0) {
                local_par[w]  = 1u;
                local_comp[w] = -1;
                continue;
            }
            if (!seen_overflow && !wb->any_overflow &&
                ood_rob_bloom_disjoint(all_prev_w, wb->r_bloom) &&
                ood_rob_bloom_disjoint(all_prev_w, wb->w_bloom) &&
                ood_rob_bloom_disjoint(deferred_r, wb->w_bloom)) {
                local_par[w]  = 1u;
                local_comp[w] = -1;
            } else {
                local_par[w] = 0u;
                ood_rob_bloom_or(deferred_r, wb->r_bloom);
                if (wb->any_overflow) {
                    seen_overflow = true;
                    force_single_comp = true;
                }
                uint64_t my_rw[OOD_ROB_BLOOM_WORDS];
                for (uint32_t b = 0u; b < OOD_ROB_BLOOM_WORDS; b++) {
                    my_rw[b] = wb->r_bloom[b] | wb->w_bloom[b];
                }
                if (force_single_comp) {
                    if (comp_count == 0u) {
                        memcpy(comp_rw[0], my_rw, sizeof(my_rw));
                        comp_count = 1u;
                    } else {
                        ood_rob_bloom_or(comp_rw[0], my_rw);
                        for (uint32_t u = 0u; u < w; u++) {
                            if (local_comp[u] > 0) local_comp[u] = 0;
                        }
                        for (uint32_t c = 1u; c < comp_count; c++) {
                            ood_rob_bloom_or(comp_rw[0], comp_rw[c]);
                        }
                        comp_count = 1u;
                    }
                    local_comp[w] = 0;
                } else {
                    int32_t target_c = -1;
                    for (uint32_t c = 0u; c < comp_count; c++) {
                        if (!ood_rob_bloom_disjoint(comp_rw[c], my_rw)) {
                            if (target_c < 0) {
                                target_c = (int32_t)c;
                                ood_rob_bloom_or(comp_rw[c], my_rw);
                            } else {
                                ood_rob_bloom_or(comp_rw[target_c], comp_rw[c]);
                                for (uint32_t u = 0u; u < w; u++) {
                                    if (local_comp[u] == (int32_t)c) local_comp[u] = target_c;
                                }
                                memset(comp_rw[c], 0, sizeof(comp_rw[c]));
                            }
                        }
                    }
                    if (target_c < 0) {
                        target_c = (int32_t)comp_count;
                        memcpy(comp_rw[comp_count], my_rw, sizeof(my_rw));
                        comp_count++;
                    }
                    local_comp[w] = target_c;
                }
            }
            ood_rob_bloom_or(all_prev_w, wb->w_bloom);
        }

        int32_t remap[OOD_ROB_MAX_WORKERS];
        for (uint32_t c = 0u; c < comp_count; c++) remap[c] = -1;
        uint32_t dense_comps = 0u;
        for (uint32_t w = 0u; w < nt; w++) {
            int32_t cid = local_comp[w];
            if (cid >= 0) {
                if (remap[cid] < 0) remap[cid] = (int32_t)(dense_comps++);
                local_comp[w] = remap[cid];
            }
        }

        /* --- Phase 2a: All Causal-Free Workers Commit Concurrently in Place --- */
        pc->slot_stats[wid].epoch_squashes = 0;
        if (local_par[wid]) {
            ood_rob_worker_buf_t *wb = &rob->wbufs[wid];
            ood_rob_pkt_t *pkts = wb->pkts;
            size_t cnt = wb->pkt_count;
            for (size_t i = 0; i < cnt; i++) {
                if (i + 8u < cnt && pkts[i + 8u].n_writes > 0) {
                    uint32_t pid = pkts[i + 8u].writes[0].obj_id;
                    __builtin_prefetch(objs + (size_t)pid * sz, 1, 3);
                    __builtin_prefetch(&cver[pid], 1, 3);
                }
                ood_rob_pkt_t *p = &pkts[i];
                uint64_t pver = epoch_base | (uint64_t)(p->local_idx + 1u);
                for (uint16_t wr = 0; wr < p->n_writes; wr++) {
                    uint32_t id = p->writes[wr].obj_id;
                    memcpy(objs + (size_t)id * sz, p->writes[wr].data, sz);
                    cver[id] = pver;
                }
            }
            pc->slot_stats[wid].spec_ok += cnt;
            atomic_store_explicit(&pc->slot_stats[wid].commit_gen, gen, memory_order_release);
        }

        /* --- Phase 2b: Zero-Barrier Causal Component Replay (overlaps with Phase 2a!) --- */
        if (dense_comps > 0u) {
            if (wid < dense_comps) {
                /* Wait ONLY for earlier causal-free workers (w < max_w in my component)
                 * instead of a global barrier across all EUs! */
                uint32_t max_w = 0u;
                for (uint32_t w = 0u; w < nt; w++) {
                    if (local_comp[w] == (int32_t)wid) max_w = w;
                }
                for (uint32_t w = 0u; w < max_w; w++) {
                    if (local_par[w] && rob->wbufs[w].pkt_count > 0u) {
                        uint32_t cspins = 0u;
                        while (atomic_load_explicit(&pc->slot_stats[w].commit_gen, memory_order_acquire) != gen) {
                            if (++cspins > 512u) { sched_yield(); cspins = 0u; }
                            else {
#if defined(__x86_64__) || defined(_M_X64)
                                __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
                                __asm__ __volatile__("yield" ::: "memory");
#endif
                            }
                        }
                    }
                }
                uint64_t local_sq = 0;
                uint64_t local_ok = 0;
                ood_rob_ctx_t replay_ctx = {
                    .rob = rob, .wbuf = NULL, .pkt = NULL,
                    .epoch_base = epoch_base, .prod_ver = 0, .gen = gen
                };
                for (uint32_t w = 0u; w < nt; w++) {
                    if (local_comp[w] != (int32_t)wid) continue;
                    ood_rob_worker_buf_t *wb = &rob->wbufs[w];
                    ood_rob_pkt_t *pkts = wb->pkts;
                    size_t cnt = wb->pkt_count;
                    for (size_t i = 0; i < cnt; i++) {
                        if (i + 8u < cnt && pkts[i + 8u].n_reads > 0) {
                            uint32_t rid = pkts[i + 8u].reads[0].obj_id;
                            __builtin_prefetch(&cver[rid], 0, 3);
                        }
                        ood_rob_pkt_t *p = &pkts[i];
                        bool conflict = (p->overflow != 0);
                        if (!conflict) {
                            for (uint16_t r = 0; r < p->n_reads; r++) {
                                if (ood_rob_cver_get(cver, p->reads[r].obj_id, epoch_base) != p->reads[r].seen_ver) {
                                    conflict = true;
                                    break;
                                }
                            }
                        }
                        if (!conflict) {
                            uint64_t pver = epoch_base | (uint64_t)(p->local_idx + 1u);
                            for (uint16_t wr = 0; wr < p->n_writes; wr++) {
                                uint32_t id = p->writes[wr].obj_id;
                                memcpy(objs + (size_t)id * sz, p->writes[wr].data, sz);
                                cver[id] = pver;
                            }
                            local_ok++;
                        } else {
                            replay_ctx.prod_ver = epoch_base | (1ULL << 31) | (uint64_t)(p->local_idx + 1u);
                            pc->op_fn(p->seq, &replay_ctx, pc->user_arg);
                            local_sq++;
                        }
                    }
                }
                pc->slot_stats[wid].spec_ok        += local_ok;
                pc->slot_stats[wid].squashes       += local_sq;
                pc->slot_stats[wid].epoch_squashes  = local_sq;
            }
        }

        /* Single end-of-epoch sync: all writes & epoch_squashes visible before next epoch */
        ood_wave_sync(&pc->wave, &sense);

        /* --- Local Replicated Epoch Advance (zero Slot-0 stall, zero Barrier 5!) --- */
        uint64_t epoch_sq = 0;
        for (uint32_t c = 0u; c < dense_comps; c++) {
            epoch_sq += pc->slot_stats[c].epoch_squashes;
        }
        if (epoch_sq * 2u > elen) {
            uint64_t nw = cur_win >> 1;
            cur_win = (nw >= pc->min_win) ? nw : pc->min_win;
        } else if (epoch_sq * 4u < elen && cur_win < pc->epoch_win) {
            uint64_t nw = cur_win << 1;
            cur_win = (nw <= pc->epoch_win) ? nw : pc->epoch_win;
        }

        e0 += elen;
        if (e0 < pc->total_ops) {
            uint64_t rem = pc->total_ops - e0;
            elen = (rem > cur_win) ? cur_win : rem;
            gen++;
            if (gen == 0u) {
                /* Once per 2^32 epochs wraparound: zero causal_ver & local_gen cleanly */
                if (wid == 0u) {
                    memset(rob->causal_ver, 0, (size_t)rob->num_objects * sizeof(uint64_t));
                }
                memset(rob->wbufs[wid].local_gen, 0, (size_t)rob->num_objects * sizeof(uint32_t));
                gen = 1u;
                ood_wave_sync(&pc->wave, &sense);
            }
            epoch_base = ((uint64_t)gen) << 32;
        }
    }
    if (wid == 0u) {
        rob->gen = gen;
    }
}

/* Execute sequential stream [0, total_ops) via Persistent Big-CPU Wave Causal Macro-ROB */
static inline void ood_rob_execute(ood_cpu_pool_t *pool, ood_rob_t *rob, uint64_t total_ops,
                                   ood_rob_op_fn op_fn, void *user_arg, ood_rob_stats_t *out_stats) {
    if (total_ops == 0) return;
    uint32_t nt = ood_cpu_num_threads(pool);
    if (nt > OOD_ROB_MAX_WORKERS) nt = OOD_ROB_MAX_WORKERS;

    ood_rob_ctx_t dctx = {
        .rob = rob, .wbuf = NULL, .pkt = NULL,
        .epoch_base = 0, .prod_ver = 0, .gen = 0
    };

    if (nt <= 1 || total_ops <= (uint64_t)OOD_ROB_PROBE_OPS * 2u) {
        for (uint64_t seq = 0; seq < total_ops; seq++) {
            op_fn(seq, &dctx, user_arg);
        }
        if (out_stats) {
            out_stats->total_ops          = total_ops;
            out_stats->committed_spec     = total_ops;
            out_stats->squashes           = 0;
            out_stats->squash_rate        = 0.0;
            out_stats->bypassed_to_direct = 1;
        }
        return;
    }

    /* Zero-Regression Adaptive Probe for sub-threshold micro-ops (< OOD_ROB_MIN_NS_PER_OP) */
    uint64_t t_probe0 = ood_rob_now_ns();
    for (uint64_t seq = 0; seq < OOD_ROB_PROBE_OPS; seq++) {
        op_fn(seq, &dctx, user_arg);
    }
    uint64_t probe_ns = ood_rob_now_ns() - t_probe0;
    if (probe_ns > 0 && probe_ns < (uint64_t)OOD_ROB_PROBE_OPS * (uint64_t)OOD_ROB_MIN_NS_PER_OP) {
        for (uint64_t seq = OOD_ROB_PROBE_OPS; seq < total_ops; seq++) {
            op_fn(seq, &dctx, user_arg);
        }
        if (out_stats) {
            out_stats->total_ops          = total_ops;
            out_stats->committed_spec     = total_ops;
            out_stats->squashes           = 0;
            out_stats->squash_rate        = 0.0;
            out_stats->bypassed_to_direct = 1;
        }
        return;
    }

    uint64_t epoch_win = (uint64_t)nt * (uint64_t)OOD_ROB_SLICE_OPS;
    if (epoch_win > 4096u) epoch_win = 4096u;
    uint64_t min_win = (uint64_t)nt * 64u;
    if (min_win > epoch_win) min_win = epoch_win;
    size_t max_slice = (size_t)((epoch_win + nt - 1u) / nt) + 1u;

    int oom_fallback = 0;
    for (uint32_t w = 0; w < nt; w++) {
        if (ood_rob_ensure_worker_buf(rob, w, max_slice) != 0) {
            oom_fallback = 1;
            break;
        }
    }

    size_t pc_bytes = (sizeof(ood_rob_persist_ctx_t) + 63u) & ~(size_t)63u;
    ood_rob_persist_ctx_t *pc = oom_fallback ? NULL : (ood_rob_persist_ctx_t *)aligned_alloc(64, pc_bytes);
    if (pc) {
        memset(pc, 0, pc_bytes);
    } else {
        /* OOM fallback: complete remaining ops sequentially so callers never lose work */
        for (uint64_t seq = OOD_ROB_PROBE_OPS; seq < total_ops; seq++) {
            op_fn(seq, &dctx, user_arg);
        }
        if (out_stats) {
            out_stats->total_ops          = total_ops;
            out_stats->committed_spec     = total_ops;
            out_stats->squashes           = 0;
            out_stats->squash_rate        = 0.0;
            out_stats->bypassed_to_direct = 1;
        }
        return;
    }

    rob->gen++;
    if (rob->gen == 0) {
        memset(rob->causal_ver, 0, (size_t)rob->num_objects * sizeof(uint64_t));
        for (uint32_t w = 0; w < nt; w++) {
            memset(rob->wbufs[w].local_gen, 0, (size_t)rob->num_objects * sizeof(uint32_t));
        }
        rob->gen = 1;
    }

    pc->rob        = rob;
    pc->total_ops  = total_ops;
    pc->epoch_win  = epoch_win;
    pc->min_win    = min_win;
    pc->nt         = nt;
    pc->op_fn      = op_fn;
    pc->user_arg   = user_arg;
    pc->e0         = OOD_ROB_PROBE_OPS;
    pc->cur_win    = epoch_win;
    uint64_t rem0  = total_ops - pc->e0;
    pc->elen       = (rem0 > epoch_win) ? epoch_win : rem0;
    pc->gen        = rob->gen;
    pc->epoch_base = ((uint64_t)rob->gen) << 32;
    pc->done       = (pc->e0 >= total_ops) ? 1u : 0u;
    for (uint32_t w = 0u; w < nt; w++) {
        atomic_init(&pc->slot_stats[w].commit_gen, 0u);
    }
    ood_wave_init(&pc->wave, nt);

    /* SINGLE Persistent Big-CPU Launch for the entire sequential stream! */
    ood_cpu_launch_persistent(pool, ood_rob_persistent_worker, pc);

    uint64_t spec_ok  = OOD_ROB_PROBE_OPS;
    uint64_t squashes = 0;
    for (uint32_t w = 0; w < nt; w++) {
        spec_ok  += pc->slot_stats[w].spec_ok;
        squashes += pc->slot_stats[w].squashes;
    }
    free(pc);

    if (out_stats) {
        out_stats->total_ops          = total_ops;
        out_stats->committed_spec     = spec_ok;
        out_stats->squashes           = squashes;
        out_stats->squash_rate        = (total_ops > 0) ? (100.0 * (double)squashes / (double)total_ops) : 0.0;
        out_stats->bypassed_to_direct = 0;
    }
}

/* =========================================================================
 * v0.9.0 Static-Proof Zero-Squash Fast Path (for voxc .note.voxc OOD_HINT_DISJOINT)
 * When proof_flags includes OOD_HINT_DISJOINT (bit 0), the compiler's 3D voxel
 * proof guarantees disjoint writes/no data races across [0, total_ops).
 * Bypass Phase 1 speculation buffering, 1024-bit Bloom checks, and Phase 2 replay:
 * execute directly across Big-CPU workers with zero squashes and zero copy overhead.
 * ========================================================================= */
#ifndef OOD_HINT_DISJOINT
#define OOD_HINT_DISJOINT (1ULL << 0)
#endif

typedef struct {
    ood_rob_t     *rob;
    ood_rob_op_fn  op_fn;
    void          *user_arg;
} ood_rob_disjoint_ctx_t;

static void ood_rob_disjoint_range_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    ood_rob_disjoint_ctx_t *dc = (ood_rob_disjoint_ctx_t *)vctx;
    ood_rob_ctx_t direct = {
        .rob = dc->rob, .wbuf = NULL, .pkt = NULL,
        .epoch_base = 0, .prod_ver = 0, .gen = 0
    };
    for (uint64_t seq = begin; seq < end; seq++) {
        dc->op_fn(seq, &direct, dc->user_arg);
    }
}

static inline void ood_rob_execute_with_hints(ood_cpu_pool_t *pool, ood_rob_t *rob, uint64_t total_ops,
                                              ood_rob_op_fn op_fn, void *user_arg,
                                              uint64_t proof_flags, ood_rob_stats_t *out_stats) {
    if (total_ops == 0) return;
    if ((proof_flags & OOD_HINT_DISJOINT) != 0ULL && ood_cpu_num_threads(pool) > 1u) {
        ood_rob_disjoint_ctx_t dc = { .rob = rob, .op_fn = op_fn, .user_arg = user_arg };
        ood_dispatch_opts_t opts = { .policy = OOD_POLICY_STATIC, .grain_size = 64, .expected_skew = 0 };
        ood_cpu_parallel_for(pool, (size_t)total_ops, &opts, ood_rob_disjoint_range_worker, &dc);
        if (out_stats) {
            out_stats->total_ops          = total_ops;
            out_stats->committed_spec     = total_ops;
            out_stats->squashes           = 0;
            out_stats->squash_rate        = 0.0;
            out_stats->bypassed_to_direct = 2; /* 2 = Static-Proof Zero-Squash Parallel Fast Path */
        }
        return;
    }
    ood_rob_execute(pool, rob, total_ops, op_fn, user_arg, out_stats);
}


/* =========================================================================
 * v0.9.4 True CPU-Style Tomasulo Out-of-Order Engine
 *        (Object-ID + Universal 64B Address Scoreboard + O(1) Retire Gate)
 *
 * Mirrors a hardware Out-of-Order CPU's Decode -> Scoreboard/RAT -> Reservation
 * Station -> Ready-Issue -> L1d-Sticky Dependent Wakeup -> In-Order Retire:
 *   - ZERO blind speculation, ZERO squashes, ZERO epoch wave barriers across ALL
 *     conflict rates (0%, 5%, 20%, 50%, 100%).
 *   - Supports BOTH compact obj_id mode (`ood_rob_execute_tomasulo`) AND universal
 *     64B cacheline pointer-address mode (`ood_rob_execute_tomasulo_addr`) with
 *     no object array or object count required.
 *   - `ood_rob_retire_barrier(ctx)`: CPU-style in-order retire gate for syscalls,
 *     I/O, or stateful external calls. O(1) direct claim of retire_head with max
 *     recursion depth 1, zero ready_q scanning, and provable deadlock freedom.
 * ========================================================================= */
#define OOD_TOM_MAX_OBJS        4u
#define OOD_TOM_ROB_SIZE        512u
#define OOD_TOM_ROB_MASK        (OOD_TOM_ROB_SIZE - 1u)
#define OOD_TOM_Q_SIZE          2048u
#define OOD_TOM_Q_MASK          (OOD_TOM_Q_SIZE - 1u)
#define OOD_TOM_BUNDLE_MAX      16u
#define OOD_TOM_WAVE_MAX        8u
#define OOD_TOM_SCALAR_BUNDLE   16u
#define OOD_TOM_ADDR_TABLE_SIZE 16384u
#define OOD_TOM_ADDR_TABLE_MASK (OOD_TOM_ADDR_TABLE_SIZE - 1u)
#define OOD_TOM_LOCK_BIT        (1u << 0)
#define OOD_TOM_CLAIMED_BIT     (1u << 1)
#define OOD_TOM_WAITER_BIT      (1u << 2)
#define OOD_TOM_DONE_BIT        (1u << 31)
#define OOD_TOM_GEN_SHIFT       3u
#define OOD_TOM_GEN_RAW_MASK    0x0FFFFFFFu
#define OOD_TOM_GEN_MASK        (OOD_TOM_GEN_RAW_MASK << OOD_TOM_GEN_SHIFT)

static inline uint32_t ood_tom_seq_gen_base_(uint32_t gen_base, uint64_t seq) {
    return (((uint32_t)(seq >> 9) + gen_base) & OOD_TOM_GEN_RAW_MASK) << OOD_TOM_GEN_SHIFT;
}

typedef struct {
    uint32_t    obj_ids[OOD_TOM_MAX_OBJS];
    const void *addrs[OOD_TOM_MAX_OBJS];
    uint8_t     n_objs;
    uint8_t     n_addrs;
} ood_rob_uop_t;

typedef void (*ood_rob_decode_fn)(uint64_t seq, ood_rob_uop_t *out_uop, void *user_arg);
typedef void (*ood_rob_retire_fn)(uint64_t seq, const void *payload, void *user_arg);
typedef void (*ood_rob_wave_fn)(const uint64_t *seqs, uint32_t count, ood_rob_ctx_t *ctx, void *user_arg);
#define OOD_TOM_RETIRE_PAYLOAD_MAX 48u

/* Map any arbitrary pointer to a 64B cacheline key in [0, OOD_TOM_ADDR_TABLE_SIZE).
 * Hash collisions only add conservative dependencies and never violate correctness. */
static inline uint32_t ood_rob_addr_key(const void *ptr) {
    uintptr_t cl = (uintptr_t)ptr >> 6;
    uint64_t h = (uint64_t)cl * 11400714819323198485ULL;
    return (uint32_t)((h >> 50) & OOD_TOM_ADDR_TABLE_MASK);
}

static inline void ood_rob_uop_add_addr(ood_rob_uop_t *uop, const void *ptr) {
    if (uop->n_objs < OOD_TOM_MAX_OBJS) {
        uop->obj_ids[uop->n_objs++] = ood_rob_addr_key(ptr);
    }
    if (ptr && uop->n_addrs < OOD_TOM_MAX_OBJS) {
        uop->addrs[uop->n_addrs++] = ptr;
    }
}

static inline void ood_rob_uop_add_range(ood_rob_uop_t *uop, const void *ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    uintptr_t a0 = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t a1 = ((uintptr_t)ptr + bytes - 1u) & ~(uintptr_t)63u;
    for (uintptr_t a = a0; a <= a1 && uop->n_objs < OOD_TOM_MAX_OBJS; a += 64u) {
        uop->obj_ids[uop->n_objs++] = ood_rob_addr_key((const void *)a);
        if (uop->n_addrs < OOD_TOM_MAX_OBJS) {
            uop->addrs[uop->n_addrs++] = (const void *)a;
        }
    }
}

typedef struct {
    _Alignas(64) uint64_t      seq;
    _Atomic uint32_t           pending_deps;
    _Atomic uint32_t           lock_done;   /* bit 0 = lock, bit 1 = claimed, bits 2..30 = gen, bit 31 = DONE */
    uint32_t                   num_waiters;
    uint64_t                   waiters[OOD_TOM_MAX_OBJS]; /* full seq of dependent consumers */
} ood_tom_slot_t;

/* Separate cold array for split-phase Retire Token payloads (never touched unless ood_rob_retire_defer is used!) */
typedef struct {
    _Alignas(64) ood_rob_retire_fn fn;
    void                          *uarg;
    uint8_t                        payload[OOD_TOM_RETIRE_PAYLOAD_MAX];
} ood_tom_retire_slot_t;

/* Causal cache-steering & MLP prefetch metadata (kept outside 64B hot ROB slot) */
typedef struct {
    const void *ptrs[2];
    uint8_t     n_ptrs;
    uint8_t     is_hot; /* 1 = causal reuse (prefetch T0 into L1/L2), 0 = cold streaming (NTA) */
} ood_tom_pf_slot_t;

typedef struct {
    uint64_t seqs[OOD_TOM_BUNDLE_MAX];
    uint32_t count;
} ood_tom_bundle_t;

/* Vyukov lock-free bounded MPMC ring carrying 1..4 full-seq ready ops per cell */
typedef struct {
    _Alignas(64) _Atomic size_t seq;
    ood_tom_bundle_t            bundle;
} ood_tom_qcell_t;

typedef struct {
    _Alignas(64) _Atomic size_t enq_pos;
    _Alignas(64) _Atomic size_t deq_pos;
    ood_tom_qcell_t             cells[OOD_TOM_Q_SIZE];
} ood_tom_ready_q_t;

static inline bool ood_tom_q_push_bundle(ood_tom_ready_q_t *q, const ood_tom_bundle_t *b) {
    ood_tom_qcell_t *cell;
    size_t pos = atomic_load_explicit(&q->enq_pos, memory_order_relaxed);
    for (;;) {
        cell = &q->cells[pos & OOD_TOM_Q_MASK];
        size_t seq = atomic_load_explicit(&cell->seq, memory_order_acquire);
        intptr_t diff = (intptr_t)seq - (intptr_t)pos;
        if (diff == 0) {
            if (atomic_compare_exchange_weak_explicit(
                    &q->enq_pos, &pos, pos + 1u,
                    memory_order_relaxed, memory_order_relaxed)) {
                break;
            }
        } else if (diff < 0) {
            return false;
        } else {
            pos = atomic_load_explicit(&q->enq_pos, memory_order_relaxed);
        }
    }
    cell->bundle = *b;
    atomic_store_explicit(&cell->seq, pos + 1u, memory_order_release);
    return true;
}

static inline bool ood_tom_q_push_one(ood_tom_ready_q_t *q, uint64_t op_seq) {
    ood_tom_bundle_t b;
    b.seqs[0] = op_seq;
    b.count = 1u;
    return ood_tom_q_push_bundle(q, &b);
}

static inline bool ood_tom_q_pop_bundle(ood_tom_ready_q_t *q, ood_tom_bundle_t *out_b) {
    ood_tom_qcell_t *cell;
    size_t pos = atomic_load_explicit(&q->deq_pos, memory_order_relaxed);
    for (;;) {
        cell = &q->cells[pos & OOD_TOM_Q_MASK];
        size_t seq = atomic_load_explicit(&cell->seq, memory_order_acquire);
        intptr_t diff = (intptr_t)seq - (intptr_t)(pos + 1u);
        if (diff == 0) {
            if (atomic_compare_exchange_weak_explicit(
                    &q->deq_pos, &pos, pos + 1u,
                    memory_order_relaxed, memory_order_relaxed)) {
                break;
            }
        } else if (diff < 0) {
            return false;
        } else {
            pos = atomic_load_explicit(&q->deq_pos, memory_order_relaxed);
        }
    }
    *out_b = cell->bundle;
    atomic_store_explicit(&cell->seq, pos + OOD_TOM_Q_SIZE, memory_order_release);
    return true;
}

static inline void ood_tom_pause_(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    sched_yield();
#endif
}

typedef struct {
    ood_rob_t         *rob;        /* NULL in universal pointer-address mode */
    uint64_t           total_ops;
    ood_rob_decode_fn  decode_fn;
    ood_rob_op_fn      op_fn;
    ood_rob_wave_fn    wave_fn;
    void              *user_arg;
    _Atomic uint32_t   has_addrs;
    uint64_t          *last_touch; /* [table_size]: lt_epoch + seq + 1 of latest touch (Core 0 private) */
    uint64_t           lt_epoch;   /* Monotonic epoch offset eliminating 128KB calloc/memset per call */
    uint32_t           table_size;
    uint32_t           gen_base;   /* Monotonic generation offset eliminating 32KB ROB memset per call */

    _Alignas(64) _Atomic uint64_t retire_head; /* Published oldest non-retired seq */
    _Alignas(64) _Atomic uint64_t issued_tail; /* Published next_issue for Core 0 retire helper */
    _Alignas(64) _Atomic uint32_t all_done;
    _Alignas(64) _Atomic uint32_t has_retire_barrier;
    _Alignas(64) _Atomic uint32_t has_retire_defer;
    _Alignas(64) _Atomic uint32_t retire_token; /* Unique ROB-head Retire Token (0=free, 1=draining) */
    ood_tom_ready_q_t             ready_q;
    ood_tom_slot_t                slots[OOD_TOM_ROB_SIZE];
    ood_tom_retire_slot_t         retire_slots[OOD_TOM_ROB_SIZE];
    ood_tom_pf_slot_t             pf_slots[OOD_TOM_ROB_SIZE];
} ood_tom_ctx_t;

/* Unique ROB-Head Retire Token drainer:
 * Non-blocking try-acquire: if another core already holds the token, return immediately
 * (ZERO spinning, ZERO sched_yield). The token holder drains all contiguous DONE slots
 * in strict program order, executing any deferred retire_fn (syscalls / stateful calls)
 * in L1-hot single-core order before advancing retire_head. */
static inline bool ood_tom_try_drain_retire(ood_tom_ctx_t *tc) {
    /* Fast lock-free pre-check: avoid touching retire_token if head isn't DONE yet */
    uint64_t h0 = atomic_load_explicit(&tc->retire_head, memory_order_acquire);
    uint64_t lim0 = atomic_load_explicit(&tc->issued_tail, memory_order_acquire);
    if (h0 >= lim0) return false;
    uint32_t hld0 = atomic_load_explicit(&tc->slots[h0 & OOD_TOM_ROB_MASK].lock_done, memory_order_acquire);
    if ((hld0 & OOD_TOM_DONE_BIT) == 0u || (hld0 & OOD_TOM_GEN_MASK) != ood_tom_seq_gen_base_(tc->gen_base, h0)) {
        return false;
    }

    if (atomic_load_explicit(&tc->retire_token, memory_order_relaxed) != 0u) return false;
    uint32_t expected = 0u;
    if (!atomic_compare_exchange_strong_explicit(
            &tc->retire_token, &expected, 1u,
            memory_order_acquire, memory_order_relaxed)) {
        return false;
    }

    bool retired_any = false;
    bool has_defer = (atomic_load_explicit(&tc->has_retire_defer, memory_order_relaxed) != 0u);
    for (;;) {
        uint64_t h = atomic_load_explicit(&tc->retire_head, memory_order_acquire);
        uint64_t limit = atomic_load_explicit(&tc->issued_tail, memory_order_acquire);
        while (h < limit) {
            uint32_t hs = (uint32_t)(h & OOD_TOM_ROB_MASK);
            uint32_t hgen = ood_tom_seq_gen_base_(tc->gen_base, h);
            uint32_t hld = atomic_load_explicit(&tc->slots[hs].lock_done, memory_order_acquire);
            if ((hld & OOD_TOM_DONE_BIT) == 0u || (hld & OOD_TOM_GEN_MASK) != hgen) {
                break;
            }
            if (has_defer) {
                ood_tom_retire_slot_t *rsl = &tc->retire_slots[hs];
                if (rsl->fn != NULL) {
                    ood_rob_retire_fn rfn = rsl->fn;
                    rsl->fn = NULL;
                    rfn(h, rsl->payload, rsl->uarg);
                }
            }
            atomic_store_explicit(&tc->retire_head, h + 1u, memory_order_release);
            h++;
            retired_any = true;
        }

        /* Release token with seq_cst and re-check head slot so no token handoff is ever lost */
        atomic_store_explicit(&tc->retire_token, 0u, memory_order_seq_cst);
        uint64_t h2 = atomic_load_explicit(&tc->retire_head, memory_order_acquire);
        uint64_t lim2 = atomic_load_explicit(&tc->issued_tail, memory_order_acquire);
        if (h2 < lim2) {
            uint32_t hs2 = (uint32_t)(h2 & OOD_TOM_ROB_MASK);
            uint32_t hgen2 = ood_tom_seq_gen_base_(tc->gen_base, h2);
            uint32_t hld2 = atomic_load_explicit(&tc->slots[hs2].lock_done, memory_order_acquire);
            if ((hld2 & OOD_TOM_DONE_BIT) != 0u && (hld2 & OOD_TOM_GEN_MASK) == hgen2) {
                expected = 0u;
                if (atomic_compare_exchange_strong_explicit(
                        &tc->retire_token, &expected, 1u,
                        memory_order_acquire, memory_order_relaxed)) {
                    continue;
                }
            }
        }
        break;
    }
    return retired_any;
}

static inline void ood_tom_exec_and_wake(ood_tom_ctx_t *tc, uint64_t op_seq,
                                         ood_rob_ctx_t *dctx,
                                         uint64_t *local_stk, uint32_t *local_top) {
    uint32_t slot_idx = (uint32_t)(op_seq & OOD_TOM_ROB_MASK);
    uint32_t want_gen = ood_tom_seq_gen_base_(tc->gen_base, op_seq);
    ood_tom_slot_t *sl = &tc->slots[slot_idx];

    /* Generation-tagged atomic claim (race-free even on op 0 if ood_rob_retire_barrier is used) */
    {
        uint32_t cur = atomic_load_explicit(&sl->lock_done, memory_order_acquire);
        for (;;) {
            if ((cur & OOD_TOM_GEN_MASK) != want_gen) return;
            if (cur & (OOD_TOM_CLAIMED_BIT | OOD_TOM_DONE_BIT)) return;
            if (cur & OOD_TOM_LOCK_BIT) {
                ood_tom_pause_();
                cur = atomic_load_explicit(&sl->lock_done, memory_order_acquire);
                continue;
            }
            if (atomic_compare_exchange_weak_explicit(
                    &sl->lock_done, &cur, cur | OOD_TOM_CLAIMED_BIT,
                    memory_order_acq_rel, memory_order_acquire)) {
                break;
            }
        }
    }

    uint64_t prev_seq = dctx->tom_seq;
    dctx->tom_seq = op_seq;
    tc->op_fn(op_seq, dctx, tc->user_arg);
    dctx->tom_seq = prev_seq;

    /* Fast path (no waiters attached): 1-CAS direct DONE transition (zero spinlock, zero waiter scan) */
    uint32_t nw = 0u;
    uint64_t wcopy[OOD_TOM_MAX_OBJS];
    uint32_t fast_exp = want_gen | OOD_TOM_CLAIMED_BIT;
    if (!atomic_compare_exchange_strong_explicit(
            &sl->lock_done, &fast_exp, want_gen | OOD_TOM_DONE_BIT,
            memory_order_release, memory_order_relaxed)) {
        /* Slow path: LOCK_BIT held or WAITER_BIT set -> acquire 1-bit lock, snapshot waiters, mark DONE */
        uint32_t cur = fast_exp;
        for (;;) {
            if (cur & OOD_TOM_LOCK_BIT) {
                ood_tom_pause_();
                cur = atomic_load_explicit(&sl->lock_done, memory_order_relaxed);
                continue;
            }
            if (atomic_compare_exchange_weak_explicit(
                    &sl->lock_done, &cur, cur | OOD_TOM_LOCK_BIT,
                    memory_order_acq_rel, memory_order_relaxed)) {
                break;
            }
        }
        nw = sl->num_waiters;
        for (uint32_t i = 0; i < nw; i++) wcopy[i] = sl->waiters[i];
        atomic_store_explicit(&sl->lock_done, want_gen | OOD_TOM_DONE_BIT, memory_order_release);
    }

    /* Wake dependents: 1st ready dependent stays sticky on THIS core's L1d LIFO stack
     * (in retire-barrier mode, keep FIFO order by only staying local for immediate op_seq+1). */
    bool kept_local = false;
    bool rb_mode = (atomic_load_explicit(&tc->has_retire_barrier, memory_order_relaxed) != 0u);
    for (uint32_t i = 0; i < nw; i++) {
        uint64_t cseq = wcopy[i];
        uint32_t cs = (uint32_t)(cseq & OOD_TOM_ROB_MASK);
        if (atomic_fetch_sub_explicit(&tc->slots[cs].pending_deps, 1u, memory_order_acq_rel) == 1u) {
            if (!kept_local && *local_top < 64u && (!rb_mode || (cseq == op_seq + 1u && *local_top == 0u))) {
                local_stk[(*local_top)++] = cseq;
                kept_local = true;
            } else {
                while (!ood_tom_q_push_one(&tc->ready_q, cseq)) ood_tom_pause_();
            }
        }
    }

    /* Split-phase Retire Token handoff: if we just finished retire_head (or token is free
     * and retire_head is ready), drain any contiguous deferred syscalls without spinning! */
    if (atomic_load_explicit(&tc->has_retire_defer, memory_order_relaxed) != 0u &&
        atomic_load_explicit(&tc->retire_head, memory_order_relaxed) == op_seq) {
        ood_tom_try_drain_retire(tc);
    }
}

/* Non-Blocking Split-Phase Retire Token for syscalls, I/O, or stateful external calls:
 * Call inside op_fn(seq, ctx, arg) after pure compute finishes. Copies up to 48 bytes
 * of computed payload into the ROB slot and returns IMMEDIATELY (zero blocking, zero
 * spinning). The unique Retire Token executes fn(seq, payload, user_arg) strictly in
 * program order [0 .. N-1]. Safe to call even when ctx == NULL (direct/sequential). */
static inline void ood_rob_retire_defer(ood_rob_ctx_t *ctx, uint64_t seq,
                                        ood_rob_retire_fn fn,
                                        const void *payload, size_t payload_bytes,
                                        void *user_arg) {
    if (!fn) return;
    if (!ctx || !ctx->tom_ctx) {
        fn(seq, payload, user_arg);
        return;
    }
    ood_tom_ctx_t *tc = (ood_tom_ctx_t *)ctx->tom_ctx;
    if (atomic_load_explicit(&tc->has_retire_defer, memory_order_relaxed) == 0u) {
        atomic_store_explicit(&tc->has_retire_defer, 1u, memory_order_relaxed);
    }
    uint32_t slot_idx = (uint32_t)(seq & OOD_TOM_ROB_MASK);
    ood_tom_retire_slot_t *rsl = &tc->retire_slots[slot_idx];
    rsl->fn   = fn;
    rsl->uarg = user_arg;
    if (payload && payload_bytes > 0u) {
        size_t n = (payload_bytes <= OOD_TOM_RETIRE_PAYLOAD_MAX) ? payload_bytes : OOD_TOM_RETIRE_PAYLOAD_MAX;
        memcpy(rsl->payload, payload, n);
    }
}


static inline void ood_tom_prefetch_slot_(const ood_tom_ctx_t *tc, uint64_t op_seq) {
    if (atomic_load_explicit(&tc->has_addrs, memory_order_relaxed) == 0u) return;
    const ood_tom_pf_slot_t *pf = &tc->pf_slots[op_seq & OOD_TOM_ROB_MASK];
    if (pf->is_hot) {
        for (uint32_t i = 0; i < pf->n_ptrs; i++) __builtin_prefetch(pf->ptrs[i], 1, 3); /* T0: causal L1/L2 */
    } else {
        for (uint32_t i = 0; i < pf->n_ptrs; i++) __builtin_prefetch(pf->ptrs[i], 1, 0); /* NTA: bypass L2/L3 */
    }
}

/* Execute a dynamically proven conflict-free wave of 1..8 ops in one vectorized call! */
static inline void ood_tom_exec_wave_and_wake(ood_tom_ctx_t *tc, const uint64_t *seqs, uint32_t count,
                                              ood_rob_ctx_t *dctx,
                                              uint64_t *local_stk, uint32_t *local_top) {
    if (count == 0u) return;
    if (atomic_load_explicit(&tc->has_addrs, memory_order_relaxed) != 0u) {
        for (uint32_t k = 0; k < count; k++) ood_tom_prefetch_slot_(tc, seqs[k]);
    }
    tc->wave_fn(seqs, count, dctx, tc->user_arg);

    bool rb_mode = (atomic_load_explicit(&tc->has_retire_barrier, memory_order_relaxed) != 0u);
    bool kept_local = false;
    bool hit_head = false;

    for (uint32_t k = 0; k < count; k++) {
        uint64_t op_seq = seqs[k];
        uint32_t slot_idx = (uint32_t)(op_seq & OOD_TOM_ROB_MASK);
        uint32_t want_gen = ood_tom_seq_gen_base_(tc->gen_base, op_seq);
        ood_tom_slot_t *sl = &tc->slots[slot_idx];

        uint32_t nw = 0u;
        uint64_t wcopy[OOD_TOM_MAX_OBJS];
        uint32_t fast_exp = want_gen;
        if (!atomic_compare_exchange_strong_explicit(
                &sl->lock_done, &fast_exp, want_gen | OOD_TOM_DONE_BIT,
                memory_order_release, memory_order_relaxed)) {
            uint32_t cur = fast_exp;
            for (;;) {
                if (cur & OOD_TOM_LOCK_BIT) {
                    ood_tom_pause_();
                    cur = atomic_load_explicit(&sl->lock_done, memory_order_relaxed);
                    continue;
                }
                if (atomic_compare_exchange_weak_explicit(
                        &sl->lock_done, &cur, cur | OOD_TOM_LOCK_BIT,
                        memory_order_acq_rel, memory_order_relaxed)) {
                    break;
                }
            }
            nw = sl->num_waiters;
            for (uint32_t i = 0; i < nw; i++) wcopy[i] = sl->waiters[i];
            atomic_store_explicit(&sl->lock_done, want_gen | OOD_TOM_DONE_BIT, memory_order_release);
        }

        if (op_seq == atomic_load_explicit(&tc->retire_head, memory_order_relaxed)) hit_head = true;

        for (uint32_t i = 0; i < nw; i++) {
            uint64_t cseq = wcopy[i];
            uint32_t cs = (uint32_t)(cseq & OOD_TOM_ROB_MASK);
            if (atomic_fetch_sub_explicit(&tc->slots[cs].pending_deps, 1u, memory_order_acq_rel) == 1u) {
                if (!kept_local && *local_top < 64u && (!rb_mode || (cseq == op_seq + 1u && *local_top == 0u))) {
                    local_stk[(*local_top)++] = cseq;
                    kept_local = true;
                } else {
                    while (!ood_tom_q_push_one(&tc->ready_q, cseq)) ood_tom_pause_();
                }
            }
        }
    }

    if (hit_head && atomic_load_explicit(&tc->has_retire_defer, memory_order_relaxed) != 0u) {
        ood_tom_try_drain_retire(tc);
    }
}

/* CPU-Style Retire Gate for syscalls, I/O, or stateful external calls:
 * Call inside op_fn(seq, ctx, arg) right before any non-speculative side effect.
 * Guarantees all ops [0 .. seq-1] are 100% retired before returning.
 * Features O(1) direct claim of retire_head + depth-1 lookahead compute overlap
 * (max stack depth = 2, provably deadlock-free even at 100% retire-barrier rate). */
static inline void ood_rob_retire_barrier(ood_rob_ctx_t *ctx) {
    if (!ctx || !ctx->tom_ctx) return;
    ood_tom_ctx_t *tc = (ood_tom_ctx_t *)ctx->tom_ctx;
    uint64_t my_seq = ctx->tom_seq;

    if (atomic_load_explicit(&tc->has_retire_barrier, memory_order_relaxed) == 0u) {
        atomic_store_explicit(&tc->has_retire_barrier, 1u, memory_order_relaxed);
    }
    if (atomic_load_explicit(&tc->retire_head, memory_order_acquire) == my_seq) {
        return;
    }

    uint32_t spins = 0;
    for (;;) {
        ood_tom_try_drain_retire(tc);
        uint64_t h = atomic_load_explicit(&tc->retire_head, memory_order_acquire);
        if (h == my_seq) return;

        /* 1. Direct claim of retire_head or bounded earlier-seq ready slot [h .. min(my_seq, h+8))
         *    Strictly s < my_seq -> provably deadlock-free, unblocks retire_head without stalling! */
        bool helped = false;
        uint64_t scan_end = (ctx->tom_depth == 0u && h + 8u < my_seq) ? (h + 8u) : (h + 1u);
        if (scan_end > my_seq) scan_end = my_seq;
        for (uint64_t s = h; s < scan_end; s++) {
            uint32_t hs = (uint32_t)(s & OOD_TOM_ROB_MASK);
            uint32_t hgen = ood_tom_seq_gen_base_(tc->gen_base, s);
            ood_tom_slot_t *hsl = &tc->slots[hs];
            uint32_t hld = atomic_load_explicit(&hsl->lock_done, memory_order_acquire);
            if ((hld & OOD_TOM_GEN_MASK) == hgen &&
                (hld & (OOD_TOM_CLAIMED_BIT | OOD_TOM_DONE_BIT)) == 0u &&
                atomic_load_explicit(&hsl->pending_deps, memory_order_acquire) == 0u) {
                ood_rob_ctx_t hctx = *ctx;
                if (s > h) hctx.tom_depth = 1u;
                ood_tom_exec_and_wake(tc, s, &hctx, ctx->tom_stk, ctx->tom_top);
                spins = 0;
                helped = true;
                break;
            }
        }
        if (helped) continue;

        if (++spins > 2048u) { sched_yield(); spins = 0; }
        else ood_tom_pause_();
    }
}

static void ood_tom_persistent_worker(uint32_t wid, uint32_t num_slots, void *vctx) {
    ood_tom_ctx_t *tc = (ood_tom_ctx_t *)vctx;
    uint64_t local_stk[64];
    uint32_t local_top = 0;
    ood_rob_ctx_t dctx = {
        .rob = tc->rob, .wbuf = NULL, .pkt = NULL,
        .epoch_base = 0, .prod_ver = 0, .gen = 0,
        .tom_ctx = tc, .tom_seq = 0,
        .tom_stk = local_stk, .tom_top = &local_top, .tom_wid = wid, .tom_depth = 0
    };

    if (wid == 0u) {
        uint64_t next_issue = 0;
        uint64_t head = 0;
        uint32_t idle_spins = 0;

        while (head < tc->total_ops) {
            bool did_work = false;

            /* 1. In-order ROB Retire: zero-atomic fast path in pure compute, or unique Retire Token */
            if (atomic_load_explicit(&tc->has_retire_defer, memory_order_relaxed) == 0u &&
                atomic_load_explicit(&tc->has_retire_barrier, memory_order_relaxed) == 0u) {
                while (head < next_issue) {
                    uint32_t hs = (uint32_t)(head & OOD_TOM_ROB_MASK);
                    uint32_t hld = atomic_load_explicit(&tc->slots[hs].lock_done, memory_order_acquire);
                    if ((hld & OOD_TOM_DONE_BIT) == 0u || (hld & OOD_TOM_GEN_MASK) != ood_tom_seq_gen_base_(tc->gen_base, head)) {
                        break;
                    }
                    head++;
                    did_work = true;
                }
                if (did_work) {
                    atomic_store_explicit(&tc->retire_head, head, memory_order_release);
                }
            } else {
                if (ood_tom_try_drain_retire(tc)) {
                    did_work = true;
                }
                head = atomic_load_explicit(&tc->retire_head, memory_order_acquire);
            }
            if (head >= tc->total_ops) break;

            /* 2. Decode & Issue into ROB (packs up to 4 ready ops per MPMC push, zero stall) */
            ood_tom_bundle_t pending_b;
            pending_b.count = 0;
            uint32_t issued_batch = 0;
            bool rb_mode = (atomic_load_explicit(&tc->has_retire_barrier, memory_order_relaxed) != 0u);
            uint32_t b_limit   = rb_mode ? 1u : (tc->wave_fn ? OOD_TOM_WAVE_MAX : OOD_TOM_SCALAR_BUNDLE);
            uint32_t win_limit = rb_mode ? (num_slots * 4u + 4u) : OOD_TOM_ROB_SIZE;
            if (win_limit > OOD_TOM_ROB_SIZE) win_limit = OOD_TOM_ROB_SIZE;
            uint32_t max_batch = rb_mode ? (num_slots * 2u) : 64u;
            uint32_t local_keep_cap = (rb_mode || num_slots <= 1u) ? 1u : (64u / num_slots);
            if (local_keep_cap > 32u) local_keep_cap = 32u;
            while (next_issue < tc->total_ops &&
                   (next_issue - head) < win_limit &&
                   issued_batch < max_batch) {
                uint32_t cs = (uint32_t)(next_issue & OOD_TOM_ROB_MASK);
                ood_tom_slot_t *cslot = &tc->slots[cs];
                cslot->seq         = next_issue;
                cslot->num_waiters = 0;
                atomic_store_explicit(&cslot->pending_deps, 1u, memory_order_relaxed);
                atomic_store_explicit(&cslot->lock_done, ood_tom_seq_gen_base_(tc->gen_base, next_issue), memory_order_release);

                ood_rob_uop_t uop;
                uop.n_objs  = 0;
                uop.n_addrs = 0;
                tc->decode_fn(next_issue, &uop, tc->user_arg);

                /* Deduplicate producers across this uop's objects / 64B cachelines
                 * AND classify causal reuse (hot -> T0 L1/L2) vs one-shot streaming (cold -> NTA)! */
                uint32_t prod_slots[OOD_TOM_MAX_OBJS];
                uint32_t n_prods = 0;
                bool is_causal_hot = false;
                uint32_t n_objs = (uop.n_objs <= OOD_TOM_MAX_OBJS) ? uop.n_objs : OOD_TOM_MAX_OBJS;
                const uint64_t lte = tc->lt_epoch;
                for (uint32_t k = 0; k < n_objs; k++) {
                    uint32_t oid = uop.obj_ids[k];
                    if (oid >= tc->table_size) continue;
                    uint64_t prev_raw = tc->last_touch[oid];
                    tc->last_touch[oid] = lte + next_issue + 1u;
                    if (prev_raw > lte) {
                        uint64_t prev = prev_raw - lte;
                        if ((next_issue - (prev - 1u)) < 4096u) {
                            is_causal_hot = true;
                        }
                        if (prev > head && prev <= next_issue) {
                            uint32_t ps = (uint32_t)((prev - 1u) & OOD_TOM_ROB_MASK);
                            bool dup = false;
                            for (uint32_t m = 0; m < n_prods; m++) {
                                if (prod_slots[m] == ps) { dup = true; break; }
                            }
                            if (!dup) prod_slots[n_prods++] = ps;
                        }
                    }
                }
                if (uop.n_addrs > 0u) {
                    if (atomic_load_explicit(&tc->has_addrs, memory_order_relaxed) == 0u) atomic_store_explicit(&tc->has_addrs, 1u, memory_order_relaxed);
                    ood_tom_pf_slot_t *pf = &tc->pf_slots[cs];
                    uint32_t np = (uop.n_addrs <= 2u) ? uop.n_addrs : 2u;
                    pf->n_ptrs = (uint8_t)np;
                    pf->is_hot = is_causal_hot ? 1u : 0u;
                    for (uint32_t p = 0; p < np; p++) {
                        pf->ptrs[p] = uop.addrs[p];
                        if (is_causal_hot) __builtin_prefetch(uop.addrs[p], 1, 3); /* T0: causal L1/L2 */
                        else               __builtin_prefetch(uop.addrs[p], 1, 0); /* NTA: bypass L2/L3 */
                    }
                }

                bool ready_now = true;
                if (n_prods == 0u) {
                    atomic_store_explicit(&cslot->pending_deps, 0u, memory_order_release);
                } else {
                    for (uint32_t m = 0; m < n_prods; m++) {
                        ood_tom_slot_t *pslot = &tc->slots[prod_slots[m]];
                        uint32_t cur = atomic_load_explicit(&pslot->lock_done, memory_order_acquire);
                        if (cur & OOD_TOM_DONE_BIT) continue;
                        for (;;) {
                            if (cur & OOD_TOM_DONE_BIT) break;
                            if (cur & OOD_TOM_LOCK_BIT) {
                                ood_tom_pause_();
                                cur = atomic_load_explicit(&pslot->lock_done, memory_order_acquire);
                                continue;
                            }
                            if (atomic_compare_exchange_weak_explicit(
                                    &pslot->lock_done, &cur, cur | OOD_TOM_LOCK_BIT,
                                    memory_order_acq_rel, memory_order_acquire)) {
                                uint32_t attached = 0u;
                                if (pslot->num_waiters < OOD_TOM_MAX_OBJS) {
                                    atomic_fetch_add_explicit(&cslot->pending_deps, 1u, memory_order_relaxed);
                                    pslot->waiters[pslot->num_waiters++] = next_issue;
                                    attached = OOD_TOM_WAITER_BIT;
                                }
                                uint32_t unlocked = (cur | attached) & ~OOD_TOM_LOCK_BIT;
                                atomic_store_explicit(&pslot->lock_done, unlocked, memory_order_release);
                                break;
                            }
                        }
                    }
                    ready_now = (atomic_fetch_sub_explicit(&cslot->pending_deps, 1u, memory_order_acq_rel) == 1u);
                }

                uint64_t issued_seq = next_issue++;

                if (ready_now) {
                    intptr_t q_depth = (intptr_t)(atomic_load_explicit(&tc->ready_q.enq_pos, memory_order_relaxed) -
                                                  atomic_load_explicit(&tc->ready_q.deq_pos, memory_order_relaxed));
                    if ((issued_seq == 0u || num_slots <= 1u ||
                         (!rb_mode && local_top < local_keep_cap && q_depth >= (intptr_t)(num_slots - 1u))) &&
                        local_top < 64u) {
                        local_stk[local_top++] = issued_seq;
                    } else {
                        pending_b.seqs[pending_b.count++] = issued_seq;
                        if (pending_b.count >= b_limit) {
                            atomic_store_explicit(&tc->issued_tail, next_issue, memory_order_release);
                            while (!ood_tom_q_push_bundle(&tc->ready_q, &pending_b)) {
                                ood_tom_bundle_t drain;
                                if (ood_tom_q_pop_bundle(&tc->ready_q, &drain)) {
                                    if (tc->wave_fn) {
                                        ood_tom_exec_wave_and_wake(tc, drain.seqs, drain.count, &dctx, local_stk, &local_top);
                                    } else {
                                        for (uint32_t d = 0; d < drain.count; d++) {
                                            if (drain.seqs[d] >= head) {
                                                ood_tom_exec_and_wake(tc, drain.seqs[d], &dctx, local_stk, &local_top);
                                            }
                                        }
                                    }
                                } else {
                                    ood_tom_pause_();
                                }
                            }
                            pending_b.count = 0;
                        }
                    }
                }

                issued_batch++;
                did_work = true;
            }
            if (issued_batch > 0u) {
                atomic_store_explicit(&tc->issued_tail, next_issue, memory_order_release);
            }
            if (pending_b.count > 0u) {
                while (!ood_tom_q_push_bundle(&tc->ready_q, &pending_b)) {
                    ood_tom_bundle_t drain;
                    if (ood_tom_q_pop_bundle(&tc->ready_q, &drain)) {
                        if (tc->wave_fn) {
                            ood_tom_exec_wave_and_wake(tc, drain.seqs, drain.count, &dctx, local_stk, &local_top);
                        } else {
                            for (uint32_t d = 0; d < drain.count; d++) {
                                if (drain.seqs[d] >= head) {
                                    ood_tom_exec_and_wake(tc, drain.seqs[d], &dctx, local_stk, &local_top);
                                }
                            }
                        }
                    } else {
                        ood_tom_pause_();
                    }
                }
            }

            /* 3. Core 0 also executes ready ops (local_stk first, or 1 bundle/wave from ready_q) */
            if (local_top > 0u) {
                if (tc->wave_fn) {
                    uint64_t wseqs[OOD_TOM_WAVE_MAX];
                    uint32_t wn = 0u;
                    while (local_top > 0u && wn < OOD_TOM_WAVE_MAX) wseqs[wn++] = local_stk[--local_top];
                    ood_tom_exec_wave_and_wake(tc, wseqs, wn, &dctx, local_stk, &local_top);
                } else {
                    uint32_t burst = rb_mode ? 1u : 8u;
                    while (local_top > 0u && burst-- > 0u) {
                        uint64_t run_seq = local_stk[--local_top];
                        ood_tom_exec_and_wake(tc, run_seq, &dctx, local_stk, &local_top);
                    }
                }
                did_work = true;
            } else if (rb_mode || tc->wave_fn || num_slots <= 2u || next_issue == tc->total_ops ||
                       (intptr_t)(atomic_load_explicit(&tc->ready_q.enq_pos, memory_order_relaxed) -
                                  atomic_load_explicit(&tc->ready_q.deq_pos, memory_order_relaxed)) >= (intptr_t)num_slots ||
                       (next_issue - head) >= (OOD_TOM_ROB_SIZE - 64u)) {
                ood_tom_bundle_t b;
                if (ood_tom_q_pop_bundle(&tc->ready_q, &b)) {
                    if (tc->wave_fn) {
                        ood_tom_exec_wave_and_wake(tc, b.seqs, b.count, &dctx, local_stk, &local_top);
                    } else {
                        for (uint32_t i = b.count; i > 1u; i--) {
                            ood_tom_prefetch_slot_(tc, b.seqs[i - 1u]);
                            if (local_top < 64u) local_stk[local_top++] = b.seqs[i - 1u];
                            else { while (!ood_tom_q_push_one(&tc->ready_q, b.seqs[i - 1u])) ood_tom_pause_(); }
                        }
                        ood_tom_exec_and_wake(tc, b.seqs[0], &dctx, local_stk, &local_top);
                    }
                    did_work = true;
                }
            }

            if (!did_work) {
                if (++idle_spins > 512u) { sched_yield(); idle_spins = 0; }
                else ood_tom_pause_();
            } else {
                idle_spins = 0;
            }
        }
        atomic_store_explicit(&tc->retire_head, head, memory_order_release);
        atomic_store_explicit(&tc->all_done, 1u, memory_order_release);
        return;
    }

    /* Worker cores [1..nt-1]: L1d-sticky local LIFO + preemption-resilient 4-op bundle pop */
    uint32_t idle_spins = 0;
    for (;;) {
        if (local_top > 0u) {
            idle_spins = 0;
            if (tc->wave_fn) {
                uint64_t wseqs[OOD_TOM_WAVE_MAX];
                uint32_t wn = 0u;
                while (local_top > 0u && wn < OOD_TOM_WAVE_MAX) wseqs[wn++] = local_stk[--local_top];
                ood_tom_exec_wave_and_wake(tc, wseqs, wn, &dctx, local_stk, &local_top);
            } else {
                uint64_t run_seq = local_stk[--local_top];
                ood_tom_exec_and_wake(tc, run_seq, &dctx, local_stk, &local_top);
            }
            continue;
        }
        ood_tom_bundle_t b;
        if (ood_tom_q_pop_bundle(&tc->ready_q, &b)) {
            idle_spins = 0;
            if (tc->wave_fn) {
                ood_tom_exec_wave_and_wake(tc, b.seqs, b.count, &dctx, local_stk, &local_top);
            } else {
                for (uint32_t i = b.count; i > 1u; i--) {
                    ood_tom_prefetch_slot_(tc, b.seqs[i - 1u]);
                    if (local_top < 64u) local_stk[local_top++] = b.seqs[i - 1u];
                    else { while (!ood_tom_q_push_one(&tc->ready_q, b.seqs[i - 1u])) ood_tom_pause_(); }
                }
                ood_tom_exec_and_wake(tc, b.seqs[0], &dctx, local_stk, &local_top);
            }
            continue;
        }
        if (atomic_load_explicit(&tc->all_done, memory_order_acquire)) break;
        idle_spins++;
        if (idle_spins < 2048u) {
            ood_tom_pause_();
        } else {
            if ((idle_spins & 63u) == 0u) sched_yield();
            else ood_tom_pause_();
        }
    }
}

static inline void ood_tom_run_common_(ood_cpu_pool_t *pool, ood_rob_t *rob, uint32_t table_size,
                                       uint64_t total_ops, ood_rob_decode_fn decode_fn,
                                       ood_rob_op_fn op_fn, ood_rob_wave_fn wave_fn,
                                       void *user_arg, ood_rob_stats_t *out_stats) {
    if (total_ops == 0 || (!op_fn && !wave_fn)) return;
    ood_rob_ctx_t dctx = {
        .rob = rob, .wbuf = NULL, .pkt = NULL,
        .epoch_base = 0, .prod_ver = 0, .gen = 0,
        .tom_ctx = NULL, .tom_seq = 0, .tom_stk = NULL, .tom_top = NULL, .tom_wid = 0, .tom_depth = 0
    };
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;
    if (nt <= 1u || !decode_fn || total_ops < 16u || table_size == 0u) {
        if (wave_fn) {
            for (uint64_t seq = 0; seq < total_ops; seq++) wave_fn(&seq, 1u, &dctx, user_arg);
        } else {
            if (wave_fn) { for (uint64_t seq = 0; seq < total_ops; seq++) wave_fn(&seq, 1u, &dctx, user_arg); } else { for (uint64_t seq = 0; seq < total_ops; seq++) op_fn(seq, &dctx, user_arg); }
        }
        if (out_stats) {
            out_stats->total_ops          = total_ops;
            out_stats->committed_spec     = total_ops;
            out_stats->squashes           = 0;
            out_stats->squash_rate        = 0.0;
            out_stats->bypassed_to_direct = 1;
        }
        return;
    }

    typedef struct {
        _Atomic int    in_use;
        ood_tom_ctx_t *tc;
        uint64_t      *lt;
        uint32_t       lt_cap;
        uint64_t       lt_epoch;
        uint32_t       gen_base;
    } ood_tom_cache_t;
    static ood_tom_cache_t s_tom_cache = { 0, NULL, NULL, 0u, 0ULL, 1u };

    int expected_free = 0;
    bool using_cache = atomic_compare_exchange_strong_explicit(
        &s_tom_cache.in_use, &expected_free, 1,
        memory_order_acquire, memory_order_relaxed);

    size_t tc_bytes = (sizeof(ood_tom_ctx_t) + 63u) & ~(size_t)63u;
    ood_tom_ctx_t *tc = NULL;
    uint64_t *lt = NULL;
    uint64_t cur_lt_epoch = 0ULL;
    uint32_t cur_gen_base = 1u;
    bool need_full_init = true;

    if (using_cache) {
        if (!s_tom_cache.tc) {
            s_tom_cache.tc = (ood_tom_ctx_t *)aligned_alloc(64, tc_bytes);
            if (s_tom_cache.tc) {
                memset(s_tom_cache.tc, 0, tc_bytes);
                atomic_init(&s_tom_cache.tc->ready_q.enq_pos, 0u);
                atomic_init(&s_tom_cache.tc->ready_q.deq_pos, 0u);
                for (uint32_t i = 0; i < OOD_TOM_Q_SIZE; i++) {
                    atomic_init(&s_tom_cache.tc->ready_q.cells[i].seq, (size_t)i);
                    s_tom_cache.tc->ready_q.cells[i].bundle.count = 0;
                }
            }
        }
        if (s_tom_cache.lt_cap < table_size || !s_tom_cache.lt) {
            free(s_tom_cache.lt);
            s_tom_cache.lt = (uint64_t *)calloc((size_t)table_size, sizeof(uint64_t));
            s_tom_cache.lt_cap = s_tom_cache.lt ? table_size : 0u;
            s_tom_cache.lt_epoch = 0ULL;
        } else if (s_tom_cache.lt_epoch > UINT64_MAX - total_ops - 16ULL) {
            memset(s_tom_cache.lt, 0, (size_t)s_tom_cache.lt_cap * sizeof(uint64_t));
            s_tom_cache.lt_epoch = 0ULL;
        }
        tc = s_tom_cache.tc;
        lt = s_tom_cache.lt;
        if (tc && lt) {
            need_full_init = false;
            cur_lt_epoch = s_tom_cache.lt_epoch;
            s_tom_cache.lt_epoch += total_ops + 1u;
            uint32_t gen_span = (uint32_t)((total_ops >> 9) + 2u);
            if (s_tom_cache.gen_base > OOD_TOM_GEN_RAW_MASK - gen_span - 4u) {
                memset(tc->slots, 0, sizeof(tc->slots));
                s_tom_cache.gen_base = 1u;
            }
            cur_gen_base = s_tom_cache.gen_base;
            s_tom_cache.gen_base += gen_span;
        } else {
            atomic_store_explicit(&s_tom_cache.in_use, 0, memory_order_release);
            using_cache = false;
        }
    }

    if (!using_cache) {
        tc = (ood_tom_ctx_t *)aligned_alloc(64, tc_bytes);
        lt = (uint64_t *)calloc((size_t)table_size, sizeof(uint64_t));
        if (!tc || !lt) {
            free(tc); free(lt);
            if (wave_fn) {
                for (uint64_t seq = 0; seq < total_ops; seq++) wave_fn(&seq, 1u, &dctx, user_arg);
            } else {
                if (wave_fn) { for (uint64_t seq = 0; seq < total_ops; seq++) wave_fn(&seq, 1u, &dctx, user_arg); } else { for (uint64_t seq = 0; seq < total_ops; seq++) op_fn(seq, &dctx, user_arg); }
            }
            if (out_stats) {
                out_stats->total_ops          = total_ops;
                out_stats->committed_spec     = total_ops;
                out_stats->squashes           = 0;
                out_stats->squash_rate        = 0.0;
                out_stats->bypassed_to_direct = 1;
            }
            return;
        }
        memset(tc, 0, tc_bytes);
    }

    tc->rob        = rob;
    tc->total_ops  = total_ops;
    tc->decode_fn  = decode_fn;
    tc->op_fn      = op_fn;
    tc->wave_fn    = wave_fn;
    tc->user_arg   = user_arg;
    atomic_store_explicit(&tc->has_addrs, 0u, memory_order_relaxed);
    tc->last_touch = lt;
    tc->lt_epoch   = cur_lt_epoch;
    tc->table_size = table_size;
    tc->gen_base   = cur_gen_base;
    atomic_store_explicit(&tc->retire_head, 0u, memory_order_relaxed);
    atomic_store_explicit(&tc->issued_tail, 0u, memory_order_relaxed);
    atomic_store_explicit(&tc->all_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&tc->has_retire_barrier, 0u, memory_order_relaxed);
    atomic_store_explicit(&tc->has_retire_defer, 0u, memory_order_relaxed);
    atomic_store_explicit(&tc->retire_token, 0u, memory_order_relaxed);
    if (need_full_init) {
        atomic_init(&tc->ready_q.enq_pos, 0u);
        atomic_init(&tc->ready_q.deq_pos, 0u);
        for (uint32_t i = 0; i < OOD_TOM_Q_SIZE; i++) {
            atomic_init(&tc->ready_q.cells[i].seq, (size_t)i);
            tc->ready_q.cells[i].bundle.count = 0;
        }
    }

    ood_cpu_launch_persistent(pool, ood_tom_persistent_worker, tc);

    if (using_cache) {
        atomic_store_explicit(&s_tom_cache.in_use, 0, memory_order_release);
    } else {
        free(lt);
        free(tc);
    }
    if (out_stats) {
        out_stats->total_ops          = total_ops;
        out_stats->committed_spec     = total_ops;
        out_stats->squashes           = 0;
        out_stats->squash_rate        = 0.0;
        out_stats->bypassed_to_direct = 0;
    }
}

static inline void ood_rob_execute_tomasulo(ood_cpu_pool_t *pool, ood_rob_t *rob, uint64_t total_ops,
                                            ood_rob_decode_fn decode_fn, ood_rob_op_fn op_fn,
                                            void *user_arg, ood_rob_stats_t *out_stats) {
    if (!rob) return;
    ood_tom_run_common_(pool, rob, rob->num_objects, total_ops, decode_fn, op_fn, NULL, user_arg, out_stats);
}

/* Universal 64B Cacheline-Address Tomasulo Engine:
 * Works on arbitrary pointers/structs/heap objects without an ood_rob_t table.
 * In decode_fn, register touched pointers with ood_rob_uop_add_addr() / ood_rob_uop_add_range().
 * In op_fn, use ood_rob_retire_defer() (non-blocking Retire Token) or ood_rob_retire_barrier(). */
static inline void ood_rob_execute_tomasulo_addr(ood_cpu_pool_t *pool, uint64_t total_ops,
                                                 ood_rob_decode_fn decode_fn, ood_rob_op_fn op_fn,
                                                 void *user_arg, ood_rob_stats_t *out_stats) {
    ood_tom_run_common_(pool, NULL, OOD_TOM_ADDR_TABLE_SIZE, total_ops, decode_fn, op_fn, NULL, user_arg, out_stats);
}

/* OoO Ready-Wave Super-SIMD + 64B Address Scoreboard + Retire Token:
 * Dynamically extracts up to 8 mutually independent (conflict-free) ops from a conflict-bearing
 * sequential stream and dispatches them together to wave_fn(seqs, count, ctx, user_arg) so the
 * backend can execute all 8 lanes simultaneously on AVX2/AVX-512 while preserving bit-exact
 * dependencies and in-order Retire Token syscalls! */
static inline void ood_rob_execute_tomasulo_wave(ood_cpu_pool_t *pool, uint64_t total_ops,
                                                 ood_rob_decode_fn decode_fn, ood_rob_wave_fn wave_fn,
                                                 void *user_arg, ood_rob_stats_t *out_stats) {
    ood_tom_run_common_(pool, NULL, OOD_TOM_ADDR_TABLE_SIZE, total_ops, decode_fn, NULL, wave_fn, user_arg, out_stats);
}

static inline void ood_rob_execute_tomasulo_obj_wave(ood_cpu_pool_t *pool, ood_rob_t *rob, uint64_t total_ops,
                                                     ood_rob_decode_fn decode_fn, ood_rob_wave_fn wave_fn,
                                                     void *user_arg, ood_rob_stats_t *out_stats) {
    if (!rob) return;
    ood_tom_run_common_(pool, rob, rob->num_objects, total_ops, decode_fn, NULL, wave_fn, user_arg, out_stats);
}

/* =========================================================================
 * v0.9.5 Zero-Collision Owner-Partitioned Event Scheduler
 *        (Branchless Parallel Owner-Filter + 1-Barrier Tainted-Bridge)
 *
 * Core insight: Once events are classified by touched objects/addresses,
 * colliding events MUST NEVER be scheduled concurrently across cores!
 *   - Deterministic spatial owner partitioning maps each object/cacheline
 *     block to a single owner core (`w = (oid >> block_shift) % nt`),
 *     eliminating 64B false sharing and keeping object state L1d-resident.
 *   - Pure single-owner chunks (e.g., SNN single-event spike loops):
 *       * ZERO SPSC rings, ZERO CAS, ZERO atomics, ZERO barriers!
 *       * Branchless filter compaction (`my_ops[n_my] = seq; n_my += (w == wid);`)
 *         eliminates 50% random branch mispredictions and keeps `op_fn` L1i-hot.
 *   - Mixed chunks containing cross-owner multi-object events (e.g., cross-column
 *     SNN recurrent STDP/feedback):
 *       * L1d-compact uint16_t epoch-tagged O(1) taint table splits each chunk:
 *           Phase 1 (Parallel, Zero-Collision): untainted single-owner events
 *                   execute concurrently across all cores in strict owner order.
 *           Phase 2 (1-Barrier Bridge): cross-owner events + transitively tainted
 *                   followers execute strictly in program order on Core 0.
 *       * 100% mathematically bit-exact, zero squashes, zero deadlocks, TSan-clean.
 * ========================================================================= */
#define OOD_DISJ_CHUNK_SIZE  256u
#define OOD_DISJ_WIN_SIZE    4096u
#define OOD_DISJ_MAX_LV      16u
#define OOD_DISJ_TBL_SIZE    8192u
#define OOD_DISJ_TBL_MASK    (OOD_DISJ_TBL_SIZE - 1u)
#define OOD_MW_PKT_SIZE      64u
#define OOD_MW_MAX_CLUSTERS  16u
#define OOD_MW_NBUFS         4u
#define OOD_MW_BUF_MASK      (OOD_MW_NBUFS - 1u)

typedef struct {
    uint32_t s0;
    uint32_t s1;
} ood_mw_slice_t;

typedef struct {
    uint64_t c0;
    uint32_t wlen;
    uint32_t n_lvs;
    uint32_t n_clusters;
    ood_mw_slice_t slices[OOD_DISJ_MAX_LV][OOD_MW_MAX_CLUSTERS];
    _Alignas(64) _Atomic uint64_t cur_gen[OOD_DISJ_MAX_LV][OOD_MW_MAX_CLUSTERS];
    _Alignas(64) _Atomic uint32_t lv_rem[OOD_DISJ_MAX_LV];
    _Alignas(64) uint16_t ord[OOD_DISJ_WIN_SIZE];
} ood_mw_buf_t;

typedef struct {
    ood_rob_t               *rob;
    uint64_t                 total_ops;
    ood_rob_decode_fn        decode_fn;
    const uint8_t           *key0_base;
    const uint8_t           *key1_base;
    size_t                   key_stride;
    ood_rob_op_fn            op_fn;
    ood_rob_wave_fn          wave_fn;
    void                    *user_arg;
    uint32_t                 nt;
    uint32_t                 n_clusters;
    uint32_t                 cl_mask;
    uint32_t                 cl_shift;
    uint32_t                 soft_shift;
    uint32_t                 spin_limit;

    ood_mw_buf_t             bufs[OOD_MW_NBUFS];
    _Alignas(64) _Atomic uint64_t cur_wave;              /* [gen:32 | bid:16 | lv:16], 0 = idle */
    _Alignas(64) _Atomic uint32_t buf_state[OOD_MW_NBUFS]; /* 0=free, 1=decoded, 2=executing */
    _Alignas(64) _Atomic uint32_t tok_gen;
    _Alignas(64) _Atomic uint32_t exec_bid;
    _Alignas(64) _Atomic uint32_t done;
} ood_mw_ctx_t;

static inline uint64_t ood_mw_pack_tok_(uint32_t gen, uint32_t bid, uint32_t lv) {
    return ((uint64_t)gen << 32) | ((uint64_t)(bid & 0xFFFFu) << 16) | (uint64_t)(lv & 0xFFFFu);
}

/* Single-core direct 1..8-wide bloom-filtered wave helper (used ONLY when nt <= 1 or avail_cpus <= 1) */
static inline void ood_disj_exec_1t_wave_(uint64_t seq0, uint64_t seq1,
                                          ood_rob_decode_fn decode_fn,
                                          const uint8_t *key0_base, const uint8_t *key1_base,
                                          size_t key_stride,
                                          ood_rob_wave_fn wave_fn, ood_rob_ctx_t *dctx,
                                          void *uarg) {
    uint64_t seq = seq0;
    if (key0_base) {
        if (key1_base) {
            while (seq < seq1) {
                uint64_t wseqs[8];
                uint32_t wids[16];
                uint32_t wn = 0u, nids = 0u;
                uint64_t bm = 0ULL;
                while (seq < seq1 && wn < 8u) {
                    uint32_t a0, a1;
                    memcpy(&a0, key0_base + seq * key_stride, sizeof(uint32_t));
                    memcpy(&a1, key1_base + seq * key_stride, sizeof(uint32_t));
                    uint64_t m = (1ULL << (a0 & 63u)) |
                                 ((a1 != UINT32_MAX) ? (1ULL << (a1 & 63u)) : 0ULL);
                    if (__builtin_expect(((bm & m) != 0ULL), 0)) {
                        bool clash = false;
                        for (uint32_t k = 0u; k < nids; k++) {
                            if (wids[k] == a0 || (a1 != UINT32_MAX && wids[k] == a1)) {
                                clash = true; break;
                            }
                        }
                        if (clash) break;
                    }
                    bm |= m;
                    wseqs[wn++] = seq;
                    wids[nids++] = a0;
                    if (a1 != UINT32_MAX) wids[nids++] = a1;
                    seq++;
                }
                wave_fn(wseqs, wn, dctx, uarg);
            }
        } else {
            while (seq < seq1) {
                uint64_t wseqs[8];
                uint32_t wids[8];
                uint32_t wn = 0u;
                uint64_t bm = 0ULL;
                while (seq < seq1 && wn < 8u) {
                    uint32_t a0;
                    memcpy(&a0, key0_base + seq * key_stride, sizeof(uint32_t));
                    uint64_t m = 1ULL << (a0 & 63u);
                    if (__builtin_expect(((bm & m) != 0ULL), 0)) {
                        bool clash = false;
                        for (uint32_t k = 0u; k < wn; k++) {
                            if (wids[k] == a0) { clash = true; break; }
                        }
                        if (clash) break;
                    }
                    bm |= m;
                    wseqs[wn] = seq;
                    wids[wn]  = a0;
                    wn++;
                    seq++;
                }
                wave_fn(wseqs, wn, dctx, uarg);
            }
        }
    } else {
        while (seq < seq1) {
            uint64_t wseqs[8];
            uint32_t wids[16];
            uint32_t wn = 0u, nids = 0u;
            uint64_t bm = 0ULL;
            while (seq < seq1 && wn < 8u) {
                ood_rob_uop_t uop;
                uop.n_objs  = 0u;
                uop.n_addrs = 0u;
                decode_fn(seq, &uop, uarg);
                if (uop.n_objs > 2u) {
                    if (wn > 0u) break;
                    wseqs[wn++] = seq++;
                    break;
                }
                uint32_t a0 = (uop.n_objs >= 1u) ? uop.obj_ids[0] : UINT32_MAX;
                uint32_t a1 = (uop.n_objs >= 2u) ? uop.obj_ids[1] : UINT32_MAX;
                uint64_t m = ((a0 != UINT32_MAX) ? (1ULL << (a0 & 63u)) : 0ULL) |
                             ((a1 != UINT32_MAX) ? (1ULL << (a1 & 63u)) : 0ULL);
                if (__builtin_expect(((bm & m) != 0ULL), 0)) {
                    bool clash = false;
                    for (uint32_t k = 0u; k < nids; k++) {
                        if ((a0 != UINT32_MAX && wids[k] == a0) ||
                            (a1 != UINT32_MAX && wids[k] == a1)) { clash = true; break; }
                    }
                    if (clash) break;
                }
                bm |= m;
                wseqs[wn++] = seq;
                if (a0 != UINT32_MAX) wids[nids++] = a0;
                if (a1 != UINT32_MAX) wids[nids++] = a1;
                seq++;
            }
            wave_fn(wseqs, wn, dctx, uarg);
        }
    }
}

/* =========================================================================
 * Clustered-EU Work-Stealing Macro-Wave Unified Big-OoO Engine
 *   - ZERO static core/object pinning (any EU steals from any cluster queue!)
 *   - ZERO global barriers (CDB-style atomic_fetch_sub wave wake!)
 *   - ZERO 1T granularity fallback hack
 *   - Front-End coalesces up to 4096 events into strictly disjoint Macro-Waves
 *     sliced into 64-event soft-affinity Macro-Packets (zero intra-EU clash checks!).
 *   - 4-buffer FIFO ring with 64-bit generation-stamped CAS prevents ABA races.
 * ========================================================================= */

static inline void ood_mw_activate_level_(ood_mw_ctx_t *mc, uint32_t bid, uint32_t lv) {
    ood_mw_buf_t *b = &mc->bufs[bid];
    uint32_t g = atomic_fetch_add_explicit(&mc->tok_gen, 1u, memory_order_relaxed) + 1u;
    if (g == 0u || g == 0xFFFFFFFFu) {
        g = 1u;
        atomic_store_explicit(&mc->tok_gen, 1u, memory_order_relaxed);
    }
    uint32_t total_pkts = 0u;
    const uint32_t nc = b->n_clusters;
    for (uint32_t c = 0u; c < nc; c++) {
        uint32_t s0 = b->slices[lv][c].s0;
        uint32_t s1 = b->slices[lv][c].s1;
        uint64_t init_cg = ((uint64_t)g << 32) | (uint64_t)s0;
        atomic_store_explicit(&b->cur_gen[lv][c], init_cg, memory_order_relaxed);
        if (s1 > s0) total_pkts += (s1 - s0 + OOD_MW_PKT_SIZE - 1u) / OOD_MW_PKT_SIZE;
    }
    atomic_store_explicit(&b->lv_rem[lv], total_pkts, memory_order_relaxed);
    atomic_store_explicit(&mc->cur_wave, ood_mw_pack_tok_(g, bid, lv), memory_order_release);
}

static inline void ood_mw_try_kick_(ood_mw_ctx_t *mc) {
    if (atomic_load_explicit(&mc->cur_wave, memory_order_acquire) == 0ULL) {
        uint32_t eb = atomic_load_explicit(&mc->exec_bid, memory_order_acquire);
        uint32_t exp = 1u;
        if (atomic_compare_exchange_strong_explicit(
                &mc->buf_state[eb], &exp, 2u,
                memory_order_acq_rel, memory_order_acquire)) {
            ood_mw_activate_level_(mc, eb, 0u);
        }
    }
}

static inline uint32_t ood_mw_coalesce_window_(ood_mw_ctx_t *mc, uint32_t bid, uint64_t c0,
                                               uint16_t *obj_lv, uint32_t *epoch_io) {
    ood_mw_buf_t *b = &mc->bufs[bid];
    const uint32_t nc       = mc->n_clusters;
    const uint32_t cl_mask  = mc->cl_mask;
    const uint32_t cl_shift = mc->cl_shift;
    const uint32_t sshift   = mc->soft_shift;

    uint32_t ep = (*epoch_io) + 1u;
    if (ep >= 0x7FFu || ep == 0u) {
        memset(obj_lv, 0, OOD_DISJ_TBL_SIZE * sizeof(uint16_t));
        ep = 1u;
    }
    *epoch_io = ep;
    const uint16_t ep_tag = (uint16_t)(ep << 5);

    uint32_t bin_cnt[OOD_DISJ_MAX_LV * OOD_MW_MAX_CLUSTERS];
    memset(bin_cnt, 0, OOD_DISJ_MAX_LV * nc * sizeof(uint32_t));
    uint8_t ev_bin[OOD_DISJ_WIN_SIZE];

    uint64_t rem   = mc->total_ops - c0;
    uint32_t max_w = (rem > OOD_DISJ_WIN_SIZE) ? OOD_DISJ_WIN_SIZE : (uint32_t)rem;
    uint32_t wlen  = 0u;
    uint32_t max_lv = 0u;

    if (mc->key0_base) {
        const uint8_t *p0 = mc->key0_base + c0 * mc->key_stride;
        const uint8_t *p1 = mc->key1_base ? (mc->key1_base + c0 * mc->key_stride) : NULL;
        const size_t   ks = mc->key_stride;
        if (p1) {
            for (; wlen < max_w; wlen++, p0 += ks, p1 += ks) {
                uint32_t id0, id1;
                memcpy(&id0, p0, sizeof(uint32_t));
                memcpy(&id1, p1, sizeof(uint32_t));
                uint32_t k0 = (id0 >> cl_shift) & OOD_DISJ_TBL_MASK;
                uint16_t e0 = obj_lv[k0];
                uint32_t lv = 0u;
                if ((e0 & 0xFFE0u) == ep_tag) {
                    lv = (e0 & 0x1Fu) + 1u;
                }
                if (id1 != UINT32_MAX) {
                    uint32_t k1 = (id1 >> cl_shift) & OOD_DISJ_TBL_MASK;
                    uint16_t e1 = obj_lv[k1];
                    if ((e1 & 0xFFE0u) == ep_tag) {
                        uint32_t l1 = (e1 & 0x1Fu) + 1u;
                        if (l1 > lv) lv = l1;
                    }
                    uint32_t lv_cap = (wlen >= 2048u) ? 6u : OOD_DISJ_MAX_LV;
                    if (lv >= lv_cap) break;
                    uint16_t packed = (uint16_t)(ep_tag | lv);
                    obj_lv[k0] = packed;
                    obj_lv[k1] = packed;
                } else {
                    uint32_t lv_cap = (wlen >= 2048u) ? 6u : OOD_DISJ_MAX_LV;
                    if (lv >= lv_cap) break;
                    obj_lv[k0] = (uint16_t)(ep_tag | lv);
                }
                uint32_t ob = id0 >> sshift;
                uint32_t cl = cl_mask ? (ob & cl_mask) : (ob % nc);
                uint32_t bin = lv * nc + cl;
                ev_bin[wlen] = (uint8_t)bin;
                bin_cnt[bin]++;
                if (lv > max_lv) max_lv = lv;
            }
        } else {
            for (; wlen < max_w; wlen++, p0 += ks) {
                uint32_t id0;
                memcpy(&id0, p0, sizeof(uint32_t));
                uint32_t k0 = (id0 >> cl_shift) & OOD_DISJ_TBL_MASK;
                uint16_t e0 = obj_lv[k0];
                uint32_t lv = 0u;
                if ((e0 & 0xFFE0u) == ep_tag) {
                    lv = (e0 & 0x1Fu) + 1u;
                }
                uint32_t lv_cap = (wlen >= 2048u) ? 6u : OOD_DISJ_MAX_LV;
                if (lv >= lv_cap) break;
                obj_lv[k0] = (uint16_t)(ep_tag | lv);
                uint32_t ob = id0 >> sshift;
                uint32_t cl = cl_mask ? (ob & cl_mask) : (ob % nc);
                uint32_t bin = lv * nc + cl;
                ev_bin[wlen] = (uint8_t)bin;
                bin_cnt[bin]++;
                if (lv > max_lv) max_lv = lv;
            }
        }
    } else {
        const ood_rob_decode_fn decode_fn = mc->decode_fn;
        void *const uarg = mc->user_arg;
        for (; wlen < max_w; wlen++) {
            ood_rob_uop_t uop;
            uop.n_objs  = 0u;
            uop.n_addrs = 0u;
            decode_fn(c0 + wlen, &uop, uarg);

            uint32_t n_objs = uop.n_objs;
            uint32_t lv = 0u;
            uint32_t cl = cl_mask ? (wlen & cl_mask) : (wlen % nc);
            uint32_t lv_cap = (wlen >= 2048u) ? 6u : OOD_DISJ_MAX_LV;

            if (n_objs == 1u) {
                uint32_t id0 = uop.obj_ids[0];
                uint32_t k0 = (id0 >> cl_shift) & OOD_DISJ_TBL_MASK;
                uint16_t e0 = obj_lv[k0];
                if ((e0 & 0xFFE0u) == ep_tag) lv = (e0 & 0x1Fu) + 1u;
                if (lv >= lv_cap) break;
                obj_lv[k0] = (uint16_t)(ep_tag | lv);
                uint32_t ob = id0 >> sshift;
                cl = cl_mask ? (ob & cl_mask) : (ob % nc);
            } else if (n_objs == 2u) {
                uint32_t id0 = uop.obj_ids[0];
                uint32_t id1 = uop.obj_ids[1];
                uint32_t k0 = (id0 >> cl_shift) & OOD_DISJ_TBL_MASK;
                uint32_t k1 = (id1 >> cl_shift) & OOD_DISJ_TBL_MASK;
                uint16_t e0 = obj_lv[k0];
                uint16_t e1 = obj_lv[k1];
                if ((e0 & 0xFFE0u) == ep_tag) lv = (e0 & 0x1Fu) + 1u;
                if ((e1 & 0xFFE0u) == ep_tag) {
                    uint32_t l1 = (e1 & 0x1Fu) + 1u;
                    if (l1 > lv) lv = l1;
                }
                if (lv >= lv_cap) break;
                uint16_t packed = (uint16_t)(ep_tag | lv);
                obj_lv[k0] = packed;
                obj_lv[k1] = packed;
                uint32_t ob = id0 >> sshift;
                cl = cl_mask ? (ob & cl_mask) : (ob % nc);
            } else if (n_objs > 2u) {
                if (n_objs > OOD_TOM_MAX_OBJS) n_objs = OOD_TOM_MAX_OBJS;
                uint32_t keys[OOD_TOM_MAX_OBJS];
                for (uint32_t k = 0u; k < n_objs; k++) {
                    keys[k] = (uop.obj_ids[k] >> cl_shift) & OOD_DISJ_TBL_MASK;
                    uint16_t ent = obj_lv[keys[k]];
                    if ((ent & 0xFFE0u) == ep_tag) {
                        uint32_t nxt = (ent & 0x1Fu) + 1u;
                        if (nxt > lv) lv = nxt;
                    }
                }
                if (lv >= lv_cap) break;
                uint16_t packed = (uint16_t)(ep_tag | lv);
                for (uint32_t k = 0u; k < n_objs; k++) obj_lv[keys[k]] = packed;
                uint32_t ob = uop.obj_ids[0] >> sshift;
                cl = cl_mask ? (ob & cl_mask) : (ob % nc);
            }
            uint32_t bin = lv * nc + cl;
            ev_bin[wlen] = (uint8_t)bin;
            bin_cnt[bin]++;
            if (lv > max_lv) max_lv = lv;
        }
    }

    uint32_t n_lvs = max_lv + 1u;
    uint32_t pos[OOD_DISJ_MAX_LV * OOD_MW_MAX_CLUSTERS];
    uint32_t acc = 0u;
    for (uint32_t L = 0u; L < n_lvs; L++) {
        for (uint32_t c = 0u; c < nc; c++) {
            uint32_t bin = L * nc + c;
            b->slices[L][c].s0 = acc;
            pos[bin] = acc;
            acc += bin_cnt[bin];
            b->slices[L][c].s1 = acc;
        }
    }
    for (uint32_t i = 0u; i < wlen; i++) {
        b->ord[pos[ev_bin[i]]++] = (uint16_t)i;
    }
    b->c0         = c0;
    b->wlen       = wlen;
    b->n_lvs      = n_lvs;
    b->n_clusters = nc;
    return wlen;
}

static inline bool ood_mw_try_exec_pkt_(ood_mw_ctx_t *mc, uint32_t wid, ood_rob_ctx_t *dctx) {
    uint64_t tok = atomic_load_explicit(&mc->cur_wave, memory_order_acquire);
    if (tok == 0ULL) return false;
    uint32_t gen = (uint32_t)(tok >> 32);
    uint32_t bid = (uint32_t)((tok >> 16) & 0xFFFFu);
    uint32_t lv  = (uint32_t)(tok & 0xFFFFu);
    ood_mw_buf_t *b = &mc->bufs[bid];
    const uint32_t nc = mc->n_clusters;
    const uint32_t start_c = mc->cl_mask ? (wid & mc->cl_mask) : (wid % nc);

    /* Soft-affinity first, immediate work-stealing across all clusters when empty */
    uint32_t a = 0u, e_end = 0u;
    bool got = false;
    for (uint32_t k = 0u; k < nc; k++) {
        uint32_t c = start_c + k;
        if (c >= nc) c -= nc;
        uint64_t cg = atomic_load_explicit(&b->cur_gen[lv][c], memory_order_acquire);
        for (;;) {
            if ((uint32_t)(cg >> 32) != gen) break;
            uint32_t cur = (uint32_t)cg;
            uint32_t s1  = b->slices[lv][c].s1;
            if (cur >= s1) break;
            uint32_t nxt = cur + OOD_MW_PKT_SIZE;
            if (nxt > s1) nxt = s1;
            uint64_t desired = ((uint64_t)gen << 32) | (uint64_t)nxt;
            if (atomic_compare_exchange_weak_explicit(
                    &b->cur_gen[lv][c], &cg, desired,
                    memory_order_acq_rel, memory_order_acquire)) {
                a = cur;
                e_end = nxt;
                got = true;
                break;
            }
        }
        if (got) break;
    }
    if (!got) return false;

    const uint64_t win_c0 = b->c0;
    const uint16_t *ord   = b->ord;
    void *const uarg      = mc->user_arg;

    if (mc->wave_fn) {
        /* 100% disjoint Macro-Wave guarantee -> ZERO conflict checking inside EU! */
        const ood_rob_wave_fn wave_fn = mc->wave_fn;
        uint32_t i = a;
        for (; i + 8u <= e_end; i += 8u) {
            uint64_t wseqs[8];
            wseqs[0] = win_c0 + (uint64_t)ord[i + 0u];
            wseqs[1] = win_c0 + (uint64_t)ord[i + 1u];
            wseqs[2] = win_c0 + (uint64_t)ord[i + 2u];
            wseqs[3] = win_c0 + (uint64_t)ord[i + 3u];
            wseqs[4] = win_c0 + (uint64_t)ord[i + 4u];
            wseqs[5] = win_c0 + (uint64_t)ord[i + 5u];
            wseqs[6] = win_c0 + (uint64_t)ord[i + 6u];
            wseqs[7] = win_c0 + (uint64_t)ord[i + 7u];
            wave_fn(wseqs, 8u, dctx, uarg);
        }
        if (i < e_end) {
            uint64_t wseqs[8];
            uint32_t rem = e_end - i;
            for (uint32_t j = 0u; j < rem; j++) {
                wseqs[j] = win_c0 + (uint64_t)ord[i + j];
            }
            wave_fn(wseqs, rem, dctx, uarg);
        }
    } else {
        const ood_rob_op_fn op_fn = mc->op_fn;
        for (uint32_t i = a; i < e_end; i++) {
            op_fn(win_c0 + (uint64_t)ord[i], dctx, uarg);
        }
    }

    /* Non-blocking CDB-style wake: last EU finishing this wave wakes next wave / window */
    if (atomic_fetch_sub_explicit(&b->lv_rem[lv], 1u, memory_order_acq_rel) == 1u) {
        for (uint32_t c = 0u; c < nc; c++) {
            atomic_store_explicit(&b->cur_gen[lv][c], ~0ULL, memory_order_relaxed);
        }
        uint32_t nxt = lv + 1u;
        if (nxt < b->n_lvs) {
            ood_mw_activate_level_(mc, bid, nxt);
        } else {
            uint32_t nxt_bid = (bid + 1u) & OOD_MW_BUF_MASK;
            atomic_store_explicit(&mc->cur_wave, 0ULL, memory_order_release);
            atomic_store_explicit(&mc->exec_bid, nxt_bid, memory_order_release);
            atomic_store_explicit(&mc->buf_state[bid], 0u, memory_order_release);
            uint32_t exp = 1u;
            if (atomic_compare_exchange_strong_explicit(
                    &mc->buf_state[nxt_bid], &exp, 2u,
                    memory_order_acq_rel, memory_order_acquire)) {
                ood_mw_activate_level_(mc, nxt_bid, 0u);
            }
        }
    }
    return true;
}

static void ood_mw_persistent_worker(uint32_t wid, uint32_t num_slots, void *vctx) {
    (void)num_slots;
    ood_mw_ctx_t *mc = (ood_mw_ctx_t *)vctx;
    ood_rob_ctx_t dctx = {
        .rob = mc->rob, .wbuf = NULL, .pkt = NULL,
        .epoch_base = 0, .prod_ver = 0, .gen = 0,
        .tom_ctx = NULL, .tom_seq = 0,
        .tom_stk = NULL, .tom_top = NULL, .tom_wid = wid, .tom_depth = 0
    };

    if (wid == 0u) {
        /* EU0: Pipelined Front-End Coalescer + Opportunistic Execution Unit */
        _Alignas(64) uint16_t obj_lv[OOD_DISJ_TBL_SIZE];
        memset(obj_lv, 0, sizeof(obj_lv));
        uint32_t epoch = 0u;
        uint64_t c0 = 0u;
        uint32_t prod_bid = 0u;

        while (c0 < mc->total_ops) {
            uint32_t next_prod = (prod_bid + 1u) & OOD_MW_BUF_MASK;
            if (atomic_load_explicit(&mc->buf_state[prod_bid], memory_order_acquire) == 0u &&
                atomic_load_explicit(&mc->buf_state[next_prod], memory_order_acquire) == 0u) {
                uint32_t wl = ood_mw_coalesce_window_(mc, prod_bid, c0, obj_lv, &epoch);
                c0 += wl;
                atomic_store_explicit(&mc->buf_state[prod_bid], 1u, memory_order_seq_cst);
                ood_mw_try_kick_(mc);
                prod_bid = next_prod;
            } else {
                if (!ood_mw_try_exec_pkt_(mc, 0u, &dctx)) {
                    ood_mw_try_kick_(mc);
                    ood_tom_pause_();
                }
            }
        }
        /* All windows coalesced: EU0 joins execution pool until all buffers retire */
        for (;;) {
            bool any = false;
            for (uint32_t b = 0u; b < OOD_MW_NBUFS; b++) {
                if (atomic_load_explicit(&mc->buf_state[b], memory_order_acquire) != 0u) {
                    any = true; break;
                }
            }
            if (!any) break;
            if (!ood_mw_try_exec_pkt_(mc, 0u, &dctx)) {
                ood_mw_try_kick_(mc);
                ood_tom_pause_();
            }
        }
        atomic_store_explicit(&mc->done, 1u, memory_order_release);
    } else {
        uint32_t spins = 0u;
        const uint32_t slim = mc->spin_limit;
        while (!atomic_load_explicit(&mc->done, memory_order_acquire)) {
            if (ood_mw_try_exec_pkt_(mc, wid, &dctx)) {
                spins = 0u;
            } else {
                if (++spins < slim) ood_tom_pause_();
                else { sched_yield(); spins = 0u; }
            }
        }
    }
}

static inline void ood_disj_run_common_(ood_cpu_pool_t *pool, ood_rob_t *rob,
                                          uint64_t total_ops, uint32_t block_shift,
                                          ood_rob_decode_fn decode_fn,
                                          const void *key0_base, const void *key1_base, size_t key_stride,
                                          ood_rob_op_fn op_fn, ood_rob_wave_fn wave_fn,
                                          void *user_arg, ood_rob_stats_t *out_stats) {
    if (total_ops == 0u || (!op_fn && !wave_fn)) return;
    ood_rob_ctx_t dctx = {
        .rob = rob, .wbuf = NULL, .pkt = NULL,
        .epoch_base = 0, .prod_ver = 0, .gen = 0,
        .tom_ctx = NULL, .tom_seq = 0,
        .tom_stk = NULL, .tom_top = NULL, .tom_wid = 0, .tom_depth = 0
    };
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;
    uint32_t avail_cpus = ood_disj_avail_cpus_();

    if (nt <= 1u || avail_cpus <= 1u ||
        (!decode_fn && (!key0_base || key_stride < sizeof(uint32_t))) ||
        total_ops < 1024u) {
        if (wave_fn) {
            ood_disj_exec_1t_wave_(0u, total_ops, decode_fn,
                                   (const uint8_t *)key0_base, (const uint8_t *)key1_base,
                                   key_stride, wave_fn, &dctx, user_arg);
        } else {
            for (uint64_t seq = 0; seq < total_ops; seq++) op_fn(seq, &dctx, user_arg);
        }
        if (out_stats) {
            out_stats->total_ops          = total_ops;
            out_stats->committed_spec     = total_ops;
            out_stats->squashes           = 0;
            out_stats->squash_rate        = 0.0;
            out_stats->bypassed_to_direct = 1;
        }
        return;
    }

    uint32_t cl_shift = 0u;
    if (rob && rob->obj_stride > 0u && rob->obj_stride < 64u) {
        uint32_t cl_objs = (uint32_t)((64u + rob->obj_stride - 1u) / rob->obj_stride);
        while ((1u << cl_shift) < cl_objs && cl_shift < 6u) cl_shift++;
    }

    void *raw = malloc(sizeof(ood_mw_ctx_t) + 64u);
    if (!raw) {
        if (wave_fn) {
            ood_disj_exec_1t_wave_(0u, total_ops, decode_fn,
                                   (const uint8_t *)key0_base, (const uint8_t *)key1_base,
                                   key_stride, wave_fn, &dctx, user_arg);
        } else {
            for (uint64_t seq = 0; seq < total_ops; seq++) op_fn(seq, &dctx, user_arg);
        }
        return;
    }
    uintptr_t aligned = ((uintptr_t)raw + 63u) & ~(uintptr_t)63u;
    ood_mw_ctx_t *mc = (ood_mw_ctx_t *)aligned;

    uint32_t nc = (nt > OOD_MW_MAX_CLUSTERS) ? OOD_MW_MAX_CLUSTERS : nt;
    mc->rob        = rob;
    mc->total_ops  = total_ops;
    mc->decode_fn  = decode_fn;
    mc->key0_base  = (const uint8_t *)key0_base;
    mc->key1_base  = (const uint8_t *)key1_base;
    mc->key_stride = key_stride;
    mc->op_fn      = op_fn;
    mc->wave_fn    = wave_fn;
    mc->user_arg   = user_arg;
    mc->nt         = nt;
    mc->n_clusters = nc;
    mc->cl_mask    = ((nc & (nc - 1u)) == 0u) ? (nc - 1u) : 0u;
    mc->cl_shift   = cl_shift;
    mc->soft_shift = (block_shift >= cl_shift) ? block_shift : cl_shift;
    mc->spin_limit = (nt > avail_cpus) ? 32u : 1024u;

    atomic_store_explicit(&mc->cur_wave, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&mc->tok_gen,  0u,   memory_order_relaxed);
    atomic_store_explicit(&mc->exec_bid, 0u,   memory_order_relaxed);
    atomic_store_explicit(&mc->done,     0u,   memory_order_relaxed);
    for (uint32_t b = 0u; b < OOD_MW_NBUFS; b++) {
        atomic_store_explicit(&mc->buf_state[b], 0u, memory_order_relaxed);
        for (uint32_t L = 0u; L < OOD_DISJ_MAX_LV; L++) {
            for (uint32_t c = 0u; c < nc; c++) {
                atomic_store_explicit(&mc->bufs[b].cur_gen[L][c], ~0ULL, memory_order_relaxed);
            }
        }
    }

    ood_cpu_launch_persistent(pool, ood_mw_persistent_worker, mc);
    free(raw);

    if (out_stats) {
        out_stats->total_ops          = total_ops;
        out_stats->committed_spec     = total_ops;
        out_stats->squashes           = 0;
        out_stats->squash_rate        = 0.0;
        out_stats->bypassed_to_direct = 0;
    }
}

static inline void ood_rob_execute_disjoint_ex(ood_cpu_pool_t *pool, ood_rob_t *rob,
                                               uint64_t total_ops, uint32_t block_shift,
                                               ood_rob_decode_fn decode_fn, ood_rob_op_fn op_fn,
                                               void *user_arg, ood_rob_stats_t *out_stats) {
    ood_disj_run_common_(pool, rob, total_ops, block_shift, decode_fn, NULL, NULL, 0u, op_fn, NULL, user_arg, out_stats);
}

/* Causal Epoch Recomposition + In-Core 8-Wide Super-SIMD Wave (Multi-Object / Recurrent SNN):
 * Reorders multi-object causal events into cross-core causal epochs (zero intra-core barriers)
 * and packs up to 8 mutually disjoint events per core into a single conflict-free SIMD wave! */
/* Partition object ID space into nt contiguous spatial blocks so nearby objects
 * remain on the same home core (minimizing cross-core causal epochs & MESI bounces). */
static inline uint32_t ood_disj_auto_shift_(const ood_rob_t *rob, uint32_t nt) {
    uint32_t shift = 0u;
    if (rob && nt > 1u && rob->num_objects > nt) {
        uint32_t target = rob->num_objects / nt;
        while ((1u << (shift + 1u)) <= target && shift < 24u) shift++;
        uint32_t cl_objs = (rob->obj_stride > 0u && rob->obj_stride < 64u)
                               ? (uint32_t)((64u + rob->obj_stride - 1u) / rob->obj_stride) : 1u;
        while ((1u << shift) < cl_objs && (rob->num_objects >> (shift + 1u)) >= nt && shift < 24u) {
            shift++;
        }
    }
    return shift;
}

/* Causal Epoch Recomposition + In-Core 8-Wide Super-SIMD Wave (Multi-Object / Recurrent SNN):
 * Reorders multi-object causal events into cross-core causal epochs (zero intra-core barriers)
 * and packs up to 8 mutually disjoint events per core into a single conflict-free SIMD wave! */
static inline void ood_rob_execute_disjoint_wave(ood_cpu_pool_t *pool, ood_rob_t *rob,
                                                 uint64_t total_ops,
                                                 ood_rob_decode_fn decode_fn, ood_rob_wave_fn wave_fn,
                                                 void *user_arg, ood_rob_stats_t *out_stats) {
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;
    uint32_t shift = ood_disj_auto_shift_(rob, nt);
    ood_disj_run_common_(pool, rob, total_ops, shift, decode_fn, NULL, NULL, 0u, NULL, wave_fn, user_arg, out_stats);
}

/* Zero-Decode Strided 2-Key Causal Epoch Recomposition (Scalar + 8-Wide Super-SIMD Wave):
 * Eliminates Core-0 indirect decode_fn overhead by reading uint32_t (key0, key1) directly
 * from strided event arrays while preserving exact cross-core causal epochs & L1d affinity. */

static inline void ood_rob_execute_causal_pairs(ood_cpu_pool_t *pool, ood_rob_t *rob,
                                                uint64_t total_ops,
                                                const void *key0_base, const void *key1_base,
                                                size_t key_stride,
                                                ood_rob_op_fn op_fn, void *user_arg,
                                                ood_rob_stats_t *out_stats) {
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;
    uint32_t shift = ood_disj_auto_shift_(rob, nt);
    ood_disj_run_common_(pool, rob, total_ops, shift, NULL, key0_base, key1_base, key_stride,
                         op_fn, NULL, user_arg, out_stats);
}

static inline void ood_rob_execute_causal_pairs_wave(ood_cpu_pool_t *pool, ood_rob_t *rob,
                                                     uint64_t total_ops,
                                                     const void *key0_base, const void *key1_base,
                                                     size_t key_stride,
                                                     ood_rob_wave_fn wave_fn, void *user_arg,
                                                     ood_rob_stats_t *out_stats) {
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;
    uint32_t shift = ood_disj_auto_shift_(rob, nt);
    ood_disj_run_common_(pool, rob, total_ops, shift, NULL, key0_base, key1_base, key_stride,
                         NULL, wave_fn, user_arg, out_stats);
}

/* Zero-Collision Owner-Partitioned Event Scheduler (Object-ID mode):
 * Automatically picks a spatial block size (power of 2, up to 64 objects/block)
 * to eliminate 64B cacheline false sharing and maximize intra-cluster locality. */
static inline void ood_rob_execute_disjoint(ood_cpu_pool_t *pool, ood_rob_t *rob, uint64_t total_ops,
                                            ood_rob_decode_fn decode_fn, ood_rob_op_fn op_fn,
                                            void *user_arg, ood_rob_stats_t *out_stats) {
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;
    uint32_t shift = 0u;
    if (rob && nt > 1u && rob->num_objects > nt) {
        uint32_t target = rob->num_objects / (nt * 4u);
        if (target > 64u) target = 64u;
        while ((1u << (shift + 1u)) <= target && shift < 6u) shift++;
        uint32_t cl_objs = (rob->obj_stride > 0u && rob->obj_stride < 64u)
                               ? (uint32_t)((64u + rob->obj_stride - 1u) / rob->obj_stride) : 1u;
        while ((1u << shift) < cl_objs && (rob->num_objects >> (shift + 1u)) >= nt && shift < 6u) {
            shift++;
        }
    }
    ood_rob_execute_disjoint_ex(pool, rob, total_ops, shift, decode_fn, op_fn, user_arg, out_stats);
}

/* Zero-Collision Owner-Partitioned Event Scheduler (64B Cacheline-Address mode):
 * Works on arbitrary pointers via ood_rob_uop_add_addr() / ood_rob_uop_add_range().
 * Because ood_rob_addr_key() hashes 64B cachelines, block_shift=0 gives zero false sharing. */
static inline void ood_rob_execute_disjoint_addr(ood_cpu_pool_t *pool, uint64_t total_ops,
                                                 ood_rob_decode_fn decode_fn, ood_rob_op_fn op_fn,
                                                 void *user_arg, ood_rob_stats_t *out_stats) {
    ood_rob_execute_disjoint_ex(pool, NULL, total_ops, 0u, decode_fn, op_fn, user_arg, out_stats);
}

/* Ultra-Zero-Overhead Single-Owner Event Scheduler (Strided Key Array)
 * + Big-Cache K=8 MLP Prefetch (>L1d) + In-Core Ready-Wave Super-SIMD (`wave_fn`):
 *   - Reads each event's uint32_t owner key directly at `key_base + seq * key_stride`
 *     (zero `decode_fn` callback, zero `ood_rob_uop_t`, zero atomics, zero barriers).
 *   - Scalar mode (`op_fn`): when working set > 32KB L1d, issues K=8 lookahead
 *     prefetches on `rob->objects` to hide L2/L3/DRAM miss latency.
 *   - Super-SIMD Wave mode (`wave_fn`): greedily packs up to 8 consecutive
 *     mutually-distinct-oid owned events into one conflict-free vector wave AND
 *     prefetches the next 8-wide wave in parallel (8-deep DRAM MLP + AVX2/AVX-512!). */
typedef struct {
    ood_rob_t      *rob;
    uint64_t        total_ops;
    const uint8_t  *key_base;
    size_t          key_stride;
    ood_rob_op_fn   op_fn;
    ood_rob_wave_fn wave_fn;
    void           *user_arg;
    uint32_t        nt;
    uint32_t        nt_mask;
    uint32_t        block_shift;
    uint8_t         do_prefetch;
    uint8_t         pf_locality; /* 3 = T0 (L1/L2), 0 = NTA (>L3 streaming) */
} ood_disj_keys_ctx_t;

static void ood_disj_keys_worker(uint32_t wid, uint32_t num_slots, void *vctx) {
    (void)num_slots;
    const ood_disj_keys_ctx_t *dc = (const ood_disj_keys_ctx_t *)vctx;
    ood_rob_ctx_t dctx = {
        .rob = dc->rob, .wbuf = NULL, .pkt = NULL,
        .epoch_base = 0, .prod_ver = 0, .gen = 0,
        .tom_ctx = NULL, .tom_seq = 0,
        .tom_stk = NULL, .tom_top = NULL, .tom_wid = wid, .tom_depth = 0
    };
    const uint8_t *kb          = dc->key_base;
    const size_t   stride      = dc->key_stride;
    const uint64_t total       = dc->total_ops;
    const uint32_t nt          = dc->nt;
    const uint32_t nt_mask     = dc->nt_mask;
    const uint32_t bshift      = dc->block_shift;
    const ood_rob_op_fn op     = dc->op_fn;
    const ood_rob_wave_fn wfn  = dc->wave_fn;
    void *const uarg           = dc->user_arg;
    const uint8_t do_pf        = dc->do_prefetch;
    const uint8_t pf_loc       = dc->pf_locality;
    const uint8_t *objs        = dc->rob ? (const uint8_t *)dc->rob->objects : NULL;
    const size_t   obj_stride  = dc->rob ? dc->rob->obj_stride : 0u;
    const uint32_t num_objs    = dc->rob ? dc->rob->num_objects : 0u;

    uint64_t my_ops[OOD_DISJ_CHUNK_SIZE + 1u];
    uint32_t my_oids[OOD_DISJ_CHUNK_SIZE + 1u];

    for (uint64_t c0 = 0; c0 < total; c0 += OOD_DISJ_CHUNK_SIZE) {
        uint64_t c1 = c0 + OOD_DISJ_CHUNK_SIZE;
        if (c1 > total) c1 = total;
        uint32_t n_my = 0u;
        const uint8_t *p = kb + c0 * stride;

        if (!wfn && !do_pf) {
            if (nt_mask != 0u) {
                for (uint64_t seq = c0; seq < c1; seq++, p += stride) {
                    uint32_t oid;
                    memcpy(&oid, p, sizeof(uint32_t));
                    my_ops[n_my] = seq;
                    n_my += (uint32_t)(((oid >> bshift) & nt_mask) == wid);
                }
            } else {
                for (uint64_t seq = c0; seq < c1; seq++, p += stride) {
                    uint32_t oid;
                    memcpy(&oid, p, sizeof(uint32_t));
                    my_ops[n_my] = seq;
                    n_my += (uint32_t)(((oid >> bshift) % nt) == wid);
                }
            }
            for (uint32_t i = 0u; i < n_my; i++) {
                op(my_ops[i], &dctx, uarg);
            }
            continue;
        }

        if (nt_mask != 0u) {
            for (uint64_t seq = c0; seq < c1; seq++, p += stride) {
                uint32_t oid;
                memcpy(&oid, p, sizeof(uint32_t));
                my_ops[n_my]  = seq;
                my_oids[n_my] = oid;
                n_my += (uint32_t)(((oid >> bshift) & nt_mask) == wid);
            }
        } else {
            for (uint64_t seq = c0; seq < c1; seq++, p += stride) {
                uint32_t oid;
                memcpy(&oid, p, sizeof(uint32_t));
                my_ops[n_my]  = seq;
                my_oids[n_my] = oid;
                n_my += (uint32_t)(((oid >> bshift) % nt) == wid);
            }
        }

        if (wfn) {
            /* In-Core Ready-Wave Super-SIMD + Big-Cache 8-Deep MLP Prefetch */
            if (do_pf && objs) {
                uint32_t init_pf = (n_my < OOD_TOM_WAVE_MAX) ? n_my : OOD_TOM_WAVE_MAX;
                for (uint32_t k = 0u; k < init_pf; k++) {
                    uint32_t id = my_oids[k];
                    if (id < num_objs) {
                        if (pf_loc) __builtin_prefetch(objs + (size_t)id * obj_stride, 1, 3);
                        else        __builtin_prefetch(objs + (size_t)id * obj_stride, 1, 0);
                    }
                }
            }
            uint32_t i = 0u;
            while (i < n_my) {
                uint64_t wseqs[OOD_TOM_WAVE_MAX];
                uint32_t woids[OOD_TOM_WAVE_MAX];
                uint32_t wn = 0u;
                while (i < n_my && wn < OOD_TOM_WAVE_MAX) {
                    uint32_t oid = my_oids[i];
                    bool clash = false;
                    for (uint32_t k = 0u; k < wn; k++) {
                        if (woids[k] == oid) { clash = true; break; }
                    }
                    if (clash) break;
                    wseqs[wn] = my_ops[i];
                    woids[wn] = oid;
                    wn++;
                    i++;
                }
                if (do_pf && objs) {
                    uint32_t pf_end = i + OOD_TOM_WAVE_MAX;
                    if (pf_end > n_my) pf_end = n_my;
                    for (uint32_t k = i; k < pf_end; k++) {
                        uint32_t id = my_oids[k];
                        if (id < num_objs) {
                            if (pf_loc) __builtin_prefetch(objs + (size_t)id * obj_stride, 1, 3);
                            else        __builtin_prefetch(objs + (size_t)id * obj_stride, 1, 0);
                        }
                    }
                }
                wfn(wseqs, wn, &dctx, uarg);
            }
        } else if (do_pf && objs) {
            /* Scalar + Big-Cache K=8 Lookahead Prefetch */
            uint32_t init_pf = (n_my < 8u) ? n_my : 8u;
            for (uint32_t k = 0u; k < init_pf; k++) {
                uint32_t id = my_oids[k];
                if (id < num_objs) {
                    if (pf_loc) __builtin_prefetch(objs + (size_t)id * obj_stride, 1, 3);
                    else        __builtin_prefetch(objs + (size_t)id * obj_stride, 1, 0);
                }
            }
            for (uint32_t i = 0u; i < n_my; i++) {
                if (i + 8u < n_my) {
                    uint32_t id = my_oids[i + 8u];
                    if (id < num_objs) {
                        if (pf_loc) __builtin_prefetch(objs + (size_t)id * obj_stride, 1, 3);
                        else        __builtin_prefetch(objs + (size_t)id * obj_stride, 1, 0);
                    }
                }
                op(my_ops[i], &dctx, uarg);
            }
        } else {
            for (uint32_t i = 0u; i < n_my; i++) {
                op(my_ops[i], &dctx, uarg);
            }
        }
    }
}

static inline void ood_disj_keys_run_(ood_cpu_pool_t *pool, ood_rob_t *rob,
                                      uint64_t total_ops,
                                      const void *key_base, size_t key_stride,
                                      ood_rob_op_fn op_fn, ood_rob_wave_fn wave_fn,
                                      void *user_arg, ood_rob_stats_t *out_stats) {
    if (total_ops == 0u || (!op_fn && !wave_fn)) return;
    ood_rob_ctx_t dctx = {
        .rob = rob, .wbuf = NULL, .pkt = NULL,
        .epoch_base = 0, .prod_ver = 0, .gen = 0,
        .tom_ctx = NULL, .tom_seq = 0,
        .tom_stk = NULL, .tom_top = NULL, .tom_wid = 0, .tom_depth = 0
    };
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;
    if (nt <= 1u || !key_base || key_stride < sizeof(uint32_t) || total_ops < 16u) {
        if (wave_fn) {
            for (uint64_t seq = 0; seq < total_ops; seq++) wave_fn(&seq, 1u, &dctx, user_arg);
        } else {
            if (wave_fn) { for (uint64_t seq = 0; seq < total_ops; seq++) wave_fn(&seq, 1u, &dctx, user_arg); } else { for (uint64_t seq = 0; seq < total_ops; seq++) op_fn(seq, &dctx, user_arg); }
        }
        if (out_stats) {
            out_stats->total_ops          = total_ops;
            out_stats->committed_spec     = total_ops;
            out_stats->squashes           = 0;
            out_stats->squash_rate        = 0.0;
            out_stats->bypassed_to_direct = 1;
        }
        return;
    }

    uint32_t shift = 0u;
    size_t ws_bytes = 0u;
    if (rob && rob->num_objects > nt) {
        ws_bytes = (size_t)rob->num_objects * rob->obj_stride;
        uint32_t target = rob->num_objects / (nt * 4u);
        if (target > 64u) target = 64u;
        while ((1u << (shift + 1u)) <= target && shift < 6u) shift++;
        uint32_t cl_objs = (rob->obj_stride > 0u && rob->obj_stride < 64u)
                               ? (uint32_t)((64u + rob->obj_stride - 1u) / rob->obj_stride) : 1u;
        while ((1u << shift) < cl_objs && (rob->num_objects >> (shift + 1u)) >= nt && shift < 6u) {
            shift++;
        }
    }

    /* Enable Big-Cache K=8 MLP prefetch when working set exceeds 32KB L1d;
     * use T0 (L1/L2) up to 16MB and NTA (>L3 streaming) beyond 32MB. */
    uint8_t do_pf  = (ws_bytes > 32768u) ? 1u : 0u;
    uint8_t pf_loc = (ws_bytes <= (32u * 1024u * 1024u)) ? 3u : 0u;

    ood_disj_keys_ctx_t dc = {
        .rob         = rob,
        .total_ops   = total_ops,
        .key_base    = (const uint8_t *)key_base,
        .key_stride  = key_stride,
        .op_fn       = op_fn,
        .wave_fn     = wave_fn,
        .user_arg    = user_arg,
        .nt          = nt,
        .nt_mask     = ((nt & (nt - 1u)) == 0u) ? (nt - 1u) : 0u,
        .block_shift = shift,
        .do_prefetch = do_pf,
        .pf_locality = pf_loc
    };
    ood_cpu_launch_persistent(pool, ood_disj_keys_worker, &dc);

    if (out_stats) {
        out_stats->total_ops          = total_ops;
        out_stats->committed_spec     = total_ops;
        out_stats->squashes           = 0;
        out_stats->squash_rate        = 0.0;
        out_stats->bypassed_to_direct = 0;
    }
}

static inline void ood_rob_execute_disjoint_keys(ood_cpu_pool_t *pool, ood_rob_t *rob,
                                                 uint64_t total_ops,
                                                 const void *key_base, size_t key_stride,
                                                 ood_rob_op_fn op_fn, void *user_arg,
                                                 ood_rob_stats_t *out_stats) {
    ood_disj_keys_run_(pool, rob, total_ops, key_base, key_stride, op_fn, NULL, user_arg, out_stats);
}

/* Grand Unified Disjoint + Big-Cache K=8 MLP Prefetch + In-Core Ready-Wave Super-SIMD:
 * Combines zero-collision owner partitioning across cores, 8-deep DRAM MLP prefetching,
 * and conflict-free 1..8-wide AVX2/AVX-512 wave dispatch per core! */
static inline void ood_rob_execute_disjoint_keys_wave(ood_cpu_pool_t *pool, ood_rob_t *rob,
                                                      uint64_t total_ops,
                                                      const void *key_base, size_t key_stride,
                                                      ood_rob_wave_fn wave_fn, void *user_arg,
                                                      ood_rob_stats_t *out_stats) {
    ood_disj_keys_run_(pool, rob, total_ops, key_base, key_stride, NULL, wave_fn, user_arg, out_stats);
}

#ifdef __cplusplus
}
#endif
#endif /* LIBOOD_OOD_ROB_H */
