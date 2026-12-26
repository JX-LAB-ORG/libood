/*
 * libood - Shared-VM Out-of-Order Issue / In-Order Retire Outer-Loop Window
 *          with Same-Cacheline Piggybacked Causal-Order Cache (Zero-Batching)
 *
 * Replaces serial fork()+waitpid() outer loops and cold cross-core handoffs with
 * a zero-copy-page-table, lock-free sliding window inside the parent address space:
 *   - Same-Cacheline Capsule   : Slot state + inline payload (<= 56B) share ONE 64B
 *                                cacheline so result/causal data rides the exact same
 *                                MESI coherence transfer as the ready flag (zero batching,
 *                                zero second cacheline miss).
 *   - Issue/Execute (exec_fn)  : Runs out-of-order across all libood worker cores.
 *   - Retire/Commit (commit_fn): Runs strictly in-order (0, 1, 2, ..., N-1) on Slot 0,
 *                                prioritizing retire drain whenever window occupancy >= 50%
 *                                to eliminate Head-of-Line worker stalls.
 *   - Causal Piggyback (ood_window_run_causal):
 *                                Piggybacks hot causal-order state directly into each
 *                                dispatch slot (same 64B cacheline as the issue/ready flag)
 *                                with zero batching stall and zero DRAM round-trip.
 */
#ifndef LIBOOD_OOD_WINDOW_H
#define LIBOOD_OOD_WINDOW_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <sched.h>
#include "ood_cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*ood_window_exec_fn)(uint32_t worker_id, size_t task_idx, void *slot_buf, void *user_ctx);
typedef void (*ood_window_commit_fn)(size_t task_idx, const void *slot_buf, void *user_ctx);

/*
 * Causal-piggyback callback:
 *   - `causal_in`  : Hot causal state piggybacked directly in the dispatch cacheline
 *                    (produced by `prepare_fn` on dispatch or forwarded from prior task).
 *   - `slot_out`   : Output buffer in the same cacheline capsule for in-order commit.
 */
typedef void (*ood_window_prepare_fn)(size_t task_idx, void *causal_out, void *user_ctx);
typedef void (*ood_window_causal_exec_fn)(uint32_t worker_id, size_t task_idx,
                                          const void *causal_in, void *slot_out, void *user_ctx);

typedef struct {
    uint32_t window_size;  /* Sliding window depth (rounded up to pow2; 0 = auto 64) */
    size_t   slot_bytes;   /* Per-task result/scratch buffer size in bytes (0 = no buffer) */
} ood_window_opts_t;

#define OOD_WIN_INLINE_BYTES 56u
#define OOD_WIN_CAUSAL_INLINE_BYTES 48u

/*
 * Unified 64B-aligned slot header:
 *   - When `slot_bytes <= 56` (fast path): state + payload fit in ONE 64B cacheline.
 *   - When `slot_bytes > 56` : slots are allocated with contiguous 64B-aligned `slot_stride`
 *     so the header and payload are adjacent in memory (L2 spatial prefetcher pulls both).
 */
typedef struct {
    _Alignas(64) _Atomic uint8_t state; /* 0 = EMPTY, 1 = ISSUED (causal), 2 = READY */
    uint8_t                      flags;
    uint16_t                     reserved;
    uint32_t                     causal_gen;
    uint8_t                      data[OOD_WIN_INLINE_BYTES];
} ood_win_slot_t;

typedef struct {
    size_t                    total_tasks;
    uint32_t                  win_size;
    uint32_t                  win_mask;
    size_t                    slot_stride;   /* Byte stride per slot (>= 64, multiple of 64) */
    size_t                    causal_offset; /* Offset of causal_in inside slot (when causal mode) */
    size_t                    out_offset;    /* Offset of slot_out inside slot */
    uint8_t                  *slot_arena;    /* Contiguous 64B-aligned [win_size * slot_stride] */
    ood_window_exec_fn        exec_fn;
    ood_window_commit_fn      commit_fn;
    ood_window_prepare_fn     prepare_fn;
    ood_window_causal_exec_fn causal_exec_fn;
    void                     *user_ctx;

    _Alignas(64) _Atomic size_t issue_cursor;
    _Alignas(64) _Atomic size_t claim_cursor;
    _Alignas(64) _Atomic size_t retire_head;
} ood_win_ctx_t;

static inline void ood_win_pause_(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    sched_yield();
#endif
}

static inline ood_win_slot_t *ood_win_slot_ptr_(ood_win_ctx_t *ctx, uint32_t s) {
    return (ood_win_slot_t *)(ctx->slot_arena + (size_t)s * ctx->slot_stride);
}

static inline void *ood_win_out_ptr_(ood_win_ctx_t *ctx, uint32_t s) {
    if (ctx->out_offset == 0) return NULL;
    return (void *)(ctx->slot_arena + (size_t)s * ctx->slot_stride + ctx->out_offset);
}

static inline void *ood_win_causal_ptr_(ood_win_ctx_t *ctx, uint32_t s) {
    if (ctx->causal_offset == 0) return NULL;
    return (void *)(ctx->slot_arena + (size_t)s * ctx->slot_stride + ctx->causal_offset);
}

static inline int ood_win_try_claim_(ood_win_ctx_t *ctx, size_t *out_idx) {
    size_t cur = atomic_load_explicit(&ctx->issue_cursor, memory_order_relaxed);
    for (;;) {
        if (cur >= ctx->total_tasks) return -1; /* All tasks issued */
        size_t head = atomic_load_explicit(&ctx->retire_head, memory_order_acquire);
        if (cur - head >= (size_t)ctx->win_size) return 0; /* Window full */
        if (atomic_compare_exchange_weak_explicit(
                &ctx->issue_cursor, &cur, cur + 1u,
                memory_order_acq_rel, memory_order_relaxed)) {
            *out_idx = cur;
            return 1;
        }
    }
}

static inline void ood_win_drain_retire_(ood_win_ctx_t *ctx) {
    size_t head = atomic_load_explicit(&ctx->retire_head, memory_order_relaxed);
    while (head < ctx->total_tasks) {
        uint32_t s = (uint32_t)(head & (size_t)ctx->win_mask);
        ood_win_slot_t *slot = ood_win_slot_ptr_(ctx, s);
        if (atomic_load_explicit(&slot->state, memory_order_acquire) != 2u) {
            break;
        }
        const void *buf = ood_win_out_ptr_(ctx, s);
        if (ctx->commit_fn) {
            ctx->commit_fn(head, buf, ctx->user_ctx);
        }
        atomic_store_explicit(&slot->state, 0u, memory_order_release);
        head++;
        atomic_store_explicit(&ctx->retire_head, head, memory_order_release);
    }
}

static inline void ood_win_persistent_worker_(uint32_t slot_id, uint32_t num_slots, void *vctx) {
    ood_win_ctx_t *ctx = (ood_win_ctx_t *)vctx;

    if (slot_id == 0u) {
        /* Slot 0 (parent thread): In-Order Retire Unit + HoL-safe opportunistic worker.
         * Prioritize draining retire_head whenever window occupancy >= win_size/2
         * so other workers are never stalled waiting for Slot 0 to finish a heavy task. */
        uint32_t idle_spins = 0;
        const size_t half_win = (size_t)(ctx->win_size >> 1);
        while (atomic_load_explicit(&ctx->retire_head, memory_order_relaxed) < ctx->total_tasks) {
            ood_win_drain_retire_(ctx);
            size_t head = atomic_load_explicit(&ctx->retire_head, memory_order_relaxed);
            if (head >= ctx->total_tasks) break;

            size_t issued = atomic_load_explicit(&ctx->issue_cursor, memory_order_relaxed);
            bool allow_exec = (num_slots <= 1u) || (issued - head < half_win);
            if (allow_exec) {
                size_t idx = 0;
                int rc = ood_win_try_claim_(ctx, &idx);
                if (rc == 1) {
                    idle_spins = 0;
                    uint32_t s = (uint32_t)(idx & (size_t)ctx->win_mask);
                    ood_win_slot_t *slot = ood_win_slot_ptr_(ctx, s);
                    void *buf = ood_win_out_ptr_(ctx, s);
                    ctx->exec_fn(0u, idx, buf, ctx->user_ctx);
                    atomic_store_explicit(&slot->state, 2u, memory_order_release);
                    continue;
                }
            }
            if (++idle_spins > 2048u) {
                sched_yield();
                idle_spins = 0;
            } else {
                ood_win_pause_();
            }
        }
        return;
    }

    /* Worker slots [1..nt-1]: pure out-of-order issue & execute */
    uint32_t idle_spins = 0;
    for (;;) {
        size_t idx = 0;
        int rc = ood_win_try_claim_(ctx, &idx);
        if (rc < 0) break; /* All tasks issued */
        if (rc == 1) {
            idle_spins = 0;
            uint32_t s = (uint32_t)(idx & (size_t)ctx->win_mask);
            ood_win_slot_t *slot = ood_win_slot_ptr_(ctx, s);
            void *buf = ood_win_out_ptr_(ctx, s);
            ctx->exec_fn(slot_id, idx, buf, ctx->user_ctx);
            atomic_store_explicit(&slot->state, 2u, memory_order_release);
        } else {
            if (++idle_spins > 2048u) {
                sched_yield();
                idle_spins = 0;
            } else {
                ood_win_pause_();
            }
        }
    }
}

/*
 * Causal-Piggyback Worker:
 *   - Slot 0 issues tasks in causal order, piggybacking `prepare_fn` output directly
 *     into the slot's 64B cacheline (`state = 1`, zero batching stall), and drains
 *     completed slots (`state == 2`) strictly in order.
 *   - Workers [1..nt-1] claim issued slots (`state == 1`), read the hot causal state
 *     from the exact same cacheline, execute `causal_exec_fn`, write `slot_out` into
 *     the same capsule, and publish `state = 2`.
 */
static inline void ood_win_causal_worker_(uint32_t slot_id, uint32_t num_slots, void *vctx) {
    ood_win_ctx_t *ctx = (ood_win_ctx_t *)vctx;

    if (slot_id == 0u) {
        size_t next_issue = 0;
        uint32_t idle_spins = 0;
        const size_t half_win = (size_t)(ctx->win_size >> 1);
        /* Keep at least a small lookahead issued so peer workers never starve */
        const size_t refill_burst = (num_slots <= 2u) ? 8u : (size_t)ctx->win_size;

        while (atomic_load_explicit(&ctx->retire_head, memory_order_relaxed) < ctx->total_tasks) {
            bool did_work = false;

            /* 1. Drain any ready completions in strict causal order */
            size_t head_before = atomic_load_explicit(&ctx->retire_head, memory_order_relaxed);
            ood_win_drain_retire_(ctx);
            size_t head = atomic_load_explicit(&ctx->retire_head, memory_order_relaxed);
            if (head != head_before) did_work = true;
            if (head >= ctx->total_tasks) break;

            /* 2. Immediately piggyback causal state into open window slots (zero batching wait) */
            size_t issued_now = 0;
            while (next_issue < ctx->total_tasks &&
                   (next_issue - head) < (size_t)ctx->win_size &&
                   issued_now < refill_burst) {
                uint32_t s = (uint32_t)(next_issue & (size_t)ctx->win_mask);
                ood_win_slot_t *slot = ood_win_slot_ptr_(ctx, s);
                if (atomic_load_explicit(&slot->state, memory_order_acquire) != 0u) break;
                void *cin = ood_win_causal_ptr_(ctx, s);
                if (ctx->prepare_fn && cin) {
                    ctx->prepare_fn(next_issue, cin, ctx->user_ctx);
                }
                slot->causal_gen = (uint32_t)next_issue;
                /* Release state=1: causal_in rides the exact same 64B cacheline to the worker */
                atomic_store_explicit(&slot->state, 1u, memory_order_release);
                next_issue++;
                atomic_store_explicit(&ctx->issue_cursor, next_issue, memory_order_release);
                issued_now++;
                did_work = true;
            }

            /* 3. Opportunistically execute one issued slot so Slot 0's core is never wasted
             *    (critical on 2-4 core CPUs while still avoiding HoL retire blocking). */
            bool allow_exec = (num_slots <= 2u) || (next_issue == ctx->total_tasks) ||
                              ((next_issue - head) < half_win);
            if (allow_exec) {
                size_t cur = atomic_load_explicit(&ctx->claim_cursor, memory_order_relaxed);
                if (cur < next_issue &&
                    atomic_compare_exchange_strong_explicit(
                        &ctx->claim_cursor, &cur, cur + 1u,
                        memory_order_acq_rel, memory_order_relaxed)) {
                    uint32_t s = (uint32_t)(cur & (size_t)ctx->win_mask);
                    ood_win_slot_t *slot = ood_win_slot_ptr_(ctx, s);
                    const void *cin = ood_win_causal_ptr_(ctx, s);
                    void *sout      = ood_win_out_ptr_(ctx, s);
                    ctx->causal_exec_fn(0u, cur, cin, sout, ctx->user_ctx);
                    atomic_store_explicit(&slot->state, 2u, memory_order_release);
                    did_work = true;
                }
            }

            if (!did_work) {
                if (++idle_spins > 512u) {
                    sched_yield();
                    idle_spins = 0;
                } else {
                    ood_win_pause_();
                }
            } else {
                idle_spins = 0;
            }
        }
        return;
    }

    uint32_t idle_spins = 0;
    for (;;) {
        size_t cur = atomic_load_explicit(&ctx->claim_cursor, memory_order_relaxed);
        if (cur >= ctx->total_tasks) break;
        size_t issued = atomic_load_explicit(&ctx->issue_cursor, memory_order_acquire);
        if (cur >= issued) {
            if (++idle_spins > 512u) {
                sched_yield();
                idle_spins = 0;
            } else {
                ood_win_pause_();
            }
            continue;
        }
        if (atomic_compare_exchange_weak_explicit(
                &ctx->claim_cursor, &cur, cur + 1u,
                memory_order_acq_rel, memory_order_relaxed)) {
            idle_spins = 0;
            uint32_t s = (uint32_t)(cur & (size_t)ctx->win_mask);
            ood_win_slot_t *slot = ood_win_slot_ptr_(ctx, s);
            /* issue_cursor release already published causal_in & state=1 */
            const void *cin = ood_win_causal_ptr_(ctx, s);
            void *sout      = ood_win_out_ptr_(ctx, s);
            ctx->causal_exec_fn(slot_id, cur, cin, sout, ctx->user_ctx);
            atomic_store_explicit(&slot->state, 2u, memory_order_release);
        }
    }
}

static inline ood_status_t ood_window_run(
    ood_cpu_pool_t          *pool,
    size_t                   total_tasks,
    const ood_window_opts_t *opts,
    ood_window_exec_fn       exec_fn,
    ood_window_commit_fn     commit_fn,
    void                    *user_ctx
) {
    if (!exec_fn) return OOD_ERR_INVALID_ARG;
    if (total_tasks == 0) return OOD_OK;

    size_t req_bytes = opts ? opts->slot_bytes : 0;
    size_t out_align = req_bytes ? ((req_bytes + 63u) & ~(size_t)63u) : 0;
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;

    /* Single-thread / single-task zero-overhead fast path */
    if (!pool || nt <= 1u || total_tasks <= 1u) {
        uint8_t *buf = NULL;
        if (out_align > 0) {
            buf = (uint8_t *)aligned_alloc(64, out_align);
            if (!buf) return OOD_ERR_NOMEM;
        }
        for (size_t i = 0; i < total_tasks; i++) {
            exec_fn(0u, i, buf, user_ctx);
            if (commit_fn) commit_fn(i, buf, user_ctx);
        }
        free(buf);
        return OOD_OK;
    }

    uint32_t req_w = (opts && opts->window_size > 0) ? opts->window_size : 64u;
    if (req_w < nt * 4u) req_w = nt * 4u;
    if (req_w > 4096u) req_w = 4096u;
    uint32_t w = 8u;
    while (w < req_w) w <<= 1;

    /* Same-cacheline capsule layout:
     *   - req_bytes == 0        : 64B slot header only
     *   - req_bytes <= 56       : inline inside the 64B header (offset 8) => 1 cacheline!
     *   - req_bytes > 56        : header (64B) + contiguous 64B-aligned payload */
    size_t out_offset = 0;
    size_t slot_stride = sizeof(ood_win_slot_t); /* 64B */
    if (req_bytes > 0 && req_bytes <= OOD_WIN_INLINE_BYTES) {
        out_offset = offsetof(ood_win_slot_t, data);
    } else if (req_bytes > OOD_WIN_INLINE_BYTES) {
        out_offset = sizeof(ood_win_slot_t);
        slot_stride = sizeof(ood_win_slot_t) + out_align;
    }

    size_t ctx_bytes = (sizeof(ood_win_ctx_t) + 63u) & ~(size_t)63u;
    ood_win_ctx_t *ctx = (ood_win_ctx_t *)aligned_alloc(64, ctx_bytes);
    if (!ctx) return OOD_ERR_NOMEM;
    memset(ctx, 0, ctx_bytes);

    size_t arena_bytes = (size_t)w * slot_stride;
    ctx->slot_arena = (uint8_t *)aligned_alloc(64, arena_bytes);
    if (!ctx->slot_arena) { free(ctx); return OOD_ERR_NOMEM; }
    memset(ctx->slot_arena, 0, arena_bytes);

    ctx->total_tasks = total_tasks;
    ctx->win_size    = w;
    ctx->win_mask    = w - 1u;
    ctx->slot_stride = slot_stride;
    ctx->out_offset  = out_offset;
    ctx->exec_fn     = exec_fn;
    ctx->commit_fn   = commit_fn;
    ctx->user_ctx    = user_ctx;
    atomic_init(&ctx->issue_cursor, 0u);
    atomic_init(&ctx->claim_cursor, 0u);
    atomic_init(&ctx->retire_head, 0u);

    ood_status_t st = ood_cpu_launch_persistent(pool, ood_win_persistent_worker_, ctx);

    free(ctx->slot_arena);
    free(ctx);
    return st;
}

static inline ood_status_t ood_window_run_causal(
    ood_cpu_pool_t           *pool,
    size_t                    total_tasks,
    const ood_window_opts_t  *opts,
    size_t                    causal_bytes,
    ood_window_prepare_fn     prepare_fn,
    ood_window_causal_exec_fn exec_fn,
    ood_window_commit_fn      commit_fn,
    void                     *user_ctx
) {
    if (!exec_fn) return OOD_ERR_INVALID_ARG;
    if (total_tasks == 0) return OOD_OK;

    size_t out_bytes = opts ? opts->slot_bytes : 0;
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;

    /* Single-thread / single-task zero-overhead fast path */
    if (!pool || nt <= 1u || total_tasks <= 1u) {
        size_t c_al = causal_bytes ? ((causal_bytes + 63u) & ~(size_t)63u) : 0;
        size_t o_al = out_bytes ? ((out_bytes + 63u) & ~(size_t)63u) : 0;
        uint8_t *cbuf = c_al ? (uint8_t *)aligned_alloc(64, c_al) : NULL;
        uint8_t *obuf = o_al ? (uint8_t *)aligned_alloc(64, o_al) : NULL;
        if ((c_al && !cbuf) || (o_al && !obuf)) { free(cbuf); free(obuf); return OOD_ERR_NOMEM; }
        for (size_t i = 0; i < total_tasks; i++) {
            if (prepare_fn && cbuf) prepare_fn(i, cbuf, user_ctx);
            exec_fn(0u, i, cbuf, obuf, user_ctx);
            if (commit_fn) commit_fn(i, obuf, user_ctx);
        }
        free(cbuf);
        free(obuf);
        return OOD_OK;
    }

    uint32_t req_w = (opts && opts->window_size > 0) ? opts->window_size : 64u;
    if (req_w < nt * 4u) req_w = nt * 4u;
    if (req_w > 4096u) req_w = 4096u;
    uint32_t w = 8u;
    while (w < req_w) w <<= 1;

    /* Pack state + causal_in + slot_out into ONE 64B cacheline whenever they fit! */
    size_t causal_offset = 0;
    size_t out_offset    = 0;
    size_t slot_stride   = sizeof(ood_win_slot_t); /* 64B */
    size_t c_8 = (causal_bytes + 7u) & ~(size_t)7u;
    size_t o_8 = (out_bytes + 7u) & ~(size_t)7u;

    if (c_8 + o_8 <= OOD_WIN_INLINE_BYTES) {
        if (causal_bytes > 0) causal_offset = offsetof(ood_win_slot_t, data);
        if (out_bytes > 0)    out_offset    = offsetof(ood_win_slot_t, data) + c_8;
    } else {
        size_t pos = sizeof(ood_win_slot_t);
        if (causal_bytes > 0) {
            if (causal_bytes <= OOD_WIN_INLINE_BYTES) {
                causal_offset = offsetof(ood_win_slot_t, data);
            } else {
                causal_offset = pos;
                pos += (causal_bytes + 63u) & ~(size_t)63u;
            }
        }
        if (out_bytes > 0) {
            out_offset = pos;
            pos += (out_bytes + 63u) & ~(size_t)63u;
        }
        slot_stride = pos;
    }

    size_t ctx_bytes = (sizeof(ood_win_ctx_t) + 63u) & ~(size_t)63u;
    ood_win_ctx_t *ctx = (ood_win_ctx_t *)aligned_alloc(64, ctx_bytes);
    if (!ctx) return OOD_ERR_NOMEM;
    memset(ctx, 0, ctx_bytes);

    size_t arena_bytes = (size_t)w * slot_stride;
    ctx->slot_arena = (uint8_t *)aligned_alloc(64, arena_bytes);
    if (!ctx->slot_arena) { free(ctx); return OOD_ERR_NOMEM; }
    memset(ctx->slot_arena, 0, arena_bytes);

    ctx->total_tasks    = total_tasks;
    ctx->win_size       = w;
    ctx->win_mask       = w - 1u;
    ctx->slot_stride    = slot_stride;
    ctx->causal_offset  = causal_offset;
    ctx->out_offset     = out_offset;
    ctx->prepare_fn     = prepare_fn;
    ctx->causal_exec_fn = exec_fn;
    ctx->commit_fn      = commit_fn;
    ctx->user_ctx       = user_ctx;
    atomic_init(&ctx->issue_cursor, 0u);
    atomic_init(&ctx->claim_cursor, 0u);
    atomic_init(&ctx->retire_head, 0u);

    ood_status_t st = ood_cpu_launch_persistent(pool, ood_win_causal_worker_, ctx);

    free(ctx->slot_arena);
    free(ctx);
    return st;
}

#ifdef __cplusplus
}
#endif

#endif /* LIBOOD_OOD_WINDOW_H */
