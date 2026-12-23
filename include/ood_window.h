/*
 * libood - Shared-VM Out-of-Order Issue / In-Order Retire Outer-Loop Window
 *
 * Replaces serial fork()+waitpid() outer loops with a zero-copy-page-table,
 * lock-free sliding window inside the parent process's shared address space:
 *   - Issue/Execute (exec_fn)  : Runs out-of-order across all libood worker cores
 *                                into 64B-aligned per-slot buffers (window W).
 *   - Retire/Commit (commit_fn): Runs strictly in-order (0, 1, 2, ..., N-1) on
 *                                Slot 0 (parent thread) as soon as retire_head is ready,
 *                                preserving exact sequential externally-visible order.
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

typedef struct {
    uint32_t window_size;  /* Sliding window depth (rounded up to pow2; 0 = auto 64) */
    size_t   slot_bytes;   /* Per-task result/scratch buffer size in bytes (0 = no buffer) */
} ood_window_opts_t;

typedef struct {
    _Alignas(64) _Atomic uint8_t state; /* 0 = EMPTY, 1 = READY */
} ood_win_slot_t;

typedef struct {
    size_t               total_tasks;
    uint32_t             win_size;
    uint32_t             win_mask;
    size_t               slot_stride;
    ood_win_slot_t      *slots;
    uint8_t             *payloads;
    ood_window_exec_fn   exec_fn;
    ood_window_commit_fn commit_fn;
    void                *user_ctx;

    _Alignas(64) _Atomic size_t issue_cursor;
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
        if (atomic_load_explicit(&ctx->slots[s].state, memory_order_acquire) != 1u) {
            break;
        }
        const void *buf = ctx->payloads ? (const void *)(ctx->payloads + (size_t)s * ctx->slot_stride) : NULL;
        if (ctx->commit_fn) {
            ctx->commit_fn(head, buf, ctx->user_ctx);
        }
        atomic_store_explicit(&ctx->slots[s].state, 0u, memory_order_release);
        head++;
        atomic_store_explicit(&ctx->retire_head, head, memory_order_release);
    }
}

static inline void ood_win_persistent_worker_(uint32_t slot_id, uint32_t num_slots, void *vctx) {
    (void)num_slots;
    ood_win_ctx_t *ctx = (ood_win_ctx_t *)vctx;

    if (slot_id == 0u) {
        /* Slot 0 (parent thread): In-Order Retire Unit + opportunistic worker */
        uint32_t idle_spins = 0;
        while (atomic_load_explicit(&ctx->retire_head, memory_order_relaxed) < ctx->total_tasks) {
            ood_win_drain_retire_(ctx);
            if (atomic_load_explicit(&ctx->retire_head, memory_order_relaxed) >= ctx->total_tasks) {
                break;
            }
            size_t idx = 0;
            int rc = ood_win_try_claim_(ctx, &idx);
            if (rc == 1) {
                idle_spins = 0;
                uint32_t s = (uint32_t)(idx & (size_t)ctx->win_mask);
                void *buf = ctx->payloads ? (void *)(ctx->payloads + (size_t)s * ctx->slot_stride) : NULL;
                ctx->exec_fn(0u, idx, buf, ctx->user_ctx);
                atomic_store_explicit(&ctx->slots[s].state, 1u, memory_order_release);
            } else {
                if (++idle_spins > 2048u) {
                    sched_yield();
                    idle_spins = 0;
                } else {
                    ood_win_pause_();
                }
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
            void *buf = ctx->payloads ? (void *)(ctx->payloads + (size_t)s * ctx->slot_stride) : NULL;
            ctx->exec_fn(slot_id, idx, buf, ctx->user_ctx);
            atomic_store_explicit(&ctx->slots[s].state, 1u, memory_order_release);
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
    size_t stride = req_bytes ? ((req_bytes + 63u) & ~(size_t)63u) : 0;
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u;

    /* Single-thread / single-task zero-overhead fast path */
    if (!pool || nt <= 1u || total_tasks <= 1u) {
        uint8_t *buf = NULL;
        if (stride > 0) {
            buf = (uint8_t *)aligned_alloc(64, stride);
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

    size_t ctx_bytes = (sizeof(ood_win_ctx_t) + 63u) & ~(size_t)63u;
    ood_win_ctx_t *ctx = (ood_win_ctx_t *)aligned_alloc(64, ctx_bytes);
    if (!ctx) return OOD_ERR_NOMEM;
    memset(ctx, 0, ctx_bytes);

    size_t slots_bytes = ((size_t)w * sizeof(ood_win_slot_t) + 63u) & ~(size_t)63u;
    ctx->slots = (ood_win_slot_t *)aligned_alloc(64, slots_bytes);
    if (!ctx->slots) { free(ctx); return OOD_ERR_NOMEM; }
    memset(ctx->slots, 0, slots_bytes);

    if (stride > 0) {
        size_t pay_bytes = (size_t)w * stride;
        ctx->payloads = (uint8_t *)aligned_alloc(64, pay_bytes);
        if (!ctx->payloads) { free(ctx->slots); free(ctx); return OOD_ERR_NOMEM; }
    }

    ctx->total_tasks = total_tasks;
    ctx->win_size    = w;
    ctx->win_mask    = w - 1u;
    ctx->slot_stride = stride;
    ctx->exec_fn     = exec_fn;
    ctx->commit_fn   = commit_fn;
    ctx->user_ctx    = user_ctx;
    atomic_init(&ctx->issue_cursor, 0u);
    atomic_init(&ctx->retire_head, 0u);

    ood_status_t st = ood_cpu_launch_persistent(pool, ood_win_persistent_worker_, ctx);

    free(ctx->payloads);
    free(ctx->slots);
    free(ctx);
    return st;
}

#ifdef __cplusplus
}
#endif

#endif /* LIBOOD_OOD_WINDOW_H */
