/*
 * libood - ood_smt.h: Silicon-Verified SMT ("Big-CPU" Hyper-Threading Fusion)
 *
 * Key insight proven on bare-metal & cloud VMs:
 *   Never trust /sys/devices/system/cpu/.../thread_siblings_list blindly!
 *   Cloud hypervisors (KVM/Xen/Firecracker) frequently expose fake 2-way SMT
 *   pairs in guest sysfs while scheduling vCPUs onto separate physical cores
 *   (100-150 ns apart). Running an L1d-ring DAE or Scout thread across fake
 *   siblings causes 10-15x catastrophic cross-core cache-line bouncing.
 *
 * All silicon probes and SMT co-execution dispatches run directly on the
 * unified process-wide Big-CPU pool (`ood_cpu_global()`) — zero pthread_create,
 * zero pthread_join, zero pthread_barrier.
 */
#ifndef LIBOOD_OOD_SMT_H
#define LIBOOD_OOD_SMT_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
#include <stdatomic.h>
#include <time.h>
#include <unistd.h>
#include "ood_cpu.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define OOD_SMT_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define OOD_SMT_PAUSE() __asm__ volatile("yield" ::: "memory")
#else
#define OOD_SMT_PAUSE() ((void)0)
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define OOD_SMT_MAX_PAIRS 128

typedef enum {
    OOD_SMT_NONE                 = 0, /* No sibling pairs reported by OS */
    OOD_SMT_TRUE_SHARED          = 1, /* Verified real SMT sharing L1d & execution ports */
    OOD_SMT_VIRTUALIZED_DISJOINT = 2  /* OS reports SMT, but silicon probe proves separate physical cores */
} ood_smt_mode_t;

typedef struct {
    int ht0;
    int ht1;
} ood_smt_pair_t;

typedef struct {
    ood_smt_mode_t mode;
    int num_logical;
    int num_pairs;
    ood_smt_pair_t pairs[OOD_SMT_MAX_PAIRS];
    double probe_compute_scale; /* GFLOPS(ht0+ht1) / GFLOPS(ht0); real SMT ~1.0-1.25x, separate cores ~1.8-2.0x */
    double probe_hop_ns;        /* One-way cache-line ping-pong latency (ns); real L1d SMT < 30 ns */
} ood_smt_topology_t;

typedef void (*ood_smt_shared_row_fn)(size_t row, int lane, void *ctx);
typedef void (*ood_smt_row_fn)(size_t row, void *ctx);

/* ---- Internal helpers ---- */
static inline double ood_smt_now_ns_(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static inline void ood_smt_pin_cpu_(int cpu) {
#if defined(__linux__) && defined(CPU_ZERO)
    if (cpu < 0 || cpu >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpu;
#endif
}

static inline void ood_smt_ready_sync_(_Atomic int *ready, int target) {
    if (!ready || target <= 1) return;
    atomic_fetch_add_explicit(ready, 1, memory_order_acq_rel);
    uint32_t spins = 0u;
    while (atomic_load_explicit(ready, memory_order_acquire) < target) {
        if (++spins > 1024u) { sched_yield(); spins = 0u; }
        else OOD_SMT_PAUSE();
    }
}

typedef struct {
    int cpus[2];
    int target;
    _Atomic int ready;
    volatile double sink[2];
} ood_smt_probe_compute_ctx_t;

static inline void ood_smt_probe_compute_eu_(uint32_t wid, size_t b, size_t e, void *arg) {
    (void)b; (void)e;
    ood_smt_probe_compute_ctx_t *a = (ood_smt_probe_compute_ctx_t *)arg;
    if (wid >= 2u) return;
#if defined(__linux__) && defined(CPU_ZERO)
    cpu_set_t prev;
    bool has_prev = (sched_getaffinity(0, sizeof(prev), &prev) == 0);
#endif
    ood_smt_pin_cpu_(a->cpus[wid]);
    ood_smt_ready_sync_(&a->ready, a->target);
    double v0 = 1.0, v1 = 1.1, v2 = 1.2, v3 = 1.3;
    double v4 = 1.4, v5 = 1.5, v6 = 1.6, v7 = 1.7;
    const double m = 1.0000001, c = 0.0000001;
    for (int i = 0; i < 400000; i++) {
        v0 = v0 * m + c; v1 = v1 * m + c; v2 = v2 * m + c; v3 = v3 * m + c;
        v4 = v4 * m + c; v5 = v5 * m + c; v6 = v6 * m + c; v7 = v7 * m + c;
    }
    a->sink[wid] = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
#if defined(__linux__) && defined(CPU_ZERO)
    if (has_prev) (void)sched_setaffinity(0, sizeof(prev), &prev);
#endif
}

typedef struct {
    int cpus[2];
    int iters;
    _Alignas(64) _Atomic int flag;
    _Alignas(64) _Atomic int ready;
} ood_smt_probe_pp_ctx_t;

static inline void ood_smt_probe_pp_eu_(uint32_t wid, size_t b, size_t e, void *arg) {
    (void)b; (void)e;
    ood_smt_probe_pp_ctx_t *a = (ood_smt_probe_pp_ctx_t *)arg;
    if (wid >= 2u) return;
#if defined(__linux__) && defined(CPU_ZERO)
    cpu_set_t prev;
    bool has_prev = (sched_getaffinity(0, sizeof(prev), &prev) == 0);
#endif
    ood_smt_pin_cpu_(a->cpus[wid]);
    ood_smt_ready_sync_(&a->ready, 2);
    for (int i = 0; i < a->iters; i++) {
        uint32_t spins = 0u;
        if (wid == 0u) {
            while (atomic_load_explicit(&a->flag, memory_order_acquire) != 0) {
                if (++spins > 16384u) { sched_yield(); spins = 0u; }
            }
            atomic_store_explicit(&a->flag, 1, memory_order_release);
        } else {
            while (atomic_load_explicit(&a->flag, memory_order_acquire) != 1) {
                if (++spins > 16384u) { sched_yield(); spins = 0u; }
            }
            atomic_store_explicit(&a->flag, 0, memory_order_release);
        }
    }
#if defined(__linux__) && defined(CPU_ZERO)
    if (has_prev) (void)sched_setaffinity(0, sizeof(prev), &prev);
#endif
}

/*
 * Discover and silicon-verify SMT topology (~5 ms) using resident Big-CPU EUs.
 */
static inline void ood_smt_detect(ood_smt_topology_t *topo) {
    memset(topo, 0, sizeof(*topo));
    ood_cpu_pool_t *pool = ood_cpu_global();
    uint32_t pool_nt = pool ? ood_cpu_num_threads(pool) : 1u;
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    topo->num_logical = (n > 0) ? (int)n : (int)pool_nt;
    topo->mode = OOD_SMT_NONE;

#if defined(__linux__) && defined(CPU_ZERO)
    int used[256] = {0};
    for (int c = 0; c < topo->num_logical && c < 256 && topo->num_pairs < OOD_SMT_MAX_PAIRS; c++) {
        if (used[c]) continue;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        char buf[64] = {0};
        if (fgets(buf, sizeof(buf), f)) {
            int a = -1, b = -1;
            if (sscanf(buf, "%d-%d", &a, &b) == 2 || sscanf(buf, "%d,%d", &a, &b) == 2) {
                if (a >= 0 && b >= 0 && a != b && a < 256 && b < 256) {
                    topo->pairs[topo->num_pairs].ht0 = a;
                    topo->pairs[topo->num_pairs].ht1 = b;
                    topo->num_pairs++;
                    used[a] = used[b] = 1;
                }
            }
        }
        fclose(f);
    }
#endif

    if (topo->num_pairs <= 0 || !pool || pool_nt < 2u) {
        topo->mode = OOD_SMT_NONE;
        return;
    }

    int c0 = topo->pairs[0].ht0;
    int c1 = topo->pairs[0].ht1;

    /* Probe 1: 1T vs 2T compute scaling on pairs[0] via Big-CPU EUs */
    ood_smt_probe_compute_ctx_t cc;
    cc.cpus[0] = c0; cc.cpus[1] = c1; cc.target = 1;
    atomic_init(&cc.ready, 0);
    cc.sink[0] = cc.sink[1] = 0.0;
    double t0 = ood_smt_now_ns_();
    ood_cpu_parallel_team(pool, 1u, ood_smt_probe_compute_eu_, &cc);
    double dt1 = ood_smt_now_ns_() - t0;

    cc.target = 2;
    atomic_store_explicit(&cc.ready, 0, memory_order_relaxed);
    t0 = ood_smt_now_ns_();
    ood_cpu_parallel_team(pool, 2u, ood_smt_probe_compute_eu_, &cc);
    double dt2 = ood_smt_now_ns_() - t0;

    topo->probe_compute_scale = (dt2 > 0.0) ? (2.0 * dt1 / dt2) : 1.0;

    /* Probe 2: Cache-line ping-pong latency between c0 and c1 via Big-CPU EUs */
    ood_smt_probe_pp_ctx_t pp;
    pp.cpus[0] = c0; pp.cpus[1] = c1; pp.iters = 20000;
    atomic_init(&pp.flag, 0);
    atomic_init(&pp.ready, 0);
    t0 = ood_smt_now_ns_();
    ood_cpu_parallel_team(pool, 2u, ood_smt_probe_pp_eu_, &pp);
    double dt_pp = ood_smt_now_ns_() - t0;

    topo->probe_hop_ns = dt_pp / (2.0 * (double)pp.iters);

    if (topo->probe_compute_scale < 1.38 && topo->probe_hop_ns < 38.0) {
        topo->mode = OOD_SMT_TRUE_SHARED;
    } else {
        topo->mode = OOD_SMT_VIRTUALIZED_DISJOINT;
    }
}

/* ---- Dispatch 1: Shared-Weight Co-Execution (runs on unified Big-CPU EUs) ---- */
typedef struct {
    const ood_smt_topology_t *topo;
    size_t                    num_rows;
    uint32_t                  nt;
    bool                      true_smt;
    _Atomic size_t           *prows;
    ood_smt_shared_row_fn     fn;
    void                     *ctx;
} ood_smt_sw_ctx_t;

static inline void ood_smt_sw_eu_(uint32_t wid, size_t b, size_t e, void *arg) {
    (void)b; (void)e;
    ood_smt_sw_ctx_t *sc = (ood_smt_sw_ctx_t *)arg;
    if (wid >= sc->nt) return;

    if (sc->true_smt) {
        uint32_t np = sc->nt / 2u;
        uint32_t p  = wid / 2u;
        int lane    = (int)(wid & 1u);
        size_t rs   = (sc->num_rows * (size_t)p) / (size_t)np;
        size_t re   = (sc->num_rows * (size_t)(p + 1u)) / (size_t)np;
        _Atomic size_t *prow = &sc->prows[p];
        for (size_t r = rs; r < re; r++) {
            if (lane == 0) {
                if ((r & 3u) == 0u) atomic_store_explicit(prow, r, memory_order_relaxed);
            } else {
                uint32_t spins = 0u;
                while (r > atomic_load_explicit(prow, memory_order_relaxed) + 4u) {
                    if (++spins > 1024u) { sched_yield(); spins = 0u; }
                    else OOD_SMT_PAUSE();
                }
            }
            sc->fn(r, lane, sc->ctx);
        }
        if (lane == 0) {
            atomic_store_explicit(prow, re + 16u, memory_order_relaxed);
        }
    } else {
        size_t rs = (sc->num_rows * (size_t)wid) / (size_t)sc->nt;
        size_t re = (sc->num_rows * (size_t)(wid + 1u)) / (size_t)sc->nt;
        for (size_t r = rs; r < re; r++) {
            sc->fn(r, -1, sc->ctx);
        }
    }
}

static inline void ood_smt_run_shared_weight(const ood_smt_topology_t *topo,
                                             size_t num_rows,
                                             ood_smt_shared_row_fn fn,
                                             void *ctx) {
    if (!topo || !fn || num_rows == 0) return;
    ood_cpu_pool_t *pool = ood_cpu_global();
    uint32_t pool_nt = pool ? ood_cpu_num_threads(pool) : 1u;

    bool use_smt = (topo->mode == OOD_SMT_TRUE_SHARED && topo->num_pairs > 0 && pool_nt >= 2u);
    uint32_t nt = pool_nt;
    _Atomic size_t *prows = NULL;
    if (use_smt) {
        uint32_t np = (uint32_t)topo->num_pairs;
        if (np * 2u > pool_nt) np = pool_nt / 2u;
        nt = np * 2u;
        prows = (_Atomic size_t *)calloc(np, sizeof(_Atomic size_t));
        if (!prows) { use_smt = false; nt = pool_nt; }
        else {
            for (uint32_t p = 0u; p < np; p++) {
                atomic_init(&prows[p], (num_rows * (size_t)p) / (size_t)np);
            }
        }
    }

    ood_smt_sw_ctx_t sc = { topo, num_rows, nt, use_smt, prows, fn, ctx };
    ood_cpu_parallel_team(pool, nt, ood_smt_sw_eu_, &sc);
    free(prows);
}

/* ---- Dispatch 2: Scout Prefetcher + Compute (runs on unified Big-CPU EUs) ---- */
typedef struct {
    const ood_smt_topology_t *topo;
    size_t                    num_rows;
    size_t                    lead;
    uint32_t                  nt;
    bool                      true_smt;
    _Atomic size_t           *prog;
    ood_smt_row_fn            scout_fn;
    ood_smt_row_fn            compute_fn;
    void                     *ctx;
} ood_smt_scout_ctx_t;

static inline void ood_smt_scout_eu_(uint32_t wid, size_t b, size_t e, void *arg) {
    (void)b; (void)e;
    ood_smt_scout_ctx_t *sc = (ood_smt_scout_ctx_t *)arg;
    if (wid >= sc->nt) return;

    if (sc->true_smt) {
        uint32_t np = sc->nt / 2u;
        uint32_t p  = wid / 2u;
        bool is_scout = ((wid & 1u) == 0u);
        size_t rs   = (sc->num_rows * (size_t)p) / (size_t)np;
        size_t re   = (sc->num_rows * (size_t)(p + 1u)) / (size_t)np;
        _Atomic size_t *pr = &sc->prog[p];
        if (is_scout) {
            for (size_t r = rs; r < re; r++) {
                uint32_t spins = 0u;
                while (r > atomic_load_explicit(pr, memory_order_relaxed) + sc->lead) {
                    if (++spins > 1024u) { sched_yield(); spins = 0u; }
                    else OOD_SMT_PAUSE();
                }
                sc->scout_fn(r, sc->ctx);
            }
        } else {
            for (size_t r = rs; r < re; r++) {
                if ((r & 3u) == 0u) atomic_store_explicit(pr, r, memory_order_relaxed);
                sc->compute_fn(r, sc->ctx);
            }
            atomic_store_explicit(pr, re, memory_order_relaxed);
        }
    } else {
        size_t rs = (sc->num_rows * (size_t)wid) / (size_t)sc->nt;
        size_t re = (sc->num_rows * (size_t)(wid + 1u)) / (size_t)sc->nt;
        for (size_t r = rs; r < re; r++) {
            sc->compute_fn(r, sc->ctx);
        }
    }
}

static inline void ood_smt_run_scout(const ood_smt_topology_t *topo,
                                     size_t num_rows,
                                     size_t lead_steps,
                                     ood_smt_row_fn scout_fn,
                                     ood_smt_row_fn compute_fn,
                                     void *ctx) {
    if (!topo || !compute_fn || num_rows == 0) return;
    ood_cpu_pool_t *pool = ood_cpu_global();
    uint32_t pool_nt = pool ? ood_cpu_num_threads(pool) : 1u;

    bool use_smt = (topo->mode == OOD_SMT_TRUE_SHARED && scout_fn && topo->num_pairs > 0 && pool_nt >= 2u);
    uint32_t nt = pool_nt;
    _Atomic size_t *prog = NULL;
    if (use_smt) {
        uint32_t np = (uint32_t)topo->num_pairs;
        if (np * 2u > pool_nt) np = pool_nt / 2u;
        nt = np * 2u;
        prog = (_Atomic size_t *)calloc(np, sizeof(_Atomic size_t));
        if (!prog) { use_smt = false; nt = pool_nt; }
        else {
            for (uint32_t p = 0u; p < np; p++) {
                atomic_init(&prog[p], (num_rows * (size_t)p) / (size_t)np);
            }
        }
    }

    ood_smt_scout_ctx_t sc = { topo, num_rows, lead_steps, nt, use_smt, prog, scout_fn, compute_fn, ctx };
    ood_cpu_parallel_team(pool, nt, ood_smt_scout_eu_, &sc);
    free(prog);
}

#ifdef __cplusplus
}
#endif

#endif /* LIBOOD_OOD_SMT_H */
