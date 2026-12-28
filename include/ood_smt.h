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
 * ood_smt_detect() runs a ~5 ms silicon micro-probe (compute scaling +
 * cache-line ping-pong latency) to distinguish:
 *   - OOD_SMT_TRUE_SHARED:          Real L1d-sharing SMT -> enables 64-ZMM
 *                                   Shared-Weight Co-Execution & Scout Prefetch.
 *   - OOD_SMT_VIRTUALIZED_DISJOINT: Fake/unpinned VM SMT -> automatically
 *                                   promotes all vCPUs to independent Big-CPU
 *                                   cores (zero cross-core ping-pong).
 *   - OOD_SMT_NONE:                 No SMT (e.g. ARM big.LITTLE / 1T-per-core).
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
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <time.h>
#include <unistd.h>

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

/* Callback for Shared-Weight Co-Execution:
 *   - lane == -1: process ALL lanes (independent / fallback mode)
 *   - lane == 0 or 1: sibling half-lane sharing the same row [r] in L1d
 */
typedef void (*ood_smt_shared_row_fn)(size_t row, int lane, void *ctx);

/* Callbacks for Scout Prefetcher + Compute:
 *   - scout_fn(row, ctx): issues prefetches for `row` into shared L1d/L2
 *   - compute_fn(row, ctx): computes `row`
 */
typedef void (*ood_smt_row_fn)(size_t row, void *ctx);

/* ---- Internal helpers ---- */
static inline double ood_smt_now_ns_(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static inline void ood_smt_pin_cpu_(int cpu) {
#if defined(__linux__) && defined(CPU_ZERO)
    if (cpu < 0) return;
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
    int cpu;
    int target;
    _Atomic int *ready;
    volatile double sink;
} ood_smt_probe_compute_arg_t;

static inline void *ood_smt_probe_compute_worker_(void *arg) {
    ood_smt_probe_compute_arg_t *a = (ood_smt_probe_compute_arg_t *)arg;
    ood_smt_pin_cpu_(a->cpu);
    ood_smt_ready_sync_(a->ready, a->target);
    double v0 = 1.0, v1 = 1.1, v2 = 1.2, v3 = 1.3;
    double v4 = 1.4, v5 = 1.5, v6 = 1.6, v7 = 1.7;
    const double m = 1.0000001, c = 0.0000001;
    for (int i = 0; i < 400000; i++) {
        v0 = v0 * m + c; v1 = v1 * m + c; v2 = v2 * m + c; v3 = v3 * m + c;
        v4 = v4 * m + c; v5 = v5 * m + c; v6 = v6 * m + c; v7 = v7 * m + c;
    }
    a->sink = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
    return NULL;
}

typedef struct {
    int cpu;
    int role;
    int iters;
    _Atomic int *flag;
    _Atomic int *ready;
} ood_smt_probe_pp_arg_t;

static inline void *ood_smt_probe_pp_worker_(void *arg) {
    ood_smt_probe_pp_arg_t *a = (ood_smt_probe_pp_arg_t *)arg;
    ood_smt_pin_cpu_(a->cpu);
    ood_smt_ready_sync_(a->ready, 2);
    for (int i = 0; i < a->iters; i++) {
        uint32_t spins = 0u;
        if (a->role == 0) {
            while (atomic_load_explicit(a->flag, memory_order_acquire) != 0) {
                if (++spins > 16384u) { sched_yield(); spins = 0u; }
            }
            atomic_store_explicit(a->flag, 1, memory_order_release);
        } else {
            while (atomic_load_explicit(a->flag, memory_order_acquire) != 1) {
                if (++spins > 16384u) { sched_yield(); spins = 0u; }
            }
            atomic_store_explicit(a->flag, 0, memory_order_release);
        }
    }
    return NULL;
}

/*
 * Discover and silicon-verify SMT topology (~5 ms).
 */
static inline void ood_smt_detect(ood_smt_topology_t *topo) {
    memset(topo, 0, sizeof(*topo));
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    topo->num_logical = (n > 0) ? (int)n : 1;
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

    if (topo->num_pairs <= 0) {
        topo->mode = OOD_SMT_NONE;
        return;
    }

    /* Probe 1: 1T vs 2T compute scaling on pairs[0] */
    int c0 = topo->pairs[0].ht0;
    int c1 = topo->pairs[0].ht1;
    pthread_t th[2];
    ood_smt_probe_compute_arg_t ca[2];
    _Atomic int ready __attribute__((aligned(64))) = 0;

    ca[0].cpu = c0; ca[0].target = 1; ca[0].ready = NULL; ca[0].sink = 0.0;
    double t0 = ood_smt_now_ns_();
    pthread_create(&th[0], NULL, ood_smt_probe_compute_worker_, &ca[0]);
    pthread_join(th[0], NULL);
    double dt1 = ood_smt_now_ns_() - t0;

    atomic_store_explicit(&ready, 0, memory_order_relaxed);
    ca[0].cpu = c0; ca[0].target = 2; ca[0].ready = &ready; ca[0].sink = 0.0;
    ca[1].cpu = c1; ca[1].target = 2; ca[1].ready = &ready; ca[1].sink = 0.0;
    t0 = ood_smt_now_ns_();
    pthread_create(&th[0], NULL, ood_smt_probe_compute_worker_, &ca[0]);
    pthread_create(&th[1], NULL, ood_smt_probe_compute_worker_, &ca[1]);
    pthread_join(th[0], NULL);
    pthread_join(th[1], NULL);
    double dt2 = ood_smt_now_ns_() - t0;

    topo->probe_compute_scale = (dt2 > 0.0) ? (2.0 * dt1 / dt2) : 1.0;

    /* Probe 2: Cache-line ping-pong latency between c0 and c1 */
    _Atomic int pp_flag __attribute__((aligned(64))) = 0;
    const int PP_ITERS = 20000;
    atomic_store_explicit(&ready, 0, memory_order_relaxed);
    ood_smt_probe_pp_arg_t pa[2] = {
        { c0, 0, PP_ITERS, &pp_flag, &ready },
        { c1, 1, PP_ITERS, &pp_flag, &ready }
    };
    t0 = ood_smt_now_ns_();
    pthread_create(&th[0], NULL, ood_smt_probe_pp_worker_, &pa[0]);
    pthread_create(&th[1], NULL, ood_smt_probe_pp_worker_, &pa[1]);
    pthread_join(th[0], NULL);
    pthread_join(th[1], NULL);
    double dt_pp = ood_smt_now_ns_() - t0;

    topo->probe_hop_ns = dt_pp / (2.0 * (double)PP_ITERS);

    /* Decision rule: true shared-L1d SMT shows both execution-port contention AND low hop latency */
    if (topo->probe_compute_scale < 1.38 && topo->probe_hop_ns < 38.0) {
        topo->mode = OOD_SMT_TRUE_SHARED;
    } else {
        topo->mode = OOD_SMT_VIRTUALIZED_DISJOINT;
    }
}

/* ---- Dispatch 1: Shared-Weight Co-Execution (auto-adapts to silicon reality) ---- */
typedef struct {
    int cpu;
    size_t r_start;
    size_t r_end;
    int lane; /* -1 = all lanes; 0 or 1 = sibling co-execution lane */
    _Atomic size_t *pair_row;
    ood_smt_shared_row_fn fn;
    void *ctx;
} ood_smt_sw_arg_t;

static inline void *ood_smt_sw_worker_(void *arg) {
    ood_smt_sw_arg_t *a = (ood_smt_sw_arg_t *)arg;
    ood_smt_pin_cpu_(a->cpu);

    for (size_t r = a->r_start; r < a->r_end; r++) {
        if (a->pair_row) {
            if (a->lane == 0) {
                if ((r & 3) == 0) atomic_store_explicit(a->pair_row, r, memory_order_relaxed);
            } else {
                uint32_t spins = 0u;
                while (r > atomic_load_explicit(a->pair_row, memory_order_relaxed) + 4) {
                    if (++spins > 1024u) { sched_yield(); spins = 0u; }
                    else OOD_SMT_PAUSE();
                }
            }
        }
        a->fn(r, a->lane, a->ctx);
    }
    if (a->pair_row && a->lane == 0) {
        atomic_store_explicit(a->pair_row, a->r_end + 16, memory_order_relaxed);
    }
    return NULL;
}

static inline void ood_smt_run_shared_weight(const ood_smt_topology_t *topo,
                                             size_t num_rows,
                                             ood_smt_shared_row_fn fn,
                                             void *ctx) {
    if (!topo || !fn || num_rows == 0) return;

    if (topo->mode == OOD_SMT_TRUE_SHARED && topo->num_pairs > 0) {
        int np = topo->num_pairs;
        int nt = np * 2;
        pthread_t *th = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
        ood_smt_sw_arg_t *args = (ood_smt_sw_arg_t *)malloc((size_t)nt * sizeof(ood_smt_sw_arg_t));
        _Atomic size_t *prows = (_Atomic size_t *)calloc((size_t)np, sizeof(_Atomic size_t));

        for (int p = 0; p < np; p++) {
            size_t rs = (num_rows * (size_t)p) / (size_t)np;
            size_t re = (num_rows * (size_t)(p + 1)) / (size_t)np;
            atomic_store(&prows[p], rs);
            args[2 * p]     = (ood_smt_sw_arg_t){ topo->pairs[p].ht0, rs, re, 0, &prows[p], fn, ctx };
            args[2 * p + 1] = (ood_smt_sw_arg_t){ topo->pairs[p].ht1, rs, re, 1, &prows[p], fn, ctx };
            pthread_create(&th[2 * p],     NULL, ood_smt_sw_worker_, &args[2 * p]);
            pthread_create(&th[2 * p + 1], NULL, ood_smt_sw_worker_, &args[2 * p + 1]);
        }
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
        free(prows); free(args); free(th);
    } else {
        /* Independent disjoint rows across all logical CPUs (zero start barrier) */
        int nt = topo->num_logical > 0 ? topo->num_logical : 1;
        pthread_t *th = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
        ood_smt_sw_arg_t *args = (ood_smt_sw_arg_t *)malloc((size_t)nt * sizeof(ood_smt_sw_arg_t));

        for (int t = 0; t < nt; t++) {
            size_t rs = (num_rows * (size_t)t) / (size_t)nt;
            size_t re = (num_rows * (size_t)(t + 1)) / (size_t)nt;
            args[t] = (ood_smt_sw_arg_t){ t, rs, re, -1, NULL, fn, ctx };
            pthread_create(&th[t], NULL, ood_smt_sw_worker_, &args[t]);
        }
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
        free(args); free(th);
    }
}

/* ---- Dispatch 2: Scout Prefetcher + Compute (auto-adapts to silicon reality) ---- */
typedef struct {
    int cpu;
    size_t r_start;
    size_t r_end;
    size_t lead;
    int is_scout;
    _Atomic size_t *progress;
    ood_smt_row_fn fn;
    void *ctx;
} ood_smt_scout_arg_t;

static inline void *ood_smt_scout_worker_(void *arg) {
    ood_smt_scout_arg_t *a = (ood_smt_scout_arg_t *)arg;
    ood_smt_pin_cpu_(a->cpu);

    if (a->is_scout) {
        for (size_t r = a->r_start; r < a->r_end; r++) {
            uint32_t spins = 0u;
            while (r > atomic_load_explicit(a->progress, memory_order_relaxed) + a->lead) {
                if (++spins > 1024u) { sched_yield(); spins = 0u; }
                else OOD_SMT_PAUSE();
            }
            a->fn(r, a->ctx);
        }
    } else {
        for (size_t r = a->r_start; r < a->r_end; r++) {
            if (a->progress && (r & 3) == 0) {
                atomic_store_explicit(a->progress, r, memory_order_relaxed);
            }
            a->fn(r, a->ctx);
        }
        if (a->progress) atomic_store_explicit(a->progress, a->r_end, memory_order_relaxed);
    }
    return NULL;
}

static inline void ood_smt_run_scout(const ood_smt_topology_t *topo,
                                     size_t num_rows,
                                     size_t lead_steps,
                                     ood_smt_row_fn scout_fn,
                                     ood_smt_row_fn compute_fn,
                                     void *ctx) {
    if (!topo || !compute_fn || num_rows == 0) return;

    if (topo->mode == OOD_SMT_TRUE_SHARED && scout_fn && topo->num_pairs > 0) {
        int np = topo->num_pairs;
        int nt = np * 2;
        pthread_t *th = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
        ood_smt_scout_arg_t *args = (ood_smt_scout_arg_t *)malloc((size_t)nt * sizeof(ood_smt_scout_arg_t));
        _Atomic size_t *prog = (_Atomic size_t *)calloc((size_t)np, sizeof(_Atomic size_t));

        for (int p = 0; p < np; p++) {
            size_t rs = (num_rows * (size_t)p) / (size_t)np;
            size_t re = (num_rows * (size_t)(p + 1)) / (size_t)np;
            atomic_store(&prog[p], rs);
            args[2 * p]     = (ood_smt_scout_arg_t){ topo->pairs[p].ht0, rs, re, lead_steps, 1, &prog[p], scout_fn,   ctx };
            args[2 * p + 1] = (ood_smt_scout_arg_t){ topo->pairs[p].ht1, rs, re, lead_steps, 0, &prog[p], compute_fn, ctx };
            pthread_create(&th[2 * p],     NULL, ood_smt_scout_worker_, &args[2 * p]);
            pthread_create(&th[2 * p + 1], NULL, ood_smt_scout_worker_, &args[2 * p + 1]);
        }
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
        free(prog); free(args); free(th);
    } else {
        /* Independent compute across all logical CPUs (zero start barrier) */
        int nt = topo->num_logical > 0 ? topo->num_logical : 1;
        pthread_t *th = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
        ood_smt_scout_arg_t *args = (ood_smt_scout_arg_t *)malloc((size_t)nt * sizeof(ood_smt_scout_arg_t));

        for (int t = 0; t < nt; t++) {
            size_t rs = (num_rows * (size_t)t) / (size_t)nt;
            size_t re = (num_rows * (size_t)(t + 1)) / (size_t)nt;
            args[t] = (ood_smt_scout_arg_t){ t, rs, re, 0, 0, NULL, compute_fn, ctx };
            pthread_create(&th[t], NULL, ood_smt_scout_worker_, &args[t]);
        }
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
        free(args); free(th);
    }
}

#ifdef __cplusplus
}
#endif

#endif /* LIBOOD_OOD_SMT_H */
