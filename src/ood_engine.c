/*
 * libood_engine.so - Standalone Runnable Out-of-Order Execution Engine
 *
 * Dual-mode ELF shared object (inspired by ld-linux.so / libc.so):
 *   1. Direct Launcher Mode:
 *        ./libood_engine.so [--verbose] [--threads=N] <target_binary> [args...]
 *      Resolves itself via /proc/self/exe, injects itself into LD_PRELOAD, and execvp()s
 *      the target binary with zero wrapper scripts and zero recompilation.
 *   2. Interposition Engine Mode (active inside the target process):
 *      Intercepts standard GNU OpenMP (libgomp) parallel regions and dynamic/guided/runtime
 *      loops, replacing global-atomic/mutex loop scheduling with libood's per-core
 *      Chase-Lev lock-free work-stealing deques and persistent spin-adaptive worker pool.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ood.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <spawn.h>
#include <errno.h>
#include <sys/syscall.h>

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdatomic.h>
#include <pthread.h>
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#include <limits.h>
#include <sched.h>
#include <pwd.h>

#if defined(__x86_64__)
const char ood_elf_interp[] __attribute__((section(".interp"), used)) = "/lib64/ld-linux-x86-64.so.2";
#elif defined(__aarch64__)
const char ood_elf_interp[] __attribute__((section(".interp"), used)) = "/lib/ld-linux-aarch64.so.1";
#endif

#if defined(__x86_64__) || defined(__i386__)
#define ENG_PAUSE() __asm__ __volatile__("pause" ::: "memory")
#elif defined(__aarch64__)
#define ENG_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define ENG_PAUSE() sched_yield()
#endif

/* =========================================================================
 * 1. Persistent libood OpenMP Runtime Replacement (Chase-Lev Loop Engine)
 * ========================================================================= */

#define ENG_MAX_THREADS 128

typedef struct {
    long start;
    long end;
} eng_chunk_t;

typedef struct {
    _Alignas(64) _Atomic int64_t top;
    _Alignas(64) _Atomic int64_t bottom;
    _Alignas(64) eng_chunk_t    *buf;
    uint32_t                     cap;
    uint32_t                     mask;
    uint32_t                     rng;
} eng_deque_t;

#define ENG_LOOP_SLOTS   8u
#define ENG_SINGLE_SLOTS 64u
#define ENG_SLOT_READY_BIT (1ULL << 63)

typedef struct {
    _Alignas(64) _Atomic uint64_t state;
    long                          incr;
    bool                          inited;
    eng_deque_t                   deques[ENG_MAX_THREADS];
} eng_loop_slot_t;

typedef struct {
    _Atomic uint64_t region_gen;
    _Atomic uint32_t barrier_count;
    _Atomic uint32_t barrier_sense;
    _Atomic uint64_t single_tag[ENG_SINGLE_SLOTS];
    eng_loop_slot_t  slots[ENG_LOOP_SLOTS];
} eng_loop_state_t;

static ood_cpu_pool_t  *g_pool          = NULL;
static uint32_t         g_max_threads   = 1;
static int              g_verbose       = 0;
static int              g_initialized   = 0;
static pthread_mutex_t  g_crit_mtx      = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t  g_crit_init_mtx = PTHREAD_MUTEX_INITIALIZER;
static eng_loop_state_t g_loop;

static _Atomic uint64_t g_stat_regions  = 0;
static _Atomic uint64_t g_stat_loops    = 0;
static _Atomic uint64_t g_stat_steals   = 0;

typedef struct {
    _Alignas(64) uint32_t nthreads;
    int      in_parallel;
    uint32_t bar_sense;
    uint32_t loop_seq;
    uint32_t single_seq;
    uint32_t cur_loop_slot;
} eng_wctx_t;

static eng_wctx_t g_wctx[ENG_MAX_THREADS];
static _Thread_local int32_t t_eng_wid = -1;

static inline uint32_t eng_current_wid(void) {
    int32_t w = t_eng_wid;
    return (w >= 0 && (uint32_t)w < ENG_MAX_THREADS) ? (uint32_t)w : 0u;
}

static void eng_ensure_init(void);
void ood_engine_preinit(void) {
    eng_ensure_init();
}

static inline uint32_t eng_xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static int eng_deque_init(eng_deque_t *dq, uint32_t cap, uint32_t wid) {
    uint32_t p2 = 256;
    while (p2 < cap && p2 < (1u << 20)) p2 <<= 1;
    dq->buf  = (eng_chunk_t *)aligned_alloc(64, sizeof(eng_chunk_t) * p2);
    if (!dq->buf) {
        dq->cap = 0;
        dq->mask = 0;
        return -1;
    }
    dq->cap  = p2;
    dq->mask = p2 - 1;
    dq->rng  = 0x9E3779B9u ^ (wid * 2654435761u + 1u);
    atomic_init(&dq->top, 0);
    atomic_init(&dq->bottom, 0);
    return 0;
}

static int eng_slot_ensure_deques(eng_loop_slot_t *slot, uint32_t nt) {
    if (slot->inited) return 0;
    for (uint32_t i = 0; i < g_max_threads; i++) {
        if (!slot->deques[i].buf) {
            if (eng_deque_init(&slot->deques[i], 4096, i) != 0) {
                for (uint32_t j = 0; j < i; j++) {
                    free(slot->deques[j].buf);
                    slot->deques[j].buf = NULL;
                }
                return -1;
            }
        }
    }
    (void)nt;
    slot->inited = true;
    return 0;
}

static inline void eng_deque_reset(eng_deque_t *dq) {
    atomic_store_explicit(&dq->top, 0, memory_order_relaxed);
    atomic_store_explicit(&dq->bottom, 0, memory_order_relaxed);
}

static inline void eng_deque_push(eng_deque_t *dq, eng_chunk_t ch) {
    int64_t b = atomic_load_explicit(&dq->bottom, memory_order_relaxed);
    dq->buf[(uint32_t)b & dq->mask] = ch;
    atomic_thread_fence(memory_order_release);
    atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
}

static inline bool eng_deque_pop(eng_deque_t *dq, eng_chunk_t *out) {
    int64_t b = atomic_load_explicit(&dq->bottom, memory_order_relaxed) - 1;
    atomic_store_explicit(&dq->bottom, b, memory_order_relaxed);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t t = atomic_load_explicit(&dq->top, memory_order_relaxed);
    if (t <= b) {
        eng_chunk_t item = dq->buf[(uint32_t)b & dq->mask];
        if (t == b) {
            if (!atomic_compare_exchange_strong_explicit(
                    &dq->top, &t, t + 1, memory_order_seq_cst, memory_order_relaxed)) {
                atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
                return false;
            }
            atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
        }
        *out = item;
        return true;
    }
    atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
    return false;
}

static inline bool eng_deque_steal(eng_deque_t *dq, eng_chunk_t *out) {
    int64_t t = atomic_load_explicit(&dq->top, memory_order_acquire);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t b = atomic_load_explicit(&dq->bottom, memory_order_acquire);
    if (t < b) {
        eng_chunk_t item = dq->buf[(uint32_t)t & dq->mask];
        if (atomic_compare_exchange_strong_explicit(
                &dq->top, &t, t + 1, memory_order_seq_cst, memory_order_relaxed)) {
            *out = item;
            return true;
        }
    }
    return false;
}

static pthread_once_t g_eng_atfork_once = PTHREAD_ONCE_INIT;

static void eng_atfork_child(void) {
    pthread_mutex_init(&g_crit_mtx, NULL);
    pthread_mutex_init(&g_crit_init_mtx, NULL);
    t_eng_wid = -1;
    memset(g_wctx, 0, sizeof(g_wctx));
    atomic_store_explicit(&g_loop.region_gen, 0, memory_order_relaxed);
    atomic_store_explicit(&g_loop.barrier_count, 0, memory_order_relaxed);
    atomic_store_explicit(&g_loop.barrier_sense, 0, memory_order_relaxed);
    for (uint32_t s = 0; s < ENG_SINGLE_SLOTS; s++) {
        atomic_store_explicit(&g_loop.single_tag[s], 0, memory_order_relaxed);
    }
    for (uint32_t s = 0; s < ENG_LOOP_SLOTS; s++) {
        atomic_store_explicit(&g_loop.slots[s].state, 0, memory_order_relaxed);
        if (g_initialized && g_loop.slots[s].inited) {
            for (uint32_t i = 0; i < g_max_threads; i++) {
                if (g_loop.slots[s].deques[i].buf) eng_deque_reset(&g_loop.slots[s].deques[i]);
            }
        }
    }
    /* g_pool itself is fork-safe and retains its MAP_SHARED cross-process core budget */
}

static void eng_register_atfork(void) {
    pthread_atfork(NULL, NULL, eng_atfork_child);
}

static pthread_once_t g_eng_init_once = PTHREAD_ONCE_INIT;

static void eng_init_once_fn(void) {
    pthread_once(&g_eng_atfork_once, eng_register_atfork);
    const char *env_v = getenv("OOD_ENGINE_VERBOSE");
    if (env_v && env_v[0] == '1') g_verbose = 1;

    /* Route OpenMP / Engine directly into the process-wide unified Big-CPU singleton.
     * ood_cpu_global() honors OOD_ENGINE_THREADS / OMP_NUM_THREADS and pins EUs 1:1. */
    g_pool = ood_cpu_global();
    g_max_threads = g_pool ? ood_cpu_num_threads(g_pool) : 1u;
    if (g_max_threads > ENG_MAX_THREADS) g_max_threads = ENG_MAX_THREADS;

    atomic_init(&g_loop.region_gen, 0);
    atomic_init(&g_loop.barrier_count, 0);
    atomic_init(&g_loop.barrier_sense, 0);
    for (uint32_t s = 0; s < ENG_SINGLE_SLOTS; s++) {
        atomic_init(&g_loop.single_tag[s], 0);
    }
    for (uint32_t s = 0; s < ENG_LOOP_SLOTS; s++) {
        atomic_init(&g_loop.slots[s].state, 0);
        g_loop.slots[s].inited = false;
    }
    (void)eng_slot_ensure_deques(&g_loop.slots[0], g_max_threads);
    __atomic_store_n(&g_initialized, 1, __ATOMIC_RELEASE);
}

static void eng_ensure_init(void) {
    if (__builtin_expect(__atomic_load_n(&g_initialized, __ATOMIC_ACQUIRE), 1)) return;
    pthread_once(&g_eng_init_once, eng_init_once_fn);
}

__attribute__((constructor))
static void eng_ctor(void) {
    /* Lazy initialization: short-lived fork+exec children pay zero thread-pool startup/teardown cost. */
    const char *env_v = getenv("OOD_ENGINE_VERBOSE");
    if (env_v && env_v[0] == '1') g_verbose = 1;
}

__attribute__((destructor))
static void eng_dtor(void) {
    if (!g_initialized) return;
    if (g_verbose) {
        fprintf(stderr,
                "[libood_engine v%d.%d.%d] threads=%u | parallel_regions=%llu | chase_lev_loops=%llu | cross_core_steals=%llu\n",
                OOD_VERSION_MAJOR, OOD_VERSION_MINOR, OOD_VERSION_PATCH,
                g_max_threads,
                (unsigned long long)atomic_load(&g_stat_regions),
                (unsigned long long)atomic_load(&g_stat_loops),
                (unsigned long long)atomic_load(&g_stat_steals));
    }
    if (g_pool) { ood_cpu_destroy(g_pool); g_pool = NULL; }
    for (uint32_t s = 0; s < ENG_LOOP_SLOTS; s++) {
        if (!g_loop.slots[s].inited) continue;
        for (uint32_t i = 0; i < g_max_threads; i++) {
            free(g_loop.slots[s].deques[i].buf);
            g_loop.slots[s].deques[i].buf = NULL;
        }
        g_loop.slots[s].inited = false;
    }
    g_initialized = 0;
}

/* --- OpenMP Team Dispatch via libood Persistent Pool --- */

typedef struct {
    void (*fn)(void *);
    void  *data;
    uint32_t nthreads;
    uint32_t init_loop_seq;
} eng_par_ctx_t;

static void eng_par_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)begin; (void)end;
    eng_par_ctx_t *pc = (eng_par_ctx_t *)vctx;
    if (wid >= pc->nthreads) return;
    int32_t prev_wid = t_eng_wid;
    t_eng_wid = (int32_t)wid;
    g_wctx[wid].nthreads      = pc->nthreads;
    g_wctx[wid].in_parallel   = 1;
    g_wctx[wid].bar_sense     = atomic_load_explicit(&g_loop.barrier_sense, memory_order_acquire);
    g_wctx[wid].loop_seq      = pc->init_loop_seq;
    g_wctx[wid].single_seq    = 0;
    g_wctx[wid].cur_loop_slot = 0;
    pc->fn(pc->data);
    g_wctx[wid].in_parallel   = 0;
    g_wctx[wid].nthreads      = 1;
    t_eng_wid = prev_wid;
}

void GOMP_parallel(void (*fn)(void *), void *data, unsigned num_threads, unsigned int flags) {
    (void)flags;
    eng_ensure_init();
    atomic_fetch_add_explicit(&g_stat_regions, 1, memory_order_relaxed);

    uint32_t nt;
    if (num_threads > 0) {
        nt = (num_threads <= g_max_threads) ? num_threads : g_max_threads;
    } else {
        nt = ood_cpu_available_threads(g_pool);
        if (nt > g_max_threads) nt = g_max_threads;
    }
    uint32_t cwid = eng_current_wid();
    if (nt <= 1 || g_wctx[cwid].in_parallel) {
        fn(data);
        return;
    }

    atomic_store_explicit(&g_loop.barrier_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_loop.region_gen, 1, memory_order_release);

    eng_par_ctx_t pc = { .fn = fn, .data = data, .nthreads = nt, .init_loop_seq = 0 };
    ood_cpu_parallel_team(g_pool, nt, eng_par_worker, &pc);
}

void GOMP_barrier(void) {
    uint32_t wid = eng_current_wid();
    uint32_t nt = g_wctx[wid].nthreads;
    if (nt <= 1) return;
    uint32_t my_sense = g_wctx[wid].bar_sense ^ 1u;
    g_wctx[wid].bar_sense = my_sense;
    if (atomic_fetch_add_explicit(&g_loop.barrier_count, 1, memory_order_acq_rel) == nt - 1u) {
        atomic_store_explicit(&g_loop.barrier_count, 0, memory_order_relaxed);
        atomic_store_explicit(&g_loop.barrier_sense, my_sense, memory_order_release);
    } else {
        uint32_t bspin = 0u;
        while (atomic_load_explicit(&g_loop.barrier_sense, memory_order_acquire) != my_sense) {
            if (++bspin < 2048u) ENG_PAUSE();
            else { sched_yield(); bspin = 0u; }
        }
    }
}

void GOMP_critical_start(void) { pthread_mutex_lock(&g_crit_mtx); }
void GOMP_critical_end(void)   { pthread_mutex_unlock(&g_crit_mtx); }

static pthread_mutex_t *eng_named_crit_get(void **pptr) {
    if (!pptr) return &g_crit_mtx;
    pthread_mutex_t *m = (pthread_mutex_t *)__atomic_load_n(pptr, __ATOMIC_ACQUIRE);
    if (__builtin_expect(m != NULL, 1)) return m;
    pthread_mutex_lock(&g_crit_init_mtx);
    m = (pthread_mutex_t *)*pptr;
    if (!m) {
        m = (pthread_mutex_t *)calloc(1, sizeof(pthread_mutex_t));
        if (m) {
            pthread_mutex_init(m, NULL);
            __atomic_store_n(pptr, m, __ATOMIC_RELEASE);
        }
    }
    pthread_mutex_unlock(&g_crit_init_mtx);
    return m ? m : &g_crit_mtx;
}

void GOMP_critical_name_start(void **pptr) { pthread_mutex_lock(eng_named_crit_get(pptr)); }
void GOMP_critical_name_end(void **pptr)   { pthread_mutex_unlock(eng_named_crit_get(pptr)); }

bool GOMP_single_start(void) {
    uint32_t wid = eng_current_wid();
    uint32_t nt  = g_wctx[wid].nthreads;
    if (nt <= 1) return true;
    uint32_t seq = g_wctx[wid].single_seq++;
    uint64_t rgen = atomic_load_explicit(&g_loop.region_gen, memory_order_acquire);
    uint64_t tag  = (rgen << 24) | (uint64_t)(seq + 1u);
    return atomic_exchange_explicit(&g_loop.single_tag[seq & (ENG_SINGLE_SLOTS - 1u)],
                                    tag, memory_order_acq_rel) != tag;
}

int omp_get_thread_num(void)  { return (int)eng_current_wid(); }
ood_cpu_pool_t *ood_engine_shared_pool(void) { eng_ensure_init(); return g_pool; }

int omp_get_num_threads(void) { uint32_t w = eng_current_wid(); return (int)(g_wctx[w].nthreads ? g_wctx[w].nthreads : 1u); }
int omp_get_max_threads(void) { eng_ensure_init(); return (int)g_max_threads; }
int omp_in_parallel(void)     { return g_wctx[eng_current_wid()].in_parallel; }
void omp_set_num_threads(int n) {
    eng_ensure_init();
    if (n > 0 && (uint32_t)n <= ood_cpu_num_threads(g_pool)) g_max_threads = (uint32_t)n;
}

/* --- Chase-Lev Lock-Free Loop Distributor (Replaces libgomp Global Atomic Contention) --- */

static bool eng_loop_next_common(long *istart, long *iend) {
    uint32_t wid = eng_current_wid();
    uint32_t nt  = g_wctx[wid].nthreads ? g_wctx[wid].nthreads : 1u;
    uint32_t sidx = g_wctx[wid].cur_loop_slot & (ENG_LOOP_SLOTS - 1u);
    eng_loop_slot_t *slot = &g_loop.slots[sidx];
    if (!slot->inited || !slot->deques[wid].buf) return false;
    eng_chunk_t ch;

    /* 1. Zero-contention local LIFO pop */
    if (eng_deque_pop(&slot->deques[wid], &ch)) {
        *istart = ch.start;
        *iend   = ch.end;
        return true;
    }

    /* 2. Local deque dry -> FIFO steal from peer workers */
    if (nt > 1) {
        uint32_t start = eng_xorshift32(&slot->deques[wid].rng) % nt;
        for (uint32_t i = 0; i < nt; i++) {
            uint32_t victim = (start + i) % nt;
            if (victim == wid) continue;
            if (eng_deque_steal(&slot->deques[victim], &ch)) {
                atomic_fetch_add_explicit(&g_stat_steals, 1, memory_order_relaxed);
                *istart = ch.start;
                *iend   = ch.end;
                return true;
            }
        }
    }
    return false;
}

static void eng_partition_loop_deques(eng_loop_slot_t *slot, uint32_t nt, long start, long end, long incr, long chunk_size) {
    atomic_fetch_add_explicit(&g_stat_loops, 1, memory_order_relaxed);
    if (eng_slot_ensure_deques(slot, nt) != 0) return;
    slot->incr = incr;
    for (uint32_t i = 0; i < nt; i++) eng_deque_reset(&slot->deques[i]);
    if (incr == 0) return;

    long total_iters = 0;
    if (incr > 0 && start < end) {
        total_iters = (end - start + incr - 1) / incr;
    } else if (incr < 0 && start > end) {
        long step = -incr;
        total_iters = (start - end + step - 1) / step;
    } else {
        return;
    }

    long cs = (chunk_size > 0) ? chunk_size : 0;
    if (cs == 0) {
        cs = total_iters / (long)(nt * 32u);
        if (cs < 1) cs = 1;
    }
    long max_chunks = (long)nt * (long)(slot->deques[0].cap - 2u);
    if ((total_iters + cs - 1) / cs > max_chunks) {
        cs = (total_iters + max_chunks - 1) / max_chunks;
    }
    long total_chunks = (total_iters + cs - 1) / cs;
    long chunks_per_w = (total_chunks + (long)nt - 1) / (long)nt;
    for (long c = 0; c < total_chunks; c++) {
        uint32_t owner = (uint32_t)(c / chunks_per_w);
        if (owner >= nt) owner = nt - 1u;
        eng_chunk_t ch;
        ch.start = start + c * cs * incr;
        ch.end   = ch.start + cs * incr;
        if (incr > 0) {
            if (ch.end > end) ch.end = end;
        } else {
            if (ch.end < end) ch.end = end;
        }
        eng_deque_push(&slot->deques[owner], ch);
    }
}

static bool eng_loop_start_common(long start, long end, long incr, long chunk_size,
                                  long *istart, long *iend) {
    uint32_t wid = eng_current_wid();
    uint32_t nt  = g_wctx[wid].nthreads ? g_wctx[wid].nthreads : 1u;
    if (nt <= 1) {
        g_wctx[wid].cur_loop_slot = 0;
        if (g_loop.slots[0].inited && g_loop.slots[0].deques[0].buf) {
            eng_deque_reset(&g_loop.slots[0].deques[0]);
        }
        if ((incr > 0 && start >= end) || (incr < 0 && start <= end) || incr == 0) return false;
        *istart = start; *iend = end;
        return true;
    }

    uint32_t seq  = g_wctx[wid].loop_seq++;
    uint32_t sidx = seq & (ENG_LOOP_SLOTS - 1u);
    g_wctx[wid].cur_loop_slot = sidx;
    eng_loop_slot_t *slot = &g_loop.slots[sidx];

    uint64_t rgen       = atomic_load_explicit(&g_loop.region_gen, memory_order_acquire);
    uint64_t want_init  = (rgen << 24) | (uint64_t)(seq + 1u);
    uint64_t want_ready = want_init | ENG_SLOT_READY_BIT;

    /* First thread to reach this loop seq partitions chunks into this slot's Chase-Lev deques */
    for (;;) {
        uint64_t cur = atomic_load_explicit(&slot->state, memory_order_acquire);
        if (cur == want_ready) break;
        if (cur == want_init) {
            ENG_PAUSE();
            continue;
        }
        if (atomic_compare_exchange_strong_explicit(
                &slot->state, &cur, want_init,
                memory_order_acq_rel, memory_order_acquire)) {
            eng_partition_loop_deques(slot, nt, start, end, incr, chunk_size);
            atomic_store_explicit(&slot->state, want_ready, memory_order_release);
            break;
        }
    }

    return eng_loop_next_common(istart, iend);
}

static void eng_parallel_loop_common(void (*fn)(void *), void *data, unsigned num_threads,
                                     long start, long end, long incr, long chunk_size, unsigned flags) {
    (void)flags;
    eng_ensure_init();
    atomic_fetch_add_explicit(&g_stat_regions, 1, memory_order_relaxed);
    uint32_t nt;
    if (num_threads > 0) {
        nt = (num_threads <= g_max_threads) ? num_threads : g_max_threads;
    } else {
        nt = ood_cpu_available_threads(g_pool);
        if (nt > g_max_threads) nt = g_max_threads;
    }
    uint32_t cwid = eng_current_wid();
    if (nt <= 1 || g_wctx[cwid].in_parallel) {
        g_wctx[cwid].cur_loop_slot = 0;
        eng_partition_loop_deques(&g_loop.slots[0], 1, start, end, incr, chunk_size);
        fn(data);
        return;
    }
    uint64_t rgen = atomic_fetch_add_explicit(&g_loop.region_gen, 1, memory_order_acq_rel) + 1u;
    eng_partition_loop_deques(&g_loop.slots[0], nt, start, end, incr, chunk_size);
    atomic_store_explicit(&g_loop.slots[0].state, ((rgen << 24) | 1u) | ENG_SLOT_READY_BIT, memory_order_release);
    atomic_store_explicit(&g_loop.barrier_count, 0, memory_order_relaxed);

    eng_par_ctx_t pc = { .fn = fn, .data = data, .nthreads = nt, .init_loop_seq = 1 };
    ood_cpu_parallel_team(g_pool, nt, eng_par_worker, &pc);
}

void GOMP_parallel_loop_static(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, long cs, unsigned f) {
    eng_parallel_loop_common(fn, d, nt, s, e, i, cs, f);
}
void GOMP_parallel_loop_dynamic(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, long cs, unsigned f) {
    eng_parallel_loop_common(fn, d, nt, s, e, i, cs, f);
}
void GOMP_parallel_loop_nonmonotonic_dynamic(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, long cs, unsigned f) {
    eng_parallel_loop_common(fn, d, nt, s, e, i, cs, f);
}
void GOMP_parallel_loop_guided(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, long cs, unsigned f) {
    eng_parallel_loop_common(fn, d, nt, s, e, i, cs, f);
}
void GOMP_parallel_loop_nonmonotonic_guided(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, long cs, unsigned f) {
    eng_parallel_loop_common(fn, d, nt, s, e, i, cs, f);
}
void GOMP_parallel_loop_runtime(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, unsigned f) {
    eng_parallel_loop_common(fn, d, nt, s, e, i, 0, f);
}
void GOMP_parallel_loop_maybe_nonmonotonic_runtime(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, unsigned f) {
    eng_parallel_loop_common(fn, d, nt, s, e, i, 0, f);
}

bool GOMP_loop_static_start(long s, long e, long incr, long cs, long *is, long *ie) {
    return eng_loop_start_common(s, e, incr, cs, is, ie);
}
bool GOMP_loop_static_next(long *is, long *ie) {
    return eng_loop_next_common(is, ie);
}

bool GOMP_loop_dynamic_start(long s, long e, long incr, long cs, long *is, long *ie) {
    return eng_loop_start_common(s, e, incr, cs, is, ie);
}
bool GOMP_loop_dynamic_next(long *is, long *ie) {
    return eng_loop_next_common(is, ie);
}
bool GOMP_loop_nonmonotonic_dynamic_start(long s, long e, long incr, long cs, long *is, long *ie) {
    return eng_loop_start_common(s, e, incr, cs, is, ie);
}
bool GOMP_loop_nonmonotonic_dynamic_next(long *is, long *ie) {
    return eng_loop_next_common(is, ie);
}
bool GOMP_loop_guided_start(long s, long e, long incr, long cs, long *is, long *ie) {
    return eng_loop_start_common(s, e, incr, cs, is, ie);
}
bool GOMP_loop_guided_next(long *is, long *ie) {
    return eng_loop_next_common(is, ie);
}
bool GOMP_loop_nonmonotonic_guided_start(long s, long e, long incr, long cs, long *is, long *ie) {
    return eng_loop_start_common(s, e, incr, cs, is, ie);
}
bool GOMP_loop_nonmonotonic_guided_next(long *is, long *ie) {
    return eng_loop_next_common(is, ie);
}
bool GOMP_loop_runtime_start(long s, long e, long incr, long *is, long *ie) {
    return eng_loop_start_common(s, e, incr, 0, is, ie);
}
bool GOMP_loop_runtime_next(long *is, long *ie) {
    return eng_loop_next_common(is, ie);
}
bool GOMP_loop_maybe_nonmonotonic_runtime_start(long s, long e, long incr, long *is, long *ie) {
    return eng_loop_start_common(s, e, incr, 0, is, ie);
}
bool GOMP_loop_maybe_nonmonotonic_runtime_next(long *is, long *ie) {
    return eng_loop_next_common(is, ie);
}
void GOMP_loop_end(void)        { GOMP_barrier(); }
void GOMP_loop_end_nowait(void) { /* barrier-free exit */ }

/* =========================================================================
 * 2. Standalone Runnable ELF Entry Point (./libood_engine.so <binary> ...)
 * ========================================================================= */

extern char **environ;
extern void __attribute__((noreturn)) ood_elf_load_and_jump(int target_argc, char **target_argv, char **envp, int verbose);

typedef struct {
    int fd;
} ood_fd_prov_ctx_t;

static ssize_t ood_fd_prov_read(void *vctx, uint64_t off, size_t len, void *dst) {
    ood_fd_prov_ctx_t *fc = (ood_fd_prov_ctx_t *)vctx;
    return pread(fc->fd, dst, len, (off_t)off);
}

static bool ood_find_optional_bin(const char *env_name, const char *bin_name, char *out, size_t out_sz) {
    const char *ev = getenv(env_name);
    if (ev && ev[0] && access(ev, X_OK) == 0) {
        snprintf(out, out_sz, "%s", ev);
        return true;
    }
    char self_dir[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", self_dir, sizeof(self_dir) - 1);
    if (n > 0) {
        self_dir[n] = '\0';
        char *sl = strrchr(self_dir, '/');
        if (sl) {
            *sl = '\0';
            int w = snprintf(out, out_sz, "%s/%s", self_dir, bin_name);
            if (w > 0 && (size_t)w < out_sz && access(out, X_OK) == 0) return true;
        }
    }
    const char *path_env = getenv("PATH");
    if (path_env) {
        char copy[PATH_MAX * 2];
        snprintf(copy, sizeof(copy), "%s", path_env);
        char *saveptr = NULL;
        for (char *dir = strtok_r(copy, ":", &saveptr); dir; dir = strtok_r(NULL, ":", &saveptr)) {
            int w = snprintf(out, out_sz, "%s/%s", dir, bin_name);
            if (w > 0 && (size_t)w < out_sz && access(out, X_OK) == 0) return true;
        }
    }
    return false;
}

static void ood_dispatch_universal(int target_argc, char **target_argv, char **envp, int verbose) {
    const char *target = target_argv[0];
    uint8_t head[16];
    ssize_t hn = 0;
    int fd = open(target, O_RDONLY);
    if (fd >= 0) {
        hn = read(fd, head, sizeof(head));
        if (hn < 0) hn = 0;
        close(fd);
    }
    ood_target_kind_t kind = ood_detect_target_kind(target, head, (size_t)hn);

    if (kind == OOD_TARGET_SOURCE_PY || kind == OOD_TARGET_SOURCE_JS || kind == OOD_TARGET_SOURCE_C) {
        char voxc_bin[PATH_MAX];
        if (!ood_find_optional_bin("OOD_VOXC_BIN", "voxc", voxc_bin, sizeof(voxc_bin))) {
            fprintf(stderr,
                    "[libood_driver] detected %s (%s), optional 'voxc' compiler not found in PATH or OOD_VOXC_BIN.\n"
                    "  Set OOD_VOXC_BIN=/path/to/voxc to enable zero-disk instant native compile+run.\n",
                    ood_target_kind_name(kind), target);
            _exit(127);
        }
        int mfd = (int)syscall(SYS_memfd_create, "ood_voxc_elf", 0u);
        if (mfd < 0) { perror("libood_driver: memfd_create"); _exit(127); }
        char out_path[64];
        snprintf(out_path, sizeof(out_path), "/proc/self/fd/%d", mfd);

        char *spawn_argv[] = { voxc_bin, (char *)"build-elf", (char *)target, out_path, NULL };
        pid_t pid = -1;
        int sp_rc = posix_spawn(&pid, voxc_bin, NULL, NULL, spawn_argv, envp);
        int status = 0;
        pid_t wrc = -1;
        if (sp_rc == 0 && pid >= 0) {
            do {
                wrc = waitpid(pid, &status, 0);
            } while (wrc < 0 && errno == EINTR);
        }
        if (sp_rc != 0 || pid < 0 || wrc != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "[libood_driver] voxc build-elf failed for %s\n", target);
            close(mfd);
            _exit(127);
        }
        struct stat st;
        if (fstat(mfd, &st) != 0 || st.st_size <= 0) { close(mfd); _exit(127); }
        ood_fd_prov_ctx_t fctx = { .fd = mfd };
        ood_page_provider_t prov = {
            .ctx = &fctx,
            .read_at = ood_fd_prov_read,
            .total_size = (uint64_t)st.st_size,
            .virtual_name = target
        };
        ood_elf_exec_stream(&prov, target_argc, target_argv, envp, verbose);
    }

    if (kind == OOD_TARGET_CFS || kind == OOD_TARGET_CPENC) {
        fprintf(stderr,
                "[libood_driver] detected %s container (%s).\n"
                "  Attach a libcfs/cpenc stream provider via ood_elf_exec_stream() or OOD_PLUGIN_DIR.\n",
                ood_target_kind_name(kind), target);
        _exit(127);
    }

    ood_elf_load_and_jump(target_argc, target_argv, envp, verbose);
}



/* =========================================================================
 * Standard System ABI Fulfillment (Zero-Trap, Raw-Syscall Chained Loader & Anon-Memory Ledger)
 *   - execve / posix_spawn : transparently routes ELF64 child launches through libood_engine.so
 *                            when OOD_CHAIN_LOADER=1 (independent VA space, AT_OOD_ABI propagated).
 *   - mmap                 : raw SYS_mmap passthrough + automatic MADV_HUGEPAGE & ledger for >=2MB
 *                            anonymous contiguous mappings (zero dlsym recursion, async-signal-safe).
 * ========================================================================= */
static int ood_sys_is_chainable_elf64(const char *path, const char *self_path) {
    if (!path || !path[0] || !self_path || !self_path[0]) return 0;
    const char *cl = getenv("OOD_CHAIN_LOADER");
    if (!cl || cl[0] != '1') return 0;
    struct stat st_self, st_tgt;
    if (stat(self_path, &st_self) != 0 || stat(path, &st_tgt) != 0) return 0;
    if (!S_ISREG(st_tgt.st_mode)) return 0;
    if (st_self.st_dev == st_tgt.st_dev && st_self.st_ino == st_tgt.st_ino) return 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    uint8_t hdr[5];
    ssize_t r = read(fd, hdr, sizeof(hdr));
    close(fd);
    return (r == 5 && hdr[0] == 0x7Fu && hdr[1] == 'E' && hdr[2] == 'L' &&
            hdr[3] == 'F' && hdr[4] == 2u) ? 1 : 0;
}

int execve(const char *path, char *const argv[], char *const envp[]) {
    const char *self_path = getenv("OOD_ENGINE_SELF_PATH");
    if (ood_sys_is_chainable_elf64(path, self_path)) {
        int argc = 0;
        while (argv[argc] && argc < 252) argc++;
        if (argv[argc] == NULL) {
            char *new_argv[256];
            int idx = 0;
            new_argv[idx++] = (char *)self_path;
            new_argv[idx++] = (char *)path;
            for (int i = 1; i < argc; i++) new_argv[idx++] = argv[i];
            new_argv[idx] = NULL;
            long rc = syscall(SYS_execve, self_path, new_argv, envp);
            if (rc < 0) { errno = (int)(-rc); return -1; }
            return (int)rc;
        }
    }
    long rc = syscall(SYS_execve, path, argv, envp);
    if (rc < 0) { errno = (int)(-rc); return -1; }
    return (int)rc;
}

typedef int (*ood_real_posix_spawn_fn)(pid_t *, const char *,
                                       const posix_spawn_file_actions_t *,
                                       const posix_spawnattr_t *,
                                       char *const[], char *const[]);
static ood_real_posix_spawn_fn g_real_posix_spawn = NULL;

int posix_spawn(pid_t *pid, const char *path,
                const posix_spawn_file_actions_t *file_actions,
                const posix_spawnattr_t *attrp,
                char *const argv[], char *const envp[]) {
    if (!g_real_posix_spawn) {
        g_real_posix_spawn = (ood_real_posix_spawn_fn)dlsym(RTLD_NEXT, "posix_spawn");
        if (!g_real_posix_spawn) return ENOSYS;
    }
    const char *self_path = getenv("OOD_ENGINE_SELF_PATH");
    if (ood_sys_is_chainable_elf64(path, self_path)) {
        int argc = 0;
        while (argv[argc] && argc < 252) argc++;
        if (argv[argc] == NULL) {
            char *new_argv[256];
            int idx = 0;
            new_argv[idx++] = (char *)self_path;
            new_argv[idx++] = (char *)path;
            for (int i = 1; i < argc; i++) new_argv[idx++] = argv[i];
            new_argv[idx] = NULL;
            return g_real_posix_spawn(pid, self_path, file_actions, attrp, new_argv, envp);
        }
    }
    return g_real_posix_spawn(pid, path, file_actions, attrp, argv, envp);
}

void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t offset) {
    long rc = syscall(SYS_mmap, addr, len, prot, flags, fd, offset);
    if ((unsigned long)rc >= (unsigned long)-4095L) {
        errno = (int)(-rc);
        return MAP_FAILED;
    }
    void *p = (void *)rc;
    if ((flags & MAP_ANONYMOUS) && !(flags & MAP_FIXED) && len >= (2u << 20)) {
#ifdef MADV_HUGEPAGE
        (void)madvise(p, len, MADV_HUGEPAGE);
#endif
        ood_abi_record_anon_bytes(len);
    }
    return p;
}

/* Legal / project links shown by --version and --help (same shape as cfs-tool). */
#define OOD_LEGAL_COPYRIGHT "Copyright (C) 2026 JX-LAB-ORG"
#define OOD_LEGAL_LICENSE   "GPL-3.0-only"
#define OOD_LEGAL_WEBSITE   "https://jing-xiu.net"
#define OOD_LEGAL_DOCS      "https://jing-xiu.net/support/docs/libood"
#define OOD_LEGAL_SUPPORT   "https://jing-xiu.net/support"
#define OOD_LEGAL_SOURCE    "https://github.com/JX-LAB-ORG/libood"

static void ood_print_legal(FILE *f) {
    fprintf(f,
        "%s\n"
        "License: %s\n"
        "Web:     %s\n"
        "Docs:    %s\n"
        "Support: %s\n"
        "Source:  %s\n",
        OOD_LEGAL_COPYRIGHT, OOD_LEGAL_LICENSE, OOD_LEGAL_WEBSITE,
        OOD_LEGAL_DOCS, OOD_LEGAL_SUPPORT, OOD_LEGAL_SOURCE);
}

static void __attribute__((used, noreturn)) ood_engine_main(int argc, char **argv) {
    char **envp = &argv[argc + 1];
    int argi = 1;
    int direct_load = 1;
    int verbose_flag = 0;
    int shell_mode = 0;
    while (argi < argc && argv[argi][0] == '-') {
        if (strcmp(argv[argi], "--preload") == 0) {
            direct_load = 0;
            argi++;
        } else if (strcmp(argv[argi], "--load") == 0 || strcmp(argv[argi], "-l") == 0) {
            direct_load = 1;
            argi++;
        } else if (strcmp(argv[argi], "--verbose") == 0 || strcmp(argv[argi], "-v") == 0) {
            verbose_flag = 1;
            setenv("OOD_ENGINE_VERBOSE", "1", 1);
            argi++;
        } else if (strcmp(argv[argi], "--shell") == 0 || strcmp(argv[argi], "-s") == 0) {
            shell_mode = 1;
            argi++;
        } else if (strcmp(argv[argi], "--pin") == 0) {
            setenv("OOD_ENGINE_PIN", "1", 1);
            argi++;
        } else if (strcmp(argv[argi], "--no-pin") == 0) {
            setenv("OOD_ENGINE_PIN", "0", 1);
            argi++;
        } else if (strcmp(argv[argi], "--fakecpu") == 0) {
            setenv("OOD_FAKE_CPU", "1", 1);
            argi++;
        } else if (strncmp(argv[argi], "--fakecpu=", 10) == 0) {
            setenv("OOD_FAKE_CPU", argv[argi] + 10, 1);
            argi++;
        } else if (strcmp(argv[argi], "--raw-cpus") == 0) {
            setenv("OOD_FAKE_CPU", "0", 1);
            argi++;
        } else if (strcmp(argv[argi], "--fakegpu") == 0) {
            setenv("OOD_FAKE_GPU", "1", 1);
            argi++;
        } else if (strncmp(argv[argi], "--fakegpu=", 10) == 0) {
            setenv("OOD_FAKE_GPU", argv[argi] + 10, 1);
            argi++;
        } else if (strncmp(argv[argi], "--gemm=", 7) == 0) {
            setenv("OOD_GEMM_MODE", argv[argi] + 7, 1);
            argi++;
        } else if (strncmp(argv[argi], "--threads=", 10) == 0) {
            setenv("OOD_ENGINE_THREADS", argv[argi] + 10, 1);
            argi++;
        } else if (strcmp(argv[argi], "--vk") == 0) {
            setenv("OOD_VK_SANDBOX", "1", 1);
            argi++;
        } else if (strcmp(argv[argi], "--help") == 0 || strcmp(argv[argi], "-h") == 0) {
            printf("Usage: libood_engine.so [options] <target_binary> [args...]\n"
                   "Options:\n"
                   "  --load, -l          Direct user-space ELF64 loader (default)\n"
                   "  --preload           Fallback LD_PRELOAD execvp launcher\n"
                   "  --shell, -s         Start an interactive libood-accelerated shell\n"
                   "  --threads=N         Set max worker threads\n"
                   "  --pin / --no-pin    Enable or disable SMT core pinning\n"
                   "  --fakecpu[=N]       Virtualize reported CPU core count (default: 1 = Big-OoO; 0 = raw)\n"
                   "  --raw-cpus          Expose real physical CPU count to guest (alias for --fakecpu=0)\n"
                   "  --fakegpu[=N]       Virtualize GPU/BLAS library discovery\n"
                   "  --gemm=MODE         Set GEMM acceleration mode (0=fp32,1=auto,2=dual_i8,3=q4)\n"
                   "  --verbose, -v       Print engine telemetry on stderr\n"
                   "  --version, -V       Print version, ABI, CPU topology, and license information\n"
                   "  --help, -h          Show this help message\n");
            ood_print_legal(stdout);
            fflush(stdout);
            _exit(0);
        } else if (strcmp(argv[argi], "--version") == 0 || strcmp(argv[argi], "-V") == 0) {
            ood_smt_topology_t topo;
            ood_smt_detect(&topo);
            const char *mstr = (topo.mode == OOD_SMT_TRUE_SHARED) ? "SHARED_L1D" :
                               (topo.mode == OOD_SMT_VIRTUALIZED_DISJOINT) ? "VIRTUALIZED_DISJOINT" : "NONE";
            printf("libood_engine.so v%d.%d.%d (Runnable Chase-Lev OOD Interposition Engine)\n",
                   OOD_VERSION_MAJOR, OOD_VERSION_MINOR, OOD_VERSION_PATCH);
            const ood_abi_v1_t *abi = ood_get_abi_v1();
            char voxc_p[PATH_MAX];
            bool has_voxc = ood_find_optional_bin("OOD_VOXC_BIN", "voxc", voxc_p, sizeof(voxc_p));
            printf("  Ecosystem ABI: v%u (AT_OOD_ABI=0x%x, struct=%u B) | voxc=%s\n",
                   abi->version, (unsigned)AT_OOD_ABI, abi->struct_size, has_voxc ? voxc_p : "optional/not-found");
            printf("  CPU Topology : logical=%d | SMT_mode=%s | hop=%.1f ns\n",
                   topo.num_logical, mstr, topo.probe_hop_ns);
            ood_print_legal(stdout);
            fflush(stdout);
            _exit(0);
        } else if (strcmp(argv[argi], "--") == 0) {
            argi++;
            break;
        } else {
            break;
        }
    }

    if (shell_mode) {
        char self_path[PATH_MAX];
        ssize_t n = readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
        if (n <= 0) {
            perror("libood_engine: readlink(/proc/self/exe)");
            _exit(127);
        }
        self_path[n] = '\0';

        struct passwd *pw = getpwuid(getuid());
        const char *uname = (pw && pw->pw_name && pw->pw_name[0]) ? pw->pw_name : getenv("USER");
        if (!uname || !uname[0]) uname = "user";

        char ps1[256];
        snprintf(ps1, sizeof(ps1), "libood-%s:\\w# ", uname);
        unsetenv("BASH_ENV");
        unsetenv("ENV");
        setenv("PS1", ps1, 1);
        setenv("OOD_ENGINE_SELF", self_path, 1);
        setenv("OOD_SHELL_ACTIVE", "1", 1);
        /* Enable safe default optimizations in shell mode unless explicitly opted out */
        if (!getenv("OOD_ENGINE_PIN")) {
            setenv("OOD_ENGINE_PIN", "1", 1);
        }

        const char *sh = "/bin/bash";
        if (access(sh, X_OK) != 0) {
            const char *env_sh = getenv("SHELL");
            sh = (env_sh && access(env_sh, X_OK) == 0) ? env_sh : "/bin/sh";
        }

        int extra = argc - argi;
        /* If user passed an explicit ELF binary (e.g. --shell /bin/sh -c ...), exec it directly instead of feeding it as a script to bash */
        if (extra > 0 && argv[argi][0] != '-' && access(argv[argi], X_OK) == 0) {
            int fd = open(argv[argi], O_RDONLY);
            if (fd >= 0) {
                unsigned char magic[4] = {0};
                if (read(fd, magic, 4) == 4 &&
                    magic[0] == 0x7f && magic[1] == 'E' && magic[2] == 'L' && magic[3] == 'F') {
                    sh = argv[argi];
                    argi++;
                    extra--;
                }
                close(fd);
            }
        }

        int sh_argc = 0;
        char *sh_argv[1024];
        sh_argv[sh_argc++] = (char *)sh;
        if (strstr(sh, "bash") != NULL) {
            sh_argv[sh_argc++] = (char *)"--norc";
        }
        if (extra == 0 && isatty(0)) {
            sh_argv[sh_argc++] = (char *)"-i";
        }
        for (int i = 0; i < extra && sh_argc < 1023; i++) {
            sh_argv[sh_argc++] = argv[argi + i];
        }
        sh_argv[sh_argc] = NULL;

        if (isatty(2) || verbose_flag) {
            const char *p_env = getenv("OOD_ENGINE_PIN");
            const char *g_env = getenv("OOD_GEMM_MODE");
            const char *t_env = getenv("OOD_ENGINE_THREADS");
            const char *fc_env = getenv("OOD_FAKE_CPU");
            const char *fg_env = getenv("OOD_FAKE_GPU");
            fprintf(stderr,
                    "[libood_shell] active | pin=%s | gemm=%s | threads=%s | fakecpu=%s | fakegpu=%s | AT_OOD_ABI=ON\n"
                    "  prompt='libood-%s:/#' | loader=%s\n",
                    (p_env && p_env[0] == '1') ? "ON" : "OFF",
                    (g_env && g_env[0]) ? g_env : "fp32",
                    (t_env && t_env[0]) ? t_env : "auto",
                    (fc_env && fc_env[0]) ? fc_env : "1",
                    (fg_env && fg_env[0]) ? fg_env : "0",
                    uname, self_path);
            fflush(stderr);
        }

        ood_elf_load_and_jump(sh_argc, sh_argv, environ, verbose_flag);
    }

    if (argi >= argc) {
        fprintf(stderr,
                "libood_engine.so v%d.%d.%d — Runnable Out-of-Order Execution Engine\n"
                "Usage:\n"
                "  %s [--shell] [--verbose] [--pin|--no-pin] [--threads=N] [--fakecpu=N|--raw-cpus] [--fakegpu=N] [--gemm=fp32|dual_i8|i8|q4] [--vk] [--version] [target_binary args...]\n",
                OOD_VERSION_MAJOR, OOD_VERSION_MINOR, OOD_VERSION_PATCH,
                argc > 0 ? argv[0] : "./libood_engine.so");
        _exit(1);
    }

    if (direct_load) {
        (void)envp;
        char self_p[PATH_MAX];
        ssize_t sn = readlink("/proc/self/exe", self_p, sizeof(self_p) - 1);
        if (sn > 0) {
            self_p[sn] = '\0';
            setenv("OOD_ENGINE_SELF_PATH", self_p, 1);
        }
        if (!getenv("OOD_CHAIN_LOADER")) {
            setenv("OOD_CHAIN_LOADER", "1", 1);
        }
        const char *d_env = getenv("OOD_CHAIN_DEPTH");
        int depth = (d_env && d_env[0]) ? atoi(d_env) + 1 : 1;
        char depth_buf[16];
        snprintf(depth_buf, sizeof(depth_buf), "%d", depth);
        setenv("OOD_CHAIN_DEPTH", depth_buf, 1);
        ood_dispatch_universal(argc - argi, &argv[argi], environ, verbose_flag);
    }

    char self_path[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
    if (n <= 0) {
        perror("libood_engine: readlink(/proc/self/exe)");
        _exit(127);
    }
    self_path[n] = '\0';

    const char *old_pre = getenv("LD_PRELOAD");
    char new_pre[PATH_MAX * 2];
    if (old_pre && old_pre[0] != '\0') {
        snprintf(new_pre, sizeof(new_pre), "%s:%s", self_path, old_pre);
    } else {
        snprintf(new_pre, sizeof(new_pre), "%s", self_path);
    }
    setenv("LD_PRELOAD", new_pre, 1);

    execvp(argv[argi], &argv[argi]);
    perror("libood_engine: execvp");
    _exit(127);
}

#if defined(__x86_64__)
__attribute__((naked, noreturn))
void ood_engine_entry(void) {
    __asm__ __volatile__(
        "movq (%rsp), %rdi\n\t"      /* argc */
        "leaq 8(%rsp), %rsi\n\t"     /* argv */
        "andq $-16, %rsp\n\t"        /* 16-byte stack alignment */
        "call ood_engine_main\n\t"
    );
}
#elif defined(__aarch64__)
__asm__(
    ".globl ood_engine_entry\n"
    ".type ood_engine_entry, %function\n"
    "ood_engine_entry:\n"
    "  ldr x0, [sp]\n"
    "  add x1, sp, #8\n"
    "  mov x2, sp\n"
    "  and x2, x2, #-16\n"
    "  mov sp, x2\n"
    "  bl  ood_engine_main\n"
    ".size ood_engine_entry, .-ood_engine_entry\n"
);
#endif

#ifdef OOD_ENGINE_STANDALONE
/* Standalone launcher (`make libood`): a normal main() lets a musl loader run
 * the engine via `ld-musl --library-path <dir> libood ...`, which it cannot do
 * for the custom-entry shared object form.  argv/envp sit on the initial stack
 * exactly as ood_engine_main expects. */
int main(int argc, char **argv) {
    ood_engine_main(argc, argv);
    return 0;
}
#endif
