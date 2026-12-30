/*
 * libood v0.9.5 - Unified "One Big CPU" Out-of-Order Execution Chassis
 *
 * Microarchitecture:
 *   1. Process-Wide Full-CPU Takeover (`ood_cpu_global`):
 *      - Reads `sched_getaffinity` (respecting cgroups/taskset) and pins resident EUs 1:1
 *        onto physical logical cores (no migration jitter when `nt <= n_avail`).
 *   2. Per-EU IDLE/BUSY State Machine (`ood_eu_t`):
 *      - Eliminates whole-pool exclusive dispatch lock: multiple independent submitters
 *        concurrently claim disjoint IDLE EUs with lock-free CAS and stack-local `ood_job_t`
 *        descriptors (zero heap alloc, zero mutex blocking, zero cross-job interference).
 *      - Single-EU async offload (`ood_cpu_try_spawn_eu` / `ood_cpu_wait_eu`) lets TailPipe
 *        and other 2-core pipelines run directly on resident EUs with zero `pthread_create`.
 *   3. Isolated Per-Job Chase-Lev Lock-Free Work-Stealing Deques:
 *      - Worker EU `e` owns `deques[e]`; the job's caller slot 0 exclusively owns
 *        `deques[nt + job.eu_ids[1]]`, guaranteeing 100% collision-free concurrent stealing.
 *   4. Zero-Mutex Dekker Hot-Spin Wake + Per-EU Idle Sleep:
 *      - Only EUs actually claimed for a job wake up; unclaimed EUs remain idle with zero
 *        IPIs and zero cacheline traffic.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "ood.h"

#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#include <sys/types.h>
#include <sys/mman.h>

#if defined(__x86_64__) || defined(__i386__)
#define OOD_CPU_PAUSE() __asm__ __volatile__("pause" ::: "memory")
#elif defined(__aarch64__) || defined(__arm__)
#define OOD_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define OOD_CPU_PAUSE() sched_yield()
#endif

#ifndef OOD_CLUSTER_SIZE
#define OOD_CLUSTER_SIZE 8u
#endif

#define OOD_MAX_EUS 256u

typedef struct {
    size_t begin;
    size_t end;
} ood_chunk_t;

/* Cacheline-aligned Chase-Lev fixed-capacity lock-free work-stealing deque */
typedef struct {
    _Alignas(OOD_CACHELINE_SIZE) _Atomic int64_t top;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic int64_t bottom;
    _Alignas(OOD_CACHELINE_SIZE) ood_chunk_t    *buf;
    uint32_t                                     mask;
    uint32_t                                     cap;
    _Atomic uint64_t                             steal_count;
} ood_deque_t;

/* Stack-local per-dispatch job descriptor (enables concurrent multi-submitter execution) */
typedef struct ood_job {
    ood_range_fn    fn;
    ood_epilogue_fn epilogue;
    void           *ctx;
    size_t          count;
    uint32_t        nt;
    bool            use_steal;
    uint32_t        dq_idx[OOD_MAX_EUS]; /* dq_idx[slot] = index into pool->deques[] */
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint32_t active_workers;
} ood_job_t;

/* Per-EU 64B-aligned resident execution unit slot (IDLE=0 / BUSY=1) */
typedef struct {
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint32_t state;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint64_t epoch;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint32_t sleeping;
    _Alignas(OOD_CACHELINE_SIZE) pthread_mutex_t  wake_mtx;
    pthread_cond_t                                wake_cv;
    ood_job_t                                    *job;
    ood_eu_task_t                                *single_task;
    uint32_t                                      slot_id;
} ood_eu_t;

static int deque_init(ood_deque_t *dq, uint32_t cap) {
    uint32_t p2 = 64;
    while (p2 < cap && p2 < (1u << 24)) p2 <<= 1;
    dq->buf = (ood_chunk_t *)aligned_alloc(OOD_CACHELINE_SIZE, sizeof(ood_chunk_t) * p2);
    if (!dq->buf) return -1;
    dq->cap = p2;
    dq->mask = p2 - 1;
    atomic_init(&dq->top, 0);
    atomic_init(&dq->bottom, 0);
    atomic_init(&dq->steal_count, 0);
    return 0;
}

static void deque_destroy(ood_deque_t *dq) {
    free(dq->buf);
    dq->buf = NULL;
}

static inline void deque_reset(ood_deque_t *dq) {
    atomic_store_explicit(&dq->top, 0, memory_order_relaxed);
    atomic_store_explicit(&dq->bottom, 0, memory_order_relaxed);
}

static inline bool deque_push(ood_deque_t *dq, ood_chunk_t item) {
    int64_t b = atomic_load_explicit(&dq->bottom, memory_order_relaxed);
    int64_t t = atomic_load_explicit(&dq->top, memory_order_acquire);
    if ((uint64_t)(b - t) >= (uint64_t)dq->cap) return false;
    dq->buf[(uint32_t)b & dq->mask] = item;
    atomic_thread_fence(memory_order_release);
    atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
    return true;
}

static inline bool deque_pop(ood_deque_t *dq, ood_chunk_t *out) {
    int64_t b = atomic_load_explicit(&dq->bottom, memory_order_relaxed) - 1;
    atomic_store_explicit(&dq->bottom, b, memory_order_relaxed);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t t = atomic_load_explicit(&dq->top, memory_order_relaxed);
    if (t <= b) {
        ood_chunk_t item = dq->buf[(uint32_t)b & dq->mask];
        if (t == b) {
            if (!atomic_compare_exchange_strong_explicit(
                    &dq->top, &t, t + 1,
                    memory_order_seq_cst, memory_order_relaxed)) {
                atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
                return false;
            }
            atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
        }
        *out = item;
        return true;
    } else {
        atomic_store_explicit(&dq->bottom, b + 1, memory_order_relaxed);
        return false;
    }
}

static inline bool deque_steal(ood_deque_t *dq, ood_chunk_t *out) {
    int64_t t = atomic_load_explicit(&dq->top, memory_order_acquire);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t b = atomic_load_explicit(&dq->bottom, memory_order_acquire);
    if (t < b) {
        ood_chunk_t item = dq->buf[(uint32_t)t & dq->mask];
        if (atomic_compare_exchange_strong_explicit(
                &dq->top, &t, t + 1,
                memory_order_seq_cst, memory_order_relaxed)) {
            *out = item;
            return true;
        }
    }
    return false;
}

/* Cross-process shared core-budget page (inherited across fork() via MAP_SHARED|MAP_ANONYMOUS) */
typedef struct {
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint32_t active_procs;
    uint32_t                                      hw_cores;
} ood_shm_budget_t;

static _Atomic uint64_t g_ood_fork_gen    = 0;
static pthread_once_t   g_ood_atfork_once = PTHREAD_ONCE_INIT;

static void ood_cpu_atfork_child(void) {
    atomic_fetch_add_explicit(&g_ood_fork_gen, 1, memory_order_relaxed);
}

static void ood_cpu_register_atfork(void) {
    pthread_atfork(NULL, NULL, ood_cpu_atfork_child);
}

static _Thread_local ood_cpu_pool_t *t_ood_in_pool = NULL;

static inline void ood_shm_budget_dec(ood_shm_budget_t *b) {
    if (!b) return;
    uint32_t cur = atomic_load_explicit(&b->active_procs, memory_order_relaxed);
    while (cur > 0u) {
        if (atomic_compare_exchange_weak_explicit(
                &b->active_procs, &cur, cur - 1u,
                memory_order_release, memory_order_relaxed)) {
            break;
        }
    }
}

static uint32_t ood_detect_avail_cpus(uint32_t *out_cpus, uint32_t max_cpus) {
    uint32_t found = 0u;
#if defined(__linux__) && defined(CPU_ZERO)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (int c = 0; c < CPU_SETSIZE && found < max_cpus; c++) {
            if (CPU_ISSET(c, &set)) {
                out_cpus[found++] = (uint32_t)c;
            }
        }
    }
#endif
    if (found == 0u) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        uint32_t nt = (n > 0) ? (uint32_t)n : 1u;
        if (nt > max_cpus) nt = max_cpus;
        for (uint32_t i = 0u; i < nt; i++) out_cpus[i] = i;
        found = nt;
    }
    return found;
}

static inline void ood_pin_self_to_cpu(uint32_t cpu) {
#if defined(__linux__) && defined(CPU_ZERO)
    if (cpu >= (uint32_t)CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET((int)cpu, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpu;
#endif
}

struct ood_cpu_pool {
    uint32_t          num_threads;
    uint32_t          alloc_deques;
    uint32_t          spin_iters;
    bool              pin_eus;
    pid_t             owner_pid;
    uint64_t          fork_gen;
    ood_shm_budget_t *shm_budget;
    pthread_t        *threads;
    ood_deque_t      *deques;   /* [0..nt-1]: worker EU deques; [nt..2*nt-1]: exclusive caller-0 deques */
    ood_eu_t         *eus;      /* [0..nt-1]: per-EU IDLE/BUSY state & wake channels */
    uint32_t          cpu_map[OOD_MAX_EUS];

    /* Tiny ~50ns claim lock used ONLY while reserving exact team EU sets (never held during execution) */
    _Alignas(OOD_CACHELINE_SIZE) _Atomic uint32_t team_claim_lock;
    _Alignas(OOD_CACHELINE_SIZE) _Atomic bool     shutdown;

    /* Telemetry */
    _Atomic uint64_t  stat_dispatches;
    _Atomic uint64_t  stat_static_hits;
    _Atomic uint64_t  stat_steal_hits;
    _Atomic uint64_t  stat_steals;
};

typedef struct {
    ood_cpu_pool_t *pool;
    uint32_t        worker_id;
} worker_arg_t;

static inline uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static inline void ood_wake_eu(ood_eu_t *eu) {
    atomic_fetch_add_explicit(&eu->epoch, 1u, memory_order_seq_cst);
    if (atomic_load_explicit(&eu->sleeping, memory_order_seq_cst) > 0u) {
        pthread_mutex_lock(&eu->wake_mtx);
        pthread_cond_signal(&eu->wake_cv);
        pthread_mutex_unlock(&eu->wake_mtx);
    }
}

static void execute_job_slot(ood_cpu_pool_t *pool, ood_job_t *job, uint32_t slot_id) {
    ood_cpu_pool_t *prev_pool = t_ood_in_pool;
    t_ood_in_pool = pool;
    ood_range_fn fn = job->fn;
    void *ctx = job->ctx;
    uint32_t nt = job->nt;

    if (!job->use_steal) {
        size_t n = job->count;
        size_t base = n / nt;
        size_t rem  = n % nt;
        size_t begin = slot_id * base + (slot_id < rem ? slot_id : rem);
        size_t end   = begin + base + (slot_id < rem ? 1 : 0);
        if (begin < end) fn(slot_id, begin, end, ctx);
        if (job->epilogue) job->epilogue(slot_id, ctx);
        t_ood_in_pool = prev_pool;
        return;
    }

    /* Two-Level Topology-Aware Clustered Chase-Lev Work-Stealing over this job's private deques */
    ood_deque_t *my_dq = &pool->deques[job->dq_idx[slot_id]];
    ood_chunk_t ch;
    uint32_t rng = 0x9E3779B9u ^ (slot_id * 2654435761u + 1u);
    uint64_t local_steals = 0;

    while (deque_pop(my_dq, &ch)) {
        fn(slot_id, ch.begin, ch.end, ctx);
    }

    if (nt > 1u) {
        uint32_t my_cl    = slot_id / OOD_CLUSTER_SIZE;
        uint32_t cl_begin = my_cl * OOD_CLUSTER_SIZE;
        uint32_t cl_end   = cl_begin + OOD_CLUSTER_SIZE;
        if (cl_end > nt) cl_end = nt;
        uint32_t cl_len   = cl_end - cl_begin;
        uint32_t active_clusters = (nt + OOD_CLUSTER_SIZE - 1u) / OOD_CLUSTER_SIZE;

        bool found = true;
        while (found) {
            found = false;

            if (cl_len > 1u) {
                uint32_t off = xorshift32(&rng) % cl_len;
                for (uint32_t i = 0; i < cl_len; i++) {
                    uint32_t victim = cl_begin + ((off + i) % cl_len);
                    if (victim == slot_id) continue;
                    if (deque_steal(&pool->deques[job->dq_idx[victim]], &ch)) {
                        local_steals++;
                        fn(slot_id, ch.begin, ch.end, ctx);
                        found = true;
                        break;
                    }
                }
            }
            if (found) continue;

            if (active_clusters > 1u) {
                uint32_t c_start = xorshift32(&rng) % active_clusters;
                for (uint32_t ci = 0; ci < active_clusters && !found; ci++) {
                    uint32_t c = (c_start + ci) % active_clusters;
                    if (c == my_cl) continue;
                    uint32_t cb = c * OOD_CLUSTER_SIZE;
                    uint32_t ce = cb + OOD_CLUSTER_SIZE;
                    if (ce > nt) ce = nt;
                    uint32_t clen = ce - cb;
                    uint32_t off = xorshift32(&rng) % clen;
                    for (uint32_t i = 0; i < clen; i++) {
                        uint32_t victim = cb + ((off + i) % clen);
                        if (deque_steal(&pool->deques[job->dq_idx[victim]], &ch)) {
                            local_steals++;
                            fn(slot_id, ch.begin, ch.end, ctx);
                            found = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    if (local_steals > 0) {
        atomic_fetch_add_explicit(&pool->stat_steals, local_steals, memory_order_relaxed);
    }
    if (job->epilogue) job->epilogue(slot_id, ctx);
    t_ood_in_pool = prev_pool;
}

static void *worker_main(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    ood_cpu_pool_t *pool = wa->pool;
    uint32_t wid = wa->worker_id;
    free(wa);

    /* 1:1 CPU core takeover when not explicitly oversubscribed */
    if (pool->pin_eus && wid < OOD_MAX_EUS) {
        ood_pin_self_to_cpu(pool->cpu_map[wid]);
    }

    ood_eu_t *eu = &pool->eus[wid];
    uint64_t seen_epoch = 0;

    for (;;) {
        uint64_t ep = atomic_load_explicit(&eu->epoch, memory_order_acquire);
        if (ep == seen_epoch) {
            uint32_t spins = 0;
            while (ep == seen_epoch && spins < pool->spin_iters) {
                OOD_CPU_PAUSE();
                ep = atomic_load_explicit(&eu->epoch, memory_order_acquire);
                spins++;
            }
            if (ep == seen_epoch) {
                pthread_mutex_lock(&eu->wake_mtx);
                atomic_fetch_add_explicit(&eu->sleeping, 1u, memory_order_seq_cst);
                while ((ep = atomic_load_explicit(&eu->epoch, memory_order_seq_cst)) == seen_epoch &&
                       !atomic_load_explicit(&pool->shutdown, memory_order_acquire)) {
                    pthread_cond_wait(&eu->wake_cv, &eu->wake_mtx);
                }
                atomic_fetch_sub_explicit(&eu->sleeping, 1u, memory_order_relaxed);
                pthread_mutex_unlock(&eu->wake_mtx);
            }
        }
        if (atomic_load_explicit(&pool->shutdown, memory_order_acquire)) break;
        seen_epoch = ep;

        ood_job_t     *job = eu->job;
        ood_eu_task_t *st  = eu->single_task;
        uint32_t       sid = eu->slot_id;
        eu->job         = NULL;
        eu->single_task = NULL;

        if (st != NULL) {
            ood_cpu_pool_t *prev_pool = t_ood_in_pool;
            t_ood_in_pool = pool;
            st->fn(st->user_ctx);
            t_ood_in_pool = prev_pool;
            /* Return EU to IDLE before waking waiter so next submitter sees EU immediately free */
            atomic_store_explicit(&eu->state, 0u, memory_order_release);
            atomic_store_explicit(&st->done, 1u, memory_order_release);
        } else if (job != NULL) {
            execute_job_slot(pool, job, sid);
            /* Signal completion; caller releases all claimed EUs to IDLE after active_workers==0
             * so no concurrent job can alias this job's stealing deques while any slot is still running. */
            atomic_fetch_sub_explicit(&job->active_workers, 1u, memory_order_release);
        }
    }
    return NULL;
}

static void ood_cpu_reinit_after_fork(ood_cpu_pool_t *pool) {
    pool->owner_pid = getpid();
    pool->fork_gen  = atomic_load_explicit(&g_ood_fork_gen, memory_order_relaxed);
    atomic_init(&pool->team_claim_lock, 0u);
    atomic_init(&pool->shutdown, false);

    for (uint32_t i = 0; i < pool->num_threads; i++) {
        atomic_init(&pool->eus[i].state, 0u);
        atomic_init(&pool->eus[i].epoch, 0u);
        atomic_init(&pool->eus[i].sleeping, 0u);
        pthread_mutex_init(&pool->eus[i].wake_mtx, NULL);
        pthread_cond_init(&pool->eus[i].wake_cv, NULL);
        pool->eus[i].job = NULL;
        pool->eus[i].single_task = NULL;
        pool->eus[i].slot_id = 0;
    }
    for (uint32_t i = 0; i < pool->alloc_deques; i++) {
        deque_reset(&pool->deques[i]);
    }
    if (pool->num_threads > 1 && pool->threads) {
        for (uint32_t i = 1; i < pool->num_threads; i++) {
            worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(worker_arg_t));
            if (!wa) {
                pool->num_threads = i;
                break;
            }
            wa->pool = pool;
            wa->worker_id = i;
            if (pthread_create(&pool->threads[i - 1], NULL, worker_main, wa) != 0) {
                free(wa);
                pool->num_threads = i;
                break;
            }
        }
    }
}

static inline void ood_cpu_ensure_fork_safe(ood_cpu_pool_t *pool) {
    if (__builtin_expect(
            atomic_load_explicit(&g_ood_fork_gen, memory_order_relaxed) != pool->fork_gen, 0)) {
        ood_cpu_reinit_after_fork(pool);
    }
}

/* ---- Process-Wide Unified Big-CPU Singleton (`ood_cpu_global`) ---- */
static ood_cpu_pool_t *g_ood_global_pool = NULL;
static pthread_once_t  g_ood_global_once = PTHREAD_ONCE_INIT;

static void ood_cpu_global_init_fn(void) {
    uint32_t req_t = 0u;
    const char *env_t = getenv("OOD_ENGINE_THREADS");
    if (!env_t) env_t = getenv("OMP_NUM_THREADS");
    if (env_t && atoi(env_t) > 0) req_t = (uint32_t)atoi(env_t);
    ood_cpu_config_t cfg = { .num_threads = req_t, .deque_capacity = 4096, .spin_iters = 4000 };
    ood_cpu_pool_t *p = ood_cpu_create(&cfg);
    __atomic_store_n(&g_ood_global_pool, p, __ATOMIC_RELEASE);
}

ood_cpu_pool_t *ood_cpu_global(void) {
    ood_cpu_pool_t *p = __atomic_load_n(&g_ood_global_pool, __ATOMIC_ACQUIRE);
    if (__builtin_expect(p == NULL, 0)) {
        pthread_once(&g_ood_global_once, ood_cpu_global_init_fn);
        p = __atomic_load_n(&g_ood_global_pool, __ATOMIC_ACQUIRE);
    }
    if (p) ood_cpu_ensure_fork_safe(p);
    return p;
}

static void ood_cpu_destroy_internal(ood_cpu_pool_t *pool) {
    if (!pool) return;
    bool is_owner = (atomic_load_explicit(&g_ood_fork_gen, memory_order_relaxed) == pool->fork_gen &&
                     getpid() == pool->owner_pid);
    if (is_owner) {
        atomic_store_explicit(&pool->shutdown, true, memory_order_seq_cst);
        for (uint32_t i = 1; i < pool->num_threads; i++) {
            ood_eu_t *eu = &pool->eus[i];
            pthread_mutex_lock(&eu->wake_mtx);
            atomic_fetch_add_explicit(&eu->epoch, 1u, memory_order_seq_cst);
            pthread_cond_broadcast(&eu->wake_cv);
            pthread_mutex_unlock(&eu->wake_mtx);
        }
        for (uint32_t i = 1; i < pool->num_threads; i++) {
            pthread_join(pool->threads[i - 1], NULL);
        }
        for (uint32_t i = 0; i < pool->num_threads; i++) {
            pthread_cond_destroy(&pool->eus[i].wake_cv);
            pthread_mutex_destroy(&pool->eus[i].wake_mtx);
        }
    }
    free(pool->threads);
    for (uint32_t i = 0; i < pool->alloc_deques; i++) {
        deque_destroy(&pool->deques[i]);
    }
    free(pool->deques);
    free(pool->eus);
    if (pool->shm_budget) {
        munmap(pool->shm_budget, sizeof(ood_shm_budget_t));
    }
    free(pool);
}

__attribute__((destructor))
static void ood_cpu_global_dtor(void) {
    ood_cpu_pool_t *p = __atomic_exchange_n(&g_ood_global_pool, NULL, __ATOMIC_ACQ_REL);
    if (p) ood_cpu_destroy_internal(p);
}

ood_cpu_pool_t *ood_cpu_create(const ood_cpu_config_t *cfg) {
    pthread_once(&g_ood_atfork_once, ood_cpu_register_atfork);
    uint32_t avail_cpus[OOD_MAX_EUS];
    uint32_t n_avail = ood_detect_avail_cpus(avail_cpus, OOD_MAX_EUS);

    uint32_t nt = (cfg && cfg->num_threads > 0) ? cfg->num_threads : n_avail;
    if (nt == 0u) nt = 1u;
    if (nt > OOD_MAX_EUS) nt = OOD_MAX_EUS;

    uint32_t dq_cap = (cfg && cfg->deque_capacity > 0) ? cfg->deque_capacity : 4096u;
    uint32_t spins  = (cfg && cfg->spin_iters > 0) ? cfg->spin_iters : 4000u;

    size_t pool_bytes = (sizeof(ood_cpu_pool_t) + OOD_CACHELINE_SIZE - 1u) & ~(size_t)(OOD_CACHELINE_SIZE - 1u);
    ood_cpu_pool_t *pool = (ood_cpu_pool_t *)aligned_alloc(OOD_CACHELINE_SIZE, pool_bytes);
    if (!pool) return NULL;
    memset(pool, 0, pool_bytes);

    uint32_t total_dqs = nt * 2u;
    pool->num_threads  = nt;
    pool->alloc_deques = total_dqs;
    pool->spin_iters   = spins;
    pool->pin_eus      = (nt <= n_avail && n_avail >= 2u);
    pool->owner_pid    = getpid();
    pool->fork_gen     = atomic_load_explicit(&g_ood_fork_gen, memory_order_relaxed);
    for (uint32_t i = 0; i < nt; i++) {
        pool->cpu_map[i] = avail_cpus[i % n_avail];
    }

    atomic_init(&pool->team_claim_lock, 0u);
    atomic_init(&pool->shutdown, false);
    atomic_init(&pool->stat_dispatches, 0);
    atomic_init(&pool->stat_static_hits, 0);
    atomic_init(&pool->stat_steal_hits, 0);
    atomic_init(&pool->stat_steals, 0);

    void *shm = mmap(NULL, sizeof(ood_shm_budget_t), PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shm != MAP_FAILED) {
        pool->shm_budget = (ood_shm_budget_t *)shm;
        atomic_init(&pool->shm_budget->active_procs, 0);
        pool->shm_budget->hw_cores = n_avail;
    } else {
        pool->shm_budget = NULL;
    }

    size_t eu_bytes = ((size_t)nt * sizeof(ood_eu_t) + OOD_CACHELINE_SIZE - 1u) & ~(size_t)(OOD_CACHELINE_SIZE - 1u);
    pool->eus = (ood_eu_t *)aligned_alloc(OOD_CACHELINE_SIZE, eu_bytes);
    if (!pool->eus) {
        if (pool->shm_budget) munmap(pool->shm_budget, sizeof(ood_shm_budget_t));
        free(pool);
        return NULL;
    }
    memset(pool->eus, 0, eu_bytes);
    for (uint32_t i = 0; i < nt; i++) {
        atomic_init(&pool->eus[i].state, 0u);
        atomic_init(&pool->eus[i].epoch, 0u);
        atomic_init(&pool->eus[i].sleeping, 0u);
        pthread_mutex_init(&pool->eus[i].wake_mtx, NULL);
        pthread_cond_init(&pool->eus[i].wake_cv, NULL);
    }

    size_t dq_bytes = ((size_t)total_dqs * sizeof(ood_deque_t) + OOD_CACHELINE_SIZE - 1u) & ~(size_t)(OOD_CACHELINE_SIZE - 1u);
    pool->deques = (ood_deque_t *)aligned_alloc(OOD_CACHELINE_SIZE, dq_bytes);
    if (!pool->deques) {
        for (uint32_t i = 0; i < nt; i++) {
            pthread_cond_destroy(&pool->eus[i].wake_cv);
            pthread_mutex_destroy(&pool->eus[i].wake_mtx);
        }
        if (pool->shm_budget) munmap(pool->shm_budget, sizeof(ood_shm_budget_t));
        free(pool->eus);
        free(pool);
        return NULL;
    }
    memset(pool->deques, 0, dq_bytes);
    for (uint32_t i = 0; i < total_dqs; i++) {
        if (deque_init(&pool->deques[i], dq_cap) != 0) {
            for (uint32_t j = 0; j < i; j++) deque_destroy(&pool->deques[j]);
            free(pool->deques);
            for (uint32_t c = 0; c < nt; c++) {
                pthread_cond_destroy(&pool->eus[c].wake_cv);
                pthread_mutex_destroy(&pool->eus[c].wake_mtx);
            }
            if (pool->shm_budget) munmap(pool->shm_budget, sizeof(ood_shm_budget_t));
            free(pool->eus);
            free(pool);
            return NULL;
        }
    }

    if (nt > 1u) {
        pool->threads = (pthread_t *)calloc(nt - 1u, sizeof(pthread_t));
        if (!pool->threads) {
            for (uint32_t i = 0; i < total_dqs; i++) deque_destroy(&pool->deques[i]);
            free(pool->deques);
            for (uint32_t c = 0; c < nt; c++) {
                pthread_cond_destroy(&pool->eus[c].wake_cv);
                pthread_mutex_destroy(&pool->eus[c].wake_mtx);
            }
            if (pool->shm_budget) munmap(pool->shm_budget, sizeof(ood_shm_budget_t));
            free(pool->eus);
            free(pool);
            return NULL;
        }
        for (uint32_t i = 1u; i < nt; i++) {
            worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(worker_arg_t));
            if (!wa) {
                pool->num_threads = i;
                break;
            }
            wa->pool = pool;
            wa->worker_id = i;
            if (pthread_create(&pool->threads[i - 1u], NULL, worker_main, wa) != 0) {
                free(wa);
                pool->num_threads = i;
                break;
            }
        }
    }
    return pool;
}

void ood_cpu_destroy(ood_cpu_pool_t *pool) {
    if (!pool) return;
    /* Never let external callers prematurely destroy the process-wide Big-CPU singleton */
    if (pool == __atomic_load_n(&g_ood_global_pool, __ATOMIC_ACQUIRE)) return;
    ood_cpu_destroy_internal(pool);
}

uint32_t ood_cpu_num_threads(const ood_cpu_pool_t *pool) {
    return pool ? pool->num_threads : 0u;
}

uint32_t ood_cpu_available_threads(const ood_cpu_pool_t *pool) {
    if (!pool || pool->num_threads <= 1u) return pool ? pool->num_threads : 0u;
    if (!pool->shm_budget) return pool->num_threads;
    uint32_t active = atomic_load_explicit(&pool->shm_budget->active_procs, memory_order_relaxed);
    if (active == 0u) return pool->num_threads;
    if (active >= pool->num_threads) return 1u;
    uint32_t nt = pool->num_threads / (active + 1u);
    return nt > 0u ? nt : 1u;
}

/* ---- Single-EU Non-Blocking Async Offload ---- */
bool ood_cpu_try_spawn_eu(
    ood_cpu_pool_t *pool,
    ood_eu_fn       fn,
    void           *user_ctx,
    ood_eu_task_t  *out_task
) {
    if (!pool) pool = ood_cpu_global();
    if (!pool || !fn || !out_task || pool->num_threads <= 1u) return false;
    ood_cpu_ensure_fork_safe(pool);

    for (uint32_t i = 1u; i < pool->num_threads; i++) {
        uint32_t expected = 0u;
        if (atomic_compare_exchange_strong_explicit(
                &pool->eus[i].state, &expected, 1u,
                memory_order_acquire, memory_order_relaxed)) {
            out_task->pool     = pool;
            out_task->eu_id    = i;
            out_task->fn       = fn;
            out_task->user_ctx = user_ctx;
            atomic_store_explicit(&out_task->done, 0u, memory_order_relaxed);

            pool->eus[i].job         = NULL;
            pool->eus[i].single_task = out_task;
            pool->eus[i].slot_id     = 0u;
            ood_wake_eu(&pool->eus[i]);
            return true;
        }
    }
    return false;
}

void ood_cpu_wait_eu(ood_eu_task_t *task) {
    if (!task) return;
    uint32_t spins = 0u;
    while (atomic_load_explicit(&task->done, memory_order_acquire) == 0u) {
        if (++spins > 1024u) { sched_yield(); spins = 0u; }
        else OOD_CPU_PAUSE();
    }
}

/* Claim up to `max_workers` currently-IDLE EUs (lock-free, non-blocking) */
static inline uint32_t ood_claim_idle_eus_elastic(
    ood_cpu_pool_t *pool,
    uint32_t        max_workers,
    uint32_t       *out_eus
) {
    uint32_t claimed = 0u;
    uint32_t nt = pool->num_threads;
    for (uint32_t i = 1u; i < nt && claimed < max_workers; i++) {
        if (atomic_load_explicit(&pool->eus[i].state, memory_order_relaxed) != 0u) continue;
        uint32_t expected = 0u;
        if (atomic_compare_exchange_strong_explicit(
                &pool->eus[i].state, &expected, 1u,
                memory_order_acquire, memory_order_relaxed)) {
            out_eus[claimed++] = i;
        }
    }
    return claimed;
}

/* Claim an exact set of `need_workers` IDLE EUs (brief ~50ns claim lock prevents multi-team livelock) */
static void ood_claim_idle_eus_exact(
    ood_cpu_pool_t *pool,
    uint32_t        need_workers,
    uint32_t       *out_eus
) {
    uint32_t outer_spins = 0u;
    for (;;) {
        uint32_t lspins = 0u;
        while (atomic_exchange_explicit(&pool->team_claim_lock, 1u, memory_order_acquire) != 0u) {
            if (++lspins > 512u) { sched_yield(); lspins = 0u; }
            else OOD_CPU_PAUSE();
        }

        uint32_t claimed = ood_claim_idle_eus_elastic(pool, need_workers, out_eus);
        if (claimed == need_workers) {
            atomic_store_explicit(&pool->team_claim_lock, 0u, memory_order_release);
            return;
        }
        /* Release partial claim so other jobs can finish cleanly, then retry */
        for (uint32_t k = 0u; k < claimed; k++) {
            atomic_store_explicit(&pool->eus[out_eus[k]].state, 0u, memory_order_release);
        }
        atomic_store_explicit(&pool->team_claim_lock, 0u, memory_order_release);

        if (++outer_spins > 512u) { sched_yield(); outer_spins = 0u; }
        else OOD_CPU_PAUSE();
    }
}

ood_status_t ood_cpu_parallel_team(
    ood_cpu_pool_t *pool,
    uint32_t        nthreads,
    ood_range_fn    fn,
    void           *user_ctx
) {
    if (!fn) return OOD_ERR_INVALID_ARG;
    if (!pool) pool = ood_cpu_global();
    if (!pool) return OOD_ERR_INVALID_ARG;
    ood_cpu_ensure_fork_safe(pool);

    if (t_ood_in_pool == pool) {
        fn(0, 0, 1, user_ctx);
        return OOD_OK;
    }

    uint32_t nt = (nthreads > 0u && nthreads <= pool->num_threads) ? nthreads : pool->num_threads;
    atomic_fetch_add_explicit(&pool->stat_dispatches, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&pool->stat_static_hits, 1, memory_order_relaxed);

    pid_t pre_pid = getpid();
    if (pool->shm_budget) {
        atomic_fetch_add_explicit(&pool->shm_budget->active_procs, 1, memory_order_acq_rel);
    }

    if (nt <= 1u) {
        ood_cpu_pool_t *prev_pool = t_ood_in_pool;
        t_ood_in_pool = pool;
        fn(0, 0, 1, user_ctx);
        t_ood_in_pool = prev_pool;
        if (getpid() == pre_pid) ood_shm_budget_dec(pool->shm_budget);
        return OOD_OK;
    }

    uint32_t claimed_eus[OOD_MAX_EUS];
    ood_claim_idle_eus_exact(pool, nt - 1u, claimed_eus);

    ood_job_t job;
    job.fn        = fn;
    job.epilogue  = NULL;
    job.ctx       = user_ctx;
    job.count     = (size_t)nt;
    job.nt        = nt;
    job.use_steal = false;
    atomic_init(&job.active_workers, nt - 1u);

    for (uint32_t k = 0u; k < nt - 1u; k++) {
        uint32_t eid = claimed_eus[k];
        ood_eu_t *eu = &pool->eus[eid];
        eu->job         = &job;
        eu->single_task = NULL;
        eu->slot_id     = k + 1u;
        ood_wake_eu(eu);
    }

    execute_job_slot(pool, &job, 0u);

    if (getpid() == pre_pid) {
        uint32_t jspins = 0u;
        while (atomic_load_explicit(&job.active_workers, memory_order_acquire) != 0u) {
            if (++jspins > 1024u) { sched_yield(); jspins = 0u; }
            else OOD_CPU_PAUSE();
        }
        for (uint32_t k = 0u; k < nt - 1u; k++) {
            atomic_store_explicit(&pool->eus[claimed_eus[k]].state, 0u, memory_order_release);
        }
        ood_shm_budget_dec(pool->shm_budget);
    }
    return OOD_OK;
}

ood_status_t ood_cpu_parallel_for_ex(
    ood_cpu_pool_t            *pool,
    size_t                     count,
    const ood_dispatch_opts_t *opts,
    ood_range_fn               fn,
    ood_epilogue_fn            epilogue,
    void                      *user_ctx
) {
    if (!fn) return OOD_ERR_INVALID_ARG;
    if (count == 0u) return OOD_OK;
    if (!pool) pool = ood_cpu_global();
    if (!pool) return OOD_ERR_INVALID_ARG;

    ood_cpu_ensure_fork_safe(pool);

    if (t_ood_in_pool == pool) {
        atomic_fetch_add_explicit(&pool->stat_dispatches, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&pool->stat_static_hits, 1, memory_order_relaxed);
        fn(0, 0, count, user_ctx);
        if (epilogue) epilogue(0, user_ctx);
        return OOD_OK;
    }

    ood_policy_t policy = opts ? opts->policy : OOD_POLICY_AUTO;
    size_t grain = (opts && opts->grain_size > 0) ? opts->grain_size : 0;
    uint32_t skew = opts ? opts->expected_skew : 1;

    atomic_fetch_add_explicit(&pool->stat_dispatches, 1, memory_order_relaxed);

    pid_t pre_pid = getpid();
    uint32_t conc_procs = 1u;
    if (pool->shm_budget) {
        conc_procs = atomic_fetch_add_explicit(&pool->shm_budget->active_procs, 1, memory_order_acq_rel) + 1u;
        if (conc_procs == 0u) conc_procs = 1u;
    }

    uint32_t max_nt = pool->num_threads;
    uint32_t req_nt = max_nt;
    if (!epilogue && max_nt > 1u) {
        if (conc_procs > 1u) {
            uint32_t budget_nt = max_nt / conc_procs;
            if (budget_nt < 1u) budget_nt = 1u;
            if (budget_nt < req_nt) req_nt = budget_nt;
        }
        size_t min_per_worker = (grain > 0) ? grain : 2u;
        size_t needed = (count + min_per_worker - 1u) / min_per_worker;
        if (needed < 1u) needed = 1u;
        if (needed < (size_t)req_nt) req_nt = (uint32_t)needed;
    }

    if (req_nt <= 1u || count < 2u || (grain == 0u && count < (size_t)req_nt * 2u)) {
        if (!epilogue || max_nt <= 1u) {
            atomic_fetch_add_explicit(&pool->stat_static_hits, 1, memory_order_relaxed);
            ood_cpu_pool_t *prev_pool = t_ood_in_pool;
            t_ood_in_pool = pool;
            fn(0, 0, count, user_ctx);
            if (epilogue) epilogue(0, user_ctx);
            t_ood_in_pool = prev_pool;
            if (getpid() == pre_pid) ood_shm_budget_dec(pool->shm_budget);
            return OOD_OK;
        }
        req_nt = max_nt;
    }

    /* Non-blocking elastic EU claim: grab up to (req_nt - 1) currently-IDLE EUs immediately! */
    uint32_t claimed_eus[OOD_MAX_EUS];
    uint32_t claimed = ood_claim_idle_eus_elastic(pool, req_nt - 1u, claimed_eus);
    if (claimed == 0u) {
        /* All resident EUs are busy on other jobs: execute inline immediately (zero blocking!) */
        atomic_fetch_add_explicit(&pool->stat_static_hits, 1, memory_order_relaxed);
        ood_cpu_pool_t *prev_pool = t_ood_in_pool;
        t_ood_in_pool = pool;
        fn(0, 0, count, user_ctx);
        if (epilogue) epilogue(0, user_ctx);
        t_ood_in_pool = prev_pool;
        if (getpid() == pre_pid) ood_shm_budget_dec(pool->shm_budget);
        return OOD_OK;
    }

    uint32_t nt = claimed + 1u;
    bool use_steal = false;
    if (policy == OOD_POLICY_STEAL) {
        use_steal = true;
    } else if (policy == OOD_POLICY_STATIC) {
        use_steal = false;
    } else {
        use_steal = (skew >= 1 && count >= (size_t)nt * 16u);
    }

    ood_job_t job;
    job.fn        = fn;
    job.epilogue  = epilogue;
    job.ctx       = user_ctx;
    job.count     = count;
    job.nt        = nt;
    job.use_steal = use_steal;
    atomic_init(&job.active_workers, claimed);

    if (use_steal) {
        atomic_fetch_add_explicit(&pool->stat_steal_hits, 1, memory_order_relaxed);
        /* Caller slot 0 exclusively owns deques[max_nt + claimed_eus[0]] (provably collision-free!) */
        job.dq_idx[0] = max_nt + claimed_eus[0];
        for (uint32_t k = 0u; k < claimed; k++) {
            job.dq_idx[k + 1u] = claimed_eus[k];
        }

        uint32_t target_chunks = nt * 16u;
        if (grain == 0u) {
            grain = (count + target_chunks - 1u) / target_chunks;
            if (grain < 1u) grain = 1u;
        }
        size_t max_total_chunks = (size_t)nt * (size_t)(pool->deques[0].cap - 1u);
        if ((count + grain - 1u) / grain > max_total_chunks) {
            grain = (count + max_total_chunks - 1u) / max_total_chunks;
        }

        for (uint32_t s = 0u; s < nt; s++) deque_reset(&pool->deques[job.dq_idx[s]]);

        size_t total_chunks = (count + grain - 1u) / grain;
        size_t chunks_per_w = (total_chunks + nt - 1u) / nt;
        for (size_t c = 0; c < total_chunks; c++) {
            uint32_t owner = (uint32_t)(c / chunks_per_w);
            if (owner >= nt) owner = nt - 1u;
            ood_chunk_t ch;
            ch.begin = c * grain;
            ch.end   = ch.begin + grain;
            if (ch.end > count) ch.end = count;
            deque_push(&pool->deques[job.dq_idx[owner]], ch);
        }
    } else {
        atomic_fetch_add_explicit(&pool->stat_static_hits, 1, memory_order_relaxed);
    }

    for (uint32_t k = 0u; k < claimed; k++) {
        uint32_t eid = claimed_eus[k];
        ood_eu_t *eu = &pool->eus[eid];
        eu->job         = &job;
        eu->single_task = NULL;
        eu->slot_id     = k + 1u;
        ood_wake_eu(eu);
    }

    execute_job_slot(pool, &job, 0u);

    if (getpid() == pre_pid) {
        uint32_t jspins = 0u;
        while (atomic_load_explicit(&job.active_workers, memory_order_acquire) != 0u) {
            if (++jspins > 1024u) { sched_yield(); jspins = 0u; }
            else OOD_CPU_PAUSE();
        }
        for (uint32_t k = 0u; k < claimed; k++) {
            atomic_store_explicit(&pool->eus[claimed_eus[k]].state, 0u, memory_order_release);
        }
        ood_shm_budget_dec(pool->shm_budget);
    }
    return OOD_OK;
}

ood_status_t ood_cpu_parallel_for(
    ood_cpu_pool_t            *pool,
    size_t                     count,
    const ood_dispatch_opts_t *opts,
    ood_range_fn               fn,
    void                      *user_ctx
) {
    return ood_cpu_parallel_for_ex(pool, count, opts, fn, NULL, user_ctx);
}

void ood_cpu_get_stats(const ood_cpu_pool_t *pool, ood_cpu_stats_t *out_stats) {
    if (!pool || !out_stats) return;
    out_stats->total_dispatches     = atomic_load_explicit(&pool->stat_dispatches, memory_order_relaxed);
    out_stats->static_fastpath_hits = atomic_load_explicit(&pool->stat_static_hits, memory_order_relaxed);
    out_stats->steal_mode_hits      = atomic_load_explicit(&pool->stat_steal_hits, memory_order_relaxed);
    out_stats->total_steals         = atomic_load_explicit(&pool->stat_steals, memory_order_relaxed);
}

void ood_cpu_reset_stats(ood_cpu_pool_t *pool) {
    if (!pool) return;
    atomic_store_explicit(&pool->stat_dispatches, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->stat_static_hits, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->stat_steal_hits, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->stat_steals, 0, memory_order_relaxed);
}

/* =========================================================================
 * Persistent Big-CPU Wave & Lock-Free Scoreboard
 * ========================================================================= */
typedef struct {
    ood_persistent_fn fn;
    void             *user_ctx;
    uint32_t          num_slots;
} ood_persist_trampoline_t;

static void ood_persist_trampoline(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    (void)end;
    ood_persist_trampoline_t *t = (ood_persist_trampoline_t *)vctx;
    t->fn((uint32_t)begin, t->num_slots, t->user_ctx);
}

ood_status_t ood_cpu_launch_persistent(
    ood_cpu_pool_t    *pool,
    ood_persistent_fn  fn,
    void              *user_ctx
) {
    if (!fn) return OOD_ERR_INVALID_ARG;
    if (pool) ood_cpu_ensure_fork_safe(pool);
    if (!pool || ood_cpu_num_threads(pool) <= 1u) {
        fn(0, 1, user_ctx);
        return OOD_OK;
    }
    uint32_t nt = ood_cpu_num_threads(pool);
    ood_persist_trampoline_t tramp = { fn, user_ctx, nt };
    return ood_cpu_parallel_team(pool, nt, ood_persist_trampoline, &tramp);
}

void ood_wave_init(ood_wave_t *w, uint32_t num_slots) {
    w->num_slots = num_slots;
    atomic_store_explicit(&w->arrived, 0u, memory_order_relaxed);
    atomic_store_explicit(&w->sense, 0u, memory_order_relaxed);
}

void ood_wave_sync(ood_wave_t *w, uint32_t *local_sense) {
    uint32_t nt = w->num_slots;
    if (nt <= 1u) return;
    uint32_t next_sense = (*local_sense) ^ 1u;
    *local_sense = next_sense;
    if (atomic_fetch_add_explicit(&w->arrived, 1u, memory_order_acq_rel) == nt - 1u) {
        atomic_store_explicit(&w->arrived, 0u, memory_order_relaxed);
        atomic_store_explicit(&w->sense, next_sense, memory_order_release);
    } else {
        uint32_t spins = 0;
        while (atomic_load_explicit(&w->sense, memory_order_acquire) != next_sense) {
            if (++spins > 512u) {
                sched_yield();
                spins = 0;
            } else {
#if defined(__x86_64__) || defined(_M_X64)
                OOD_CPU_PAUSE();
#elif defined(__aarch64__)
                __asm__ __volatile__("yield" ::: "memory");
#endif
            }
        }
    }
}
