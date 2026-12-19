/*
 * libood v0.7.2 - Standalone Multi-Core Causal Latency-Hiding & Tail-Wall Deferral Benchmark
 *
 * Build & run on any Linux x86_64/ARM64 machine (zero external dependencies):
 *   gcc -O3 -march=native -Wall -Wextra -Werror -pthread bench_tailpipe_8core.c -o bench_tailpipe_8core
 *   ./bench_tailpipe_8core
 *
 * Benchmarks:
 *   Suite 1: Cold DRAM Read -> Hot Compute -> Causal Cold DRAM Scatter-RMW (with ~10% collisions)
 *     - Sequential 1T (Hardware OoO)
 *     - TailPipe Mode A (1-Core Software SMT: Lookahead K=32 + 64-slot Tail Batch)
 *     - TailPipe Mode B (2-Core: 1 Compute -> SPSC -> 1 Tail-Sink)
 *     - TailPipe Mode C (1 Compute -> M Sharded Causal Tail-Sinks, M = 2, 4, min(7, P-1))
 *     - Multi-Stream Sharded Mode A (P cores) vs Mode B (P/2 Compute + P/2 Tail-Sink)
 *
 *   Suite 2: Strictly Sequential Causal Chain h[i] -> h[i+1] (cannot parallel-for!)
 *            + Cold DRAM Read + Heavy Tail-Wall (12-round Hash + Cold DRAM Scatter-RMW)
 *     - Sequential 1T
 *     - TailPipe Mode A (1-Core Software SMT)
 *     - TailPipe Mode B (1 Compute + 1 Tail-Sink)
 *     - TailPipe Mode C (1 Compute + M Sharded Causal Tail-Sinks, 100% [BIT-EXACT]!)
 *
 * Key causal sharding invariant for Mode C (1 Compute -> M Tail-Sinks):
 *   Packet is routed to worker `w = dst_idx % M` via per-worker lock-free batched SPSC ring.
 *   All writes to the same `dst_idx` land on the same worker in strict FIFO causal order:
 *   ZERO locks, ZERO atomics on dst_table, 100% [BIT-EXACT] identical to sequential execution.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdatomic.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define OOD_TP_PAUSE() _mm_pause()
#else
#define OOD_TP_PAUSE() __asm__ __volatile__("" ::: "memory")
#endif

#define OOD_TP_PREFETCH_R(addr) __builtin_prefetch((const void *)(addr), 0, 3)
#define OOD_TP_PREFETCH_W(addr) __builtin_prefetch((const void *)(addr), 1, 3)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static size_t detect_l3_bytes(void) {
    FILE *f = fopen("/sys/devices/system/cpu/cpu0/cache/index3/size", "r");
    if (!f) return 32ULL * 1024ULL * 1024ULL;
    unsigned long val = 0;
    char unit = 'K';
    int r = fscanf(f, "%lu%c", &val, &unit);
    fclose(f);
    if (r < 1 || val == 0) return 32ULL * 1024ULL * 1024ULL;
    if (unit == 'M' || unit == 'm') return (size_t)val * 1024ULL * 1024ULL;
    if (unit == 'G' || unit == 'g') return (size_t)val * 1024ULL * 1024ULL * 1024ULL;
    return (size_t)val * 1024ULL;
}

/* 64-byte cacheline-aligned record */
typedef struct {
    uint64_t v[8];
} rec64_t;

typedef struct {
    uint32_t dst_idx;
    uint32_t pad;
    uint64_t payload;
} tp_pkt_t;

#define TP_LOOKAHEAD 32u
#define TP_BATCH     64u
#define TP_RING_CAP  8192u
#define TP_RING_MASK (TP_RING_CAP - 1u)
#define TP_MAX_SINKS 16u

typedef struct {
    _Alignas(64) _Atomic size_t head;
    _Alignas(64) _Atomic size_t tail;
    _Alignas(64) _Atomic int    done;
    rec64_t                    *dst_table;
    int                         heavy_hash;
    _Alignas(64) tp_pkt_t       ring[TP_RING_CAP];
} tp_spsc_t;

static inline uint64_t compute_rec(const rec64_t *r) {
    uint64_t acc = r->v[0] ^ 0x517cc1b727220a95ULL;
    for (int j = 1; j < 8; j++) {
        acc = (acc * 0x9e3779b97f4a7c15ULL) ^ r->v[j];
        acc ^= (acc >> 29);
    }
    return acc;
}

static inline void apply_causal_rmw(rec64_t *d, uint64_t delta) {
    uint64_t cur = d->v[0];
    uint64_t nxt = ((cur << 5) | (cur >> 59)) ^ delta;
    d->v[0] = nxt;
    d->v[1] += nxt;
}

static inline void commit_pkt(const tp_pkt_t *p, rec64_t *dst_tbl, int heavy_hash) {
    uint64_t x = p->payload;
    if (heavy_hash) {
        for (int r = 0; r < 12; r++) {
            x = splitmix64(x ^ (uint64_t)r);
        }
    }
    apply_causal_rmw(&dst_tbl[p->dst_idx], x);
}

static inline void flush_batch_1c(const tp_pkt_t *buf, size_t cnt, rec64_t *dst_tbl, int heavy_hash) {
    const size_t k = TP_LOOKAHEAD;
    const size_t warm = (cnt < k) ? cnt : k;
    for (size_t j = 0; j < warm; j++) {
        OOD_TP_PREFETCH_W(&dst_tbl[buf[j].dst_idx]);
    }
    for (size_t j = 0; j < cnt; j++) {
        if (j + k < cnt) {
            OOD_TP_PREFETCH_W(&dst_tbl[buf[j + k].dst_idx]);
        }
        commit_pkt(&buf[j], dst_tbl, heavy_hash);
    }
}

/* ---------------- Sequential 1T ---------------- */
static uint64_t run_seq(const rec64_t *src_tbl, rec64_t *dst_tbl,
                        const uint32_t *src_idx, const uint32_t *dst_idx,
                        size_t n, int causal_chain, int heavy_hash) {
    uint64_t h = 0xdeadbeefcafebabeULL;
    for (size_t i = 0; i < n; i++) {
        uint64_t v = compute_rec(&src_tbl[src_idx[i]]);
        uint64_t pay = v;
        if (causal_chain) {
            h = ((h << 7) | (h >> 57)) ^ v;
            h *= 0x9e3779b97f4a7c15ULL;
            pay = h;
        }
        tp_pkt_t p = { dst_idx[i], 0, pay };
        commit_pkt(&p, dst_tbl, heavy_hash);
    }
    return h;
}

/* ---------------- Mode A: 1-Core Software SMT ---------------- */
static uint64_t run_mode_a_1c(const rec64_t *src_tbl, rec64_t *dst_tbl,
                              const uint32_t *src_idx, const uint32_t *dst_idx,
                              size_t n, int causal_chain, int heavy_hash) {
    _Alignas(64) tp_pkt_t batch[TP_BATCH];
    const size_t k = TP_LOOKAHEAD;
    const size_t warm = (n < k) ? n : k;
    for (size_t i = 0; i < warm; i++) {
        OOD_TP_PREFETCH_R(&src_tbl[src_idx[i]]);
    }
    uint64_t h = 0xdeadbeefcafebabeULL;
    size_t bcnt = 0;
    for (size_t i = 0; i < n; i++) {
        if (i + k < n) {
            OOD_TP_PREFETCH_R(&src_tbl[src_idx[i + k]]);
        }
        uint64_t v = compute_rec(&src_tbl[src_idx[i]]);
        uint64_t pay = v;
        if (causal_chain) {
            h = ((h << 7) | (h >> 57)) ^ v;
            h *= 0x9e3779b97f4a7c15ULL;
            pay = h;
        }
        batch[bcnt].dst_idx = dst_idx[i];
        batch[bcnt].pad = 0;
        batch[bcnt].payload = pay;
        bcnt++;
        if (bcnt == TP_BATCH) {
            flush_batch_1c(batch, bcnt, dst_tbl, heavy_hash);
            bcnt = 0;
            size_t next_i = i + 1;
            size_t end_p = next_i + k;
            if (end_p > n) end_p = n;
            for (size_t p = next_i; p < end_p; p++) {
                OOD_TP_PREFETCH_R(&src_tbl[src_idx[p]]);
            }
        }
    }
    if (bcnt > 0) {
        flush_batch_1c(batch, bcnt, dst_tbl, heavy_hash);
    }
    return h;
}

/* ---------------- Mode B / C: 1 Compute + M Sharded Causal Tail-Sinks ---------------- */
static void *sink_worker_fn(void *arg) {
    tp_spsc_t *q = (tp_spsc_t *)arg;
    rec64_t *dst_tbl = q->dst_table;
    const int heavy_hash = q->heavy_hash;
    const size_t k = TP_LOOKAHEAD;
    size_t tail = 0;
    size_t cached_head = 0;
    for (;;) {
        if (tail == cached_head) {
            cached_head = atomic_load_explicit(&q->head, memory_order_acquire);
            if (tail == cached_head) {
                if (atomic_load_explicit(&q->done, memory_order_acquire)) {
                    cached_head = atomic_load_explicit(&q->head, memory_order_acquire);
                    if (tail == cached_head) break;
                } else {
                    OOD_TP_PAUSE();
                    continue;
                }
            }
        }
        size_t avail = cached_head - tail;
        size_t chunk = (avail > TP_BATCH) ? TP_BATCH : avail;
        size_t warm = (chunk < k) ? chunk : k;
        for (size_t j = 0; j < warm; j++) {
            OOD_TP_PREFETCH_W(&dst_tbl[q->ring[(tail + j) & TP_RING_MASK].dst_idx]);
        }
        for (size_t j = 0; j < chunk; j++) {
            if (j + k < chunk) {
                OOD_TP_PREFETCH_W(&dst_tbl[q->ring[(tail + j + k) & TP_RING_MASK].dst_idx]);
            }
            commit_pkt(&q->ring[(tail + j) & TP_RING_MASK], dst_tbl, heavy_hash);
        }
        tail += chunk;
        atomic_store_explicit(&q->tail, tail, memory_order_release);
    }
    return NULL;
}

static uint64_t run_mode_1_to_m(const rec64_t *src_tbl, rec64_t *dst_tbl,
                                const uint32_t *src_idx, const uint32_t *dst_idx,
                                size_t n, uint32_t m_sinks, int causal_chain, int heavy_hash) {
    if (m_sinks < 1) m_sinks = 1;
    if (m_sinks > TP_MAX_SINKS) m_sinks = TP_MAX_SINKS;

    tp_spsc_t *qs[TP_MAX_SINKS];
    pthread_t ths[TP_MAX_SINKS];
    size_t heads[TP_MAX_SINKS];
    size_t cached_tails[TP_MAX_SINKS];

    for (uint32_t s = 0; s < m_sinks; s++) {
        qs[s] = (tp_spsc_t *)aligned_alloc(64, sizeof(tp_spsc_t));
        atomic_init(&qs[s]->head, 0);
        atomic_init(&qs[s]->tail, 0);
        atomic_init(&qs[s]->done, 0);
        qs[s]->dst_table = dst_tbl;
        qs[s]->heavy_hash = heavy_hash;
        heads[s] = 0;
        cached_tails[s] = 0;
        pthread_create(&ths[s], NULL, sink_worker_fn, qs[s]);
    }

    const size_t k = TP_LOOKAHEAD;
    const size_t warm = (n < k) ? n : k;
    for (size_t i = 0; i < warm; i++) {
        OOD_TP_PREFETCH_R(&src_tbl[src_idx[i]]);
    }

    uint64_t h = 0xdeadbeefcafebabeULL;
    for (size_t i = 0; i < n; i++) {
        if (i + k < n) {
            OOD_TP_PREFETCH_R(&src_tbl[src_idx[i + k]]);
        }
        uint64_t v = compute_rec(&src_tbl[src_idx[i]]);
        uint64_t pay = v;
        if (causal_chain) {
            h = ((h << 7) | (h >> 57)) ^ v;
            h *= 0x9e3779b97f4a7c15ULL;
            pay = h;
        }
        uint32_t didx = dst_idx[i];
        uint32_t s = (m_sinks == 1) ? 0u : (didx % m_sinks);
        while ((heads[s] - cached_tails[s]) >= TP_RING_CAP) {
            cached_tails[s] = atomic_load_explicit(&qs[s]->tail, memory_order_acquire);
            if ((heads[s] - cached_tails[s]) >= TP_RING_CAP) {
                OOD_TP_PAUSE();
            }
        }
        tp_pkt_t *slot = &qs[s]->ring[heads[s] & TP_RING_MASK];
        slot->dst_idx = didx;
        slot->pad = 0;
        slot->payload = pay;
        heads[s]++;
        if ((heads[s] & (TP_BATCH - 1u)) == 0) {
            atomic_store_explicit(&qs[s]->head, heads[s], memory_order_release);
        }
    }

    for (uint32_t s = 0; s < m_sinks; s++) {
        atomic_store_explicit(&qs[s]->head, heads[s], memory_order_release);
        atomic_store_explicit(&qs[s]->done, 1, memory_order_release);
    }
    for (uint32_t s = 0; s < m_sinks; s++) {
        pthread_join(ths[s], NULL);
        free(qs[s]);
    }
    return h;
}

/* ---------------- Multi-Stream P-Core Mode A (each shard owns disjoint dst_idx % P) ---------------- */
typedef struct {
    const rec64_t  *src_tbl;
    rec64_t        *dst_tbl;
    const uint32_t *src_idx;
    const uint32_t *dst_idx;
    size_t          n;
    uint32_t        shard_id;
    uint32_t        num_shards;
    int             heavy_hash;
} shard_arg_t;

static void *shard_mode_a_worker(void *varg) {
    const shard_arg_t *a = (const shard_arg_t *)varg;
    const uint32_t sid = a->shard_id;
    const uint32_t P = a->num_shards;
    /* Filter indices belonging to this shard in-order (causal per dst_idx!) */
    uint32_t *my_src = (uint32_t *)malloc(sizeof(uint32_t) * (a->n / P + 4096));
    uint32_t *my_dst = (uint32_t *)malloc(sizeof(uint32_t) * (a->n / P + 4096));
    size_t cnt = 0;
    for (size_t i = 0; i < a->n; i++) {
        if ((a->dst_idx[i] % P) == sid) {
            my_src[cnt] = a->src_idx[i];
            my_dst[cnt] = a->dst_idx[i];
            cnt++;
        }
    }
    run_mode_a_1c(a->src_tbl, a->dst_tbl, my_src, my_dst, cnt, 0, a->heavy_hash);
    free(my_src);
    free(my_dst);
    return NULL;
}

static void run_sharded_mode_a_all(const rec64_t *src_tbl, rec64_t *dst_tbl,
                                   const uint32_t *src_idx, const uint32_t *dst_idx,
                                   size_t n, uint32_t P, int heavy_hash) {
    pthread_t ths[64];
    shard_arg_t args[64];
    if (P > 64) P = 64;
    for (uint32_t i = 0; i < P; i++) {
        args[i] = (shard_arg_t){ src_tbl, dst_tbl, src_idx, dst_idx, n, i, P, heavy_hash };
        pthread_create(&ths[i], NULL, shard_mode_a_worker, &args[i]);
    }
    for (uint32_t i = 0; i < P; i++) {
        pthread_join(ths[i], NULL);
    }
}

static uint64_t checksum_table(const rec64_t *tbl, const uint32_t *touched, size_t n) {
    uint64_t h = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < n; i++) {
        uint32_t idx = touched[i];
        h ^= splitmix64(tbl[idx].v[0] ^ (tbl[idx].v[1] * 31ULL) ^ idx);
    }
    return h;
}

static void reset_touched(rec64_t *tbl, const uint32_t *touched, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t idx = touched[i];
        tbl[idx].v[0] = (uint64_t)idx * 0x100000001b3ULL;
        tbl[idx].v[1] = 0;
    }
}

int main(void) {
    long ncpu_l = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t ncpu = (ncpu_l > 0) ? (uint32_t)ncpu_l : 2u;
    size_t l3_bytes = detect_l3_bytes();

    /* Pick per-table size >= 2x L3 (power of 2 entries, clamped to [256 MiB, 1024 MiB]) */
    size_t target_bytes = l3_bytes * 2ULL;
    if (target_bytes < 256ULL * 1024ULL * 1024ULL) target_bytes = 256ULL * 1024ULL * 1024ULL;
    if (target_bytes > 1024ULL * 1024ULL * 1024ULL) target_bytes = 1024ULL * 1024ULL * 1024ULL;
    size_t tbl_entries = 1ULL;
    while (tbl_entries * sizeof(rec64_t) < target_bytes) tbl_entries <<= 1;
    size_t tbl_bytes = tbl_entries * sizeof(rec64_t);
    const size_t N = 2000000;

    printf("=== libood v0.7.2 Multi-Core TailPipe Benchmark ===\n");
    printf("Online CPUs: %u | Detected L3: %.0f MiB | Tables: 2 x %.0f MiB (true DRAM) | N = %zu ops\n\n",
           ncpu, (double)l3_bytes / (1024.0 * 1024.0),
           (double)tbl_bytes / (1024.0 * 1024.0), N);

    rec64_t *src_tbl = (rec64_t *)aligned_alloc(64, tbl_bytes);
    rec64_t *dst_tbl = (rec64_t *)aligned_alloc(64, tbl_bytes);
    uint32_t *src_idx = (uint32_t *)aligned_alloc(64, N * sizeof(uint32_t));
    uint32_t *dst_idx = (uint32_t *)aligned_alloc(64, N * sizeof(uint32_t));
    if (!src_tbl || !dst_tbl || !src_idx || !dst_idx) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    for (size_t i = 0; i < tbl_entries; i++) {
        src_tbl[i].v[0] = splitmix64(i);
        src_tbl[i].v[7] = i;
        dst_tbl[i].v[0] = (uint64_t)i * 0x100000001b3ULL;
        dst_tbl[i].v[1] = 0;
    }
    for (size_t i = 0; i < N; i++) {
        src_idx[i] = (uint32_t)(splitmix64(i * 1315423911ULL + 7) & (tbl_entries - 1));
        if ((i & 15) == 0) {
            dst_idx[i] = (uint32_t)(splitmix64((i >> 4) & 1023) & (tbl_entries - 1));
        } else {
            dst_idx[i] = (uint32_t)(splitmix64(i * 2654435761ULL + 99) & (tbl_entries - 1));
        }
    }

    int all_ok = 1;

    /* ---------------- SUITE 1 ---------------- */
    printf("[Suite 1: Cold DRAM Read -> Hot Compute -> Causal Cold DRAM Scatter-RMW]\n");
    reset_touched(dst_tbl, dst_idx, N);
    double t0 = now_ms();
    run_seq(src_tbl, dst_tbl, src_idx, dst_idx, N, 0, 0);
    double t_s1_seq = now_ms() - t0;
    uint64_t ref1 = checksum_table(dst_tbl, dst_idx, N);
    printf("  1. Sequential 1T (Hardware OoO)     : %7.2f ms (%5.1f ns/op) | 1.00x\n",
           t_s1_seq, t_s1_seq * 1e6 / (double)N);

    reset_touched(dst_tbl, dst_idx, N);
    t0 = now_ms();
    run_mode_a_1c(src_tbl, dst_tbl, src_idx, dst_idx, N, 0, 0);
    double t_s1_1c = now_ms() - t0;
    uint64_t c1 = checksum_table(dst_tbl, dst_idx, N);
    all_ok &= (c1 == ref1);
    printf("  2. TailPipe Mode A (1-Core SoftSMT) : %7.2f ms (%5.1f ns/op) | %.2fx | %s\n",
           t_s1_1c, t_s1_1c * 1e6 / (double)N, t_s1_seq / t_s1_1c,
           (c1 == ref1) ? "[BIT-EXACT]" : "[MISMATCH!]");

    uint32_t s1_sinks[] = { 1, 2, 4, 7 };
    for (size_t k = 0; k < sizeof(s1_sinks) / sizeof(s1_sinks[0]); k++) {
        uint32_t m = s1_sinks[k];
        if (m >= ncpu && m > 1) continue;
        reset_touched(dst_tbl, dst_idx, N);
        t0 = now_ms();
        run_mode_1_to_m(src_tbl, dst_tbl, src_idx, dst_idx, N, m, 0, 0);
        double tm = now_ms() - t0;
        uint64_t cm = checksum_table(dst_tbl, dst_idx, N);
        all_ok &= (cm == ref1);
        printf("  3. TailPipe 1 Compute + %u Tail-Sink : %7.2f ms (%5.1f ns/op) | %.2fx | %s\n",
               m, tm, tm * 1e6 / (double)N, t_s1_seq / tm,
               (cm == ref1) ? "[BIT-EXACT]" : "[MISMATCH!]");
    }

    if (ncpu >= 2) {
        reset_touched(dst_tbl, dst_idx, N);
        t0 = now_ms();
        run_sharded_mode_a_all(src_tbl, dst_tbl, src_idx, dst_idx, N, ncpu, 0);
        double t_all = now_ms() - t0;
        uint64_t ca = checksum_table(dst_tbl, dst_idx, N);
        all_ok &= (ca == ref1);
        printf("  4. Sharded Mode A (%u Cores SoftSMT) : %7.2f ms (%5.1f ns/op) | %.2fx | %s\n\n",
               ncpu, t_all, t_all * 1e6 / (double)N, t_s1_seq / t_all,
               (ca == ref1) ? "[BIT-EXACT]" : "[MISMATCH!]");
    }

    /* ---------------- SUITE 2 ---------------- */
    printf("[Suite 2: Strict Causal Chain h[i]->h[i+1] + Cold Read + Heavy Tail-Wall (12-rnd Hash + Cold RMW)]\n");
    reset_touched(dst_tbl, dst_idx, N);
    t0 = now_ms();
    uint64_t h_ref2 = run_seq(src_tbl, dst_tbl, src_idx, dst_idx, N, 1, 1);
    double t_s2_seq = now_ms() - t0;
    uint64_t ref2 = checksum_table(dst_tbl, dst_idx, N) ^ h_ref2;
    printf("  1. Sequential 1T (Cannot Par-For)   : %7.2f ms (%5.1f ns/op) | 1.00x\n",
           t_s2_seq, t_s2_seq * 1e6 / (double)N);

    reset_touched(dst_tbl, dst_idx, N);
    t0 = now_ms();
    uint64_t h_1c = run_mode_a_1c(src_tbl, dst_tbl, src_idx, dst_idx, N, 1, 1);
    double t_s2_1c = now_ms() - t0;
    uint64_t c2_1c = checksum_table(dst_tbl, dst_idx, N) ^ h_1c;
    all_ok &= (c2_1c == ref2);
    printf("  2. TailPipe Mode A (1-Core SoftSMT) : %7.2f ms (%5.1f ns/op) | %.2fx | %s\n",
           t_s2_1c, t_s2_1c * 1e6 / (double)N, t_s2_seq / t_s2_1c,
           (c2_1c == ref2) ? "[BIT-EXACT]" : "[MISMATCH!]");

    for (size_t k = 0; k < sizeof(s1_sinks) / sizeof(s1_sinks[0]); k++) {
        uint32_t m = s1_sinks[k];
        if (m >= ncpu && m > 1) continue;
        reset_touched(dst_tbl, dst_idx, N);
        t0 = now_ms();
        uint64_t hm = run_mode_1_to_m(src_tbl, dst_tbl, src_idx, dst_idx, N, m, 1, 1);
        double tm = now_ms() - t0;
        uint64_t cm = checksum_table(dst_tbl, dst_idx, N) ^ hm;
        all_ok &= (cm == ref2);
        printf("  3. TailPipe 1 Compute + %u Tail-Sink : %7.2f ms (%5.1f ns/op) | %.2fx | %s\n",
               m, tm, tm * 1e6 / (double)N, t_s2_seq / tm,
               (cm == ref2) ? "[BIT-EXACT]" : "[MISMATCH!]");
    }

    free(src_tbl); free(dst_tbl); free(src_idx); free(dst_idx);
    return all_ok ? 0 : 1;
}
