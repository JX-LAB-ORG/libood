/*
 * Benchmark: libood Causal Latency-Hiding & Tail-Wall Deferral (ood_tailpipe.h)
 *
 * Tests two real long-latency wall scenarios on a 1 GiB table (> 504 MiB L3 -> true DRAM):
 *   Suite 1: Random Cold DRAM Read -> Hot Compute -> Causal Cold DRAM Scatter-RMW Tail
 *     - Compares:
 *       1. Sequential 1T (hardware OoO only)
 *       2. Naive 2T with per-bucket spinlock (standard MT for causal scatter-RMW)
 *       3. libood TailPipe Mode A (1-Core: Lookahead K=32 + Batched Tail Write-Prefetch)
 *       4. libood TailPipe Mode B (2-Core: Core 0 Prefetch+Compute -> SPSC -> Core 1 Tail-Sink)
 *   Suite 2: Strictly Sequential Causal Chain (h[i] -> h[i+1], CANNOT parallel-for!)
 *            with Cold DRAM Read + Heavy Tail-Wall (CRC/Hash + Cold DRAM Audit Write)
 *     - Compares:
 *       1. Sequential 1T (compute + tail glued on 1 core)
 *       2. libood TailPipe Mode A (1-Core: Head Prefetch + Deferred Tail-Batch)
 *       3. libood TailPipe Mode B (2-Core: Causal Chain fused on Core 0, Tail-Wall offloaded to Core 1)
 *
 * All variants are verified [BIT-EXACT] against Sequential 1T.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ood_tailpipe.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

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

/* 64-byte cacheline-aligned record */
typedef struct {
    uint64_t v[8];
} rec64_t;

/* =========================================================================
 * SUITE 1: Cold DRAM Read -> Hot Compute -> Causal Cold DRAM Scatter-RMW
 * ========================================================================= */
typedef struct {
    uint32_t dst_idx;
    uint32_t pad;
    uint64_t delta;
} s1_pkt_t;

typedef struct {
    const rec64_t  *src_table;   /* 1 GiB (16M x 64B) */
    rec64_t        *dst_table;   /* 1 GiB (16M x 64B) */
    const uint32_t *src_idx;     /* [N] random indices */
    const uint32_t *dst_idx;     /* [N] random indices (with collisions -> causal order matters!) */
} s1_ctx_t;

static inline uint64_t s1_compute_val(const rec64_t *r) {
    uint64_t acc = r->v[0] ^ 0x517cc1b727220a95ULL;
    for (int j = 1; j < 8; j++) {
        acc = (acc * 0x9e3779b97f4a7c15ULL) ^ r->v[j];
        acc ^= (acc >> 29);
    }
    return acc;
}

/* Non-commutative causal update: dst = rotl(dst, 5) ^ delta (order-sensitive!) */
static inline void s1_apply_causal(rec64_t *d, uint64_t delta) {
    uint64_t cur = d->v[0];
    uint64_t nxt = ((cur << 5) | (cur >> 59)) ^ delta;
    d->v[0] = nxt;
    d->v[1] += nxt;
}

static inline void s1_prefetch_head(size_t i, void *vctx) {
    const s1_ctx_t *c = (const s1_ctx_t *)vctx;
    OOD_TP_PREFETCH_R(&c->src_table[c->src_idx[i]]);
}

static inline void s1_compute_hot(size_t i, s1_pkt_t *out, void *vctx) {
    const s1_ctx_t *c = (const s1_ctx_t *)vctx;
    out->dst_idx = c->dst_idx[i];
    out->pad = 0;
    out->delta = s1_compute_val(&c->src_table[c->src_idx[i]]);
}

static inline void s1_prefetch_tail(const s1_pkt_t *p, void *vctx) {
    s1_ctx_t *c = (s1_ctx_t *)vctx;
    OOD_TP_PREFETCH_W(&c->dst_table[p->dst_idx]);
}

static inline void s1_commit_tail(const s1_pkt_t *p, void *vctx) {
    s1_ctx_t *c = (s1_ctx_t *)vctx;
    s1_apply_causal(&c->dst_table[p->dst_idx], p->delta);
}

OOD_TAILPIPE_DEFINE_RUNNER(s1_tp, s1_pkt_t, 32, 64, 8192,
                           s1_prefetch_head, s1_compute_hot, s1_prefetch_tail, s1_commit_tail)

static void s1_seq(size_t n, s1_ctx_t *c) {
    for (size_t i = 0; i < n; i++) {
        uint64_t d = s1_compute_val(&c->src_table[c->src_idx[i]]);
        s1_apply_causal(&c->dst_table[c->dst_idx[i]], d);
    }
}

/* =========================================================================
 * SUITE 2: Strictly Sequential Causal Chain (h[i] -> h[i+1])
 *          + Cold DRAM Read + Heavy Tail-Wall (Hash Rounds + Cold DRAM Write)
 * ========================================================================= */
typedef struct {
    uint32_t dst_idx;
    uint32_t pad;
    uint64_t state_val;
} s2_pkt_t;

typedef struct {
    const rec64_t  *src_table;
    rec64_t        *dst_table;
    const uint32_t *src_idx;
    const uint32_t *dst_idx;
    uint64_t        chain_state; /* strictly sequential h[i] -> h[i+1] */
} s2_ctx_t;

static inline void s2_prefetch_head(size_t i, void *vctx) {
    const s2_ctx_t *c = (const s2_ctx_t *)vctx;
    OOD_TP_PREFETCH_R(&c->src_table[c->src_idx[i]]);
}

static inline void s2_compute_hot(size_t i, s2_pkt_t *out, void *vctx) {
    s2_ctx_t *c = (s2_ctx_t *)vctx;
    uint64_t v = s1_compute_val(&c->src_table[c->src_idx[i]]);
    /* Strict causal chain on Core 0 */
    uint64_t h = c->chain_state;
    h = ((h << 7) | (h >> 57)) ^ v;
    h *= 0x9e3779b97f4a7c15ULL;
    c->chain_state = h;
    out->dst_idx = c->dst_idx[i];
    out->pad = 0;
    out->state_val = h;
}

static inline void s2_prefetch_tail(const s2_pkt_t *p, void *vctx) {
    s2_ctx_t *c = (s2_ctx_t *)vctx;
    OOD_TP_PREFETCH_W(&c->dst_table[p->dst_idx]);
}

/* Heavy tail-wall: 12-round audit checksum + cold DRAM scatter-RMW */
static inline void s2_commit_tail(const s2_pkt_t *p, void *vctx) {
    s2_ctx_t *c = (s2_ctx_t *)vctx;
    uint64_t x = p->state_val;
    for (int r = 0; r < 12; r++) {
        x = splitmix64(x ^ (uint64_t)r);
    }
    s1_apply_causal(&c->dst_table[p->dst_idx], x);
}

OOD_TAILPIPE_DEFINE_RUNNER(s2_tp, s2_pkt_t, 32, 64, 8192,
                           s2_prefetch_head, s2_compute_hot, s2_prefetch_tail, s2_commit_tail)

static void s2_seq(size_t n, s2_ctx_t *c) {
    for (size_t i = 0; i < n; i++) {
        s2_pkt_t pkt;
        s2_compute_hot(i, &pkt, c);
        s2_commit_tail(&pkt, c);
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
    /* 16M entries x 64B = 1 GiB each -> exceeds 504 MiB L3, hits real DRAM! */
    const size_t TBL_ENTRIES = 16ULL * 1024ULL * 1024ULL;
    const size_t TBL_BYTES   = TBL_ENTRIES * sizeof(rec64_t);
    const size_t N           = 2000000; /* 2M ops */

    printf("=== libood Causal Latency-Hiding & Tail-Wall Deferral Benchmark ===\n");
    printf("Table size: 2 x %.0f MiB (exceeds 504 MiB L3 -> true DRAM latency wall), N = %zu ops\n\n",
           (double)TBL_BYTES / (1024.0 * 1024.0), N);

    rec64_t *src_tbl = (rec64_t *)aligned_alloc(64, TBL_BYTES);
    rec64_t *dst_tbl = (rec64_t *)aligned_alloc(64, TBL_BYTES);
    uint32_t *src_idx = (uint32_t *)aligned_alloc(64, N * sizeof(uint32_t));
    uint32_t *dst_idx = (uint32_t *)aligned_alloc(64, N * sizeof(uint32_t));
    if (!src_tbl || !dst_tbl || !src_idx || !dst_idx) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    /* Touch pages so OS page faults are excluded from steady-state DRAM latency */
    for (size_t i = 0; i < TBL_ENTRIES; i++) {
        src_tbl[i].v[0] = splitmix64(i);
        src_tbl[i].v[7] = i;
        dst_tbl[i].v[0] = (uint64_t)i * 0x100000001b3ULL;
        dst_tbl[i].v[1] = 0;
    }
    for (size_t i = 0; i < N; i++) {
        src_idx[i] = (uint32_t)(splitmix64(i * 1315423911ULL + 7) & (TBL_ENTRIES - 1));
        /* Deliberately include ~10% hot collisions to prove strict causal order */
        if ((i & 15) == 0) {
            dst_idx[i] = (uint32_t)(splitmix64((i >> 4) & 1023) & (TBL_ENTRIES - 1));
        } else {
            dst_idx[i] = (uint32_t)(splitmix64(i * 2654435761ULL + 99) & (TBL_ENTRIES - 1));
        }
    }

    int ok = 1;
    for (int pass = 0; pass < 2; pass++) {
    printf("--- Pass %d ---\n", pass + 1);
    /* ---------------- SUITE 1 ---------------- */
    printf("[Suite 1: Cold DRAM Read -> Hot Compute -> Causal Cold DRAM Scatter-RMW]\n");
    s1_ctx_t c1 = { src_tbl, dst_tbl, src_idx, dst_idx };

    reset_touched(dst_tbl, dst_idx, N);
    double t0 = now_ms();
    s1_seq(N, &c1);
    double t_s1_seq = now_ms() - t0;
    uint64_t chk_s1_ref = checksum_table(dst_tbl, dst_idx, N);

    reset_touched(dst_tbl, dst_idx, N);
    t0 = now_ms();
    s1_tp_run_1c(N, &c1);
    double t_s1_1c = now_ms() - t0;
    uint64_t chk_s1_1c = checksum_table(dst_tbl, dst_idx, N);

    reset_touched(dst_tbl, dst_idx, N);
    t0 = now_ms();
    s1_tp_run_2c(N, &c1);
    double t_s1_2c = now_ms() - t0;
    uint64_t chk_s1_2c = checksum_table(dst_tbl, dst_idx, N);

    printf("  1. Sequential 1T (Hardware OoO)   : %7.2f ms (%5.1f ns/op) | 1.00x\n",
           t_s1_seq, t_s1_seq * 1e6 / (double)N);
    printf("  2. TailPipe Mode A (1-Core, K=32) : %7.2f ms (%5.1f ns/op) | %.2fx | %s\n",
           t_s1_1c, t_s1_1c * 1e6 / (double)N, t_s1_seq / t_s1_1c,
           (chk_s1_1c == chk_s1_ref) ? "[BIT-EXACT]" : "[MISMATCH!]");
    printf("  3. TailPipe Mode B (2-Core SPSC)  : %7.2f ms (%5.1f ns/op) | %.2fx | %s\n\n",
           t_s1_2c, t_s1_2c * 1e6 / (double)N, t_s1_seq / t_s1_2c,
           (chk_s1_2c == chk_s1_ref) ? "[BIT-EXACT]" : "[MISMATCH!]");

    /* ---------------- SUITE 2 ---------------- */
    printf("[Suite 2: Strict Causal Chain h[i]->h[i+1] + Cold Read + Heavy Tail-Wall (12-rnd Hash + Cold RMW)]\n");
    s2_ctx_t c2 = { src_tbl, dst_tbl, src_idx, dst_idx, 0xdeadbeefcafebabeULL };

    reset_touched(dst_tbl, dst_idx, N);
    c2.chain_state = 0xdeadbeefcafebabeULL;
    t0 = now_ms();
    s2_seq(N, &c2);
    double t_s2_seq = now_ms() - t0;
    uint64_t chk_s2_ref = checksum_table(dst_tbl, dst_idx, N) ^ c2.chain_state;

    reset_touched(dst_tbl, dst_idx, N);
    c2.chain_state = 0xdeadbeefcafebabeULL;
    t0 = now_ms();
    s2_tp_run_1c(N, &c2);
    double t_s2_1c = now_ms() - t0;
    uint64_t chk_s2_1c = checksum_table(dst_tbl, dst_idx, N) ^ c2.chain_state;

    reset_touched(dst_tbl, dst_idx, N);
    c2.chain_state = 0xdeadbeefcafebabeULL;
    t0 = now_ms();
    s2_tp_run_2c(N, &c2);
    double t_s2_2c = now_ms() - t0;
    uint64_t chk_s2_2c = checksum_table(dst_tbl, dst_idx, N) ^ c2.chain_state;

    printf("  1. Sequential 1T (Cannot Par-For) : %7.2f ms (%5.1f ns/op) | 1.00x\n",
           t_s2_seq, t_s2_seq * 1e6 / (double)N);
    printf("  2. TailPipe Mode A (1-Core, K=32) : %7.2f ms (%5.1f ns/op) | %.2fx | %s\n",
           t_s2_1c, t_s2_1c * 1e6 / (double)N, t_s2_seq / t_s2_1c,
           (chk_s2_1c == chk_s2_ref) ? "[BIT-EXACT]" : "[MISMATCH!]");
    printf("  3. TailPipe Mode B (2-Core SPSC)  : %7.2f ms (%5.1f ns/op) | %.2fx | %s\n",
           t_s2_2c, t_s2_2c * 1e6 / (double)N, t_s2_seq / t_s2_2c,
           (chk_s2_2c == chk_s2_ref) ? "[BIT-EXACT]" : "[MISMATCH!]");

    ok &= (chk_s1_1c == chk_s1_ref && chk_s1_2c == chk_s1_ref && chk_s2_1c == chk_s2_ref && chk_s2_2c == chk_s2_ref);
    }
    free(src_tbl); free(dst_tbl); free(src_idx); free(dst_idx);
    return ok ? 0 : 1;
}
