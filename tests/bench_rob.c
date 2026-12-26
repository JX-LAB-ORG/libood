/*
 * libood v0.6 - Software Macro-ROB (Cross-Core Big-OoO) Benchmark & Bit-Exactness Suite
 *
 * Tests turning 2 independent CPU cores into ONE wider Out-of-Order core on a
 * strictly sequential stateful entity/chunk interaction loop across a spectrum
 * of true RAW (Read-After-Write) conflict rates: 0%, 5%, 20%, 50%, 100%.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ood.h"
#include "ood_rob.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

typedef struct {
    double x, y, vx, vy;
    double hp;
    uint64_t ticks;
} entity_t; /* 48 bytes <= OOD_ROB_MAX_OBJ_BYTES (64) */

typedef struct {
    uint32_t src_id;
    uint32_t dst_id;
    uint32_t work_iters;
} macro_op_t;

typedef struct {
    const macro_op_t *ops;
} bench_arg_t;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

/* Core non-trivial stateful physics/AI interaction between src and dst entities */
static inline void compute_interaction(entity_t *a, entity_t *b, uint32_t work_iters) {
    double dx = b->x - a->x;
    double dy = b->y - a->y;
    double acc = dx * 0.013 + dy * 0.017 + 1.0;
    for (uint32_t i = 0; i < work_iters; i++) {
        acc = acc * 1.000013 + sin(acc) * 0.0007 - cos(acc * 0.5) * 0.0003;
    }
    a->vx += acc * 1e-4;
    a->vy -= acc * 1e-4;
    a->x  += a->vx * 0.05;
    a->y  += a->vy * 0.05;
    a->hp -= fabs(acc) * 1e-5;
    a->ticks++;

    b->vx -= acc * 0.5e-4;
    b->x  += b->vx * 0.05;
    b->hp += fabs(acc) * 0.5e-5;
    b->ticks++;
}

static void run_sequential(entity_t *objs, const macro_op_t *ops, uint64_t n_ops) {
    for (uint64_t k = 0; k < n_ops; k++) {
        uint32_t s = ops[k].src_id;
        uint32_t d = ops[k].dst_id;
        if (s == d) {
            entity_t tmp = objs[s];
            compute_interaction(&tmp, &tmp, ops[k].work_iters);
            objs[s] = tmp;
        } else {
            compute_interaction(&objs[s], &objs[d], ops[k].work_iters);
        }
    }
}

static void rob_macro_op(uint64_t seq, ood_rob_ctx_t *ctx, void *varg) {
    const bench_arg_t *ba = (const bench_arg_t *)varg;
    const macro_op_t *op = &ba->ops[seq];
    entity_t a, b;
    ood_rob_read(ctx, op->src_id, &a);
    if (op->src_id == op->dst_id) {
        compute_interaction(&a, &a, op->work_iters);
        ood_rob_write(ctx, op->src_id, &a);
    } else {
        ood_rob_read(ctx, op->dst_id, &b);
        compute_interaction(&a, &b, op->work_iters);
        ood_rob_write(ctx, op->src_id, &a);
        ood_rob_write(ctx, op->dst_id, &b);
    }
}

static void rob_decode_op(uint64_t seq, ood_rob_uop_t *out, void *varg) {
    const bench_arg_t *ba = (const bench_arg_t *)varg;
    const macro_op_t *op = &ba->ops[seq];
    if (op->src_id == op->dst_id) {
        out->obj_ids[0] = op->src_id;
        out->n_objs = 1;
    } else {
        out->obj_ids[0] = op->src_id;
        out->obj_ids[1] = op->dst_id;
        out->n_objs = 2;
    }
}

static void init_entities(entity_t *objs, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        objs[i].x     = (double)(i % 64) * 1.5;
        objs[i].y     = (double)(i / 64) * 1.5;
        objs[i].vx    = ((double)(i % 11) - 5.0) * 0.1;
        objs[i].vy    = ((double)(i % 7) - 3.0) * 0.1;
        objs[i].hp    = 100.0;
        objs[i].ticks = 0;
    }
}

static double verify_bit_exact(const entity_t *ref, const entity_t *got, uint32_t n, uint64_t *tick_diffs) {
    double max_d = 0.0;
    uint64_t td = 0;
    for (uint32_t i = 0; i < n; i++) {
        double d1 = fabs(ref[i].x  - got[i].x);
        double d2 = fabs(ref[i].y  - got[i].y);
        double d3 = fabs(ref[i].vx - got[i].vx);
        double d4 = fabs(ref[i].vy - got[i].vy);
        double d5 = fabs(ref[i].hp - got[i].hp);
        if (d1 > max_d) max_d = d1;
        if (d2 > max_d) max_d = d2;
        if (d3 > max_d) max_d = d3;
        if (d4 > max_d) max_d = d4;
        if (d5 > max_d) max_d = d5;
        if (ref[i].ticks != got[i].ticks) td++;
    }
    *tick_diffs = td;
    return max_d;
}

static void run_case(ood_cpu_pool_t *pool, const char *label, uint32_t n_objs,
                     uint64_t n_ops, uint32_t conflict_pct, uint32_t work_iters) {
    entity_t   *ref = (entity_t *)calloc(n_objs, sizeof(entity_t));
    entity_t   *got = (entity_t *)calloc(n_objs, sizeof(entity_t));
    macro_op_t *ops = (macro_op_t *)calloc(n_ops, sizeof(macro_op_t));

    uint32_t rng = 0x12345678u ^ (conflict_pct * 997u);
    for (uint64_t k = 0; k < n_ops; k++) {
        ops[k].work_iters = work_iters;
        if (k > 0 && (xorshift32(&rng) % 100u) < conflict_pct) {
            /* Inject true RAW dependency directly on immediately preceding op */
            ops[k].src_id = ops[k - 1].dst_id;
            ops[k].dst_id = xorshift32(&rng) % n_objs;
        } else {
            ops[k].src_id = (uint32_t)((k * 2u) % n_objs);
            ops[k].dst_id = (uint32_t)((k * 2u + 1u) % n_objs);
        }
    }

    init_entities(ref, n_objs);
    double t0 = now_ms();
    run_sequential(ref, ops, n_ops);
    double seq_ms = now_ms() - t0;

    init_entities(got, n_objs);
    ood_rob_t rob;
    ood_rob_init(&rob, got, sizeof(entity_t), n_objs);
    bench_arg_t barg = { .ops = ops };
    ood_rob_stats_t stats = {0};

    /* Steady-state warmup of worker buffers, then restore initial entity state */
    ood_rob_execute(pool, &rob, n_ops < 512 ? n_ops : 512, rob_macro_op, &barg, &stats);
    init_entities(got, n_objs);

    double t1 = now_ms();
    ood_rob_execute(pool, &rob, n_ops, rob_macro_op, &barg, &stats);
    double rob_ms = now_ms() - t1;

    uint64_t tdiffs = 0;
    double max_d = verify_bit_exact(ref, got, n_objs, &tdiffs);

    /* True CPU-Style Tomasulo Out-of-Order (Scoreboard + Ready-Issue, zero squashes) */
    ood_rob_stats_t tstats = {0};
    init_entities(got, n_objs);
    ood_rob_execute_tomasulo(pool, &rob, n_ops < 512 ? n_ops : 512, rob_decode_op, rob_macro_op, &barg, &tstats);
    init_entities(got, n_objs);

    double t2 = now_ms();
    ood_rob_execute_tomasulo(pool, &rob, n_ops, rob_decode_op, rob_macro_op, &barg, &tstats);
    double tom_ms = now_ms() - t2;

    uint64_t tdiffs2 = 0;
    double max_d2 = verify_bit_exact(ref, got, n_objs, &tdiffs2);

    printf("  %-26s | Seq=%6.2f ms | SpecROB=%6.2f ms (%4.2fx, sq=%5.1f%%) %s | Tomasulo=%6.2f ms (%4.2fx, sq=0.0%%) %s\n",
           label, seq_ms,
           rob_ms, seq_ms / rob_ms, stats.squash_rate,
           (max_d == 0.0 && tdiffs == 0) ? "[OK]" : "[FAIL!]",
           tom_ms, seq_ms / tom_ms,
           (max_d2 == 0.0 && tdiffs2 == 0) ? "[BIT-EXACT]" : "[MISMATCH!]");

    ood_rob_destroy(&rob);
    free(ref); free(got); free(ops);
}

int main(void) {
    ood_cpu_config_t cfg = { .num_threads = 0, .deque_capacity = 1024, .spin_iters = 4000 };
    ood_cpu_pool_t *pool = ood_cpu_create(&cfg);
    uint32_t nt = ood_cpu_num_threads(pool);

    printf("=== libood v0.6.0 Software Macro-ROB (Cross-Core Big-OoO, %u cores -> 1 sequential stream) ===\n", nt);
    printf("    Workload: N=10,000 sequential stateful entity interactions (4096 objects, 200 iters/op)\n");
    run_case(pool, "0%  Conflict (Sparse)",     4096, 10000,   0, 200);
    run_case(pool, "5%  Conflict (MC World)",   4096, 10000,   5, 200);
    run_case(pool, "20% Conflict (Mob Farm)",   4096, 10000,  20, 200);
    run_case(pool, "50% Conflict (Hot Spot)",   4096, 10000,  50, 200);
    run_case(pool, "100% Conflict (Pure RAW)",  4096, 10000, 100, 200);

    ood_cpu_destroy(pool);
    return 0;
}
