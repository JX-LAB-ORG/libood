#include "ood.h"
#include "ood_rob.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef struct { double x, y, vx, vy, hp; int64_t ticks; } entity_t;
typedef struct { uint32_t src_id, dst_id, work_iters; } macro_op_t;
typedef struct { const macro_op_t *ops; } arg_t;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *s = x; return x;
}

static inline void step_entity(entity_t *a, entity_t *b, uint32_t iters) {
    double dx = b->x - a->x, dy = b->y - a->y;
    double acc = dx * 0.013 + dy * 0.017 + 1.0;
    for (uint32_t i = 0; i < iters; i++) {
        acc = acc * 1.000013 + sin(acc) * 0.0007 - cos(acc * 0.5) * 0.0003;
    }
    a->vx += acc * 1e-4; a->vy -= acc * 1e-4;
    a->x  += a->vx * 0.05; a->y += a->vy * 0.05;
    a->hp -= fabs(acc) * 1e-5; a->ticks++;
    b->vx -= acc * 0.5e-4; b->x += b->vx * 0.05;
    b->hp += fabs(acc) * 0.5e-5; b->ticks++;
}

static void rob_op(uint64_t seq, ood_rob_ctx_t *ctx, void *v) {
    const macro_op_t *op = &((const arg_t *)v)->ops[seq];
    entity_t a, b;
    ood_rob_read(ctx, op->src_id, &a);
    if (op->src_id == op->dst_id) {
        step_entity(&a, &a, op->work_iters);
        ood_rob_write(ctx, op->src_id, &a);
    } else {
        ood_rob_read(ctx, op->dst_id, &b);
        step_entity(&a, &b, op->work_iters);
        ood_rob_write(ctx, op->src_id, &a);
        ood_rob_write(ctx, op->dst_id, &b);
    }
}

static void init_ent(entity_t *e, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        e[i].x = i * 0.1; e[i].y = i * 0.2; e[i].vx = 0.01; e[i].vy = -0.01; e[i].hp = 20.0; e[i].ticks = 0;
    }
}

int main(void) {
    ood_cpu_config_t cfg = { .num_threads = 0, .deque_capacity = 1024, .spin_iters = 4000 };
    ood_cpu_pool_t *pool = ood_cpu_create(&cfg);
    const uint32_t n_objs = 4096;
    const uint64_t n_ops  = 20000;
    entity_t *ref = calloc(n_objs, sizeof(entity_t));
    entity_t *got = calloc(n_objs, sizeof(entity_t));
    macro_op_t *ops = calloc(n_ops, sizeof(macro_op_t));

    ood_rob_t rob;
    ood_rob_init(&rob, got, sizeof(entity_t), n_objs);
    arg_t arg = { .ops = ops };
    ood_rob_stats_t st = {0};

    uint32_t iters_list[] = { 0, 1, 2, 5, 10, 20, 50, 100, 200 };
    int n_cases = (int)(sizeof(iters_list) / sizeof(iters_list[0]));

    printf("=== Adaptive Zero-Regression UDP Macro-ROB Sweep (2 cores, 4096 objs, N=20,000, 5%% MC Conflict) ===\n");
    printf("  %-6s | %-9s | %-9s | %-9s | %-8s | %-8s | %-6s | %s\n",
           "iters", "ns/op(1c)", "1-Core", "UDP-ROB", "Speedup", "Mode", "Squash", "Verify");
    for (int c = 0; c < n_cases; c++) {
        uint32_t it = iters_list[c];
        uint32_t rng = 0x12345678u ^ (5u * 997u);
        for (uint64_t k = 0; k < n_ops; k++) {
            ops[k].work_iters = it;
            if (k > 0 && (xorshift32(&rng) % 100u) < 5u) {
                ops[k].src_id = ops[k - 1].dst_id;
                ops[k].dst_id = xorshift32(&rng) % n_objs;
            } else {
                ops[k].src_id = (uint32_t)((k * 2u) % n_objs);
                ops[k].dst_id = (uint32_t)((k * 2u + 1u) % n_objs);
            }
        }
        init_ent(got, n_objs);
        ood_rob_execute(pool, &rob, 1024, rob_op, &arg, &st);

        int reps = (it <= 5) ? 20 : (it <= 20 ? 5 : 1);
        double t0 = now_ms();
        for (int r = 0; r < reps; r++) {
            init_ent(ref, n_objs);
            for (uint64_t k = 0; k < n_ops; k++) {
                uint32_t s = ops[k].src_id, d = ops[k].dst_id;
                if (s == d) step_entity(&ref[s], &ref[s], it);
                else        step_entity(&ref[s], &ref[d], it);
            }
        }
        double seq_ms = (now_ms() - t0) / reps;

        double t1 = now_ms();
        for (int r = 0; r < reps; r++) {
            init_ent(got, n_objs);
            ood_rob_execute(pool, &rob, n_ops, rob_op, &arg, &st);
        }
        double rob_ms = (now_ms() - t1) / reps;

        double max_d = 0.0;
        for (uint32_t i = 0; i < n_objs; i++) {
            double d = fabs(ref[i].x - got[i].x) + fabs(ref[i].hp - got[i].hp);
            if (d > max_d) max_d = d;
        }
        double ns_per_op = (seq_ms * 1e6) / (double)n_ops;
        printf("  %-6u | %6.1f ns | %6.3f ms | %6.3f ms | %6.2fx  | %-8s | %5.1f%% | %s\n",
               it, ns_per_op, seq_ms, rob_ms, seq_ms / rob_ms,
               st.bypassed_to_direct ? "DIRECT" : "UDP-ROB",
               st.squash_rate,
               max_d == 0.0 ? "[BIT-EXACT]" : "[MISMATCH]");
    }
    ood_rob_destroy(&rob);
    ood_cpu_destroy(pool);
    free(ref); free(got); free(ops);
    return 0;
}
