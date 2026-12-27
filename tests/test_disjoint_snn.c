/*
 * libood v0.9.5 - test_disjoint_snn.c
 *
 * Tests & benchmarks Zero-Collision Owner-Partitioned Event Scheduling
 * (`ood_rob_execute_disjoint` / `ood_rob_execute_disjoint_addr`) against
 * Sequential baseline and Tomasulo (`ood_rob_execute_tomasulo`) on:
 *   1. Fine-grained Single-Event SNN LIF Spike Loop (~50-70 ns/event, recurrent self-hits)
 *   2. SNN Recurrent 2-Object STDP/Feedback (85% intra-column + 15% cross-column)
 *   3. Ultra-fine (~5-10 ns/event) raw scheduling tax floor
 *   4. 64B Cacheline-Address mode (`ood_rob_execute_disjoint_addr`) with 0/1/2-addr mix
 *   5. Heavy 50% cross-owner stress + 4-thread oversubscription (deadlock & TSan stress)
 */
#include "ood.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <sched.h>

static void pin_worker_cb(uint32_t wid, uint32_t nslots, void *arg) {
    (void)nslots; (void)arg;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET((int)(wid % (uint32_t)ncpu), &cs);
        sched_setaffinity(0, sizeof(cs), &cs);
    }
}


static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

/* 32-byte LIF + STDP neuron state (2 neurons per 64B cacheline -> tests false-sharing immunity!) */
typedef struct {
    float    v;          /* Membrane potential */
    float    u;          /* Recovery / adaptation variable */
    float    pre_trace;  /* Pre-synaptic STDP trace */
    float    post_trace; /* Post-synaptic STDP trace */
    uint32_t spikes;     /* Total emitted spikes */
    uint32_t last_t;     /* Last update timestamp */
    uint32_t ref_until;  /* Refractory end timestamp */
    uint32_t hash_acc;   /* Order-sensitive hash for strict causality check */
} snn_neuron_t;

typedef struct {
    uint32_t dst;
    uint32_t src;     /* UINT32_MAX for single-neuron event */
    float    weight;
    uint32_t t;
} snn_event_t;

typedef struct {
    snn_neuron_t      *neurons;
    const snn_event_t *events;
    uint32_t           extra_iters; /* Tunable per-event compute (~65ns LIF vs ~5ns raw floor) */
} snn_args_t;

/* Single-event LIF neuron update (fine-grained, order-sensitive, deterministic) */
static void snn_decode_1obj(uint64_t seq, ood_rob_uop_t *uop, void *varg) {
    const snn_args_t *a = (const snn_args_t *)varg;
    uop->obj_ids[0] = a->events[seq].dst;
    uop->n_objs     = 1u;
}

__attribute__((noinline)) static void snn_op_1obj(uint64_t seq, ood_rob_ctx_t *ctx, void *varg) {
    (void)ctx;
    snn_args_t *a = (snn_args_t *)varg;
    const snn_event_t *ev = &a->events[seq];
    snn_neuron_t *n = &a->neurons[ev->dst];

    uint32_t dt = (ev->t > n->last_t) ? (ev->t - n->last_t) : 0u;
    /* Exponential membrane leak + synaptic current + Izhikevich-like adaptation */
    float decay = 1.0f / (1.0f + 0.05f * (float)dt);
    float v = n->v * decay + ev->weight;
    float u = n->u * decay;
    for (uint32_t k = 0; k < a->extra_iters; k++) {
        v = v * 0.9991f + 0.0017f * u + 0.0003f;
        u = u * 0.9983f + 0.0009f * v;
    }
    if (ev->t >= n->ref_until && v >= 1.0f) {
        n->spikes++;
        v = -0.25f;
        u += 0.15f;
        n->ref_until = ev->t + 3u;
    }
    n->v = v;
    n->u = u;
    n->last_t = ev->t;
    /* Non-commutative hash to catch ANY out-of-order execution on the same neuron */
    n->hash_acc = (n->hash_acc * 16777619u) ^ (uint32_t)(seq + 1u) ^ n->spikes;
}


/* 8-lane SIMD Wave version of snn_op_1obj (all count lanes guaranteed mutually distinct dst!) */
static void snn_wave_1obj(const uint64_t *seqs, uint32_t count, ood_rob_ctx_t *ctx, void *varg) {
    (void)ctx;
    snn_args_t *a = (snn_args_t *)varg;
    const uint32_t extra = a->extra_iters;
    if (count == 8u) {
        snn_neuron_t *ns[8];
        const snn_event_t *evs[8];
        _Alignas(32) float vv[8];
        _Alignas(32) float uu[8];
        for (uint32_t l = 0u; l < 8u; l++) {
            const snn_event_t *ev = &a->events[seqs[l]];
            snn_neuron_t *n = &a->neurons[ev->dst];
            evs[l] = ev;
            ns[l]  = n;
            uint32_t dt = (ev->t > n->last_t) ? (ev->t - n->last_t) : 0u;
            float decay = 1.0f / (1.0f + 0.05f * (float)dt);
            vv[l] = n->v * decay + ev->weight;
            uu[l] = n->u * decay;
        }
        for (uint32_t k = 0u; k < extra; k++) {
            for (uint32_t l = 0u; l < 8u; l++) {
                float v = vv[l] * 0.9991f + 0.0017f * uu[l] + 0.0003f;
                float u = uu[l] * 0.9983f + 0.0009f * v;
                vv[l] = v;
                uu[l] = u;
            }
        }
        for (uint32_t l = 0u; l < 8u; l++) {
            snn_neuron_t *n = ns[l];
            const snn_event_t *ev = evs[l];
            float v = vv[l], u = uu[l];
            if (ev->t >= n->ref_until && v >= 1.0f) {
                n->spikes++;
                v = -0.25f;
                u += 0.15f;
                n->ref_until = ev->t + 3u;
            }
            n->v = v;
            n->u = u;
            n->last_t = ev->t;
            n->hash_acc = (n->hash_acc * 16777619u) ^ (uint32_t)(seqs[l] + 1u) ^ n->spikes;
        }
    } else {
        for (uint32_t l = 0u; l < count; l++) {
            snn_op_1obj(seqs[l], ctx, varg);
        }
    }
}

/* Recurrent 2-object STDP/feedback event (reads & writes BOTH src and dst!) */
static void snn_decode_2obj(uint64_t seq, ood_rob_uop_t *uop, void *varg) {
    const snn_args_t *a = (const snn_args_t *)varg;
    const snn_event_t *ev = &a->events[seq];
    uop->obj_ids[0] = ev->dst;
    if (ev->src != UINT32_MAX && ev->src != ev->dst) {
        uop->obj_ids[1] = ev->src;
        uop->n_objs     = 2u;
    } else {
        uop->n_objs     = 1u;
    }
}

__attribute__((noinline)) static void snn_op_2obj(uint64_t seq, ood_rob_ctx_t *ctx, void *varg) {
    (void)ctx;
    snn_args_t *a = (snn_args_t *)varg;
    const snn_event_t *ev = &a->events[seq];
    snn_neuron_t *dst = &a->neurons[ev->dst];
    snn_neuron_t *src = (ev->src != UINT32_MAX) ? &a->neurons[ev->src] : dst;

    float mod_w = ev->weight * (1.0f + 0.02f * src->pre_trace);
    float v = dst->v * 0.96f + mod_w;
    float u = dst->u * 0.98f;
    for (uint32_t k = 0; k < a->extra_iters; k++) {
        v = v * 0.9991f + 0.0017f * u + 0.0003f;
        u = u * 0.9983f + 0.0009f * v;
    }
    if (v >= 1.0f) {
        dst->spikes++;
        v = -0.2f;
        dst->post_trace = dst->post_trace * 0.9f + 1.0f;
        /* Recurrent back-propagating STDP update to src neuron */
        src->pre_trace = src->pre_trace * 0.95f + 0.25f * dst->post_trace;
    } else {
        src->pre_trace = src->pre_trace * 0.99f + 0.05f;
    }
    dst->v = v;
    dst->u = u;
    dst->last_t = ev->t;
    dst->hash_acc = (dst->hash_acc * 16777619u) ^ (uint32_t)(seq + 1u) ^ src->spikes;
    if (src != dst) {
        src->hash_acc = (src->hash_acc * 16777619u) ^ (uint32_t)(seq + 7u) ^ dst->spikes;
    }
}

/* 8-lane SIMD Wave version of snn_op_2obj (all count lanes guaranteed mutually disjoint dst/src!) */
static void snn_wave_2obj(const uint64_t *seqs, uint32_t count, ood_rob_ctx_t *ctx, void *varg) {
    (void)ctx;
    snn_args_t *a = (snn_args_t *)varg;
    const uint32_t extra = a->extra_iters;
    if (count == 8u) {
        snn_neuron_t *dsts[8], *srcs[8];
        const snn_event_t *evs[8];
        _Alignas(32) float vv[8];
        _Alignas(32) float uu[8];
        for (uint32_t l = 0u; l < 8u; l++) {
            const snn_event_t *ev = &a->events[seqs[l]];
            snn_neuron_t *dst = &a->neurons[ev->dst];
            snn_neuron_t *src = (ev->src != UINT32_MAX) ? &a->neurons[ev->src] : dst;
            evs[l]  = ev;
            dsts[l] = dst;
            srcs[l] = src;
            float mod_w = ev->weight * (1.0f + 0.02f * src->pre_trace);
            vv[l] = dst->v * 0.96f + mod_w;
            uu[l] = dst->u * 0.98f;
        }
        for (uint32_t k = 0u; k < extra; k++) {
            for (uint32_t l = 0u; l < 8u; l++) {
                float v = vv[l] * 0.9991f + 0.0017f * uu[l] + 0.0003f;
                float u = uu[l] * 0.9983f + 0.0009f * v;
                vv[l] = v;
                uu[l] = u;
            }
        }
        for (uint32_t l = 0u; l < 8u; l++) {
            snn_neuron_t *dst = dsts[l];
            snn_neuron_t *src = srcs[l];
            const snn_event_t *ev = evs[l];
            float v = vv[l], u = uu[l];
            if (v >= 1.0f) {
                dst->spikes++;
                v = -0.2f;
                dst->post_trace = dst->post_trace * 0.9f + 1.0f;
                src->pre_trace  = src->pre_trace * 0.95f + 0.25f * dst->post_trace;
            } else {
                src->pre_trace  = src->pre_trace * 0.99f + 0.05f;
            }
            dst->v = v;
            dst->u = u;
            dst->last_t = ev->t;
            dst->hash_acc = (dst->hash_acc * 16777619u) ^ (uint32_t)(seqs[l] + 1u) ^ src->spikes;
            if (src != dst) {
                src->hash_acc = (src->hash_acc * 16777619u) ^ (uint32_t)(seqs[l] + 7u) ^ dst->spikes;
            }
        }
    } else {
        for (uint32_t l = 0u; l < count; l++) {
            snn_op_2obj(seqs[l], ctx, varg);
        }
    }
}

/* 64B Cacheline-Address mode test (0/1/2-addr mix) */
typedef struct {
    _Alignas(64) uint64_t val;
    uint64_t              hash;
} addr_obj_t;

typedef struct {
    addr_obj_t *objs;
    uint32_t   *idx_a;
    uint32_t   *idx_b;
    uint8_t    *kind; /* 0 = stateless, 1 = 1-addr, 2 = 2-addr */
    _Atomic uint64_t stateless_cnt;
} addr_test_args_t;

static void addr_decode(uint64_t seq, ood_rob_uop_t *uop, void *varg) {
    const addr_test_args_t *a = (const addr_test_args_t *)varg;
    uint8_t k = a->kind[seq];
    if (k == 1u) {
        ood_rob_uop_add_addr(uop, &a->objs[a->idx_a[seq]]);
    } else if (k == 2u) {
        ood_rob_uop_add_addr(uop, &a->objs[a->idx_a[seq]]);
        ood_rob_uop_add_addr(uop, &a->objs[a->idx_b[seq]]);
    }
}

static void addr_op(uint64_t seq, ood_rob_ctx_t *ctx, void *varg) {
    (void)ctx;
    addr_test_args_t *a = (addr_test_args_t *)varg;
    uint8_t k = a->kind[seq];
    if (k == 0u) {
        atomic_fetch_add_explicit(&a->stateless_cnt, 1u, memory_order_relaxed);
    } else if (k == 1u) {
        addr_obj_t *o = &a->objs[a->idx_a[seq]];
        o->val += (seq & 15u) + 1u;
        o->hash = (o->hash * 1315423911ULL) ^ (seq + o->val);
    } else {
        addr_obj_t *oa = &a->objs[a->idx_a[seq]];
        addr_obj_t *ob = &a->objs[a->idx_b[seq]];
        uint64_t sum = oa->val + ob->val + 1u;
        oa->val = sum ^ (seq & 255u);
        ob->val = (sum * 3u) + 1u;
        oa->hash = (oa->hash * 1315423911ULL) ^ (seq + ob->val);
        ob->hash = (ob->hash * 1315423911ULL) ^ (seq + oa->val);
    }
}

static int run_snn_case(const char *label, ood_cpu_pool_t *pool,
                        uint32_t num_neurons, uint64_t num_events,
                        const snn_event_t *events, uint32_t extra_iters,
                        bool two_obj, int repeats) {
    snn_neuron_t *ref_n  = (snn_neuron_t *)calloc(num_neurons, sizeof(snn_neuron_t));
    snn_neuron_t *tom_n  = (snn_neuron_t *)calloc(num_neurons, sizeof(snn_neuron_t));
    snn_neuron_t *disj_n = (snn_neuron_t *)calloc(num_neurons, sizeof(snn_neuron_t));
    if (!ref_n || !tom_n || !disj_n) { fprintf(stderr, "OOM\n"); return 1; }

    ood_rob_decode_fn dec = two_obj ? snn_decode_2obj : snn_decode_1obj;
    ood_rob_op_fn     op  = two_obj ? snn_op_2obj     : snn_op_1obj;

    /* Sequential baseline */
    double t0 = now_ms();
    for (int r = 0; r < repeats; r++) {
        memset(ref_n, 0, num_neurons * sizeof(snn_neuron_t));
        snn_args_t args = { ref_n, events, extra_iters };
        for (uint64_t s = 0; s < num_events; s++) op(s, NULL, &args);
    }
    double seq_ms = (now_ms() - t0) / repeats;

    /* Tomasulo */
    ood_rob_t rob_tom;
    ood_rob_init(&rob_tom, tom_n, sizeof(snn_neuron_t), num_neurons);
    t0 = now_ms();
    for (int r = 0; r < repeats; r++) {
        memset(tom_n, 0, num_neurons * sizeof(snn_neuron_t));
        snn_args_t args = { tom_n, events, extra_iters };
        ood_rob_execute_tomasulo(pool, &rob_tom, num_events, dec, op, &args, NULL);
    }
    double tom_ms = (now_ms() - t0) / repeats;
    ood_rob_destroy(&rob_tom);

    /* Disjoint SPSC */
    ood_rob_t rob_disj;
    ood_rob_init(&rob_disj, disj_n, sizeof(snn_neuron_t), num_neurons);
    ood_rob_stats_t st;
    t0 = now_ms();
    for (int r = 0; r < repeats; r++) {
        memset(disj_n, 0, num_neurons * sizeof(snn_neuron_t));
        snn_args_t args = { disj_n, events, extra_iters };
        ood_rob_execute_disjoint(pool, &rob_disj, num_events, dec, op, &args, &st);
    }
    double disj_ms = (now_ms() - t0) / repeats;
    ood_rob_destroy(&rob_disj);

    bool tom_ok  = (memcmp(ref_n, tom_n,  num_neurons * sizeof(snn_neuron_t)) == 0);
    bool disj_ok = (memcmp(ref_n, disj_n, num_neurons * sizeof(snn_neuron_t)) == 0);
    bool keys_ok = true;
    double keys_ms = 0.0;

    if (!two_obj) {
        snn_neuron_t *keys_n = (snn_neuron_t *)calloc(num_neurons, sizeof(snn_neuron_t));
        ood_rob_t rob_k;
        ood_rob_init(&rob_k, keys_n, sizeof(snn_neuron_t), num_neurons);
        t0 = now_ms();
        for (int r = 0; r < repeats; r++) {
            memset(keys_n, 0, num_neurons * sizeof(snn_neuron_t));
            snn_args_t args = { keys_n, events, extra_iters };
            ood_rob_execute_disjoint_keys(pool, &rob_k, num_events, &events[0].dst, sizeof(snn_event_t), op, &args, NULL);
        }
        keys_ms = (now_ms() - t0) / repeats;
        ood_rob_destroy(&rob_k);
        keys_ok = (memcmp(ref_n, keys_n, num_neurons * sizeof(snn_neuron_t)) == 0);

        /* Grand Unified: Disjoint Keys + Big-Cache K=8 MLP + 8-Wide Super-SIMD Wave */
        ood_rob_t rob_w;
        ood_rob_init(&rob_w, keys_n, sizeof(snn_neuron_t), num_neurons);
        t0 = now_ms();
        for (int r = 0; r < repeats; r++) {
            memset(keys_n, 0, num_neurons * sizeof(snn_neuron_t));
            snn_args_t args = { keys_n, events, extra_iters };
            ood_rob_execute_disjoint_keys_wave(pool, &rob_w, num_events, &events[0].dst, sizeof(snn_event_t), snn_wave_1obj, &args, NULL);
        }
        double wave_ms = (now_ms() - t0) / repeats;
        ood_rob_destroy(&rob_w);
        bool wave_ok = (memcmp(ref_n, keys_n, num_neurons * sizeof(snn_neuron_t)) == 0);
        keys_ok = keys_ok && wave_ok;
        free(keys_n);

        double ns_per_op_seq = (seq_ms * 1e6) / (double)num_events;
        printf("%-32s | Seq:%6.2fms (%5.1fns) | Tom:%6.2fms (%4.2fx) | Keys:%6.2fms (%4.2fx) | Keys+Wave:%5.2fms (%5.2fx, %4.1fns) %s\n",
               label, seq_ms, ns_per_op_seq,
               tom_ms, seq_ms / tom_ms,
               keys_ms, seq_ms / keys_ms,
               wave_ms, seq_ms / wave_ms, (wave_ms * 1e6) / (double)num_events,
               (tom_ok && disj_ok && keys_ok) ? "[BIT-EXACT]" : "[MISMATCH]");
        free(ref_n); free(tom_n); free(disj_n);
        return (tom_ok && disj_ok && keys_ok) ? 0 : 1;
    }

    snn_neuron_t *dw_n = (snn_neuron_t *)calloc(num_neurons, sizeof(snn_neuron_t));
    ood_rob_t rob_dw;
    ood_rob_init(&rob_dw, dw_n, sizeof(snn_neuron_t), num_neurons);
    t0 = now_ms();
    for (int r = 0; r < repeats; r++) {
        memset(dw_n, 0, num_neurons * sizeof(snn_neuron_t));
        snn_args_t args = { dw_n, events, extra_iters };
        ood_rob_execute_disjoint_wave(pool, &rob_dw, num_events, dec, snn_wave_2obj, &args, NULL);
    }
    double dw_ms = (now_ms() - t0) / repeats;
    bool dw_ok = (memcmp(ref_n, dw_n, num_neurons * sizeof(snn_neuron_t)) == 0);

    /* Zero-Decode Strided 2-Key Causal Pairs + 8-Wide Wave */
    t0 = now_ms();
    for (int r = 0; r < repeats; r++) {
        memset(dw_n, 0, num_neurons * sizeof(snn_neuron_t));
        snn_args_t args = { dw_n, events, extra_iters };
        ood_rob_execute_causal_pairs_wave(pool, &rob_dw, num_events,
                                          &events[0].dst, &events[0].src, sizeof(snn_event_t),
                                          snn_wave_2obj, &args, NULL);
    }
    double pw_ms = (now_ms() - t0) / repeats;
    bool pw_ok = (memcmp(ref_n, dw_n, num_neurons * sizeof(snn_neuron_t)) == 0);

    /* Also verify scalar causal_pairs bit-exactness */
    memset(dw_n, 0, num_neurons * sizeof(snn_neuron_t));
    {
        snn_args_t args = { dw_n, events, extra_iters };
        ood_rob_execute_causal_pairs(pool, &rob_dw, num_events,
                                     &events[0].dst, &events[0].src, sizeof(snn_event_t),
                                     op, &args, NULL);
    }
    bool ps_ok = (memcmp(ref_n, dw_n, num_neurons * sizeof(snn_neuron_t)) == 0);
    ood_rob_destroy(&rob_dw);
    free(dw_n);
    keys_ok = dw_ok && pw_ok && ps_ok;

    double ns_per_op_seq = (seq_ms * 1e6) / (double)num_events;
    (void)keys_ms;
    printf("%-34s | Seq:%6.2fms (%5.1fns) | Causal:%5.2fms (%4.2fx) | Causal+W:%5.2fms (%4.2fx) | Pairs+W:%5.2fms (%5.2fx, %4.1fns) %s\n",
           label, seq_ms, ns_per_op_seq,
           disj_ms, seq_ms / disj_ms,
           dw_ms, seq_ms / dw_ms,
           pw_ms, seq_ms / pw_ms, (pw_ms * 1e6) / (double)num_events,
           (tom_ok && disj_ok && keys_ok) ? "[BIT-EXACT]" : "[MISMATCH]");

    free(ref_n); free(tom_n); free(disj_n);
    return (tom_ok && disj_ok && keys_ok) ? 0 : 1;
}

int main(void) {
    ood_cpu_pool_t *pool = ood_cpu_create(NULL);
    uint32_t nt = ood_cpu_num_threads(pool);
    ood_cpu_launch_persistent(pool, pin_worker_cb, NULL);
    printf("=== Zero-Collision Disjoint SPSC vs Tomasulo SNN Benchmark (%u threads) ===\n", nt);

    const uint32_t N = 4096u;
    const uint64_t E = 500000u;
    snn_event_t *ev1   = (snn_event_t *)malloc(E * sizeof(snn_event_t));
    snn_event_t *ev2   = (snn_event_t *)malloc(E * sizeof(snn_event_t));
    snn_event_t *ev50  = (snn_event_t *)malloc(E * sizeof(snn_event_t));
    if (!ev1 || !ev2 || !ev50) { fprintf(stderr, "OOM\n"); return 1; }

    uint32_t rng = 0x12345678u;
    for (uint64_t i = 0; i < E; i++) {
        uint32_t d = xorshift32(&rng) & (N - 1u);
        ev1[i].dst    = d;
        ev1[i].src    = UINT32_MAX;
        ev1[i].weight = 0.05f + 0.25f * ((float)(xorshift32(&rng) & 1023u) / 1024.0f);
        ev1[i].t      = (uint32_t)(i >> 6);

        /* 85% intra-column (64-neuron cortical column) + 15% cross-column recurrent feedback */
        uint32_t col = d & ~63u;
        uint32_t s;
        if ((xorshift32(&rng) % 100u) < 85u) {
            s = col | (xorshift32(&rng) & 63u);
        } else {
            s = xorshift32(&rng) & (N - 1u);
        }
        ev2[i].dst    = d;
        ev2[i].src    = s;
        ev2[i].weight = ev1[i].weight;
        ev2[i].t      = ev1[i].t;

        /* 50% cross-owner random pairs stress */
        ev50[i].dst    = d;
        ev50[i].src    = xorshift32(&rng) & (N - 1u);
        ev50[i].weight = ev1[i].weight;
        ev50[i].t      = ev1[i].t;
    }

    int fail = 0;
    fail |= run_snn_case("1. SNN 1-Event Raw Floor (0 extra)",  pool, N, E, ev1,  0u,  false, 3);
    fail |= run_snn_case("2. SNN 1-Event Fine (~65ns LIF)",    pool, N, E, ev1,  20u, false, 3);
    fail |= run_snn_case("3. SNN 1-Event Med (~150ns LIF)",    pool, N, E, ev1,  55u, false, 3);
    fail |= run_snn_case("4. SNN 2-Obj Recurrent (85% local)", pool, N, E, ev2,  20u, true,  3);
    fail |= run_snn_case("5. SNN 2-Obj Stress (50% cross)",    pool, N, 100000u, ev50, 20u, true, 2);

    /* Test 6: 64B Cacheline-Address Mode (0/1/2-addr mix) */
    {
        const uint32_t M = 1024u;
        const uint64_t K = 100000u;
        addr_obj_t *ref_o  = (addr_obj_t *)aligned_alloc(64, M * sizeof(addr_obj_t));
        addr_obj_t *disj_o = (addr_obj_t *)aligned_alloc(64, M * sizeof(addr_obj_t));
        uint32_t   *ia     = (uint32_t *)malloc(K * sizeof(uint32_t));
        uint32_t   *ib     = (uint32_t *)malloc(K * sizeof(uint32_t));
        uint8_t    *kd     = (uint8_t *)malloc(K * sizeof(uint8_t));
        memset(ref_o,  0, M * sizeof(addr_obj_t));
        memset(disj_o, 0, M * sizeof(addr_obj_t));
        for (uint64_t i = 0; i < K; i++) {
            uint32_t r = xorshift32(&rng) % 100u;
            kd[i] = (r < 10u) ? 0u : ((r < 85u) ? 1u : 2u);
            ia[i] = xorshift32(&rng) & (M - 1u);
            ib[i] = xorshift32(&rng) & (M - 1u);
        }
        addr_test_args_t ra = { ref_o,  ia, ib, kd, 0 };
        addr_test_args_t da = { disj_o, ia, ib, kd, 0 };
        for (uint64_t i = 0; i < K; i++) addr_op(i, NULL, &ra);
        ood_rob_execute_disjoint_addr(pool, K, addr_decode, addr_op, &da, NULL);
        bool ok = (memcmp(ref_o, disj_o, M * sizeof(addr_obj_t)) == 0) &&
                  (atomic_load(&ra.stateless_cnt) == atomic_load(&da.stateless_cnt));
        printf("%-38s | %s (stateless=%llu)\n",
               "6. Disjoint 64B-Addr (0/1/2-addr mix)",
               ok ? "[BIT-EXACT]" : "[MISMATCH]",
               (unsigned long long)atomic_load(&da.stateless_cnt));
        if (!ok) fail = 1;
        free(ref_o); free(disj_o); free(ia); free(ib); free(kd);
    }

    /* Test 7: 4-Thread Oversubscribed Stress on 2-Obj Recurrent */
    {
        ood_cpu_config_t cfg4 = { .num_threads = 4 };
        ood_cpu_pool_t *p4 = ood_cpu_create(&cfg4);
        fail |= run_snn_case("7. 4T Oversub 2-Obj Recurrent", p4, N, 100000u, ev2, 20u, true, 2);
        ood_cpu_destroy(p4);
    }

    
    /* Test 8: 64 MB (>L3) Giant 2,097,152-Neuron SNN (Big-Cache MLP + Disjoint + Super-SIMD Wave!) */
    {
        const uint32_t BIG_N = 2097152u; /* 2M * 32B = 64 MB (> L3 cache!) */
        const uint64_t BIG_E = 500000u;
        snn_neuron_t *ref_b = (snn_neuron_t *)calloc(BIG_N, sizeof(snn_neuron_t));
        snn_neuron_t *run_b = (snn_neuron_t *)calloc(BIG_N, sizeof(snn_neuron_t));
        snn_event_t  *bev   = (snn_event_t  *)malloc(BIG_E * sizeof(snn_event_t));
        if (ref_b && run_b && bev) {
            uint32_t brng = 0xCAFEBABEu;
            for (uint64_t i = 0; i < BIG_E; i++) {
                bev[i].dst    = xorshift32(&brng) & (BIG_N - 1u);
                bev[i].src    = UINT32_MAX;
                bev[i].weight = 0.05f + 0.25f * ((float)(xorshift32(&brng) & 1023u) / 1024.0f);
                bev[i].t      = (uint32_t)(i >> 6);
            }
            snn_args_t ra = { ref_b, bev, 20u };
            double t0 = now_ms();
            for (uint64_t i = 0; i < BIG_E; i++) snn_op_1obj(i, NULL, &ra);
            double seq_ms = now_ms() - t0;

            ood_rob_t rob_b;
            ood_rob_init(&rob_b, run_b, sizeof(snn_neuron_t), BIG_N);
            snn_args_t ka = { run_b, bev, 20u };
            t0 = now_ms();
            ood_rob_execute_disjoint_keys(pool, &rob_b, BIG_E, &bev[0].dst, sizeof(snn_event_t), snn_op_1obj, &ka, NULL);
            double keys_ms = now_ms() - t0;
            bool k_ok = (memcmp(ref_b, run_b, (size_t)BIG_N * sizeof(snn_neuron_t)) == 0);

            memset(run_b, 0, (size_t)BIG_N * sizeof(snn_neuron_t));
            t0 = now_ms();
            ood_rob_execute_disjoint_keys_wave(pool, &rob_b, BIG_E, &bev[0].dst, sizeof(snn_event_t), snn_wave_1obj, &ka, NULL);
            double wave_ms = now_ms() - t0;
            bool w_ok = (memcmp(ref_b, run_b, (size_t)BIG_N * sizeof(snn_neuron_t)) == 0);
            ood_rob_destroy(&rob_b);

            printf("%-32s | Seq:%6.2fms (%5.1fns) | Keys+PF:%5.2fms (%4.2fx) | Keys+PF+Wave:%5.2fms (%5.2fx, %4.1fns) %s\n",
                   "8. 64MB (>L3) 2M-Neuron SNN",
                   seq_ms, (seq_ms * 1e6) / (double)BIG_E,
                   keys_ms, seq_ms / keys_ms,
                   wave_ms, seq_ms / wave_ms, (wave_ms * 1e6) / (double)BIG_E,
                   (k_ok && w_ok) ? "[BIT-EXACT]" : "[MISMATCH]");
            if (!k_ok || !w_ok) fail = 1;
        }
        free(ref_b); free(run_b); free(bev);
    }

    free(ev1); free(ev2); free(ev50);
    ood_cpu_destroy(pool);
    printf("\nResult: %s\n", fail ? "FAIL" : "ALL PASS");
    return fail;
}
