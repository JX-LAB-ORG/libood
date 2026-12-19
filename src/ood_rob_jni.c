/*
 * libood v0.6 - Zero-Dependency JNI Bridge for Software Macro-ROB (Java / PaperMC -> libood)
 *
 * Exports standard JNI entrypoints directly from libood_engine.so so any JVM / PaperMC
 * plugin can call System.load("/path/to/libood_engine.so") and offload sequential stateful
 * entity/chunk ticks into libood's cross-core UDP-Style Macro-ROB engine with [BIT-EXACT] semantics.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ood.h"
#include "ood_rob.h"

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Minimal frozen JNI 1.2-21 C ABI vtable subset (no external jni.h required) */
typedef int32_t jint;
typedef int64_t jlong;
typedef uint8_t jboolean;
typedef void   *jobject;
typedef void   *jclass;
typedef void   *jarray;
typedef jarray  jintArray;
typedef jarray  jlongArray;
typedef jarray  jdoubleArray;

typedef struct {
    void *fn[230];
} ood_jni_vtable_t;

typedef const ood_jni_vtable_t *JNIEnv;

#define JNI_IDX_GET_ARRAY_LEN       171
#define JNI_IDX_GET_INT_ELEMS       187
#define JNI_IDX_GET_LONG_ELEMS      188
#define JNI_IDX_GET_DOUBLE_ELEMS    190
#define JNI_IDX_REL_INT_ELEMS       195
#define JNI_IDX_REL_LONG_ELEMS      196
#define JNI_IDX_REL_DOUBLE_ELEMS    198

static inline jint jni_get_array_len(JNIEnv *env, jarray arr) {
    typedef jint (*fn_t)(JNIEnv *, jarray);
    return ((fn_t)(*env)->fn[JNI_IDX_GET_ARRAY_LEN])(env, arr);
}
static inline jint *jni_get_int_elems(JNIEnv *env, jintArray arr) {
    typedef jint *(*fn_t)(JNIEnv *, jintArray, jboolean *);
    return ((fn_t)(*env)->fn[JNI_IDX_GET_INT_ELEMS])(env, arr, NULL);
}
static inline void jni_rel_int_elems(JNIEnv *env, jintArray arr, jint *p, jint mode) {
    typedef void (*fn_t)(JNIEnv *, jintArray, jint *, jint);
    ((fn_t)(*env)->fn[JNI_IDX_REL_INT_ELEMS])(env, arr, p, mode);
}
static inline jlong *jni_get_long_elems(JNIEnv *env, jlongArray arr) {
    typedef jlong *(*fn_t)(JNIEnv *, jlongArray, jboolean *);
    return ((fn_t)(*env)->fn[JNI_IDX_GET_LONG_ELEMS])(env, arr, NULL);
}
static inline void jni_rel_long_elems(JNIEnv *env, jlongArray arr, jlong *p, jint mode) {
    typedef void (*fn_t)(JNIEnv *, jlongArray, jlong *, jint);
    ((fn_t)(*env)->fn[JNI_IDX_REL_LONG_ELEMS])(env, arr, p, mode);
}
static inline double *jni_get_double_elems(JNIEnv *env, jdoubleArray arr) {
    typedef double *(*fn_t)(JNIEnv *, jdoubleArray, jboolean *);
    return ((fn_t)(*env)->fn[JNI_IDX_GET_DOUBLE_ELEMS])(env, arr, NULL);
}
static inline void jni_rel_double_elems(JNIEnv *env, jdoubleArray arr, double *p, jint mode) {
    typedef void (*fn_t)(JNIEnv *, jdoubleArray, double *, jint);
    ((fn_t)(*env)->fn[JNI_IDX_REL_DOUBLE_ELEMS])(env, arr, p, mode);
}

/* Dense 48-byte architectural entity state for Macro-ROB */
typedef struct {
    double  x, y, vx, vy;
    double  hp;
    int64_t ticks;
} ood_mc_entity_t;

typedef struct {
    const jint *src_ids;
    const jint *dst_ids;
    uint32_t    work_iters;
} ood_mc_batch_arg_t;

/* Persistent JNI workspace: zero per-tick malloc/calloc/ROB setup overhead */
static ood_cpu_pool_t  *g_jni_pool = NULL;
static ood_rob_t        g_jni_rob;
static ood_mc_entity_t *g_jni_objs = NULL;
static uint32_t         g_jni_cap  = 0;

static ood_cpu_pool_t *ood_jni_get_pool(void) {
    if (!g_jni_pool) {
        ood_cpu_config_t cfg = { .num_threads = 0, .deque_capacity = 1024, .spin_iters = 4000 };
        g_jni_pool = ood_cpu_create(&cfg);
    }
    return g_jni_pool;
}

static int ood_jni_ensure_workspace(uint32_t num_objects) {
    if (g_jni_objs && num_objects <= g_jni_cap) return 0;
    if (g_jni_objs) {
        ood_rob_destroy(&g_jni_rob);
        free(g_jni_objs);
        g_jni_objs = NULL;
        g_jni_cap  = 0;
    }
    g_jni_objs = (ood_mc_entity_t *)calloc(num_objects, sizeof(ood_mc_entity_t));
    if (!g_jni_objs) return -1;
    if (ood_rob_init(&g_jni_rob, g_jni_objs, sizeof(ood_mc_entity_t), num_objects) != 0) {
        free(g_jni_objs);
        g_jni_objs = NULL;
        return -1;
    }
    g_jni_cap = num_objects;
    return 0;
}

static inline void ood_mc_entity_step(ood_mc_entity_t *a, ood_mc_entity_t *b, uint32_t work_iters) {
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

static void ood_mc_rob_op(uint64_t seq, ood_rob_ctx_t *ctx, void *varg) {
    const ood_mc_batch_arg_t *ba = (const ood_mc_batch_arg_t *)varg;
    uint32_t s = (uint32_t)ba->src_ids[seq];
    uint32_t d = (uint32_t)ba->dst_ids[seq];
    ood_mc_entity_t a, b;
    ood_rob_read(ctx, s, &a);
    if (s == d) {
        ood_mc_entity_step(&a, &a, ba->work_iters);
        ood_rob_write(ctx, s, &a);
    } else {
        ood_rob_read(ctx, d, &b);
        ood_mc_entity_step(&a, &b, ba->work_iters);
        ood_rob_write(ctx, s, &a);
        ood_rob_write(ctx, d, &b);
    }
}

static jint ood_jni_tick_batch_impl(
    JNIEnv *env,
    jint num_objects,
    jdoubleArray jx, jdoubleArray jy, jdoubleArray jvx, jdoubleArray jvy, jdoubleArray jhp,
    jlongArray jticks,
    jintArray jsrc, jintArray jdst,
    jint work_iters,
    jlongArray jout_stats
) {
    if (num_objects <= 0) return -1;
    jint n_ops = jni_get_array_len(env, jsrc);
    if (n_ops <= 0) return 0;

    double *x     = jni_get_double_elems(env, jx);
    double *y     = jni_get_double_elems(env, jy);
    double *vx    = jni_get_double_elems(env, jvx);
    double *vy    = jni_get_double_elems(env, jvy);
    double *hp    = jni_get_double_elems(env, jhp);
    jlong  *ticks = jni_get_long_elems(env, jticks);
    jint   *src   = jni_get_int_elems(env, jsrc);
    jint   *dst   = jni_get_int_elems(env, jdst);
    jlong  *stats = jout_stats ? jni_get_long_elems(env, jout_stats) : NULL;

    if (ood_jni_ensure_workspace((uint32_t)num_objects) == 0) {
        ood_mc_entity_t *objs = g_jni_objs;
        for (jint i = 0; i < num_objects; i++) {
            objs[i].x     = x[i];
            objs[i].y     = y[i];
            objs[i].vx    = vx[i];
            objs[i].vy    = vy[i];
            objs[i].hp    = hp[i];
            objs[i].ticks = ticks[i];
        }

        ood_mc_batch_arg_t barg = {
            .src_ids    = src,
            .dst_ids    = dst,
            .work_iters = (uint32_t)(work_iters > 0 ? work_iters : 1)
        };
        ood_rob_stats_t st = {0};
        ood_rob_execute(ood_jni_get_pool(), &g_jni_rob, (uint64_t)n_ops, ood_mc_rob_op, &barg, &st);
        if (stats) {
            stats[0] = (jlong)st.committed_spec;
            stats[1] = (jlong)st.squashes;
        }

        for (jint i = 0; i < num_objects; i++) {
            x[i]     = objs[i].x;
            y[i]     = objs[i].y;
            vx[i]    = objs[i].vx;
            vy[i]    = objs[i].vy;
            hp[i]    = objs[i].hp;
            ticks[i] = objs[i].ticks;
        }
    }

    if (stats) jni_rel_long_elems(env, jout_stats, stats, 0);
    jni_rel_int_elems(env, jdst, dst, 2 /* JNI_ABORT */);
    jni_rel_int_elems(env, jsrc, src, 2 /* JNI_ABORT */);
    jni_rel_long_elems(env, jticks, ticks, 0);
    jni_rel_double_elems(env, jhp, hp, 0);
    jni_rel_double_elems(env, jvy, vy, 0);
    jni_rel_double_elems(env, jvx, vx, 0);
    jni_rel_double_elems(env, jy, y, 0);
    jni_rel_double_elems(env, jx, x, 0);
    return n_ops;
}

/* Package-less JNI entrypoint (for standalone single-file java OodRobBridge.java tests) */
jint Java_OodRobBridge_nativeTickBatch(
    JNIEnv *env, jclass cls, jint num_objects,
    jdoubleArray jx, jdoubleArray jy, jdoubleArray jvx, jdoubleArray jvy, jdoubleArray jhp,
    jlongArray jticks, jintArray jsrc, jintArray jdst, jint work_iters, jlongArray jout_stats
) {
    (void)cls;
    return ood_jni_tick_batch_impl(env, num_objects, jx, jy, jvx, jvy, jhp, jticks, jsrc, jdst, work_iters, jout_stats);
}

/* PaperMC Plugin JNI entrypoint (package io.jxlab.ood) */
jint Java_io_jxlab_ood_OodRobBridge_nativeTickBatch(
    JNIEnv *env, jclass cls, jint num_objects,
    jdoubleArray jx, jdoubleArray jy, jdoubleArray jvx, jdoubleArray jvy, jdoubleArray jhp,
    jlongArray jticks, jintArray jsrc, jintArray jdst, jint work_iters, jlongArray jout_stats
) {
    (void)cls;
    return ood_jni_tick_batch_impl(env, num_objects, jx, jy, jvx, jvy, jhp, jticks, jsrc, jdst, work_iters, jout_stats);
}

jint Java_io_jxlab_ood_OodPaperPlugin_00024OodRobBridge_nativeTickBatch(
    JNIEnv *env, jclass cls, jint num_objects,
    jdoubleArray jx, jdoubleArray jy, jdoubleArray jvx, jdoubleArray jvy, jdoubleArray jhp,
    jlongArray jticks, jintArray jsrc, jintArray jdst, jint work_iters, jlongArray jout_stats
) {
    (void)cls;
    return ood_jni_tick_batch_impl(env, num_objects, jx, jy, jvx, jvy, jhp, jticks, jsrc, jdst, work_iters, jout_stats);
}
