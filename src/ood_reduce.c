/*
 * libood - Deterministic Bit-Exact Reduction Engine Implementation
 */
#define _POSIX_C_SOURCE 200809L
#include "ood.h"

#include <stdlib.h>
#include <string.h>

struct ood_reducer {
    uint32_t num_workers;
    size_t   elem_size;
    size_t   elem_count;
    size_t   shard_stride; /* Cacheline-aligned stride per worker to prevent false sharing */
    uint8_t *storage;
};

static inline size_t align_up(size_t v, size_t align) {
    return (v + align - 1) & ~(align - 1);
}

ood_reducer_t *ood_reducer_create(uint32_t num_workers, size_t elem_size, size_t elem_count) {
    if (num_workers == 0 || elem_size == 0 || elem_count == 0) return NULL;
    ood_reducer_t *red = (ood_reducer_t *)malloc(sizeof(ood_reducer_t));
    if (!red) return NULL;

    size_t raw_bytes = elem_size * elem_count;
    size_t stride = align_up(raw_bytes, OOD_CACHELINE_SIZE);
    size_t total = stride * (size_t)num_workers;

    red->storage = (uint8_t *)aligned_alloc(OOD_CACHELINE_SIZE, total);
    if (!red->storage) {
        free(red);
        return NULL;
    }
    red->num_workers  = num_workers;
    red->elem_size    = elem_size;
    red->elem_count   = elem_count;
    red->shard_stride = stride;
    memset(red->storage, 0, total);
    return red;
}

void ood_reducer_destroy(ood_reducer_t *red) {
    if (!red) return;
    free(red->storage);
    free(red);
}

void ood_reducer_zero(ood_reducer_t *red) {
    if (!red) return;
    memset(red->storage, 0, red->shard_stride * (size_t)red->num_workers);
}

void *ood_reducer_shard(ood_reducer_t *red, uint32_t worker_id) {
    if (!red || worker_id >= red->num_workers) return NULL;
    return (void *)(red->storage + (size_t)worker_id * red->shard_stride);
}

ood_status_t ood_reducer_finalize(ood_reducer_t *red, void *out_dst, ood_merge_fn merge_fn, void *user_ctx) {
    if (!red || !out_dst || !merge_fn) return OOD_ERR_INVALID_ARG;
    size_t bytes = red->elem_size * red->elem_count;
    /* Copy worker 0 shard first, then deterministically merge workers 1..N-1 in fixed order */
    memcpy(out_dst, ood_reducer_shard(red, 0), bytes);
    for (uint32_t w = 1; w < red->num_workers; w++) {
        merge_fn(out_dst, ood_reducer_shard(red, w), red->elem_count, user_ctx);
    }
    return OOD_OK;
}

void ood_merge_i64_add(void *dst, const void *src, size_t count, void *ctx) {
    (void)ctx;
    int64_t *d = (int64_t *)dst;
    const int64_t *s = (const int64_t *)src;
    for (size_t i = 0; i < count; i++) d[i] += s[i];
}

void ood_merge_u64_add(void *dst, const void *src, size_t count, void *ctx) {
    (void)ctx;
    uint64_t *d = (uint64_t *)dst;
    const uint64_t *s = (const uint64_t *)src;
    for (size_t i = 0; i < count; i++) d[i] += s[i];
}

void ood_merge_f32_add(void *dst, const void *src, size_t count, void *ctx) {
    (void)ctx;
    float *d = (float *)dst;
    const float *s = (const float *)src;
    for (size_t i = 0; i < count; i++) d[i] += s[i];
}

void ood_merge_f64_add(void *dst, const void *src, size_t count, void *ctx) {
    (void)ctx;
    double *d = (double *)dst;
    const double *s = (const double *)src;
    for (size_t i = 0; i < count; i++) d[i] += s[i];
}
