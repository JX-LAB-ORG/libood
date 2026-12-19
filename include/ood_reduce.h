/*
 * libood - Deterministic Bit-Exact Lock-Free Reduction Engine
 * Eliminates hot-key atomic/mutex contention via cacheline-padded per-worker shards
 * followed by deterministic in-order worker reduction.
 */
#ifndef LIBOOD_OOD_REDUCE_H
#define LIBOOD_OOD_REDUCE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ood_reducer ood_reducer_t;

/* Merge callback: dst_elem = op(dst_elem, src_elem) for element_count elements */
typedef void (*ood_merge_fn)(void *dst_buf, const void *src_buf, size_t elem_count, void *user_ctx);

ood_reducer_t *ood_reducer_create(uint32_t num_workers, size_t elem_size, size_t elem_count);
void           ood_reducer_destroy(ood_reducer_t *red);

/* Zero-initializes all worker shards */
void           ood_reducer_zero(ood_reducer_t *red);

/* Returns cacheline-aligned private buffer for worker_id (zero contention!) */
void          *ood_reducer_shard(ood_reducer_t *red, uint32_t worker_id);

/* Deterministically reduces shards [0 .. num_workers-1] in fixed order into out_dst */
ood_status_t   ood_reducer_finalize(ood_reducer_t *red, void *out_dst, ood_merge_fn merge_fn, void *user_ctx);

/* Built-in fast deterministic reducers (Bit-Exact regardless of execution order) */
void ood_merge_i64_add(void *dst, const void *src, size_t count, void *ctx);
void ood_merge_u64_add(void *dst, const void *src, size_t count, void *ctx);
void ood_merge_f32_add(void *dst, const void *src, size_t count, void *ctx);
void ood_merge_f64_add(void *dst, const void *src, size_t count, void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* LIBOOD_OOD_REDUCE_H */
