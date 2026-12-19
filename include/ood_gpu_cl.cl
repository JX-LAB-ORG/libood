/*
 * libood - OpenCL 1.2 Lowest-Common-Denominator Primitives (Tier 0)
 * Runs on Mesa Rusticl, Clover, PoCL, Intel NEO, legacy GPUs, and ARM Mali/Adreno
 * with ZERO proprietary vendor extensions (pure 32-bit atomic_inc only).
 */
#ifndef LIBOOD_OOD_GPU_CL_CL
#define LIBOOD_OOD_GPU_CL_CL

/*
 * Persistent Workgroup Tile Stealing:
 * Pass a __local uint *smem_slot (1 uint in local memory) and __global volatile uint *cursor.
 * Double-barrier prevents WAR hazard when reusing smem_slot across loop iterations.
 * Returns tile_id in [0, total_tiles), or 0xFFFFFFFFu when done.
 */
static inline uint ood_cl_steal_tile(
    __global volatile uint *cursor,
    uint                    total_tiles,
    __local uint           *smem_slot
) {
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_local_id(0) == 0 && get_local_id(1) == 0) {
        *smem_slot = atomic_inc(cursor);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint tid = *smem_slot;
    return (tid < total_tiles) ? tid : 0xFFFFFFFFu;
}

/*
 * Fine-grained Work-Item Stealing (Tier 0 fallback without cl_khr_subgroups):
 * Steals a small batch of `batch_size` items per atomic_add to amortize contention
 * on older open-source OpenCL drivers.
 */
static inline uint ood_cl_steal_batch(
    __global volatile uint *cursor,
    uint                    batch_size,
    uint                    total_items,
    uint                   *out_count
) {
    uint base = atomic_add(cursor, batch_size);
    if (base >= total_items) {
        *out_count = 0u;
        return 0xFFFFFFFFu;
    }
    uint rem = total_items - base;
    *out_count = (rem < batch_size) ? rem : batch_size;
    return base;
}

#endif /* LIBOOD_OOD_GPU_CL_CL */
