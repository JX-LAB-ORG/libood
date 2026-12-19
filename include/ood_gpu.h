/*
 * libood - Cross-Driver GPU / Compute Abstraction Header
 * Designed to run on open-source drivers (Mesa Vulkan RADV/ANV/Turnip/PanVK,
 * OpenCL 1.2 Rusticl/PoCL) without relying on proprietary vendor driver magic,
 * while automatically upgrading when Subgroup or CUDA native primitives exist,
 * and avoiding barrier-induced SIMD de-vectorization on Software GPUs (Lavapipe/PoCL).
 */
#ifndef LIBOOD_OOD_GPU_H
#define LIBOOD_OOD_GPU_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    ood_gpu_tier_t tier;
    uint32_t       compute_units;      /* SMs / CUs / Xe-cores */
    uint32_t       subgroup_size;      /* 32 (NVIDIA/RDNA), 64 (GCN/CDNA), 8/16 (Intel/Mobile/llvmpipe) */
    bool           has_subgroup_ballot;
    bool           has_atomic64;
    bool           is_opensource_driver;
    bool           is_software_gpu;    /* True for Mesa Lavapipe (VK_PHYSICAL_DEVICE_TYPE_CPU) / PoCL CPU */
} ood_gpu_caps_t;

typedef struct {
    uint32_t       persistent_groups;  /* Workgroups / Blocks to launch */
    uint32_t       group_size;         /* Threads per workgroup */
    bool           use_lane_regen;     /* True if Tier >= 1 and workload has high SIMT divergence */
    bool           use_tile_steal;     /* True if persistent workgroup stealing should be enabled */
} ood_gpu_launch_plan_t;

/*
 * Anti-regression GPU launch planner:
 * - Software GPU (Lavapipe / PoCL): NEVER use barrier-heavy persistent loops (breaks LLVM AVX/SIMD
 *   vectorization and risks software shader loop-watchdog limits). Dispatch fine-grained static grid
 *   so the driver's CPU thread pool balances workgroups at full SIMD width.
 * - Hardware GPU with high SIMT divergence AND Tier >= 1 (subgroup ballot): Lane-Regen.
 * - Hardware GPU with skew >= 1 OR open-source driver with weak scheduler: Persistent Tile-Steal.
 * - Uniform & coherent workload on strong hardware scheduler: zero-overhead direct static grid.
 */
static inline ood_gpu_launch_plan_t ood_gpu_plan_launch(
    const ood_gpu_caps_t *caps,
    uint32_t              total_tiles,
    uint32_t              skew_level,       /* 0=uniform, 1=moderate, 2=heavy */
    uint32_t              divergence_level  /* 0=coherent, 1=moderate, 2=high (e.g. path tracing) */
) {
    ood_gpu_launch_plan_t plan;
    uint32_t cu = (caps && caps->compute_units > 0) ? caps->compute_units : 16;
    plan.group_size = (caps && caps->is_software_gpu) ? 64 : 128;

    /* Software GPU fast-path: preserve LLVM SIMD vectorization & avoid loop watchdog */
    if (caps && caps->is_software_gpu) {
        plan.use_lane_regen = false;
        plan.use_tile_steal = false;
        plan.persistent_groups = total_tiles;
        return plan;
    }

    bool can_regen = caps && (caps->tier >= OOD_GPU_TIER1_SUBGROUP) && caps->has_subgroup_ballot;
    if (divergence_level >= 2 && can_regen) {
        plan.use_lane_regen = true;
        plan.use_tile_steal = true;
        plan.persistent_groups = cu * 6;
        return plan;
    }

    bool want_steal = (skew_level >= 1) || (caps && caps->is_opensource_driver && total_tiles > cu * 4);
    if (want_steal) {
        plan.use_lane_regen = false;
        plan.use_tile_steal = true;
        uint32_t target = cu * 4;
        plan.persistent_groups = (total_tiles < target) ? total_tiles : target;
        return plan;
    }

    plan.use_lane_regen = false;
    plan.use_tile_steal = false;
    plan.persistent_groups = total_tiles;
    return plan;
}

#ifdef __cplusplus
}
#endif

#endif /* LIBOOD_OOD_GPU_H */
