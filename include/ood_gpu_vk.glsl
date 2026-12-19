/*
 * libood - Vulkan Compute (GLSL/SPIR-V) Open-Source Driver Primitives
 * Works on Mesa RADV (AMD), ANV (Intel), Turnip (Adreno), PanVK (Mali), Lavapipe.
 *
 * Tier 0 (Default / Vulkan 1.0): Pure 32-bit atomicAdd persistent workgroup stealing.
 * Tier 1 (Define OOD_HAS_SUBGROUP_BALLOT on Vulkan 1.1+): Subgroup-aggregated lane refill.
 *
 * Expected SSBO binding in user shader:
 *   layout(std430, binding = 0) buffer OodState { uint cursor; } ood_state;
 */
#ifndef LIBOOD_OOD_GPU_VK_GLSL
#define LIBOOD_OOD_GPU_VK_GLSL

shared uint ood_shared_tile_id;

/* Tier 0: Zero vendor extensions, pure 32-bit atomicAdd persistent tile stealing.
 * Uses double-barrier around shared slot to prevent WAR race across loop iterations. */
uint ood_vk_steal_tile(uint total_tiles) {
    barrier();
    if (gl_LocalInvocationIndex == 0u) {
        ood_shared_tile_id = atomicAdd(ood_state.cursor, 1u);
    }
    memoryBarrierShared();
    barrier();
    uint tid = ood_shared_tile_id;
    return (tid < total_tiles) ? tid : 0xFFFFFFFFu;
}

#ifdef OOD_HAS_SUBGROUP_BALLOT
/* Requires: #extension GL_KHR_shader_subgroup_ballot : require */
/* Tier 1: Subgroup-aggregated lane refill for open-source Mesa Vulkan 1.1+ drivers */
bool ood_vk_subgroup_refill(bool need_work, uint total_items, out uint out_item_idx) {
    out_item_idx = 0xFFFFFFFFu;
    uvec4 mask = subgroupBallot(need_work);
    uint need_cnt = subgroupBallotBitCount(mask);
    if (need_cnt == 0u) return false;

    uint base = 0u;
    if (need_work) {
        uint offset = subgroupBallotExclusiveBitCount(mask);
        if (offset == 0u) {
            base = atomicAdd(ood_state.cursor, need_cnt);
        }
        base = subgroupBroadcastFirst(base);
        uint idx = base + offset;
        if (idx < total_items) {
            out_item_idx = idx;
            return true;
        }
    }
    return false;
}
#else
/* Tier 0 fallback when subgroup ballot is unavailable on older open-source drivers */
bool ood_vk_subgroup_refill(bool need_work, uint total_items, out uint out_item_idx) {
    out_item_idx = 0xFFFFFFFFu;
    if (!need_work) return false;
    uint idx = atomicAdd(ood_state.cursor, 1u);
    if (idx < total_items) {
        out_item_idx = idx;
        return true;
    }
    return false;
}
#endif

#endif /* LIBOOD_OOD_GPU_VK_GLSL */
