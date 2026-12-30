/*
 * libood v0.9.0 - Out-of-Order Domain, Big-CPU Wave & Ecosystem Micro-ABI Engine
 * Unified top-level header: version, status codes, hardware capability probing.
 */
#ifndef LIBOOD_OOD_H
#define LIBOOD_OOD_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OOD_VERSION_MAJOR 0
#define OOD_VERSION_MINOR 9
#define OOD_VERSION_PATCH 6

#ifndef OOD_CACHELINE_SIZE
#define OOD_CACHELINE_SIZE 64
#endif

typedef enum {
    OOD_OK = 0,
    OOD_ERR_INVALID_ARG = -1,
    OOD_ERR_NOMEM       = -2,
    OOD_ERR_THREAD      = -3,
    OOD_ERR_UNSUPPORTED = -4
} ood_status_t;

typedef enum {
    OOD_POLICY_AUTO   = 0, /* Heuristic: static fast-path for tiny/uniform work, Chase-Lev steal for skewed/large */
    OOD_POLICY_STATIC = 1, /* Force zero-overhead static partitioning */
    OOD_POLICY_STEAL  = 2  /* Force Chase-Lev lock-free work-stealing */
} ood_policy_t;

typedef enum {
    OOD_GPU_TIER0_ATOMIC32 = 0, /* Lowest common denominator: OpenCL 1.2 / Vulkan 1.0 (32-bit atomic only) */
    OOD_GPU_TIER1_SUBGROUP = 1, /* Open-source Mesa RADV/ANV/Turnip (Vulkan 1.1+ KHR_shader_subgroup_ballot) */
    OOD_GPU_TIER2_NATIVE   = 2  /* Native vendor extensions (CUDA warp ballot/shfl + %%smid) */
} ood_gpu_tier_t;

#ifdef __cplusplus
}
#endif

#include "ood_cpu.h"
#include "ood_smt.h"
#include "ood_reduce.h"
#include "ood_hetero.h"
#include "ood_ssimd.h"
#include "ood_bucket.h"
#include "ood_gpu.h"
#include "ood_rob.h"
#include "ood_window.h"
#include "ood_tailpipe.h"
#include "ood_abi.h"

#endif /* LIBOOD_OOD_H */
