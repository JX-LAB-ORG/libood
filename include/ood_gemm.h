/*
 * libood — Super-SIMD AVX-512 / VNNI / Chase-Lev Out-of-Order GEMM Backend
 *
 * Provides:
 *   - ood_gemm_f32()              : Row-Major SGEMM (AVX-512 8x32 FMA, zero-pack tiny
 *                                   4x4/8x8/16x16 fast paths, M<=8 tall-skinny fast path,
 *                                   Chase-Lev dynamic tile stealing).
 *   - ood_gemm_batch_f32()        : Ragged/skewed batched SGEMM with work stealing.
 *   - ood_gemm_i8_pack_b()        : Offline weight prepacking for AVX-512 INT8 VNNI.
 *   - ood_gemm_i8_pack_b_f32_pc() : Per-channel FP32->INT8 weight quantization + prepack.
 *   - ood_quantize_rows_i8()      : AVX-512 per-row FP32->INT8 activation quantization.
 *   - ood_gemm_i8_prepacked()     : Exact signed INT8xINT8->FP32 VNNI GEMM (per-tensor scale).
 *   - ood_gemm_i8_prepacked_pc()  : Exact signed INT8xINT8->FP32 VNNI GEMM (per-row x per-channel).
 *   - ood_gemm_dual_i8_fused()    : Single-Core Causal Fused 3-pass Dual-INT8 GEMM
 *                                   (hh + lh + hl fused in L1/ZMM regs, 0 mid-barriers,
 *                                   ~15-bit linear precision, faster than FP32).
 *   - ood_quantize_dual_i8()      : Per-tensor FP32 -> Dual-INT8 (hi8 + lo8) splitter.
 */
#ifndef OOD_GEMM_H
#define OOD_GEMM_H

#include <stddef.h>
#include <stdint.h>
#include "ood.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    OOD_GEMM_NO_TRANS = 111, /* Matches CblasNoTrans */
    OOD_GEMM_TRANS    = 112  /* Matches CblasTrans   */
} ood_gemm_trans_t;

typedef struct {
    ood_gemm_trans_t transA;
    ood_gemm_trans_t transB;
    int M, N, K;
    float alpha, beta;
    const float *A; int lda;
    const float *B; int ldb;
    float *C;       int ldc;
} ood_gemm_desc_t;

/* Row-Major SGEMM: C[M x N] = alpha * op(A) * op(B) + beta * C.
 * If pool == NULL, runs single-threaded (or uses caller's thread). */
void ood_gemm_f32(
    ood_cpu_pool_t *pool,
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
);

/* Ragged / skewed batched Row-Major SGEMM across Chase-Lev pool. */
void ood_gemm_batch_f32(
    ood_cpu_pool_t *pool,
    const ood_gemm_desc_t *descs,
    size_t batch_count
);

/* Prepacked INT8 weight matrix B[K x N] for AVX-512 VNNI (vpdpbusd) */
typedef struct {
    int K, N;
    int K_pad, N_pad;  /* K padded to mult of 4, N padded to mult of 32 */
    int32_t *data;     /* [N_pad/32][K_pad/4][32] packed int8 quads */
    int32_t *colsum;   /* [N_pad] = 128 * sum_k(B[k, j]) for exact signed i8*i8 */
    float   *col_scale;/* Optional [N_pad] per-output-channel scales (NULL for per-tensor) */
} ood_gemm_i8_bpack_t;

/* Prepack Row-Major int8_t B[K x N] (stride ldb). Returns 0 on success, -1 on OOM. */
int  ood_gemm_i8_pack_b(int K, int N, const int8_t *B, int ldb, ood_gemm_i8_bpack_t *out);

/* Quantize FP32 weight matrix (NO_TRANS: B[K x N], TRANS: B[N x K]) per output channel
 * and prepack directly for AVX-512 VNNI. Returns 0 on success, -1 on OOM. */
int  ood_gemm_i8_pack_b_f32_pc(
    int K, int N, ood_gemm_trans_t transB,
    const float *B, int ldb,
    ood_gemm_i8_bpack_t *out
);

void ood_gemm_i8_free_b(ood_gemm_i8_bpack_t *bp);

/* Quantize FP32 buffer into Dual-INT8 (hi8 + lo8) with per-tensor absmax scaling. */
void ood_quantize_dual_i8(
    const float *src, size_t n,
    int8_t *hi, int8_t *lo,
    float *out_scale_hi, float *out_scale_lo
);

/* Fast AVX-512 per-row FP32 -> INT8 activation quantization:
 * For each row m in [0, M): row_scales[m] = max_k(|A[m,k]|) / 127.0f. */
void ood_quantize_rows_i8(
    const float *A, int M, int K, int lda,
    int8_t *A_i8, float *row_scales
);

/* Exact signed INT8 x INT8 -> FP32 GEMM using prepacked B (per-tensor scale):
 *   C_f32[M x N] = (A_i8[M x K] * B_i8[K x N]) * scale */
void ood_gemm_i8_prepacked(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const int8_t *A, int lda,
    const ood_gemm_i8_bpack_t *B_pack,
    float scale,
    float *C_f32, int ldc
);

/* Exact signed INT8 x INT8 -> FP32 GEMM using per-row activation scales and
 * per-channel weight scales (fused in AVX-512 register storeback):
 *   C_f32[m, n] = (A_i8[m,:] . B_i8[:,n]) * row_scales[m] * B_pack->col_scale[n] */
void ood_gemm_i8_prepacked_pc(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const int8_t *A_i8, int lda,
    const float *row_scales,
    const ood_gemm_i8_bpack_t *B_pack,
    float *C_f32, int ldc
);

/* Single-Core Causal Fused Dual-INT8 GEMM (3-pass hh + lh + hl fused in L1/ZMM regs):
 *   C_f32[M x N] = (A_hi*B_hi)*s_hh + (A_hi*B_lo + A_lo*B_hi)*s_hl
 * Zero intermediate RAM buffers, zero mid-barriers, zero cross-core cache bounce. */
void ood_gemm_dual_i8_fused(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const int8_t *A_hi, const int8_t *A_lo, int lda,
    const ood_gemm_i8_bpack_t *B_hi_pack,
    const ood_gemm_i8_bpack_t *B_lo_pack,
    float s_hh, float s_hl,
    float *C_f32, int ldc
);

/* General BLAS epilogue variants with beta accumulation: C = scale*(A*B) + beta*C */
void ood_gemm_i8_prepacked_ex(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const int8_t *A, int lda,
    const ood_gemm_i8_bpack_t *B_pack,
    float scale, float beta,
    float *C_f32, int ldc
);

void ood_gemm_dual_i8_fused_ex(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const int8_t *A_hi, const int8_t *A_lo, int lda,
    const ood_gemm_i8_bpack_t *B_hi_pack,
    const ood_gemm_i8_bpack_t *B_lo_pack,
    float s_hh, float s_hl, float beta,
    float *C_f32, int ldc
);

/* Direct IEEE-754 FP16 (uint16_t) -> Dual-INT8 quantizer (AVX-512 F16C / NEON / scalar) */
void ood_quantize_f16_dual_i8(
    const uint16_t *src_f16, size_t n,
    int8_t *hi, int8_t *lo,
    float *out_scale_hi, float *out_scale_lo
);

/* General IEEE-754 FP16 GEMM via equivalent Dual-INT8 VNNI/i8mm slicing (full NN/NT/TN/TT + alpha/beta):
 *   C_f32 = alpha * op(A_f16) * op(B_f16) + beta * C_f32 */
/* Zero-Prepack Streaming FP32 -> Dual-INT8/INT8 Fused GEMM ("one fused pipeline"):
 * Slices FP32 panels directly into L1/L2-resident VNNI/i8mm quads on-the-fly with
 * per-panel dynamic scaling. Zero offline B packing, zero bcache, zero heap allocs.
 *   dual = 1: Dual-INT8 (14-15 bit precision, ~1e-3 error)
 *   dual = 0: Single-INT8 (fast ~1e-1 error)
 * Supports all 4 NN/NT/TN/TT transpose modes, arbitrary alpha/beta and lda/ldb/ldc. */
void ood_gemm_f32_dual_i8_stream(
    ood_cpu_pool_t *pool,
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc,
    int dual
);

void ood_gemm_f16(
    ood_cpu_pool_t *pool,
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha,
    const uint16_t *A_f16, int lda,
    const uint16_t *B_f16, int ldb,
    float beta,
    float *C_f32, int ldc
);


/* =========================================================================
 * v0.7.6: Persistent Big-CPU Zero-Pack VNNI GEMV & Fused GeGLU Primitives
 * ========================================================================= */

/* Quantize M=1 vector x[K] directly to XOR-0x80 u8 quads (K_pad/4 uint32_t) in L1. */
void ood_quantize_vec_u8(
    const float *x, int K,
    uint32_t *dst_u8_quads,
    float *out_scale
);

/* Execute output slice [j_begin, j_end) (j_begin must be mult of 32) on caller's execution slot.
 * Zero packA, 64-col dual-panel 2-way K-unrolled AVX-512 VNNI GEMV. */
void ood_gemv_i8_slice_pc(
    int K, int j_begin, int j_end,
    const uint32_t *a_u8_quads, float a_scale,
    const ood_gemm_i8_bpack_t *B_pack,
    float *Y
);

/* Fused Gate + Up + GeGLU slice [j_begin, j_end) inside caller's L1/ZMM registers.
 * Eliminates intermediate gate/up RAM traffic and mid-MLP synchronization barriers. */
void ood_gemv_i8_geglu_slice_pc(
    int K, int j_begin, int j_end,
    const uint32_t *a_u8_quads, float a_scale,
    const ood_gemm_i8_bpack_t *B_gate,
    const ood_gemm_i8_bpack_t *B_up,
    float *Y_ff
);


/* =========================================================================
 * v0.7.7: Persistent Big-CPU Prefill (Parallel Fused Quant+Pack + Sliced VNNI + GeGLU)
 * ========================================================================= */

/* Parallel-safe slice quantize + pack A[M x K] directly into shared A_u8_packed
 * (layout: strip s in [0, (M+7)/8) at offset s * (K_pad/4) * 8 int32_t).
 * strip_begin / strip_end index 8-row strips [0, (M+7)/8). */
void ood_quantize_pack_A_u8_strips(
    const float *A, int M, int K, int lda,
    int strip_begin, int strip_end,
    int32_t *A_u8_packed, float *row_scales
);

/* Execute output column slice [j_begin, j_end) (j_begin mult of 32) using pre-packed A_u8_packed. */
void ood_gemm_i8_packed_slice_pc(
    int M, int K, int j_begin, int j_end,
    const int32_t *A_u8_packed, const float *row_scales,
    const ood_gemm_i8_bpack_t *B_pack,
    float *C_f32, int ldc
);

/* Execute Fused Gate + Up + GeGLU over output slice [j_begin, j_end) with 1KB L1-hot tiles. */
void ood_gemm_i8_geglu_packed_slice_pc(
    int M, int K, int j_begin, int j_end,
    const int32_t *A_u8_packed, const float *row_scales,
    const ood_gemm_i8_bpack_t *B_gate,
    const ood_gemm_i8_bpack_t *B_up,
    float *Y_ff, int ldy
);


/* =========================================================================
 * v0.8.0: Group-Wise Q4_0 (32-group, 0.625 B/weight) AVX-512 VNNI Microkernels
 *   Exact 320-byte (5 cache-line) AoSoA block for 32 K x 16 N weights:
 *     256B VNNI nibbles + 32B FP16 scales + 32B int16 col_sums.
 * ========================================================================= */
typedef struct {
    uint8_t  nibbles[4][64];  /* 256B: g=0..3, Lo=k[4g..4g+3], Hi=k[16+4g..16+4g+3] */
    uint16_t scales_f16[16];  /*  32B: IEEE-754 FP16 per-group scales */
    int16_t  col_sums[16];    /*  32B: sum_{k=0..31} q4[k] for u8->i8 zero-point correction */
} ood_q4_block16_t;

typedef struct {
    ood_q4_block16_t *blocks;   /* Layout: [panel_idx * K_groups + kg], 64B aligned */
    int               K;
    int               N;
    int               K_groups; /* (K + 31) / 32 */
    int               N_panels; /* (N + 15) / 16 */
} ood_gemm_q4_bpack_t;

int  ood_gemm_q4_pack_b_f32(
    int K, int N,
    const float *B, int ldb,
    ood_gemm_trans_t tb,
    ood_gemm_q4_bpack_t *out
);
void ood_gemm_q4_free_b(ood_gemm_q4_bpack_t *bp);

/* Persistent Big-CPU Wave Decode GEMV slice over output columns [j_begin, j_end) (mult of 16) */
void ood_gemv_q4_slice_pc(
    int K, int j_begin, int j_end,
    const uint8_t *a_u8, float sa,
    const ood_gemm_q4_bpack_t *B_pack,
    float *c_f32
);

/* Fused Gate + Up + GeGLU Decode slice over output columns [j_begin, j_end) (mult of 16) */
void ood_gemv_q4_geglu_slice_pc(
    int K, int j_begin, int j_end,
    const uint8_t *a_u8, float sa,
    const ood_gemm_q4_bpack_t *B_gate,
    const ood_gemm_q4_bpack_t *B_up,
    float *y_ff
);

/* Convenience multi-threaded Q4_0 prepacked GEMM/GEMV */
void ood_gemm_q4_prepacked(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const float *A, int lda,
    const ood_gemm_q4_bpack_t *B_pack,
    float *C, int ldc
);

/* =========================================================================
 * 1-Bit Boolean GEMM (C[M, N_words] |= A[M, K_words] (bool_matmul) B[K, N_words])
 * Uses AVX-512 VPTERNLOGQ (2-row OR per instruction) + tzcnt zero-bit skipping
 * + Big-CPU parallel row slicing. Designed for voxc 3D voxel & closure graphs.
 * ========================================================================= */
void ood_gemm_bool(
    ood_cpu_pool_t *pool,
    int M, int N, int K,
    const uint64_t *A_bits, int lda_words,
    const uint64_t *B_bits, int ldb_words,
    uint64_t *C_bits, int ldc_words
);

/* =========================================================================
 * v0.9.6: Native FP16 Streaming Entry, <1ms Startup Channel Probe &
 *         N-Lane Multi-Channel Heterogeneous GEMM (`ood_gemm_multichannel`)
 * ========================================================================= */

/* Native zero-quantization FP16 streaming GEMM (ARMv8.2-FP16 / AVX-512-FP16 /
 * AVX2+F16C / NEON FP32 fallback) with K_sub=32 chunked FP32 accumulation. */
void ood_gemm_f16_native(
    ood_cpu_pool_t *pool,
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha,
    const uint16_t *A_f16, int lda,
    const uint16_t *B_f16, int ldb,
    float beta,
    float *C_f32, int ldc
);

typedef enum {
    OOD_GEMM_CH_AUTO        = 0, /* Select fastest probed channel for the input type */
    OOD_GEMM_CH_FP32        = 1, /* Native FP32 FMA (AVX-512 / AVX2 / NEON) */
    OOD_GEMM_CH_FP16_NATIVE = 2, /* Native FP16 FMA + K-chunked FP32 acc */
    OOD_GEMM_CH_DUAL_I8     = 3, /* Streaming Dual-INT8 (VNNI / i8mm / dotprod / ARMv8.0) */
    OOD_GEMM_CH_I8          = 4, /* Streaming Single-INT8 (fast quantized) */
    OOD_GEMM_CH_CUSTOM      = 5  /* External accelerator lane (GPU Vulkan/OpenCL/CUDA or NPU) */
} ood_gemm_channel_t;

typedef struct {
    double             gops_fp32;
    double             gops_fp16_native;
    double             gops_dual_i8;
    double             gops_i8;
    ood_gemm_channel_t best_f32_channel;
    ood_gemm_channel_t best_f16_channel;
    ood_gemm_channel_t best_i8_channel;
    double             probe_ms;
} ood_gemm_probe_result_t;

/* Run (and cache via pthread_once) a <1ms real 64x64x64 L1-hot GEMM micro-probe
 * across all available CPU channels to measure true GOPS and rank channels. */
void ood_gemm_probe_channels(ood_gemm_probe_result_t *out);

/* Custom accelerator callback for a column slice [j0, j0 + nc) of C[M x N]. */
typedef void (*ood_gemm_custom_slice_fn)(
    uint32_t lane_id,
    int M, int nc, int K,
    int j0,
    ood_gemm_trans_t transA, ood_gemm_trans_t transB,
    float alpha, float beta,
    const float *A_f32, const uint16_t *A_f16, int lda,
    const float *B_f32, const uint16_t *B_f16, int ldb,
    float *C_f32, int ldc,
    void *user_ctx
);

typedef struct {
    ood_gemm_channel_t       channel;
    ood_gemm_custom_slice_fn custom_fn;    /* Required when channel == OOD_GEMM_CH_CUSTOM */
    void                    *user_ctx;
    int                      min_tile_n;   /* 0 = auto (32) */
    int                      max_tile_n;   /* 0 = auto (128) */
    double                   initial_gops; /* 0 = auto from ood_gemm_probe_channels() */
} ood_gemm_channel_desc_t;

/* Execute C[M x N] = alpha * op(A) * op(B) + beta * C concurrently across `num_lanes`
 * heterogeneous channels (e.g. VNNI + Native FP16 + FP32 + GPU/NPU custom lane)
 * via `ood_mchan_run` (zero ad-hoc pthread_create, live EMA + Guided Tail-Decay).
 * Provide A_f32/B_f32 for FP32/Dual-I8/I8 lanes and/or A_f16/B_f16 for FP16 lanes. */
ood_status_t ood_gemm_multichannel(
    ood_cpu_pool_t                *pool,
    ood_gemm_trans_t               transA, ood_gemm_trans_t transB,
    int M, int N, int K,
    float alpha,
    const float *A_f32, const uint16_t *A_f16, int lda,
    const float *B_f32, const uint16_t *B_f16, int ldb,
    float beta,
    float *C_f32, int ldc,
    const ood_gemm_channel_desc_t *lanes,
    uint32_t                       num_lanes,
    ood_mchan_stats_t             *out_stats
);

#ifdef __cplusplus
}
#endif
#endif /* OOD_GEMM_H */
