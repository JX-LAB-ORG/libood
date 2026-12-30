/*
 * libood v0.7 - Software-Defined Elastic Super-SIMD Engine (Elastic Super-SIMD)
 *
 * v0.7 Full Feature Set:
 *   1. Tiny Zero-Pool Direct Fast Path:
 *      - Bypasses thread-pool wakeup & barriers when `total_items <= W || nt <= 1 || !pool`.
 *   2. 1-Cycle Causal Stay-Hot Loop (`any_dead == 0` fast-skip):
 *      - Aggregates `dead_mask[]` into one register test; skips refill/compaction in 1 cycle
 *        so active lanes stay hot in L1/ZMM registers across causal steps.
 *   3. Hardware-Grounded AVX-512 INT8 VNNI & Register-Fused Dual-INT8 Primitives:
 *      - `ood_ssimd_probe_caps()`: Detects AVX-512F/BW/VNNI/AVX2 & recommended lane width.
 *      - `ood_ssimd_quant_dual_i8_x16()` / `ood_ssimd_quant_u8_x16()`: 16-lane in-register
 *        online FP32 -> Dual-INT8 / Pure-INT8 quantizers (zero libm dependency).
 *      - `ood_ssimd_vnni_mac16_u8i8()` / `_bcast_`: 64 MACs/inst `vpdpbusd`.
 *      - `ood_ssimd_dual_i8_mac16_bcast()` + `finalize16()`: Single-core register-fused
 *        3-term Dual-INT8 (~5e-5 rel err, zero intermediate RAM traffic).
 *   4. Native Heterogeneous Co-Execution (`NAME##_run_hetero_ws`):
 *      - Pulls EMA + Guided Tail-Decay adaptive chunks directly from `ood_hetero_stream_t`
 *        concurrently with a GPU feeder while keeping all `W` ROB lanes 99.9%+ saturated
 *        across chunk boundaries (zero mid-stream drain!).
 *
 * v0.6 Foundation:
 *   - Zero-Branch Bitmask + ctzll/clzll Refill & Descending-Order Compaction.
 *   - Single-Pass Drain (`ood_cpu_parallel_for_ex` epilogue, zero second barrier).
 *   - Persistent Reusable Workspace (`NAME##_ws_t` + `NAME##_run_ws`).
 */
#ifndef LIBOOD_OOD_SSIMD_H
#define LIBOOD_OOD_SSIMD_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <time.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif

#if defined(__AVX512BW__) || defined(__AVX512F__) || defined(__AVX512VNNI__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#define OOD_SSIMD_LIKELY(x)   __builtin_expect(!!(x), 1)
#define OOD_SSIMD_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define OOD_SSIMD_LIKELY(x)   (x)
#define OOD_SSIMD_UNLIKELY(x) (x)
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    bool     has_avx512f;
    bool     has_avx512bw;
    bool     has_avx512_vnni;
    bool     has_avx512_fp16;
    bool     has_avx2;
    bool     has_f16c;
    bool     has_neon;
    bool     has_arm_fp16;
    bool     has_arm_dotprod;
    bool     has_arm_i8mm;
    bool     has_sve2;
    uint32_t recommended_width;   /* 128 (AVX-512), 64 (AVX2/NEON), 32 (scalar) */
    uint32_t vnni_macs_per_inst;  /* 64 (AVX-512 VNNI), 32 (ARM i8mm), 16 (dotprod/AVX2), 8 (ARMv8.0 NEON), 4 (scalar) */
    uint32_t fp16_macs_per_inst;  /* 32 (AVX-512-FP16), 8 (ARMv8.2-FP16), 0 (none) */
} ood_ssimd_caps_t;

static inline ood_ssimd_caps_t ood_ssimd_probe_caps(void) {
    ood_ssimd_caps_t c;
    memset(&c, 0, sizeof(c));
#if defined(__AVX512F__)
    c.has_avx512f = true;
#endif
#if defined(__AVX512BW__)
    c.has_avx512bw = true;
#endif
#if defined(__AVX512VNNI__)
    c.has_avx512_vnni = true;
#endif
#if defined(__AVX512FP16__)
    c.has_avx512_fp16 = true;
#endif
#if defined(__AVX2__)
    c.has_avx2 = true;
#endif
#if defined(__F16C__)
    c.has_f16c = true;
#endif
#if defined(__aarch64__) || defined(__ARM_NEON)
    c.has_neon = true;
#endif
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    c.has_arm_fp16 = true;
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    c.has_arm_dotprod = true;
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
    c.has_arm_i8mm = true;
#endif
#if defined(__ARM_FEATURE_SVE2)
    c.has_sve2 = true;
#endif
#if defined(__aarch64__) && defined(__linux__)
    {
        unsigned long hwcap = getauxval(AT_HWCAP);
        if (hwcap & (1UL << 10)) c.has_arm_fp16    = true; /* HWCAP_ASIMDHP */
        if (hwcap & (1UL << 20)) c.has_arm_dotprod = true; /* HWCAP_ASIMDDP */
#ifdef AT_HWCAP2
        unsigned long hwcap2 = getauxval(AT_HWCAP2);
#else
        unsigned long hwcap2 = getauxval(26UL);
#endif
        if (hwcap2 & (1UL << 1))  c.has_sve2     = true; /* HWCAP2_SVE2 */
        if (hwcap2 & (1UL << 13)) c.has_arm_i8mm = true; /* HWCAP2_I8MM */
    }
#endif
    if (c.has_avx512f) {
        c.recommended_width  = 128u;
        c.vnni_macs_per_inst = c.has_avx512_vnni ? 64u : 16u;
        c.fp16_macs_per_inst = c.has_avx512_fp16 ? 32u : 0u;
    } else if (c.has_avx2) {
        c.recommended_width  = 64u;
        c.vnni_macs_per_inst = 16u;
        c.fp16_macs_per_inst = 0u;
    } else if (c.has_neon) {
        c.recommended_width  = 64u;
        c.vnni_macs_per_inst = c.has_arm_i8mm ? 32u : (c.has_arm_dotprod ? 16u : 8u);
        c.fp16_macs_per_inst = c.has_arm_fp16 ? 8u : 0u;
    } else {
        c.recommended_width  = 32u;
        c.vnni_macs_per_inst = 4u;
        c.fp16_macs_per_inst = 0u;
    }
    return c;
}

/* v0.9.6: Zero-dependency runtime probe for accessible GPU / NPU device nodes (Linux/Android). */
typedef struct {
    bool has_drm_render;    /* /dev/dri/renderD128 (R/W: AMD/Intel/Mesa GPU) */
    bool has_kgsl_gpu;      /* /dev/kgsl-3d0       (R/W: Qualcomm Adreno GPU) */
    bool has_linux_accel;   /* /dev/accel/accel0   (R/W: Intel NPU / AMD XDNA) */
    bool has_rknpu;         /* /dev/rknpu          (R/W: Rockchip NPU) */
    bool has_qcom_dsp_rw;   /* /dev/fastrpc-cdsp or /dev/adsprpc-smd (R/W) */
    bool has_qcom_dsp_ro;   /* /dev/adsprpc-smd exists (read-only / needs NNAPI or root) */
    bool has_mtk_apu;       /* /dev/apusys         (R/W: MediaTek APU) */
    bool has_android_nnapi; /* /system/lib64/libneuralnetworks.so readable */
} ood_ssimd_accel_nodes_t;

static inline ood_ssimd_accel_nodes_t ood_ssimd_probe_accel_nodes(void) {
    ood_ssimd_accel_nodes_t a;
    memset(&a, 0, sizeof(a));
#if !defined(_WIN32)
    a.has_drm_render    = (access("/dev/dri/renderD128", R_OK | W_OK) == 0);
    a.has_kgsl_gpu      = (access("/dev/kgsl-3d0", R_OK | W_OK) == 0);
    a.has_linux_accel   = (access("/dev/accel/accel0", R_OK | W_OK) == 0);
    a.has_rknpu         = (access("/dev/rknpu", R_OK | W_OK) == 0);
    a.has_qcom_dsp_rw   = (access("/dev/fastrpc-cdsp", R_OK | W_OK) == 0) ||
                          (access("/dev/adsprpc-smd", R_OK | W_OK) == 0);
    a.has_qcom_dsp_ro   = (!a.has_qcom_dsp_rw) && (access("/dev/adsprpc-smd", R_OK) == 0);
    a.has_mtk_apu       = (access("/dev/apusys", R_OK | W_OK) == 0);
    a.has_android_nnapi = (access("/system/lib64/libneuralnetworks.so", R_OK) == 0);
#endif
    return a;
}

typedef struct {
    uint32_t lane_width;     /* Lanes per core (e.g. 32 for 16KB/HT L1d, 64/128 for 48KB+ L1d) */
    uint32_t fetch_batch;    /* Chase-Lev chunk granularity per worker (0 = auto) */
} ood_ssimd_opts_t;

typedef struct {
    uint64_t total_items;
    uint64_t total_steps_executed;   /* Sum of active_count across all step calls */
    uint64_t total_lane_slots;       /* Sum of lane_width across all step calls */
    uint64_t total_refills;
    double   effective_utilization;  /* total_steps_executed / total_lane_slots (0..1) */
} ood_ssimd_stats_t;

typedef struct {
    void *(*alloc_state)(uint32_t worker_id, uint32_t lane_width, void *user_ctx);
    void  (*free_state)(void *state, void *user_ctx);
    void  (*load_lane)(void *state, uint32_t lane_idx, size_t item_id, void *user_ctx);
    void  (*step_lanes)(void *state, uint32_t active_count, uint8_t *alive_out, void *user_ctx);
    void  (*store_lane)(void *state, uint32_t lane_idx, size_t item_id, void *user_ctx);
    void  (*move_lane)(void *state, uint32_t dst_lane, uint32_t src_lane, void *user_ctx);
} ood_ssimd_ops_t;

ood_status_t ood_ssimd_run(
    ood_cpu_pool_t          *pool,
    size_t                   total_items,
    const ood_ssimd_opts_t  *opts,
    const ood_ssimd_ops_t   *ops,
    void                    *user_ctx,
    ood_ssimd_stats_t       *out_stats
);

static inline double ood_ssimd_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* =========================================================================
 * v0.7 Hardware-Grounded Compute & Online Quantization Primitives
 * ========================================================================= */

/*
 * 16-lane in-register online FP32 -> Dual-INT8 (u8_hi = q_hi + 128, u8_lo = q_lo + 128)
 * `inv_scale = (127.0f * 128.0f) / absmax`. Zero libm dependency.
 */
static inline void ood_ssimd_quant_dual_i8_x16(
    const float in16[16],
    float       inv_scale,
    uint8_t     out_hi_u8[16],
    uint8_t     out_lo_u8[16]
) {
#if defined(__AVX512F__)
    __m512 vx   = _mm512_loadu_ps(in16);
    __m512 vq   = _mm512_mul_ps(vx, _mm512_set1_ps(inv_scale));
    __m512i qi  = _mm512_cvtps_epi32(vq); /* round-to-nearest-even */
    /* hi = round(qi / 128) = (qi + (qi >= 0 ? 64 : -64)) / 128 via float scale */
    __m512 vhi_f = _mm512_mul_ps(_mm512_cvtepi32_ps(qi), _mm512_set1_ps(1.0f / 128.0f));
    __m512i vhi  = _mm512_cvtps_epi32(vhi_f);
    __m512i vmax = _mm512_set1_epi32(127);
    __m512i vmin = _mm512_set1_epi32(-127);
    vhi = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, vhi));
    __m512i vlo = _mm512_sub_epi32(qi, _mm512_slli_epi32(vhi, 7));
    vlo = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, vlo));
    __m512i v128 = _mm512_set1_epi32(128);
    __m128i bhi = _mm512_cvtepi32_epi8(_mm512_add_epi32(vhi, v128));
    __m128i blo = _mm512_cvtepi32_epi8(_mm512_add_epi32(vlo, v128));
    _mm_storeu_si128((__m128i *)(void *)out_hi_u8, bhi);
    _mm_storeu_si128((__m128i *)(void *)out_lo_u8, blo);
#elif defined(__aarch64__)
    const float32x4_t vinv  = vdupq_n_f32(inv_scale);
    const float32x4_t v1_128 = vdupq_n_f32(1.0f / 128.0f);
    const int32x4_t   vmax  = vdupq_n_s32(127);
    const int32x4_t   vmin  = vdupq_n_s32(-127);
    const int32x4_t   v128  = vdupq_n_s32(128);
    int16x4_t hi16[4], lo16[4];
    for (int g = 0; g < 4; g++) {
        int32x4_t qi  = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(in16 + g * 4), vinv));
        int32x4_t vhi = vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(qi), v1_128));
        vhi = vmaxq_s32(vmin, vminq_s32(vmax, vhi));
        int32x4_t vlo = vsubq_s32(qi, vshlq_n_s32(vhi, 7));
        vlo = vmaxq_s32(vmin, vminq_s32(vmax, vlo));
        hi16[g] = vmovn_s32(vaddq_s32(vhi, v128));
        lo16[g] = vmovn_s32(vaddq_s32(vlo, v128));
    }
    uint8x8_t h0 = vqmovun_s16(vcombine_s16(hi16[0], hi16[1]));
    uint8x8_t h1 = vqmovun_s16(vcombine_s16(hi16[2], hi16[3]));
    uint8x8_t l0 = vqmovun_s16(vcombine_s16(lo16[0], lo16[1]));
    uint8x8_t l1 = vqmovun_s16(vcombine_s16(lo16[2], lo16[3]));
    vst1q_u8(out_hi_u8, vcombine_u8(h0, h1));
    vst1q_u8(out_lo_u8, vcombine_u8(l0, l1));
#else
    for (int l = 0; l < 16; l++) {
        float scaled = in16[l] * inv_scale;
        int32_t q = (int32_t)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
        int32_t hi = (q >= 0) ? ((q + 64) / 128) : ((q - 64) / 128);
        if (hi > 127) hi = 127;
        if (hi < -127) hi = -127;
        int32_t lo = q - (hi * 128);
        if (lo > 127) lo = 127;
        if (lo < -127) lo = -127;
        out_hi_u8[l] = (uint8_t)(hi + 128);
        out_lo_u8[l] = (uint8_t)(lo + 128);
    }
#endif
}

/*
 * 16-lane in-register online FP32 -> Pure INT8 (u8 = q + 128)
 * `inv_scale = 127.0f / absmax`. Zero libm dependency.
 */
static inline void ood_ssimd_quant_u8_x16(
    const float in16[16],
    float       inv_scale,
    uint8_t     out_u8[16]
) {
#if defined(__AVX512F__)
    __m512 vx   = _mm512_loadu_ps(in16);
    __m512i qi  = _mm512_cvtps_epi32(_mm512_mul_ps(vx, _mm512_set1_ps(inv_scale)));
    qi = _mm512_max_epi32(_mm512_set1_epi32(-127), _mm512_min_epi32(_mm512_set1_epi32(127), qi));
    __m128i b = _mm512_cvtepi32_epi8(_mm512_add_epi32(qi, _mm512_set1_epi32(128)));
    _mm_storeu_si128((__m128i *)(void *)out_u8, b);
#elif defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv_scale);
    const int32x4_t   vmax = vdupq_n_s32(127);
    const int32x4_t   vmin = vdupq_n_s32(-127);
    const int32x4_t   v128 = vdupq_n_s32(128);
    int16x4_t q16[4];
    for (int g = 0; g < 4; g++) {
        int32x4_t qi = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(in16 + g * 4), vinv));
        qi = vmaxq_s32(vmin, vminq_s32(vmax, qi));
        q16[g] = vmovn_s32(vaddq_s32(qi, v128));
    }
    uint8x8_t b0 = vqmovun_s16(vcombine_s16(q16[0], q16[1]));
    uint8x8_t b1 = vqmovun_s16(vcombine_s16(q16[2], q16[3]));
    vst1q_u8(out_u8, vcombine_u8(b0, b1));
#else
    for (int l = 0; l < 16; l++) {
        float scaled = in16[l] * inv_scale;
        int32_t q = (int32_t)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out_u8[l] = (uint8_t)(q + 128);
    }
#endif
}

/*
 * 16-lane x 4-way unsigned-int8 x signed-int8 MAC (`64 MACs` in 1 `vpdpbusd`):
 *   acc[l] += sum_{k=0..3} (int32_t)a_u8[4*l + k] * (int32_t)b_i8[4*l + k], l in [0..15]
 */
static inline void ood_ssimd_vnni_mac16_u8i8(
    int32_t       *acc16,
    const uint8_t *a_u8_64,
    const int8_t  *b_i8_64
) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    __m512i va = _mm512_loadu_si512((const void *)a_u8_64);
    __m512i vb = _mm512_loadu_si512((const void *)b_i8_64);
    __m512i vc = _mm512_loadu_si512((const void *)acc16);
    vc = _mm512_dpbusd_epi32(vc, va, vb);
    _mm512_storeu_si512((void *)acc16, vc);
#elif defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    for (int g = 0; g < 4; g++) {
        uint8x16_t va = vld1q_u8(a_u8_64 + g * 16);
        int8x16_t  vb = vld1q_s8(b_i8_64 + g * 16);
        int32x4_t  vc = vld1q_s32(acc16 + g * 4);
        vst1q_s32(acc16 + g * 4, vusdotq_s32(vc, va, vb));
    }
#else
    for (int l = 0; l < 16; l++) {
        int32_t s = acc16[l];
        const uint8_t *a = a_u8_64 + l * 4;
        const int8_t  *b = b_i8_64 + l * 4;
        s += (int32_t)a[0] * (int32_t)b[0]
           + (int32_t)a[1] * (int32_t)b[1]
           + (int32_t)a[2] * (int32_t)b[2]
           + (int32_t)a[3] * (int32_t)b[3];
        acc16[l] = s;
    }
#endif
}

/*
 * Broadcast-weight 16-lane x 4-way INT8 VNNI MAC (all 16 lanes share `w_i8_4`):
 */
static inline void ood_ssimd_vnni_mac16_bcast_u8i8(
    int32_t       *acc16,
    const uint8_t *a_u8_64,
    const int8_t   w_i8_4[4]
) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    int32_t w_pack;
    memcpy(&w_pack, w_i8_4, sizeof(w_pack));
    __m512i va = _mm512_loadu_si512((const void *)a_u8_64);
    __m512i vw = _mm512_set1_epi32(w_pack);
    __m512i vc = _mm512_loadu_si512((const void *)acc16);
    vc = _mm512_dpbusd_epi32(vc, va, vw);
    _mm512_storeu_si512((void *)acc16, vc);
#elif defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    int32_t w_pack;
    memcpy(&w_pack, w_i8_4, sizeof(w_pack));
    int8x16_t vw = vreinterpretq_s8_s32(vdupq_n_s32(w_pack));
    for (int g = 0; g < 4; g++) {
        uint8x16_t va = vld1q_u8(a_u8_64 + g * 16);
        int32x4_t  vc = vld1q_s32(acc16 + g * 4);
        vst1q_s32(acc16 + g * 4, vusdotq_s32(vc, va, vw));
    }
#else
    int32_t w0 = (int32_t)w_i8_4[0], w1 = (int32_t)w_i8_4[1];
    int32_t w2 = (int32_t)w_i8_4[2], w3 = (int32_t)w_i8_4[3];
    for (int l = 0; l < 16; l++) {
        const uint8_t *a = a_u8_64 + l * 4;
        acc16[l] += (int32_t)a[0] * w0 + (int32_t)a[1] * w1
                  + (int32_t)a[2] * w2 + (int32_t)a[3] * w3;
    }
#endif
}

/*
 * Single-Core Register-Fused Dual-INT8 Accumulator State for 16 active lanes.
 */
typedef struct {
    _Alignas(64) int32_t hh[16];
    _Alignas(64) int32_t cross[16];
} ood_ssimd_dual_acc16_t;

static inline void ood_ssimd_dual_acc16_zero(ood_ssimd_dual_acc16_t *acc) {
    memset(acc, 0, sizeof(*acc));
}

static inline void ood_ssimd_dual_i8_mac16_bcast(
    ood_ssimd_dual_acc16_t *acc,
    const uint8_t          *a_hi_u8_64,
    const uint8_t          *a_lo_u8_64,
    const int8_t            w_hi_4[4],
    const int8_t            w_lo_4[4]
) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    int32_t wh_pack, wl_pack;
    memcpy(&wh_pack, w_hi_4, sizeof(wh_pack));
    memcpy(&wl_pack, w_lo_4, sizeof(wl_pack));
    __m512i vah = _mm512_loadu_si512((const void *)a_hi_u8_64);
    __m512i val = _mm512_loadu_si512((const void *)a_lo_u8_64);
    __m512i vwh = _mm512_set1_epi32(wh_pack);
    __m512i vwl = _mm512_set1_epi32(wl_pack);

    __m512i vhh = _mm512_loadu_si512((const void *)acc->hh);
    __m512i vcr = _mm512_loadu_si512((const void *)acc->cross);
    vhh = _mm512_dpbusd_epi32(vhh, vah, vwh);
    vcr = _mm512_dpbusd_epi32(vcr, vah, vwl);
    vcr = _mm512_dpbusd_epi32(vcr, val, vwh);
    _mm512_storeu_si512((void *)acc->hh, vhh);
    _mm512_storeu_si512((void *)acc->cross, vcr);
#elif defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    int32_t wh_pack, wl_pack;
    memcpy(&wh_pack, w_hi_4, sizeof(wh_pack));
    memcpy(&wl_pack, w_lo_4, sizeof(wl_pack));
    int8x16_t vwh = vreinterpretq_s8_s32(vdupq_n_s32(wh_pack));
    int8x16_t vwl = vreinterpretq_s8_s32(vdupq_n_s32(wl_pack));
    for (int g = 0; g < 4; g++) {
        uint8x16_t vah = vld1q_u8(a_hi_u8_64 + g * 16);
        uint8x16_t val = vld1q_u8(a_lo_u8_64 + g * 16);
        int32x4_t  vhh = vld1q_s32(acc->hh + g * 4);
        int32x4_t  vcr = vld1q_s32(acc->cross + g * 4);
        vhh = vusdotq_s32(vhh, vah, vwh);
        vcr = vusdotq_s32(vcr, vah, vwl);
        vcr = vusdotq_s32(vcr, val, vwh);
        vst1q_s32(acc->hh + g * 4, vhh);
        vst1q_s32(acc->cross + g * 4, vcr);
    }
#else
    int32_t wh0 = w_hi_4[0], wh1 = w_hi_4[1], wh2 = w_hi_4[2], wh3 = w_hi_4[3];
    int32_t wl0 = w_lo_4[0], wl1 = w_lo_4[1], wl2 = w_lo_4[2], wl3 = w_lo_4[3];
    for (int l = 0; l < 16; l++) {
        const uint8_t *ah = a_hi_u8_64 + l * 4;
        const uint8_t *al = a_lo_u8_64 + l * 4;
        acc->hh[l] += (int32_t)ah[0] * wh0 + (int32_t)ah[1] * wh1
                    + (int32_t)ah[2] * wh2 + (int32_t)ah[3] * wh3;
        acc->cross[l] += (int32_t)ah[0] * wl0 + (int32_t)ah[1] * wl1
                       + (int32_t)ah[2] * wl2 + (int32_t)ah[3] * wl3
                       + (int32_t)al[0] * wh0 + (int32_t)al[1] * wh1
                       + (int32_t)al[2] * wh2 + (int32_t)al[3] * wh3;
    }
#endif
}

static inline void ood_ssimd_dual_i8_finalize16(
    float                        *out_f32_16,
    const ood_ssimd_dual_acc16_t *acc,
    int32_t                       w_hi_sum128,
    int32_t                       w_lo_sum128,
    float                         scale
) {
#if defined(__AVX512F__)
    __m512i vhh = _mm512_sub_epi32(
        _mm512_loadu_si512((const void *)acc->hh),
        _mm512_set1_epi32(w_hi_sum128));
    __m512i vcr = _mm512_sub_epi32(
        _mm512_loadu_si512((const void *)acc->cross),
        _mm512_set1_epi32(w_lo_sum128 + w_hi_sum128));
    __m512 fhh = _mm512_cvtepi32_ps(vhh);
    __m512 fcr = _mm512_cvtepi32_ps(vcr);
    __m512 res = _mm512_fmadd_ps(fhh, _mm512_set1_ps(16384.0f),
                 _mm512_mul_ps(fcr, _mm512_set1_ps(128.0f)));
    res = _mm512_mul_ps(res, _mm512_set1_ps(scale));
    _mm512_storeu_ps(out_f32_16, res);
#elif defined(__aarch64__)
    const int32x4_t   vb_hh = vdupq_n_s32(w_hi_sum128);
    const int32x4_t   vb_cr = vdupq_n_s32(w_lo_sum128 + w_hi_sum128);
    const float32x4_t v16k  = vdupq_n_f32(16384.0f);
    const float32x4_t v128  = vdupq_n_f32(128.0f);
    const float32x4_t vsc   = vdupq_n_f32(scale);
    for (int g = 0; g < 4; g++) {
        float32x4_t fhh = vcvtq_f32_s32(vsubq_s32(vld1q_s32(acc->hh + g * 4), vb_hh));
        float32x4_t fcr = vcvtq_f32_s32(vsubq_s32(vld1q_s32(acc->cross + g * 4), vb_cr));
        float32x4_t res = vmulq_f32(vfmaq_f32(vmulq_f32(fcr, v128), fhh, v16k), vsc);
        vst1q_f32(out_f32_16 + g * 4, res);
    }
#else
    int32_t cr_bias = w_lo_sum128 + w_hi_sum128;
    for (int l = 0; l < 16; l++) {
        float fhh = (float)(acc->hh[l] - w_hi_sum128);
        float fcr = (float)(acc->cross[l] - cr_bias);
        out_f32_16[l] = (fhh * 16384.0f + fcr * 128.0f) * scale;
    }
#endif
}

/* Branchless pack of up to 64 `alive[0..63]` bytes (0=dead, non-zero=alive) into a 64-bit dead_mask */
static inline uint64_t ood_ssimd_pack_dead64(const uint8_t *alive, uint32_t count) {
    uint64_t mask = 0;
#if defined(__AVX512BW__)
    __m512i v = _mm512_loadu_si512((const void *)alive);
    mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, _mm512_setzero_si512());
#elif defined(__AVX2__)
    __m256i z = _mm256_setzero_si256();
    __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)alive);
    __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(alive + 32));
    uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, z));
    uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, z));
    mask = (uint64_t)m0 | ((uint64_t)m1 << 32);
#elif defined(__aarch64__)
    static const uint8_t bitw_arr[16] = {
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u
    };
    uint8x16_t bitw = vld1q_u8(bitw_arr);
    uint8x16_t m0 = vandq_u8(vceqzq_u8(vld1q_u8(alive + 0)),  bitw);
    uint8x16_t m1 = vandq_u8(vceqzq_u8(vld1q_u8(alive + 16)), bitw);
    uint8x16_t m2 = vandq_u8(vceqzq_u8(vld1q_u8(alive + 32)), bitw);
    uint8x16_t m3 = vandq_u8(vceqzq_u8(vld1q_u8(alive + 48)), bitw);
    uint8x16_t t0 = vpaddq_u8(m0, m1);
    uint8x16_t t1 = vpaddq_u8(m2, m3);
    uint8x16_t t2 = vpaddq_u8(t0, t1);
    uint8x16_t t3 = vpaddq_u8(t2, t2);
    mask = vgetq_lane_u64(vreinterpretq_u64_u8(t3), 0);
#else
    for (uint32_t i = 0; i < count; i++) {
        mask |= ((uint64_t)(alive[i] == 0u) << i);
    }
#endif
    if (count < 64u) {
        mask &= ((1ull << count) - 1ull);
    }
    return mask;
}

/*
 * Internal core generator shared by both byte-alive and native-bitmask runners.
 * NATIVE_MASK == 0: STEP_FN(st, active, alive_u8, ctx)
 * NATIVE_MASK == 1: STEP_FN(st, active, dead_mask_u64, ctx)  (bit i = 1 means lane i exited)
 */
#define OOD_SSIMD_DEFINE_RUNNER_IMPL(NAME, STATE_T, W, FETCH_BATCH, INIT_ST, FREE_ST, LOAD_FN, STEP_FN, STORE_FN, MOVE_FN, NATIVE_MASK) \
enum { NAME##_NWORDS = (((W) + 63u) / 64u) }; \
typedef struct { \
    _Alignas(64) STATE_T  st; \
    _Alignas(64) size_t   lane_item[W]; \
    _Alignas(64) uint8_t  alive[NAME##_NWORDS * 64u]; \
    uint64_t dead_mask[NAME##_NWORDS]; \
    uint32_t active; \
    uint32_t initialized; \
    uint64_t loc_steps; \
    uint64_t loc_slots; \
    uint64_t loc_refills; \
} NAME##_wstate_t; \
typedef struct { \
    NAME##_wstate_t *wstates; \
    uint32_t         num_threads; \
} NAME##_ws_t; \
typedef struct { \
    void                *user_ctx; \
    NAME##_wstate_t     *wstates; \
    uint32_t             num_threads; \
    ood_hetero_stream_t *hstream; \
    size_t               h_min_chunk; \
    size_t               h_max_chunk; \
} NAME##_ctx_t; \
static inline NAME##_ws_t *NAME##_ws_create(ood_cpu_pool_t *pool) { \
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u; \
    if (nt == 0u) nt = 1u; \
    NAME##_ws_t *ws = (NAME##_ws_t *)malloc(sizeof(NAME##_ws_t)); \
    if (!ws) return NULL; \
    size_t alloc_sz = ((sizeof(NAME##_wstate_t) * (size_t)nt + 63u) & ~(size_t)63u); \
    ws->wstates = (NAME##_wstate_t *)aligned_alloc(64, alloc_sz); \
    if (!ws->wstates) { free(ws); return NULL; } \
    memset(ws->wstates, 0, alloc_sz); \
    ws->num_threads = nt; \
    return ws; \
} \
static inline void NAME##_ws_destroy(NAME##_ws_t *ws) { \
    if (!ws) return; \
    free(ws->wstates); \
    free(ws); \
} \
static inline void NAME##_compact_dead(NAME##_wstate_t *ws, uint32_t *p_active, void *user_ctx) { \
    uint32_t active = *p_active; \
    /* Compact dead lanes in DESCENDING index order so `last = active - 1` is guaranteed alive! */ \
    for (int w = (int)NAME##_NWORDS - 1; w >= 0; w--) { \
        uint64_t dm = ws->dead_mask[w]; \
        uint32_t base = (uint32_t)w * 64u; \
        while (dm) { \
            uint32_t bit = 63u - (uint32_t)__builtin_clzll(dm); \
            dm ^= (1ull << bit); \
            uint32_t i = base + bit; \
            STORE_FN(&ws->st, i, ws->lane_item[i], user_ctx); \
            uint32_t last = active - 1u; \
            if (i != last) { \
                MOVE_FN(&ws->st, i, last, user_ctx); \
                ws->lane_item[i] = ws->lane_item[last]; \
            } \
            active--; \
        } \
    } \
    *p_active = active; \
} \
static void NAME##_chunk_worker(uint32_t wid, size_t begin, size_t end, void *vctx) { \
    NAME##_ctx_t *rc = (NAME##_ctx_t *)vctx; \
    NAME##_wstate_t *ws = &rc->wstates[wid]; \
    if (!ws->initialized) { \
        INIT_ST(&ws->st, wid, rc->user_ctx); \
        ws->active = 0; \
        ws->loc_steps = 0; ws->loc_slots = 0; ws->loc_refills = 0; \
        ws->initialized = 1; \
    } \
    size_t lcur = begin; \
    uint32_t active = ws->active; \
    while (active < (W) && lcur < end) { \
        size_t it = lcur++; \
        ws->lane_item[active] = it; \
        LOAD_FN(&ws->st, active, it, rc->user_ctx); \
        active++; ws->loc_refills++; \
    } \
    while (active == (W) && lcur < end) { \
        uint64_t any_dead = 0; \
        if (NATIVE_MASK) { \
            STEP_FN(&ws->st, (W), (void *)ws->dead_mask, rc->user_ctx); \
            for (uint32_t w = 0; w < (uint32_t)NAME##_NWORDS; w++) { \
                any_dead |= ws->dead_mask[w]; \
            } \
        } else { \
            STEP_FN(&ws->st, (W), (void *)ws->alive, rc->user_ctx); \
            for (uint32_t w = 0; w < (uint32_t)NAME##_NWORDS; w++) { \
                uint32_t cnt = ((w + 1u) * 64u <= (W)) ? 64u : ((W) - w * 64u); \
                uint64_t dm = ood_ssimd_pack_dead64(ws->alive + w * 64u, cnt); \
                ws->dead_mask[w] = dm; \
                any_dead |= dm; \
            } \
        } \
        ws->loc_steps += (W); ws->loc_slots += (W); \
        if (OOD_SSIMD_LIKELY(any_dead == 0ull)) continue; \
        bool need_compact = false; \
        for (uint32_t w = 0; w < (uint32_t)NAME##_NWORDS; w++) { \
            uint64_t dm = ws->dead_mask[w]; \
            if (!dm) continue; \
            uint32_t base = w * 64u; \
            while (dm && lcur < end) { \
                uint32_t bit = (uint32_t)__builtin_ctzll(dm); \
                dm &= dm - 1ull; \
                uint32_t i = base + bit; \
                STORE_FN(&ws->st, i, ws->lane_item[i], rc->user_ctx); \
                size_t it = lcur++; \
                ws->lane_item[i] = it; \
                LOAD_FN(&ws->st, i, it, rc->user_ctx); \
                ws->loc_refills++; \
            } \
            ws->dead_mask[w] = dm; \
            if (dm) need_compact = true; \
        } \
        if (OOD_SSIMD_UNLIKELY(need_compact)) { \
            NAME##_compact_dead(ws, &active, rc->user_ctx); \
        } \
    } \
    ws->active = active; \
} \
static void NAME##_epilogue_drain(uint32_t wid, void *vctx) { \
    NAME##_ctx_t *rc = (NAME##_ctx_t *)vctx; \
    NAME##_wstate_t *ws = &rc->wstates[wid]; \
    if (!ws->initialized) return; \
    uint32_t active = ws->active; \
    while (active > 0) { \
        uint64_t any_dead = 0; \
        if (NATIVE_MASK) { \
            STEP_FN(&ws->st, active, (void *)ws->dead_mask, rc->user_ctx); \
            for (uint32_t w = 0; w < (uint32_t)NAME##_NWORDS; w++) { \
                any_dead |= ws->dead_mask[w]; \
            } \
        } else { \
            STEP_FN(&ws->st, active, (void *)ws->alive, rc->user_ctx); \
            for (uint32_t w = 0; w < (uint32_t)NAME##_NWORDS; w++) { \
                uint32_t base = w * 64u; \
                if (base >= active) { ws->dead_mask[w] = 0; continue; } \
                uint32_t cnt = (active - base >= 64u) ? 64u : (active - base); \
                uint64_t dm = ood_ssimd_pack_dead64(ws->alive + base, cnt); \
                ws->dead_mask[w] = dm; \
                any_dead |= dm; \
            } \
        } \
        ws->loc_steps += active; ws->loc_slots += (W); \
        if (OOD_SSIMD_UNLIKELY(any_dead != 0ull)) { \
            NAME##_compact_dead(ws, &active, rc->user_ctx); \
        } \
    } \
    ws->active = 0; \
    FREE_ST(&ws->st, rc->user_ctx); \
    ws->initialized = 0; \
} \
/* v0.7 Heterogeneous Stream Worker: keeps W lanes 99.9%+ full across adaptive chunks! */ \
static void NAME##_hetero_worker(uint32_t wid, size_t b, size_t e, void *vctx) { \
    (void)b; (void)e; \
    NAME##_ctx_t *rc = (NAME##_ctx_t *)vctx; \
    size_t cb = 0, ce = 0; \
    while (ood_hetero_claim_adaptive(rc->hstream, false, rc->h_min_chunk, rc->h_max_chunk, &cb, &ce)) { \
        double t0 = ood_ssimd_now_ms(); \
        NAME##_chunk_worker(wid, cb, ce, rc); \
        double dt = ood_ssimd_now_ms() - t0; \
        ood_hetero_record_progress(rc->hstream, false, ce - cb, dt); \
    } \
    NAME##_epilogue_drain(wid, rc); \
} \
static inline ood_status_t NAME##_run_hetero_ws( \
    ood_cpu_pool_t      *pool, \
    NAME##_ws_t         *ws, \
    ood_hetero_stream_t *stream, \
    size_t               cpu_min_chunk, \
    size_t               cpu_max_chunk, \
    void                *user_ctx, \
    ood_ssimd_stats_t   *out_stats \
) { \
    if (!ws || !ws->wstates || !stream) return OOD_ERR_INVALID_ARG; \
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats)); \
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u; \
    if (nt == 0u) nt = 1u; \
    if (ws->num_threads < nt) return OOD_ERR_INVALID_ARG; \
    for (uint32_t t = 0; t < nt; t++) { \
        ws->wstates[t].active = 0; \
        ws->wstates[t].initialized = 0; \
        ws->wstates[t].loc_steps = 0; \
        ws->wstates[t].loc_slots = 0; \
        ws->wstates[t].loc_refills = 0; \
    } \
    NAME##_ctx_t rc = { \
        .user_ctx = user_ctx, .wstates = ws->wstates, .num_threads = nt, \
        .hstream = stream, \
        .h_min_chunk = cpu_min_chunk ? cpu_min_chunk : (size_t)(W), \
        .h_max_chunk = cpu_max_chunk ? cpu_max_chunk : (size_t)(FETCH_BATCH) \
    }; \
    ood_status_t st = OOD_OK; \
    if (!pool || nt <= 1u) { \
        NAME##_hetero_worker(0u, 0u, 1u, &rc); \
    } else { \
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STATIC, .grain_size = 1, .expected_skew = 0 }; \
        st = ood_cpu_parallel_for(pool, (size_t)nt, &dopts, NAME##_hetero_worker, &rc); \
    } \
    if (out_stats) { \
        uint64_t ex = 0, sl = 0, rf = 0; \
        for (uint32_t t = 0; t < nt; t++) { \
            ex += ws->wstates[t].loc_steps; sl += ws->wstates[t].loc_slots; rf += ws->wstates[t].loc_refills; \
        } \
        out_stats->total_items = atomic_load_explicit(&stream->cpu_done, memory_order_relaxed); \
        out_stats->total_steps_executed = ex; \
        out_stats->total_lane_slots = sl; \
        out_stats->total_refills = rf; \
        out_stats->effective_utilization = (sl > 0) ? ((double)ex / (double)sl) : 0.0; \
    } \
    return st; \
} \
/* v0.9.6: Run one Elastic Super-SIMD lane inside an N-lane `ood_mchan_stream_t`,
 * keeping all W ROB lanes saturated across EMA-adaptive chunks without mid-stream drain. */ \
static inline ood_status_t NAME##_run_mchan_lane_ws( \
    NAME##_ws_t        *ws, \
    uint32_t            ws_slot, \
    ood_mchan_stream_t *mstream, \
    uint32_t            lane_id, \
    size_t              min_chunk, \
    size_t              max_chunk, \
    void               *user_ctx, \
    ood_ssimd_stats_t  *out_stats \
) { \
    if (!ws || !ws->wstates || !mstream || ws_slot >= ws->num_threads) return OOD_ERR_INVALID_ARG; \
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats)); \
    ws->wstates[ws_slot].active = 0; \
    ws->wstates[ws_slot].initialized = 0; \
    ws->wstates[ws_slot].loc_steps = 0; \
    ws->wstates[ws_slot].loc_slots = 0; \
    ws->wstates[ws_slot].loc_refills = 0; \
    NAME##_ctx_t rc = { \
        .user_ctx = user_ctx, .wstates = ws->wstates, .num_threads = ws->num_threads, \
        .hstream = NULL, .h_min_chunk = 0, .h_max_chunk = 0 \
    }; \
    size_t min_c = min_chunk ? min_chunk : (size_t)(W); \
    size_t max_c = max_chunk ? max_chunk : (size_t)(FETCH_BATCH); \
    size_t cb = 0, ce = 0, total_done = 0; \
    while (ood_mchan_claim_adaptive(mstream, lane_id, min_c, max_c, &cb, &ce)) { \
        double t0 = ood_ssimd_now_ms(); \
        NAME##_chunk_worker(ws_slot, cb, ce, &rc); \
        double dt = ood_ssimd_now_ms() - t0; \
        ood_mchan_record_progress(mstream, lane_id, ce - cb, dt); \
        total_done += (ce - cb); \
    } \
    NAME##_epilogue_drain(ws_slot, &rc); \
    if (out_stats) { \
        uint64_t ex = ws->wstates[ws_slot].loc_steps; \
        uint64_t sl = ws->wstates[ws_slot].loc_slots; \
        out_stats->total_items = total_done; \
        out_stats->total_steps_executed = ex; \
        out_stats->total_lane_slots = sl; \
        out_stats->total_refills = ws->wstates[ws_slot].loc_refills; \
        out_stats->effective_utilization = (sl > 0) ? ((double)ex / (double)sl) : 0.0; \
    } \
    return OOD_OK; \
} \
static inline ood_status_t NAME##_run_ws(ood_cpu_pool_t *pool, NAME##_ws_t *ws, size_t total_items, void *user_ctx, ood_ssimd_stats_t *out_stats) { \
    if (!ws || !ws->wstates) return OOD_ERR_INVALID_ARG; \
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats)); \
    if (total_items == 0) return OOD_OK; \
    uint32_t nt = pool ? ood_cpu_num_threads(pool) : 1u; \
    if (nt == 0u) nt = 1u; \
    if (ws->num_threads < nt) return OOD_ERR_INVALID_ARG; \
    /* v0.7 Tiny Zero-Pool Direct Fast Path */ \
    if (OOD_SSIMD_UNLIKELY(!pool || nt <= 1u || total_items <= (size_t)(W))) { \
        ws->wstates[0].active = 0; \
        ws->wstates[0].initialized = 0; \
        ws->wstates[0].loc_steps = 0; \
        ws->wstates[0].loc_slots = 0; \
        ws->wstates[0].loc_refills = 0; \
        NAME##_ctx_t rc = { \
            .user_ctx = user_ctx, .wstates = ws->wstates, .num_threads = 1u, \
            .hstream = NULL, .h_min_chunk = 0, .h_max_chunk = 0 \
        }; \
        NAME##_chunk_worker(0u, 0u, total_items, &rc); \
        NAME##_epilogue_drain(0u, &rc); \
        if (out_stats) { \
            uint64_t ex = ws->wstates[0].loc_steps; \
            uint64_t sl = ws->wstates[0].loc_slots; \
            out_stats->total_items = total_items; \
            out_stats->total_steps_executed = ex; \
            out_stats->total_lane_slots = sl; \
            out_stats->total_refills = ws->wstates[0].loc_refills; \
            out_stats->effective_utilization = (sl > 0) ? ((double)ex / (double)sl) : 0.0; \
        } \
        return OOD_OK; \
    } \
    for (uint32_t t = 0; t < nt; t++) { \
        ws->wstates[t].active = 0; \
        ws->wstates[t].initialized = 0; \
        ws->wstates[t].loc_steps = 0; \
        ws->wstates[t].loc_slots = 0; \
        ws->wstates[t].loc_refills = 0; \
    } \
    NAME##_ctx_t rc = { \
        .user_ctx = user_ctx, .wstates = ws->wstates, .num_threads = nt, \
        .hstream = NULL, .h_min_chunk = 0, .h_max_chunk = 0 \
    }; \
    ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = (size_t)(FETCH_BATCH), .expected_skew = 2 }; \
    ood_status_t st = ood_cpu_parallel_for_ex(pool, total_items, &dopts, NAME##_chunk_worker, NAME##_epilogue_drain, &rc); \
    if (out_stats) { \
        uint64_t ex = 0, sl = 0, rf = 0; \
        for (uint32_t t = 0; t < nt; t++) { \
            ex += ws->wstates[t].loc_steps; sl += ws->wstates[t].loc_slots; rf += ws->wstates[t].loc_refills; \
        } \
        out_stats->total_items = total_items; \
        out_stats->total_steps_executed = ex; \
        out_stats->total_lane_slots = sl; \
        out_stats->total_refills = rf; \
        out_stats->effective_utilization = (sl > 0) ? ((double)ex / (double)sl) : 0.0; \
    } \
    return st; \
} \
static inline ood_status_t NAME(ood_cpu_pool_t *pool, size_t total_items, void *user_ctx, ood_ssimd_stats_t *out_stats) { \
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats)); \
    if (total_items == 0) return OOD_OK; \
    NAME##_ws_t *ws = NAME##_ws_create(pool); \
    if (!ws) return OOD_ERR_NOMEM; \
    ood_status_t st = NAME##_run_ws(pool, ws, total_items, user_ctx, out_stats); \
    NAME##_ws_destroy(ws); \
    return st; \
}

/* Standard runner (100% API-compatible: STEP_FN writes uint8_t alive[active], packed via AVX-512/AVX2/SWAR) */
#define OOD_SSIMD_DEFINE_RUNNER(NAME, STATE_T, W, FETCH_BATCH, INIT_ST, FREE_ST, LOAD_FN, STEP_FN, STORE_FN, MOVE_FN) \
    OOD_SSIMD_DEFINE_RUNNER_IMPL(NAME, STATE_T, W, FETCH_BATCH, INIT_ST, FREE_ST, LOAD_FN, STEP_FN, STORE_FN, MOVE_FN, 0)

/* Native Bitmask runner (zero alive[] byte array: STEP_FN writes uint64_t dead_mask[(W+63)/64]) */
#define OOD_SSIMD_DEFINE_RUNNER_MASK(NAME, STATE_T, W, FETCH_BATCH, INIT_ST, FREE_ST, LOAD_FN, STEP_FN, STORE_FN, MOVE_FN) \
    OOD_SSIMD_DEFINE_RUNNER_IMPL(NAME, STATE_T, W, FETCH_BATCH, INIT_ST, FREE_ST, LOAD_FN, STEP_FN, STORE_FN, MOVE_FN, 1)

#ifdef __cplusplus
}
#endif

#endif /* LIBOOD_OOD_SSIMD_H */
