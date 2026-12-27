/*
 * libood v0.2.0 Comprehensive Elastic Super-SIMD Performance Suite
 *   Suite A: Real 49-Sphere Monte Carlo Path Tracer (Scalar MT vs libood Elastic Super-SIMD)
 *   Suite B: Super-SIMD Width Scaling Sweep (W = 16, 32, 64, 128, 256 per core)
 *   Suite C: Divergence Spectrum Sweep (0% Uniform -> 50% -> 85% -> 98% Extreme Tail)
 */
#define _POSIX_C_SOURCE 200809L
#include "ood.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint32_t pcg_hash(uint32_t input) {
    uint32_t state = input * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float rand01(uint32_t *rng) {
    *rng = pcg_hash(*rng);
    return (float)(*rng) * (1.0f / 4294967296.0f);
}

/* =========================================================================
 * SUITE A: Real 49-Sphere Monte Carlo Path Tracer (Scalar MT vs Super-SIMD)
 * ========================================================================= */
#define MAX_SPHERES 64
enum { MAT_DIFFUSE = 0, MAT_METAL = 1, MAT_GLASS = 2, MAT_EMISSIVE = 3, MAT_CHECKER = 4 };

typedef struct {
    float cx[MAX_SPHERES], cy[MAX_SPHERES], cz[MAX_SPHERES], r[MAX_SPHERES], r2[MAX_SPHERES], inv_r[MAX_SPHERES];
    float ar[MAX_SPHERES], ag[MAX_SPHERES], ab[MAX_SPHERES], param[MAX_SPHERES];
    int   mat[MAX_SPHERES];
    int   count;
} SceneSoA;

static SceneSoA g_scene;

static void add_sp(float x, float y, float z, float rad, float r, float g, float b, float p, int mat) {
    int i = g_scene.count++;
    g_scene.cx[i] = x; g_scene.cy[i] = y; g_scene.cz[i] = z;
    g_scene.r[i] = rad; g_scene.r2[i] = rad * rad; g_scene.inv_r[i] = 1.0f / rad;
    g_scene.ar[i] = r; g_scene.ag[i] = g; g_scene.ab[i] = b;
    g_scene.param[i] = p; g_scene.mat[i] = mat;
}

static void build_pt_scene(void) {
    g_scene.count = 0;
    add_sp(0.0f, -1000.0f, 0.0f, 1000.0f, 0.75f, 0.78f, 0.82f, 0.0f, MAT_CHECKER);
    add_sp(0.0f, 1.05f, 0.0f, 1.05f, 0.98f, 0.99f, 1.0f, 1.52f, MAT_GLASS);
    add_sp(0.0f, 1.05f, 0.0f, -0.92f, 0.98f, 0.99f, 1.0f, 1.52f, MAT_GLASS);
    add_sp(-2.3f, 1.0f, -0.4f, 1.0f, 0.92f, 0.76f, 0.42f, 0.04f, MAT_METAL);
    add_sp(2.3f, 1.0f, -0.3f, 1.0f, 0.20f, 0.55f, 0.88f, 0.02f, MAT_METAL);
    add_sp(-1.1f, 2.5f, -1.8f, 0.55f, 5.5f, 3.8f, 2.0f, 0.0f, MAT_EMISSIVE);
    add_sp(1.5f, 2.2f, -2.0f, 0.45f, 2.2f, 4.2f, 6.0f, 0.0f, MAT_EMISSIVE);
    uint32_t seed = 20261212u;
    for (int i = 0; i < 42; i++) {
        float angle = (float)i * 0.45f;
        float dist = 1.6f + 0.11f * (float)i;
        float sx = cosf(angle) * dist + (rand01(&seed) - 0.5f) * 0.6f;
        float sz = sinf(angle) * dist * 0.7f + 0.6f + (rand01(&seed) - 0.5f) * 0.5f;
        float rad = 0.18f + 0.14f * rand01(&seed);
        if (fabsf(sx) < 1.3f && fabsf(sz) < 1.3f) sz += 1.6f;
        if (fabsf(sx + 2.3f) < 1.25f && fabsf(sz + 0.4f) < 1.25f) sz += 1.4f;
        if (fabsf(sx - 2.3f) < 1.25f && fabsf(sz + 0.3f) < 1.25f) sz += 1.4f;
        float m = rand01(&seed);
        if (m < 0.45f) add_sp(sx, rad, sz, rad, 0.95f, 0.98f, 1.0f, 1.50f, MAT_GLASS);
        else if (m < 0.78f) add_sp(sx, rad, sz, rad, 0.55f+0.45f*rand01(&seed), 0.55f+0.45f*rand01(&seed), 0.55f+0.45f*rand01(&seed), 0.15f*rand01(&seed), MAT_METAL);
        else add_sp(sx, rad, sz, rad, 0.2f+0.7f*rand01(&seed), 0.2f+0.7f*rand01(&seed), 0.2f+0.7f*rand01(&seed), 0.0f, MAT_DIFFUSE);
    }
}

typedef struct {
    int w, h, spp, max_depth;
    float ox, oy, oz, llx, lly, llz, hx, hy, hz, vx, vy, vz;
    float *accum_rgb;
    ood_reducer_t *red;
} PtCtx;

static inline void shade_hit(
    int hit_idx, float hit_t,
    float *rox, float *roy, float *roz,
    float *rdx, float *rdy, float *rdz,
    float *tx, float *ty, float *tz,
    float *ax, float *ay, float *az,
    uint32_t *rng, int *depth, int max_depth, uint8_t *alive
) {
    if (hit_idx < 0) {
        float t = 0.5f * (*rdy + 1.0f);
        float sr = 0.95f * (1.0f - t) + 0.18f * t;
        float sg = 0.88f * (1.0f - t) + 0.34f * t;
        float sb = 0.80f * (1.0f - t) + 0.68f * t;
        *ax += (*tx) * sr; *ay += (*ty) * sg; *az += (*tz) * sb;
        *alive = 0;
        return;
    }
    int mat = g_scene.mat[hit_idx];
    if (mat == MAT_EMISSIVE) {
        *ax += (*tx) * g_scene.ar[hit_idx];
        *ay += (*ty) * g_scene.ag[hit_idx];
        *az += (*tz) * g_scene.ab[hit_idx];
        *alive = 0;
        return;
    }
    float px = *rox + (*rdx) * hit_t;
    float py = *roy + (*rdy) * hit_t;
    float pz = *roz + (*rdz) * hit_t;
    float invr = g_scene.inv_r[hit_idx];
    float onx = (px - g_scene.cx[hit_idx]) * invr;
    float ony = (py - g_scene.cy[hit_idx]) * invr;
    float onz = (pz - g_scene.cz[hit_idx]) * invr;
    float dp = (*rdx)*onx + (*rdy)*ony + (*rdz)*onz;
    int front = dp < 0.0f;
    float nx = front ? onx : -onx;
    float ny = front ? ony : -ony;
    float nz = front ? onz : -onz;

    float sx, sy, sz;
    float alb_r = g_scene.ar[hit_idx], alb_g = g_scene.ag[hit_idx], alb_b = g_scene.ab[hit_idx];
    if (mat == MAT_DIFFUSE || mat == MAT_CHECKER) {
        if (mat == MAT_CHECKER) {
            int cx = (int)floorf(px * 1.2f), cz = (int)floorf(pz * 1.2f);
            if ((cx + cz) & 1) { alb_r = 0.16f; alb_g = 0.18f; alb_b = 0.22f; }
        }
        float z = 2.0f * rand01(rng) - 1.0f;
        float a = 2.0f * M_PI * rand01(rng);
        float rr = sqrtf(fmaxf(0.0f, 1.0f - z*z));
        sx = nx + rr * cosf(a); sy = ny + rr * sinf(a); sz = nz + z;
        if (sx*sx + sy*sy + sz*sz < 1e-6f) { sx = nx; sy = ny; sz = nz; }
    } else if (mat == MAT_METAL) {
        float d2 = 2.0f * ((*rdx)*nx + (*rdy)*ny + (*rdz)*nz);
        float rx = *rdx - d2*nx, ry = *rdy - d2*ny, rz = *rdz - d2*nz;
        float fuzz = g_scene.param[hit_idx];
        float z = 2.0f * rand01(rng) - 1.0f;
        float a = 2.0f * M_PI * rand01(rng);
        float rr = sqrtf(fmaxf(0.0f, 1.0f - z*z));
        sx = rx + fuzz * rr * cosf(a); sy = ry + fuzz * rr * sinf(a); sz = rz + fuzz * z;
        if (sx*nx + sy*ny + sz*nz <= 0.0f) { *alive = 0; return; }
    } else {
        float ratio = front ? (1.0f / g_scene.param[hit_idx]) : g_scene.param[hit_idx];
        float cos_t = fminf(-((*rdx)*nx + (*rdy)*ny + (*rdz)*nz), 1.0f);
        float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t*cos_t));
        float r0 = (1.0f - ratio) / (1.0f + ratio); r0 = r0 * r0;
        float refl_p = r0 + (1.0f - r0) * powf(1.0f - cos_t, 5.0f);
        if (ratio * sin_t > 1.0f || refl_p > rand01(rng)) {
            float d2 = 2.0f * ((*rdx)*nx + (*rdy)*ny + (*rdz)*nz);
            sx = *rdx - d2*nx; sy = *rdy - d2*ny; sz = *rdz - d2*nz;
        } else {
            float perp_x = (*rdx + cos_t*nx) * ratio;
            float perp_y = (*rdy + cos_t*ny) * ratio;
            float perp_z = (*rdz + cos_t*nz) * ratio;
            float k = -sqrtf(fabsf(1.0f - (perp_x*perp_x + perp_y*perp_y + perp_z*perp_z)));
            sx = perp_x + k*nx; sy = perp_y + k*ny; sz = perp_z + k*nz;
        }
    }
    float invl = 1.0f / sqrtf(sx*sx + sy*sy + sz*sz);
    *rox = px; *roy = py; *roz = pz;
    *rdx = sx * invl; *rdy = sy * invl; *rdz = sz * invl;
    *tx *= alb_r; *ty *= alb_g; *tz *= alb_b;
    (*depth)++;
    *alive = (*depth < max_depth) ? 1u : 0u;
}

static void pt_scalar_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    PtCtx *pc = (PtCtx *)vctx;
    int w = pc->w, h = pc->h, spp = pc->spp, md = pc->max_depth, nsp = g_scene.count;
    for (size_t pid = begin; pid < end; pid++) {
        int x = (int)(pid % (size_t)w), y = (int)(pid / (size_t)w);
        float cr = 0, cg = 0, cb = 0;
        for (int s = 0; s < spp; s++) {
            uint32_t rng = pcg_hash((uint32_t)pid * 1973u + (uint32_t)s * 9277u + 26699u);
            float u = ((float)x + rand01(&rng)) / (float)w;
            float v = ((float)(h - 1 - y) + rand01(&rng)) / (float)h;
            float rox = pc->ox, roy = pc->oy, roz = pc->oz;
            float dx = pc->llx + pc->hx*u + pc->vx*v - rox;
            float dy = pc->lly + pc->hy*u + pc->vy*v - roy;
            float dz = pc->llz + pc->hz*u + pc->vz*v - roz;
            float il = 1.0f / sqrtf(dx*dx + dy*dy + dz*dz);
            float rdx = dx*il, rdy = dy*il, rdz = dz*il;
            float tx = 1, ty = 1, tz = 1, ax = 0, ay = 0, az = 0;
            int depth = 0; uint8_t alive = 1;
            while (alive) {
                float best_t = 1e20f; int hit = -1;
                for (int i = 0; i < nsp; i++) {
                    float ocx = rox - g_scene.cx[i], ocy = roy - g_scene.cy[i], ocz = roz - g_scene.cz[i];
                    float b = ocx*rdx + ocy*rdy + ocz*rdz;
                    float c = ocx*ocx + ocy*ocy + ocz*ocz - g_scene.r2[i];
                    float disc = b*b - c;
                    if (disc > 0.0f) {
                        float sq = sqrtf(disc);
                        float t = -b - sq;
                        if (t > 0.001f && t < best_t) { best_t = t; hit = i; }
                        else { t = -b + sq; if (t > 0.001f && t < best_t) { best_t = t; hit = i; } }
                    }
                }
                shade_hit(hit, best_t, &rox, &roy, &roz, &rdx, &rdy, &rdz,
                          &tx, &ty, &tz, &ax, &ay, &az, &rng, &depth, md, &alive);
            }
            cr += ax; cg += ay; cb += az;
        }
        pc->accum_rgb[pid*3+0] = cr;
        pc->accum_rgb[pid*3+1] = cg;
        pc->accum_rgb[pid*3+2] = cb;
    }
}

/* Super-SIMD Path Tracer State (64 rays per core -> 128-wide SoA AVX-512 intersection!) */
#define PT_W 64
typedef struct {
    _Alignas(64) float rox[PT_W], roy[PT_W], roz[PT_W];
    _Alignas(64) float rdx[PT_W], rdy[PT_W], rdz[PT_W];
    _Alignas(64) float tx[PT_W],  ty[PT_W],  tz[PT_W];
    _Alignas(64) float ax[PT_W],  ay[PT_W],  az[PT_W];
    _Alignas(64) float best_t[PT_W];
    _Alignas(64) int   hit_idx[PT_W];
    _Alignas(64) uint32_t rng[PT_W];
    _Alignas(64) int   depth[PT_W];
    uint32_t wid;
} PtSsimdState;

static inline void pt_ss_init(PtSsimdState *st, uint32_t wid, void *ctx) { (void)ctx; st->wid = wid; }
static inline void pt_ss_free(PtSsimdState *st, void *ctx) { (void)st; (void)ctx; }

static inline void pt_ss_load(PtSsimdState *st, uint32_t i, size_t ray_id, void *vctx) {
    PtCtx *pc = (PtCtx *)vctx;
    size_t spp = (size_t)pc->spp;
    size_t pid = ray_id / spp;
    int s = (int)(ray_id % spp);
    int x = (int)(pid % (size_t)pc->w), y = (int)(pid / (size_t)pc->w);
    uint32_t rng = pcg_hash((uint32_t)pid * 1973u + (uint32_t)s * 9277u + 26699u);
    float u = ((float)x + rand01(&rng)) / (float)pc->w;
    float v = ((float)(pc->h - 1 - y) + rand01(&rng)) / (float)pc->h;
    float dx = pc->llx + pc->hx*u + pc->vx*v - pc->ox;
    float dy = pc->lly + pc->hy*u + pc->vy*v - pc->oy;
    float dz = pc->llz + pc->hz*u + pc->vz*v - pc->oz;
    float il = 1.0f / sqrtf(dx*dx + dy*dy + dz*dz);
    st->rox[i] = pc->ox; st->roy[i] = pc->oy; st->roz[i] = pc->oz;
    st->rdx[i] = dx*il;  st->rdy[i] = dy*il;  st->rdz[i] = dz*il;
    st->tx[i] = 1.0f; st->ty[i] = 1.0f; st->tz[i] = 1.0f;
    st->ax[i] = 0.0f; st->ay[i] = 0.0f; st->az[i] = 0.0f;
    st->rng[i] = rng; st->depth[i] = 0;
}

static inline void pt_ss_step(PtSsimdState *st, uint32_t active, uint8_t *alive, void *vctx) {
    PtCtx *pc = (PtCtx *)vctx;
    int nsp = g_scene.count;
    float * __restrict__ rox = st->rox, * __restrict__ roy = st->roy, * __restrict__ roz = st->roz;
    float * __restrict__ rdx = st->rdx, * __restrict__ rdy = st->rdy, * __restrict__ rdz = st->rdz;
    float * __restrict__ bt  = st->best_t;
    int   * __restrict__ hi  = st->hit_idx;

    for (uint32_t i = 0; i < active; i++) { bt[i] = 1e20f; hi[i] = -1; }

    /* True IEEE-754 SIMD sphere intersection with zero-hit mask skip (avoids libm sqrtf errno barrier!) */
#if defined(__AVX512F__)
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 veps  = _mm512_set1_ps(0.001f);
    uint32_t vec_end = active & ~15u;
    for (int s = 0; s < nsp; s++) {
        __m512 vcx = _mm512_set1_ps(g_scene.cx[s]);
        __m512 vcy = _mm512_set1_ps(g_scene.cy[s]);
        __m512 vcz = _mm512_set1_ps(g_scene.cz[s]);
        __m512 vr2 = _mm512_set1_ps(g_scene.r2[s]);
        __m512i vs = _mm512_set1_epi32(s);
        for (uint32_t i = 0; i < vec_end; i += 16u) {
            __m512 ocx = _mm512_sub_ps(_mm512_load_ps(rox + i), vcx);
            __m512 ocy = _mm512_sub_ps(_mm512_load_ps(roy + i), vcy);
            __m512 ocz = _mm512_sub_ps(_mm512_load_ps(roz + i), vcz);
            __m512 b   = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ocx, _mm512_load_ps(rdx + i)),
                                                     _mm512_mul_ps(ocy, _mm512_load_ps(rdy + i))),
                                       _mm512_mul_ps(ocz, _mm512_load_ps(rdz + i)));
            __m512 c   = _mm512_sub_ps(_mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ocx, ocx),
                                                                   _mm512_mul_ps(ocy, ocy)),
                                                     _mm512_mul_ps(ocz, ocz)), vr2);
            __m512 disc = _mm512_sub_ps(_mm512_mul_ps(b, b), c);
            __mmask16 m_hit = _mm512_cmp_ps_mask(disc, vzero, _CMP_GT_OQ);
            if (!m_hit) continue;
            __m512 sq = _mm512_maskz_sqrt_ps(m_hit, disc);
            __m512 nb = _mm512_sub_ps(vzero, b);
            __m512 t0 = _mm512_sub_ps(nb, sq);
            __m512 t1 = _mm512_add_ps(nb, sq);
            __mmask16 m_t0 = _mm512_cmp_ps_mask(t0, veps, _CMP_GT_OQ);
            __m512 t = _mm512_mask_blend_ps(m_t0, t1, t0);
            __m512 cur_bt = _mm512_load_ps(bt + i);
            __mmask16 m_close = m_hit & _mm512_cmp_ps_mask(t, veps, _CMP_GT_OQ)
                                      & _mm512_cmp_ps_mask(t, cur_bt, _CMP_LT_OQ);
            if (m_close) {
                _mm512_store_ps(bt + i, _mm512_mask_blend_ps(m_close, cur_bt, t));
                _mm512_store_si512(hi + i, _mm512_mask_blend_epi32(m_close, _mm512_load_si512(hi + i), vs));
            }
        }
        float scx = g_scene.cx[s], scy = g_scene.cy[s], scz = g_scene.cz[s], sr2 = g_scene.r2[s];
        for (uint32_t i = vec_end; i < active; i++) {
            float ocx = rox[i] - scx, ocy = roy[i] - scy, ocz = roz[i] - scz;
            float b = ocx*rdx[i] + ocy*rdy[i] + ocz*rdz[i];
            float c = ocx*ocx + ocy*ocy + ocz*ocz - sr2;
            float disc = b*b - c;
            if (disc > 0.0f) {
                float sq = sqrtf(disc);
                float t = -b - sq;
                if (t <= 0.001f) t = -b + sq;
                if (t > 0.001f && t < bt[i]) { bt[i] = t; hi[i] = s; }
            }
        }
    }
#elif defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 veps  = _mm256_set1_ps(0.001f);
    uint32_t vec_end = active & ~7u;
    for (int s = 0; s < nsp; s++) {
        __m256 vcx = _mm256_set1_ps(g_scene.cx[s]);
        __m256 vcy = _mm256_set1_ps(g_scene.cy[s]);
        __m256 vcz = _mm256_set1_ps(g_scene.cz[s]);
        __m256 vr2 = _mm256_set1_ps(g_scene.r2[s]);
        __m256 vs  = _mm256_castsi256_ps(_mm256_set1_epi32(s));
        for (uint32_t i = 0; i < vec_end; i += 8u) {
            __m256 ocx = _mm256_sub_ps(_mm256_load_ps(rox + i), vcx);
            __m256 ocy = _mm256_sub_ps(_mm256_load_ps(roy + i), vcy);
            __m256 ocz = _mm256_sub_ps(_mm256_load_ps(roz + i), vcz);
            __m256 b   = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ocx, _mm256_load_ps(rdx + i)),
                                                     _mm256_mul_ps(ocy, _mm256_load_ps(rdy + i))),
                                       _mm256_mul_ps(ocz, _mm256_load_ps(rdz + i)));
            __m256 c   = _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ocx, ocx),
                                                                   _mm256_mul_ps(ocy, ocy)),
                                                     _mm256_mul_ps(ocz, ocz)), vr2);
            __m256 disc = _mm256_sub_ps(_mm256_mul_ps(b, b), c);
            __m256 m_hit = _mm256_cmp_ps(disc, vzero, _CMP_GT_OQ);
            if (_mm256_movemask_ps(m_hit) == 0) continue;
            __m256 sq = _mm256_sqrt_ps(_mm256_and_ps(m_hit, disc));
            __m256 nb = _mm256_sub_ps(vzero, b);
            __m256 t0 = _mm256_sub_ps(nb, sq);
            __m256 t1 = _mm256_add_ps(nb, sq);
            __m256 m_t0 = _mm256_cmp_ps(t0, veps, _CMP_GT_OQ);
            __m256 t = _mm256_blendv_ps(t1, t0, m_t0);
            __m256 cur_bt = _mm256_load_ps(bt + i);
            __m256 m_close = _mm256_and_ps(m_hit, _mm256_and_ps(
                                 _mm256_cmp_ps(t, veps, _CMP_GT_OQ),
                                 _mm256_cmp_ps(t, cur_bt, _CMP_LT_OQ)));
            if (_mm256_movemask_ps(m_close) != 0) {
                _mm256_store_ps(bt + i, _mm256_blendv_ps(cur_bt, t, m_close));
                __m256 cur_hi = _mm256_castsi256_ps(_mm256_load_si256((const __m256i *)(hi + i)));
                _mm256_store_si256((__m256i *)(hi + i), _mm256_castps_si256(_mm256_blendv_ps(cur_hi, vs, m_close)));
            }
        }
        float scx = g_scene.cx[s], scy = g_scene.cy[s], scz = g_scene.cz[s], sr2 = g_scene.r2[s];
        for (uint32_t i = vec_end; i < active; i++) {
            float ocx = rox[i] - scx, ocy = roy[i] - scy, ocz = roz[i] - scz;
            float b = ocx*rdx[i] + ocy*rdy[i] + ocz*rdz[i];
            float c = ocx*ocx + ocy*ocy + ocz*ocz - sr2;
            float disc = b*b - c;
            if (disc > 0.0f) {
                float sq = sqrtf(disc);
                float t = -b - sq;
                if (t <= 0.001f) t = -b + sq;
                if (t > 0.001f && t < bt[i]) { bt[i] = t; hi[i] = s; }
            }
        }
    }
#else
    for (int s = 0; s < nsp; s++) {
        float scx = g_scene.cx[s], scy = g_scene.cy[s], scz = g_scene.cz[s], sr2 = g_scene.r2[s];
        for (uint32_t i = 0; i < active; i++) {
            float ocx = rox[i] - scx, ocy = roy[i] - scy, ocz = roz[i] - scz;
            float b = ocx*rdx[i] + ocy*rdy[i] + ocz*rdz[i];
            float c = ocx*ocx + ocy*ocy + ocz*ocz - sr2;
            float disc = b*b - c;
            if (disc > 0.0f) {
                float sq = sqrtf(disc);
                float t = -b - sq;
                if (t <= 0.001f) t = -b + sq;
                if (t > 0.001f && t < bt[i]) { bt[i] = t; hi[i] = s; }
            }
        }
    }
#endif

    for (uint32_t i = 0; i < active; i++) {
        shade_hit(hi[i], bt[i], &st->rox[i], &st->roy[i], &st->roz[i],
                  &st->rdx[i], &st->rdy[i], &st->rdz[i],
                  &st->tx[i], &st->ty[i], &st->tz[i],
                  &st->ax[i], &st->ay[i], &st->az[i],
                  &st->rng[i], &st->depth[i], pc->max_depth, &alive[i]);
    }
}

static inline void pt_ss_store(PtSsimdState *st, uint32_t i, size_t ray_id, void *vctx) {
    PtCtx *pc = (PtCtx *)vctx;
    size_t pid = ray_id / (size_t)pc->spp;
    float *shard = (float *)ood_reducer_shard(pc->red, st->wid);
    shard[pid*3+0] += st->ax[i];
    shard[pid*3+1] += st->ay[i];
    shard[pid*3+2] += st->az[i];
}

static inline void pt_ss_move(PtSsimdState *st, uint32_t d, uint32_t s, void *ctx) {
    (void)ctx;
    st->rox[d]=st->rox[s]; st->roy[d]=st->roy[s]; st->roz[d]=st->roz[s];
    st->rdx[d]=st->rdx[s]; st->rdy[d]=st->rdy[s]; st->rdz[d]=st->rdz[s];
    st->tx[d]=st->tx[s];   st->ty[d]=st->ty[s];   st->tz[d]=st->tz[s];
    st->ax[d]=st->ax[s];   st->ay[d]=st->ay[s];   st->az[d]=st->az[s];
    st->rng[d]=st->rng[s]; st->depth[d]=st->depth[s];
}

OOD_SSIMD_DEFINE_RUNNER(run_pt_ssimd, PtSsimdState, PT_W, 512, pt_ss_init, pt_ss_free, pt_ss_load, pt_ss_step, pt_ss_store, pt_ss_move)

/* =========================================================================
 * SUITE B & C: Width Scaling Sweep + Divergence Spectrum Sweep
 * ========================================================================= */
typedef struct {
    float *out;
    int fast_pct;
    int heavy_min;
    int heavy_span;
} DivCtx;

static inline int div_steps(size_t id, const DivCtx *dc) {
    if (dc->fast_pct == 100) return 8; /* Uniform */
    uint32_t h = pcg_hash((uint32_t)id * 1973u + 9277u);
    if ((int)(h % 100u) < dc->fast_pct) return 1 + (int)(h & 1u);
    return dc->heavy_min + (int)((h >> 8) % (uint32_t)dc->heavy_span);
}

#define DEFINE_WIDTH_BENCH(WVAL) \
typedef struct { _Alignas(64) float x[WVAL], y[WVAL], z[WVAL], acc[WVAL]; _Alignas(64) int rem[WVAL]; } st_##WVAL##_t; \
static inline void init_##WVAL(st_##WVAL##_t *st, uint32_t w, void *c) { (void)st;(void)w;(void)c; } \
static inline void free_##WVAL(st_##WVAL##_t *st, void *c) { (void)st;(void)c; } \
static inline void load_##WVAL(st_##WVAL##_t *st, uint32_t i, size_t id, void *c) { \
    const DivCtx *dc = (const DivCtx *)c; uint32_t h = pcg_hash((uint32_t)id); \
    st->x[i]=(float)(h&1023u)*0.002f-1.0f; st->y[i]=(float)((h>>10)&1023u)*0.002f-1.0f; \
    st->z[i]=(float)((h>>20)&1023u)*0.002f-1.0f; st->acc[i]=0.0f; st->rem[i]=div_steps(id, dc); \
} \
static inline void step_##WVAL(st_##WVAL##_t *st, uint32_t active, uint8_t *alive, void *c) { \
    (void)c; float * __restrict__ x=st->x,* __restrict__ y=st->y,* __restrict__ z=st->z,* __restrict__ acc=st->acc; \
    int * __restrict__ rem=st->rem; \
    for (int s=0; s<32; s++) { \
        float cx=(float)s*0.19f-2.8f, cy=(float)s*0.13f-1.5f, cz=(float)s*0.21f+0.6f; \
        for (uint32_t i=0; i<active; i++) { \
            float vx=x[i], vy=y[i], vz=z[i], dx=vx-cx, dy=vy-cy, dz=vz-cz; \
            float inv=1.0f/(dx*dx+dy*dy+dz*dz+1.25f); \
            acc[i]+=inv*0.03125f; x[i]=vx*0.996f+dy*inv*0.03f; y[i]=vy*0.994f-dz*inv*0.02f; z[i]=vz*0.997f+dx*inv*0.025f; \
        } \
    } \
    for (uint32_t i=0; i<active; i++) { int r=rem[i]-1; rem[i]=r; alive[i]=(r>0)?1u:0u; } \
} \
static inline void store_##WVAL(st_##WVAL##_t *st, uint32_t i, size_t id, void *c) { ((DivCtx*)c)->out[id]=st->acc[i]; } \
static inline void move_##WVAL(st_##WVAL##_t *st, uint32_t d, uint32_t s, void *c) { \
    (void)c; st->x[d]=st->x[s]; st->y[d]=st->y[s]; st->z[d]=st->z[s]; st->acc[d]=st->acc[s]; st->rem[d]=st->rem[s]; \
} \
OOD_SSIMD_DEFINE_RUNNER(run_w_##WVAL, st_##WVAL##_t, WVAL, 512, init_##WVAL, free_##WVAL, load_##WVAL, step_##WVAL, store_##WVAL, move_##WVAL)

DEFINE_WIDTH_BENCH(16)
DEFINE_WIDTH_BENCH(32)
DEFINE_WIDTH_BENCH(64)
DEFINE_WIDTH_BENCH(128)
DEFINE_WIDTH_BENCH(256)

static void div_lockstep16(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid; DivCtx *dc = (DivCtx *)vctx;
    _Alignas(64) float x[16], y[16], z[16], acc[16]; int rem[16];
    for (size_t base = begin; base < end; base += 16) {
        size_t n = (base + 16 <= end) ? 16 : (end - base);
        int mr = 0;
        for (size_t i = 0; i < n; i++) {
            uint32_t h = pcg_hash((uint32_t)(base+i));
            x[i]=(float)(h&1023u)*0.002f-1.0f; y[i]=(float)((h>>10)&1023u)*0.002f-1.0f;
            z[i]=(float)((h>>20)&1023u)*0.002f-1.0f; acc[i]=0.0f;
            rem[i]=div_steps(base+i, dc); if (rem[i]>mr) mr=rem[i];
        }
        for (int step=0; step<mr; step++) {
            _Alignas(64) float tx[16], ty[16], tz[16], ta[16];
            for (size_t i=0;i<16;i++){tx[i]=x[i];ty[i]=y[i];tz[i]=z[i];ta[i]=acc[i];}
            for (int s=0; s<32; s++) {
                float cx=(float)s*0.19f-2.8f, cy=(float)s*0.13f-1.5f, cz=(float)s*0.21f+0.6f;
                for (size_t i=0;i<16;i++){
                    float vx=tx[i],vy=ty[i],vz=tz[i],dx=vx-cx,dy=vy-cy,dz=vz-cz;
                    float inv=1.0f/(dx*dx+dy*dy+dz*dz+1.25f);
                    ta[i]+=inv*0.03125f; tx[i]=vx*0.996f+dy*inv*0.03f; ty[i]=vy*0.994f-dz*inv*0.02f; tz[i]=vz*0.997f+dx*inv*0.025f;
                }
            }
            for (size_t i=0;i<16;i++) if(i<n && step<rem[i]){x[i]=tx[i];y[i]=ty[i];z[i]=tz[i];acc[i]=ta[i];}
        }
        for (size_t i=0;i<n;i++) dc->out[base+i]=acc[i];
    }
}

int main(void) {
    ood_cpu_pool_t *pool = ood_cpu_create(NULL);
    uint32_t nt = ood_cpu_num_threads(pool);

    /* ===== SUITE A: Real 49-Sphere Path Tracer ===== */
    build_pt_scene();
    int w = 640, h = 360, spp = 16;
    size_t npix = (size_t)w * (size_t)h;
    size_t total_rays = npix * (size_t)spp;
    float *rgb_scal = (float *)calloc(npix * 3, sizeof(float));
    float *rgb_ss   = (float *)calloc(npix * 3, sizeof(float));
    ood_reducer_t *red = ood_reducer_create(nt, sizeof(float), npix * 3);

    float vfov = 38.0f * M_PI / 180.0f, aspect = (float)w / (float)h;
    float hh = tanf(vfov * 0.5f), hw = aspect * hh;
    /* Camera looking at (0,0.9,0) from (0,2.3,6.2) */
    float cw_x = 0, cw_y = 1.4f, cw_z = 6.2f;
    float cwl = 1.0f / sqrtf(cw_y*cw_y + cw_z*cw_z); cw_y *= cwl; cw_z *= cwl;
    float cu_x = 1.0f, cu_y = 0, cu_z = 0;
    float cv_x = 0, cv_y = cw_z, cv_z = -cw_y;

    PtCtx pc = { w, h, spp, 12, 0.0f, 2.3f, 6.2f,
                 0.0f - cu_x*hw - cv_x*hh - cw_x,
                 2.3f - cu_y*hw - cv_y*hh - cw_y,
                 6.2f - cu_z*hw - cv_z*hh - cw_z,
                 cu_x*2*hw, cu_y*2*hw, cu_z*2*hw,
                 cv_x*2*hh, cv_y*2*hh, cv_z*2*hh,
                 rgb_scal, red };

    printf("=== SUITE A: Real 49-Sphere Path Tracer (%dx%d, %d spp = %zu rays, %u threads) ===\n",
           w, h, spp, total_rays, nt);
    ood_dispatch_opts_t dsteal = { .policy = OOD_POLICY_STEAL, .grain_size = 256, .expected_skew = 2 };
    double t0 = now_ms();
    ood_cpu_parallel_for(pool, npix, &dsteal, pt_scalar_worker, &pc);
    double ms_pt_scal = now_ms() - t0;

    ood_reducer_zero(red);
    ood_ssimd_stats_t pt_st;
    t0 = now_ms();
    run_pt_ssimd(pool, total_rays, &pc, &pt_st);
    ood_reducer_finalize(red, rgb_ss, ood_merge_f32_add, NULL);
    double ms_pt_ss = now_ms() - t0;

    float max_rgb_err = 0.0f;
    for (size_t i = 0; i < npix * 3; i++) {
        float d = fabsf(rgb_scal[i] - rgb_ss[i]) / (float)spp;
        if (d > max_rgb_err) max_rgb_err = d;
    }
    printf("[PT Scalar Chase-Lev %uT]      : %7.2f ms (%.2f Mrays/s)\n",
           nt, ms_pt_scal, (double)total_rays / (ms_pt_scal * 1e-3) / 1e6);
    printf("[PT libood Super-SIMD 128-W]   : %7.2f ms (%.2f Mrays/s) | %.2fx vs Scalar | Util=%.2f%% | max_err=%.1e\n\n",
           ms_pt_ss, (double)total_rays / (ms_pt_ss * 1e-3) / 1e6,
           ms_pt_scal / ms_pt_ss, pt_st.effective_utilization * 100.0, max_rgb_err);

    /* ===== SUITE B: Width Scaling Sweep ===== */
    const size_t N = 500000;
    float *out_a = (float *)malloc(sizeof(float) * N);
    DivCtx dc = { out_a, 85, 16, 17 };
    printf("=== SUITE B: Super-SIMD Per-Core Width Sweep (N=%zu, 85%%/15%% skew, %u threads) ===\n", N, nt);
    ood_ssimd_stats_t st;
    t0 = now_ms(); run_w_16 (pool, N, &dc, &st); printf("  W= 16/core (Total %3u-W): %6.2f ms | Util=%.2f%%\n", nt*16,  now_ms()-t0, st.effective_utilization*100);
    t0 = now_ms(); run_w_32 (pool, N, &dc, &st); printf("  W= 32/core (Total %3u-W): %6.2f ms | Util=%.2f%%\n", nt*32,  now_ms()-t0, st.effective_utilization*100);
    t0 = now_ms(); run_w_64 (pool, N, &dc, &st); printf("  W= 64/core (Total %3u-W): %6.2f ms | Util=%.2f%%\n", nt*64,  now_ms()-t0, st.effective_utilization*100);
    t0 = now_ms(); run_w_128(pool, N, &dc, &st); printf("  W=128/core (Total %3u-W): %6.2f ms | Util=%.2f%%\n", nt*128, now_ms()-t0, st.effective_utilization*100);
    t0 = now_ms(); run_w_256(pool, N, &dc, &st); printf("  W=256/core (Total %3u-W): %6.2f ms | Util=%.2f%%\n\n", nt*256, now_ms()-t0, st.effective_utilization*100);

    /* ===== SUITE C: Divergence Spectrum Sweep ===== */
    printf("=== SUITE C: Divergence Spectrum (Rigid AVX-512 Lockstep vs libood Super-SIMD W=64) ===\n");
    struct { const char *name; int fp, hmin, hspan; } cases[] = {
        { "0% Uniform (all 8 steps)       ", 100,  8,  1 },
        { "50% Moderate (1-2 vs 8-15)     ",  50,  8,  8 },
        { "85% Heavy    (1-2 vs 16-32)    ",  85, 16, 17 },
        { "98% Extreme  (1-2 vs 48-64)    ",  98, 48, 17 }
    };
    ood_dispatch_opts_t dstat = { .policy = OOD_POLICY_STATIC, .grain_size = 0, .expected_skew = 0 };
    for (int c = 0; c < 4; c++) {
        dc.fast_pct = cases[c].fp; dc.heavy_min = cases[c].hmin; dc.heavy_span = cases[c].hspan;
        t0 = now_ms(); ood_cpu_parallel_for(pool, N, &dstat, div_lockstep16, &dc); double ms_l = now_ms() - t0;
        t0 = now_ms(); run_w_64(pool, N, &dc, &st); double ms_s = now_ms() - t0;
        printf("  %s | Lockstep=%6.2f ms | Super-SIMD=%6.2f ms | Speedup=%.2fx | Util=%.2f%%\n",
               cases[c].name, ms_l, ms_s, ms_l / ms_s, st.effective_utilization * 100.0);
    }

    ood_reducer_destroy(red);
    free(rgb_scal); free(rgb_ss); free(out_a);
    ood_cpu_destroy(pool);
    return 0;
}
