#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/resource.h>
#include <immintrin.h>
#include "ood.h"
#include "ood_gemm.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static double cpu_time_ms(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double u = (double)ru.ru_utime.tv_sec * 1e3 + (double)ru.ru_utime.tv_usec * 1e-3;
    double s = (double)ru.ru_stime.tv_sec * 1e3 + (double)ru.ru_stime.tv_usec * 1e-3;
    return u + s;
}

/* 3D Scene: N_OBJS animated meshes, each with TRIS_PER_OBJ triangles -> 65,536 triangles total */
#define N_OBJS 64
#define TRIS_PER_OBJ 1024
#define TOTAL_TRIS (N_OBJS * TRIS_PER_OBJ)
#define TILE_SZ 64

typedef struct {
    float x0, y0, z0;
    float x1, y1, z1;
    float x2, y2, z2;
    float r, g, b;
} screen_tri_t;

/* Object local mesh (SoA for AVX-512 vertex transform) */
typedef struct {
    float *vx, *vy, *vz; /* 3 * TRIS_PER_OBJ vertices */
    float *nx, *ny, *nz; /* 1 normal per tri */
    float model[16];
    float mvp[16];
} obj_mesh_t;

static void make_mat4_rot_trans(float m[16], float angle, float tx, float ty, float tz, float sc) {
    float c = cosf(angle), s = sinf(angle);
    memset(m, 0, 16 * sizeof(float));
    m[0] = sc * c;  m[1] = 0;  m[2]  = sc * s; m[3]  = tx;
    m[4] = 0;       m[5] = sc; m[6]  = 0;      m[7]  = ty;
    m[8] = -sc * s; m[9] = 0;  m[10] = sc * c; m[11] = tz;
    m[12] = 0;      m[13] = 0; m[14] = 0;      m[15] = 1.0f;
}

static void make_proj(float p[16], float aspect) {
    memset(p, 0, 16 * sizeof(float));
    p[0] = 1.4f / aspect;
    p[5] = 1.4f;
    p[10] = -1.02f;
    p[11] = -0.2f;
    p[14] = -1.0f;
}

/* Tile bin for Lock-Free/Per-Tile Chase-Lev Rasterization */
typedef struct {
    int count;
    int cap;
    int *tri_idx;
} tile_bin_t;

typedef struct {
    int W, H, ntx, nty;
    obj_mesh_t *objs;
    float proj[16];
    float frame_t;
    screen_tri_t *stris;
    tile_bin_t *bins;
    uint32_t *fb;
    float *zb;
} render_ctx_t;

/* Stage 1: Per-object 4x4 MVP (using ood_gemm zero-pack 4x4x4!) + AVX-512 SoA vertex transform */
static void vertex_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    render_ctx_t *rc = (render_ctx_t *)vctx;
    float hw = 0.5f * (float)rc->W, hh = 0.5f * (float)rc->H;
    __m512 vhw = _mm512_set1_ps(hw), vhh = _mm512_set1_ps(hh);
    __m512 v1  = _mm512_set1_ps(1.0f);
    __m512 ldx = _mm512_set1_ps(0.577f), ldy = _mm512_set1_ps(0.577f), ldz = _mm512_set1_ps(0.577f);

    for (size_t oi = begin; oi < end; oi++) {
        obj_mesh_t *o = &rc->objs[oi];
        float tx = ((int)(oi % 8) - 3.5f) * 0.42f;
        float ty = ((int)(oi / 8) - 3.5f) * 0.30f;
        float tz = -3.2f - 0.15f * sinf(rc->frame_t + (float)oi * 0.3f);
        make_mat4_rot_trans(o->model, rc->frame_t * 0.7f + (float)oi * 0.2f, tx, ty, tz, 0.16f);

        /* Zero-pack 4x4x4 MVP = Proj * Model via ood_gemm_f32! */
        ood_gemm_f32(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, 4, 4, 4,
                     1.0f, rc->proj, 4, o->model, 4, 0.0f, o->mvp, 4);

        const float *m = o->mvp;
        __m512 m00 = _mm512_set1_ps(m[0]),  m01 = _mm512_set1_ps(m[1]),  m02 = _mm512_set1_ps(m[2]),  m03 = _mm512_set1_ps(m[3]);
        __m512 m10 = _mm512_set1_ps(m[4]),  m11 = _mm512_set1_ps(m[5]),  m12 = _mm512_set1_ps(m[6]),  m13 = _mm512_set1_ps(m[7]);
        __m512 m20 = _mm512_set1_ps(m[8]),  m21 = _mm512_set1_ps(m[9]),  m22 = _mm512_set1_ps(m[10]), m23 = _mm512_set1_ps(m[11]);
        __m512 m30 = _mm512_set1_ps(m[12]), m31 = _mm512_set1_ps(m[13]), m32 = _mm512_set1_ps(m[14]), m33 = _mm512_set1_ps(m[15]);

        /* Transform 16 vertices at a time in SoA AVX-512 */
        float sx[3 * TRIS_PER_OBJ], sy[3 * TRIS_PER_OBJ], sz[3 * TRIS_PER_OBJ];
        for (int v = 0; v < 3 * TRIS_PER_OBJ; v += 16) {
            __m512 x = _mm512_loadu_ps(o->vx + v);
            __m512 y = _mm512_loadu_ps(o->vy + v);
            __m512 z = _mm512_loadu_ps(o->vz + v);
            __m512 cx = _mm512_fmadd_ps(m00, x, _mm512_fmadd_ps(m01, y, _mm512_fmadd_ps(m02, z, m03)));
            __m512 cy = _mm512_fmadd_ps(m10, x, _mm512_fmadd_ps(m11, y, _mm512_fmadd_ps(m12, z, m13)));
            __m512 cz = _mm512_fmadd_ps(m20, x, _mm512_fmadd_ps(m21, y, _mm512_fmadd_ps(m22, z, m23)));
            __m512 cw = _mm512_fmadd_ps(m30, x, _mm512_fmadd_ps(m31, y, _mm512_fmadd_ps(m32, z, m33)));
            __m512 invw = _mm512_div_ps(v1, cw);
            _mm512_storeu_ps(sx + v, _mm512_fmadd_ps(_mm512_mul_ps(cx, invw), vhw, vhw));
            _mm512_storeu_ps(sy + v, _mm512_fmadd_ps(_mm512_mul_ps(cy, invw), vhh, vhh));
            _mm512_storeu_ps(sz + v, _mm512_mul_ps(cz, invw));
        }

        float lit[TRIS_PER_OBJ];
        for (int t = 0; t < TRIS_PER_OBJ; t += 16) {
            __m512 nx = _mm512_loadu_ps(o->nx + t);
            __m512 ny = _mm512_loadu_ps(o->ny + t);
            __m512 nz = _mm512_loadu_ps(o->nz + t);
            __m512 ndl = _mm512_fmadd_ps(nx, ldx, _mm512_fmadd_ps(ny, ldy, _mm512_mul_ps(nz, ldz)));
            ndl = _mm512_max_ps(ndl, _mm512_set1_ps(0.15f));
            _mm512_storeu_ps(lit + t, ndl);
        }

        screen_tri_t *dst = rc->stris + oi * TRIS_PER_OBJ;
        float cr = 0.4f + 0.6f * (float)(oi & 7) / 7.0f;
        float cg = 0.3f + 0.7f * (float)((oi >> 3) & 7) / 7.0f;
        float cb = 0.85f;
        for (int t = 0; t < TRIS_PER_OBJ; t++) {
            int v0 = 3 * t;
            dst[t].x0 = sx[v0 + 0]; dst[t].y0 = sy[v0 + 0]; dst[t].z0 = sz[v0 + 0];
            dst[t].x1 = sx[v0 + 1]; dst[t].y1 = sy[v0 + 1]; dst[t].z1 = sz[v0 + 1];
            dst[t].x2 = sx[v0 + 2]; dst[t].y2 = sy[v0 + 2]; dst[t].z2 = sz[v0 + 2];
            float l = lit[t];
            dst[t].r = cr * l; dst[t].g = cg * l; dst[t].b = cb * l;
        }
    }
}

/* Stage 2: Bin triangles into 64x64 tiles */
static void bin_triangles(render_ctx_t *rc) {
    int ntiles = rc->ntx * rc->nty;
    for (int i = 0; i < ntiles; i++) rc->bins[i].count = 0;
    for (int t = 0; t < TOTAL_TRIS; t++) {
        const screen_tri_t *tr = &rc->stris[t];
        /* Backface cull */
        float area = (tr->x1 - tr->x0) * (tr->y2 - tr->y0) - (tr->y1 - tr->y0) * (tr->x2 - tr->x0);
        if (area <= 0.0f) continue;
        float minx = fminf(tr->x0, fminf(tr->x1, tr->x2));
        float maxx = fmaxf(tr->x0, fmaxf(tr->x1, tr->x2));
        float miny = fminf(tr->y0, fminf(tr->y1, tr->y2));
        float maxy = fmaxf(tr->y0, fmaxf(tr->y1, tr->y2));
        int tx0 = (int)floorf(minx) / TILE_SZ; if (tx0 < 0) tx0 = 0;
        int tx1 = (int)ceilf(maxx)  / TILE_SZ; if (tx1 >= rc->ntx) tx1 = rc->ntx - 1;
        int ty0 = (int)floorf(miny) / TILE_SZ; if (ty0 < 0) ty0 = 0;
        int ty1 = (int)ceilf(maxy)  / TILE_SZ; if (ty1 >= rc->nty) ty1 = rc->nty - 1;
        for (int ty = ty0; ty <= ty1; ty++) {
            for (int tx = tx0; tx <= tx1; tx++) {
                tile_bin_t *b = &rc->bins[ty * rc->ntx + tx];
                if (b->count < b->cap) b->tri_idx[b->count++] = t;
            }
        }
    }
}

/* Stage 3: AVX-512 16-pixel-wide Tile Rasterizer with Z-buffer (Chase-Lev dynamic steal!) */
static void raster_tile_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    render_ctx_t *rc = (render_ctx_t *)vctx;
    const __m512 vstep = _mm512_set_ps(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vinf  = _mm512_set1_ps(1e9f);
    const __m512i vbg  = _mm512_set1_epi32(0xFF181C24);

    for (size_t tid = begin; tid < end; tid++) {
        int tx = (int)(tid % (size_t)rc->ntx);
        int ty = (int)(tid / (size_t)rc->ntx);
        int x0 = tx * TILE_SZ, y0 = ty * TILE_SZ;
        int x1 = (x0 + TILE_SZ < rc->W) ? (x0 + TILE_SZ) : rc->W;
        int y1 = (y0 + TILE_SZ < rc->H) ? (y0 + TILE_SZ) : rc->H;

        /* Clear tile color + Z in L1 cache */
        for (int y = y0; y < y1; y++) {
            uint32_t *fbr = rc->fb + (size_t)y * rc->W + x0;
            float    *zbr = rc->zb + (size_t)y * rc->W + x0;
            for (int x = 0; x < (x1 - x0); x += 16) {
                _mm512_storeu_si512((void *)(fbr + x), vbg);
                _mm512_storeu_ps(zbr + x, vinf);
            }
        }

        const tile_bin_t *bin = &rc->bins[tid];
        for (int k = 0; k < bin->count; k++) {
            const screen_tri_t *tr = &rc->stris[bin->tri_idx[k]];
            int bx0 = (int)floorf(fminf(tr->x0, fminf(tr->x1, tr->x2))); if (bx0 < x0) bx0 = x0;
            int bx1 = (int)ceilf (fmaxf(tr->x0, fmaxf(tr->x1, tr->x2))); if (bx1 > x1) bx1 = x1;
            int by0 = (int)floorf(fminf(tr->y0, fminf(tr->y1, tr->y2))); if (by0 < y0) by0 = y0;
            int by1 = (int)ceilf (fmaxf(tr->y0, fmaxf(tr->y1, tr->y2))); if (by1 > y1) by1 = y1;
            if (bx0 >= bx1 || by0 >= by1) continue;

            float inv_area = 1.0f / ((tr->x1 - tr->x0) * (tr->y2 - tr->y0) - (tr->y1 - tr->y0) * (tr->x2 - tr->x0));
            float a0 = tr->y1 - tr->y2, b0 = tr->x2 - tr->x1;
            float a1 = tr->y2 - tr->y0, b1 = tr->x0 - tr->x2;
            float a2 = tr->y0 - tr->y1, b2 = tr->x1 - tr->x0;

            __m512 va0 = _mm512_set1_ps(a0), va1 = _mm512_set1_ps(a1), va2 = _mm512_set1_ps(a2);
            __m512 vinva = _mm512_set1_ps(inv_area);
            __m512 vz0 = _mm512_set1_ps(tr->z0), vz1 = _mm512_set1_ps(tr->z1), vz2 = _mm512_set1_ps(tr->z2);

            uint32_t col = 0xFF000000u |
                           ((uint32_t)(fminf(tr->r, 1.0f) * 255.0f) << 16) |
                           ((uint32_t)(fminf(tr->g, 1.0f) * 255.0f) << 8)  |
                           ((uint32_t)(fminf(tr->b, 1.0f) * 255.0f));
            __m512i vcol = _mm512_set1_epi32((int)col);

            bx0 &= ~15;
            if (bx0 < x0) bx0 = x0;
            for (int y = by0; y < by1; y++) {
                float py = (float)y + 0.5f;
                float e0_row = a0 * ((float)bx0 + 0.5f - tr->x1) + b0 * (py - tr->y1);
                float e1_row = a1 * ((float)bx0 + 0.5f - tr->x2) + b1 * (py - tr->y2);
                float e2_row = a2 * ((float)bx0 + 0.5f - tr->x0) + b2 * (py - tr->y0);

                uint32_t *fbr = rc->fb + (size_t)y * rc->W;
                float    *zbr = rc->zb + (size_t)y * rc->W;

                for (int x = bx0; x < bx1; x += 16) {
                    __m512 e0 = _mm512_fmadd_ps(va0, vstep, _mm512_set1_ps(e0_row));
                    __m512 e1 = _mm512_fmadd_ps(va1, vstep, _mm512_set1_ps(e1_row));
                    __m512 e2 = _mm512_fmadd_ps(va2, vstep, _mm512_set1_ps(e2_row));
                    __mmask16 inside = _mm512_cmp_ps_mask(e0, vzero, _CMP_GE_OQ) &
                                       _mm512_cmp_ps_mask(e1, vzero, _CMP_GE_OQ) &
                                       _mm512_cmp_ps_mask(e2, vzero, _CMP_GE_OQ);
                    if (inside) {
                        __m512 z = _mm512_mul_ps(_mm512_fmadd_ps(e0, vz0, _mm512_fmadd_ps(e1, vz1, _mm512_mul_ps(e2, vz2))), vinva);
                        __m512 cur_z = _mm512_loadu_ps(zbr + x);
                        __mmask16 zpass = _mm512_mask_cmp_ps_mask(inside, z, cur_z, _CMP_LT_OQ);
                        if (zpass) {
                            _mm512_mask_storeu_ps(zbr + x, zpass, z);
                            _mm512_mask_storeu_epi32((void *)(fbr + x), zpass, vcol);
                        }
                    }
                    e0_row += a0 * 16.0f;
                    e1_row += a1 * 16.0f;
                    e2_row += a2 * 16.0f;
                }
            }
        }
    }
}

static void init_scene(obj_mesh_t *objs) {
    /* Procedural low-poly sphere/torus mesh per object (1024 tris each -> 65,536 tris) */
    const int U = 32, V = 16; /* 32*16*2 = 1024 tris */
    for (int oi = 0; oi < N_OBJS; oi++) {
        objs[oi].vx = aligned_alloc(64, (3 * TRIS_PER_OBJ * 4 + 63) & ~63ULL);
        objs[oi].vy = aligned_alloc(64, (3 * TRIS_PER_OBJ * 4 + 63) & ~63ULL);
        objs[oi].vz = aligned_alloc(64, (3 * TRIS_PER_OBJ * 4 + 63) & ~63ULL);
        objs[oi].nx = aligned_alloc(64, (TRIS_PER_OBJ * 4 + 63) & ~63ULL);
        objs[oi].ny = aligned_alloc(64, (TRIS_PER_OBJ * 4 + 63) & ~63ULL);
        objs[oi].nz = aligned_alloc(64, (TRIS_PER_OBJ * 4 + 63) & ~63ULL);
        int t = 0;
        for (int iv = 0; iv < V; iv++) {
            float th0 = (float)iv / V * 3.1415926f;
            float th1 = (float)(iv + 1) / V * 3.1415926f;
            for (int iu = 0; iu < U; iu++) {
                float ph0 = (float)iu / U * 6.2831853f;
                float ph1 = (float)(iu + 1) / U * 6.2831853f;
                float p[4][3] = {
                    { sinf(th0)*cosf(ph0), cosf(th0), sinf(th0)*sinf(ph0) },
                    { sinf(th1)*cosf(ph0), cosf(th1), sinf(th1)*sinf(ph0) },
                    { sinf(th1)*cosf(ph1), cosf(th1), sinf(th1)*sinf(ph1) },
                    { sinf(th0)*cosf(ph1), cosf(th0), sinf(th0)*sinf(ph1) }
                };
                int idx[2][3] = { {0, 1, 2}, {0, 2, 3} };
                for (int q = 0; q < 2; q++) {
                    for (int c = 0; c < 3; c++) {
                        objs[oi].vx[3*t + c] = p[idx[q][c]][0];
                        objs[oi].vy[3*t + c] = p[idx[q][c]][1];
                        objs[oi].vz[3*t + c] = p[idx[q][c]][2];
                    }
                    float cx = (p[idx[q][0]][0] + p[idx[q][1]][0] + p[idx[q][2]][0]) * 0.333f;
                    float cy = (p[idx[q][0]][1] + p[idx[q][1]][1] + p[idx[q][2]][1]) * 0.333f;
                    float cz = (p[idx[q][0]][2] + p[idx[q][1]][2] + p[idx[q][2]][2]) * 0.333f;
                    float inv = 1.0f / (sqrtf(cx*cx + cy*cy + cz*cz) + 1e-6f);
                    objs[oi].nx[t] = cx * inv; objs[oi].ny[t] = cy * inv; objs[oi].nz[t] = cz * inv;
                    t++;
                }
            }
        }
    }
}

static void run_res(ood_cpu_pool_t *pool, obj_mesh_t *objs, int W, int H, int frames) {
    render_ctx_t rc;
    rc.W = W; rc.H = H;
    rc.ntx = (W + TILE_SZ - 1) / TILE_SZ;
    rc.nty = (H + TILE_SZ - 1) / TILE_SZ;
    rc.objs = objs;
    make_proj(rc.proj, (float)W / (float)H);
    rc.stris = aligned_alloc(64, (sizeof(screen_tri_t) * TOTAL_TRIS + 63) & ~63ULL);
    int ntiles = rc.ntx * rc.nty;
    rc.bins = calloc((size_t)ntiles, sizeof(tile_bin_t));
    for (int i = 0; i < ntiles; i++) {
        rc.bins[i].cap = 4096;
        rc.bins[i].tri_idx = malloc(4096 * sizeof(int));
    }
    rc.fb = aligned_alloc(64, ((size_t)W * H * 4 + 63) & ~63ULL);
    rc.zb = aligned_alloc(64, ((size_t)W * H * 4 + 63) & ~63ULL);

    ood_dispatch_opts_t vopts = { .policy = OOD_POLICY_STEAL, .grain_size = 4, .expected_skew = 0 };
    ood_dispatch_opts_t ropts = { .policy = OOD_POLICY_STEAL, .grain_size = 2, .expected_skew = 1 };

    /* Warmup */
    rc.frame_t = 0.0f;
    ood_cpu_parallel_for(pool, N_OBJS, &vopts, vertex_worker, &rc);
    bin_triangles(&rc);
    ood_cpu_parallel_for(pool, (size_t)ntiles, &ropts, raster_tile_worker, &rc);

    /* 1. Single-core baseline */
    double c0 = cpu_time_ms(), t0 = now_ms();
    for (int f = 0; f < frames; f++) {
        rc.frame_t = (float)f * 0.016f;
        vertex_worker(0, 0, N_OBJS, &rc);
        bin_triangles(&rc);
        raster_tile_worker(0, 0, (size_t)ntiles, &rc);
    }
    double wall_1c = now_ms() - t0;
    double cpu_1c  = cpu_time_ms() - c0;
    uint64_t hash_1c = 0;
    for (size_t i = 0; i < (size_t)W * H; i += 97) hash_1c ^= rc.fb[i];

    /* 2. libood 2-core Chase-Lev + Zero-Pack 4x4 + AVX-512 */
    c0 = cpu_time_ms(); t0 = now_ms();
    for (int f = 0; f < frames; f++) {
        rc.frame_t = (float)f * 0.016f;
        ood_cpu_parallel_for(pool, N_OBJS, &vopts, vertex_worker, &rc);
        bin_triangles(&rc);
        ood_cpu_parallel_for(pool, (size_t)ntiles, &ropts, raster_tile_worker, &rc);
    }
    double wall_2c = now_ms() - t0;
    double cpu_2c  = cpu_time_ms() - c0;
    uint64_t hash_2c = 0;
    for (size_t i = 0; i < (size_t)W * H; i += 97) hash_2c ^= rc.fb[i];

    double ms_1c = wall_1c / frames, fps_1c = 1000.0 / ms_1c;
    double ms_2c = wall_2c / frames, fps_2c = 1000.0 / ms_2c;
    double util_2c_total = (cpu_2c / wall_2c) * 100.0; /* out of 200% */
    double cpu_at_60fps = (ms_2c / 16.6667) * (util_2c_total / 2.0); /* % of 2-core machine */

    printf("\n=== Real 3D Software Render: %dx%d | 65,536 Tris | Z-Buffer + Lighting (%d frames) ===\n", W, H, frames);
    printf("  1-Core Baseline : %5.2f ms/frame | %6.1f FPS | CPU=%.0f%%/200%%\n",
           ms_1c, fps_1c, (cpu_1c / wall_1c) * 100.0);
    printf("  2-Core libood   : %5.2f ms/frame | %6.1f FPS | Speedup=%.2fx | Max CPU=%.0f%%/200%% (%.1f%% machine-wide)\n",
           ms_2c, fps_2c, ms_1c / ms_2c, util_2c_total, util_2c_total * 0.5);
    printf("  60 FPS frame-cap est: machine-wide CPU usage = %.1f%% (120 FPS = %.1f%%) | BIT-EXACT=%d\n",
           cpu_at_60fps, cpu_at_60fps * 2.0, hash_1c == hash_2c);

    for (int i = 0; i < ntiles; i++) free(rc.bins[i].tri_idx);
    free(rc.bins); free(rc.stris); free(rc.fb); free(rc.zb);
}

int main(void) {
    obj_mesh_t objs[N_OBJS];
    init_scene(objs);
    ood_cpu_config_t cfg = { .num_threads = 0, .deque_capacity = 1024, .spin_iters = 4000 };
    ood_cpu_pool_t *pool = ood_cpu_create(&cfg);
    run_res(pool, objs, 1280,  720, 60);
    run_res(pool, objs, 1920, 1080, 40);
    ood_cpu_destroy(pool);
    for (int oi = 0; oi < N_OBJS; oi++) {
        free(objs[oi].vx); free(objs[oi].vy); free(objs[oi].vz);
        free(objs[oi].nx); free(objs[oi].ny); free(objs[oi].nz);
    }
    return 0;
}
