/*
 * bench_gemma3_real.c — Real Gemma-3-1B-IT safetensors Inference Benchmark on libood v0.7.6
 *
 * Modes:
 *   omp_f32     : Baseline OpenMP FP32
 *   ood_f32     : libood AVX-512 FP32 GEMM + Clustered Zero-Mutex Pool
 *   ood_dual_i8 : libood Fused Dual-INT8 (15-bit precision, VNNI)
 *   ood_i8      : libood Pure INT8 VNNI (per-tensor scale)
 *   ood_i8_pc   : libood v0.7.5 Per-Row x Per-Channel INT8 VNNI (BSP per-op dispatch)
 *   ood_bigcpu  : libood v0.7.6 Persistent Big-CPU Wave (1 launch for ALL decode tokens x 26 layers,
 *                 fused QKV, register-fused Gate+Up+GeGLU, zero-pack 64-col dual-panel VNNI GEMV,
 *                 lock-free scoreboard, parallel lm_head + local argmax)
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "ood.h"
#include "ood_gemm.h"

#define G3_VOCAB     262144
#define G3_DIM       1152
#define G3_INTER     6912
#define G3_LAYERS    26
#define G3_Q_HEADS   4
#define G3_KV_HEADS  1
#define G3_HEAD_DIM  256
#define G3_Q_DIM     (G3_Q_HEADS * G3_HEAD_DIM)
#define G3_KV_DIM    (G3_KV_HEADS * G3_HEAD_DIM)
#define G3_QKV_DIM   (G3_Q_DIM + G3_KV_DIM + G3_KV_DIM) /* 1536 */
#define G3_SW_WIN    512
#define G3_SW_PAT    6
#define G3_EPS       1e-6f
#define G3_MAX_SEQ   512
#define G3_MAX_SLOTS 64

typedef enum {
    MODE_OMP_F32 = 0,
    MODE_OOD_F32 = 1,
    MODE_OOD_DUAL_I8 = 2,
    MODE_OOD_I8 = 3,
    MODE_OOD_I8_PC = 4,
    MODE_OOD_BIGCPU = 5
} run_mode_t;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

typedef struct {
    const uint8_t *base;
    size_t file_size;
    const char *json;
    size_t json_len;
    const uint8_t *data;
} sf_file_t;

static int sf_open(const char *path, sf_file_t *sf) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open safetensors"); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { perror("mmap"); return -1; }
    sf->base = (const uint8_t *)p;
    sf->file_size = (size_t)st.st_size;
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, sf->base, 8);
    sf->json = (const char *)(sf->base + 8);
    sf->json_len = (size_t)hdr_len;
    sf->data = sf->base + 8 + hdr_len;
    return 0;
}

static void sf_close(sf_file_t *sf) {
    if (sf->base) munmap((void *)sf->base, sf->file_size);
    memset(sf, 0, sizeof(*sf));
}

static const uint16_t *sf_get_bf16(const sf_file_t *sf, const char *name, size_t expected_elems) {
    char pat[256];
    snprintf(pat, sizeof(pat), "\"%s\"", name);
    const char *p = strstr(sf->json, pat);
    if (!p || (size_t)(p - sf->json) >= sf->json_len) {
        fprintf(stderr, "Missing tensor: %s\n", name);
        exit(1);
    }
    const char *off = strstr(p, "\"data_offsets\"");
    if (!off) { fprintf(stderr, "No data_offsets for %s\n", name); exit(1); }
    const char *lb = strchr(off, '[');
    if (!lb) exit(1);
    unsigned long long s0 = 0, s1 = 0;
    if (sscanf(lb + 1, " %llu , %llu", &s0, &s1) != 2) {
        fprintf(stderr, "Bad offsets for %s\n", name);
        exit(1);
    }
    if ((size_t)(s1 - s0) != expected_elems * 2) {
        fprintf(stderr, "Size mismatch for %s: got %llu bytes, expected %zu\n",
                name, (unsigned long long)(s1 - s0), expected_elems * 2);
        exit(1);
    }
    return (const uint16_t *)(sf->data + s0);
}

typedef struct {
    int K, N;
    float *w_nk;
    float *w_kn;
    ood_gemm_i8_bpack_t bp_hi;
    ood_gemm_i8_bpack_t bp_lo;
    float s_hi, s_lo;
} linear_w_t;

static void linear_w_init(linear_w_t *lw, const uint16_t *bf16_nk, int N, int K, run_mode_t mode) {
    memset(lw, 0, sizeof(*lw));
    lw->K = K;
    lw->N = N;
    size_t sz = (size_t)N * (size_t)K;

    if (mode == MODE_OMP_F32) {
        lw->w_nk = (float *)aligned_alloc(64, ((sz * sizeof(float) + 63) & ~63ULL));
        for (size_t i = 0; i < sz; i++) lw->w_nk[i] = bf16_to_f32(bf16_nk[i]);
        return;
    }

    if (mode == MODE_OOD_I8_PC || mode == MODE_OOD_BIGCPU) {
        float *tmp_nk = (float *)aligned_alloc(64, ((sz * sizeof(float) + 63) & ~63ULL));
        for (size_t i = 0; i < sz; i++) tmp_nk[i] = bf16_to_f32(bf16_nk[i]);
        if (ood_gemm_i8_pack_b_f32_pc(K, N, OOD_GEMM_TRANS, tmp_nk, K, &lw->bp_hi) != 0) {
            fprintf(stderr, "pack_b_f32_pc OOM\n");
            exit(1);
        }
        free(tmp_nk);
        return;
    }

    float *tmp_kn = (float *)aligned_alloc(64, ((sz * sizeof(float) + 63) & ~63ULL));
    for (int n = 0; n < N; n++) {
        const uint16_t *row = bf16_nk + (size_t)n * K;
        for (int k = 0; k < K; k++) {
            tmp_kn[(size_t)k * N + n] = bf16_to_f32(row[k]);
        }
    }

    if (mode == MODE_OOD_F32) {
        lw->w_kn = tmp_kn;
        return;
    }

    int8_t *hi = (int8_t *)malloc(sz);
    int8_t *lo = (int8_t *)malloc(sz);
    ood_quantize_dual_i8(tmp_kn, sz, hi, lo, &lw->s_hi, &lw->s_lo);
    free(tmp_kn);

    if (ood_gemm_i8_pack_b(K, N, hi, N, &lw->bp_hi) != 0) { fprintf(stderr, "pack hi OOM\n"); exit(1); }
    free(hi);
    if (mode == MODE_OOD_DUAL_I8) {
        if (ood_gemm_i8_pack_b(K, N, lo, N, &lw->bp_lo) != 0) { fprintf(stderr, "pack lo OOM\n"); exit(1); }
    }
    free(lo);
}

static void linear_w_init_qkv_fused(
    linear_w_t *lw,
    const uint16_t *q_bf16, const uint16_t *k_bf16, const uint16_t *v_bf16
) {
    memset(lw, 0, sizeof(*lw));
    lw->K = G3_DIM;
    lw->N = G3_QKV_DIM;
    size_t sz = (size_t)G3_QKV_DIM * G3_DIM;
    float *tmp = (float *)aligned_alloc(64, ((sz * sizeof(float) + 63) & ~63ULL));
    size_t off = 0;
    for (size_t i = 0; i < (size_t)G3_Q_DIM * G3_DIM; i++)  tmp[off++] = bf16_to_f32(q_bf16[i]);
    for (size_t i = 0; i < (size_t)G3_KV_DIM * G3_DIM; i++) tmp[off++] = bf16_to_f32(k_bf16[i]);
    for (size_t i = 0; i < (size_t)G3_KV_DIM * G3_DIM; i++) tmp[off++] = bf16_to_f32(v_bf16[i]);
    if (ood_gemm_i8_pack_b_f32_pc(G3_DIM, G3_QKV_DIM, OOD_GEMM_TRANS, tmp, G3_DIM, &lw->bp_hi) != 0) {
        fprintf(stderr, "pack_qkv OOM\n");
        exit(1);
    }
    free(tmp);
}

static void linear_w_free(linear_w_t *lw) {
    free(lw->w_nk);
    free(lw->w_kn);
    ood_gemm_i8_free_b(&lw->bp_hi);
    ood_gemm_i8_free_b(&lw->bp_lo);
    memset(lw, 0, sizeof(*lw));
}

typedef struct {
    int8_t *a_hi;
    int8_t *a_lo;
    float  *row_scales;
    size_t cap;
    int    max_m;
} quant_scratch_t;

static void linear_forward(
    ood_cpu_pool_t *pool, run_mode_t mode,
    const linear_w_t *lw,
    const float *X, int M,
    float *Y,
    quant_scratch_t *qs
) {
    int K = lw->K, N = lw->N;
    if (mode == MODE_OMP_F32) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int n = 0; n < N; n++) {
            const float *wn = lw->w_nk + (size_t)n * K;
            for (int m = 0; m < M; m++) {
                const float *xm = X + (size_t)m * K;
                float acc = 0.0f;
                for (int k = 0; k < K; k++) acc += xm[k] * wn[k];
                Y[(size_t)m * N + n] = acc;
            }
        }
        return;
    }

    if (mode == MODE_OOD_F32) {
        ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS,
                     M, N, K, 1.0f, X, K, lw->w_kn, N, 0.0f, Y, N);
        return;
    }

    size_t asz = (size_t)M * (size_t)K;
    if (asz > qs->cap) {
        free(qs->a_hi);
        free(qs->a_lo);
        qs->a_hi = (int8_t *)aligned_alloc(64, (asz + 63) & ~63ULL);
        qs->a_lo = (int8_t *)aligned_alloc(64, (asz + 63) & ~63ULL);
        qs->cap = asz;
    }
    if (M > qs->max_m) {
        free(qs->row_scales);
        qs->row_scales = (float *)aligned_alloc(64, (((size_t)M * sizeof(float)) + 63) & ~63ULL);
        qs->max_m = M;
    }

    if (mode == MODE_OOD_I8_PC || mode == MODE_OOD_BIGCPU) {
        ood_quantize_rows_i8(X, M, K, K, qs->a_hi, qs->row_scales);
        ood_gemm_i8_prepacked_pc(pool, M, N, K, qs->a_hi, K, qs->row_scales, &lw->bp_hi, Y, N);
        return;
    }

    float sa_hi = 0.0f, sa_lo = 0.0f;
    ood_quantize_dual_i8(X, asz, qs->a_hi, qs->a_lo, &sa_hi, &sa_lo);

    if (mode == MODE_OOD_I8) {
        ood_gemm_i8_prepacked(pool, M, N, K, qs->a_hi, K, &lw->bp_hi, sa_hi * lw->s_hi, Y, N);
    } else {
        float s_hh = sa_hi * lw->s_hi;
        float s_hl = sa_hi * lw->s_lo;
        ood_gemm_dual_i8_fused(pool, M, N, K,
                               qs->a_hi, qs->a_lo, K,
                               &lw->bp_hi, &lw->bp_lo,
                               s_hh, s_hl, Y, N);
    }
}

typedef struct {
    float input_ln[G3_DIM];
    float post_attn_ln[G3_DIM];
    float pre_ff_ln[G3_DIM];
    float post_ff_ln[G3_DIM];
    float q_norm[G3_HEAD_DIM];
    float k_norm[G3_HEAD_DIM];
    linear_w_t w_q, w_k, w_v, w_qkv, w_o;
    linear_w_t w_gate, w_up, w_down;
} g3_layer_t;

typedef struct {
    const uint16_t *embed_bf16;
    linear_w_t lm_head;
    float final_norm[G3_DIM];
    g3_layer_t layers[G3_LAYERS];
} g3_model_t;

static void load_bf16_vec(float *dst, const uint16_t *src, int n) {
    for (int i = 0; i < n; i++) dst[i] = bf16_to_f32(src[i]);
}

static void g3_model_load(g3_model_t *m, const sf_file_t *sf, run_mode_t mode) {
    memset(m, 0, sizeof(*m));
    m->embed_bf16 = sf_get_bf16(sf, "model.embed_tokens.weight", (size_t)G3_VOCAB * G3_DIM);
    load_bf16_vec(m->final_norm, sf_get_bf16(sf, "model.norm.weight", G3_DIM), G3_DIM);
    linear_w_init(&m->lm_head, m->embed_bf16, G3_VOCAB, G3_DIM, mode);

    char name[128];
    for (int l = 0; l < G3_LAYERS; l++) {
        g3_layer_t *ly = &m->layers[l];
        snprintf(name, sizeof(name), "model.layers.%d.input_layernorm.weight", l);
        load_bf16_vec(ly->input_ln, sf_get_bf16(sf, name, G3_DIM), G3_DIM);
        snprintf(name, sizeof(name), "model.layers.%d.post_attention_layernorm.weight", l);
        load_bf16_vec(ly->post_attn_ln, sf_get_bf16(sf, name, G3_DIM), G3_DIM);
        snprintf(name, sizeof(name), "model.layers.%d.pre_feedforward_layernorm.weight", l);
        load_bf16_vec(ly->pre_ff_ln, sf_get_bf16(sf, name, G3_DIM), G3_DIM);
        snprintf(name, sizeof(name), "model.layers.%d.post_feedforward_layernorm.weight", l);
        load_bf16_vec(ly->post_ff_ln, sf_get_bf16(sf, name, G3_DIM), G3_DIM);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_norm.weight", l);
        load_bf16_vec(ly->q_norm, sf_get_bf16(sf, name, G3_HEAD_DIM), G3_HEAD_DIM);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_norm.weight", l);
        load_bf16_vec(ly->k_norm, sf_get_bf16(sf, name, G3_HEAD_DIM), G3_HEAD_DIM);

        snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_proj.weight", l);
        const uint16_t *qb = sf_get_bf16(sf, name, G3_Q_DIM * G3_DIM);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_proj.weight", l);
        const uint16_t *kb = sf_get_bf16(sf, name, G3_KV_DIM * G3_DIM);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.v_proj.weight", l);
        const uint16_t *vb = sf_get_bf16(sf, name, G3_KV_DIM * G3_DIM);

        if (mode == MODE_OOD_BIGCPU) {
            linear_w_init_qkv_fused(&ly->w_qkv, qb, kb, vb);
        } else {
            linear_w_init(&ly->w_q, qb, G3_Q_DIM, G3_DIM, mode);
            linear_w_init(&ly->w_k, kb, G3_KV_DIM, G3_DIM, mode);
            linear_w_init(&ly->w_v, vb, G3_KV_DIM, G3_DIM, mode);
        }

        snprintf(name, sizeof(name), "model.layers.%d.self_attn.o_proj.weight", l);
        linear_w_init(&ly->w_o, sf_get_bf16(sf, name, G3_DIM * G3_Q_DIM), G3_DIM, G3_Q_DIM, mode);
        snprintf(name, sizeof(name), "model.layers.%d.mlp.gate_proj.weight", l);
        linear_w_init(&ly->w_gate, sf_get_bf16(sf, name, G3_INTER * G3_DIM), G3_INTER, G3_DIM, mode);
        snprintf(name, sizeof(name), "model.layers.%d.mlp.up_proj.weight", l);
        linear_w_init(&ly->w_up, sf_get_bf16(sf, name, G3_INTER * G3_DIM), G3_INTER, G3_DIM, mode);
        snprintf(name, sizeof(name), "model.layers.%d.mlp.down_proj.weight", l);
        linear_w_init(&ly->w_down, sf_get_bf16(sf, name, G3_DIM * G3_INTER), G3_DIM, G3_INTER, mode);
    }
}

static void g3_model_free(g3_model_t *m) {
    linear_w_free(&m->lm_head);
    for (int l = 0; l < G3_LAYERS; l++) {
        g3_layer_t *ly = &m->layers[l];
        linear_w_free(&ly->w_q);
        linear_w_free(&ly->w_k);
        linear_w_free(&ly->w_v);
        linear_w_free(&ly->w_qkv);
        linear_w_free(&ly->w_o);
        linear_w_free(&ly->w_gate);
        linear_w_free(&ly->w_up);
        linear_w_free(&ly->w_down);
    }
}

static void gemma_rmsnorm(float *y, const float *x, const float *w, int rows, int dim) {
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * dim;
        float *yr = y + (size_t)r * dim;
        float ss = 0.0f;
        for (int i = 0; i < dim; i++) ss += xr[i] * xr[i];
        float inv = 1.0f / sqrtf(ss / (float)dim + G3_EPS);
        for (int i = 0; i < dim; i++) yr[i] = xr[i] * inv * (1.0f + w[i]);
    }
}

static void apply_rope(float *vec, int n_heads, int head_dim, int pos, double theta) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        double freq = 1.0 / pow(theta, (2.0 * i) / (double)head_dim);
        double ang = (double)pos * freq;
        float c = (float)cos(ang);
        float s = (float)sin(ang);
        for (int h = 0; h < n_heads; h++) {
            float *vh = vec + h * head_dim;
            float x0 = vh[i];
            float x1 = vh[i + half];
            vh[i]        = x0 * c - x1 * s;
            vh[i + half] = x1 * c + x0 * s;
        }
    }
}

static inline float gelu_tanh(float x) {
    const float c = 0.7978845608f;
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

typedef struct {
    float *gate;
    const float *up;
} geglu_ctx_t;

static void geglu_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    geglu_ctx_t *ctx = (geglu_ctx_t *)vctx;
    float *g = ctx->gate;
    const float *u = ctx->up;
    for (size_t i = begin; i < end; i++) g[i] = gelu_tanh(g[i]) * u[i];
}

typedef struct {
    const float *q;
    const float *lkc;
    const float *lvc;
    float *attn;
    int pos0;
    int is_global;
    float attn_scale;
} attn_ctx_t;

static void attn_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    attn_ctx_t *ctx = (attn_ctx_t *)vctx;
    float scores[G3_MAX_SEQ];
    for (size_t idx = begin; idx < end; idx++) {
        int t = (int)(idx / G3_Q_HEADS);
        int h = (int)(idx % G3_Q_HEADS);
        int qpos = ctx->pos0 + t;
        int k_start = ctx->is_global ? 0 : (qpos + 1 > G3_SW_WIN ? qpos + 1 - G3_SW_WIN : 0);
        int k_end = qpos + 1;
        const float *qh = ctx->q + (size_t)t * G3_Q_DIM + h * G3_HEAD_DIM;
        float max_s = -1e30f;
        for (int kp = k_start; kp < k_end; kp++) {
            const float *kh = ctx->lkc + (size_t)kp * G3_KV_DIM;
            float dot = 0.0f;
            for (int d = 0; d < G3_HEAD_DIM; d++) dot += qh[d] * kh[d];
            float s = dot * ctx->attn_scale;
            scores[kp] = s;
            if (s > max_s) max_s = s;
        }
        float sum_e = 0.0f;
        for (int kp = k_start; kp < k_end; kp++) {
            float e = expf(scores[kp] - max_s);
            scores[kp] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        float *oh = ctx->attn + (size_t)t * G3_Q_DIM + h * G3_HEAD_DIM;
        memset(oh, 0, G3_HEAD_DIM * sizeof(float));
        for (int kp = k_start; kp < k_end; kp++) {
            float w = scores[kp] * inv_sum;
            const float *vh = ctx->lvc + (size_t)kp * G3_KV_DIM;
            for (int d = 0; d < G3_HEAD_DIM; d++) oh[d] += w * vh[d];
        }
    }
}

typedef struct {
    float *k_cache;
    float *v_cache;
    float *x, *h, *q, *k, *v, *qkv, *attn, *o, *gate, *up, *logits;
    quant_scratch_t qs;
} g3_state_t;

static void g3_state_init(g3_state_t *st) {
    memset(st, 0, sizeof(*st));
    st->k_cache = (float *)calloc((size_t)G3_LAYERS * G3_MAX_SEQ * G3_KV_DIM, sizeof(float));
    st->v_cache = (float *)calloc((size_t)G3_LAYERS * G3_MAX_SEQ * G3_KV_DIM, sizeof(float));
    st->x       = (float *)aligned_alloc(64, ((size_t)G3_MAX_SEQ * G3_DIM * sizeof(float) + 63) & ~63ULL);
    st->h       = (float *)aligned_alloc(64, ((size_t)G3_MAX_SEQ * G3_DIM * sizeof(float) + 63) & ~63ULL);
    st->q       = (float *)aligned_alloc(64, ((size_t)G3_MAX_SEQ * G3_Q_DIM * sizeof(float) + 63) & ~63ULL);
    st->k       = (float *)aligned_alloc(64, ((size_t)G3_MAX_SEQ * G3_KV_DIM * sizeof(float) + 63) & ~63ULL);
    st->v       = (float *)aligned_alloc(64, ((size_t)G3_MAX_SEQ * G3_KV_DIM * sizeof(float) + 63) & ~63ULL);
    st->qkv     = (float *)aligned_alloc(64, ((size_t)G3_MAX_SEQ * G3_QKV_DIM * sizeof(float) + 63) & ~63ULL);
    st->attn    = (float *)aligned_alloc(64, ((size_t)G3_MAX_SEQ * G3_Q_DIM * sizeof(float) + 63) & ~63ULL);
    st->o       = (float *)aligned_alloc(64, ((size_t)G3_MAX_SEQ * G3_DIM * sizeof(float) + 63) & ~63ULL);
    st->gate    = (float *)aligned_alloc(64, ((size_t)G3_MAX_SEQ * G3_INTER * sizeof(float) + 63) & ~63ULL);
    st->up      = (float *)aligned_alloc(64, ((size_t)G3_MAX_SEQ * G3_INTER * sizeof(float) + 63) & ~63ULL);
    st->logits  = (float *)aligned_alloc(64, ((size_t)G3_VOCAB * sizeof(float) + 63) & ~63ULL);
}

static void g3_state_free(g3_state_t *st) {
    free(st->k_cache); free(st->v_cache);
    free(st->x); free(st->h); free(st->q); free(st->k); free(st->v); free(st->qkv);
    free(st->attn); free(st->o); free(st->gate); free(st->up); free(st->logits);
    free(st->qs.a_hi); free(st->qs.a_lo); free(st->qs.row_scales);
}

static int g3_forward_chunk(
    ood_cpu_pool_t *pool, run_mode_t mode,
    const g3_model_t *m, g3_state_t *st,
    const int *tokens, int M, int pos0
) {
    const float emb_scale = sqrtf((float)G3_DIM);
    for (int t = 0; t < M; t++) {
        const uint16_t *erow = m->embed_bf16 + (size_t)tokens[t] * G3_DIM;
        float *xt = st->x + (size_t)t * G3_DIM;
        for (int i = 0; i < G3_DIM; i++) xt[i] = bf16_to_f32(erow[i]) * emb_scale;
    }

    const float attn_scale = 1.0f / sqrtf((float)G3_HEAD_DIM);

    for (int l = 0; l < G3_LAYERS; l++) {
        const g3_layer_t *ly = &m->layers[l];
        int is_global = (((l + 1) % G3_SW_PAT) == 0);
        double theta = is_global ? 1000000.0 : 10000.0;

        gemma_rmsnorm(st->h, st->x, ly->input_ln, M, G3_DIM);

        float *lkc = st->k_cache + (size_t)l * G3_MAX_SEQ * G3_KV_DIM;
        float *lvc = st->v_cache + (size_t)l * G3_MAX_SEQ * G3_KV_DIM;
        if (mode == MODE_OOD_BIGCPU) {
            linear_forward(pool, mode, &ly->w_qkv, st->h, M, st->qkv, &st->qs);
            for (int t = 0; t < M; t++) {
                float *row = st->qkv + (size_t)t * G3_QKV_DIM;
                float *qt = st->q + (size_t)t * G3_Q_DIM;
                memcpy(qt, row, G3_Q_DIM * sizeof(float));
                float *kt = row + G3_Q_DIM;
                float *vt = row + G3_Q_DIM + G3_KV_DIM;
                gemma_rmsnorm(qt, qt, ly->q_norm, G3_Q_HEADS, G3_HEAD_DIM);
                gemma_rmsnorm(kt, kt, ly->k_norm, G3_KV_HEADS, G3_HEAD_DIM);
                apply_rope(qt, G3_Q_HEADS, G3_HEAD_DIM, pos0 + t, theta);
                apply_rope(kt, G3_KV_HEADS, G3_HEAD_DIM, pos0 + t, theta);
                memcpy(lkc + (size_t)(pos0 + t) * G3_KV_DIM, kt, G3_KV_DIM * sizeof(float));
                memcpy(lvc + (size_t)(pos0 + t) * G3_KV_DIM, vt, G3_KV_DIM * sizeof(float));
            }
        } else {
            linear_forward(pool, mode, &ly->w_q, st->h, M, st->q, &st->qs);
            linear_forward(pool, mode, &ly->w_k, st->h, M, st->k, &st->qs);
            linear_forward(pool, mode, &ly->w_v, st->h, M, st->v, &st->qs);
            for (int t = 0; t < M; t++) {
                float *qt = st->q + (size_t)t * G3_Q_DIM;
                float *kt = st->k + (size_t)t * G3_KV_DIM;
                float *vt = st->v + (size_t)t * G3_KV_DIM;
                gemma_rmsnorm(qt, qt, ly->q_norm, G3_Q_HEADS, G3_HEAD_DIM);
                gemma_rmsnorm(kt, kt, ly->k_norm, G3_KV_HEADS, G3_HEAD_DIM);
                apply_rope(qt, G3_Q_HEADS, G3_HEAD_DIM, pos0 + t, theta);
                apply_rope(kt, G3_KV_HEADS, G3_HEAD_DIM, pos0 + t, theta);
                memcpy(lkc + (size_t)(pos0 + t) * G3_KV_DIM, kt, G3_KV_DIM * sizeof(float));
                memcpy(lvc + (size_t)(pos0 + t) * G3_KV_DIM, vt, G3_KV_DIM * sizeof(float));
            }
        }

        attn_ctx_t actx = { st->q, lkc, lvc, st->attn, pos0, is_global, attn_scale };
        size_t n_attn = (size_t)M * G3_Q_HEADS;
        if (pool && M >= 4) {
            ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 2, .expected_skew = 1 };
            ood_cpu_parallel_for(pool, n_attn, &dopts, attn_worker, &actx);
        } else {
            attn_worker(0, 0, n_attn, &actx);
        }

        linear_forward(pool, mode, &ly->w_o, st->attn, M, st->o, &st->qs);
        gemma_rmsnorm(st->o, st->o, ly->post_attn_ln, M, G3_DIM);
        for (int i = 0; i < M * G3_DIM; i++) st->x[i] += st->o[i];

        gemma_rmsnorm(st->h, st->x, ly->pre_ff_ln, M, G3_DIM);
        linear_forward(pool, mode, &ly->w_gate, st->h, M, st->gate, &st->qs);
        linear_forward(pool, mode, &ly->w_up,   st->h, M, st->up,   &st->qs);

        geglu_ctx_t gctx = { st->gate, st->up };
        size_t n_ff = (size_t)M * G3_INTER;
        if (pool && M >= 2) {
            ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 4096, .expected_skew = 0 };
            ood_cpu_parallel_for(pool, n_ff, &dopts, geglu_worker, &gctx);
        } else {
            geglu_worker(0, 0, n_ff, &gctx);
        }

        linear_forward(pool, mode, &ly->w_down, st->gate, M, st->o, &st->qs);
        gemma_rmsnorm(st->o, st->o, ly->post_ff_ln, M, G3_DIM);
        for (int i = 0; i < M * G3_DIM; i++) st->x[i] += st->o[i];
    }

    gemma_rmsnorm(st->h, st->x + (size_t)(M - 1) * G3_DIM, m->final_norm, 1, G3_DIM);
    linear_forward(pool, mode, &m->lm_head, st->h, 1, st->logits, &st->qs);

    int best = 0;
    float best_v = st->logits[0];
    for (int i = 1; i < G3_VOCAB; i++) {
        if (st->logits[i] > best_v) { best_v = st->logits[i]; best = i; }
    }
    return best;
}

/* =========================================================================
 * v0.7.6: Persistent Big-CPU Wave Decode Engine
 *   - 1 single ood_cpu_launch_persistent() for ALL decode steps x 26 layers
 *   - Zero repeated parallel_for wake/join overhead
 *   - Fused QKV (1536), Register-Fused Gate+Up+GeGLU (6912), Parallel lm_head + Argmax
 * ========================================================================= */

static inline void slice_32(int N, uint32_t slot, uint32_t nslots, int *j0, int *j1) {
    int panels = (N + 31) / 32;
    int p0 = (int)((size_t)panels * slot / nslots);
    int p1 = (int)((size_t)panels * (slot + 1) / nslots);
    *j0 = p0 * 32;
    int end = p1 * 32;
    *j1 = (end > N) ? N : end;
}

typedef struct {
    const g3_model_t *m;
    g3_state_t *st;
    const int *tokens;
    int M;
    int pos0;
    ood_wave_t wave;
    int32_t *a_u8_packed;
    _Alignas(64) float row_scales[G3_MAX_SEQ];
    _Alignas(64) uint32_t lm_a_u8[G3_DIM / 4];
    float lm_a_scale;
    _Alignas(64) int   slot_best_tok[G3_MAX_SLOTS];
    _Alignas(64) float slot_best_val[G3_MAX_SLOTS];
    int next_tok;
} bigcpu_prefill_ctx_t;

static void bigcpu_prefill_wave(uint32_t slot, uint32_t nslots, void *vctx) {
    bigcpu_prefill_ctx_t *ctx = (bigcpu_prefill_ctx_t *)vctx;
    const g3_model_t *m = ctx->m;
    g3_state_t *st = ctx->st;
    int M = ctx->M;
    int pos0 = ctx->pos0;
    const float emb_scale = sqrtf((float)G3_DIM);
    const float attn_scale = 1.0f / sqrtf((float)G3_HEAD_DIM);
    uint32_t sense = 0;

    int n_mr = (M + 7) / 8;
    int s0 = (int)((size_t)n_mr * slot / nslots);
    int s1 = (int)((size_t)n_mr * (slot + 1) / nslots);
    int r0 = s0 * 8;
    int r1 = s1 * 8;
    if (r0 > M) r0 = M;
    if (r1 > M) r1 = M;
    int nr_rows = r1 - r0;

    int qkv_j0, qkv_j1, o_j0, o_j1, ff_j0, ff_j1, dn_j0, dn_j1, lm_j0, lm_j1;
    slice_32(G3_QKV_DIM, slot, nslots, &qkv_j0, &qkv_j1);
    slice_32(G3_DIM,     slot, nslots, &o_j0,   &o_j1);
    slice_32(G3_INTER,   slot, nslots, &ff_j0,  &ff_j1);
    slice_32(G3_DIM,     slot, nslots, &dn_j0,  &dn_j1);
    slice_32(G3_VOCAB,   slot, nslots, &lm_j0,  &lm_j1);

    /* Parallel embedding */
    for (int t = r0; t < r1; t++) {
        const uint16_t *erow = m->embed_bf16 + (size_t)ctx->tokens[t] * G3_DIM;
        float *xt = st->x + (size_t)t * G3_DIM;
        for (int i = 0; i < G3_DIM; i++) xt[i] = bf16_to_f32(erow[i]) * emb_scale;
    }

    float scores[G3_MAX_SEQ];

    for (int l = 0; l < G3_LAYERS; l++) {
        const g3_layer_t *ly = &m->layers[l];
        int is_global = (((l + 1) % G3_SW_PAT) == 0);
        double theta = is_global ? 1000000.0 : 10000.0;
        float *lkc = st->k_cache + (size_t)l * G3_MAX_SEQ * G3_KV_DIM;
        float *lvc = st->v_cache + (size_t)l * G3_MAX_SEQ * G3_KV_DIM;

        /* 1. Input RMSNorm + Quantize + Pack A on own strips */
        if (nr_rows > 0) {
            gemma_rmsnorm(st->h + (size_t)r0 * G3_DIM, st->x + (size_t)r0 * G3_DIM, ly->input_ln, nr_rows, G3_DIM);
            ood_quantize_pack_A_u8_strips(st->h, M, G3_DIM, G3_DIM, s0, s1, ctx->a_u8_packed, ctx->row_scales);
        }
        ood_wave_sync(&ctx->wave, &sense);

        /* 2. Fused QKV [M x 1536] */
        ood_gemm_i8_packed_slice_pc(M, G3_DIM, qkv_j0, qkv_j1, ctx->a_u8_packed, ctx->row_scales,
                                     &ly->w_qkv.bp_hi, st->qkv, G3_QKV_DIM);
        ood_wave_sync(&ctx->wave, &sense);

        /* 3. Parallel QK-Norm + RoPE + KV-cache write */
        for (int t = r0; t < r1; t++) {
            float *row = st->qkv + (size_t)t * G3_QKV_DIM;
            float *qt = st->q + (size_t)t * G3_Q_DIM;
            memcpy(qt, row, G3_Q_DIM * sizeof(float));
            float *kt = row + G3_Q_DIM;
            float *vt = row + G3_Q_DIM + G3_KV_DIM;
            gemma_rmsnorm(qt, qt, ly->q_norm, G3_Q_HEADS, G3_HEAD_DIM);
            gemma_rmsnorm(kt, kt, ly->k_norm, G3_KV_HEADS, G3_HEAD_DIM);
            apply_rope(qt, G3_Q_HEADS, G3_HEAD_DIM, pos0 + t, theta);
            apply_rope(kt, G3_KV_HEADS, G3_HEAD_DIM, pos0 + t, theta);
            memcpy(lkc + (size_t)(pos0 + t) * G3_KV_DIM, kt, G3_KV_DIM * sizeof(float));
            memcpy(lvc + (size_t)(pos0 + t) * G3_KV_DIM, vt, G3_KV_DIM * sizeof(float));
        }
        ood_wave_sync(&ctx->wave, &sense);

        /* 4. Parallel Causal GQA Attention */
        size_t n_attn = (size_t)M * G3_Q_HEADS;
        for (size_t idx = slot; idx < n_attn; idx += nslots) {
            int t = (int)(idx / G3_Q_HEADS);
            int h = (int)(idx % G3_Q_HEADS);
            int qpos = pos0 + t;
            int k_start = is_global ? 0 : (qpos + 1 > G3_SW_WIN ? qpos + 1 - G3_SW_WIN : 0);
            int k_end = qpos + 1;
            const float *qh = st->q + (size_t)t * G3_Q_DIM + h * G3_HEAD_DIM;
            float max_s = -1e30f;
            for (int kp = k_start; kp < k_end; kp++) {
                const float *kh = lkc + (size_t)kp * G3_KV_DIM;
                float dot = 0.0f;
                for (int d = 0; d < G3_HEAD_DIM; d++) dot += qh[d] * kh[d];
                float sc = dot * attn_scale;
                scores[kp] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum_e = 0.0f;
            for (int kp = k_start; kp < k_end; kp++) {
                float e = expf(scores[kp] - max_s);
                scores[kp] = e;
                sum_e += e;
            }
            float inv_sum = 1.0f / sum_e;
            float *oh = st->attn + (size_t)t * G3_Q_DIM + h * G3_HEAD_DIM;
            memset(oh, 0, G3_HEAD_DIM * sizeof(float));
            for (int kp = k_start; kp < k_end; kp++) {
                float w = scores[kp] * inv_sum;
                const float *vh = lvc + (size_t)kp * G3_KV_DIM;
                for (int d = 0; d < G3_HEAD_DIM; d++) oh[d] += w * vh[d];
            }
        }
        ood_wave_sync(&ctx->wave, &sense);

        /* 5. Parallel Quantize + Pack st->attn -> O_proj [M x 1152] */
        if (nr_rows > 0) {
            ood_quantize_pack_A_u8_strips(st->attn, M, G3_Q_DIM, G3_Q_DIM, s0, s1, ctx->a_u8_packed, ctx->row_scales);
        }
        ood_wave_sync(&ctx->wave, &sense);

        ood_gemm_i8_packed_slice_pc(M, G3_Q_DIM, o_j0, o_j1, ctx->a_u8_packed, ctx->row_scales,
                                     &ly->w_o.bp_hi, st->o, G3_DIM);
        ood_wave_sync(&ctx->wave, &sense);

        /* 6. Post-Attn Norm + Residual + Pre-FF Norm + Quantize+Pack */
        if (nr_rows > 0) {
            gemma_rmsnorm(st->o + (size_t)r0 * G3_DIM, st->o + (size_t)r0 * G3_DIM, ly->post_attn_ln, nr_rows, G3_DIM);
            float *xr = st->x + (size_t)r0 * G3_DIM;
            const float *orr = st->o + (size_t)r0 * G3_DIM;
            for (int i = 0; i < nr_rows * G3_DIM; i++) xr[i] += orr[i];
            gemma_rmsnorm(st->h + (size_t)r0 * G3_DIM, xr, ly->pre_ff_ln, nr_rows, G3_DIM);
            ood_quantize_pack_A_u8_strips(st->h, M, G3_DIM, G3_DIM, s0, s1, ctx->a_u8_packed, ctx->row_scales);
        }
        ood_wave_sync(&ctx->wave, &sense);

        /* 7. L1-Fused Gate + Up + GeGLU [M x 6912] */
        ood_gemm_i8_geglu_packed_slice_pc(M, G3_DIM, ff_j0, ff_j1, ctx->a_u8_packed, ctx->row_scales,
                                           &ly->w_gate.bp_hi, &ly->w_up.bp_hi, st->gate, G3_INTER);
        ood_wave_sync(&ctx->wave, &sense);

        /* 8. Parallel Quantize+Pack st->gate [M x 6912] -> Down_proj [M x 1152] */
        if (nr_rows > 0) {
            ood_quantize_pack_A_u8_strips(st->gate, M, G3_INTER, G3_INTER, s0, s1, ctx->a_u8_packed, ctx->row_scales);
        }
        ood_wave_sync(&ctx->wave, &sense);

        ood_gemm_i8_packed_slice_pc(M, G3_INTER, dn_j0, dn_j1, ctx->a_u8_packed, ctx->row_scales,
                                     &ly->w_down.bp_hi, st->o, G3_DIM);
        ood_wave_sync(&ctx->wave, &sense);

        if (nr_rows > 0) {
            gemma_rmsnorm(st->o + (size_t)r0 * G3_DIM, st->o + (size_t)r0 * G3_DIM, ly->post_ff_ln, nr_rows, G3_DIM);
            float *xr = st->x + (size_t)r0 * G3_DIM;
            const float *orr = st->o + (size_t)r0 * G3_DIM;
            for (int i = 0; i < nr_rows * G3_DIM; i++) xr[i] += orr[i];
        }
        ood_wave_sync(&ctx->wave, &sense);
    }

    /* Final Norm on last token + Parallel 262K LM Head + Local Argmax */
    if (slot == 0) {
        gemma_rmsnorm(st->h, st->x + (size_t)(M - 1) * G3_DIM, m->final_norm, 1, G3_DIM);
        ood_quantize_vec_u8(st->h, G3_DIM, ctx->lm_a_u8, &ctx->lm_a_scale);
    }
    ood_wave_sync(&ctx->wave, &sense);

    ood_gemv_i8_slice_pc(G3_DIM, lm_j0, lm_j1, ctx->lm_a_u8, ctx->lm_a_scale, &m->lm_head.bp_hi, st->logits);
    int best_t = lm_j0;
    float best_v = (lm_j0 < lm_j1) ? st->logits[lm_j0] : -1e30f;
    for (int j = lm_j0 + 1; j < lm_j1; j++) {
        if (st->logits[j] > best_v) { best_v = st->logits[j]; best_t = j; }
    }
    ctx->slot_best_tok[slot] = best_t;
    ctx->slot_best_val[slot] = best_v;
    ood_wave_sync(&ctx->wave, &sense);

    if (slot == 0) {
        int g_tok = ctx->slot_best_tok[0];
        float g_val = ctx->slot_best_val[0];
        for (uint32_t i = 1; i < nslots; i++) {
            if (ctx->slot_best_val[i] > g_val) { g_val = ctx->slot_best_val[i]; g_tok = ctx->slot_best_tok[i]; }
        }
        ctx->next_tok = g_tok;
    }
}



typedef struct {
    const g3_model_t *m;
    g3_state_t *st;
    ood_wave_t wave;
    int start_pos;
    int max_steps;
    int cur_tok;
    int out_toks[G3_MAX_SEQ];
    int actual_gen;
    /* Shared L1-hot quantized activation vector */
    _Alignas(64) uint32_t a_u8[G3_INTER / 4];
    float a_scale;
    /* Per-slot partial argmax for 262K lm_head */
    _Alignas(64) int   slot_best_tok[G3_MAX_SLOTS];
    _Alignas(64) float slot_best_val[G3_MAX_SLOTS];
} bigcpu_decode_ctx_t;

static void bigcpu_decode_wave(uint32_t slot, uint32_t nslots, void *vctx) {
    bigcpu_decode_ctx_t *ctx = (bigcpu_decode_ctx_t *)vctx;
    const g3_model_t *m = ctx->m;
    g3_state_t *st = ctx->st;
    const float emb_scale = sqrtf((float)G3_DIM);
    const float attn_scale = 1.0f / sqrtf((float)G3_HEAD_DIM);
    uint32_t sense = 0;

    int qkv_j0, qkv_j1, o_j0, o_j1, ff_j0, ff_j1, dn_j0, dn_j1, lm_j0, lm_j1;
    slice_32(G3_QKV_DIM, slot, nslots, &qkv_j0, &qkv_j1);
    slice_32(G3_DIM,     slot, nslots, &o_j0,   &o_j1);
    slice_32(G3_INTER,   slot, nslots, &ff_j0,  &ff_j1);
    slice_32(G3_DIM,     slot, nslots, &dn_j0,  &dn_j1);
    slice_32(G3_VOCAB,   slot, nslots, &lm_j0,  &lm_j1);

    float scores[G3_MAX_SEQ];

    for (int step = 1; step < ctx->max_steps; step++) {
        int tok = ctx->cur_tok;
        if (tok == 106 || tok == 1) break;
        int pos = ctx->start_pos + (step - 1);

        if (slot == 0) {
            const uint16_t *erow = m->embed_bf16 + (size_t)tok * G3_DIM;
            for (int i = 0; i < G3_DIM; i++) st->x[i] = bf16_to_f32(erow[i]) * emb_scale;
        }

        for (int l = 0; l < G3_LAYERS; l++) {
            const g3_layer_t *ly = &m->layers[l];
            int is_global = (((l + 1) % G3_SW_PAT) == 0);
            double theta = is_global ? 1000000.0 : 10000.0;
            float *lkc = st->k_cache + (size_t)l * G3_MAX_SEQ * G3_KV_DIM;
            float *lvc = st->v_cache + (size_t)l * G3_MAX_SEQ * G3_KV_DIM;

            /* 1. Input RMSNorm + quantize once -> Fused QKV [1536] */
            if (slot == 0) {
                gemma_rmsnorm(st->h, st->x, ly->input_ln, 1, G3_DIM);
                ood_quantize_vec_u8(st->h, G3_DIM, ctx->a_u8, &ctx->a_scale);
            }
            ood_wave_sync(&ctx->wave, &sense);

            ood_gemv_i8_slice_pc(G3_DIM, qkv_j0, qkv_j1, ctx->a_u8, ctx->a_scale, &ly->w_qkv.bp_hi, st->qkv);
            ood_wave_sync(&ctx->wave, &sense);

            /* 2. K-Norm + RoPE + KV Cache write (slot 0), then parallel 4-Head Q-Norm + RoPE + Attention */
            if (slot == 0) {
                float *kt = st->qkv + G3_Q_DIM;
                float *vt = st->qkv + G3_Q_DIM + G3_KV_DIM;
                gemma_rmsnorm(kt, kt, ly->k_norm, 1, G3_HEAD_DIM);
                apply_rope(kt, 1, G3_HEAD_DIM, pos, theta);
                memcpy(lkc + (size_t)pos * G3_KV_DIM, kt, G3_KV_DIM * sizeof(float));
                memcpy(lvc + (size_t)pos * G3_KV_DIM, vt, G3_KV_DIM * sizeof(float));
            }
            ood_wave_sync(&ctx->wave, &sense);

            int k_start = is_global ? 0 : (pos + 1 > G3_SW_WIN ? pos + 1 - G3_SW_WIN : 0);
            int k_end = pos + 1;
            for (int h = (int)slot; h < G3_Q_HEADS; h += (int)nslots) {
                float *qh = st->qkv + h * G3_HEAD_DIM;
                gemma_rmsnorm(qh, qh, ly->q_norm, 1, G3_HEAD_DIM);
                apply_rope(qh, 1, G3_HEAD_DIM, pos, theta);
                float max_s = -1e30f;
                for (int kp = k_start; kp < k_end; kp++) {
                    const float *kh = lkc + (size_t)kp * G3_KV_DIM;
                    float dot = 0.0f;
                    for (int d = 0; d < G3_HEAD_DIM; d++) dot += qh[d] * kh[d];
                    float s = dot * attn_scale;
                    scores[kp] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int kp = k_start; kp < k_end; kp++) {
                    float e = expf(scores[kp] - max_s);
                    scores[kp] = e;
                    sum_e += e;
                }
                float inv_sum = 1.0f / sum_e;
                float *oh = st->attn + h * G3_HEAD_DIM;
                memset(oh, 0, G3_HEAD_DIM * sizeof(float));
                for (int kp = k_start; kp < k_end; kp++) {
                    float w = scores[kp] * inv_sum;
                    const float *vh = lvc + (size_t)kp * G3_KV_DIM;
                    for (int d = 0; d < G3_HEAD_DIM; d++) oh[d] += w * vh[d];
                }
            }
            ood_wave_sync(&ctx->wave, &sense);

            /* 3. Quantize attn -> O_proj [1152] */
            if (slot == 0) {
                ood_quantize_vec_u8(st->attn, G3_Q_DIM, ctx->a_u8, &ctx->a_scale);
            }
            ood_wave_sync(&ctx->wave, &sense);

            ood_gemv_i8_slice_pc(G3_Q_DIM, o_j0, o_j1, ctx->a_u8, ctx->a_scale, &ly->w_o.bp_hi, st->o);
            ood_wave_sync(&ctx->wave, &sense);

            /* 4. Post-Attn Norm + Residual + Pre-FF Norm + Quantize -> Fused Gate+Up+GeGLU [6912] */
            if (slot == 0) {
                gemma_rmsnorm(st->o, st->o, ly->post_attn_ln, 1, G3_DIM);
                for (int i = 0; i < G3_DIM; i++) st->x[i] += st->o[i];
                gemma_rmsnorm(st->h, st->x, ly->pre_ff_ln, 1, G3_DIM);
                ood_quantize_vec_u8(st->h, G3_DIM, ctx->a_u8, &ctx->a_scale);
            }
            ood_wave_sync(&ctx->wave, &sense);

            ood_gemv_i8_geglu_slice_pc(G3_DIM, ff_j0, ff_j1, ctx->a_u8, ctx->a_scale,
                                       &ly->w_gate.bp_hi, &ly->w_up.bp_hi, st->gate);
            ood_wave_sync(&ctx->wave, &sense);

            /* 5. Quantize ff [6912] -> Down_proj [1152] */
            if (slot == 0) {
                ood_quantize_vec_u8(st->gate, G3_INTER, ctx->a_u8, &ctx->a_scale);
            }
            ood_wave_sync(&ctx->wave, &sense);

            ood_gemv_i8_slice_pc(G3_INTER, dn_j0, dn_j1, ctx->a_u8, ctx->a_scale, &ly->w_down.bp_hi, st->o);
            ood_wave_sync(&ctx->wave, &sense);

            if (slot == 0) {
                gemma_rmsnorm(st->o, st->o, ly->post_ff_ln, 1, G3_DIM);
                for (int i = 0; i < G3_DIM; i++) st->x[i] += st->o[i];
            }
        }

        /* Final Norm + Parallel 262K LM Head + Local Argmax */
        if (slot == 0) {
            gemma_rmsnorm(st->h, st->x, m->final_norm, 1, G3_DIM);
            ood_quantize_vec_u8(st->h, G3_DIM, ctx->a_u8, &ctx->a_scale);
        }
        ood_wave_sync(&ctx->wave, &sense);

        ood_gemv_i8_slice_pc(G3_DIM, lm_j0, lm_j1, ctx->a_u8, ctx->a_scale, &m->lm_head.bp_hi, st->logits);
        int best_t = lm_j0;
        float best_v = (lm_j0 < lm_j1) ? st->logits[lm_j0] : -1e30f;
        for (int j = lm_j0 + 1; j < lm_j1; j++) {
            if (st->logits[j] > best_v) { best_v = st->logits[j]; best_t = j; }
        }
        ctx->slot_best_tok[slot] = best_t;
        ctx->slot_best_val[slot] = best_v;
        ood_wave_sync(&ctx->wave, &sense);

        if (slot == 0) {
            int g_tok = ctx->slot_best_tok[0];
            float g_val = ctx->slot_best_val[0];
            for (uint32_t s = 1; s < nslots; s++) {
                if (ctx->slot_best_val[s] > g_val) {
                    g_val = ctx->slot_best_val[s];
                    g_tok = ctx->slot_best_tok[s];
                }
            }
            ctx->cur_tok = g_tok;
            ctx->out_toks[ctx->actual_gen++] = g_tok;
        }
        ood_wave_sync(&ctx->wave, &sense);
    }
}

static const char *mode_name(run_mode_t m) {
    switch (m) {
        case MODE_OMP_F32:    return "omp_f32";
        case MODE_OOD_F32:    return "ood_f32";
        case MODE_OOD_DUAL_I8:return "ood_dual_i8";
        case MODE_OOD_I8:     return "ood_i8";
        case MODE_OOD_I8_PC:  return "ood_i8_pc";
        case MODE_OOD_BIGCPU: return "ood_bigcpu";
        default:              return "unknown";
    }
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <model.safetensors> <mode> <gen_steps> <tok0> [tok1 ...]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    run_mode_t mode = MODE_OOD_F32;
    if (strcmp(argv[2], "omp_f32") == 0) mode = MODE_OMP_F32;
    else if (strcmp(argv[2], "ood_f32") == 0) mode = MODE_OOD_F32;
    else if (strcmp(argv[2], "ood_dual_i8") == 0) mode = MODE_OOD_DUAL_I8;
    else if (strcmp(argv[2], "ood_i8") == 0) mode = MODE_OOD_I8;
    else if (strcmp(argv[2], "ood_i8_pc") == 0) mode = MODE_OOD_I8_PC;
    else if (strcmp(argv[2], "ood_bigcpu") == 0) mode = MODE_OOD_BIGCPU;
    else { fprintf(stderr, "Unknown mode: %s\n", argv[2]); return 1; }

    int gen_steps = atoi(argv[3]);
    int prompt_len = argc - 4;
    if (prompt_len <= 0 || prompt_len + gen_steps > G3_MAX_SEQ) return 1;
    int prompt[G3_MAX_SEQ];
    for (int i = 0; i < prompt_len; i++) prompt[i] = atoi(argv[4 + i]);

    int pt = 0, dt = 0;
    const char *ep = getenv("OOD_PREFILL_THREADS");
    const char *ed = getenv("OOD_DECODE_THREADS");
    if (ep) pt = atoi(ep);
    if (ed) dt = atoi(ed);

    sf_file_t sf;
    if (sf_open(path, &sf) != 0) return 1;

    double t0 = now_ms();
    g3_model_t model;
    g3_model_load(&model, &sf, mode);
    double load_ms = now_ms() - t0;

    ood_cpu_pool_t *pool_prefill = NULL;
    ood_cpu_pool_t *pool_decode = NULL;
    if (mode != MODE_OMP_F32) {
        ood_cpu_config_t cfg_p = { .num_threads = (uint32_t)(pt > 0 ? pt : 0), .deque_capacity = 4096 };
        pool_prefill = ood_cpu_create(&cfg_p);
        if (dt > 0 && dt != (int)ood_cpu_num_threads(pool_prefill)) {
            ood_cpu_config_t cfg_d = { .num_threads = (uint32_t)dt, .deque_capacity = 4096 };
            pool_decode = ood_cpu_create(&cfg_d);
        } else {
            pool_decode = pool_prefill;
        }
    }

    g3_state_t st;
    g3_state_init(&st);

    int dummy = prompt[0];
    (void)g3_forward_chunk(pool_decode, mode, &model, &st, &dummy, 1, 0);

    double tp0 = now_ms();
    int next_tok;
    if (mode == MODE_OOD_BIGCPU) {
        bigcpu_prefill_ctx_t pctx;
        memset(&pctx, 0, sizeof(pctx));
        pctx.m = &model;
        pctx.st = &st;
        pctx.tokens = prompt;
        pctx.M = prompt_len;
        pctx.pos0 = 0;
        int n_mr = (prompt_len + 7) / 8;
        size_t abytes = (size_t)n_mr * (G3_INTER / 4) * 8 * sizeof(int32_t);
        pctx.a_u8_packed = (int32_t *)aligned_alloc(64, (abytes + 63) & ~63ULL);
        ood_wave_init(&pctx.wave, ood_cpu_num_threads(pool_prefill));
        ood_cpu_launch_persistent(pool_prefill, bigcpu_prefill_wave, &pctx);
        next_tok = pctx.next_tok;
        free(pctx.a_u8_packed);
    } else {
        next_tok = g3_forward_chunk(pool_prefill, mode, &model, &st, prompt, prompt_len, 0);
    }
    double prefill_ms = now_ms() - tp0;
    float first_max_logit = st.logits[next_tok];

    int out_toks[G3_MAX_SEQ];
    out_toks[0] = next_tok;
    int actual_gen = 1;
    double td0 = now_ms();
    if (mode == MODE_OOD_BIGCPU && gen_steps > 1) {
        bigcpu_decode_ctx_t bctx;
        memset(&bctx, 0, sizeof(bctx));
        bctx.m = &model;
        bctx.st = &st;
        bctx.start_pos = prompt_len;
        bctx.max_steps = gen_steps;
        bctx.cur_tok = next_tok;
        bctx.out_toks[0] = next_tok;
        bctx.actual_gen = 1;
        ood_wave_init(&bctx.wave, ood_cpu_num_threads(pool_decode));
        ood_cpu_launch_persistent(pool_decode, bigcpu_decode_wave, &bctx);
        actual_gen = bctx.actual_gen;
        memcpy(out_toks, bctx.out_toks, (size_t)actual_gen * sizeof(int));
    } else {
        int pos = prompt_len;
        for (int s = 1; s < gen_steps; s++) {
            if (next_tok == 106 || next_tok == 1) break;
            next_tok = g3_forward_chunk(pool_decode, mode, &model, &st, &next_tok, 1, pos++);
            out_toks[actual_gen++] = next_tok;
        }
    }
    double decode_ms = now_ms() - td0;
    int decode_steps = actual_gen > 1 ? actual_gen - 1 : 1;

    printf("MODE=%s PT=%u DT=%u LOAD_MS=%.1f PREFILL_TOKS=%d PREFILL_MS=%.2f PREFILL_TPS=%.2f DECODE_STEPS=%d DECODE_MS=%.2f DECODE_TPS=%.2f FIRST_TOK=%d FIRST_LOGIT=%.4f\n",
           mode_name(mode),
           pool_prefill ? ood_cpu_num_threads(pool_prefill) : 0u,
           pool_decode ? ood_cpu_num_threads(pool_decode) : 0u,
           load_ms,
           prompt_len, prefill_ms, (double)prompt_len / (prefill_ms / 1000.0),
           decode_steps, decode_ms, (double)decode_steps / (decode_ms / 1000.0),
           out_toks[0], first_max_logit);
    printf("TOKENS:");
    for (int i = 0; i < actual_gen; i++) printf(" %d", out_toks[i]);
    printf("\n");

    g3_state_free(&st);
    if (pool_decode && pool_decode != pool_prefill) ood_cpu_destroy(pool_decode);
    if (pool_prefill) ood_cpu_destroy(pool_prefill);
    g3_model_free(&model);
    sf_close(&sf);
    return 0;
}
