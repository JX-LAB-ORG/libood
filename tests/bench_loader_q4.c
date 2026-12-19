/*
 * Model-agnostic unmodified FP32 cblas_sgemm benchmark for ./libood_engine.so
 * Compares --gemm=fp32 vs --gemm=i8 vs --gemm=q4 (including TransB weights!)
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*cblas_sgemm_fn)(int, int, int, int, int, int,
                               float, const float *, int,
                               const float *, int,
                               float, float *, int);
static cblas_sgemm_fn g_sgemm = NULL;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void run_shape(const char *name, int trans_b, int M, int N, int K, int iters) {
    float *A = (float *)aligned_alloc(64, (size_t)M * (size_t)K * sizeof(float));
    float *B = (float *)aligned_alloc(64, (size_t)K * (size_t)N * sizeof(float));
    float *C = (float *)aligned_alloc(64, (size_t)M * (size_t)N * sizeof(float));
    for (size_t i = 0; i < (size_t)M * (size_t)K; i++) A[i] = ((float)((int)(i % 31) - 15)) * 0.05f;
    for (size_t i = 0; i < (size_t)K * (size_t)N; i++) B[i] = ((float)((int)((i * 7) % 29) - 14)) * 0.04f;
    memset(C, 0, (size_t)M * (size_t)N * sizeof(float));

    int tb  = trans_b ? 112 : 111;
    int ldb = trans_b ? K : N;

    /* Warmup (populates TLS L0 / L1 bcache transparently on first call) */
    g_sgemm(101, 111, tb, M, N, K, 1.0f, A, K, B, ldb, 0.0f, C, N);

    double t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        g_sgemm(101, 111, tb, M, N, K, 1.0f, A, K, B, ldb, 0.0f, C, N);
    }
    double ms = (now_ms() - t0) / (double)iters;
    double gflops = (2.0 * (double)M * (double)N * (double)K) / (ms * 1e6);
    printf("  %-26s | M=%d N=%4d K=%4d %s | %6.3f ms | %6.2f GFLOP/s | C[0]=%.4f\n",
           name, M, N, K, trans_b ? "T " : "NT", ms, gflops, C[0]);

    free(A); free(B); free(C);
}

int main(void) {
    g_sgemm = (cblas_sgemm_fn)dlsym(RTLD_DEFAULT, "cblas_sgemm");
    if (!g_sgemm) { fprintf(stderr, "cblas_sgemm not found\n"); return 1; }
    run_shape("GEMV 1x6912x1152",   0, 1, 6912, 1152, 80);
    run_shape("GEMV 1x4096x4096",   0, 1, 4096, 4096, 40);
    run_shape("GEMV 1x4096x4096 T", 1, 1, 4096, 4096, 40);
    run_shape("Batch 4x2048x2048",  0, 4, 2048, 2048, 40);
    return 0;
}
