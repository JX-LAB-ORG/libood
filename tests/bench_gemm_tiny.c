#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "ood.h"
#include "ood_gemm.h"

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static void ref_gemm(int M, int N, int K, const float *A, const float *B, float *C) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += A[i * K + k] * B[k * N + j];
            C[i * N + j] = s;
        }
}

static void test_tiny(int M, int N, int K, int iters) {
    float *A = aligned_alloc(64, ((size_t)M * K * 4 + 63) & ~63ULL);
    float *B = aligned_alloc(64, ((size_t)K * N * 4 + 63) & ~63ULL);
    float *C = aligned_alloc(64, ((size_t)M * N * 4 + 63) & ~63ULL);
    float *R = aligned_alloc(64, ((size_t)M * N * 4 + 63) & ~63ULL);
    for (int i = 0; i < M * K; i++) A[i] = 0.01f * ((i * 7 + 3) & 31) - 0.15f;
    for (int i = 0; i < K * N; i++) B[i] = 0.01f * ((i * 5 + 1) & 31) - 0.15f;

    ref_gemm(M, N, K, A, B, R);
    ood_gemm_f32(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
    double max_err = 0.0;
    for (int i = 0; i < M * N; i++) {
        double e = fabs((double)C[i] - (double)R[i]);
        if (e > max_err) max_err = e;
    }

    double t0 = now_ns();
    for (int it = 0; it < iters; it++)
        ood_gemm_f32(NULL, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
    double dt_ns = (now_ns() - t0) / iters;
    double gflops = (2.0 * (double)M * N * K) / dt_ns;
    printf("  %2dx%2dx%-2d : %7.1f ns | %6.1f GFLOPS | max_err=%.2e\n", M, N, K, dt_ns, gflops, max_err);
    free(A); free(B); free(C); free(R);
}

int main(void) {
    printf("Single-core Tiny GEMM benchmark (L1-hot):\n");
    test_tiny( 4,  4,  4, 2000000);
    test_tiny( 8,  8,  8, 1000000);
    test_tiny(16, 16, 16,  500000);
    test_tiny(16, 64, 64,  100000);
    test_tiny(32, 32, 32,  100000);
    return 0;
}
