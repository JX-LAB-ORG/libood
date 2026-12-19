#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* Standard CBLAS prototype (linked against unmodified system libblas.so.3) */
extern void cblas_sgemm(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc
);

#define CblasRowMajor 101
#define CblasNoTrans  111
#define CblasTrans    112

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void fill_rand(float *p, size_t n, uint32_t seed) {
    uint32_t x = seed;
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        p[i] = ((float)(x & 0xFFFFu) / 65536.0f) - 0.5f;
    }
}

static float verify_sample(int M, int N, int K, int transB,
                           const float *A, const float *B, const float *C) {
    float max_err = 0.0f;
    int check_m = M < 16 ? M : 16;
    int check_n = N < 32 ? N : 32;
    for (int i = 0; i < check_m; i++) {
        for (int j = 0; j < check_n; j++) {
            double ref = 0.0;
            for (int k = 0; k < K; k++) {
                float b = transB ? B[(size_t)j * K + k] : B[(size_t)k * N + j];
                ref += (double)A[(size_t)i * K + k] * (double)b;
            }
            float err = fabsf(C[(size_t)i * N + j] - (float)ref);
            if (err > max_err) max_err = err;
        }
    }
    return max_err;
}

static void bench_one(const char *label, int M, int N, int K, int transB, int iters) {
    float *A = aligned_alloc(64, ((size_t)M * K * sizeof(float) + 63) & ~63ULL);
    float *B = aligned_alloc(64, ((size_t)K * N * sizeof(float) + 63) & ~63ULL);
    float *C = aligned_alloc(64, ((size_t)M * N * sizeof(float) + 63) & ~63ULL);
    fill_rand(A, (size_t)M * K, 12345u);
    fill_rand(B, (size_t)K * N, 67890u);
    memset(C, 0, (size_t)M * N * sizeof(float));

    int ldb = transB ? K : N;
    int tb = transB ? CblasTrans : CblasNoTrans;

    /* Warmup */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, tb, M, N, K, 1.0f, A, K, B, ldb, 0.0f, C, N);
    float err = verify_sample(M, N, K, transB, A, B, C);

    double t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, tb, M, N, K, 1.0f, A, K, B, ldb, 0.0f, C, N);
    }
    double dt = (now_ms() - t0) / iters;
    double gflops = (2.0 * (double)M * (double)N * (double)K) / (dt * 1e6);

    printf("  %-28s | %7.2f ms | %6.1f GFLOPS | max_err=%.2e\n", label, dt, gflops, err);
    free(A); free(B); free(C);
}

int main(void) {
    bench_one("Square 1024x1024x1024 (NN)",   1024, 1024, 1024, 0, 5);
    bench_one("LLM Decode 4x4096x4096 (NN)",     4, 4096, 4096, 0, 10);
    bench_one("Linear 128x2048x2048 (NT)",     128, 2048, 2048, 1, 5);
    return 0;
}
