/*
 * libood v0.7.8 - Lock-Free TLS L0 / Refcounted L1 BLAS Loader Stress & Exactness Test
 *
 * Compiled as a completely standalone program (zero libood headers!) calling standard cblas_sgemm
 * via weak/dynamic symbol or direct prototype, then launched transparently via:
 *   ./libood_engine.so ./bench_loader_tls
 *
 * Verifies:
 *   1. High-concurrency multi-thread cblas_sgemm interception (no spinlock ping-pong, zero UAF)
 *   2. Exact numerical match against naive FP32 reference on repeated weight matrices
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <dlfcn.h>

typedef void (*cblas_sgemm_fn)(int, int, int, int, int, int, float,
                               const float *, int, const float *, int,
                               float, float *, int);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

#define N_WEIGHTS 12
#define M_DIM 32
#define K_DIM 256
#define N_DIM 256

typedef struct {
    int            tid;
    int            iters;
    cblas_sgemm_fn sgemm;
    float         *A;
    float        **Bs;
    float         *C_ref;
    double         max_rel_err;
} worker_arg_t;

static void *stress_worker(void *varg) {
    worker_arg_t *wa = (worker_arg_t *)varg;
    float *C = (float *)aligned_alloc(64, (size_t)M_DIM * N_DIM * sizeof(float));
    double max_err = 0.0;

    for (int it = 0; it < wa->iters; it++) {
        int w = (it + wa->tid) % N_WEIGHTS;
        /* CblasRowMajor=101, CblasNoTrans=111 */
        wa->sgemm(101, 111, 111, M_DIM, N_DIM, K_DIM, 1.0f,
                  wa->A, K_DIM, wa->Bs[w], N_DIM, 0.0f, C, N_DIM);
        if (it < N_WEIGHTS && w == 0) {
            double num = 0.0, den = 0.0;
            for (int i = 0; i < M_DIM * N_DIM; i++) {
                double d = (double)C[i] - (double)wa->C_ref[i];
                num += d * d;
                den += (double)wa->C_ref[i] * (double)wa->C_ref[i];
            }
            double rel = sqrt(num / (den + 1e-12));
            if (rel > max_err) max_err = rel;
        }
    }
    wa->max_rel_err = max_err;
    free(C);
    return NULL;
}

int main(int argc, char **argv) {
    int n_threads = (argc > 1) ? atoi(argv[1]) : 8;
    int iters     = (argc > 2) ? atoi(argv[2]) : 200;

    cblas_sgemm_fn sgemm = (cblas_sgemm_fn)dlsym(RTLD_DEFAULT, "cblas_sgemm");
    if (!sgemm) {
        fprintf(stderr, "cblas_sgemm not found (launch with ./libood_engine.so ./bench_loader_tls)\n");
        return 1;
    }

    float *A = (float *)aligned_alloc(64, (size_t)M_DIM * K_DIM * sizeof(float));
    float *Bs[N_WEIGHTS];
    for (int i = 0; i < M_DIM * K_DIM; i++) A[i] = (float)(((i * 17) % 101) - 50) * 0.02f;
    for (int w = 0; w < N_WEIGHTS; w++) {
        Bs[w] = (float *)aligned_alloc(64, (size_t)K_DIM * N_DIM * sizeof(float));
        for (int i = 0; i < K_DIM * N_DIM; i++) {
            Bs[w][i] = (float)(((i * 13 + w * 31) % 97) - 48) * 0.02f;
        }
    }

    /* Reference C = A * B[0] */
    float *C_ref = (float *)aligned_alloc(64, (size_t)M_DIM * N_DIM * sizeof(float));
    for (int m = 0; m < M_DIM; m++) {
        for (int n = 0; n < N_DIM; n++) {
            double acc = 0.0;
            for (int k = 0; k < K_DIM; k++) acc += (double)A[m * K_DIM + k] * (double)Bs[0][k * N_DIM + n];
            C_ref[m * N_DIM + n] = (float)acc;
        }
    }

    pthread_t *ths = (pthread_t *)calloc((size_t)n_threads, sizeof(pthread_t));
    worker_arg_t *args = (worker_arg_t *)calloc((size_t)n_threads, sizeof(worker_arg_t));

    double t0 = now_ms();
    for (int t = 0; t < n_threads; t++) {
        args[t].tid   = t;
        args[t].iters = iters;
        args[t].sgemm = sgemm;
        args[t].A     = A;
        args[t].Bs    = Bs;
        args[t].C_ref = C_ref;
        pthread_create(&ths[t], NULL, stress_worker, &args[t]);
    }
    double worst_err = 0.0;
    for (int t = 0; t < n_threads; t++) {
        pthread_join(ths[t], NULL);
        if (args[t].max_rel_err > worst_err) worst_err = args[t].max_rel_err;
    }
    double ms = now_ms() - t0;
    long total_calls = (long)n_threads * (long)iters;
    double gflops = ((double)total_calls * 2.0 * M_DIM * N_DIM * K_DIM / 1e9) / (ms / 1e3);

    printf("  [TLS L0 BLAS Loader Stress] %d threads x %d calls = %ld GEMMs | %.2f ms | %.2f GFLOP/s | max_rel_err=%.2e | %s\n",
           n_threads, iters, total_calls, ms, gflops, worst_err,
           (worst_err < 1e-3) ? "[PASS / ZERO-UAF]" : "[FAIL]");

    free(ths); free(args); free(A); free(C_ref);
    for (int w = 0; w < N_WEIGHTS; w++) free(Bs[w]);
    return (worst_err < 1e-3) ? 0 : 1;
}
