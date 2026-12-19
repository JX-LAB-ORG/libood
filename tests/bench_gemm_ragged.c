#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include "ood.h"
#include "ood_gemm.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

int main(void) {
    const int B = 64;
    ood_gemm_desc_t descs[64];
    float *As[64], *Bs[64], *Cs[64], *Cref[64];
    double total_flops = 0.0;

    /* 80% tiny (16x64x64), 20% heavy (256x512x512) clustered at end (worst-case skew) */
    for (int i = 0; i < B; i++) {
        int heavy = (i >= 51); /* 13 heavy matrices clustered at tail */
        int M = heavy ? 256 : 16;
        int N = heavy ? 512 : 64;
        int K = heavy ? 512 : 64;
        As[i] = aligned_alloc(64, ((size_t)M * K * 4 + 63) & ~63ULL);
        Bs[i] = aligned_alloc(64, ((size_t)K * N * 4 + 63) & ~63ULL);
        Cs[i] = aligned_alloc(64, ((size_t)M * N * 4 + 63) & ~63ULL);
        Cref[i] = aligned_alloc(64, ((size_t)M * N * 4 + 63) & ~63ULL);
        for (int k = 0; k < M * K; k++) As[i][k] = 0.01f * ((k + i) & 31);
        for (int k = 0; k < K * N; k++) Bs[i][k] = 0.01f * ((k * 3 + i) & 31);
        memset(Cs[i], 0, (size_t)M * N * 4);
        memset(Cref[i], 0, (size_t)M * N * 4);
        descs[i] = (ood_gemm_desc_t){
            .transA = OOD_GEMM_NO_TRANS, .transB = OOD_GEMM_NO_TRANS,
            .M = M, .N = N, .K = K, .alpha = 1.0f, .beta = 0.0f,
            .A = As[i], .lda = K, .B = Bs[i], .ldb = N, .C = Cs[i], .ldc = N
        };
        total_flops += 2.0 * (double)M * N * K;
    }

    /* 1. Static 2-core OpenMP split (same AVX-512 micro-kernel, static schedule) */
    double t0 = now_ms();
    for (int r = 0; r < 5; r++) {
        #pragma omp parallel for schedule(static) num_threads(2)
        for (int i = 0; i < B; i++) {
            ood_gemm_f32(NULL, descs[i].transA, descs[i].transB,
                         descs[i].M, descs[i].N, descs[i].K,
                         1.0f, As[i], descs[i].lda, Bs[i], descs[i].ldb,
                         0.0f, Cref[i], descs[i].ldc);
        }
    }
    double t_static = (now_ms() - t0) / 5.0;

    /* 2. libood Chase-Lev Dynamic Steal Batch GEMM */
    ood_cpu_config_t cfg = { .num_threads = 0, .deque_capacity = 1024, .spin_iters = 4000 };
    ood_cpu_pool_t *pool = ood_cpu_create(&cfg);
    ood_gemm_batch_f32(pool, descs, (size_t)B); /* warmup */
    t0 = now_ms();
    for (int r = 0; r < 5; r++) {
        ood_gemm_batch_f32(pool, descs, (size_t)B);
    }
    double t_ood = (now_ms() - t0) / 5.0;

    /* Verify exact match */
    int exact = 1;
    for (int i = 0; i < B; i++) {
        if (memcmp(Cs[i], Cref[i], (size_t)descs[i].M * descs[i].N * 4) != 0) exact = 0;
    }
    printf("Ragged 64-Batch (80%% tiny / 20%% heavy tail, 2 cores):\n");
    printf("  Static Split (AVX-512):    %6.2f ms | %6.1f GFLOPS\n", t_static, total_flops / (t_static * 1e6));
    printf("  libood Chase-Lev Steal:    %6.2f ms | %6.1f GFLOPS | Speedup=%.2fx | BIT-EXACT=%d\n",
           t_ood, total_flops / (t_ood * 1e6), t_static / t_ood, exact);

    ood_cpu_destroy(pool);
    for (int i = 0; i < B; i++) { free(As[i]); free(Bs[i]); free(Cs[i]); free(Cref[i]); }
    return 0;
}
