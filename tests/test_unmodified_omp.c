/*
 * Unmodified Standard OpenMP Binary (ZERO libood headers, ZERO libood code!)
 * Compiled purely with: gcc -O3 -fopenmp tests/test_unmodified_omp.c -o test_unmodified_omp -lm
 */
#define _POSIX_C_SOURCE 200809L
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint32_t hash_u32(uint32_t x) {
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    return (x >> 16) ^ x;
}

int main(void) {
    const long N = 2000000;
    double *out = (double *)malloc(sizeof(double) * (size_t)N);

    /* Warmup */
    double warm = 0.0;
    #pragma omp parallel for schedule(dynamic, 64) reduction(+:warm)
    for (long i = 0; i < 10000; i++) warm += (double)i * 1e-6;

    /* Test A: Fine-grained skewed dynamic(8) loop (stock libgomp suffers global atomic contention) */
    double t0 = now_ms();
    #pragma omp parallel for schedule(dynamic, 8)
    for (long i = 0; i < N; i++) {
        uint32_t h = hash_u32((uint32_t)i);
        int reps = (i < N / 8) ? 24 : 2; /* Heavy front-loaded skew */
        double v = (double)(h & 1023u) * 0.001 + 0.5;
        for (int r = 0; r < reps; r++) v = v * 0.997 + 0.0013 * (double)(r + 1);
        out[i] = v;
    }
    double ms_dyn = now_ms() - t0;

    double checksum_a = 0.0;
    for (long i = 0; i < N; i++) checksum_a += out[i];

    /* Test B: schedule(runtime) heavy-tail loop (stock libgomp defaults to static -> slow core stall!) */
    t0 = now_ms();
    #pragma omp parallel for schedule(runtime)
    for (long i = 0; i < N; i++) {
        uint32_t h = hash_u32((uint32_t)i * 3u + 7u);
        int reps = (i < N / 4) ? 32 : 1; /* Extreme 1st-quarter skew */
        double v = (double)(h & 1023u) * 0.001 + 0.25;
        for (int r = 0; r < reps; r++) v = v * 0.995 + 0.0021 * (double)(r + 1);
        out[i] = v;
    }
    double ms_rt = now_ms() - t0;

    double checksum_b = 0.0;
    for (long i = 0; i < N; i++) checksum_b += out[i];

    printf("Unmodified OpenMP Binary (threads=%d, N=%ld):\n", omp_get_max_threads(), N);
    printf("  [Test A: dynamic(8)  skew] %7.2f ms | checksum=%.6f\n", ms_dyn, checksum_a);
    printf("  [Test B: runtime     skew] %7.2f ms | checksum=%.6f\n", ms_rt, checksum_b);

    free(out);
    return (warm < 0.0) ? 1 : 0;
}
