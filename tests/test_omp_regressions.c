/*
 * OpenMP & Loader Regression Test (run via ./libood_engine.so ./test_omp_regressions):
 *   1. Deep stack (>300 KB) omp_get_thread_num() — verifies TLS wid replaces 256 KB heuristic
 *   2. 3 consecutive #pragma omp for nowait loops + 2 consecutive #pragma omp single nowait
 *   3. Nested distinct named critical sections (#pragma omp critical(outer) -> critical(inner))
 *   4. realpath("/proc/self/exe", NULL) returns virtualized target binary path
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>

static int __attribute__((noinline)) deep_stack_get_tid(void) {
    volatile uint8_t big_frame[320 * 1024];
    big_frame[0] = 1;
    big_frame[sizeof(big_frame) - 1] = 2;
    return omp_get_thread_num() + (int)(big_frame[0] - 1);
}

int main(void) {
    /* 1. Deep-stack omp_get_thread_num() */
    int max_t = omp_get_max_threads();
    int seen[128] = {0};
    int actual_nt = 0;
    #pragma omp parallel
    {
        int tid = deep_stack_get_tid();
        int nt  = omp_get_num_threads();
        #pragma omp critical(tid_check)
        {
            actual_nt = nt;
            if (tid >= 0 && tid < 128) seen[tid]++;
        }
    }
    for (int i = 0; i < actual_nt; i++) {
        if (seen[i] != 1) {
            fprintf(stderr, "FAIL [Deep-Stack TID]: thread %d seen=%d (expected 1, nt=%d)\n",
                    i, seen[i], actual_nt);
            return 1;
        }
    }
    printf("[OMP Test 1: Deep-Stack 320KB TID] nt=%d (max=%d) PASS\n", actual_nt, max_t);

    /* 2. Consecutive nowait loops & consecutive single nowait blocks */
    const int N = 4096;
    int *a = (int *)calloc((size_t)N, sizeof(int));
    int *b = (int *)calloc((size_t)N, sizeof(int));
    int *c = (int *)calloc((size_t)N, sizeof(int));
    _Atomic int single1 = 0, single2 = 0;

    #pragma omp parallel
    {
        #pragma omp for schedule(dynamic, 16) nowait
        for (int i = 0; i < N; i++) a[i] = i + 1;

        #pragma omp for schedule(dynamic, 16) nowait
        for (int i = 0; i < N; i++) b[i] = i * 2 + 3;

        #pragma omp for schedule(dynamic, 16) nowait
        for (int i = 0; i < N; i++) c[i] = i * 3 + 5;

        #pragma omp single nowait
        { atomic_fetch_add(&single1, 1); }

        #pragma omp single nowait
        { atomic_fetch_add(&single2, 1); }
    }

    for (int i = 0; i < N; i++) {
        if (a[i] != i + 1 || b[i] != i * 2 + 3 || c[i] != i * 3 + 5) {
            fprintf(stderr, "FAIL [Consecutive nowait]: mismatch at i=%d (%d,%d,%d)\n",
                    i, a[i], b[i], c[i]);
            return 1;
        }
    }
    if (atomic_load(&single1) != 1 || atomic_load(&single2) != 1) {
        fprintf(stderr, "FAIL [Consecutive single nowait]: s1=%d s2=%d\n",
                atomic_load(&single1), atomic_load(&single2));
        return 1;
    }
    free(a); free(b); free(c);
    printf("[OMP Test 2: 3x nowait + 2x single] PASS [BIT-EXACT]\n");

    /* 3. Nested distinct named critical sections (must NOT deadlock) */
    int nested_sum = 0;
    #pragma omp parallel
    {
        for (int iter = 0; iter < 50; iter++) {
            #pragma omp critical(outer_lock)
            {
                #pragma omp critical(inner_lock)
                {
                    nested_sum += 1;
                }
            }
        }
    }
    if (nested_sum != actual_nt * 50) {
        fprintf(stderr, "FAIL [Nested Named Critical]: got=%d expected=%d\n",
                nested_sum, actual_nt * 50);
        return 1;
    }
    printf("[OMP Test 3: Nested Named Critical] sum=%d PASS\n", nested_sum);

    /* 4. realpath("/proc/self/exe", NULL) */
    char *rp = realpath("/proc/self/exe", NULL);
    if (!rp || strstr(rp, "test_omp_regressions") == NULL) {
        fprintf(stderr, "FAIL [realpath(NULL)]: got=%s\n", rp ? rp : "(null)");
        free(rp);
        return 1;
    }
    printf("[OMP Test 4: realpath(/proc/self/exe, NULL)] %s PASS\n", rp);
    free(rp);

    printf("ALL OMP & LOADER REGRESSION TESTS PASSED!\n");
    return 0;
}
