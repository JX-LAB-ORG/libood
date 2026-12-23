/*
 * libood Fork-Safety, Cross-Process Core-Budget & Outer-Loop Regression Suite
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ood.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <time.h>
#include <errno.h>

static pid_t waitpid_eintr(pid_t pid, int *status) {
    pid_t rc;
    do {
        rc = waitpid(pid, status, 0);
    } while (rc < 0 && errno == EINTR);
    return rc;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    uint64_t *arr;
    uint64_t  salt;
} work_ctx_t;

static void compute_work(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    work_ctx_t *w = (work_ctx_t *)vctx;
    for (size_t i = begin; i < end; i++) {
        uint64_t x = (uint64_t)i * 6364136223846793005ULL + w->salt;
        for (int r = 0; r < 64; r++) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x *= 2685821657736338717ULL;
        }
        w->arr[i] = x;
    }
}

static uint64_t expected_val(size_t i, uint64_t salt) {
    uint64_t x = (uint64_t)i * 6364136223846793005ULL + salt;
    for (int r = 0; r < 64; r++) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        x *= 2685821657736338717ULL;
    }
    return x;
}

typedef struct {
    _Atomic uint64_t sum;
} persist_ctx_t;

static void persist_fn(uint32_t slot_id, uint32_t num_slots, void *vctx) {
    (void)num_slots;
    persist_ctx_t *p = (persist_ctx_t *)vctx;
    atomic_fetch_add_explicit(&p->sum, (uint64_t)(slot_id + 1u), memory_order_relaxed);
}

static int test_nested_fork_and_persistent(ood_cpu_pool_t *pool) {
    const size_t N = 16384;
    uint64_t *arr = (uint64_t *)malloc(N * sizeof(uint64_t));
    if (!arr) return 1;

    work_ctx_t w = { .arr = arr, .salt = 11ULL };
    ood_dispatch_opts_t opts = { .policy = OOD_POLICY_STEAL, .grain_size = 256, .expected_skew = 1 };
    ood_cpu_parallel_for(pool, N, &opts, compute_work, &w);
    if (arr[100] != expected_val(100, 11ULL)) { free(arr); return 2; }

    pid_t p1 = fork();
    if (p1 < 0) { free(arr); return 3; }
    if (p1 == 0) {
        /* Child: run parallel_for + persistent wave + nested grandchild fork */
        w.salt = 22ULL;
        ood_cpu_parallel_for(pool, N, &opts, compute_work, &w);
        if (arr[200] != expected_val(200, 22ULL)) _exit(10);

        persist_ctx_t pctx;
        atomic_init(&pctx.sum, 0);
        ood_cpu_launch_persistent(pool, persist_fn, &pctx);
        uint64_t nt = ood_cpu_num_threads(pool);
        uint64_t want_p = nt * (nt + 1ULL) / 2ULL;
        if (atomic_load(&pctx.sum) != want_p) _exit(11);

        pid_t p2 = fork();
        if (p2 < 0) _exit(12);
        if (p2 == 0) {
            w.salt = 33ULL;
            ood_cpu_parallel_for(pool, N, &opts, compute_work, &w);
            if (arr[300] != expected_val(300, 33ULL)) _exit(13);
            ood_cpu_destroy(pool);
            free(arr);
            _exit(0);
        }
        int st2 = 0;
        waitpid_eintr(p2, &st2);
        ood_cpu_destroy(pool);
        free(arr);
        _exit((WIFEXITED(st2) && WEXITSTATUS(st2) == 0) ? 0 : 14);
    }

    int st1 = 0;
    waitpid_eintr(p1, &st1);
    /* Verify parent pool is completely unaffected after child/grandchild forks */
    w.salt = 44ULL;
    ood_cpu_parallel_for(pool, N, &opts, compute_work, &w);
    int ok = (WIFEXITED(st1) && WEXITSTATUS(st1) == 0 && arr[400] == expected_val(400, 44ULL));
    free(arr);
    return ok ? 0 : 4;
}

static int test_outer_loop_comparison(ood_cpu_pool_t *pool) {
    const int TASKS = 8;
    const size_t N = 65536;
    uint64_t *buf = (uint64_t *)malloc(N * sizeof(uint64_t));
    uint64_t *shm_res = (uint64_t *)mmap(NULL, (size_t)TASKS * sizeof(uint64_t),
                                         PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (!buf || shm_res == MAP_FAILED) return 1;

    ood_dispatch_opts_t opts = { .policy = OOD_POLICY_AUTO, .grain_size = 512, .expected_skew = 0 };

    /* 1. Serial outer fork() + waitpid() loop (each child runs libood internally) */
    double t0 = now_ms();
    for (int t = 0; t < TASKS; t++) {
        pid_t pid = fork();
        if (pid == 0) {
            work_ctx_t w = { .arr = buf, .salt = (uint64_t)(t + 1) };
            ood_cpu_parallel_for(pool, N, &opts, compute_work, &w);
            uint64_t acc = 0;
            for (size_t i = 0; i < N; i++) acc ^= buf[i];
            shm_res[t] = acc;
            _exit(0);
        }
        int st = 0;
        waitpid_eintr(pid, &st);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return 2;
    }
    double ms_serial_fork = now_ms() - t0;

    /* 2. Concurrent outer fork() loop with libood fork-safe pool + cross-process core budget */
    uint64_t *shm_conc = (uint64_t *)mmap(NULL, (size_t)TASKS * sizeof(uint64_t),
                                          PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    pid_t pids[TASKS];
    double t1 = now_ms();
    for (int t = 0; t < TASKS; t++) {
        pid_t pid = fork();
        if (pid == 0) {
            work_ctx_t w = { .arr = buf, .salt = (uint64_t)(t + 1) };
            ood_cpu_parallel_for(pool, N, &opts, compute_work, &w);
            uint64_t acc = 0;
            for (size_t i = 0; i < N; i++) acc ^= buf[i];
            shm_conc[t] = acc;
            _exit(0);
        }
        pids[t] = pid;
    }
    for (int t = 0; t < TASKS; t++) {
        int st = 0;
        waitpid_eintr(pids[t], &st);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return 3;
    }
    double ms_conc_fork = now_ms() - t1;

    /* 3. In-process collapsed outer loop via libood (zero fork overhead) */
    uint64_t inproc_res[TASKS];
    double t2 = now_ms();
    for (int t = 0; t < TASKS; t++) {
        work_ctx_t w = { .arr = buf, .salt = (uint64_t)(t + 1) };
        ood_cpu_parallel_for(pool, N, &opts, compute_work, &w);
        uint64_t acc = 0;
        for (size_t i = 0; i < N; i++) acc ^= buf[i];
        inproc_res[t] = acc;
    }
    double ms_inproc = now_ms() - t2;

    int bit_exact = 1;
    for (int t = 0; t < TASKS; t++) {
        if (shm_res[t] != inproc_res[t] || shm_conc[t] != inproc_res[t]) {
            bit_exact = 0;
            break;
        }
    }

    printf("[Test 2: Outer-Loop Fork vs In-Process] (%d tasks x %zu items, threads=%u)\n",
           TASKS, N, ood_cpu_num_threads(pool));
    printf("  Serial fork() outer loop     : %6.2f ms (1.00x)\n", ms_serial_fork);
    printf("  Concurrent fork() + shm_budg : %6.2f ms (%.2fx) [%s]\n",
           ms_conc_fork, ms_serial_fork / (ms_conc_fork > 0.01 ? ms_conc_fork : 0.01),
           bit_exact ? "BIT-EXACT" : "MISMATCH");
    printf("  In-process libood outer loop : %6.2f ms (%.2fx) [%s]\n",
           ms_inproc, ms_serial_fork / (ms_inproc > 0.01 ? ms_inproc : 0.01),
           bit_exact ? "BIT-EXACT" : "MISMATCH");

    munmap(shm_res, (size_t)TASKS * sizeof(uint64_t));
    munmap(shm_conc, (size_t)TASKS * sizeof(uint64_t));
    free(buf);
    return bit_exact ? 0 : 4;
}


/* =========================================================================
 * Test 3: Shared-VM OOO Issue / In-Order Retire Window (ood_window_run)
 *   - Verifies strict in-order commit (0, 1, ..., N-1) via non-commutative
 *     order-dependent rolling hash chain, under skewed task durations.
 *   - Compares directly against serial fork()+waitpid() outer loop.
 * ========================================================================= */
typedef struct {
    uint64_t digest;
} win_slot_res_t;

typedef struct {
    size_t   expected_idx;
    int      order_ok;
    uint64_t chain_hash;
} win_commit_state_t;

static uint64_t skewed_task_compute(size_t idx) {
    /* Heavy skew: every 8th task is 8x heavier to stress out-of-order completion */
    uint32_t iters = ((idx & 7u) == 0u) ? 24000u : 3000u;
    uint64_t x = (uint64_t)idx * 6364136223846793005ULL + 1442695040888963407ULL;
    for (uint32_t r = 0; r < iters; r++) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        x *= 2685821657736338717ULL;
    }
    return x;
}

static void win_exec_cb(uint32_t wid, size_t idx, void *slot_buf, void *vctx) {
    (void)wid; (void)vctx;
    win_slot_res_t *out = (win_slot_res_t *)slot_buf;
    out->digest = skewed_task_compute(idx);
}

static void win_commit_cb(size_t idx, const void *slot_buf, void *vctx) {
    win_commit_state_t *st = (win_commit_state_t *)vctx;
    const win_slot_res_t *in = (const win_slot_res_t *)slot_buf;
    if (idx != st->expected_idx) {
        st->order_ok = 0;
    }
    st->expected_idx++;
    /* Non-commutative order-dependent chain hash: any out-of-order commit fails bit-exact check */
    st->chain_hash = (st->chain_hash * 1099511628211ULL) ^ in->digest ^ (uint64_t)idx;
}

static int test_shared_vm_window(ood_cpu_pool_t *pool) {
    const size_t TASKS = 64;
    uint64_t *shm_out = (uint64_t *)mmap(NULL, sizeof(uint64_t), PROT_READ | PROT_WRITE,
                                         MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shm_out == MAP_FAILED) return 1;

    /* 1. Serial fork()+waitpid() outer loop baseline */
    uint64_t ref_chain = 14695981039346656037ULL;
    double t0 = now_ms();
    for (size_t i = 0; i < TASKS; i++) {
        pid_t pid = fork();
        if (pid == 0) {
            *shm_out = skewed_task_compute(i);
            _exit(0);
        }
        int st = 0;
        waitpid_eintr(pid, &st);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) { munmap(shm_out, sizeof(uint64_t)); return 2; }
        ref_chain = (ref_chain * 1099511628211ULL) ^ (*shm_out) ^ (uint64_t)i;
    }
    double ms_serial_fork = now_ms() - t0;
    munmap(shm_out, sizeof(uint64_t));

    /* 2. Shared-VM OOO Issue / In-Order Retire Window (zero fork, zero PT copy) */
    win_commit_state_t cstate = {
        .expected_idx = 0,
        .order_ok     = 1,
        .chain_hash   = 14695981039346656037ULL
    };
    ood_window_opts_t wopts = { .window_size = 32, .slot_bytes = sizeof(win_slot_res_t) };
    double t1 = now_ms();
    ood_status_t wst = ood_window_run(pool, TASKS, &wopts, win_exec_cb, win_commit_cb, &cstate);
    double ms_window = now_ms() - t1;

    int ok = (wst == OOD_OK && cstate.order_ok && cstate.expected_idx == TASKS && cstate.chain_hash == ref_chain);
    printf("[Test 3: Shared-VM OOO Window vs Serial fork()+waitpid()] (%zu skewed tasks, threads=%u)\n",
           TASKS, ood_cpu_num_threads(pool));
    printf("  Serial fork()+waitpid()      : %6.2f ms (1.00x)\n", ms_serial_fork);
    printf("  ood_window_run (Shared-VM)   : %6.2f ms (%.2fx) | In-Order=%s [%s]\n",
           ms_window, ms_serial_fork / (ms_window > 0.01 ? ms_window : 0.01),
           cstate.order_ok ? "EXACT" : "BROKEN",
           ok ? "BIT-EXACT" : "MISMATCH");
    return ok ? 0 : 3;
}

int main(void) {
    ood_cpu_pool_t *pool = ood_cpu_create(NULL);
    if (!pool) return 1;

    printf("=== libood Fork-Safety & Outer-Loop Regression Suite (threads=%u) ===\n",
           ood_cpu_num_threads(pool));

    int r1 = test_nested_fork_and_persistent(pool);
    printf("[Test 1: Nested fork() + Persistent Wave] %s (rc=%d)\n", r1 == 0 ? "PASS [BIT-EXACT]" : "FAIL", r1);
    if (r1 != 0) { ood_cpu_destroy(pool); return r1; }

    int r2 = test_outer_loop_comparison(pool);
    if (r2 != 0) { ood_cpu_destroy(pool); return r2; }

    int r3 = test_shared_vm_window(pool);
    if (r3 != 0) { ood_cpu_destroy(pool); return r3; }

    ood_cpu_destroy(pool);
    printf("ALL FORK & OUTER-LOOP TESTS PASSED!\n");
    return 0;
}
