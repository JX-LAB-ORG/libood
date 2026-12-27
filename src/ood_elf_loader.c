/*
 * libood v0.6 - 100% Zero-Trap User-Space ELF64 Dynamic Linker & C ABI Router
 *
 * ZERO execve | ZERO LD_PRELOAD | ZERO seccomp traps
 *
 * Primary Mode (Single-Linker Direct Relocation — ZERO ld-linux #2, ZERO dual-libc):
 *   1. Maps target ELF64 (PT_LOAD) directly via mmap(), runs pre-PROT_EXEC raw machine-code
 *      inspection, and checks PT_TLS.
 *   2. Acts as the target's dynamic linker inside the single resident libc #1 namespace:
 *      - Expands $ORIGIN in DT_RUNPATH / DT_RPATH and loads DT_NEEDED dependencies.
 *      - Runs libood's own ELF64 relocator (RELATIVE, GLOB_DAT, JUMP_SLOT, 64, COPY, IRELATIVE),
 *        binding C ABI routes directly at relocation time (before applying PT_GNU_RELRO / PROT_EXEC).
 *      - Routes __libc_start_main -> ood_libc_start_main (runs DT_INIT / DT_INIT_ARRAY, main,
 *        DT_FINI_ARRAY / DT_FINI, exit cleanly on single libc #1).
 *      - Takes over the entire dynamic linking family (dlopen, dlmopen, dlsym, dlvsym) plus
 *        readlink/readlinkat/realpath (/proc/self/exe virtualization), pthread_create, prctl,
 *        and OpenMP (GOMP_* / omp_*).
 *
 * Automatic Fallback Mode (Dual-Linker ld-linux #2):
 *   - Automatically engaged if the target main executable itself defines a non-empty static
 *     PT_TLS segment (Initial-Exec TLS), preserving 100% zero-trap GOT rewiring.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ood.h"
#include "ood_gemm.h"
#include "ood_abi.h"
extern ood_cpu_pool_t *ood_engine_shared_pool(void);

#include <elf.h>
#include <link.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdatomic.h>
#include <limits.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/auxv.h>

extern char **environ;
extern struct r_debug _r_debug;

#define PAGE_SIZE_U64 4096ull
#define PAGE_DOWN(x)  ((x) & ~(PAGE_SIZE_U64 - 1ull))
#define PAGE_UP(x)    (((x) + PAGE_SIZE_U64 - 1ull) & ~(PAGE_SIZE_U64 - 1ull))

/* =========================================================================
 * Dual-libc Safe Primitives (safe in BOTH Single-Linker and Fallback modes)
 * ========================================================================= */

#if defined(__x86_64__)
static inline long ood_sys_mprotect(void *addr, size_t len, int prot) {
    long ret;
    __asm__ __volatile__(
        "syscall"
        : "=a"(ret)
        : "0"(SYS_mprotect), "D"(addr), "S"(len), "d"((long)prot)
        : "rcx", "r11", "memory"
    );
    return ret;
}

static inline long ood_sys_write(int fd, const void *buf, size_t len) {
    long ret;
    __asm__ __volatile__(
        "syscall"
        : "=a"(ret)
        : "0"(SYS_write), "D"((long)fd), "S"(buf), "d"(len)
        : "rcx", "r11", "memory"
    );
    return ret;
}

static inline long ood_sys_sched_setaffinity(int pid, size_t cpusetsize, const void *mask) {
    long ret;
    __asm__ __volatile__(
        "syscall"
        : "=a"(ret)
        : "0"(SYS_sched_setaffinity), "D"((long)pid), "S"(cpusetsize), "d"(mask)
        : "rcx", "r11", "memory"
    );
    return ret;
}
#elif defined(__aarch64__)
static inline long ood_sys_mprotect(void *addr, size_t len, int prot) {
    register long x8 __asm__("x8") = SYS_mprotect;
    register long x0 __asm__("x0") = (long)(uintptr_t)addr;
    register long x1 __asm__("x1") = (long)len;
    register long x2 __asm__("x2") = (long)prot;
    __asm__ __volatile__("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}

static inline long ood_sys_write(int fd, const void *buf, size_t len) {
    register long x8 __asm__("x8") = SYS_write;
    register long x0 __asm__("x0") = (long)fd;
    register long x1 __asm__("x1") = (long)(uintptr_t)buf;
    register long x2 __asm__("x2") = (long)len;
    __asm__ __volatile__("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}

static inline long ood_sys_sched_setaffinity(int pid, size_t cpusetsize, const void *mask) {
    register long x8 __asm__("x8") = SYS_sched_setaffinity;
    register long x0 __asm__("x0") = (long)pid;
    register long x1 __asm__("x1") = (long)cpusetsize;
    register long x2 __asm__("x2") = (long)(uintptr_t)mask;
    __asm__ __volatile__("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}
#endif

#if defined(__aarch64__)
#define OOD_ELF_MACHINE   EM_AARCH64
#define OOD_R_NONE        R_AARCH64_NONE
#define OOD_R_RELATIVE    R_AARCH64_RELATIVE
#define OOD_R_IRELATIVE   R_AARCH64_IRELATIVE
#define OOD_R_GLOB_DAT    R_AARCH64_GLOB_DAT
#define OOD_R_JUMP_SLOT   R_AARCH64_JUMP_SLOT
#define OOD_R_ABS64       R_AARCH64_ABS64
#define OOD_R_COPY        R_AARCH64_COPY
#else
#define OOD_ELF_MACHINE   EM_X86_64
#define OOD_R_NONE        R_X86_64_NONE
#define OOD_R_RELATIVE    R_X86_64_RELATIVE
#define OOD_R_IRELATIVE   R_X86_64_IRELATIVE
#define OOD_R_GLOB_DAT    R_X86_64_GLOB_DAT
#define OOD_R_JUMP_SLOT   R_X86_64_JUMP_SLOT
#define OOD_R_ABS64       R_X86_64_64
#define OOD_R_COPY        R_X86_64_COPY
#endif

static inline void ood_cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    sched_yield();
#endif
}

static inline size_t ood_cstr_len(const char *s) {
    size_t n = 0;
    while (s && s[n]) n++;
    return n;
}

static inline bool ood_cstr_eq(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (*a != *b) return false;
        a++; b++;
    }
    return *a == *b;
}

static inline bool ood_cstr_has(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return false;
    size_t nlen = ood_cstr_len(needle);
    for (size_t i = 0; hay[i]; i++) {
        size_t j = 0;
        while (j < nlen && hay[i + j] == needle[j]) j++;
        if (j == nlen) return true;
    }
    return false;
}

static inline void ood_raw_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
}

static size_t ood_fmt_str(char *dst, size_t cap, size_t pos, const char *s) {
    while (s && *s && pos + 1 < cap) dst[pos++] = *s++;
    return pos;
}

static size_t ood_fmt_u64(char *dst, size_t cap, size_t pos, uint64_t v) {
    char tmp[32];
    size_t n = 0;
    if (v == 0) {
        tmp[n++] = '0';
    } else {
        while (v > 0 && n < sizeof(tmp)) {
            tmp[n++] = (char)('0' + (v % 10u));
            v /= 10u;
        }
    }
    while (n > 0 && pos + 1 < cap) dst[pos++] = tmp[--n];
    return pos;
}

/* =========================================================================
 * Resident C ABI Dispatch Handlers (from ood_engine.c)
 * ========================================================================= */

extern void GOMP_parallel(void (*fn)(void *), void *data, unsigned num_threads, unsigned int flags);
extern void GOMP_barrier(void);
extern void GOMP_critical_start(void);
extern void GOMP_critical_end(void);
extern void GOMP_critical_name_start(void **pptr);
extern void GOMP_critical_name_end(void **pptr);
extern bool GOMP_single_start(void);
extern int  omp_get_thread_num(void);
extern int  omp_get_num_threads(void);
extern int  omp_get_max_threads(void);
extern void omp_set_num_threads(int n);
extern int  omp_in_parallel(void);
extern void GOMP_parallel_loop_static(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, long cs, unsigned f);
extern void GOMP_parallel_loop_dynamic(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, long cs, unsigned f);
extern void GOMP_parallel_loop_nonmonotonic_dynamic(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, long cs, unsigned f);
extern void GOMP_parallel_loop_guided(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, long cs, unsigned f);
extern void GOMP_parallel_loop_nonmonotonic_guided(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, long cs, unsigned f);
extern void GOMP_parallel_loop_runtime(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, unsigned f);
extern void GOMP_parallel_loop_maybe_nonmonotonic_runtime(void (*fn)(void *), void *d, unsigned nt, long s, long e, long i, unsigned f);
extern bool GOMP_loop_static_start(long s, long e, long incr, long cs, long *is, long *ie);
extern bool GOMP_loop_static_next(long *is, long *ie);
extern bool GOMP_loop_dynamic_start(long s, long e, long incr, long cs, long *is, long *ie);
extern bool GOMP_loop_dynamic_next(long *is, long *ie);
extern bool GOMP_loop_nonmonotonic_dynamic_start(long s, long e, long incr, long cs, long *is, long *ie);
extern bool GOMP_loop_nonmonotonic_dynamic_next(long *is, long *ie);
extern bool GOMP_loop_guided_start(long s, long e, long incr, long cs, long *is, long *ie);
extern bool GOMP_loop_guided_next(long *is, long *ie);
extern bool GOMP_loop_nonmonotonic_guided_start(long s, long e, long incr, long cs, long *is, long *ie);
extern bool GOMP_loop_nonmonotonic_guided_next(long *is, long *ie);
extern bool GOMP_loop_runtime_start(long s, long e, long incr, long *is, long *ie);
extern bool GOMP_loop_runtime_next(long *is, long *ie);
extern bool GOMP_loop_maybe_nonmonotonic_runtime_start(long s, long e, long incr, long *is, long *ie);
extern bool GOMP_loop_maybe_nonmonotonic_runtime_next(long *is, long *ie);
extern void GOMP_loop_end(void);
extern void GOMP_loop_end_nowait(void);

/* =========================================================================
 * Loader State & Zero-Trap Host-Passthrough C ABI Routers
 * ========================================================================= */

typedef struct {
    uintptr_t load_bias;
    uintptr_t entry;
    uintptr_t phdr_addr;
    uintptr_t dynamic_addr;
    uintptr_t relro_addr;
    size_t    relro_size;
    uintptr_t init_fn;
    uintptr_t fini_fn;
    uintptr_t init_array;
    size_t    init_arraysz;
    uintptr_t fini_array;
    size_t    fini_arraysz;
    uint16_t  phent;
    uint16_t  phnum;
    char      interp_path[256];
    bool      has_interp;
    bool      has_tls;
    size_t    exec_bytes;
    size_t    syscall_sites;
    size_t    lock_prefixes;
    bool      has_voxc_note;
    uint64_t  voxc_proof_flags;
    uint64_t  voxc_comp_hint;
} ood_loaded_elf_t;

static ood_loaded_elf_t  g_active_target;
static int               g_loader_verbose = 0;
static int               g_loader_pin_smt = 0;
static uint32_t          g_fakecpu_n      = 0;
static uint32_t          g_fakegpu_n      = 0;
static int               g_fakegpu_cur    = 0;
static int               g_gemm_mode      = 0; /* 0=fp32, 1=dual_i8, 2=pure_i8, 3=q4_0 */
#define OOD_FAKEGPU_DL_HANDLE ((void *)(uintptr_t)0xFACC0DE1ull)
static int               g_num_logical_cpus = 1;
static char              g_target_realpath[PATH_MAX];
static size_t            g_target_realpath_len = 0;
static char              g_target_dir[PATH_MAX];
static char              g_engine_self_path[PATH_MAX];
static int               g_shell_active = 0;
static struct r_debug   *g_rdebug = NULL;
static _Atomic int       g_rewire_lock = 0;
uintptr_t                g_real_target_entry __attribute__((used)) = 0;

#define OOD_STAT_ADD(var, val) \
    do { if (__builtin_expect(g_loader_verbose, 0)) \
        atomic_fetch_add_explicit(&(var), (uint64_t)(val), memory_order_relaxed); \
    } while (0)

static _Atomic uint64_t  g_stat_dlopen_rewires  = 0;
static _Atomic uint64_t  g_stat_proc_exe_virt   = 0;
static _Atomic uint64_t  g_stat_smt_pins        = 0;
static _Atomic uint64_t  g_stat_vk_dispatches   = 0;
static _Atomic uint64_t  g_stat_vk_workgroups   = 0;
static _Atomic uint64_t  g_stat_vk_submits      = 0;
static _Atomic uint64_t  g_stat_fakecpu_queries = 0;
static _Atomic uint64_t  g_stat_gemm_calls      = 0;
static _Atomic uint64_t  g_stat_gemm_dual_i8    = 0;
static _Atomic uint64_t  g_stat_fakegpu_ops     = 0;
static _Atomic uint64_t  g_stat_vk_waits        = 0;
static _Atomic uint64_t  g_stat_cuda_launches   = 0;
static _Atomic uint64_t  g_stat_cuda_syncs      = 0;
static _Atomic uint64_t  g_stat_cublas_gemms    = 0;
static _Atomic uint64_t  g_stat_cl_enqueues     = 0;

/* Saved host libc / libdl function pointers */
typedef int     (*host_pthread_create_fn)(void *, const void *, void *(*)(void *), void *);
typedef int     (*host_pthread_setname_np_fn)(unsigned long, const char *);
typedef int     (*host_pthread_mutex_lock_fn)(void *);
typedef int     (*host_pthread_mutex_trylock_fn)(void *);
typedef ssize_t (*host_readlink_fn)(const char *, char *, size_t);
typedef ssize_t (*host_readlinkat_fn)(int, const char *, char *, size_t);
typedef ssize_t (*host_readlink_chk_fn)(const char *, char *, size_t, size_t);
typedef ssize_t (*host_readlinkat_chk_fn)(int, const char *, char *, size_t, size_t);
typedef char   *(*host_realpath_fn)(const char *, char *);
typedef void   *(*host_dlopen_fn)(const char *, int);
typedef void   *(*host_dlmopen_fn)(long, const char *, int);
typedef void   *(*host_dlsym_fn)(void *, const char *);
typedef void   *(*host_dlvsym_fn)(void *, const char *, const char *);
typedef int     (*host_prctl_fn)(int, unsigned long, unsigned long, unsigned long, unsigned long);
typedef long    (*host_sysconf_fn)(int);
typedef int     (*host_get_nprocs_fn)(void);
typedef int     (*host_sched_getaffinity_fn)(pid_t, size_t, void *);
typedef int     (*host_pthread_getaffinity_np_fn)(unsigned long, size_t, void *);
typedef int     (*host_pthread_setaffinity_np_fn)(unsigned long, size_t, const void *);
typedef int     (*host_sched_cpucount_fn)(size_t, const void *);

static host_pthread_setname_np_fn    g_host_pthread_setname_np    = NULL;
static host_readlink_fn           g_host_readlink           = NULL;
static host_readlinkat_fn         g_host_readlinkat         = NULL;
static host_readlink_chk_fn       g_host_readlink_chk       = NULL;
static host_readlinkat_chk_fn     g_host_readlinkat_chk     = NULL;
static host_realpath_fn           g_host_realpath           = NULL;
static host_dlopen_fn             g_host_dlopen             = NULL;
static host_dlmopen_fn            g_host_dlmopen            = NULL;
static host_dlsym_fn              g_host_dlsym              = NULL;
static host_dlvsym_fn             g_host_dlvsym             = NULL;
static host_prctl_fn                  g_host_prctl                  = NULL;
static host_sysconf_fn                g_host_sysconf                = NULL;
static host_get_nprocs_fn             g_host_get_nprocs             = NULL;
static host_get_nprocs_fn             g_host_get_nprocs_conf        = NULL;
static host_sched_getaffinity_fn      g_host_sched_getaffinity      = NULL;
static host_pthread_getaffinity_np_fn g_host_pthread_getaffinity_np = NULL;
static host_pthread_setaffinity_np_fn g_host_pthread_setaffinity_np = NULL;
static host_sched_cpucount_fn         g_host_sched_cpucount         = NULL;

/* GPU C ABI host passthrough pointers (Vulkan / CUDA / cuBLAS / OpenCL) */
typedef void  (*host_vkCmdDispatch_fn)(void *, uint32_t, uint32_t, uint32_t);
typedef int   (*host_vkQueueSubmit_fn)(void *, uint32_t, const void *, uint64_t);
typedef int   (*host_vkQueueWaitIdle_fn)(void *);
typedef int   (*host_vkDeviceWaitIdle_fn)(void *);
typedef void *(*host_vkGetDeviceProcAddr_fn)(void *, const char *);
typedef struct { uint32_t x, y, z; } ood_dim3_t;
typedef int   (*host_cudaLaunchKernel_fn)(const void *, ood_dim3_t, ood_dim3_t, void **, size_t, void *);
typedef int   (*host_cuLaunchKernel_fn)(void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void *, void **, void **);
typedef int   (*host_cudaStreamSync_fn)(void *);
typedef int   (*host_cudaDeviceSync_fn)(void);
typedef int   (*host_cublasGemmBatchedEx_fn)(void *, int, int, int, int, int, const void *, const void *const[], int, int, const void *const[], int, int, const void *, void *const[], int, int, int, int, int);
typedef int   (*host_clEnqueueNDRange_fn)(void *, void *, uint32_t, const size_t *, const size_t *, const size_t *, uint32_t, const void *, void *);

static host_vkCmdDispatch_fn        g_host_vkCmdDispatch        = NULL;
static host_vkQueueSubmit_fn        g_host_vkQueueSubmit        = NULL;
static host_vkQueueWaitIdle_fn      g_host_vkQueueWaitIdle      = NULL;
static host_vkDeviceWaitIdle_fn     g_host_vkDeviceWaitIdle     = NULL;
static host_vkGetDeviceProcAddr_fn  g_host_vkGetDeviceProcAddr  = NULL;
static host_cudaLaunchKernel_fn     g_host_cudaLaunchKernel     = NULL;
static host_cuLaunchKernel_fn       g_host_cuLaunchKernel       = NULL;
static host_cudaStreamSync_fn       g_host_cudaStreamSync       = NULL;
static host_cudaDeviceSync_fn       g_host_cudaDeviceSync       = NULL;
typedef int   (*host_cudaGetDeviceCount_fn)(int *);
typedef int   (*host_cudaGetDevice_fn)(int *);
typedef int   (*host_cudaSetDevice_fn)(int);
typedef int   (*host_cudaGetDeviceProperties_fn)(void *, int);
typedef int   (*host_cudaDeviceGetAttribute_fn)(int *, int, int);
typedef int   (*host_cudaMalloc_fn)(void **, size_t);
typedef int   (*host_cudaFree_fn)(void *);
typedef int   (*host_cudaMemcpy_fn)(void *, const void *, size_t, int);
typedef int   (*host_cudaMemcpyAsync_fn)(void *, const void *, size_t, int, void *);
typedef int   (*host_cudaMemset_fn)(void *, int, size_t);
typedef int   (*host_cudaMemsetAsync_fn)(void *, int, size_t, void *);
typedef int   (*host_cudaStreamCreate_fn)(void **);
typedef int   (*host_cudaStreamCreateFlags_fn)(void **, unsigned int);
typedef int   (*host_cudaStreamDestroy_fn)(void *);
typedef int   (*host_cudaGetLastError_fn)(void);
typedef int   (*host_cublasCreate_fn)(void **);
typedef int   (*host_cublasDestroy_fn)(void *);
typedef int   (*host_cublasSetStream_fn)(void *, void *);
typedef int   (*host_cublasSgemm_fn)(void *, int, int, int, int, int, const float *, const float *, int, const float *, int, const float *, float *, int);
typedef int   (*host_cublasSgemmBatched_fn)(void *, int, int, int, int, int, const float *, const float *const[], int, const float *const[], int, const float *, float *const[], int, int);

static host_cublasGemmBatchedEx_fn      g_host_cublasGemmBatchedEx      = NULL;
static host_cudaGetDeviceCount_fn      g_host_cudaGetDeviceCount      = NULL;
static host_cudaGetDevice_fn           g_host_cudaGetDevice           = NULL;
static host_cudaSetDevice_fn           g_host_cudaSetDevice           = NULL;
static host_cudaGetDeviceProperties_fn g_host_cudaGetDeviceProperties = NULL;
static host_cudaDeviceGetAttribute_fn  g_host_cudaDeviceGetAttribute  = NULL;
static host_cudaMalloc_fn              g_host_cudaMalloc              = NULL;
static host_cudaFree_fn                g_host_cudaFree                = NULL;
static host_cudaMemcpy_fn              g_host_cudaMemcpy              = NULL;
static host_cudaMemcpyAsync_fn         g_host_cudaMemcpyAsync         = NULL;
static host_cudaMemset_fn              g_host_cudaMemset              = NULL;
static host_cudaMemsetAsync_fn         g_host_cudaMemsetAsync         = NULL;
static host_cudaStreamCreate_fn        g_host_cudaStreamCreate        = NULL;
static host_cudaStreamCreateFlags_fn   g_host_cudaStreamCreateFlags   = NULL;
static host_cudaStreamDestroy_fn       g_host_cudaStreamDestroy       = NULL;
static host_cudaGetLastError_fn        g_host_cudaGetLastError        = NULL;
static host_cublasCreate_fn            g_host_cublasCreate            = NULL;
static host_cublasDestroy_fn           g_host_cublasDestroy           = NULL;
static host_cublasSetStream_fn         g_host_cublasSetStream         = NULL;
static host_cublasSgemm_fn             g_host_cublasSgemm             = NULL;
static host_cublasSgemmBatched_fn      g_host_cublasSgemmBatched      = NULL;
static host_clEnqueueNDRange_fn     g_host_clEnqueueNDRange     = NULL;

/* Shell process-tree chaining C ABI host pointers */
typedef int (*host_execve_fn)(const char *, char *const[], char *const[]);
typedef int (*host_execv_fn)(const char *, char *const[]);
typedef int (*host_execvp_fn)(const char *, char *const[]);
typedef int (*host_execvpe_fn)(const char *, char *const[], char *const[]);
typedef int (*host_posix_spawn_fn)(pid_t *, const char *, const void *, const void *, char *const[], char *const[]);

static host_execve_fn      g_host_execve      = NULL;
static host_execv_fn       g_host_execv       = NULL;
static host_execvp_fn      g_host_execvp      = NULL;
static host_execvpe_fn     g_host_execvpe     = NULL;
static host_posix_spawn_fn g_host_posix_spawn = NULL;
static host_posix_spawn_fn g_host_posix_spawnp= NULL;

static size_t ood_rewire_all_objects_locked(size_t *out_objs);

static inline bool ood_is_proc_self_exe(const char *path) {
    return ood_cstr_eq(path, "/proc/self/exe") ||
           ood_cstr_eq(path, "/proc/thread-self/exe");
}

static ssize_t ood_passthrough_readlink(const char *path, char *buf, size_t bufsiz) {
    if (ood_is_proc_self_exe(path) && g_target_realpath_len > 0 && buf && bufsiz > 0) {
        OOD_STAT_ADD(g_stat_proc_exe_virt, 1);
        size_t n = (g_target_realpath_len < bufsiz) ? g_target_realpath_len : bufsiz;
        ood_raw_memcpy(buf, g_target_realpath, n);
        return (ssize_t)n;
    }
    return g_host_readlink(path, buf, bufsiz);
}

static ssize_t ood_passthrough_readlinkat(int dirfd, const char *path, char *buf, size_t bufsiz) {
    if (ood_is_proc_self_exe(path) && g_target_realpath_len > 0 && buf && bufsiz > 0) {
        OOD_STAT_ADD(g_stat_proc_exe_virt, 1);
        size_t n = (g_target_realpath_len < bufsiz) ? g_target_realpath_len : bufsiz;
        ood_raw_memcpy(buf, g_target_realpath, n);
        return (ssize_t)n;
    }
    return g_host_readlinkat(dirfd, path, buf, bufsiz);
}

static ssize_t ood_passthrough_readlink_chk(const char *path, char *buf, size_t len, size_t buflen) {
    if (ood_is_proc_self_exe(path) && g_target_realpath_len > 0 && buf && len > 0) {
        OOD_STAT_ADD(g_stat_proc_exe_virt, 1);
        size_t cap = (len < buflen) ? len : buflen;
        size_t n = (g_target_realpath_len < cap) ? g_target_realpath_len : cap;
        ood_raw_memcpy(buf, g_target_realpath, n);
        return (ssize_t)n;
    }
    return g_host_readlink_chk(path, buf, len, buflen);
}

static ssize_t ood_passthrough_readlinkat_chk(int dirfd, const char *path, char *buf, size_t len, size_t buflen) {
    if (ood_is_proc_self_exe(path) && g_target_realpath_len > 0 && buf && len > 0) {
        OOD_STAT_ADD(g_stat_proc_exe_virt, 1);
        size_t cap = (len < buflen) ? len : buflen;
        size_t n = (g_target_realpath_len < cap) ? g_target_realpath_len : cap;
        ood_raw_memcpy(buf, g_target_realpath, n);
        return (ssize_t)n;
    }
    return g_host_readlinkat_chk(dirfd, path, buf, len, buflen);
}

static char *ood_passthrough_realpath(const char *path, char *resolved_path) {
    if (ood_is_proc_self_exe(path) && g_target_realpath_len > 0) {
        OOD_STAT_ADD(g_stat_proc_exe_virt, 1);
        char *dst = resolved_path ? resolved_path : (char *)malloc(g_target_realpath_len + 1u);
        if (!dst) return NULL;
        ood_raw_memcpy(dst, g_target_realpath, g_target_realpath_len + 1u);
        return dst;
    }
    return g_host_realpath(path, resolved_path);
}

static void ood_post_dlopen_rewire(const char *tag, const char *filename) {
    if (!g_rdebug) return;
    uint32_t rspin = 0u;
    while (atomic_load_explicit(&g_rewire_lock, memory_order_relaxed) != 0 ||
           atomic_exchange_explicit(&g_rewire_lock, 1, memory_order_acquire) != 0) {
        if (++rspin < 1024u) ood_cpu_relax();
        else { sched_yield(); rspin = 0u; }
    }
    size_t objs = 0;
    size_t slots = ood_rewire_all_objects_locked(&objs);
    atomic_store_explicit(&g_rewire_lock, 0, memory_order_release);
    if (slots > 0) {
        OOD_STAT_ADD(g_stat_dlopen_rewires, slots);
        if (g_loader_verbose) {
            char buf[256];
            size_t p = 0;
            p = ood_fmt_str(buf, sizeof(buf), p, "[libood_linker] ");
            p = ood_fmt_str(buf, sizeof(buf), p, tag);
            p = ood_fmt_str(buf, sizeof(buf), p, " dynamic rewire (");
            p = ood_fmt_str(buf, sizeof(buf), p, filename ? filename : "NULL");
            p = ood_fmt_str(buf, sizeof(buf), p, "): +");
            p = ood_fmt_u64(buf, sizeof(buf), p, (uint64_t)slots);
            p = ood_fmt_str(buf, sizeof(buf), p, " GOT slots across ");
            p = ood_fmt_u64(buf, sizeof(buf), p, (uint64_t)objs);
            p = ood_fmt_str(buf, sizeof(buf), p, " object(s)\n");
            (void)ood_sys_write(2, buf, p);
        }
    }
}

static void *ood_passthrough_dlopen(const char *filename, int flags) {
    void *handle = g_host_dlopen(filename, flags);
    if (handle) {
        ood_post_dlopen_rewire("dlopen", filename);
        return handle;
    }
    if (g_fakegpu_n > 0 && filename &&
        (ood_cstr_has(filename, "libcudart") || ood_cstr_has(filename, "libcublas") ||
         ood_cstr_has(filename, "libcuda")   || ood_cstr_has(filename, "libopenblas") ||
         ood_cstr_has(filename, "libblas"))) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        return OOD_FAKEGPU_DL_HANDLE;
    }
    return NULL;
}

static void *ood_passthrough_dlmopen(long lmid, const char *filename, int flags) {
    void *handle = g_host_dlmopen(lmid, filename, flags);
    if (handle) ood_post_dlopen_rewire("dlmopen", filename);
    return handle;
}

static _Atomic uint32_t g_pin_rr_cursor = 0;

/* Generic, zero-specialization thread placement:
 * - On <= 3 logical CPUs, never exclude Core 0 (prevents worker/GC starvation on 2-core hosts).
 * - On >= 4 logical CPUs with --pin, scatter named threads round-robin across available CPUs. */
static void ood_apply_smt_pin_for_name(const char *name) {
    (void)name;
    if (!g_loader_pin_smt || g_num_logical_cpus < 4) return;
    uint32_t cpu = atomic_fetch_add_explicit(&g_pin_rr_cursor, 1, memory_order_relaxed) % (uint32_t)g_num_logical_cpus;
    if (cpu < 64u) {
        uint64_t mask = (1ULL << cpu);
        if (ood_sys_sched_setaffinity(0, sizeof(mask), &mask) == 0) {
            OOD_STAT_ADD(g_stat_smt_pins, 1);
        }
    }
}

static int ood_passthrough_pthread_setname_np(unsigned long thr, const char *name) {
    if (thr == (unsigned long)pthread_self()) {
        ood_apply_smt_pin_for_name(name);
    }
    return g_host_pthread_setname_np(thr, name);
}


static void ood_fill_fakecpu_mask(size_t cpusetsize, void *mask) {
    if (!mask || cpusetsize == 0) return;
    memset(mask, 0, cpusetsize);
    uint8_t *b = (uint8_t *)mask;
    uint32_t n = g_fakecpu_n;
    size_t max_bits = cpusetsize * 8u;
    if (n > max_bits) n = (uint32_t)max_bits;
    for (uint32_t i = 0; i < n; i++) {
        b[i >> 3] |= (uint8_t)(1u << (i & 7u));
    }
}

static long ood_passthrough_sysconf(int name) {
    if (g_fakecpu_n > 0 && (name == 83 /* _SC_NPROCESSORS_CONF */ || name == 84 /* _SC_NPROCESSORS_ONLN */)) {
        OOD_STAT_ADD(g_stat_fakecpu_queries, 1);
        return (long)g_fakecpu_n;
    }
    return g_host_sysconf(name);
}

static int ood_passthrough_get_nprocs(void) {
    if (g_fakecpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakecpu_queries, 1);
        return (int)g_fakecpu_n;
    }
    return g_host_get_nprocs();
}

static int ood_passthrough_get_nprocs_conf(void) {
    if (g_fakecpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakecpu_queries, 1);
        return (int)g_fakecpu_n;
    }
    return g_host_get_nprocs_conf();
}

static int ood_passthrough_sched_getaffinity(pid_t pid, size_t cpusetsize, void *mask) {
    if (g_fakecpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakecpu_queries, 1);
        ood_fill_fakecpu_mask(cpusetsize, mask);
        return 0;
    }
    return g_host_sched_getaffinity(pid, cpusetsize, mask);
}

static int ood_passthrough_pthread_getaffinity_np(unsigned long thr, size_t cpusetsize, void *mask) {
    if (g_fakecpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakecpu_queries, 1);
        ood_fill_fakecpu_mask(cpusetsize, mask);
        return 0;
    }
    return g_host_pthread_getaffinity_np(thr, cpusetsize, mask);
}

static int ood_passthrough_pthread_setaffinity_np(unsigned long thr, size_t cpusetsize, const void *mask) {
    if (g_fakecpu_n > 0 && mask && cpusetsize > 0 && g_num_logical_cpus > 0) {
        /* Map virtual CPU bitmask safely onto physical logical CPUs */
        uint8_t real_mask[128];
        size_t sz = cpusetsize < sizeof(real_mask) ? cpusetsize : sizeof(real_mask);
        memset(real_mask, 0, sz);
        const uint8_t *vm = (const uint8_t *)mask;
        uint32_t max_v = g_fakecpu_n < (uint32_t)(sz * 8u) ? g_fakecpu_n : (uint32_t)(sz * 8u);
        int any = 0;
        for (uint32_t i = 0; i < max_v; i++) {
            if (vm[i >> 3] & (1u << (i & 7u))) {
                uint32_t rcpu = i % g_num_logical_cpus;
                if (rcpu < sz * 8u) {
                    real_mask[rcpu >> 3] |= (uint8_t)(1u << (rcpu & 7u));
                    any = 1;
                }
            }
        }
        if (any) return g_host_pthread_setaffinity_np(thr, sz, real_mask);
        return 0;
    }
    return g_host_pthread_setaffinity_np(thr, cpusetsize, mask);
}

static int ood_passthrough_sched_cpucount(size_t setsize, const void *setp) {
    if (g_fakecpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakecpu_queries, 1);
    }
    return g_host_sched_cpucount(setsize, setp);
}

static int ood_passthrough_prctl(int option, unsigned long arg2, unsigned long arg3,
                                 unsigned long arg4, unsigned long arg5) {
    if (option == 15 /* PR_SET_NAME */ && arg2 != 0) {
        ood_apply_smt_pin_for_name((const char *)arg2);
    }
    return g_host_prctl(option, arg2, arg3, arg4, arg5);
}

static void *ood_route_dynamic_symbol(const char *symbol, void *host_sym) {
    if (!host_sym || !symbol) return host_sym;
    if (g_loader_pin_smt && g_num_logical_cpus >= 4 && ood_cstr_eq(symbol, "pthread_setname_np")) {
        if (!g_host_pthread_setname_np) {
            g_host_pthread_setname_np = (host_pthread_setname_np_fn)host_sym;
        }
        return (void *)ood_passthrough_pthread_setname_np;
    }
    return host_sym;
}

static void *ood_lookup_fakegpu_or_cabi_sym(const char *symbol);
static void *ood_passthrough_dlsym(void *handle, const char *symbol) {
    if (handle == OOD_FAKEGPU_DL_HANDLE) {
        return ood_lookup_fakegpu_or_cabi_sym(symbol);
    }
    void *h = g_host_dlsym(handle, symbol);
    if (!h && g_fakegpu_n > 0) {
        void *fg = ood_lookup_fakegpu_or_cabi_sym(symbol);
        if (fg) return fg;
    }
    if (symbol && (ood_cstr_eq(symbol, "cblas_sgemm") || ood_cstr_eq(symbol, "sgemm_"))) {
        void *r = ood_lookup_fakegpu_or_cabi_sym(symbol);
        if (r) return r;
    }
    return ood_route_dynamic_symbol(symbol, h);
}

static void *ood_passthrough_dlvsym(void *handle, const char *symbol, const char *version) {
    if (handle == OOD_FAKEGPU_DL_HANDLE) {
        return ood_lookup_fakegpu_or_cabi_sym(symbol);
    }
    void *h = g_host_dlvsym(handle, symbol, version);
    if (!h && g_fakegpu_n > 0) {
        void *fg = ood_lookup_fakegpu_or_cabi_sym(symbol);
        if (fg) return fg;
    }
    return ood_route_dynamic_symbol(symbol, h);
}


/* --- Super-SIMD AVX-512 + Lock-Free TLS L0 / Refcounted L1 Dual-INT8 VNNI BLAS Routes --- */
#define OOD_BCACHE_L1_SLOTS 64
#define OOD_BCACHE_L0_SLOTS 16

typedef struct {
    const float        *ptr;
    int                 K, N, ldb;
    int                 mode;  /* 1/2=i8, 3=q4_0 */
    ood_gemm_trans_t    tb;
    uint64_t            cksum;
    ood_gemm_i8_bpack_t b_hi;
    ood_gemm_i8_bpack_t b_lo;
    ood_gemm_q4_bpack_t b_q4;
    float               s_hi;
    float               s_lo;
    _Atomic uint32_t    refcnt;
    _Atomic uint64_t    last_use;
} ood_bcache_obj_t;

typedef struct {
    ood_bcache_obj_t   *obj;
    uint64_t            lru;
} ood_bcache_l0_slot_t;

static _Alignas(64) ood_bcache_obj_t *g_bcache_l1[OOD_BCACHE_L1_SLOTS];
static _Alignas(64) _Atomic int       g_bcache_lock = 0;
static _Alignas(64) _Atomic uint64_t  g_bcache_evict_gen = 1;
static _Alignas(64) _Atomic uint64_t  g_bcache_tick = 1;

static inline void ood_bcache_pause(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    sched_yield();
#endif
}

static pthread_once_t g_bcache_atfork_once = PTHREAD_ONCE_INIT;
static void ood_bcache_atfork_prepare(void) {
    uint32_t spins = 0;
    while (atomic_exchange_explicit(&g_bcache_lock, 1, memory_order_acquire) != 0) {
        if (++spins > 2048u) { sched_yield(); spins = 0; }
        else ood_bcache_pause();
    }
}
static void ood_bcache_atfork_parent(void) {
    atomic_store_explicit(&g_bcache_lock, 0, memory_order_release);
}
static void ood_bcache_atfork_child(void) {
    atomic_store_explicit(&g_bcache_lock, 0, memory_order_relaxed);
}
static void ood_bcache_register_atfork(void) {
    pthread_atfork(ood_bcache_atfork_prepare, ood_bcache_atfork_parent, ood_bcache_atfork_child);
}

static inline void ood_bcache_lock_acquire(void) {
    pthread_once(&g_bcache_atfork_once, ood_bcache_register_atfork);
    uint32_t spins = 0;
    while (atomic_exchange_explicit(&g_bcache_lock, 1, memory_order_acquire) != 0) {
        if (++spins > 2048u) {
            sched_yield();
            spins = 0;
        } else {
            ood_bcache_pause();
        }
    }
}

static inline void ood_bcache_lock_release(void) {
    atomic_store_explicit(&g_bcache_lock, 0, memory_order_release);
}

static inline void ood_bcache_release(ood_bcache_obj_t *obj) {
    if (!obj) return;
    if (atomic_fetch_sub_explicit(&obj->refcnt, 1u, memory_order_acq_rel) == 1u) {
        if (obj->mode == 3) {
            ood_gemm_q4_free_b(&obj->b_q4);
        } else {
            ood_gemm_i8_free_b(&obj->b_hi);
            ood_gemm_i8_free_b(&obj->b_lo);
        }
        free(obj);
    }
}

static inline uint64_t ood_bcache_cksum(const float *B, int K, int N, int ldb, ood_gemm_trans_t tb) {
    int rows = (tb == OOD_GEMM_TRANS) ? N : K;
    int cols = (tb == OOD_GEMM_TRANS) ? K : N;
    uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    size_t idx1 = (size_t)(rows / 2) * (size_t)ldb + (size_t)(cols / 2);
    size_t idx2 = (size_t)(rows - 1) * (size_t)ldb + (size_t)(cols - 1);
    size_t idx3 = (size_t)(rows / 3) * (size_t)ldb + (size_t)((cols * 2) / 3);
    ood_raw_memcpy(&u0, &B[0], 4);
    ood_raw_memcpy(&u1, &B[idx1], 4);
    ood_raw_memcpy(&u2, &B[idx2], 4);
    ood_raw_memcpy(&u3, &B[idx3], 4);
    return ((uint64_t)u0 << 32) ^ ((uint64_t)u1 * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)u2 << 16) ^ (uint64_t)u3;
}

static ood_bcache_obj_t *ood_bcache_build_obj(const float *B, int K, int N, int ldb,
                                              uint64_t ck, int mode, ood_gemm_trans_t tb) {
    ood_bcache_obj_t *obj = (ood_bcache_obj_t *)calloc(1, sizeof(ood_bcache_obj_t));
    if (!obj) return NULL;
    obj->mode = mode;
    obj->tb   = tb;
    bool ok = false;
    if (mode == 3) {
        if (ood_gemm_q4_pack_b_f32(K, N, B, ldb, tb, &obj->b_q4) == 0) {
            obj->ptr   = B;
            obj->K     = K;
            obj->N     = N;
            obj->ldb   = ldb;
            obj->cksum = ck;
            atomic_store_explicit(&obj->refcnt, 1u, memory_order_relaxed);
            atomic_store_explicit(&obj->last_use, 1u, memory_order_relaxed);
            ok = true;
        }
    } else {
        int need_lo = (mode != 2);
        size_t b_elems = (size_t)K * (size_t)N;
        int8_t *b_hi_q = (int8_t *)malloc(b_elems);
        int8_t *b_lo_q = need_lo ? (int8_t *)malloc(b_elems) : NULL;
        if (b_hi_q && (!need_lo || b_lo_q)) {
            float sh = 0.0f, sl = 0.0f;
            if (tb == OOD_GEMM_NO_TRANS && ldb == N) {
                ood_quantize_dual_i8(B, b_elems, b_hi_q, b_lo_q, &sh, &sl);
            } else {
                /* TransB (Y = X @ W^T) or strided ldb: one-time transpose/de-stride + quantize */
                float amax = 0.0f;
                int rows = (tb == OOD_GEMM_TRANS) ? N : K;
                int cols = (tb == OOD_GEMM_TRANS) ? K : N;
                for (int r = 0; r < rows; r++) {
                    const float *brow = B + (size_t)r * (size_t)ldb;
                    for (int c = 0; c < cols; c++) {
                        float v = brow[c] < 0.0f ? -brow[c] : brow[c];
                        if (v > amax) amax = v;
                    }
                }
                if (amax < 1e-12f) {
                    memset(b_hi_q, 0, b_elems);
                    if (b_lo_q) memset(b_lo_q, 0, b_elems);
                    sh = 1.0f; sl = 1.0f;
                } else {
                    double s_hi_d = (double)amax / 127.0;
                    double inv_hi_d = 127.0 / (double)amax;
                    double s_lo_d = s_hi_d / 128.0;
                    double inv_lo_d = 128.0 / s_hi_d;
                    sh = (float)s_hi_d;
                    sl = (float)s_lo_d;
                    float s_hi_f = (float)s_hi_d, inv_hi_f = (float)inv_hi_d, inv_lo_f = (float)inv_lo_d;
                    if (tb == OOD_GEMM_NO_TRANS) {
                        for (int kk = 0; kk < K; kk++) {
                            const float *brow = B + (size_t)kk * (size_t)ldb;
                            int8_t *dh = b_hi_q + (size_t)kk * (size_t)N;
                            int8_t *dl = b_lo_q ? (b_lo_q + (size_t)kk * (size_t)N) : NULL;
                            for (int nn = 0; nn < N; nn++) {
                                float v = brow[nn];
                                float qhf = v * inv_hi_f;
                                int qh = (qhf >= 0.0f) ? (int)(qhf + 0.5f) : (int)(qhf - 0.5f);
                                if (qh > 127) qh = 127; else if (qh < -128) qh = -128;
                                dh[nn] = (int8_t)qh;
                                if (dl) {
                                    float qlf = (v - (float)qh * s_hi_f) * inv_lo_f;
                                    int ql = (qlf >= 0.0f) ? (int)(qlf + 0.5f) : (int)(qlf - 0.5f);
                                    if (ql > 127) ql = 127; else if (ql < -128) ql = -128;
                                    dl[nn] = (int8_t)ql;
                                }
                            }
                        }
                    } else {
                        /* Blocked 32x32 cache-friendly transpose + quantize for TransB */
                        for (int n0 = 0; n0 < N; n0 += 32) {
                            int n1 = (n0 + 32 < N) ? (n0 + 32) : N;
                            for (int k0 = 0; k0 < K; k0 += 32) {
                                int k1 = (k0 + 32 < K) ? (k0 + 32) : K;
                                for (int nn = n0; nn < n1; nn++) {
                                    const float *brow = B + (size_t)nn * (size_t)ldb;
                                    for (int kk = k0; kk < k1; kk++) {
                                        float v = brow[kk];
                                        float qhf = v * inv_hi_f;
                                        int qh = (qhf >= 0.0f) ? (int)(qhf + 0.5f) : (int)(qhf - 0.5f);
                                        if (qh > 127) qh = 127; else if (qh < -128) qh = -128;
                                        b_hi_q[(size_t)kk * (size_t)N + nn] = (int8_t)qh;
                                        if (b_lo_q) {
                                            float qlf = (v - (float)qh * s_hi_f) * inv_lo_f;
                                            int ql = (qlf >= 0.0f) ? (int)(qlf + 0.5f) : (int)(qlf - 0.5f);
                                            if (ql > 127) ql = 127; else if (ql < -128) ql = -128;
                                            b_lo_q[(size_t)kk * (size_t)N + nn] = (int8_t)ql;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (ood_gemm_i8_pack_b(K, N, b_hi_q, N, &obj->b_hi) == 0 &&
                (!need_lo || ood_gemm_i8_pack_b(K, N, b_lo_q, N, &obj->b_lo) == 0)) {
                obj->ptr   = B;
                obj->K     = K;
                obj->N     = N;
                obj->ldb   = ldb;
                obj->cksum = ck;
                obj->s_hi  = sh;
                obj->s_lo  = sl;
                atomic_store_explicit(&obj->refcnt, 1u, memory_order_relaxed);
                atomic_store_explicit(&obj->last_use, 1u, memory_order_relaxed);
                ok = true;
            }
        }
        free(b_hi_q);
        free(b_lo_q);
    }
    if (!ok) {
        if (mode == 3) {
            ood_gemm_q4_free_b(&obj->b_q4);
        } else {
            ood_gemm_i8_free_b(&obj->b_hi);
            ood_gemm_i8_free_b(&obj->b_lo);
        }
        free(obj);
        return NULL;
    }
    return obj;
}

typedef struct {
    ood_bcache_l0_slot_t slots[OOD_BCACHE_L0_SLOTS];
    int8_t              *a_hi;
    int8_t              *a_lo;
    size_t               a_hi_cap;
    size_t               a_lo_cap;
} ood_bcache_tls_t;

static pthread_key_t  g_bcache_tls_key;
static pthread_once_t g_bcache_tls_once = PTHREAD_ONCE_INIT;
static __thread ood_bcache_tls_t *t_bcache_tls = NULL;

static void ood_bcache_tls_dtor(void *ptr) {
    ood_bcache_tls_t *t = (ood_bcache_tls_t *)ptr;
    if (!t) return;
    for (int i = 0; i < OOD_BCACHE_L0_SLOTS; i++) {
        if (t->slots[i].obj) ood_bcache_release(t->slots[i].obj);
    }
    free(t->a_hi);
    free(t->a_lo);
    free(t);
}

static void ood_bcache_tls_key_init(void) {
    pthread_key_create(&g_bcache_tls_key, ood_bcache_tls_dtor);
}

static ood_bcache_tls_t *ood_bcache_get_tls(void) {
    if (__builtin_expect(t_bcache_tls != NULL, 1)) return t_bcache_tls;
    pthread_once(&g_bcache_tls_once, ood_bcache_tls_key_init);
    ood_bcache_tls_t *t = (ood_bcache_tls_t *)calloc(1, sizeof(ood_bcache_tls_t));
    if (!t) return NULL;
    pthread_setspecific(g_bcache_tls_key, t);
    t_bcache_tls = t;
    return t;
}

/* Lock-free TLS L0 lookup -> Refcounted L1 lookup -> Out-of-lock build & insert (64-128 core safe) */
static ood_bcache_obj_t *ood_bcache_lookup_tls_l0(const float *B, int K, int N, int ldb, uint64_t ck, int mode, ood_gemm_trans_t tb) {
    ood_bcache_tls_t *btls = ood_bcache_get_tls();
    if (!btls) return NULL;
    ood_bcache_l0_slot_t *tls_l0 = btls->slots;
    static __thread uint64_t             tls_l0_tick = 1;
    static __thread uint64_t             tls_seen_evict_gen = 0;

    uint64_t cur_evict_gen = atomic_load_explicit(&g_bcache_evict_gen, memory_order_acquire);
    if (tls_seen_evict_gen != cur_evict_gen) {
        /* Flush stale TLS L0 entries only when L1 actually evicted a slot (rare) */
        for (int i = 0; i < OOD_BCACHE_L0_SLOTS; i++) {
            if (tls_l0[i].obj) {
                ood_bcache_release(tls_l0[i].obj);
                tls_l0[i].obj = NULL;
                tls_l0[i].lru = 0;
            }
        }
        tls_seen_evict_gen = cur_evict_gen;
    }

    /* Fast Path: 100% Lock-Free, Zero-Atomic TLS L0 Hit (< 3 ns, zero cross-core cache ping-pong!) */
    int l0_evict = 0;
    uint64_t l0_oldest = ~0ull;
    for (int i = 0; i < OOD_BCACHE_L0_SLOTS; i++) {
        ood_bcache_obj_t *o = tls_l0[i].obj;
        if (o && o->ptr == B && o->K == K && o->N == N && o->ldb == ldb && o->cksum == ck && o->mode == mode && o->tb == tb) {
            tls_l0[i].lru = ++tls_l0_tick;
            return o;
        }
        if (!o) {
            l0_evict = i;
            l0_oldest = 0;
        } else if (tls_l0[i].lru < l0_oldest) {
            l0_oldest = tls_l0[i].lru;
            l0_evict = i;
        }
    }

    /* L0 Miss -> Probe shared L1 under short lock (never pack weights under lock!) */
    ood_bcache_obj_t *found = NULL;
    ood_bcache_lock_acquire();
    for (int i = 0; i < OOD_BCACHE_L1_SLOTS; i++) {
        ood_bcache_obj_t *o = g_bcache_l1[i];
        if (o && o->ptr == B && o->K == K && o->N == N && o->ldb == ldb && o->cksum == ck && o->mode == mode && o->tb == tb) {
            atomic_fetch_add_explicit(&o->refcnt, 1u, memory_order_relaxed);
            atomic_store_explicit(&o->last_use,
                                  atomic_fetch_add_explicit(&g_bcache_tick, 1u, memory_order_relaxed),
                                  memory_order_relaxed);
            found = o;
            break;
        }
    }
    ood_bcache_lock_release();

    if (!found) {
        /* L1 Miss -> Quantize & Pack B completely OUTSIDE lock so 64-128 cores never stall! */
        ood_bcache_obj_t *built = ood_bcache_build_obj(B, K, N, ldb, ck, mode, tb);
        if (!built) return NULL;

        ood_bcache_obj_t *evicted_obj = NULL;
        ood_bcache_lock_acquire();
        /* Re-check in case another core built the same B concurrently */
        int free_slot = -1;
        int l1_evict = 0;
        uint64_t l1_oldest = ~0ull;
        for (int i = 0; i < OOD_BCACHE_L1_SLOTS; i++) {
            ood_bcache_obj_t *o = g_bcache_l1[i];
            if (o && o->ptr == B && o->K == K && o->N == N && o->ldb == ldb && o->cksum == ck && o->mode == mode && o->tb == tb) {
                atomic_fetch_add_explicit(&o->refcnt, 1u, memory_order_relaxed);
                found = o;
                break;
            }
            if (!o) {
                if (free_slot < 0) free_slot = i;
            } else {
                uint64_t lu = atomic_load_explicit(&o->last_use, memory_order_relaxed);
                if (lu < l1_oldest) { l1_oldest = lu; l1_evict = i; }
            }
        }
        if (!found) {
            int dst = (free_slot >= 0) ? free_slot : l1_evict;
            if (g_bcache_l1[dst]) {
                evicted_obj = g_bcache_l1[dst];
                atomic_fetch_add_explicit(&g_bcache_evict_gen, 1u, memory_order_release);
            }
            /* L1 owns 1 ref, TLS L0 owns 1 ref => refcnt = 2 */
            atomic_store_explicit(&built->refcnt, 2u, memory_order_relaxed);
            atomic_store_explicit(&built->last_use,
                                  atomic_fetch_add_explicit(&g_bcache_tick, 1u, memory_order_relaxed),
                                  memory_order_relaxed);
            g_bcache_l1[dst] = built;
            found = built;
            built = NULL;
        }
        ood_bcache_lock_release();

        if (built) ood_bcache_release(built);
        if (evicted_obj) ood_bcache_release(evicted_obj);
    }

    /* Install refcounted object into TLS L0 (releasing displaced L0 entry safely) */
    if (tls_l0[l0_evict].obj) {
        ood_bcache_release(tls_l0[l0_evict].obj);
    }
    tls_l0[l0_evict].obj = found;
    tls_l0[l0_evict].lru = ++tls_l0_tick;
    return found;
}

static void ood_gemm_dispatch_cabi(
    ood_cpu_pool_t *pool,
    ood_gemm_trans_t ta, ood_gemm_trans_t tb,
    int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc
) {
    if (g_gemm_mode == 3) {
        /* Model-agnostic Q4_0 VNNI path (0.625 B/weight, supports both NoTrans and Trans B!) */
        if (M > 8 || (size_t)N * (size_t)K < 262144u || N < 256 || K < 256 || ta != OOD_GEMM_NO_TRANS || alpha != 1.0f || beta != 0.0f) {
            ood_gemm_f32(pool, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
        uint64_t ck = ood_bcache_cksum(B, K, N, ldb, tb);
        ood_bcache_obj_t *bobj = ood_bcache_lookup_tls_l0(B, K, N, ldb, ck, 3, tb);
        if (!bobj) {
            ood_gemm_f32(pool, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
        ood_gemm_q4_prepacked(pool, M, N, K, A, lda, &bobj->b_q4, C, ldc);
        OOD_STAT_ADD(g_stat_gemm_dual_i8, 1);
        return;
    }

    bool dual_worthwhile = (g_gemm_mode == 2)
        ? ((N >= 1024 && K >= 1024) || (M <= 128 && N >= 256 && K >= 256))
        : ((M >= 16 && N >= 1024 && K >= 1024) || (g_num_logical_cpus <= 2 && M <= 128 && N >= 256 && K >= 256));
    if (g_gemm_mode == 0 || !dual_worthwhile || (M <= 16 && N <= 16 && K <= 32) || alpha == 0.0f) {
        ood_gemm_f32(pool, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

    uint64_t ck = ood_bcache_cksum(B, K, N, ldb, tb);
    ood_bcache_obj_t *bobj = ood_bcache_lookup_tls_l0(B, K, N, ldb, ck, g_gemm_mode, tb);
    if (!bobj) {
        ood_gemm_f32(pool, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    ood_gemm_i8_bpack_t bp_hi = bobj->b_hi;
    ood_gemm_i8_bpack_t bp_lo = bobj->b_lo;
    float sb_hi = bobj->s_hi;
    float sb_lo = bobj->s_lo;

    /* Thread-local reusable A quantization scratch (freed automatically on thread exit) */
    ood_bcache_tls_t *btls = ood_bcache_get_tls();
    if (!btls) {
        ood_gemm_f32(pool, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    int need_lo = (g_gemm_mode != 2);
    size_t a_elems = (size_t)M * (size_t)K;
    if (a_elems > btls->a_hi_cap) {
        free(btls->a_hi);
        size_t cap = (a_elems + 63u) & ~(size_t)63u;
        btls->a_hi = (int8_t *)aligned_alloc(64, cap);
        btls->a_hi_cap = btls->a_hi ? cap : 0;
    }
    if (need_lo && a_elems > btls->a_lo_cap) {
        free(btls->a_lo);
        size_t cap = (a_elems + 63u) & ~(size_t)63u;
        btls->a_lo = (int8_t *)aligned_alloc(64, cap);
        btls->a_lo_cap = btls->a_lo ? cap : 0;
    }
    int8_t *tls_a_hi = btls->a_hi;
    int8_t *tls_a_lo = need_lo ? btls->a_lo : NULL;
    if (!tls_a_hi || (need_lo && !tls_a_lo)) {
        ood_gemm_f32(pool, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    float sa_hi = 0.0f, sa_lo = 0.0f;
    if (ta == OOD_GEMM_NO_TRANS && lda == K) {
        ood_quantize_dual_i8(A, a_elems, tls_a_hi, tls_a_lo, &sa_hi, &sa_lo);
    } else {
        /* General TransA (A^T * B) or strided sub-matrix panel (lda != K) */
        float amax = 0.0f;
        int rows = (ta == OOD_GEMM_TRANS) ? K : M;
        int cols = (ta == OOD_GEMM_TRANS) ? M : K;
        for (int r = 0; r < rows; r++) {
            const float *arow = A + (size_t)r * (size_t)lda;
            for (int c = 0; c < cols; c++) {
                float v = arow[c] < 0.0f ? -arow[c] : arow[c];
                if (v > amax) amax = v;
            }
        }
        if (amax < 1e-12f) {
            memset(tls_a_hi, 0, a_elems);
            if (tls_a_lo) memset(tls_a_lo, 0, a_elems);
            sa_hi = 1.0f; sa_lo = 1.0f;
        } else {
            double s_hi_d = (double)amax / 127.0;
            double inv_hi_d = 127.0 / (double)amax;
            double s_lo_d = s_hi_d / 128.0;
            double inv_lo_d = 128.0 / s_hi_d;
            sa_hi = (float)s_hi_d;
            sa_lo = (float)s_lo_d;
            for (int m = 0; m < M; m++) {
                int8_t *dh = tls_a_hi + (size_t)m * (size_t)K;
                int8_t *dl = tls_a_lo ? (tls_a_lo + (size_t)m * (size_t)K) : NULL;
                for (int k = 0; k < K; k++) {
                    double v = (ta == OOD_GEMM_TRANS)
                        ? (double)A[(size_t)k * (size_t)lda + m]
                        : (double)A[(size_t)m * (size_t)lda + k];
                    double qhd = v * inv_hi_d;
                    int qh = (qhd >= 0.0) ? (int)(qhd + 0.5) : (int)(qhd - 0.5);
                    if (qh > 127) qh = 127; else if (qh < -128) qh = -128;
                    dh[k] = (int8_t)qh;
                    if (dl) {
                        double qld = (v - (double)qh * s_hi_d) * inv_lo_d;
                        int ql = (qld >= 0.0) ? (int)(qld + 0.5) : (int)(qld - 0.5);
                        if (ql > 127) ql = 127; else if (ql < -128) ql = -128;
                        dl[k] = (int8_t)ql;
                    }
                }
            }
        }
    }
    if (g_gemm_mode == 2) {
        ood_gemm_i8_prepacked_ex(pool, M, N, K, tls_a_hi, K, &bp_hi,
                                 sa_hi * sb_hi * alpha, beta, C, ldc);
    } else {
        ood_gemm_dual_i8_fused_ex(pool, M, N, K, tls_a_hi, tls_a_lo, K, &bp_hi, &bp_lo,
                                  sa_hi * sb_hi * alpha, sa_hi * sb_lo * alpha, beta, C, ldc);
    }
    OOD_STAT_ADD(g_stat_gemm_dual_i8, 1);
}

static void ood_route_cblas_sgemm(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc
) {
    OOD_STAT_ADD(g_stat_gemm_calls, 1);
    ood_cpu_pool_t *pool = ood_engine_shared_pool();
    ood_gemm_trans_t ta = (TransA == 111) ? OOD_GEMM_NO_TRANS : OOD_GEMM_TRANS;
    ood_gemm_trans_t tb = (TransB == 111) ? OOD_GEMM_NO_TRANS : OOD_GEMM_TRANS;
    if (Order == 101 /* CblasRowMajor */) {
        ood_gemm_dispatch_cabi(pool, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        ood_gemm_dispatch_cabi(pool, tb, ta, N, M, K, alpha, B, ldb, A, lda, beta, C, ldc);
    }
}

static void ood_route_fortran_sgemm(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const float *alpha, const float *A, const int *lda,
    const float *B, const int *ldb,
    const float *beta, float *C, const int *ldc
) {
    OOD_STAT_ADD(g_stat_gemm_calls, 1);
    ood_cpu_pool_t *pool = ood_engine_shared_pool();
    ood_gemm_trans_t ta = (transa && (*transa == 'N' || *transa == 'n')) ? OOD_GEMM_NO_TRANS : OOD_GEMM_TRANS;
    ood_gemm_trans_t tb = (transb && (*transb == 'N' || *transb == 'n')) ? OOD_GEMM_NO_TRANS : OOD_GEMM_TRANS;
    ood_gemm_dispatch_cabi(pool, tb, ta, *n, *m, *k, *alpha, B, *ldb, A, *lda, *beta, C, *ldc);
}

/* --- Fake GPU (--fakegpu=N) + Heterogeneous CUDA / cuBLAS C ABI Virtualization --- */
static int ood_route_cudaGetDeviceCount(int *count) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        if (count) *count = (int)g_fakegpu_n;
        return 0;
    }
    return g_host_cudaGetDeviceCount ? g_host_cudaGetDeviceCount(count) : 35 /* cudaErrorInsufficientDriver */;
}

static int ood_route_cudaGetDevice(int *dev) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        if (dev) *dev = g_fakegpu_cur;
        return 0;
    }
    return g_host_cudaGetDevice ? g_host_cudaGetDevice(dev) : 35;
}

static int ood_route_cudaSetDevice(int dev) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        if (dev < 0 || (uint32_t)dev >= g_fakegpu_n) return 101 /* cudaErrorInvalidDevice */;
        g_fakegpu_cur = dev;
        return 0;
    }
    return g_host_cudaSetDevice ? g_host_cudaSetDevice(dev) : 35;
}

typedef struct {
    char   name[256];
    char   uuid[16];
    char   luid[8];
    unsigned int luidDeviceNodeMask;
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int    regsPerBlock;
    int    warpSize;
    size_t memPitch;
    int    maxThreadsPerBlock;
    int    maxThreadsDim[3];
    int    maxGridSize[3];
    int    clockRate;
    size_t totalConstMem;
    int    major;
    int    minor;
    size_t textureAlignment;
    size_t texturePitchAlignment;
    int    deviceOverlap;
    int    multiProcessorCount;
} ood_cuda_dev_prop_head_t;

static int ood_route_cudaGetDeviceProperties(void *prop, int dev) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        if (!prop || dev < 0 || (uint32_t)dev >= g_fakegpu_n) return 101;
        ood_cuda_dev_prop_head_t *p = (ood_cuda_dev_prop_head_t *)prop;
        memset(p, 0, sizeof(*p));
        snprintf(p->name, sizeof(p->name), "libood Virtual Super-SIMD GPU #%d (AVX-512 VNNI)", dev);
        p->totalGlobalMem      = 16ull * 1024ull * 1024ull * 1024ull;
        p->sharedMemPerBlock   = 49152u;
        p->regsPerBlock        = 65536;
        p->warpSize            = 32;
        p->memPitch            = 2147483647u;
        p->maxThreadsPerBlock  = 1024;
        p->maxThreadsDim[0]    = 1024; p->maxThreadsDim[1] = 1024; p->maxThreadsDim[2] = 64;
        p->maxGridSize[0]      = 2147483647; p->maxGridSize[1] = 65535; p->maxGridSize[2] = 65535;
        p->clockRate           = 2500000;
        p->totalConstMem       = 65536u;
        p->major               = 8;
        p->minor               = 0;
        p->deviceOverlap       = 1;
        p->multiProcessorCount = (g_num_logical_cpus > 0 ? g_num_logical_cpus : 2) * 4;
        return 0;
    }
    return g_host_cudaGetDeviceProperties ? g_host_cudaGetDeviceProperties(prop, dev) : 35;
}

static int ood_route_cudaDeviceGetAttribute(int *val, int attr, int dev) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        if (!val) return 1;
        switch (attr) {
            case 1:  *val = 1024; break;  /* maxThreadsPerBlock */
            case 8:  *val = 49152; break; /* sharedMemPerBlock */
            case 10: *val = 32; break;    /* warpSize */
            case 16: *val = (g_num_logical_cpus > 0 ? g_num_logical_cpus : 2) * 4; break;
            case 75: *val = 8; break;     /* computeCapabilityMajor */
            case 76: *val = 0; break;     /* computeCapabilityMinor */
            default: *val = 1; break;
        }
        return 0;
    }
    return g_host_cudaDeviceGetAttribute ? g_host_cudaDeviceGetAttribute(val, attr, dev) : 35;
}

static int ood_route_cudaMalloc(void **devPtr, size_t size) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        if (!devPtr) return 1;
        size_t aligned_sz = (size == 0) ? 64u : ((size + 63u) & ~(size_t)63u);
        *devPtr = aligned_alloc(64, aligned_sz);
        return (*devPtr != NULL) ? 0 : 2 /* cudaErrorMemoryAllocation */;
    }
    return g_host_cudaMalloc ? g_host_cudaMalloc(devPtr, size) : 35;
}

static int ood_route_cudaFree(void *devPtr) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        free(devPtr);
        return 0;
    }
    return g_host_cudaFree ? g_host_cudaFree(devPtr) : 35;
}

static int ood_route_cudaMemcpy(void *dst, const void *src, size_t count, int kind) {
    (void)kind;
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        if (dst && src && dst != src && count > 0) memcpy(dst, src, count);
        return 0;
    }
    return g_host_cudaMemcpy ? g_host_cudaMemcpy(dst, src, count, kind) : 35;
}

static int ood_route_cudaMemcpyAsync(void *dst, const void *src, size_t count, int kind, void *stream) {
    (void)stream;
    if (g_fakegpu_n > 0) return ood_route_cudaMemcpy(dst, src, count, kind);
    return g_host_cudaMemcpyAsync ? g_host_cudaMemcpyAsync(dst, src, count, kind, stream) : 35;
}

static int ood_route_cudaMemset(void *devPtr, int val, size_t count) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        if (devPtr && count > 0) memset(devPtr, val, count);
        return 0;
    }
    return g_host_cudaMemset ? g_host_cudaMemset(devPtr, val, count) : 35;
}

static int ood_route_cudaMemsetAsync(void *devPtr, int val, size_t count, void *stream) {
    (void)stream;
    if (g_fakegpu_n > 0) return ood_route_cudaMemset(devPtr, val, count);
    return g_host_cudaMemsetAsync ? g_host_cudaMemsetAsync(devPtr, val, count, stream) : 35;
}

static int ood_route_cudaStreamCreate(void **pStream) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        if (pStream) *pStream = (void *)(uintptr_t)0x57EA0001ull;
        return 0;
    }
    return g_host_cudaStreamCreate ? g_host_cudaStreamCreate(pStream) : 35;
}

static int ood_route_cudaStreamCreateWithFlags(void **pStream, unsigned int flags) {
    (void)flags;
    if (g_fakegpu_n > 0) return ood_route_cudaStreamCreate(pStream);
    return g_host_cudaStreamCreateFlags ? g_host_cudaStreamCreateFlags(pStream, flags) : 35;
}

static int ood_route_cudaStreamDestroy(void *stream) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        return 0;
    }
    return g_host_cudaStreamDestroy ? g_host_cudaStreamDestroy(stream) : 35;
}

static int ood_route_cudaGetLastError(void) {
    if (g_fakegpu_n > 0) return 0;
    return g_host_cudaGetLastError ? g_host_cudaGetLastError() : 0;
}

static int ood_route_cublasCreate(void **handle) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        if (handle) *handle = (void *)(uintptr_t)0xCB1A5001ull;
        return 0;
    }
    return g_host_cublasCreate ? g_host_cublasCreate(handle) : 1;
}

static int ood_route_cublasDestroy(void *handle) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        return 0;
    }
    return g_host_cublasDestroy ? g_host_cublasDestroy(handle) : 1;
}

static int ood_route_cublasSetStream(void *handle, void *stream) {
    if (g_fakegpu_n > 0) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        return 0;
    }
    return g_host_cublasSetStream ? g_host_cublasSetStream(handle, stream) : 1;
}

/* cuBLAS is Column-Major: CUBLAS_OP_N=0, CUBLAS_OP_T=1 */
static int ood_route_cublasSgemm(
    void *handle, int transa, int transb, int m, int n, int k,
    const float *alpha, const float *A, int lda,
    const float *B, int ldb, const float *beta, float *C, int ldc
) {
    OOD_STAT_ADD(g_stat_cublas_gemms, 1);
    if (g_fakegpu_n > 0 || !g_host_cublasSgemm) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        ood_cpu_pool_t *pool = ood_engine_shared_pool();
        ood_gemm_trans_t ta = (transa == 0) ? OOD_GEMM_NO_TRANS : OOD_GEMM_TRANS;
        ood_gemm_trans_t tb = (transb == 0) ? OOD_GEMM_NO_TRANS : OOD_GEMM_TRANS;
        float a = alpha ? *alpha : 1.0f;
        float b = beta  ? *beta  : 0.0f;
        ood_gemm_dispatch_cabi(pool, tb, ta, n, m, k, a, B, ldb, A, lda, b, C, ldc);
        return 0;
    }
    return g_host_cublasSgemm(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

typedef struct {
    int transa, transb, m, n, k, lda, ldb, ldc;
    float alpha, beta;
    const float *const *Aarr;
    const float *const *Barr;
    float *const       *Carr;
} ood_cublas_batch_ctx_t;

static void ood_cublas_batch_worker(uint32_t wid, size_t begin, size_t end, void *vctx) {
    (void)wid;
    const ood_cublas_batch_ctx_t *bc = (const ood_cublas_batch_ctx_t *)vctx;
    ood_gemm_trans_t ta = (bc->transa == 0) ? OOD_GEMM_NO_TRANS : OOD_GEMM_TRANS;
    ood_gemm_trans_t tb = (bc->transb == 0) ? OOD_GEMM_NO_TRANS : OOD_GEMM_TRANS;
    for (size_t i = begin; i < end; i++) {
        ood_gemm_dispatch_cabi(NULL, tb, ta, bc->n, bc->m, bc->k,
                               bc->alpha, bc->Barr[i], bc->ldb,
                               bc->Aarr[i], bc->lda, bc->beta, bc->Carr[i], bc->ldc);
    }
}

static int ood_route_cublasSgemmBatched(
    void *handle, int transa, int transb, int m, int n, int k,
    const float *alpha, const float *const Aarr[], int lda,
    const float *const Barr[], int ldb, const float *beta,
    float *const Carr[], int ldc, int batchCount
) {
    OOD_STAT_ADD(g_stat_cublas_gemms, (uint64_t)(batchCount > 0 ? batchCount : 1));
    if (g_fakegpu_n > 0 || !g_host_cublasSgemmBatched) {
        OOD_STAT_ADD(g_stat_fakegpu_ops, 1);
        if (batchCount <= 0) return 0;
        ood_cublas_batch_ctx_t bc = {
            .transa = transa, .transb = transb, .m = m, .n = n, .k = k,
            .lda = lda, .ldb = ldb, .ldc = ldc,
            .alpha = alpha ? *alpha : 1.0f, .beta = beta ? *beta : 0.0f,
            .Aarr = Aarr, .Barr = Barr, .Carr = Carr
        };
        ood_cpu_pool_t *pool = ood_engine_shared_pool();
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 1, .expected_skew = 1 };
        ood_cpu_parallel_for(pool, (size_t)batchCount, &dopts, ood_cublas_batch_worker, &bc);
        return 0;
    }
    return g_host_cublasSgemmBatched(handle, transa, transb, m, n, k, alpha, Aarr, lda, Barr, ldb, beta, Carr, ldc, batchCount);
}

/* --- Zero-Trap GPU C ABI Passthrough Handlers --- */

static void ood_passthrough_vkCmdDispatch(void *cmd, uint32_t gx, uint32_t gy, uint32_t gz) {
    OOD_STAT_ADD(g_stat_vk_dispatches, 1);
    OOD_STAT_ADD(g_stat_vk_workgroups, (uint64_t)gx * (uint64_t)gy * (uint64_t)gz);
    g_host_vkCmdDispatch(cmd, gx, gy, gz);
}

static int ood_passthrough_vkQueueSubmit(void *queue, uint32_t submitCount, const void *pSubmits, uint64_t fence) {
    OOD_STAT_ADD(g_stat_vk_submits, (uint64_t)(submitCount ? submitCount : 1u));
    return g_host_vkQueueSubmit(queue, submitCount, pSubmits, fence);
}

static int ood_passthrough_vkQueueWaitIdle(void *queue) {
    OOD_STAT_ADD(g_stat_vk_waits, 1);
    return g_host_vkQueueWaitIdle(queue);
}

static int ood_passthrough_vkDeviceWaitIdle(void *dev) {
    OOD_STAT_ADD(g_stat_vk_waits, 1);
    return g_host_vkDeviceWaitIdle(dev);
}

static void *ood_passthrough_vkGetDeviceProcAddr(void *dev, const char *pName) {
    void *fn = g_host_vkGetDeviceProcAddr(dev, pName);
    if (!fn || !pName) return fn;
    if (ood_cstr_eq(pName, "vkCmdDispatch")) {
        if (!g_host_vkCmdDispatch) g_host_vkCmdDispatch = (host_vkCmdDispatch_fn)fn;
        return (void *)ood_passthrough_vkCmdDispatch;
    }
    if (ood_cstr_eq(pName, "vkQueueSubmit")) {
        if (!g_host_vkQueueSubmit) g_host_vkQueueSubmit = (host_vkQueueSubmit_fn)fn;
        return (void *)ood_passthrough_vkQueueSubmit;
    }
    if (ood_cstr_eq(pName, "vkQueueWaitIdle")) {
        if (!g_host_vkQueueWaitIdle) g_host_vkQueueWaitIdle = (host_vkQueueWaitIdle_fn)fn;
        return (void *)ood_passthrough_vkQueueWaitIdle;
    }
    if (ood_cstr_eq(pName, "vkDeviceWaitIdle")) {
        if (!g_host_vkDeviceWaitIdle) g_host_vkDeviceWaitIdle = (host_vkDeviceWaitIdle_fn)fn;
        return (void *)ood_passthrough_vkDeviceWaitIdle;
    }
    return fn;
}

static int ood_passthrough_cudaLaunchKernel(const void *func, ood_dim3_t gridDim, ood_dim3_t blockDim,
                                            void **args, size_t sharedMem, void *stream) {
    OOD_STAT_ADD(g_stat_cuda_launches, 1);
    return g_host_cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
}

static int ood_passthrough_cuLaunchKernel(void *f, uint32_t gx, uint32_t gy, uint32_t gz,
                                          uint32_t bx, uint32_t by, uint32_t bz,
                                          uint32_t smem, void *stream, void **params, void **extra) {
    OOD_STAT_ADD(g_stat_cuda_launches, 1);
    return g_host_cuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, stream, params, extra);
}

static int ood_passthrough_cudaStreamSync(void *stream) {
    OOD_STAT_ADD(g_stat_cuda_syncs, 1);
    if (g_fakegpu_n > 0 || !g_host_cudaStreamSync) return 0;
    return g_host_cudaStreamSync(stream);
}

static int ood_passthrough_cudaDeviceSync(void) {
    OOD_STAT_ADD(g_stat_cuda_syncs, 1);
    if (g_fakegpu_n > 0 || !g_host_cudaDeviceSync) return 0;
    return g_host_cudaDeviceSync();
}

static int ood_passthrough_cublasGemmBatchedEx(void *h, int ta, int tb, int m, int n, int k,
                                               const void *alpha, const void *const A[], int At, int lda,
                                               const void *const B[], int Bt, int ldb, const void *beta,
                                               void *const C[], int Ct, int ldc, int batch, int ct, int algo) {
    OOD_STAT_ADD(g_stat_cublas_gemms, (uint64_t)(batch > 0 ? batch : 1));
    if ((g_fakegpu_n > 0 || !g_host_cublasGemmBatchedEx) && At == 0 && Bt == 0 && Ct == 0 /* CUDA_R_32F */) {
        return ood_route_cublasSgemmBatched(h, ta, tb, m, n, k, (const float *)alpha,
                                            (const float *const *)A, lda,
                                            (const float *const *)B, ldb,
                                            (const float *)beta, (float *const *)C, ldc, batch);
    }
    return g_host_cublasGemmBatchedEx ? g_host_cublasGemmBatchedEx(h, ta, tb, m, n, k, alpha, A, At, lda, B, Bt, ldb, beta, C, Ct, ldc, batch, ct, algo) : 1;
}

static int ood_passthrough_clEnqueueNDRange(void *cq, void *kern, uint32_t dim,
                                            const size_t *goff, const size_t *gwork, const size_t *lwork,
                                            uint32_t nev, const void *wlist, void *ev) {
    OOD_STAT_ADD(g_stat_cl_enqueues, 1);
    return g_host_clEnqueueNDRange(cq, kern, dim, goff, gwork, lwork, nev, wlist, ev);
}

/* --- Engine Shell Process-Tree Chaining (execve / execv* / posix_spawn*) --- */

static bool ood_is_safe_dynamic_elf64(const char *path) {
    if (!path || !path[0] || !g_engine_self_path[0]) return false;
    if (ood_cstr_eq(path, g_engine_self_path)) return false;

    char rp[PATH_MAX];
    if (realpath(path, rp) != NULL && ood_cstr_eq(rp, g_engine_self_path)) return false;

    struct stat st;
    if (stat(path, &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    if (st.st_mode & (S_ISUID | S_ISGID)) return false; /* Never wrap SUID/SGID binaries */

    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    Elf64_Ehdr eh;
    ssize_t r = pread(fd, &eh, sizeof(eh), 0);
    if (r != (ssize_t)sizeof(eh) ||
        memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 ||
        eh.e_ident[EI_CLASS] != ELFCLASS64 ||
        eh.e_machine != OOD_ELF_MACHINE ||
        (eh.e_type != ET_DYN && eh.e_type != ET_EXEC) ||
        eh.e_phnum == 0 || eh.e_phnum > 64) {
        close(fd);
        return false;
    }

    bool has_interp = false;
    bool has_load   = false;
    Elf64_Phdr phs[64];
    size_t ph_sz = (size_t)eh.e_phnum * sizeof(Elf64_Phdr);
    if (eh.e_phentsize == sizeof(Elf64_Phdr) &&
        pread(fd, phs, ph_sz, (off_t)eh.e_phoff) == (ssize_t)ph_sz) {
        for (uint16_t i = 0; i < eh.e_phnum; i++) {
            if (phs[i].p_type == PT_INTERP) has_interp = true;
            else if (phs[i].p_type == PT_LOAD) has_load = true;
        }
    }
    close(fd);
    /* Wrap all safe ELF64 executables: dynamic, static-PIE, static libc/Go/Rust, and zero-libc AT_OOD_ABI */
    return has_interp || has_load;
}

static bool ood_parse_shebang(const char *path, char *interp, size_t icap, char *opt, size_t ocap) {
    interp[0] = '\0';
    opt[0] = '\0';
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    char hdr[256];
    ssize_t n = read(fd, hdr, sizeof(hdr) - 1);
    close(fd);
    if (n < 3 || hdr[0] != '#' || hdr[1] != '!') return false;
    hdr[n] = '\0';
    char *nl = strchr(hdr, '\n');
    if (nl) *nl = '\0';
    char *p = hdr + 2;
    while (*p == ' ' || *p == '\t') p++;
    size_t il = 0;
    while (*p && *p != ' ' && *p != '\t' && *p != '\r' && il + 1 < icap) interp[il++] = *p++;
    interp[il] = '\0';
    while (*p == ' ' || *p == '\t') p++;
    size_t ol = 0;
    while (*p && *p != '\r' && ol + 1 < ocap) opt[ol++] = *p++;
    while (ol > 0 && (opt[ol - 1] == ' ' || opt[ol - 1] == '\t')) ol--;
    opt[ol] = '\0';
    return interp[0] != '\0';
}

static bool ood_resolve_in_path(const char *file, char *out, size_t cap) {
    if (!file || !file[0]) return false;
    if (strchr(file, '/') != NULL) {
        snprintf(out, cap, "%s", file);
        return access(out, X_OK) == 0;
    }
    const char *path_env = getenv("PATH");
    if (!path_env) path_env = "/usr/local/bin:/usr/bin:/bin";
    const char *p = path_env;
    while (*p) {
        const char *colon = strchr(p, ':');
        size_t dlen = colon ? (size_t)(colon - p) : strlen(p);
        if (dlen == 0) {
            snprintf(out, cap, "./%s", file);
        } else if (dlen + 1 + strlen(file) < cap) {
            memcpy(out, p, dlen);
            out[dlen] = '/';
            strcpy(out + dlen + 1, file);
        } else {
            out[0] = '\0';
        }
        if (out[0] && access(out, X_OK) == 0) return true;
        if (!colon) break;
        p = colon + 1;
    }
    return false;
}

static int ood_build_wrapped_argv(const char *target_path, char *const orig_argv[],
                                  char **out_argv, int max_args,
                                  char *interp_buf, size_t icap, char *opt_buf, size_t ocap) {
    if (!g_shell_active || !g_engine_self_path[0]) return 0;

    bool is_elf = ood_is_safe_dynamic_elf64(target_path);
    bool is_shebang = false;
    if (!is_elf) {
        if (ood_parse_shebang(target_path, interp_buf, icap, opt_buf, ocap) &&
            ood_is_safe_dynamic_elf64(interp_buf)) {
            is_shebang = true;
        }
    }
    if (!is_elf && !is_shebang) return 0;

    int k = 0;
    out_argv[k++] = g_engine_self_path;
    if (g_loader_verbose) out_argv[k++] = (char *)"--verbose";
    if (g_loader_pin_smt) out_argv[k++] = (char *)"--pin";
    else out_argv[k++] = (char *)"--no-pin";
    static char fc_flag[32];
    static char fg_flag[32];
    static char th_flag[32];
    if (g_fakecpu_n > 0) { snprintf(fc_flag, sizeof(fc_flag), "--fakecpu=%u", g_fakecpu_n); out_argv[k++] = fc_flag; }
    if (g_fakegpu_n > 0) { snprintf(fg_flag, sizeof(fg_flag), "--fakegpu=%u", g_fakegpu_n); out_argv[k++] = fg_flag; }
    const char *env_th = getenv("OOD_ENGINE_THREADS");
    if (env_th && env_th[0]) { snprintf(th_flag, sizeof(th_flag), "--threads=%s", env_th); out_argv[k++] = th_flag; }
    const char *env_vk = getenv("OOD_VK_SANDBOX");
    if (env_vk && env_vk[0] == '1') out_argv[k++] = (char *)"--vk";
    if (g_gemm_mode == 1) out_argv[k++] = (char *)"--gemm=dual_i8";
    else if (g_gemm_mode == 2) out_argv[k++] = (char *)"--gemm=i8";
    else if (g_gemm_mode == 3) out_argv[k++] = (char *)"--gemm=q4";
    out_argv[k++] = (char *)"--";
    if (is_shebang) {
        out_argv[k++] = interp_buf;
        if (opt_buf[0] != '\0') out_argv[k++] = opt_buf;
        out_argv[k++] = (char *)target_path;
    } else {
        out_argv[k++] = (char *)target_path;
    }
    if (orig_argv && orig_argv[0]) {
        for (int i = 1; orig_argv[i] != NULL && k < max_args - 1; i++) {
            out_argv[k++] = orig_argv[i];
        }
    }
    out_argv[k] = NULL;
    return k;
}

static int ood_passthrough_execve(const char *pathname, char *const argv[], char *const envp[]) {
    char *new_argv[1024];
    char interp[256], opt[256];
    if (ood_build_wrapped_argv(pathname, argv, new_argv, 1024, interp, sizeof(interp), opt, sizeof(opt)) > 0) {
        return g_host_execve(g_engine_self_path, new_argv, envp);
    }
    return g_host_execve(pathname, argv, envp);
}

static int ood_passthrough_execv(const char *pathname, char *const argv[]) {
    char *new_argv[1024];
    char interp[256], opt[256];
    if (ood_build_wrapped_argv(pathname, argv, new_argv, 1024, interp, sizeof(interp), opt, sizeof(opt)) > 0) {
        return g_host_execv(g_engine_self_path, new_argv);
    }
    return g_host_execv(pathname, argv);
}

static int ood_passthrough_execvp(const char *file, char *const argv[]) {
    char resolved[PATH_MAX];
    char *new_argv[1024];
    char interp[256], opt[256];
    if (g_shell_active && ood_resolve_in_path(file, resolved, sizeof(resolved)) &&
        ood_build_wrapped_argv(resolved, argv, new_argv, 1024, interp, sizeof(interp), opt, sizeof(opt)) > 0) {
        return g_host_execvp(g_engine_self_path, new_argv);
    }
    return g_host_execvp(file, argv);
}

static int ood_passthrough_execvpe(const char *file, char *const argv[], char *const envp[]) {
    char resolved[PATH_MAX];
    char *new_argv[1024];
    char interp[256], opt[256];
    if (g_shell_active && ood_resolve_in_path(file, resolved, sizeof(resolved)) &&
        ood_build_wrapped_argv(resolved, argv, new_argv, 1024, interp, sizeof(interp), opt, sizeof(opt)) > 0) {
        return g_host_execvpe(g_engine_self_path, new_argv, envp);
    }
    return g_host_execvpe(file, argv, envp);
}

static int ood_passthrough_posix_spawn(pid_t *pid, const char *path, const void *fa, const void *attrp,
                                       char *const argv[], char *const envp[]) {
    char *new_argv[1024];
    char interp[256], opt[256];
    if (ood_build_wrapped_argv(path, argv, new_argv, 1024, interp, sizeof(interp), opt, sizeof(opt)) > 0) {
        return g_host_posix_spawn(pid, g_engine_self_path, fa, attrp, new_argv, envp);
    }
    return g_host_posix_spawn(pid, path, fa, attrp, argv, envp);
}

static int ood_passthrough_posix_spawnp(pid_t *pid, const char *file, const void *fa, const void *attrp,
                                        char *const argv[], char *const envp[]) {
    char resolved[PATH_MAX];
    char *new_argv[1024];
    char interp[256], opt[256];
    if (g_shell_active && ood_resolve_in_path(file, resolved, sizeof(resolved)) &&
        ood_build_wrapped_argv(resolved, argv, new_argv, 1024, interp, sizeof(interp), opt, sizeof(opt)) > 0) {
        return g_host_posix_spawnp(pid, g_engine_self_path, fa, attrp, new_argv, envp);
    }
    return g_host_posix_spawnp(pid, file, fa, attrp, argv, envp);
}

typedef struct {
    const char *name;
    void       *handler;
    void      **save_host_slot; /* If non-NULL, original host pointer is stored here for passthrough */
} ood_cabi_route_t;

static ood_cabi_route_t g_cabi_routes[] = {
    { "GOMP_parallel",                                (void *)GOMP_parallel, NULL },
    { "GOMP_barrier",                                 (void *)GOMP_barrier, NULL },
    { "GOMP_critical_start",                          (void *)GOMP_critical_start, NULL },
    { "GOMP_critical_end",                            (void *)GOMP_critical_end, NULL },
    { "GOMP_critical_name_start",                     (void *)GOMP_critical_name_start, NULL },
    { "GOMP_critical_name_end",                       (void *)GOMP_critical_name_end, NULL },
    { "GOMP_single_start",                            (void *)GOMP_single_start, NULL },
    { "omp_get_thread_num",                           (void *)omp_get_thread_num, NULL },
    { "omp_get_num_threads",                          (void *)omp_get_num_threads, NULL },
    { "omp_get_max_threads",                          (void *)omp_get_max_threads, NULL },
    { "omp_set_num_threads",                          (void *)omp_set_num_threads, NULL },
    { "omp_in_parallel",                              (void *)omp_in_parallel, NULL },
    { "GOMP_parallel_loop_static",                    (void *)GOMP_parallel_loop_static, NULL },
    { "GOMP_parallel_loop_dynamic",                   (void *)GOMP_parallel_loop_dynamic, NULL },
    { "GOMP_parallel_loop_nonmonotonic_dynamic",      (void *)GOMP_parallel_loop_nonmonotonic_dynamic, NULL },
    { "GOMP_parallel_loop_guided",                    (void *)GOMP_parallel_loop_guided, NULL },
    { "GOMP_parallel_loop_nonmonotonic_guided",       (void *)GOMP_parallel_loop_nonmonotonic_guided, NULL },
    { "GOMP_parallel_loop_runtime",                   (void *)GOMP_parallel_loop_runtime, NULL },
    { "GOMP_parallel_loop_maybe_nonmonotonic_runtime",(void *)GOMP_parallel_loop_maybe_nonmonotonic_runtime, NULL },
    { "GOMP_loop_static_start",                       (void *)GOMP_loop_static_start, NULL },
    { "GOMP_loop_static_next",                        (void *)GOMP_loop_static_next, NULL },
    { "GOMP_loop_dynamic_start",                      (void *)GOMP_loop_dynamic_start, NULL },
    { "GOMP_loop_dynamic_next",                       (void *)GOMP_loop_dynamic_next, NULL },
    { "GOMP_loop_nonmonotonic_dynamic_start",         (void *)GOMP_loop_nonmonotonic_dynamic_start, NULL },
    { "GOMP_loop_nonmonotonic_dynamic_next",          (void *)GOMP_loop_nonmonotonic_dynamic_next, NULL },
    { "GOMP_loop_guided_start",                       (void *)GOMP_loop_guided_start, NULL },
    { "GOMP_loop_guided_next",                        (void *)GOMP_loop_guided_next, NULL },
    { "GOMP_loop_nonmonotonic_guided_start",          (void *)GOMP_loop_nonmonotonic_guided_start, NULL },
    { "GOMP_loop_nonmonotonic_guided_next",           (void *)GOMP_loop_nonmonotonic_guided_next, NULL },
    { "GOMP_loop_runtime_start",                      (void *)GOMP_loop_runtime_start, NULL },
    { "GOMP_loop_runtime_next",                       (void *)GOMP_loop_runtime_next, NULL },
    { "GOMP_loop_maybe_nonmonotonic_runtime_start",   (void *)GOMP_loop_maybe_nonmonotonic_runtime_start, NULL },
    { "GOMP_loop_maybe_nonmonotonic_runtime_next",    (void *)GOMP_loop_maybe_nonmonotonic_runtime_next, NULL },
    { "GOMP_loop_end",                                (void *)GOMP_loop_end, NULL },
    { "GOMP_loop_end_nowait",                         (void *)GOMP_loop_end_nowait, NULL },
    /* Zero-trap Host-Passthrough & Dynamic-Linker Control Plane C ABI routes */
    { "pthread_setname_np",                           (void *)ood_passthrough_pthread_setname_np, (void **)&g_host_pthread_setname_np },
    { "readlink",                                     (void *)ood_passthrough_readlink,           (void **)&g_host_readlink },
    { "readlinkat",                                   (void *)ood_passthrough_readlinkat,         (void **)&g_host_readlinkat },
    { "__readlink_chk",                               (void *)ood_passthrough_readlink_chk,       (void **)&g_host_readlink_chk },
    { "__readlinkat_chk",                             (void *)ood_passthrough_readlinkat_chk,     (void **)&g_host_readlinkat_chk },
    { "realpath",                                     (void *)ood_passthrough_realpath,           (void **)&g_host_realpath },
    { "dlopen",                                       (void *)ood_passthrough_dlopen,             (void **)&g_host_dlopen },
    { "dlmopen",                                      (void *)ood_passthrough_dlmopen,            (void **)&g_host_dlmopen },
    { "dlsym",                                        (void *)ood_passthrough_dlsym,              (void **)&g_host_dlsym },
    { "dlvsym",                                       (void *)ood_passthrough_dlvsym,             (void **)&g_host_dlvsym },
    { "prctl",                                        (void *)ood_passthrough_prctl,                  (void **)&g_host_prctl },
    { "sysconf",                                      (void *)ood_passthrough_sysconf,                (void **)&g_host_sysconf },
    { "get_nprocs",                                   (void *)ood_passthrough_get_nprocs,             (void **)&g_host_get_nprocs },
    { "get_nprocs_conf",                              (void *)ood_passthrough_get_nprocs_conf,        (void **)&g_host_get_nprocs_conf },
    { "sched_getaffinity",                            (void *)ood_passthrough_sched_getaffinity,      (void **)&g_host_sched_getaffinity },
    { "pthread_getaffinity_np",                       (void *)ood_passthrough_pthread_getaffinity_np, (void **)&g_host_pthread_getaffinity_np },
    { "pthread_setaffinity_np",                       (void *)ood_passthrough_pthread_setaffinity_np, (void **)&g_host_pthread_setaffinity_np },
    { "__sched_cpucount",                             (void *)ood_passthrough_sched_cpucount,         (void **)&g_host_sched_cpucount },
    /* Zero-trap GPU C ABI routes (Vulkan / CUDA / cuBLAS / OpenCL) */
    { "vkCmdDispatch",                                (void *)ood_passthrough_vkCmdDispatch,      (void **)&g_host_vkCmdDispatch },
    { "vkQueueSubmit",                                (void *)ood_passthrough_vkQueueSubmit,      (void **)&g_host_vkQueueSubmit },
    { "vkQueueWaitIdle",                              (void *)ood_passthrough_vkQueueWaitIdle,    (void **)&g_host_vkQueueWaitIdle },
    { "vkDeviceWaitIdle",                             (void *)ood_passthrough_vkDeviceWaitIdle,   (void **)&g_host_vkDeviceWaitIdle },
    { "vkGetDeviceProcAddr",                          (void *)ood_passthrough_vkGetDeviceProcAddr,(void **)&g_host_vkGetDeviceProcAddr },
    { "cudaLaunchKernel",                             (void *)ood_passthrough_cudaLaunchKernel,   (void **)&g_host_cudaLaunchKernel },
    { "cuLaunchKernel",                               (void *)ood_passthrough_cuLaunchKernel,     (void **)&g_host_cuLaunchKernel },
    { "cudaStreamSynchronize",                        (void *)ood_passthrough_cudaStreamSync,     (void **)&g_host_cudaStreamSync },
    { "cudaDeviceSynchronize",                        (void *)ood_passthrough_cudaDeviceSync,     (void **)&g_host_cudaDeviceSync },
    { "cblas_sgemm",                                  (void *)ood_route_cblas_sgemm,              NULL },
    { "sgemm_",                                       (void *)ood_route_fortran_sgemm,            NULL },
    /* Fake GPU (--fakegpu=N) + Heterogeneous CUDA / cuBLAS C ABI routes */
    { "cudaGetDeviceCount",                           (void *)ood_route_cudaGetDeviceCount,       (void **)&g_host_cudaGetDeviceCount },
    { "cudaGetDevice",                                (void *)ood_route_cudaGetDevice,            (void **)&g_host_cudaGetDevice },
    { "cudaSetDevice",                                (void *)ood_route_cudaSetDevice,            (void **)&g_host_cudaSetDevice },
    { "cudaGetDeviceProperties",                      (void *)ood_route_cudaGetDeviceProperties,  (void **)&g_host_cudaGetDeviceProperties },
    { "cudaGetDeviceProperties_v2",                   (void *)ood_route_cudaGetDeviceProperties,  (void **)&g_host_cudaGetDeviceProperties },
    { "cudaDeviceGetAttribute",                       (void *)ood_route_cudaDeviceGetAttribute,   (void **)&g_host_cudaDeviceGetAttribute },
    { "cudaMalloc",                                   (void *)ood_route_cudaMalloc,               (void **)&g_host_cudaMalloc },
    { "cudaMallocHost",                               (void *)ood_route_cudaMalloc,               (void **)&g_host_cudaMalloc },
    { "cudaFree",                                     (void *)ood_route_cudaFree,                 (void **)&g_host_cudaFree },
    { "cudaFreeHost",                                 (void *)ood_route_cudaFree,                 (void **)&g_host_cudaFree },
    { "cudaMemcpy",                                   (void *)ood_route_cudaMemcpy,               (void **)&g_host_cudaMemcpy },
    { "cudaMemcpyAsync",                              (void *)ood_route_cudaMemcpyAsync,          (void **)&g_host_cudaMemcpyAsync },
    { "cudaMemset",                                   (void *)ood_route_cudaMemset,               (void **)&g_host_cudaMemset },
    { "cudaMemsetAsync",                              (void *)ood_route_cudaMemsetAsync,          (void **)&g_host_cudaMemsetAsync },
    { "cudaStreamCreate",                             (void *)ood_route_cudaStreamCreate,         (void **)&g_host_cudaStreamCreate },
    { "cudaStreamCreateWithFlags",                    (void *)ood_route_cudaStreamCreateWithFlags,(void **)&g_host_cudaStreamCreateFlags },
    { "cudaStreamDestroy",                            (void *)ood_route_cudaStreamDestroy,        (void **)&g_host_cudaStreamDestroy },
    { "cudaGetLastError",                             (void *)ood_route_cudaGetLastError,         (void **)&g_host_cudaGetLastError },
    { "cudaPeekAtLastError",                          (void *)ood_route_cudaGetLastError,         (void **)&g_host_cudaGetLastError },
    { "cublasCreate_v2",                              (void *)ood_route_cublasCreate,             (void **)&g_host_cublasCreate },
    { "cublasDestroy_v2",                             (void *)ood_route_cublasDestroy,            (void **)&g_host_cublasDestroy },
    { "cublasSetStream_v2",                           (void *)ood_route_cublasSetStream,          (void **)&g_host_cublasSetStream },
    { "cublasSgemm_v2",                               (void *)ood_route_cublasSgemm,              (void **)&g_host_cublasSgemm },
    { "cublasSgemm",                                  (void *)ood_route_cublasSgemm,              (void **)&g_host_cublasSgemm },
    { "cublasSgemmBatched",                           (void *)ood_route_cublasSgemmBatched,       (void **)&g_host_cublasSgemmBatched },
    { "cublasGemmBatchedEx",                          (void *)ood_passthrough_cublasGemmBatchedEx,(void **)&g_host_cublasGemmBatchedEx },
    { "clEnqueueNDRangeKernel",                       (void *)ood_passthrough_clEnqueueNDRange,   (void **)&g_host_clEnqueueNDRange },
    /* Engine Shell process-tree chaining routes */
    { "execve",                                       (void *)ood_passthrough_execve,             (void **)&g_host_execve },
    { "execv",                                        (void *)ood_passthrough_execv,              (void **)&g_host_execv },
    { "execvp",                                       (void *)ood_passthrough_execvp,             (void **)&g_host_execvp },
    { "execvpe",                                      (void *)ood_passthrough_execvpe,            (void **)&g_host_execvpe },
    { "posix_spawn",                                  (void *)ood_passthrough_posix_spawn,        (void **)&g_host_posix_spawn },
    { "posix_spawnp",                                 (void *)ood_passthrough_posix_spawnp,       (void **)&g_host_posix_spawnp },
    { NULL, NULL, NULL }
};

static ood_cabi_route_t *ood_lookup_cabi_route(const char *sym_name) {
    if (!sym_name || !sym_name[0]) return NULL;
    char c0 = sym_name[0];
    /* Fast O(1) first-char reject for the ~99% of ELF symbols not in g_cabi_routes */
    switch (c0) {
        case 'G': case 'o': case 'p': case 'r': case '_': case 'd':
        case 's': case 'g': case 'v': case 'c': case 'e':
            break;
        default:
            return NULL;
    }
    for (size_t i = 0; g_cabi_routes[i].name != NULL; i++) {
        if (g_cabi_routes[i].name[0] == c0 && ood_cstr_eq(sym_name, g_cabi_routes[i].name)) {
            return &g_cabi_routes[i];
        }
    }
    return NULL;
}

static void *ood_lookup_fakegpu_or_cabi_sym(const char *symbol) {
    if (!symbol) return NULL;
    ood_cabi_route_t *r = ood_lookup_cabi_route(symbol);
    return r ? r->handler : NULL;
}

static void ood_scan_exec_segment(const uint8_t *code, size_t len, ood_loaded_elf_t *info) {
    info->exec_bytes += len;
    for (size_t i = 0; i + 1 < len; i++) {
        if (code[i] == 0x0fu && code[i + 1] == 0x05u) {
            info->syscall_sites++;
        } else if (code[i] == 0xf0u) {
            info->lock_prefixes++;
        }
    }
}

static bool ood_is_system_runtime_so(const char *name) {
    if (!name || name[0] == '\0') return false;
    if (ood_cstr_has(name, "linux-vdso") || ood_cstr_has(name, "ld-linux") ||
        ood_cstr_has(name, "libc.so") || ood_cstr_has(name, "libm.so") ||
        ood_cstr_has(name, "libpthread.so") || ood_cstr_has(name, "libdl.so") ||
        ood_cstr_has(name, "libgomp.so") || ood_cstr_has(name, "libgcc_s.so") ||
        ood_cstr_has(name, "libstdc++.so") || ood_cstr_has(name, "libood_engine")) {
        return true;
    }
    return false;
}

static size_t ood_patch_rela_table(const Elf64_Rela *relas, size_t rela_sz,
                                   const Elf64_Sym *symtab, const char *strtab,
                                   uintptr_t load_bias) {
    size_t count = rela_sz / sizeof(Elf64_Rela);
    size_t patched = 0;
    for (size_t i = 0; i < count; i++) {
        uint32_t rtype = (uint32_t)ELF64_R_TYPE(relas[i].r_info);
        if (rtype != OOD_R_JUMP_SLOT && rtype != OOD_R_GLOB_DAT) continue;
        uint32_t sym_idx = (uint32_t)ELF64_R_SYM(relas[i].r_info);
        const char *name = strtab + symtab[sym_idx].st_name;
        ood_cabi_route_t *route = ood_lookup_cabi_route(name);
        if (!route) continue;

        uintptr_t slot_addr = load_bias + (uintptr_t)relas[i].r_offset;
        void *orig = *(void **)slot_addr;
        if (orig == route->handler) continue;

        if (route->save_host_slot) {
            if (!orig) continue;
            if (*(route->save_host_slot) == NULL) {
                *(route->save_host_slot) = orig;
            }
        }

        uintptr_t page_base = PAGE_DOWN(slot_addr);
        if (ood_sys_mprotect((void *)page_base, PAGE_SIZE_U64, PROT_READ | PROT_WRITE) == 0) {
            *(void **)slot_addr = route->handler;
            patched++;
        }
    }
    return patched;
}

static size_t ood_rewire_one_elf(const Elf64_Dyn *dyn, uintptr_t bias, struct r_debug **out_rdebug) {
    if (!dyn) return 0;
    const Elf64_Sym  *symtab = NULL;
    const char       *strtab = NULL;
    const Elf64_Rela *jmprel = NULL;
    size_t            pltrelsz = 0;
    const Elf64_Rela *rela   = NULL;
    size_t            relasz = 0;

    for (; dyn->d_tag != DT_NULL; dyn++) {
        uintptr_t ptr = (uintptr_t)dyn->d_un.d_ptr;
        if (dyn->d_tag == DT_DEBUG && out_rdebug && ptr != 0) {
            *out_rdebug = (struct r_debug *)ptr;
            continue;
        }
        if (ptr < bias) ptr += bias;
        switch (dyn->d_tag) {
            case DT_SYMTAB:   symtab   = (const Elf64_Sym *)ptr; break;
            case DT_STRTAB:   strtab   = (const char *)ptr; break;
            case DT_JMPREL:   jmprel   = (const Elf64_Rela *)ptr; break;
            case DT_PLTRELSZ: pltrelsz = (size_t)dyn->d_un.d_val; break;
            case DT_RELA:     rela     = (const Elf64_Rela *)ptr; break;
            case DT_RELASZ:   relasz   = (size_t)dyn->d_un.d_val; break;
            default: break;
        }
    }

    size_t patched = 0;
    if (symtab && strtab) {
        if (jmprel && pltrelsz > 0) patched += ood_patch_rela_table(jmprel, pltrelsz, symtab, strtab, bias);
        if (rela   && relasz   > 0) patched += ood_patch_rela_table(rela,   relasz,   symtab, strtab, bias);
    }
    return patched;
}

#define OOD_REWIRED_SET_CAP 512u
static const Elf64_Dyn *g_rewired_lds[OOD_REWIRED_SET_CAP];

static bool ood_rewired_set_contains_or_insert(const Elf64_Dyn *ld) {
    uintptr_t h = ((uintptr_t)ld >> 4) ^ ((uintptr_t)ld >> 13);
    uint32_t mask = OOD_REWIRED_SET_CAP - 1u;
    for (uint32_t probe = 0; probe < OOD_REWIRED_SET_CAP; probe++) {
        uint32_t idx = (uint32_t)(h + probe) & mask;
        if (g_rewired_lds[idx] == ld) return true;
        if (g_rewired_lds[idx] == NULL) {
            g_rewired_lds[idx] = ld;
            return false;
        }
    }
    return false;
}

static size_t ood_rewire_all_objects_locked(size_t *out_objs) {
    size_t total_slots = 0;
    size_t objects_patched = 0;
    if (!g_rdebug || !g_rdebug->r_map) {
        if (out_objs) *out_objs = 0;
        return 0;
    }
    for (struct link_map *lm = g_rdebug->r_map->l_next; lm != NULL; lm = lm->l_next) {
        if (!lm->l_ld || ood_is_system_runtime_so(lm->l_name)) continue;
        if (ood_rewired_set_contains_or_insert(lm->l_ld)) continue;
        size_t p = ood_rewire_one_elf(lm->l_ld, (uintptr_t)lm->l_addr, NULL);
        if (p > 0) {
            total_slots += p;
            objects_patched++;
        }
    }
    if (out_objs) *out_objs = objects_patched;
    return total_slots;
}

void __attribute__((used)) ood_rewire_target_got(void) {
    if (!g_active_target.dynamic_addr) return;

    struct r_debug *rdbg = NULL;
    size_t main_slots = ood_rewire_one_elf((const Elf64_Dyn *)g_active_target.dynamic_addr,
                                           g_active_target.load_bias, &rdbg);
    g_rdebug = rdbg;

    size_t so_objs = 0;
    size_t so_slots = ood_rewire_all_objects_locked(&so_objs);
    size_t total_slots = main_slots + so_slots;
    size_t total_objs  = (main_slots > 0 ? 1u : 0u) + so_objs;

    if (g_loader_verbose) {
        char buf[220];
        size_t p = 0;
        p = ood_fmt_str(buf, sizeof(buf), p, "[libood_loader] fallback dual-ld C ABI takeover: ");
        p = ood_fmt_u64(buf, sizeof(buf), p, (uint64_t)total_slots);
        p = ood_fmt_str(buf, sizeof(buf), p, " GOT slots across ");
        p = ood_fmt_u64(buf, sizeof(buf), p, (uint64_t)total_objs);
        p = ood_fmt_str(buf, sizeof(buf), p, " ELF object(s) rewired\n");
        (void)ood_sys_write(2, buf, p);
    }
}

#if defined(__x86_64__)
__attribute__((naked))
void ood_post_reloc_trampoline(void) {
    __asm__ __volatile__(
        "pushq %rdx\n\t"
        "subq  $8, %rsp\n\t"
        "call  ood_rewire_target_got\n\t"
        "addq  $8, %rsp\n\t"
        "popq  %rdx\n\t"
        "movq  g_real_target_entry(%rip), %rax\n\t"
        "jmp   *%rax\n\t"
    );
}
#elif defined(__aarch64__)
static uintptr_t __attribute__((used)) ood_get_real_target_entry_arm64(void) {
    return g_real_target_entry;
}
extern void ood_post_reloc_trampoline(void);
__asm__(
    ".globl ood_post_reloc_trampoline\n"
    ".type ood_post_reloc_trampoline, %function\n"
    "ood_post_reloc_trampoline:\n"
    "  stp x0, xzr, [sp, #-16]!\n"
    "  bl  ood_rewire_target_got\n"
    "  bl  ood_get_real_target_entry_arm64\n"
    "  mov x16, x0\n"
    "  ldp x0, xzr, [sp], #16\n"
    "  br  x16\n"
    ".size ood_post_reloc_trampoline, .-ood_post_reloc_trampoline\n"
);
#endif

/* =========================================================================
 * Single-Linker Runtime Entry (__libc_start_main replacement on libc #1)
 * ========================================================================= */

typedef void (*ood_init_fn_t)(void);

static int ood_libc_start_main(int (*main_fn)(int, char **, char **),
                               int argc, char **argv,
                               void (*init)(void), void (*fini)(void),
                               void (*rtld_fini)(void), void *stack_end) {
    (void)rtld_fini;
    (void)stack_end;

    /* Run target DT_INIT and DT_INIT_ARRAY constructors */
    if (g_active_target.init_fn) {
        ((ood_init_fn_t)g_active_target.init_fn)();
    }
    if (g_active_target.init_array && g_active_target.init_arraysz >= sizeof(void *)) {
        ood_init_fn_t *arr = (ood_init_fn_t *)g_active_target.init_array;
        size_t n = g_active_target.init_arraysz / sizeof(void *);
        for (size_t i = 0; i < n; i++) {
            if (arr[i] && (uintptr_t)arr[i] != (uintptr_t)-1) arr[i]();
        }
    }
    if (init) init();

    if (argc > 0 && argv && argv[0]) {
        program_invocation_name = argv[0];
        char *sl = strrchr(argv[0], '/');
        program_invocation_short_name = sl ? (sl + 1) : argv[0];
    }
    int rc = main_fn(argc, argv, environ);

    /* Run target DT_FINI_ARRAY (reverse) and DT_FINI destructors */
    if (fini) fini();
    if (g_active_target.fini_array && g_active_target.fini_arraysz >= sizeof(void *)) {
        ood_init_fn_t *arr = (ood_init_fn_t *)g_active_target.fini_array;
        size_t n = g_active_target.fini_arraysz / sizeof(void *);
        for (size_t i = n; i > 0; i--) {
            if (arr[i - 1] && (uintptr_t)arr[i - 1] != (uintptr_t)-1) arr[i - 1]();
        }
    }
    if (g_active_target.fini_fn) {
        ((ood_init_fn_t)g_active_target.fini_fn)();
    }

    if (g_loader_verbose) {
        uint64_t vkd = atomic_load_explicit(&g_stat_vk_dispatches, memory_order_relaxed);
        uint64_t vkw = atomic_load_explicit(&g_stat_vk_workgroups, memory_order_relaxed);
        uint64_t vks = atomic_load_explicit(&g_stat_vk_submits, memory_order_relaxed);
        uint64_t vkwai = atomic_load_explicit(&g_stat_vk_waits, memory_order_relaxed);
        uint64_t cl = atomic_load_explicit(&g_stat_cl_enqueues, memory_order_relaxed);
        uint64_t cu = atomic_load_explicit(&g_stat_cuda_launches, memory_order_relaxed);
        uint64_t dl = atomic_load_explicit(&g_stat_dlopen_rewires, memory_order_relaxed);
        uint64_t fq = atomic_load_explicit(&g_stat_fakecpu_queries, memory_order_relaxed);
        uint64_t gm = atomic_load_explicit(&g_stat_gemm_calls, memory_order_relaxed);
        uint64_t gmd = atomic_load_explicit(&g_stat_gemm_dual_i8, memory_order_relaxed);
        uint64_t fgo = atomic_load_explicit(&g_stat_fakegpu_ops, memory_order_relaxed);
        uint64_t cbg = atomic_load_explicit(&g_stat_cublas_gemms, memory_order_relaxed);
        fprintf(stderr,
                "[libood_linker] exit telemetry | vk_dispatch=%llu (wg=%llu) | vk_submit=%llu | vk_wait=%llu | fakecpu_q=%llu | fakegpu_ops=%llu | gemm_calls=%llu (dual_i8=%llu) | cublas_gemms=%llu | cl_enqueue=%llu | cuda_launch=%llu | dlopen_rewires=%llu\n",
                (unsigned long long)vkd, (unsigned long long)vkw,
                (unsigned long long)vks, (unsigned long long)vkwai, (unsigned long long)fq,
                (unsigned long long)fgo, (unsigned long long)gm, (unsigned long long)gmd, (unsigned long long)cbg,
                (unsigned long long)cl, (unsigned long long)cu,
                (unsigned long long)dl);
        fflush(stderr);
    }
    exit(rc);
}

/* =========================================================================
 * Pre-Jump ELF64 Mapping & $ORIGIN DT_RUNPATH/DT_RPATH Expansion
 * ========================================================================= */

static void ood_extract_expanded_runpath(const ood_loaded_elf_t *elf, const char *origin_dir,
                                         char *out_buf, size_t out_cap) {
    out_buf[0] = '\0';
    if (!elf->dynamic_addr || !origin_dir || !origin_dir[0]) return;

    const Elf64_Dyn *dyn = (const Elf64_Dyn *)elf->dynamic_addr;
    const char *strtab = NULL;
    uint64_t runpath_off = UINT64_MAX;
    uint64_t rpath_off   = UINT64_MAX;

    for (; dyn->d_tag != DT_NULL; dyn++) {
        if (dyn->d_tag == DT_STRTAB) {
            uintptr_t ptr = (uintptr_t)dyn->d_un.d_ptr;
            if (ptr < elf->load_bias) ptr += elf->load_bias;
            strtab = (const char *)ptr;
        } else if (dyn->d_tag == DT_RUNPATH) {
            runpath_off = dyn->d_un.d_val;
        } else if (dyn->d_tag == DT_RPATH) {
            rpath_off = dyn->d_un.d_val;
        }
    }

    if (!strtab) return;
    const char *raw = (runpath_off != UINT64_MAX) ? (strtab + runpath_off) :
                      (rpath_off   != UINT64_MAX) ? (strtab + rpath_off) : NULL;
    if (!raw || !raw[0]) return;

    size_t pos = 0;
    for (size_t i = 0; raw[i] && pos + 1 < out_cap; ) {
        if (strncmp(&raw[i], "$ORIGIN", 7) == 0 &&
            (raw[i + 7] == '/' || raw[i + 7] == ':' || raw[i + 7] == '\0')) {
            pos = ood_fmt_str(out_buf, out_cap, pos, origin_dir);
            i += 7;
        } else if (strncmp(&raw[i], "${ORIGIN}", 9) == 0) {
            pos = ood_fmt_str(out_buf, out_cap, pos, origin_dir);
            i += 9;
        } else {
            out_buf[pos++] = raw[i++];
        }
    }
    out_buf[pos] = '\0';
}

static int ood_map_elf_image(const char *path, ood_loaded_elf_t *out, bool scan_exec, bool keep_writable) {
    memset(out, 0, sizeof(*out));
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror("ood_elf_loader: open");
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        perror("ood_elf_loader: fstat");
        close(fd);
        return -1;
    }

    Elf64_Ehdr ehdr;
    if (pread(fd, &ehdr, sizeof(ehdr), 0) != (ssize_t)sizeof(ehdr)) {
        fprintf(stderr, "ood_elf_loader: short read on ELF header\n");
        close(fd);
        return -1;
    }
    if (memcmp(ehdr.e_ident, ELFMAG, SELFMAG) != 0 ||
        ehdr.e_ident[EI_CLASS] != ELFCLASS64 ||
        ehdr.e_machine != OOD_ELF_MACHINE ||
        ehdr.e_phnum == 0 ||
        ehdr.e_phentsize != sizeof(Elf64_Phdr)) {
        fprintf(stderr, "ood_elf_loader: unsupported ELF format (%s)\n", path);
        close(fd);
        return -1;
    }

    size_t phdr_sz = (size_t)ehdr.e_phnum * sizeof(Elf64_Phdr);
    Elf64_Phdr *phdrs = (Elf64_Phdr *)malloc(phdr_sz);
    if (!phdrs) { close(fd); return -1; }
    if (pread(fd, phdrs, phdr_sz, (off_t)ehdr.e_phoff) != (ssize_t)phdr_sz) {
        fprintf(stderr, "ood_elf_loader: short read on program headers\n");
        free(phdrs); close(fd); return -1;
    }

    uint64_t min_va = UINT64_MAX;
    uint64_t max_va = 0;
    uint64_t dyn_va = 0;
    uint64_t relro_va = 0;
    size_t   relro_sz = 0;
    for (uint16_t i = 0; i < ehdr.e_phnum; i++) {
        if (phdrs[i].p_type == PT_LOAD) {
            if (phdrs[i].p_filesz > phdrs[i].p_memsz ||
                phdrs[i].p_vaddr + phdrs[i].p_memsz < phdrs[i].p_vaddr) {
                fprintf(stderr, "ood_elf_loader: malformed PT_LOAD segment in %s\n", path);
                free(phdrs); close(fd); return -1;
            }
            uint64_t seg_lo = PAGE_DOWN(phdrs[i].p_vaddr);
            uint64_t seg_hi = PAGE_UP(phdrs[i].p_vaddr + phdrs[i].p_memsz);
            if (seg_hi < seg_lo) {
                free(phdrs); close(fd); return -1;
            }
            if (seg_lo < min_va) min_va = seg_lo;
            if (seg_hi > max_va) max_va = seg_hi;
        } else if (phdrs[i].p_type == PT_DYNAMIC) {
            dyn_va = phdrs[i].p_vaddr;
        } else if (phdrs[i].p_type == PT_TLS && phdrs[i].p_memsz > 0) {
            out->has_tls = true;
        } else if (phdrs[i].p_type == PT_GNU_RELRO && phdrs[i].p_memsz > 0) {
            relro_va = phdrs[i].p_vaddr;
            relro_sz = (size_t)phdrs[i].p_memsz;
        } else if (phdrs[i].p_type == PT_INTERP && phdrs[i].p_filesz < sizeof(out->interp_path)) {
            ssize_t r = pread(fd, out->interp_path, phdrs[i].p_filesz, (off_t)phdrs[i].p_offset);
            if (r > 0) {
                out->interp_path[r] = '\0';
                out->has_interp = true;
            }
        } else if (phdrs[i].p_type == PT_NOTE && phdrs[i].p_filesz > 0 && phdrs[i].p_filesz <= 65536u) {
            uint8_t *nbuf = (uint8_t *)malloc((size_t)phdrs[i].p_filesz);
            if (nbuf) {
                if (pread(fd, nbuf, (size_t)phdrs[i].p_filesz, (off_t)phdrs[i].p_offset) == (ssize_t)phdrs[i].p_filesz) {
                    ood_voxc_note_t vnote;
                    if (ood_parse_voxc_note(nbuf, (size_t)phdrs[i].p_filesz, &vnote)) {
                        out->has_voxc_note    = true;
                        out->voxc_proof_flags = vnote.proof_flags;
                        out->voxc_comp_hint   = vnote.static_comp_hint;
                    }
                }
                free(nbuf);
            }
        }
    }

    if (min_va == UINT64_MAX || max_va <= min_va) {
        fprintf(stderr, "ood_elf_loader: no PT_LOAD segments in %s\n", path);
        free(phdrs); close(fd); return -1;
    }

#ifdef MAP_FIXED_NOREPLACE
    int fixed_flag = MAP_FIXED_NOREPLACE;
#else
    int fixed_flag = MAP_FIXED;
#endif
    uintptr_t load_bias = 0;
    void *base_mem = NULL;
    size_t total_span = (size_t)(max_va - min_va);
    if (ehdr.e_type == ET_DYN) {
        base_mem = mmap(NULL, total_span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base_mem == MAP_FAILED) {
            perror("ood_elf_loader: mmap reservation");
            free(phdrs); close(fd); return -1;
        }
        load_bias = (uintptr_t)base_mem - (uintptr_t)min_va;
    }

    uint64_t mapped_lo[64];
    uint64_t mapped_hi[64];
    size_t   mapped_cnt = 0;

    uintptr_t phdr_in_mem = 0;
    for (uint16_t i = 0; i < ehdr.e_phnum; i++) {
        if (phdrs[i].p_type != PT_LOAD) continue;

        uint64_t seg_va_lo  = PAGE_DOWN(phdrs[i].p_vaddr);
        uint64_t seg_va_hi  = PAGE_UP(phdrs[i].p_vaddr + phdrs[i].p_memsz);
        size_t   seg_map_sz = (size_t)(seg_va_hi - seg_va_lo);
        void    *seg_addr   = (void *)(load_bias + (uintptr_t)seg_va_lo);

        if (ehdr.e_type == ET_EXEC) {
            /* Map each PT_LOAD segment independently without reserving sparse gaps */
            uint64_t cur = seg_va_lo;
            while (cur < seg_va_hi) {
                uint64_t next_end = seg_va_hi;
                bool already_mapped = false;
                for (size_t m = 0; m < mapped_cnt; m++) {
                    if (cur >= mapped_lo[m] && cur < mapped_hi[m]) {
                        cur = mapped_hi[m];
                        already_mapped = true;
                        break;
                    }
                    if (mapped_lo[m] > cur && mapped_lo[m] < next_end) {
                        next_end = mapped_lo[m];
                    }
                }
                if (already_mapped) continue;
                size_t chunk_sz = (size_t)(next_end - cur);
                void *chunk_addr = (void *)(uintptr_t)cur;
                if (mmap(chunk_addr, chunk_sz, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | fixed_flag, -1, 0) == MAP_FAILED) {
                    perror("ood_elf_loader: mmap ET_EXEC segment");
                    for (size_t m = 0; m < mapped_cnt; m++) {
                        (void)munmap((void *)(uintptr_t)mapped_lo[m], (size_t)(mapped_hi[m] - mapped_lo[m]));
                    }
                    free(phdrs); close(fd); return -1;
                }
#ifdef MADV_HUGEPAGE
                if (chunk_sz >= (2u * 1024u * 1024u)) {
                    (void)madvise(chunk_addr, chunk_sz, MADV_HUGEPAGE);
                }
#endif
                if (mapped_cnt < 64) {
                    mapped_lo[mapped_cnt] = cur;
                    mapped_hi[mapped_cnt] = next_end;
                    mapped_cnt++;
                }
                cur = next_end;
            }
            if (mprotect(seg_addr, seg_map_sz, PROT_READ | PROT_WRITE) != 0) {
                perror("ood_elf_loader: mprotect ET_EXEC segment RW");
                for (size_t m = 0; m < mapped_cnt; m++) {
                    (void)munmap((void *)(uintptr_t)mapped_lo[m], (size_t)(mapped_hi[m] - mapped_lo[m]));
                }
                free(phdrs); close(fd); return -1;
            }
        } else {
            /* Enable RW on the reserved ET_DYN span without MAP_FIXED zeroing overlapping 4KB pages */
            if (mprotect(seg_addr, seg_map_sz, PROT_READ | PROT_WRITE) != 0) {
                perror("ood_elf_loader: mprotect ET_DYN segment RW");
                (void)munmap(base_mem, total_span);
                free(phdrs); close(fd); return -1;
            }
#ifdef MADV_HUGEPAGE
            if (seg_map_sz >= (2u * 1024u * 1024u)) {
                (void)madvise(seg_addr, seg_map_sz, MADV_HUGEPAGE);
            }
#endif
        }

        if (phdrs[i].p_filesz > 0) {
            uint8_t *dst = (uint8_t *)(load_bias + (uintptr_t)phdrs[i].p_vaddr);
            size_t left = (size_t)phdrs[i].p_filesz;
            off_t off = (off_t)phdrs[i].p_offset;
            while (left > 0) {
                ssize_t n = pread(fd, dst, left, off);
                if (n <= 0) {
                    fprintf(stderr, "ood_elf_loader: short pread on segment %u\n", i);
                    if (ehdr.e_type == ET_DYN && base_mem) {
                        (void)munmap(base_mem, total_span);
                    } else {
                        for (size_t m = 0; m < mapped_cnt; m++) {
                            (void)munmap((void *)(uintptr_t)mapped_lo[m], (size_t)(mapped_hi[m] - mapped_lo[m]));
                        }
                    }
                    free(phdrs); close(fd); return -1;
                }
                dst  += (size_t)n;
                off  += n;
                left -= (size_t)n;
            }
        }

        if (phdrs[i].p_offset <= ehdr.e_phoff &&
            ehdr.e_phoff < phdrs[i].p_offset + phdrs[i].p_filesz) {
            phdr_in_mem = load_bias + (uintptr_t)phdrs[i].p_vaddr + (uintptr_t)(ehdr.e_phoff - phdrs[i].p_offset);
        }

        if (scan_exec && (phdrs[i].p_flags & PF_X) && phdrs[i].p_filesz > 0) {
            ood_scan_exec_segment((const uint8_t *)(load_bias + (uintptr_t)phdrs[i].p_vaddr),
                                  (size_t)phdrs[i].p_filesz, out);
        }
    }

    /* Pass 2: apply final segment permissions after all PT_LOAD data is copied */
    for (uint16_t i = 0; i < ehdr.e_phnum; i++) {
        if (phdrs[i].p_type != PT_LOAD || phdrs[i].p_memsz == 0) continue;
        uint64_t seg_va_lo  = PAGE_DOWN(phdrs[i].p_vaddr);
        uint64_t seg_va_hi  = PAGE_UP(phdrs[i].p_vaddr + phdrs[i].p_memsz);
        size_t   seg_map_sz = (size_t)(seg_va_hi - seg_va_lo);
        void    *seg_addr   = (void *)(load_bias + (uintptr_t)seg_va_lo);
        int prot = 0;
        if (phdrs[i].p_flags & PF_R) prot |= PROT_READ;
        if ((phdrs[i].p_flags & PF_W) || keep_writable) prot |= PROT_WRITE;
        if (phdrs[i].p_flags & PF_X) prot |= PROT_EXEC;
        for (uint16_t j = 0; j < ehdr.e_phnum; j++) {
            if (j == i || phdrs[j].p_type != PT_LOAD || phdrs[j].p_memsz == 0) continue;
            uint64_t jlo = PAGE_DOWN(phdrs[j].p_vaddr);
            uint64_t jhi = PAGE_UP(phdrs[j].p_vaddr + phdrs[j].p_memsz);
            if (jlo < seg_va_hi && jhi > seg_va_lo) {
                if (phdrs[j].p_flags & PF_R) prot |= PROT_READ;
                if ((phdrs[j].p_flags & PF_W) || keep_writable) prot |= PROT_WRITE;
                if (phdrs[j].p_flags & PF_X) prot |= PROT_EXEC;
            }
        }
        if (mprotect(seg_addr, seg_map_sz, prot) != 0) {
            perror("ood_elf_loader: mprotect");
            if (ehdr.e_type == ET_DYN && base_mem) {
                (void)munmap(base_mem, total_span);
            } else {
                for (size_t m = 0; m < mapped_cnt; m++) {
                    (void)munmap((void *)(uintptr_t)mapped_lo[m], (size_t)(mapped_hi[m] - mapped_lo[m]));
                }
            }
            free(phdrs); close(fd); return -1;
        }
    }

    out->load_bias    = load_bias;
    out->entry        = load_bias + (uintptr_t)ehdr.e_entry;
    out->phdr_addr    = phdr_in_mem ? phdr_in_mem : (load_bias + (uintptr_t)min_va + (uintptr_t)ehdr.e_phoff);
    out->dynamic_addr = dyn_va ? (load_bias + (uintptr_t)dyn_va) : 0;
    out->relro_addr   = relro_va ? (load_bias + (uintptr_t)relro_va) : 0;
    out->relro_size   = relro_sz;
    out->phent        = ehdr.e_phentsize;
    out->phnum        = ehdr.e_phnum;

    free(phdrs);
    close(fd);
    return 0;
}

/* =========================================================================
 * Single-Linker Direct ELF64 Relocator (Replaces ld-linux #2 Completely!)
 * ========================================================================= */

static void ood_seed_host_passthroughs_single_libc(void) {
    for (size_t i = 0; g_cabi_routes[i].name != NULL; i++) {
        if (g_cabi_routes[i].save_host_slot && *(g_cabi_routes[i].save_host_slot) == NULL) {
            void *sym = dlsym(RTLD_DEFAULT, g_cabi_routes[i].name);
            if (sym && sym != g_cabi_routes[i].handler) {
                *(g_cabi_routes[i].save_host_slot) = sym;
            }
        }
    }
}

static void *ood_dlopen_with_runpath(const char *soname, const char *runpath) {
    if (runpath && runpath[0] != '\0' && strchr(soname, '/') == NULL) {
        const char *p = runpath;
        while (*p) {
            const char *colon = strchr(p, ':');
            size_t dlen = colon ? (size_t)(colon - p) : strlen(p);
            if (dlen > 0 && dlen + 1 + strlen(soname) < PATH_MAX) {
                char cand[PATH_MAX];
                memcpy(cand, p, dlen);
                cand[dlen] = '/';
                strcpy(cand + dlen + 1, soname);
                if (access(cand, R_OK) == 0) {
                    void *h = dlopen(cand, RTLD_LAZY | RTLD_GLOBAL);
                    if (h) return h;
                }
            }
            if (!colon) break;
            p = colon + 1;
        }
    }
    return dlopen(soname, RTLD_LAZY | RTLD_GLOBAL);
}

static void *ood_single_linker_resolve(const char *name, const Elf64_Sym *sym, uintptr_t bias,
                                       size_t *out_routed) {
    if (ood_cstr_eq(name, "__libc_start_main")) {
        if (out_routed) (*out_routed)++;
        return (void *)ood_libc_start_main;
    }
    ood_cabi_route_t *route = ood_lookup_cabi_route(name);
    if (route) {
        if (out_routed) (*out_routed)++;
        return route->handler;
    }
    if (sym->st_shndx != SHN_UNDEF) {
        return (void *)(bias + (uintptr_t)sym->st_value);
    }
    void *host = dlsym(RTLD_DEFAULT, name);
    return host;
}

static int ood_apply_direct_relas(const Elf64_Rela *relas, size_t rela_sz,
                                  const Elf64_Sym *symtab, const char *strtab,
                                  uintptr_t bias, size_t *out_total, size_t *out_routed) {
    size_t count = rela_sz / sizeof(Elf64_Rela);
    for (size_t i = 0; i < count; i++) {
        uint32_t rtype   = (uint32_t)ELF64_R_TYPE(relas[i].r_info);
        uint32_t sym_idx = (uint32_t)ELF64_R_SYM(relas[i].r_info);
        uintptr_t slot   = bias + (uintptr_t)relas[i].r_offset;

        switch (rtype) {
            case OOD_R_NONE:
                break;
            case OOD_R_RELATIVE:
                *(uint64_t *)slot = (uint64_t)(bias + (uintptr_t)relas[i].r_addend);
                (*out_total)++;
                break;
            case OOD_R_IRELATIVE: {
                uintptr_t (*resolver)(void) = (uintptr_t (*)(void))(bias + (uintptr_t)relas[i].r_addend);
                *(uint64_t *)slot = (uint64_t)resolver();
                (*out_total)++;
                break;
            }
            case OOD_R_GLOB_DAT:
            case OOD_R_JUMP_SLOT:
            case OOD_R_ABS64: {
                const Elf64_Sym *sym = &symtab[sym_idx];
                const char *name = strtab + sym->st_name;
                void *addr = ood_single_linker_resolve(name, sym, bias, out_routed);
                if (!addr && ELF64_ST_BIND(sym->st_info) != STB_WEAK) {
                    fprintf(stderr, "ood_linker: unresolved symbol: %s\n", name);
                    return -1;
                }
                uint64_t val = (uint64_t)(uintptr_t)addr;
                if (rtype == OOD_R_ABS64) val += (uint64_t)relas[i].r_addend;
                *(uint64_t *)slot = val;
                (*out_total)++;
                break;
            }
            case OOD_R_COPY: {
                const Elf64_Sym *sym = &symtab[sym_idx];
                const char *name = strtab + sym->st_name;
                void *src = dlsym(RTLD_DEFAULT, name);
                if (!src && ELF64_ST_BIND(sym->st_info) != STB_WEAK) {
                    fprintf(stderr, "ood_linker: unresolved COPY symbol: %s\n", name);
                    return -1;
                }
                if (src && sym->st_size > 0) {
                    memcpy((void *)slot, src, (size_t)sym->st_size);
                }
                (*out_total)++;
                break;
            }
            default:
                fprintf(stderr, "ood_linker: unsupported reloc type %u\n", rtype);
                return -1;
        }
    }
    return 0;
}

static int ood_single_linker_bootstrap(ood_loaded_elf_t *elf, const char *expanded_runpath,
                                       size_t *out_deps, size_t *out_relocs,
                                       size_t *out_routed, size_t *out_so_slots, size_t *out_so_objs) {
    if (!elf->dynamic_addr) return 0;

    ood_seed_host_passthroughs_single_libc();
    g_rdebug = &_r_debug;

    const Elf64_Dyn  *dyn      = (const Elf64_Dyn *)elf->dynamic_addr;
    const Elf64_Sym  *symtab   = NULL;
    const char       *strtab   = NULL;
    const Elf64_Rela *jmprel   = NULL;
    size_t            pltrelsz = 0;
    const Elf64_Rela *rela     = NULL;
    size_t            relasz   = 0;

    for (const Elf64_Dyn *d = dyn; d->d_tag != DT_NULL; d++) {
        uintptr_t ptr = (uintptr_t)d->d_un.d_ptr;
        if (ptr < elf->load_bias) ptr += elf->load_bias;
        switch (d->d_tag) {
            case DT_SYMTAB:      symtab          = (const Elf64_Sym *)ptr; break;
            case DT_STRTAB:      strtab          = (const char *)ptr; break;
            case DT_JMPREL:      jmprel          = (const Elf64_Rela *)ptr; break;
            case DT_PLTRELSZ:    pltrelsz        = (size_t)d->d_un.d_val; break;
            case DT_RELA:        rela            = (const Elf64_Rela *)ptr; break;
            case DT_RELASZ:      relasz          = (size_t)d->d_un.d_val; break;
            case DT_INIT:        elf->init_fn    = ptr; break;
            case DT_FINI:        elf->fini_fn    = ptr; break;
            case DT_INIT_ARRAY:  elf->init_array = ptr; break;
            case DT_INIT_ARRAYSZ:elf->init_arraysz = (size_t)d->d_un.d_val; break;
            case DT_FINI_ARRAY:  elf->fini_array = ptr; break;
            case DT_FINI_ARRAYSZ:elf->fini_arraysz = (size_t)d->d_un.d_val; break;
            default: break;
        }
    }

    if (!symtab || !strtab) return -1;

    /* 1. Load DT_NEEDED dependencies into the single resident libc #1 namespace */
    size_t deps_loaded = 0;
    for (const Elf64_Dyn *d = dyn; d->d_tag != DT_NULL; d++) {
        if (d->d_tag != DT_NEEDED) continue;
        const char *soname = strtab + d->d_un.d_val;
        /* Skip libgomp.so: our C ABI router satisfies all GOMP_* / omp_* natively */
        if (strstr(soname, "libgomp.so") != NULL) continue;
        void *h = ood_dlopen_with_runpath(soname, expanded_runpath);
        if (!h) {
            fprintf(stderr, "ood_linker: failed to load DT_NEEDED %s: %s\n", soname, dlerror());
            return -1;
        }
        deps_loaded++;
    }

    /* 2. Rewire all newly loaded non-system shared objects (e.g. libjli.so, user plugins) */
    size_t so_objs = 0;
    size_t so_slots = ood_rewire_all_objects_locked(&so_objs);

    /* 3. Directly relocate target binary — binding C ABI routes on the first pass! */
    size_t total_relocs = 0;
    size_t routed_relocs = 0;
    if (rela && relasz > 0) {
        if (ood_apply_direct_relas(rela, relasz, symtab, strtab, elf->load_bias,
                                   &total_relocs, &routed_relocs) != 0) return -1;
    }
    if (jmprel && pltrelsz > 0) {
        if (ood_apply_direct_relas(jmprel, pltrelsz, symtab, strtab, elf->load_bias,
                                   &total_relocs, &routed_relocs) != 0) return -1;
    }

    /* 4. Seal PT_GNU_RELRO read-only now that relocation is complete */
    if (elf->relro_addr && elf->relro_size > 0) {
        uintptr_t r_lo = PAGE_DOWN(elf->relro_addr);
        uintptr_t r_hi = PAGE_UP(elf->relro_addr + elf->relro_size);
        (void)mprotect((void *)r_lo, (size_t)(r_hi - r_lo), PROT_READ);
    }

    *out_deps     = deps_loaded;
    *out_relocs   = total_relocs;
    *out_routed   = routed_relocs;
    *out_so_slots = so_slots;
    *out_so_objs  = so_objs;
    return 0;
}

void __attribute__((noreturn)) ood_elf_load_and_jump(int target_argc, char **target_argv,
                                                     char **envp, int verbose) {
    const char *target_path = target_argv[0];

    /* Resolve canonical path for /proc/self/exe virtualization and $ORIGIN expansion */
    if (realpath(target_path, g_target_realpath) == NULL) {
        snprintf(g_target_realpath, sizeof(g_target_realpath), "%s", target_path);
    }
    g_target_realpath_len = strlen(g_target_realpath);
    snprintf(g_target_dir, sizeof(g_target_dir), "%s", g_target_realpath);
    char *slash = strrchr(g_target_dir, '/');
    if (slash) {
        if (slash == g_target_dir) g_target_dir[1] = '\0';
        else *slash = '\0';
    } else {
        snprintf(g_target_dir, sizeof(g_target_dir), ".");
    }

    long n_onln = sysconf(_SC_NPROCESSORS_ONLN);
    g_num_logical_cpus = (n_onln > 0) ? (int)n_onln : 1;
    const char *env_pin = getenv("OOD_ENGINE_PIN");
    g_loader_pin_smt = (env_pin && env_pin[0] == '1') ? 1 : 0;
    const char *env_fc = getenv("OOD_FAKE_CPU");
    if (env_fc && env_fc[0]) { int v = atoi(env_fc); if (v > 0) g_fakecpu_n = (uint32_t)v; }
    const char *env_fg = getenv("OOD_FAKE_GPU");
    if (env_fg && env_fg[0]) { int v = atoi(env_fg); if (v > 0) g_fakegpu_n = (uint32_t)v; }
    const char *env_gm = getenv("OOD_GEMM_MODE");
    if (env_gm && env_gm[0]) {
        if (ood_cstr_eq(env_gm, "dual_i8") || ood_cstr_eq(env_gm, "dual")) g_gemm_mode = 1;
        else if (ood_cstr_eq(env_gm, "i8") || ood_cstr_eq(env_gm, "vnni")) g_gemm_mode = 2;
        else if (ood_cstr_eq(env_gm, "q4") || ood_cstr_eq(env_gm, "q4_0") || ood_cstr_eq(env_gm, "int4")) g_gemm_mode = 3;
        else g_gemm_mode = 0;
    }
    const char *env_sh = getenv("OOD_SHELL_ACTIVE");
    const char *env_cl = getenv("OOD_CHAIN_LOADER");
    g_shell_active = ((env_sh && env_sh[0] == '1') || (env_cl && env_cl[0] == '1')) ? 1 : 0;
    const char *env_self = getenv("OOD_ENGINE_SELF");
    if (!env_self || !env_self[0]) env_self = getenv("OOD_ENGINE_SELF_PATH");
    if (env_self && env_self[0]) {
        snprintf(g_engine_self_path, sizeof(g_engine_self_path), "%s", env_self);
    } else {
        ssize_t sn = readlink("/proc/self/exe", g_engine_self_path, sizeof(g_engine_self_path) - 1);
        if (sn > 0) g_engine_self_path[sn] = '\0';
    }
    const char *env_dual = getenv("OOD_FORCE_DUAL_LD");
    bool force_dual_ld = (env_dual && env_dual[0] == '1');

    if (ood_map_elf_image(g_target_realpath, &g_active_target, verbose != 0, true) != 0) {
        _exit(127);
    }

    g_loader_verbose    = verbose;
    g_real_target_entry = g_active_target.entry;
    ood_abi_set_proof_flags(g_active_target.voxc_proof_flags);

    static char expanded_runpath[PATH_MAX * 2];
    ood_extract_expanded_runpath(&g_active_target, g_target_dir, expanded_runpath, sizeof(expanded_runpath));

    bool use_single_linker = (!g_active_target.has_tls && !force_dual_ld && g_active_target.has_interp);

    uintptr_t jump_entry = g_active_target.entry;
    uintptr_t at_base    = 0;
    uintptr_t at_entry   = g_active_target.entry;

    if (use_single_linker) {
        size_t deps = 0, relocs = 0, routed = 0, so_slots = 0, so_objs = 0;
        if (ood_single_linker_bootstrap(&g_active_target, expanded_runpath,
                                        &deps, &relocs, &routed, &so_slots, &so_objs) != 0) {
            _exit(127);
        }
        if (verbose) {
            fprintf(stderr,
                    "[libood_linker] SINGLE-LINKER direct ELF64 load (ZERO ld-linux #2, ZERO dual-libc)\n"
                    "  pid=%d | target=%s | realpath=%s\n"
                    "  load_bias=0x%lx | entry=0x%lx | smt_cpus=%d | pin_smt=%d\n"
                    "  pre-PROT_EXEC scan: exec_bytes=%zu | syscall_sites=%zu | lock_prefixes=%zu\n"
                    "  relocator: deps=%zu | relocs=%zu (C ABI direct-bound=%zu) | .so GOT rewired=%zu across %zu obj(s)\n",
                    (int)getpid(), target_path, g_target_realpath,
                    (unsigned long)g_active_target.load_bias,
                    (unsigned long)g_active_target.entry,
                    g_num_logical_cpus, g_loader_pin_smt,
                    g_active_target.exec_bytes, g_active_target.syscall_sites, g_active_target.lock_prefixes,
                    deps, relocs, routed, so_slots, so_objs);
            if (expanded_runpath[0]) {
                fprintf(stderr, "  $ORIGIN runpath expanded: %s\n", expanded_runpath);
            }
            fflush(stderr);
        }
    } else if (g_active_target.has_interp) {
        extern void ood_engine_preinit(void);
        ood_engine_preinit();
        ood_loaded_elf_t interp_elf;
        if (ood_map_elf_image(g_active_target.interp_path, &interp_elf, false, false) != 0) {
            _exit(127);
        }
        jump_entry = interp_elf.entry;
        at_base    = interp_elf.load_bias;
        at_entry   = (uintptr_t)&ood_post_reloc_trampoline;

        if (verbose) {
            fprintf(stderr,
                    "[libood_loader] fallback dual-ld ELF64 load (target has static PT_TLS) | pid=%d | target=%s\n"
                    "  realpath=%s | load_bias=0x%lx | real_entry=0x%lx | interp=%s (AT_BASE=0x%lx)\n",
                    (int)getpid(), target_path, g_target_realpath,
                    (unsigned long)g_active_target.load_bias,
                    (unsigned long)g_active_target.entry,
                    g_active_target.interp_path, (unsigned long)at_base);
            fflush(stderr);
        }
    } else if (verbose) {
        fprintf(stderr,
                "[libood_static] ZERO-LIBC static ELF64 load | pid=%d | target=%s\n"
                "  entry=0x%lx | AT_OOD_ABI=0x%lx | voxc_note=%d | proof_flags=0x%llx\n",
                (int)getpid(), target_path,
                (unsigned long)g_active_target.entry,
                (unsigned long)(uintptr_t)ood_get_abi_v1(),
                (int)g_active_target.has_voxc_note,
                (unsigned long long)g_active_target.voxc_proof_flags);
        fflush(stderr);
    }

    const size_t stack_sz = 8u * 1024u * 1024u;
    uint8_t *stack_mem = (uint8_t *)mmap(NULL, stack_sz, PROT_READ | PROT_WRITE,
                                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (stack_mem == MAP_FAILED) {
        perror("ood_elf_loader: mmap stack");
        _exit(127);
    }

    int envc = 0;
    bool has_bind_now = false;
    int  ld_lib_idx   = -1;
    while (envp && envp[envc]) {
        if (strncmp(envp[envc], "LD_BIND_NOW=", 12) == 0) has_bind_now = true;
        if (strncmp(envp[envc], "LD_LIBRARY_PATH=", 16) == 0) ld_lib_idx = envc;
        envc++;
    }
    static char bind_now_env[] = "LD_BIND_NOW=1";
    static char merged_ld_lib[PATH_MAX * 4];
    bool inject_ld_lib = false;
    if (expanded_runpath[0] != '\0') {
        if (ld_lib_idx >= 0) {
            snprintf(merged_ld_lib, sizeof(merged_ld_lib), "LD_LIBRARY_PATH=%s:%s",
                     expanded_runpath, envp[ld_lib_idx] + 16);
        } else {
            snprintf(merged_ld_lib, sizeof(merged_ld_lib), "LD_LIBRARY_PATH=%s",
                     expanded_runpath);
            inject_ld_lib = true;
        }
    }

    uint8_t *sp = stack_mem + stack_sz - 64;
    uint8_t *rand_ptr = sp - 16;
    if (syscall(SYS_getrandom, rand_ptr, 16, 0) != 16) {
        for (int i = 0; i < 16; i++) rand_ptr[i] = (uint8_t)(0xA5u ^ (i * 37u) ^ (unsigned)getpid());
    }
    sp = (uint8_t *)((uintptr_t)rand_ptr & ~15ull);

    unsigned long host_hwcap  = getauxval(AT_HWCAP);
    unsigned long host_hwcap2 = getauxval(AT_HWCAP2);
    unsigned long host_clktck = getauxval(AT_CLKTCK);
    if (host_clktck == 0) host_clktck = 100;
    unsigned long host_vdso   = getauxval(AT_SYSINFO_EHDR);

    Elf64_auxv_t auxv[20];
    size_t n_auxv = 0;
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_PHDR,   { .a_val = g_active_target.phdr_addr } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_PHENT,  { .a_val = g_active_target.phent } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_PHNUM,  { .a_val = g_active_target.phnum } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_PAGESZ, { .a_val = PAGE_SIZE_U64 } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_BASE,   { .a_val = at_base } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_FLAGS,  { .a_val = 0 } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_ENTRY,  { .a_val = at_entry } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_UID,    { .a_val = (uint64_t)getuid() } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_EUID,   { .a_val = (uint64_t)geteuid() } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_GID,    { .a_val = (uint64_t)getgid() } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_EGID,   { .a_val = (uint64_t)getegid() } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_SECURE, { .a_val = 0 } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_CLKTCK, { .a_val = (uint64_t)host_clktck } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_HWCAP,  { .a_val = (uint64_t)host_hwcap } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_HWCAP2, { .a_val = (uint64_t)host_hwcap2 } };
    if (host_vdso != 0) {
        auxv[n_auxv++] = (Elf64_auxv_t){ AT_SYSINFO_EHDR, { .a_val = (uint64_t)host_vdso } };
    }
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_RANDOM,  { .a_val = (uint64_t)(uintptr_t)rand_ptr } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_EXECFN,  { .a_val = (uint64_t)(uintptr_t)g_target_realpath } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_OOD_ABI, { .a_val = (uint64_t)(uintptr_t)ood_get_abi_v1() } };
    auxv[n_auxv++] = (Elf64_auxv_t){ AT_NULL,    { .a_val = 0 } };

    bool need_bind_now = (!use_single_linker && g_active_target.has_interp && !has_bind_now);
    size_t extra_env = (need_bind_now ? 1u : 0u) + (inject_ld_lib ? 1u : 0u);
    size_t total_qwords = 1u + (size_t)target_argc + 1u + (size_t)envc + extra_env + 1u + n_auxv * 2u;
    uint64_t *frame = (uint64_t *)((uintptr_t)(sp - total_qwords * 8u) & ~15ull);

    size_t idx = 0;
    frame[idx++] = (uint64_t)target_argc;
    for (int i = 0; i < target_argc; i++) frame[idx++] = (uint64_t)(uintptr_t)target_argv[i];
    frame[idx++] = 0;
    for (int i = 0; i < envc; i++) {
        if (i == ld_lib_idx && expanded_runpath[0] != '\0') {
            frame[idx++] = (uint64_t)(uintptr_t)merged_ld_lib;
        } else {
            frame[idx++] = (uint64_t)(uintptr_t)envp[i];
        }
    }
    if (inject_ld_lib) frame[idx++] = (uint64_t)(uintptr_t)merged_ld_lib;
    if (need_bind_now) frame[idx++] = (uint64_t)(uintptr_t)bind_now_env;
    frame[idx++] = 0;
    for (size_t i = 0; i < n_auxv; i++) {
        frame[idx++] = auxv[i].a_type;
        frame[idx++] = auxv[i].a_un.a_val;
    }

#if defined(__aarch64__)
    __asm__ __volatile__(
        "mov sp, %0\n\t"
        "mov x0, #0\n\t"
        "br  %1\n\t"
        :
        : "r"(frame), "r"(jump_entry)
        : "memory", "x0"
    );
#else
    __asm__ __volatile__(
        "movq %0, %%rsp\n\t"
        "xorq %%rdx, %%rdx\n\t"
        "jmp *%1\n\t"
        :
        : "r"(frame), "r"(jump_entry)
        : "memory", "rdx"
    );
#endif
    __builtin_unreachable();
}

void __attribute__((noreturn)) ood_elf_exec_stream(const ood_page_provider_t *provider,
                                                   int target_argc, char **target_argv,
                                                   char **envp, int verbose) {
    ood_stream_elf_info_t sinfo;
    if (ood_elf_map_stream(provider, &sinfo) != 0) {
        fprintf(stderr, "ood_elf_exec_stream: failed to map streamed ELF64 (%s)\n",
                (provider && provider->virtual_name) ? provider->virtual_name : "<stream>");
        _exit(127);
    }
    ood_abi_set_proof_flags(sinfo.voxc_proof_flags);
    const ood_abi_v1_t *abi = ood_get_abi_v1();

    if (verbose) {
        fprintf(stderr,
                "[libood_stream] ZERO-DISK streamed ELF64 load | src=%s | streamed=%zu B\n"
                "  entry=0x%lx | AT_OOD_ABI=0x%lx | voxc_note=%d | proof_flags=0x%llx\n",
                (provider && provider->virtual_name) ? provider->virtual_name : "<stream>",
                sinfo.bytes_streamed,
                (unsigned long)sinfo.entry,
                (unsigned long)(uintptr_t)abi,
                (int)sinfo.has_voxc_note,
                (unsigned long long)sinfo.voxc_proof_flags);
        fflush(stderr);
    }

    const size_t stack_sz = 2u * 1024u * 1024u;
    uint8_t *stack_mem = (uint8_t *)ood_arena_map(NULL, stack_sz, PROT_READ | PROT_WRITE);
    if (stack_mem == MAP_FAILED) _exit(127);

    int envc = 0;
    while (envp && envp[envc]) envc++;

    uint8_t *sp = stack_mem + stack_sz - 64;
    uint8_t *rand_ptr = sp - 16;
    if (syscall(SYS_getrandom, rand_ptr, 16, 0) != 16) {
        for (int i = 0; i < 16; i++) rand_ptr[i] = (uint8_t)(0x5Au ^ (i * 29u) ^ (unsigned)getpid());
    }
    sp = (uint8_t *)((uintptr_t)rand_ptr & ~15ull);

    const char *vname = (provider && provider->virtual_name) ? provider->virtual_name : "stream://elf";
    Elf64_auxv_t auxv[] = {
        { AT_PHDR,    { .a_val = sinfo.phdr_addr } },
        { AT_PHENT,   { .a_val = sinfo.phent } },
        { AT_PHNUM,   { .a_val = sinfo.phnum } },
        { AT_PAGESZ,  { .a_val = PAGE_SIZE_U64 } },
        { AT_BASE,    { .a_val = 0 } },
        { AT_FLAGS,   { .a_val = 0 } },
        { AT_ENTRY,   { .a_val = sinfo.entry } },
        { AT_UID,     { .a_val = (uint64_t)getuid() } },
        { AT_EUID,    { .a_val = (uint64_t)geteuid() } },
        { AT_GID,     { .a_val = (uint64_t)getgid() } },
        { AT_EGID,    { .a_val = (uint64_t)getegid() } },
        { AT_RANDOM,  { .a_val = (uint64_t)(uintptr_t)rand_ptr } },
        { AT_EXECFN,  { .a_val = (uint64_t)(uintptr_t)vname } },
        { AT_OOD_ABI, { .a_val = (uint64_t)(uintptr_t)abi } },
        { AT_NULL,    { .a_val = 0 } }
    };
    size_t n_auxv = sizeof(auxv) / sizeof(auxv[0]);
    size_t total_qwords = 1u + (size_t)target_argc + 1u + (size_t)envc + 1u + n_auxv * 2u;
    uint64_t *frame = (uint64_t *)((uintptr_t)(sp - total_qwords * 8u) & ~15ull);

    size_t idx = 0;
    frame[idx++] = (uint64_t)target_argc;
    for (int i = 0; i < target_argc; i++) frame[idx++] = (uint64_t)(uintptr_t)target_argv[i];
    frame[idx++] = 0;
    for (int i = 0; i < envc; i++) frame[idx++] = (uint64_t)(uintptr_t)envp[i];
    frame[idx++] = 0;
    for (size_t i = 0; i < n_auxv; i++) {
        frame[idx++] = auxv[i].a_type;
        frame[idx++] = auxv[i].a_un.a_val;
    }

#if defined(__aarch64__)
    __asm__ __volatile__(
        "mov sp, %0\n\t"
        "mov x0, #0\n\t"
        "br  %1\n\t"
        :
        : "r"(frame), "r"(sinfo.entry)
        : "memory", "x0"
    );
#else
    __asm__ __volatile__(
        "movq %0, %%rsp\n\t"
        "xorq %%rdx, %%rdx\n\t"
        "jmp *%1\n\t"
        :
        : "r"(frame), "r"(sinfo.entry)
        : "memory", "rdx"
    );
#endif
    __builtin_unreachable();
}
