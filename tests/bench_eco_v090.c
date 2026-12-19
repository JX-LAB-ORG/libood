/*
 * libood v0.9.0 Ecosystem Bus & Universal Driver Verification Suite
 *
 * Tests:
 *   1. AVX-512 1-bit Boolean GEMM (dense & sparse, BIT-EXACT + Gbit-ops/s)
 *   2. External Arena Hooks (vk 4-region zero-copy) + Zero-Disk Streaming ELF + .note.voxc
 *   3. Real ~320-byte Zero-Libc Static x86_64 ELF64 live handshake via AT_OOD_ABI
 *      (standalone fallback exit=7 vs ./libood_engine.so AT_OOD_ABI vtable call exit=42)
 *   4. Macro-ROB OOD_HINT_DISJOINT Zero-Squash Fast Path (BIT-EXACT + speedup)
 *   5. Universal Magic-Header Target Classifier
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ood.h"
#include "ood_gemm.h"

#include <assert.h>
#include <elf.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

/* =========================================================================
 * Test 1: 1-Bit Boolean GEMM (BIT-EXACT + Throughput)
 * ========================================================================= */
static void ref_gemm_bool(int M, int N, int K,
                          const uint64_t *A, int lda,
                          const uint64_t *B, int ldb,
                          uint64_t *C, int ldc) {
    int n_words = (N + 63) / 64;
    for (int i = 0; i < M; i++) {
        uint64_t *c_row = C + (size_t)i * (size_t)ldc;
        memset(c_row, 0, (size_t)n_words * sizeof(uint64_t));
        const uint64_t *a_row = A + (size_t)i * (size_t)lda;
        for (int k = 0; k < K; k++) {
            if ((a_row[k >> 6] >> (k & 63)) & 1ULL) {
                const uint64_t *b_row = B + (size_t)k * (size_t)ldb;
                for (int w = 0; w < n_words; w++) c_row[w] |= b_row[w];
            }
        }
    }
}

static void test_bool_gemm(ood_cpu_pool_t *pool) {
    printf("[Test 1] 1-Bit Boolean GEMM (AVX-512 VPTERNLOGQ + tzcnt + Big-CPU)\n");
    const int M = 2048, N = 2048, K = 2048;
    const int kw = (K + 63) / 64;
    const int nw = (N + 63) / 64;

    uint64_t *A     = (uint64_t *)ood_arena_alloc(64, (size_t)M * (size_t)kw * sizeof(uint64_t));
    uint64_t *B     = (uint64_t *)ood_arena_alloc(64, (size_t)K * (size_t)nw * sizeof(uint64_t));
    uint64_t *C_ref = (uint64_t *)ood_arena_alloc(64, (size_t)M * (size_t)nw * sizeof(uint64_t));
    uint64_t *C_ood = (uint64_t *)ood_arena_alloc(64, (size_t)M * (size_t)nw * sizeof(uint64_t));
    assert(A && B && C_ref && C_ood);

    /* Case A: Sparse ~3% density (typical 3D voxel / CFG reachability graph) */
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < (size_t)M * (size_t)kw; i++) {
        A[i] = xorshift64(&rng) & xorshift64(&rng) & xorshift64(&rng) & xorshift64(&rng) & xorshift64(&rng);
    }
    for (size_t i = 0; i < (size_t)K * (size_t)nw; i++) {
        B[i] = xorshift64(&rng) & xorshift64(&rng);
    }

    ref_gemm_bool(M, N, K, A, kw, B, nw, C_ref, nw);
    ood_gemm_bool(pool, M, N, K, A, kw, B, nw, C_ood, nw);
    assert(memcmp(C_ref, C_ood, (size_t)M * (size_t)nw * sizeof(uint64_t)) == 0);

    int iters = 20;
    double t0 = now_sec();
    for (int it = 0; it < iters; it++) {
        ood_gemm_bool(pool, M, N, K, A, kw, B, nw, C_ood, nw);
    }
    double dt_sparse = (now_sec() - t0) / iters;
    double gbit_sparse = ((double)M * (double)N * (double)K) / (dt_sparse * 1e9);
    printf("  Sparse (~3%%) 2048x2048x2048 : %.3f ms | %.1f Gbit-ops/s [BIT-EXACT]\n",
           dt_sparse * 1e3, gbit_sparse);

    /* Case B: Dense 50% density */
    for (size_t i = 0; i < (size_t)M * (size_t)kw; i++) A[i] = xorshift64(&rng);
    ref_gemm_bool(M, N, K, A, kw, B, nw, C_ref, nw);
    ood_gemm_bool(pool, M, N, K, A, kw, B, nw, C_ood, nw);
    assert(memcmp(C_ref, C_ood, (size_t)M * (size_t)nw * sizeof(uint64_t)) == 0);

    iters = 10;
    t0 = now_sec();
    for (int it = 0; it < iters; it++) {
        ood_gemm_bool(pool, M, N, K, A, kw, B, nw, C_ood, nw);
    }
    double dt_dense = (now_sec() - t0) / iters;
    double gbit_dense = ((double)M * (double)N * (double)K) / (dt_dense * 1e9);
    printf("  Dense  (50%%) 2048x2048x2048 : %.3f ms | %.1f Gbit-ops/s [BIT-EXACT]\n",
           dt_dense * 1e3, gbit_dense);

    /* Also verify via ood_abi_v1_t vtable */
    const ood_abi_v1_t *abi = ood_get_abi_v1();
    assert(abi && abi->magic == OOD_ABI_MAGIC && abi->version == OOD_ABI_VERSION);
    memset(C_ood, 0, (size_t)M * (size_t)nw * sizeof(uint64_t));
    abi->gemm_bool(M, N, K, A, kw, B, nw, C_ood, nw);
    assert(memcmp(C_ref, C_ood, (size_t)M * (size_t)nw * sizeof(uint64_t)) == 0);

    ood_arena_free(A, (size_t)M * (size_t)kw * sizeof(uint64_t));
    ood_arena_free(B, (size_t)K * (size_t)nw * sizeof(uint64_t));
    ood_arena_free(C_ref, (size_t)M * (size_t)nw * sizeof(uint64_t));
    ood_arena_free(C_ood, (size_t)M * (size_t)nw * sizeof(uint64_t));
}

/* =========================================================================
 * Helper: Build a real minimal Zero-Libc Static x86_64 ELF64 in memory
 * Contains:
 *   - Elf64_Ehdr (64 B)
 *   - 2x Elf64_Phdr (PT_LOAD + PT_NOTE, 112 B)
 *   - .note.voxc (Elf64_Nhdr + "VOXC\0\0\0\0" + ood_voxc_note_t = 52 B)
 *   - Raw x86_64 machine code (~96 B):
 *       Scans stack auxv for AT_OOD_ABI (0x4F4F).
 *       If not found -> sys_exit(7).
 *       If found -> checks abi->magic == 0x4F4F4431 ("OOD1"),
 *       calls abi->get_proof_flags() (offset 64 in ood_abi_v1_t),
 *       verifies (flags & 3) == 3 -> sys_exit(42), else sys_exit(99).
 * ========================================================================= */
static size_t build_tiny_voxc_elf(uint8_t *buf, size_t cap, uint64_t load_vaddr) {
    assert(cap >= 512);
    memset(buf, 0, cap);

    const uint64_t phoff    = sizeof(Elf64_Ehdr);         /* 64 */
    const uint64_t note_off = phoff + 2 * sizeof(Elf64_Phdr); /* 176 */
    const uint64_t note_sz  = sizeof(Elf64_Nhdr) + 8 + sizeof(ood_voxc_note_t); /* 12 + 8 + 32 = 52 */
    const uint64_t code_off = (note_off + note_sz + 15u) & ~15u; /* 240 */

    /* Check exact offset of get_proof_flags in ood_abi_v1_t */
    const uint8_t off_get_proof = (uint8_t)offsetof(ood_abi_v1_t, get_proof_flags);
    assert(off_get_proof < 128);

    /* Assemble raw native instructions (x86_64 or AArch64) */
    uint8_t *c = buf + code_off;
    size_t k = 0;
#if defined(__aarch64__)
    assert((off_get_proof & 7u) == 0u);
    uint32_t *ins = (uint32_t *)c;
    size_t ni = 0;
    /* ldr x1, [sp] ; x1 = argc */
    ins[ni++] = 0xF94003E1u;
    /* add x2, sp, #16 ; add x2, x2, x1, lsl #3 -> x2 = &envp[0] */
    ins[ni++] = 0x910043E2u;
    ins[ni++] = 0x8B010C42u;
    /* loop_env: ldr x0, [x2], #8 ; cbnz x0, loop_env */
    ins[ni++] = 0xF8408440u;
    ins[ni++] = 0xB5FFFFE0u;
    /* mov x3, #0x4F4F (AT_OOD_ABI) */
    ins[ni++] = 0xD289E9E3u;
    /* loop_auxv: ldr x0, [x2] ; cbz x0, not_found ; cmp x0, x3 ; b.eq found ; add x2, x2, #16 ; b loop_auxv */
    size_t loop_auxv_i = ni;
    ins[ni++] = 0xF9400040u;
    size_t cbz_nf_i = ni++;
    ins[ni++] = 0xEB03001Fu;
    size_t beq_f_i = ni++;
    ins[ni++] = 0x91004042u;
    {
        int32_t off = (int32_t)(loop_auxv_i - ni);
        ins[ni++] = 0x14000000u | ((uint32_t)off & 0x03FFFFFFu);
    }
    /* not_found: mov x0, #7 ; mov x8, #94 (exit_group) ; svc #0 */
    {
        int32_t off = (int32_t)(ni - cbz_nf_i);
        ins[cbz_nf_i] = 0xB4000000u | (((uint32_t)off & 0x7FFFFu) << 5) | 0u;
    }
    ins[ni++] = 0xD28000E0u;
    ins[ni++] = 0xD2800BC8u;
    ins[ni++] = 0xD4000001u;
    /* found: ldr x19, [x2, #8] ; ldr w0, [x19] ; check magic == 0x4F4F4431 */
    {
        int32_t off = (int32_t)(ni - beq_f_i);
        ins[beq_f_i] = 0x54000000u | (((uint32_t)off & 0x7FFFFu) << 5) | 0u; /* b.eq */
    }
    ins[ni++] = 0xF9400453u;
    ins[ni++] = 0xB9400260u;
    ins[ni++] = 0x52888621u; /* movz w1, #0x4431 */
    ins[ni++] = 0x72A9E9E1u; /* movk w1, #0x4F4F, lsl #16 */
    ins[ni++] = 0x6B01001Fu; /* cmp w0, w1 */
    size_t bne_bad1_i = ni++;
    /* ldr x4, [x19, #off_get_proof] ; blr x4 */
    ins[ni++] = 0xF9400264u | (((uint32_t)(off_get_proof >> 3) & 0xFFFu) << 10);
    ins[ni++] = 0xD63F0080u;
    /* and x0, x0, #3 ; cmp x0, #3 ; b.ne bad */
    ins[ni++] = 0x92400400u;
    ins[ni++] = 0xF1000C1Fu;
    size_t bne_bad2_i = ni++;
    /* mov x0, #42 ; mov x8, #94 ; svc #0 */
    ins[ni++] = 0xD2800540u;
    ins[ni++] = 0xD2800BC8u;
    ins[ni++] = 0xD4000001u;
    /* bad: mov x0, #99 ; mov x8, #94 ; svc #0 */
    {
        int32_t off1 = (int32_t)(ni - bne_bad1_i);
        int32_t off2 = (int32_t)(ni - bne_bad2_i);
        ins[bne_bad1_i] = 0x54000001u | (((uint32_t)off1 & 0x7FFFFu) << 5); /* b.ne */
        ins[bne_bad2_i] = 0x54000001u | (((uint32_t)off2 & 0x7FFFFu) << 5); /* b.ne */
    }
    ins[ni++] = 0xD2800C60u;
    ins[ni++] = 0xD2800BC8u;
    ins[ni++] = 0xD4000001u;
    k = ni * 4;
#else

    /* mov (%rsp), %rcx           ; rcx = argc */
    c[k++] = 0x48; c[k++] = 0x8B; c[k++] = 0x0C; c[k++] = 0x24;
    /* lea 16(%rsp,%rcx,8), %rsi  ; rsi = &envp[0] (skip argc + argv[0..argc-1] + NULL) */
    c[k++] = 0x48; c[k++] = 0x8D; c[k++] = 0x74; c[k++] = 0xCC; c[k++] = 0x10;

    /* loop_env: mov (%rsi), %rax; add $8, %rsi; test %rax, %rax; jnz loop_env */
    size_t loop_env = k;
    c[k++] = 0x48; c[k++] = 0x8B; c[k++] = 0x06;
    c[k++] = 0x48; c[k++] = 0x83; c[k++] = 0xC6; c[k++] = 0x08;
    c[k++] = 0x48; c[k++] = 0x85; c[k++] = 0xC0;
    c[k++] = 0x75; { uint8_t rel = (uint8_t)(loop_env - (k + 1)); c[k++] = rel; }

    /* loop_auxv: mov (%rsi), %rax ; a_type */
    size_t loop_auxv = k;
    c[k++] = 0x48; c[k++] = 0x8B; c[k++] = 0x06;
    /* test %rax, %rax ; jz not_found */
    c[k++] = 0x48; c[k++] = 0x85; c[k++] = 0xC0;
    c[k++] = 0x74; size_t jz_not_found = k++;
    /* cmp $0x4F4F, %rax ; je found */
    c[k++] = 0x48; c[k++] = 0x3D; c[k++] = 0x4F; c[k++] = 0x4F; c[k++] = 0x00; c[k++] = 0x00;
    c[k++] = 0x74; size_t je_found = k++;
    /* add $16, %rsi ; jmp loop_auxv */
    c[k++] = 0x48; c[k++] = 0x83; c[k++] = 0xC6; c[k++] = 0x10;
    c[k++] = 0xEB; { uint8_t rel = (uint8_t)(loop_auxv - (k + 1)); c[k++] = rel; }

    /* not_found: mov $7, %edi ; mov $60, %eax ; syscall */
    c[jz_not_found] = (uint8_t)(k - (jz_not_found + 1));
    c[k++] = 0xBF; c[k++] = 0x07; c[k++] = 0x00; c[k++] = 0x00; c[k++] = 0x00;
    c[k++] = 0xB8; c[k++] = 0xE7; c[k++] = 0x00; c[k++] = 0x00; c[k++] = 0x00;
    c[k++] = 0x0F; c[k++] = 0x05;

    /* found: mov 8(%rsi), %rbx ; rbx = const ood_abi_v1_t* */
    c[je_found] = (uint8_t)(k - (je_found + 1));
    c[k++] = 0x48; c[k++] = 0x8B; c[k++] = 0x5E; c[k++] = 0x08;
    /* cmp $0x4F4F4431, (%rbx) ; check magic == "OOD1" */
    c[k++] = 0x81; c[k++] = 0x3B; c[k++] = 0x31; c[k++] = 0x44; c[k++] = 0x4F; c[k++] = 0x4F;
    c[k++] = 0x75; size_t jne_bad = k++;
    /* and $-16, %rsp ; align stack before C ABI call */
    c[k++] = 0x48; c[k++] = 0x83; c[k++] = 0xE4; c[k++] = 0xF0;
    /* call *off_get_proof(%rbx) ; rax = abi->get_proof_flags() */
    c[k++] = 0xFF; c[k++] = 0x53; c[k++] = off_get_proof;
    /* and $3, %rax ; cmp $3, %rax ; jne bad */
    c[k++] = 0x48; c[k++] = 0x83; c[k++] = 0xE0; c[k++] = 0x03;
    c[k++] = 0x48; c[k++] = 0x83; c[k++] = 0xF8; c[k++] = 0x03;
    c[k++] = 0x75; size_t jne_bad2 = k++;
    /* mov $42, %edi ; mov $60, %eax ; syscall */
    c[k++] = 0xBF; c[k++] = 0x2A; c[k++] = 0x00; c[k++] = 0x00; c[k++] = 0x00;
    c[k++] = 0xB8; c[k++] = 0xE7; c[k++] = 0x00; c[k++] = 0x00; c[k++] = 0x00;
    c[k++] = 0x0F; c[k++] = 0x05;

    /* bad: mov $99, %edi ; mov $60, %eax ; syscall */
    c[jne_bad]  = (uint8_t)(k - (jne_bad + 1));
    c[jne_bad2] = (uint8_t)(k - (jne_bad2 + 1));
    c[k++] = 0xBF; c[k++] = 0x63; c[k++] = 0x00; c[k++] = 0x00; c[k++] = 0x00;
    c[k++] = 0xB8; c[k++] = 0xE7; c[k++] = 0x00; c[k++] = 0x00; c[k++] = 0x00;
    c[k++] = 0x0F; c[k++] = 0x05;

#endif
    const size_t total_sz = code_off + k;

    /* Fill Elf64_Ehdr */
    Elf64_Ehdr *eh = (Elf64_Ehdr *)buf;
    memcpy(eh->e_ident, ELFMAG, SELFMAG);
    eh->e_ident[EI_CLASS]   = ELFCLASS64;
    eh->e_ident[EI_DATA]    = ELFDATA2LSB;
    eh->e_ident[EI_VERSION] = EV_CURRENT;
    eh->e_type              = ET_EXEC;
#if defined(__aarch64__)
    eh->e_machine           = EM_AARCH64;
#else
    eh->e_machine           = EM_X86_64;
#endif
    eh->e_version           = EV_CURRENT;
    eh->e_entry             = load_vaddr + code_off;
    eh->e_phoff             = phoff;
    eh->e_ehsize            = sizeof(Elf64_Ehdr);
    eh->e_phentsize         = sizeof(Elf64_Phdr);
    eh->e_phnum             = 2;

    /* Phdr 0: single PT_LOAD covering entire tiny ELF */
    Elf64_Phdr *ph = (Elf64_Phdr *)(buf + phoff);
    ph[0].p_type   = PT_LOAD;
    ph[0].p_flags  = PF_R | PF_X;
    ph[0].p_offset = 0;
    ph[0].p_vaddr  = load_vaddr;
    ph[0].p_paddr  = load_vaddr;
    ph[0].p_filesz = total_sz;
    ph[0].p_memsz  = total_sz;
    ph[0].p_align  = 4096;

    /* Phdr 1: PT_NOTE (.note.voxc) */
    ph[1].p_type   = PT_NOTE;
    ph[1].p_flags  = PF_R;
    ph[1].p_offset = note_off;
    ph[1].p_vaddr  = load_vaddr + note_off;
    ph[1].p_paddr  = load_vaddr + note_off;
    ph[1].p_filesz = note_sz;
    ph[1].p_memsz  = note_sz;
    ph[1].p_align  = 4;

    /* Fill .note.voxc payload */
    Elf64_Nhdr nh = { .n_namesz = 5, .n_descsz = sizeof(ood_voxc_note_t), .n_type = OOD_NOTE_VOXC_TYPE };
    memcpy(buf + note_off, &nh, sizeof(nh));
    memcpy(buf + note_off + sizeof(nh), "VOXC\0\0\0\0", 8);
    ood_voxc_note_t vn = {
        .magic            = OOD_NOTE_VOXC_MAGIC,
        .version          = 1u,
        .proof_flags      = OOD_HINT_DISJOINT | OOD_HINT_ZERO_LIBC,
        .static_comp_hint = 0xCAFEBABEULL,
        .reserved         = 0ULL
    };
    memcpy(buf + note_off + sizeof(nh) + 8, &vn, sizeof(vn));

    return total_sz;
}

/* =========================================================================
 * Test 2: External Arena Hooks (vk 4-Region Simulation) + Zero-Disk Stream ELF
 * ========================================================================= */
typedef struct {
    int alloc_calls;
    int free_calls;
    int map_calls;
    int unmap_calls;
} vk_arena_sim_t;

static void *vk_alloc(void *vctx, size_t align, size_t sz) {
    ((vk_arena_sim_t *)vctx)->alloc_calls++;
    void *p = NULL;
    if (posix_memalign(&p, align < 16 ? 16 : align, sz) != 0) return NULL;
    return p;
}
static void vk_free(void *vctx, void *ptr, size_t sz) {
    (void)sz;
    ((vk_arena_sim_t *)vctx)->free_calls++;
    free(ptr);
}
static void *vk_map(void *vctx, void *hint, size_t sz, int prot) {
    ((vk_arena_sim_t *)vctx)->map_calls++;
    int flags = MAP_PRIVATE | MAP_ANONYMOUS | (hint ? MAP_FIXED : 0);
    return mmap(hint, sz, prot, flags, -1, 0);
}
static int vk_unmap(void *vctx, void *addr, size_t sz) {
    ((vk_arena_sim_t *)vctx)->unmap_calls++;
    return munmap(addr, sz);
}

typedef struct {
    const uint8_t *buf;
    size_t         len;
    int            read_calls;
} mem_stream_ctx_t;

static ssize_t mem_stream_read(void *vctx, uint64_t off, size_t len, void *dst) {
    mem_stream_ctx_t *mc = (mem_stream_ctx_t *)vctx;
    mc->read_calls++;
    if (off >= mc->len) return 0;
    size_t avail = mc->len - (size_t)off;
    size_t n = (len < avail) ? len : avail;
    memcpy(dst, mc->buf + off, n);
    return (ssize_t)n;
}

static void test_arena_and_stream_elf(const uint8_t *elf_buf, size_t elf_sz) {
    printf("[Test 2] vk External Arena Hooks + Zero-Disk Stream ELF + .note.voxc\n");
    vk_arena_sim_t sim = { 0, 0, 0, 0 };
    ood_alloc_hooks_t hooks = {
        .ctx = &sim,
        .alloc_aligned = vk_alloc,
        .free_mem      = vk_free,
        .map_pages     = vk_map,
        .unmap_pages   = vk_unmap
    };
    assert(ood_set_alloc_hooks(&hooks) == 0);

    mem_stream_ctx_t mctx = { .buf = elf_buf, .len = elf_sz, .read_calls = 0 };
    ood_page_provider_t prov = {
        .ctx          = &mctx,
        .read_at      = mem_stream_read,
        .total_size   = elf_sz,
        .virtual_name = "cfs://bundle.cfs/tiny_voxc.elf"
    };

    ood_stream_elf_info_t info;
    assert(ood_elf_map_stream(&prov, &info) == 0);
    assert(info.has_voxc_note == true);
    assert(info.voxc_proof_flags == (OOD_HINT_DISJOINT | OOD_HINT_ZERO_LIBC));
    assert(info.voxc_comp_hint == 0xCAFEBABEULL);
    assert(info.has_interp == false);
    assert(sim.map_calls == 1 && sim.alloc_calls >= 2);

    printf("  Streamed ELF (%zu B, %d reads) | vk_arena(map=%d, alloc=%d) | .note.voxc flags=0x%llx [PASS]\n",
           elf_sz, mctx.read_calls, sim.map_calls, sim.alloc_calls,
           (unsigned long long)info.voxc_proof_flags);

    ood_elf_unmap_stream(&info);
    assert(sim.unmap_calls == 1);
    ood_set_alloc_hooks(NULL); /* restore default POSIX hooks */
}

/* =========================================================================
 * Test 3: Live Zero-Libc Static ELF Execution via ./libood_engine.so (AT_OOD_ABI)
 * ========================================================================= */
static int run_cmd_exit_code(char *const argv[]) {
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        execv(argv[0], argv);
        _exit(126);
    }
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st));
    return WEXITSTATUS(st);
}

static void test_live_static_elf_abi(const uint8_t *elf_buf, size_t elf_sz) {
    printf("[Test 3] Live Zero-Libc Static ELF64 (%zu B) AT_OOD_ABI Handshake\n", elf_sz);
    const char *tmp_elf = "/tmp/test_voxc_tiny_v090.elf";
    int fd = open(tmp_elf, O_CREAT | O_TRUNC | O_WRONLY, 0755);
    assert(fd >= 0);
    assert(write(fd, elf_buf, elf_sz) == (ssize_t)elf_sz);
    close(fd);

    char *standalone_argv[] = { (char *)tmp_elf, NULL };
    int rc_standalone = run_cmd_exit_code(standalone_argv);
    assert(rc_standalone == 7);

    char *loader_argv[] = { (char *)"./libood_engine.so", (char *)tmp_elf, NULL };
    int rc_loader = run_cmd_exit_code(loader_argv);
    assert(rc_loader == 42);

    printf("  Standalone exit=%d (fallback) | via ./libood_engine.so exit=%d (AT_OOD_ABI live vtable call!) [PASS]\n",
           rc_standalone, rc_loader);
    unlink(tmp_elf);
}

/* =========================================================================
 * Test 4: Macro-ROB OOD_HINT_DISJOINT Zero-Squash Fast Path
 * ========================================================================= */
typedef struct {
    double val[8];
} test_obj_t;

static void rob_disjoint_op(uint64_t seq, ood_rob_ctx_t *ctx, void *arg) {
    (void)arg;
    uint32_t id = (uint32_t)seq;
    test_obj_t o;
    ood_rob_read(ctx, id, &o);
    double acc = o.val[0];
    for (int k = 0; k < 24; k++) {
        acc = acc * 1.000001 + (double)(k + 1) * 0.125;
    }
    o.val[0] = acc;
    ood_rob_write(ctx, id, &o);
}

static void test_rob_voxc_hint(ood_cpu_pool_t *pool) {
    printf("[Test 4] Macro-ROB OOD_HINT_DISJOINT Zero-Squash Fast Path\n");
    const uint32_t N = 65536;
    test_obj_t *objs_ref  = (test_obj_t *)calloc(N, sizeof(test_obj_t));
    test_obj_t *objs_dyn  = (test_obj_t *)calloc(N, sizeof(test_obj_t));
    test_obj_t *objs_hint = (test_obj_t *)calloc(N, sizeof(test_obj_t));
    for (uint32_t i = 0; i < N; i++) {
        objs_ref[i].val[0] = objs_dyn[i].val[0] = objs_hint[i].val[0] = (double)(i % 97) * 0.5;
    }

    /* Reference 1C */
    ood_rob_t rob_ref = {0};
    assert(ood_rob_init(&rob_ref, objs_ref, sizeof(test_obj_t), N) == 0);
    ood_rob_ctx_t dctx = { .rob = &rob_ref, .wbuf = NULL, .pkt = NULL, .epoch_base = 0, .prod_ver = 0, .gen = 0 };
    double t0 = now_sec();
    for (uint64_t i = 0; i < N; i++) rob_disjoint_op(i, &dctx, NULL);
    double dt_1c = (now_sec() - t0) * 1e3;

    /* Dynamic ROB */
    ood_rob_t rob_dyn = {0};
    assert(ood_rob_init(&rob_dyn, objs_dyn, sizeof(test_obj_t), N) == 0);
    ood_rob_stats_t st_dyn;
    t0 = now_sec();
    ood_rob_execute(pool, &rob_dyn, N, rob_disjoint_op, NULL, &st_dyn);
    double dt_dyn = (now_sec() - t0) * 1e3;

    /* Static-Proof Zero-Squash Fast Path (OOD_HINT_DISJOINT) */
    ood_rob_t rob_hint = {0};
    assert(ood_rob_init(&rob_hint, objs_hint, sizeof(test_obj_t), N) == 0);
    ood_rob_stats_t st_hint;
    t0 = now_sec();
    ood_rob_execute_with_hints(pool, &rob_hint, N, rob_disjoint_op, NULL, OOD_HINT_DISJOINT, &st_hint);
    double dt_hint = (now_sec() - t0) * 1e3;

    assert(memcmp(objs_ref, objs_dyn, N * sizeof(test_obj_t)) == 0);
    assert(memcmp(objs_ref, objs_hint, N * sizeof(test_obj_t)) == 0);
    assert(st_hint.squashes == 0 && st_hint.bypassed_to_direct == 2);

    printf("  1C: %.3f ms | Dynamic ROB: %.3f ms (%.2fx) | OOD_HINT_DISJOINT: %.3f ms (%.2fx, Sq=0) [BIT-EXACT]\n",
           dt_1c, dt_dyn, dt_1c / dt_dyn, dt_hint, dt_1c / dt_hint);

    ood_rob_destroy(&rob_ref);
    ood_rob_destroy(&rob_dyn);
    ood_rob_destroy(&rob_hint);
    free(objs_ref); free(objs_dyn); free(objs_hint);
}

/* =========================================================================
 * Test 5: Universal Magic-Header Classifier
 * ========================================================================= */
static void test_magic_classifier(void) {
    printf("[Test 5] Universal Magic-Header Target Classifier\n");
    const uint8_t elf_h[5]   = { 0x7F, 'E', 'L', 'F', ELFCLASS64 };
    const uint8_t cfs_h[4]   = { 'C', 'F', 'S', '1' };
    const uint8_t cpenc_h[4] = { 'C', 'P', 'E', 'N' };
    assert(ood_detect_target_kind("a.bin", elf_h, 5) == OOD_TARGET_ELF64);
    assert(ood_detect_target_kind("x.dat", cfs_h, 4) == OOD_TARGET_CFS);
    assert(ood_detect_target_kind("y.dat", cpenc_h, 4) == OOD_TARGET_CPENC);
    assert(ood_detect_target_kind("app.py", NULL, 0) == OOD_TARGET_SOURCE_PY);
    assert(ood_detect_target_kind("cli.mjs", NULL, 0) == OOD_TARGET_SOURCE_JS);
    assert(ood_detect_target_kind("mod.c", NULL, 0) == OOD_TARGET_SOURCE_C);
    printf("  ELF64 / CFS1 / CPEN / .py / .mjs / .c magic classification [PASS]\n");
}

int main(void) {
    ood_cpu_pool_t *pool = ood_cpu_create(NULL);
    assert(pool != NULL);
    printf("=== libood v%d.%d.%d Ecosystem Bus & Universal Driver Suite (threads=%u) ===\n",
           OOD_VERSION_MAJOR, OOD_VERSION_MINOR, OOD_VERSION_PATCH, ood_cpu_num_threads(pool));

    test_bool_gemm(pool);

    uint8_t tiny_elf[512];
    size_t tiny_sz = build_tiny_voxc_elf(tiny_elf, sizeof(tiny_elf), 0x20000000ULL);
    test_arena_and_stream_elf(tiny_elf, tiny_sz);
    test_live_static_elf_abi(tiny_elf, tiny_sz);
    test_rob_voxc_hint(pool);
    test_magic_classifier();

    ood_cpu_destroy(pool);
    printf("=== ALL v0.9.0 ECOSYSTEM TESTS PASSED [BIT-EXACT] ===\n");
    return 0;
}
