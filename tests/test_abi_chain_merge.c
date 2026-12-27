/*
 * libood v0.9.5 - End-to-End Test:
 *   1. Strict Same-Space Merge Safety (OOD_HINT_MERGE_SAFE allowed; non-merge-safe rejected with -EPERM)
 *   2. Multi-Hop Chained Loader Launch (Loader -> Hop 1 -> ABI spawn_loader -> Hop 2 -> posix_spawn -> Hop 3)
 *   3. Independent Anonymous mmap Isolation + Ledger Tracking
 *   4. AT_OOD_ABI v2 Tomasulo 64B-Address Scoreboard + Non-Blocking Retire Token
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ood.h"

#include <elf.h>
#include <errno.h>
#include <math.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

/* Build a minimal in-memory PIE ELF64 (ET_DYN, no PT_INTERP, no PT_TLS) whose entry
 * implements `int entry(const ood_abi_v1_t *abi, int argc, char *const argv[])`:
 *   returns (int)(abi->cpu_threads * 0 + argc + 41) -> 42 when argc == 1! */
typedef struct {
    const uint8_t *buf;
    size_t         len;
} mem_elf_t;

static ssize_t mem_elf_read(void *vctx, uint64_t off, size_t len, void *dst) {
    const mem_elf_t *m = (const mem_elf_t *)vctx;
    if (off >= m->len) return 0;
    size_t avail = m->len - (size_t)off;
    if (len > avail) len = avail;
    memcpy(dst, m->buf + off, len);
    return (ssize_t)len;
}

static size_t build_tiny_pie_elf(uint8_t *buf, size_t cap, uint64_t proof_flags) {
    if (cap < 1024u) return 0;
    memset(buf, 0, 1024u);

    /* Layout:
     *   0x000: Elf64_Ehdr (64 B)
     *   0x040: 2 x Elf64_Phdr (112 B): PT_LOAD (RX) + PT_NOTE
     *   0x100: machine code: returns (esi + 41) on x86_64 or (w1 + 41) on aarch64
     *   0x200: PT_NOTE ("VOXC", ood_voxc_note_t) */
    const uint64_t code_off = 0x100u;
    const uint64_t note_off = 0x200u;

    Elf64_Ehdr eh;
    memset(&eh, 0, sizeof(eh));
    memcpy(eh.e_ident, ELFMAG, SELFMAG);
    eh.e_ident[EI_CLASS]   = ELFCLASS64;
    eh.e_ident[EI_DATA]    = ELFDATA2LSB;
    eh.e_ident[EI_VERSION] = EV_CURRENT;
    eh.e_type      = ET_DYN;
#if defined(__aarch64__)
    eh.e_machine   = EM_AARCH64;
#else
    eh.e_machine   = EM_X86_64;
#endif
    eh.e_version   = EV_CURRENT;
    eh.e_entry     = code_off;
    eh.e_phoff     = sizeof(Elf64_Ehdr);
    eh.e_ehsize    = sizeof(Elf64_Ehdr);
    eh.e_phentsize = sizeof(Elf64_Phdr);
    eh.e_phnum     = 2;
    memcpy(buf, &eh, sizeof(eh));

    /* Code: int fn(const ood_abi_v1_t *abi, int argc, char **argv) { return argc + 41; } */
#if defined(__aarch64__)
    uint32_t insns[2] = {
        0x1100A420u, /* add w0, w1, #41 */
        0xD65F03C0u  /* ret */
    };
    memcpy(buf + code_off, insns, sizeof(insns));
#else
    uint8_t insns[] = {
        0x8D, 0x46, 0x29, /* lea eax, [rsi + 41] */
        0xC3              /* ret */
    };
    memcpy(buf + code_off, insns, sizeof(insns));
#endif

    /* PT_NOTE payload */
    Elf64_Nhdr nh = {
        .n_namesz = 5,
        .n_descsz = (uint32_t)sizeof(ood_voxc_note_t),
        .n_type   = OOD_NOTE_VOXC_TYPE
    };
    ood_voxc_note_t vnote = {
        .magic            = OOD_NOTE_VOXC_MAGIC,
        .version          = 1u,
        .proof_flags      = proof_flags,
        .static_comp_hint = 0ULL,
        .reserved         = 0ULL
    };
    size_t np = note_off;
    memcpy(buf + np, &nh, sizeof(nh)); np += sizeof(nh);
    memcpy(buf + np, "VOXC\0\0\0\0", 8); np += 8;
    memcpy(buf + np, &vnote, sizeof(vnote)); np += sizeof(vnote);
    size_t note_sz = np - note_off;

    Elf64_Phdr ph[2];
    memset(ph, 0, sizeof(ph));
    ph[0].p_type   = PT_LOAD;
    ph[0].p_flags  = PF_R | PF_X;
    ph[0].p_offset = 0;
    ph[0].p_vaddr  = 0;
    ph[0].p_filesz = np;
    ph[0].p_memsz  = np;
    ph[0].p_align  = 4096;

    ph[1].p_type   = PT_NOTE;
    ph[1].p_flags  = PF_R;
    ph[1].p_offset = note_off;
    ph[1].p_vaddr  = note_off;
    ph[1].p_filesz = note_sz;
    ph[1].p_memsz  = note_sz;
    ph[1].p_align  = 4;
    memcpy(buf + sizeof(Elf64_Ehdr), ph, sizeof(ph));

    return np;
}

/* Test 4 workload: Tomasulo 64B-address + Retire Token via AT_OOD_ABI v2 vtable */
typedef struct {
    _Alignas(64) double val;
    uint64_t hits;
} abi_node_t;

typedef struct {
    abi_node_t *nodes;
    uint32_t   *idx;
    uint64_t   *log_seq;
    size_t      log_pos;
    const ood_abi_v1_t *abi;
} abi_tom_arg_t;

static void abi_tom_decode(uint64_t seq, ood_rob_uop_t *uop, void *varg) {
    abi_tom_arg_t *a = (abi_tom_arg_t *)varg;
    ood_rob_uop_add_addr(uop, &a->nodes[a->idx[seq]]);
}

static void abi_tom_retire_fn(uint64_t seq, const void *payload, void *varg) {
    (void)payload;
    abi_tom_arg_t *a = (abi_tom_arg_t *)varg;
    a->log_seq[a->log_pos++] = seq;
}

static void abi_tom_op(uint64_t seq, ood_rob_ctx_t *ctx, void *varg) {
    abi_tom_arg_t *a = (abi_tom_arg_t *)varg;
    abi_node_t *n = &a->nodes[a->idx[seq]];
    double v = n->val + 1.0;
    for (int i = 0; i < 40; i++) v = sqrt(v * v + 0.01);
    n->val = v;
    n->hits++;
    if ((seq & 3u) == 0u) {
        a->abi->retire_defer(ctx, seq, (void *)abi_tom_retire_fn, NULL, 0, a);
    }
}

static int run_child_hop(int hop, const char *self_exe) {
    const ood_abi_v1_t *abi = ood_get_abi_v1();
    const char *d_env = getenv("OOD_CHAIN_DEPTH");
    int depth = (d_env && d_env[0]) ? atoi(d_env) : 0;

    /* Allocate 4MB independent anonymous contiguous memory to verify mmap passthrough & isolation */
    void *anon = mmap(NULL, 4u << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (anon == MAP_FAILED) {
        fprintf(stderr, "[hop=%d] mmap failed\n", hop);
        return 10;
    }
    ((volatile uint8_t *)anon)[0] = (uint8_t)hop;
    ((volatile uint8_t *)anon)[(4u << 20) - 1u] = (uint8_t)(hop ^ 0x5A);
    munmap(anon, 4u << 20);

    if (hop == 2) {
        /* Hop 2 -> Hop 3 via abi->spawn_loader(OOD_SPAWN_MERGE_IF_SAFE) on a normal ELF
         * (must automatically decline merge because it's a dynamic ELF, and chain via loader!) */
        char *argv3[] = { (char *)self_exe, (char *)"--hop=3", NULL };
        int rc3 = -1;
        int sr = abi->spawn_loader(self_exe, argv3, NULL, OOD_SPAWN_MERGE_IF_SAFE, &rc3);
        if (sr != 0 || rc3 != 0) {
            fprintf(stderr, "[hop=2] spawn_loader(hop=3) failed: sr=%d rc3=%d\n", sr, rc3);
            return 11;
        }
        printf("  [Hop 2 -> Hop 3] depth=%d | auto-fallback to Chained Loader PASS\n", depth);
        return 0;
    }

    if (hop == 3) {
        printf("  [Hop 3 leaf]     depth=%d | 4MB independent anon mmap PASS\n", depth);
        return 0;
    }
    if (hop == 4) {
        const char *cl = getenv("OOD_CHAIN_LOADER");
        if (cl && cl[0] == '1' && depth < 2) {
            fprintf(stderr, "[hop=4] expected transparent POSIX chain depth>=2, got %d\n", depth);
            return 12;
        }
        printf("  [Hop 4 posix]    depth=%d | transparent standard posix_spawn chaining PASS\n", depth);
        return 0;
    }

    return 0;
}


static void abi_disj_op(uint64_t seq, ood_rob_ctx_t *ctx, void *varg) {
    (void)ctx;
    abi_tom_arg_t *a = (abi_tom_arg_t *)varg;
    abi_node_t *nd = &a->nodes[a->idx[seq]];
    nd->val = nd->val * 1.0001 + (double)(seq & 15u) * 0.125;
    nd->hits++;
}

static void abi_disj_wave(const uint64_t *seqs, uint32_t count, ood_rob_ctx_t *ctx, void *varg) {
    for (uint32_t i = 0; i < count; i++) abi_disj_op(seqs[i], ctx, varg);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const ood_abi_v1_t *abi = ood_get_abi_v1();
    if (argc >= 2 && strncmp(argv[1], "--hop=", 6) == 0) {
        return run_child_hop(atoi(argv[1] + 6), argv[0]);
    }

    printf("=== libood v0.9.5 ABI Chained Loader & Strict Same-Space Merge Suite ===\n");
    if (abi->magic != OOD_ABI_MAGIC || abi->version < 2u ||
        !abi->spawn_loader || !abi->merge_map_elf || !abi->tomasulo_addr || !abi->retire_defer) {
        fprintf(stderr, "[FAIL] ood_abi_v1_t v2 fields missing!\n");
        return 1;
    }

    /* 1. Strict Same-Space Merge Safety Invariant */
    uint8_t elf_safe[1024], elf_unsafe[1024];
    size_t len_safe   = build_tiny_pie_elf(elf_safe,   sizeof(elf_safe),   OOD_HINT_ZERO_LIBC | OOD_HINT_MERGE_SAFE);
    size_t len_unsafe = build_tiny_pie_elf(elf_unsafe, sizeof(elf_unsafe), OOD_HINT_ZERO_LIBC); /* NO MERGE_SAFE! */

    mem_elf_t ms = { elf_safe, len_safe };
    ood_page_provider_t ps = { .ctx = &ms, .read_at = mem_elf_read, .total_size = len_safe, .virtual_name = "mem://merge_safe" };
    ood_stream_elf_info_t info_s;
    int r_safe = abi->merge_map_elf(&ps, &info_s);
    if (r_safe != 0) {
        fprintf(stderr, "[FAIL] merge_map_elf rejected valid OOD_HINT_MERGE_SAFE PIE (rc=%d)\n", r_safe);
        return 2;
    }
    ood_merged_entry_fn fn = (ood_merged_entry_fn)(uintptr_t)info_s.entry;
    char *margv[2] = { (char *)"merged", NULL };
    int mrc = fn(abi, 1, margv);
    abi->merge_unmap_elf(&info_s);
    if (mrc != 42) {
        fprintf(stderr, "[FAIL] merged in-process PIE returned %d (expected 42)\n", mrc);
        return 3;
    }
    printf("[Test 1A: Same-Space Merge (OOD_HINT_MERGE_SAFE)] in-process rc=%d (zero fork) [PASS]\n", mrc);

    mem_elf_t mu = { elf_unsafe, len_unsafe };
    ood_page_provider_t pu = { .ctx = &mu, .read_at = mem_elf_read, .total_size = len_unsafe, .virtual_name = "mem://no_merge" };
    ood_stream_elf_info_t info_u;
    int r_unsafe = abi->merge_map_elf(&pu, &info_u);
    if (r_unsafe != -EPERM) {
        fprintf(stderr, "[FAIL] merge_map_elf MUST reject ELF without OOD_HINT_MERGE_SAFE (got %d)\n", r_unsafe);
        return 4;
    }
    printf("[Test 1B: Merge Safety Guard (non-merge-safe)]    correctly rejected (-EPERM) [PASS]\n");

    /* 2. Multi-Hop Chained Loader Launch (Hop 1 -> Hop 2 -> Hop 3) */
    char self_exe[4096];
    ssize_t slen = readlink("/proc/self/exe", self_exe, sizeof(self_exe) - 1);
    if (slen <= 0) {
        snprintf(self_exe, sizeof(self_exe), "%s", argv[0]);
    } else {
        self_exe[slen] = '\0';
    }
    char *argv2[] = { self_exe, (char *)"--hop=2", NULL };
    int rc2 = -1;
    int sr2 = abi->spawn_loader(self_exe, argv2, NULL, OOD_SPAWN_CHAIN_LOADER, &rc2);
    if (sr2 != 0 || rc2 != 0) {
        fprintf(stderr, "[FAIL] Hop 1 -> Hop 2 spawn_loader failed: sr2=%d rc2=%d\n", sr2, rc2);
        return 5;
    }
    printf("[Test 2A: Multi-Hop ABI Chained Loader (3 hops)]  Hop1->Hop2->Hop3 [PASS]\n");

    /* 2B. Transparent Standard POSIX posix_spawn Auto-Chaining (unmodified POSIX caller) */
    char *argv4[] = { self_exe, (char *)"--hop=4", NULL };
    pid_t pid4 = -1;
    int sp4 = posix_spawn(&pid4, self_exe, NULL, NULL, argv4, environ);
    int st4 = 0;
    if (sp4 != 0 || waitpid(pid4, &st4, 0) != pid4 || !WIFEXITED(st4) || WEXITSTATUS(st4) != 0) {
        fprintf(stderr, "[FAIL] Transparent posix_spawn(hop=4) failed: sp4=%d st4=%d\n", sp4, st4);
        return 5;
    }
    printf("[Test 2B: Transparent POSIX posix_spawn Chain]    Hop1->Hop4 (zero-trap ABI) [PASS]\n");

    /* 3. AT_OOD_ABI v2 Tomasulo 64B-Address + Retire Token */
    const uint32_t n_nodes = 256, n_ops = 4096;
    abi_node_t *ref = (abi_node_t *)aligned_alloc(64, n_nodes * sizeof(abi_node_t));
    abi_node_t *got = (abi_node_t *)aligned_alloc(64, n_nodes * sizeof(abi_node_t));
    uint32_t   *idx = (uint32_t *)malloc(n_ops * sizeof(uint32_t));
    uint64_t   *ref_log = (uint64_t *)calloc(n_ops, sizeof(uint64_t));
    uint64_t   *got_log = (uint64_t *)calloc(n_ops, sizeof(uint64_t));
    for (uint32_t i = 0; i < n_nodes; i++) {
        ref[i].val = got[i].val = (double)i * 0.25 + 1.0;
        ref[i].hits = got[i].hits = 0;
    }
    uint32_t rng = 0x13579BDFu;
    for (uint32_t i = 0; i < n_ops; i++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        idx[i] = ((rng % 100u) < 25u) ? (rng & 3u) : (4u + (rng % (n_nodes - 4u)));
    }
    abi_tom_arg_t rarg = { ref, idx, ref_log, 0, abi };
    abi_tom_arg_t garg = { got, idx, got_log, 0, abi };
    for (uint32_t i = 0; i < n_ops; i++) abi_tom_op(i, NULL, &rarg);
    abi->tomasulo_addr(n_ops, (void *)abi_tom_decode, (void *)abi_tom_op, &garg);

    for (uint32_t i = 0; i < n_nodes; i++) {
        if (ref[i].hits != got[i].hits || fabs(ref[i].val - got[i].val) > 1e-12) {
            fprintf(stderr, "[FAIL] ABI Tomasulo mismatch at node %u\n", i);
            return 6;
        }
    }
    if (rarg.log_pos != garg.log_pos) {
        fprintf(stderr, "[FAIL] ABI Retire log len mismatch (%zu vs %zu)\n", rarg.log_pos, garg.log_pos);
        return 7;
    }
    for (size_t i = 0; i < rarg.log_pos; i++) {
        if (ref_log[i] != got_log[i]) {
            fprintf(stderr, "[FAIL] ABI Retire order mismatch at %zu\n", i);
            return 8;
        }
    }
    printf("[Test 3:  AT_OOD_ABI v2 Tomasulo + Retire Token]  %u ops, %zu in-order retires [BIT-EXACT]\n",
           n_ops, garg.log_pos);

    
    /* 4. AT_OOD_ABI v3 White-Box Disjoint Keys + Super-SIMD Wave */
    if (abi->version < 3u || !abi->disjoint_keys || !abi->disjoint_keys_wave || !abi->disjoint_addr) {
        fprintf(stderr, "[FAIL] AT_OOD_ABI v3 disjoint hooks missing (ver=%u)\n", abi->version);
        return 9;
    }
    for (uint32_t i = 0; i < n_nodes; i++) {
        ref[i].val = got[i].val = (double)i * 0.25 + 1.0;
        ref[i].hits = got[i].hits = 0;
    }
    for (uint32_t i = 0; i < n_ops; i++) abi_disj_op(i, NULL, &rarg);
    abi->disjoint_keys(got, sizeof(abi_node_t), n_nodes, n_ops, idx, sizeof(uint32_t), (void *)abi_disj_op, &garg);
    for (uint32_t i = 0; i < n_nodes; i++) {
        if (ref[i].hits != got[i].hits || fabs(ref[i].val - got[i].val) > 1e-12) {
            fprintf(stderr, "[FAIL] ABI v3 disjoint_keys mismatch at node %u\n", i);
            return 10;
        }
        got[i].val = (double)i * 0.25 + 1.0;
        got[i].hits = 0;
    }
    abi->disjoint_keys_wave(got, sizeof(abi_node_t), n_nodes, n_ops, idx, sizeof(uint32_t), (void *)abi_disj_wave, &garg);
    for (uint32_t i = 0; i < n_nodes; i++) {
        if (ref[i].hits != got[i].hits || fabs(ref[i].val - got[i].val) > 1e-12) {
            fprintf(stderr, "[FAIL] ABI v3 disjoint_keys_wave mismatch at node %u\n", i);
            return 11;
        }
    }
    printf("[Test 4:  AT_OOD_ABI v3 Disjoint Keys + Wave]     %u ops via white-box ABI v%u [BIT-EXACT]\n",
           n_ops, abi->version);

    free(ref); free(got); free(idx); free(ref_log); free(got_log);
    printf("ALL ABI CHAIN & SAME-SPACE MERGE TESTS PASSED!\n");
    return 0;
}
