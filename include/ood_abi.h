/*
 * libood v0.9.0 - Ecosystem Micro-ABI, External Arena Hooks & Streaming ELF Contract
 *
 * Zero-dependency C11 contract connecting:
 *   - voxc       : AT_OOD_ABI auxv injection for zero-libc static ELFs + .note.voxc proof hints + 1-bit Boolean GEMM
 *   - libcfs/cpenc: ood_page_provider_t zero-disk streaming ELF loader + automatic INT8 GEMM hook binding
 *   - vk         : ood_alloc_hooks_t 4-region zero-copy arena injection + pre-signed Host plugin vtable
 *
 * Strictly decoupled: no cross-repo #includes or link-time dependencies.
 */
#ifndef LIBOOD_OOD_ABI_H
#define LIBOOD_OOD_ABI_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Stable Micro-ABI Identity & Linux auxv Extension
 * ========================================================================= */
#define OOD_ABI_MAGIC         0x4F4F4431u /* "OOD1" */
#define OOD_ABI_VERSION       3u

/* Custom Linux auxv key injected by libood_engine.so into loaded ELFs.
 * Static zero-libc ELFs (e.g. voxc build-elf) scan auxv for AT_OOD_ABI;
 * if present, a_un.a_val is a valid `const ood_abi_v1_t *`. If absent,
 * the binary runs standalone with its own lightweight fallback. */
#define AT_OOD_ABI            0x4F4Fu

struct ood_abi_v1;

/* =========================================================================
 * 2. Optional .note.voxc ELF PT_NOTE Proof Descriptor (32 bytes)
 * ========================================================================= */
#define OOD_NOTE_VOXC_NAME    "VOXC"
#define OOD_NOTE_VOXC_TYPE    0x564F5801u
#define OOD_NOTE_VOXC_MAGIC   0x564F5843u /* "VOXC" */

/* Proof flags emitted by voxc 3D spacetime voxel solver */
#define OOD_HINT_NONE           0ULL
#define OOD_HINT_DISJOINT       (1ULL << 0) /* 3D proof: zero data-race / disjoint writes -> ROB Zero-Squash Fast Path */
#define OOD_HINT_ZERO_LIBC      (1ULL << 1) /* Pure static syscall-only ELF (no ld-linux / no libc) */
#define OOD_HINT_HAS_DYN_ISLAND (1ULL << 2) /* Contains dynamic island fallback */
#define OOD_HINT_SIMD_CLEAN     (1ULL << 3) /* Loops are SIMD-aligned & vectorization-clean */
#define OOD_HINT_MERGE_SAFE     (1ULL << 4) /* Pure Arena / no independent anonymous mmap -> safe for same-space merge */

/* Flags for ood_abi_spawn_loader() */
#define OOD_SPAWN_CHAIN_LOADER  0u          /* Always launch via libood loader in independent VA space */
#define OOD_SPAWN_MERGE_IF_SAFE (1u << 0)   /* Merge into current VA space ONLY if ood_elf_is_merge_safe() holds */

typedef struct {
    uint32_t magic;            /* OOD_NOTE_VOXC_MAGIC ("VOXC") */
    uint32_t version;          /* 1 */
    uint64_t proof_flags;      /* Bitmask of OOD_HINT_* */
    uint64_t static_comp_hint; /* Optional static conflict-component / hot-domain hint */
    uint64_t reserved;         /* Must be 0 */
} ood_voxc_note_t;

/* =========================================================================
 * 3. External Arena / Memory Allocation Hooks (for vk 4-Region Zero-Copy)
 * ========================================================================= */
typedef struct {
    void *ctx;
    void *(*alloc_aligned)(void *ctx, size_t alignment, size_t size);
    void  (*free_mem)(void *ctx, void *ptr, size_t size);
    void *(*map_pages)(void *ctx, void *hint, size_t size, int prot);
    int   (*unmap_pages)(void *ctx, void *addr, size_t size);
} ood_alloc_hooks_t;

/* Install or reset (hooks == NULL) custom arena/page allocator hooks.
 * Thread-safe; call before loading ELFs or allocating pooled buffers. */
int   ood_set_alloc_hooks(const ood_alloc_hooks_t *hooks);
void  ood_get_alloc_hooks(ood_alloc_hooks_t *out);

void *ood_arena_alloc(size_t alignment, size_t size);
void  ood_arena_free(void *ptr, size_t size);
void *ood_arena_map(void *hint, size_t size, int prot);
int   ood_arena_unmap(void *addr, size_t size);

/* =========================================================================
 * 4. Zero-Disk Streaming Page Provider (for libcfs / cpenc / memfd)
 * ========================================================================= */
typedef ssize_t (*ood_page_read_fn)(void *ctx, uint64_t offset, size_t len, void *dst);

typedef struct {
    void            *ctx;
    ood_page_read_fn read_at;
    uint64_t         total_size;
    const char      *virtual_name; /* e.g. "cfs://bundle.cfs/app.elf" or "voxc://mem" */
} ood_page_provider_t;

typedef struct {
    void     *base_mem;
    size_t    total_span;
    uintptr_t load_bias;
    uintptr_t entry;
    uintptr_t phdr_addr;
    uint16_t  phent;
    uint16_t  phnum;
    bool      is_pie;
    bool      has_interp;
    bool      has_tls;
    bool      has_voxc_note;
    uint64_t  voxc_proof_flags;
    uint64_t  voxc_comp_hint;
    size_t    bytes_streamed;
} ood_stream_elf_info_t;

/* Map an ELF64 image directly from a page-streaming callback (zero disk I/O).
 * Returns 0 on success, -1 on error. Release with ood_elf_unmap_stream(). */
int  ood_elf_map_stream(const ood_page_provider_t *provider, ood_stream_elf_info_t *out_info);
void ood_elf_unmap_stream(const ood_stream_elf_info_t *info);

/* Returns true iff the mapped ELF is PIE, has no PT_INTERP/PT_TLS, and explicitly
 * carries OOD_HINT_MERGE_SAFE (no independent anonymous memory / private heap). */
static inline bool ood_elf_is_merge_safe(const ood_stream_elf_info_t *info) {
    return info && info->is_pie && !info->has_interp && !info->has_tls &&
           ((info->voxc_proof_flags & OOD_HINT_MERGE_SAFE) != 0ULL);
}

/* Merged in-process ELF entry signature when invoked via OOD_SPAWN_MERGE_IF_SAFE */
typedef int (*ood_merged_entry_fn)(const struct ood_abi_v1 *abi, int argc, char *const argv[]);

/* Map and immediately jump into a streamed ELF64 image (injecting AT_OOD_ABI). */
void __attribute__((noreturn)) ood_elf_exec_stream(const ood_page_provider_t *provider,
                                                   int target_argc, char **target_argv,
                                                   char **envp, int verbose);

/* Parse an ELF PT_NOTE payload buffer for an OOD_NOTE_VOXC_TYPE descriptor.
 * Returns true if a valid VOXC note was found. */
bool ood_parse_voxc_note(const uint8_t *note_buf, size_t note_len, ood_voxc_note_t *out_note);

/* =========================================================================
 * 5. Universal Magic-Header Target Classifier
 * ========================================================================= */
typedef enum {
    OOD_TARGET_UNKNOWN   = 0,
    OOD_TARGET_ELF64     = 1, /* \x7fELF (64-bit) */
    OOD_TARGET_CFS       = 2, /* libcfs single-file container ("CFS1" / "LCFS" / .cfs) */
    OOD_TARGET_CPENC     = 3, /* cpenc compressed payload ("CPEN" / "CPEC" / .cpenc) */
    OOD_TARGET_SOURCE_PY = 4, /* Python source (.py) -> optional voxc build-elf */
    OOD_TARGET_SOURCE_JS = 5, /* JavaScript source (.js/.mjs) -> optional voxc */
    OOD_TARGET_SOURCE_C  = 6  /* C / LLVM IR source (.c/.ll) -> optional voxc */
} ood_target_kind_t;

ood_target_kind_t ood_detect_target_kind(const char *path, const uint8_t *head, size_t head_len);
const char       *ood_target_kind_name(ood_target_kind_t kind);

/* =========================================================================
 * 6. Stable Micro-ABI Vtable (ood_abi_v1_t)
 *    Fixed-layout function pointer table passed via AT_OOD_ABI or Host Plugin.
 * ========================================================================= */
typedef void (*ood_abi_range_fn)(uint64_t begin, uint64_t end, uint32_t worker_id, void *arg);

typedef struct ood_abi_v1 {
    uint32_t magic;              /* OOD_ABI_MAGIC ("OOD1") */
    uint32_t version;            /* OOD_ABI_VERSION (1) */
    uint32_t struct_size;        /* sizeof(ood_abi_v1_t) */
    uint32_t cpu_threads;        /* Logical workers available in Big-CPU pool */
    uint64_t active_proof_flags; /* Active .note.voxc proof_flags for current image */

    /* Parallel Big-CPU range dispatch (uses global/default pool) */
    void (*parallel_for)(uint64_t total_iters, ood_abi_range_fn fn, void *arg);

    /* 1-bit Boolean GEMM: C[M, N_words] = A[M, K_words] (bool_matmul) B[K, N_words] */
    void (*gemm_bool)(int M, int N, int K,
                      const uint64_t *A_bits, int lda_words,
                      const uint64_t *B_bits, int ldb_words,
                      uint64_t *C_bits, int ldc_words);

    /* INT8 VNNI GEMM (direct float A, B -> C using internal Big-CPU pool) */
    void (*gemm_i8_f32)(int M, int N, int K,
                        const float *A, int lda,
                        const float *B, int ldb,
                        float *C, int ldc);

    /* External Arena allocation hooks (routes to vk shared pages if bound) */
    void *(*arena_alloc)(size_t alignment, size_t size);
    void  (*arena_free)(void *ptr, size_t size);

    /* Query current .note.voxc proof flags */
    uint64_t (*get_proof_flags)(void);

    /* v2 ABI extensions (backward-compatible tail; check struct_size / version >= 2) */
    int  (*spawn_loader)(const char *path, char *const argv[], char *const envp[],
                         uint32_t flags, int *out_exit_code);
    int  (*merge_map_elf)(const ood_page_provider_t *provider, ood_stream_elf_info_t *out_info);
    void (*merge_unmap_elf)(const ood_stream_elf_info_t *info);
    void (*tomasulo_addr)(uint64_t total_ops, void *decode_fn, void *op_fn, void *user_arg);
    void (*tomasulo_wave)(uint64_t total_ops, void *decode_fn, void *wave_fn, void *user_arg);
    void (*retire_defer)(void *ctx, uint64_t seq, void *fn,
                         const void *payload, size_t payload_bytes, void *user_arg);
    uint64_t (*managed_anon_bytes)(void);
    /* v3 ABI extensions (backward-compatible tail; check version >= 3 / struct_size):
     * White-box Zero-Collision Disjoint + Big-Cache K=8 MLP + In-Core Super-SIMD Wave */
    void (*disjoint_addr)(uint64_t total_ops, void *decode_fn, void *op_fn, void *user_arg);
    void (*disjoint_keys)(void *objects, size_t obj_stride, uint32_t num_objects,
                          uint64_t total_ops, const void *key_base, size_t key_stride,
                          void *op_fn, void *user_arg);
    void (*disjoint_keys_wave)(void *objects, size_t obj_stride, uint32_t num_objects,
                               uint64_t total_ops, const void *key_base, size_t key_stride,
                               void *wave_fn, void *user_arg);
    void (*causal_pairs_wave)(void *objects, size_t obj_stride, uint32_t num_objects,
                              uint64_t total_ops, const void *key0_base, const void *key1_base,
                              size_t key_stride, void *wave_fn, void *user_arg);
} ood_abi_v1_t;

/* Retrieve process-global stable ABI vtable (safe to call from Host plugins & ELFs). */
const ood_abi_v1_t *ood_get_abi_v1(void);

/* Update active .note.voxc proof flags (called internally by loader or test harness). */
void ood_abi_set_proof_flags(uint64_t flags);

/* Explicit chained loader spawn (or same-space merge if OOD_SPAWN_MERGE_IF_SAFE & merge-safe). */
int ood_abi_spawn_loader(const char *path, char *const argv[], char *const envp[],
                         uint32_t flags, int *out_exit_code);

/* Strict same-space ELF merge mapper: rejects any ELF that fails ood_elf_is_merge_safe(). */
int ood_abi_merge_map_elf(const ood_page_provider_t *provider, ood_stream_elf_info_t *out_info);
void ood_abi_merge_unmap_elf(const ood_stream_elf_info_t *info);

/* Anonymous contiguous memory ledger tracked by libood ABI / mmap fulfillment. */
void     ood_abi_record_anon_bytes(size_t bytes);
uint64_t ood_abi_managed_anon_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* LIBOOD_OOD_ABI_H */
