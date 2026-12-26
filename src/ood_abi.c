/*
 * libood v0.9.0 - Ecosystem Micro-ABI, External Arena Hooks & Zero-Disk Streaming ELF Loader
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ood.h"
#include "ood_gemm.h"

#include <elf.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define OOD_PAGE_SIZE_U64 4096ULL
#define OOD_PAGE_DOWN(x)  ((x) & ~(OOD_PAGE_SIZE_U64 - 1ULL))
#define OOD_PAGE_UP(x)    (((x) + OOD_PAGE_SIZE_U64 - 1ULL) & ~(OOD_PAGE_SIZE_U64 - 1ULL))

/* =========================================================================
 * 1. External Arena / Memory Allocation Hooks (vk 4-Region Zero-Copy)
 * ========================================================================= */
static pthread_mutex_t   g_arena_lock    = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t   g_abi_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t    g_abi_atfork_once = PTHREAD_ONCE_INIT;
static ood_alloc_hooks_t g_arena_hooks   = { NULL, NULL, NULL, NULL, NULL };
static _Atomic int       g_arena_hooks_active = 0;

static void ood_abi_atfork_prepare(void) {
    pthread_mutex_lock(&g_arena_lock);
    pthread_mutex_lock(&g_abi_pool_lock);
}

static void ood_abi_atfork_parent(void) {
    pthread_mutex_unlock(&g_abi_pool_lock);
    pthread_mutex_unlock(&g_arena_lock);
}

static void ood_abi_atfork_child(void) {
    pthread_mutex_init(&g_arena_lock, NULL);
    pthread_mutex_init(&g_abi_pool_lock, NULL);
}

static void ood_abi_register_atfork(void) {
    pthread_atfork(ood_abi_atfork_prepare, ood_abi_atfork_parent, ood_abi_atfork_child);
}

int ood_set_alloc_hooks(const ood_alloc_hooks_t *hooks) {
    pthread_once(&g_abi_atfork_once, ood_abi_register_atfork);
    pthread_mutex_lock(&g_arena_lock);
    int active = 0;
    if (hooks) {
        g_arena_hooks = *hooks;
        active = (hooks->alloc_aligned || hooks->free_mem ||
                  hooks->map_pages || hooks->unmap_pages) ? 1 : 0;
    } else {
        memset(&g_arena_hooks, 0, sizeof(g_arena_hooks));
    }
    atomic_store_explicit(&g_arena_hooks_active, active, memory_order_release);
    pthread_mutex_unlock(&g_arena_lock);
    return 0;
}

void ood_get_alloc_hooks(ood_alloc_hooks_t *out) {
    if (!out) return;
    pthread_mutex_lock(&g_arena_lock);
    *out = g_arena_hooks;
    pthread_mutex_unlock(&g_arena_lock);
}

void *ood_arena_alloc(size_t alignment, size_t size) {
    if (size == 0) size = 1;
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    if (__builtin_expect(atomic_load_explicit(&g_arena_hooks_active, memory_order_acquire), 0)) {
        pthread_mutex_lock(&g_arena_lock);
        ood_alloc_hooks_t h = g_arena_hooks;
        pthread_mutex_unlock(&g_arena_lock);
        if (h.alloc_aligned) {
            return h.alloc_aligned(h.ctx, alignment, size);
        }
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, alignment, size) != 0) return NULL;
    return ptr;
}

void ood_arena_free(void *ptr, size_t size) {
    if (!ptr) return;
    if (__builtin_expect(atomic_load_explicit(&g_arena_hooks_active, memory_order_acquire), 0)) {
        pthread_mutex_lock(&g_arena_lock);
        ood_alloc_hooks_t h = g_arena_hooks;
        pthread_mutex_unlock(&g_arena_lock);
        if (h.free_mem) {
            h.free_mem(h.ctx, ptr, size);
            return;
        }
    }
    (void)size;
    free(ptr);
}

void *ood_arena_map(void *hint, size_t size, int prot) {
    if (size == 0) return MAP_FAILED;
    if (__builtin_expect(atomic_load_explicit(&g_arena_hooks_active, memory_order_acquire), 0)) {
        pthread_mutex_lock(&g_arena_lock);
        ood_alloc_hooks_t h = g_arena_hooks;
        pthread_mutex_unlock(&g_arena_lock);
        if (h.map_pages) {
            void *p = h.map_pages(h.ctx, hint, size, prot);
            return p ? p : MAP_FAILED;
        }
    }
    int flags = MAP_PRIVATE | MAP_ANONYMOUS | (hint ? MAP_FIXED : 0);
    return mmap(hint, size, prot, flags, -1, 0);
}

int ood_arena_unmap(void *addr, size_t size) {
    if (!addr || size == 0) return 0;
    if (__builtin_expect(atomic_load_explicit(&g_arena_hooks_active, memory_order_acquire), 0)) {
        pthread_mutex_lock(&g_arena_lock);
        ood_alloc_hooks_t h = g_arena_hooks;
        pthread_mutex_unlock(&g_arena_lock);
        if (h.unmap_pages) {
            return h.unmap_pages(h.ctx, addr, size);
        }
    }
    return munmap(addr, size);
}

/* =========================================================================
 * 2. .note.voxc ELF PT_NOTE Parser
 * ========================================================================= */
bool ood_parse_voxc_note(const uint8_t *note_buf, size_t note_len, ood_voxc_note_t *out_note) {
    if (!note_buf || note_len < sizeof(Elf64_Nhdr)) return false;
    size_t pos = 0;
    while (pos + sizeof(Elf64_Nhdr) <= note_len) {
        Elf64_Nhdr nh;
        memcpy(&nh, note_buf + pos, sizeof(nh));
        pos += sizeof(nh);

        size_t name_sz      = (size_t)nh.n_namesz;
        size_t name_aligned = (name_sz + 3u) & ~3u;
        size_t desc_sz      = (size_t)nh.n_descsz;
        size_t desc_aligned = (desc_sz + 3u) & ~3u;

        if (name_aligned > note_len - pos) break;
        const uint8_t *name_ptr = note_buf + pos;
        pos += name_aligned;

        if (desc_aligned > note_len - pos && desc_sz > note_len - pos) break;
        const uint8_t *desc_ptr = note_buf + pos;
        pos += (desc_aligned <= note_len - pos) ? desc_aligned : desc_sz;

        if (nh.n_type == OOD_NOTE_VOXC_TYPE &&
            name_sz >= 4u &&
            memcmp(name_ptr, OOD_NOTE_VOXC_NAME, 4u) == 0 &&
            desc_sz >= sizeof(ood_voxc_note_t)) {
            ood_voxc_note_t tmp;
            memcpy(&tmp, desc_ptr, sizeof(tmp));
            if (tmp.magic == OOD_NOTE_VOXC_MAGIC && tmp.version >= 1u) {
                if (out_note) *out_note = tmp;
                return true;
            }
        }
    }
    return false;
}

/* =========================================================================
 * 3. Universal Magic-Header Target Classifier
 * ========================================================================= */
static bool ood_has_ext(const char *path, const char *ext) {
    if (!path || !ext) return false;
    size_t lp = strlen(path);
    size_t le = strlen(ext);
    if (lp < le) return false;
    return strcmp(path + (lp - le), ext) == 0;
}

ood_target_kind_t ood_detect_target_kind(const char *path, const uint8_t *head, size_t head_len) {
    if (head && head_len >= 5u) {
        if (head[0] == 0x7Fu && head[1] == 'E' && head[2] == 'L' && head[3] == 'F' &&
            head[4] == ELFCLASS64) {
            return OOD_TARGET_ELF64;
        }
    }
    if (head && head_len >= 4u) {
        if (memcmp(head, "CFS1", 4) == 0 || memcmp(head, "LCFS", 4) == 0) {
            return OOD_TARGET_CFS;
        }
        if (memcmp(head, "CPEN", 4) == 0 || memcmp(head, "CPEC", 4) == 0) {
            return OOD_TARGET_CPENC;
        }
    }
    if (path) {
        if (ood_has_ext(path, ".cfs"))   return OOD_TARGET_CFS;
        if (ood_has_ext(path, ".cpenc")) return OOD_TARGET_CPENC;
        if (ood_has_ext(path, ".py"))    return OOD_TARGET_SOURCE_PY;
        if (ood_has_ext(path, ".js") || ood_has_ext(path, ".mjs")) return OOD_TARGET_SOURCE_JS;
        if (ood_has_ext(path, ".c")  || ood_has_ext(path, ".ll"))  return OOD_TARGET_SOURCE_C;
    }
    return OOD_TARGET_UNKNOWN;
}

const char *ood_target_kind_name(ood_target_kind_t kind) {
    switch (kind) {
        case OOD_TARGET_ELF64:     return "ELF64";
        case OOD_TARGET_CFS:       return "LIBCFS";
        case OOD_TARGET_CPENC:     return "CPENC";
        case OOD_TARGET_SOURCE_PY: return "PYTHON_SRC";
        case OOD_TARGET_SOURCE_JS: return "JS_SRC";
        case OOD_TARGET_SOURCE_C:  return "C_OR_LL_SRC";
        default:                   return "UNKNOWN";
    }
}

/* =========================================================================
 * 4. Zero-Disk Streaming ELF64 Mapper (ood_elf_map_stream)
 * ========================================================================= */
static int ood_stream_read_exact(const ood_page_provider_t *prov, uint64_t off, size_t len, void *dst) {
    uint8_t *p = (uint8_t *)dst;
    size_t left = len;
    uint64_t cur = off;
    while (left > 0) {
        ssize_t r = prov->read_at(prov->ctx, cur, left, p);
        if (r <= 0) return -1;
        p    += (size_t)r;
        cur  += (uint64_t)r;
        left -= (size_t)r;
    }
    return 0;
}

int ood_elf_map_stream(const ood_page_provider_t *provider, ood_stream_elf_info_t *out_info) {
    if (!provider || !provider->read_at || !out_info) return -1;
    memset(out_info, 0, sizeof(*out_info));

    Elf64_Ehdr ehdr;
    if (ood_stream_read_exact(provider, 0, sizeof(ehdr), &ehdr) != 0) return -1;
    out_info->bytes_streamed += sizeof(ehdr);

    if (memcmp(ehdr.e_ident, ELFMAG, SELFMAG) != 0 ||
        ehdr.e_ident[EI_CLASS] != ELFCLASS64 ||
        #if defined(__aarch64__)
        ehdr.e_machine != EM_AARCH64 ||
#else
        ehdr.e_machine != EM_X86_64 ||
#endif
        ehdr.e_phnum == 0 ||
        ehdr.e_phentsize != sizeof(Elf64_Phdr)) {
        return -1;
    }

    size_t phdr_sz = (size_t)ehdr.e_phnum * sizeof(Elf64_Phdr);
    Elf64_Phdr *phdrs = (Elf64_Phdr *)ood_arena_alloc(16, phdr_sz);
    if (!phdrs) return -1;

    if (ood_stream_read_exact(provider, ehdr.e_phoff, phdr_sz, phdrs) != 0) {
        ood_arena_free(phdrs, phdr_sz);
        return -1;
    }
    out_info->bytes_streamed += phdr_sz;

    uint64_t min_va = UINT64_MAX;
    uint64_t max_va = 0;

    for (uint16_t i = 0; i < ehdr.e_phnum; i++) {
        if (phdrs[i].p_type == PT_LOAD) {
            if (phdrs[i].p_filesz > phdrs[i].p_memsz ||
                phdrs[i].p_vaddr + phdrs[i].p_memsz < phdrs[i].p_vaddr) {
                ood_arena_free(phdrs, phdr_sz);
                return -1;
            }
            uint64_t lo = OOD_PAGE_DOWN(phdrs[i].p_vaddr);
            uint64_t hi = OOD_PAGE_UP(phdrs[i].p_vaddr + phdrs[i].p_memsz);
            if (hi < lo) {
                ood_arena_free(phdrs, phdr_sz);
                return -1;
            }
            if (lo < min_va) min_va = lo;
            if (hi > max_va) max_va = hi;
        } else if (phdrs[i].p_type == PT_INTERP && phdrs[i].p_filesz > 0) {
            out_info->has_interp = true;
        } else if (phdrs[i].p_type == PT_TLS && phdrs[i].p_memsz > 0) {
            out_info->has_tls = true;
        } else if (phdrs[i].p_type == PT_NOTE && phdrs[i].p_filesz > 0 && phdrs[i].p_filesz <= 65536u) {
            uint8_t *nbuf = (uint8_t *)ood_arena_alloc(16, (size_t)phdrs[i].p_filesz);
            if (nbuf) {
                if (ood_stream_read_exact(provider, phdrs[i].p_offset, (size_t)phdrs[i].p_filesz, nbuf) == 0) {
                    out_info->bytes_streamed += (size_t)phdrs[i].p_filesz;
                    ood_voxc_note_t vnote;
                    if (ood_parse_voxc_note(nbuf, (size_t)phdrs[i].p_filesz, &vnote)) {
                        out_info->has_voxc_note    = true;
                        out_info->voxc_proof_flags = vnote.proof_flags;
                        out_info->voxc_comp_hint   = vnote.static_comp_hint;
                    }
                }
                ood_arena_free(nbuf, (size_t)phdrs[i].p_filesz);
            }
        }
    }

    if (min_va == UINT64_MAX || max_va <= min_va) {
        ood_arena_free(phdrs, phdr_sz);
        return -1;
    }

    size_t total_span = (size_t)(max_va - min_va);
    void *hint = (ehdr.e_type == ET_EXEC) ? (void *)(uintptr_t)min_va : NULL;
    void *base_mem = ood_arena_map(hint, total_span, PROT_READ | PROT_WRITE);
    if (base_mem == MAP_FAILED) {
        ood_arena_free(phdrs, phdr_sz);
        return -1;
    }

    uintptr_t load_bias = (ehdr.e_type == ET_DYN) ? ((uintptr_t)base_mem - (uintptr_t)min_va) : 0;
    uintptr_t phdr_in_mem = 0;

    /* Pass 1: stream all PT_LOAD bytes while base_mem is PROT_READ|PROT_WRITE */
    for (uint16_t i = 0; i < ehdr.e_phnum; i++) {
        if (phdrs[i].p_type != PT_LOAD) continue;

        uint8_t *dst = (uint8_t *)(load_bias + (uintptr_t)phdrs[i].p_vaddr);

        if (phdrs[i].p_filesz > 0) {
            if (ood_stream_read_exact(provider, phdrs[i].p_offset, (size_t)phdrs[i].p_filesz, dst) != 0) {
                ood_arena_unmap(base_mem, total_span);
                ood_arena_free(phdrs, phdr_sz);
                return -1;
            }
            out_info->bytes_streamed += (size_t)phdrs[i].p_filesz;
        }
        if (phdrs[i].p_memsz > phdrs[i].p_filesz) {
            memset(dst + phdrs[i].p_filesz, 0, (size_t)(phdrs[i].p_memsz - phdrs[i].p_filesz));
        }

        if (phdrs[i].p_offset <= ehdr.e_phoff &&
            ehdr.e_phoff < phdrs[i].p_offset + phdrs[i].p_filesz) {
            phdr_in_mem = load_bias + (uintptr_t)phdrs[i].p_vaddr + (uintptr_t)(ehdr.e_phoff - phdrs[i].p_offset);
        }
    }

    /* Pass 2: apply final segment permissions after all copies finish (merges shared boundary pages) */
    for (uint16_t i = 0; i < ehdr.e_phnum; i++) {
        if (phdrs[i].p_type != PT_LOAD || phdrs[i].p_memsz == 0) continue;
        uint64_t seg_lo = OOD_PAGE_DOWN(phdrs[i].p_vaddr);
        uint64_t seg_hi = OOD_PAGE_UP(phdrs[i].p_vaddr + phdrs[i].p_memsz);
        int prot = 0;
        if (phdrs[i].p_flags & PF_R) prot |= PROT_READ;
        if (phdrs[i].p_flags & PF_W) prot |= PROT_WRITE;
        if (phdrs[i].p_flags & PF_X) prot |= PROT_EXEC;
        for (uint16_t j = 0; j < ehdr.e_phnum; j++) {
            if (j == i || phdrs[j].p_type != PT_LOAD || phdrs[j].p_memsz == 0) continue;
            uint64_t jlo = OOD_PAGE_DOWN(phdrs[j].p_vaddr);
            uint64_t jhi = OOD_PAGE_UP(phdrs[j].p_vaddr + phdrs[j].p_memsz);
            if (jlo < seg_hi && jhi > seg_lo) {
                if (phdrs[j].p_flags & PF_R) prot |= PROT_READ;
                if (phdrs[j].p_flags & PF_W) prot |= PROT_WRITE;
                if (phdrs[j].p_flags & PF_X) prot |= PROT_EXEC;
            }
        }
        if (mprotect((void *)(load_bias + (uintptr_t)seg_lo), (size_t)(seg_hi - seg_lo), prot) != 0) {
            ood_arena_unmap(base_mem, total_span);
            ood_arena_free(phdrs, phdr_sz);
            return -1;
        }
    }

    out_info->base_mem   = base_mem;
    out_info->total_span = total_span;
    out_info->load_bias  = load_bias;
    out_info->entry      = load_bias + (uintptr_t)ehdr.e_entry;
    out_info->phdr_addr  = phdr_in_mem ? phdr_in_mem : (load_bias + (uintptr_t)min_va + (uintptr_t)ehdr.e_phoff);
    out_info->phent      = ehdr.e_phentsize;
    out_info->phnum      = ehdr.e_phnum;

    ood_arena_free(phdrs, phdr_sz);
    return 0;
}

void ood_elf_unmap_stream(const ood_stream_elf_info_t *info) {
    if (!info || !info->base_mem || info->total_span == 0) return;
    ood_arena_unmap(info->base_mem, info->total_span);
}

/* =========================================================================
 * 5. Process-Global Stable Micro-ABI Vtable (ood_abi_v1_t)
 * ========================================================================= */
extern ood_cpu_pool_t *ood_engine_shared_pool(void) __attribute__((weak));

static ood_cpu_pool_t *g_abi_pool      = NULL;
static _Atomic uint64_t g_abi_proof_flags = 0ULL;

static ood_cpu_pool_t *ood_abi_ensure_pool(void) {
    if (ood_engine_shared_pool) {
        ood_cpu_pool_t *ep = ood_engine_shared_pool();
        if (ep) return ep;
    }
    ood_cpu_pool_t *p = __atomic_load_n(&g_abi_pool, __ATOMIC_ACQUIRE);
    if (p) return p;
    pthread_once(&g_abi_atfork_once, ood_abi_register_atfork);
    pthread_mutex_lock(&g_abi_pool_lock);
    p = g_abi_pool;
    if (!p) {
        p = ood_cpu_create(NULL);
        __atomic_store_n(&g_abi_pool, p, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_abi_pool_lock);
    return p;
}

typedef struct { ood_abi_range_fn fn; void *arg; } ood_abi_pfor_bridge_t;
static void ood_abi_pfor_trampoline(uint32_t wid, size_t begin, size_t end, void *vctx) {
    ood_abi_pfor_bridge_t *b = (ood_abi_pfor_bridge_t *)vctx;
    b->fn((uint64_t)begin, (uint64_t)end, wid, b->arg);
}
static void ood_abi_parallel_for_impl(uint64_t total_iters, ood_abi_range_fn fn, void *arg) {
    if (!fn || total_iters == 0) return;
    ood_cpu_pool_t *pool = ood_abi_ensure_pool();
    if (pool && ood_cpu_num_threads(pool) > 1u) {
        ood_abi_pfor_bridge_t br = { .fn = fn, .arg = arg };
        ood_dispatch_opts_t opts = { .policy = OOD_POLICY_AUTO, .grain_size = 64, .expected_skew = 0 };
        ood_cpu_parallel_for(pool, (size_t)total_iters, &opts, ood_abi_pfor_trampoline, &br);
    } else {
        fn(0, total_iters, 0, arg);
    }
}

static void ood_abi_gemm_bool_impl(int M, int N, int K,
                                   const uint64_t *A_bits, int lda_words,
                                   const uint64_t *B_bits, int ldb_words,
                                   uint64_t *C_bits, int ldc_words) {
    ood_cpu_pool_t *pool = (M >= 16) ? ood_abi_ensure_pool() : NULL;
    ood_gemm_bool(pool, M, N, K, A_bits, lda_words, B_bits, ldb_words, C_bits, ldc_words);
}

static void ood_abi_gemm_i8_f32_impl(int M, int N, int K,
                                     const float *A, int lda,
                                     const float *B, int ldb,
                                     float *C, int ldc) {
    ood_cpu_pool_t *pool = ood_abi_ensure_pool();
    ood_gemm_f32(pool, OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS, M, N, K,
                 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
}

static uint64_t ood_abi_get_proof_flags_impl(void) {
    return atomic_load_explicit(&g_abi_proof_flags, memory_order_acquire);
}

static ood_abi_v1_t g_ood_abi_v1 = {
    .magic              = OOD_ABI_MAGIC,
    .version            = OOD_ABI_VERSION,
    .struct_size        = (uint32_t)sizeof(ood_abi_v1_t),
    .cpu_threads        = 1u,
    .active_proof_flags = 0ULL,
    .parallel_for       = ood_abi_parallel_for_impl,
    .gemm_bool          = ood_abi_gemm_bool_impl,
    .gemm_i8_f32        = ood_abi_gemm_i8_f32_impl,
    .arena_alloc        = ood_arena_alloc,
    .arena_free         = ood_arena_free,
    .get_proof_flags    = ood_abi_get_proof_flags_impl,
    .reserved           = { NULL, NULL, NULL, NULL }
};

void ood_abi_set_proof_flags(uint64_t flags) {
    atomic_store_explicit(&g_abi_proof_flags, flags, memory_order_release);
    g_ood_abi_v1.active_proof_flags = flags;
}

const ood_abi_v1_t *ood_get_abi_v1(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    g_ood_abi_v1.cpu_threads = (n > 0) ? (uint32_t)n : 1u;
    g_ood_abi_v1.active_proof_flags = atomic_load_explicit(&g_abi_proof_flags, memory_order_acquire);
    return &g_ood_abi_v1;
}
