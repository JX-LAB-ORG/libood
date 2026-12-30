# libood

**libood** is an experimental user-space out-of-order (OoO) execution and Super-SIMD compute
runtime for Linux and Android. It targets mixed CPU / big.little / GPU / NPU workloads and tries
to extract more parallelism and vector throughput from existing programs — from an explicit
dependency/ABI interface (via `libood_engine.so`) or by linking `libood.a` directly.

> **Status: experimental research prototype (0.x).** APIs, ABIs and behavior are unstable and may
> change between revisions. The code has been tested on a small set of x86-64 hosts; ARM64 paths
> are implemented but are not continuously tested.

## Components

| Component | Files | Purpose |
| :--- | :--- | :--- |
| `ood_cpu` | `include/ood_cpu.h`, `src/ood_cpu.c` | Process-wide resident "Big-CPU" pool: 1:1 core takeover via `sched_getaffinity`, per-EU IDLE/BUSY state machine, per-job Chase-Lev lock-free work-stealing deques |
| `ood_rob`, `ood_window` | `include/ood_rob.h`, `include/ood_window.h` | Macro-Wave causal scheduler: cross-core causal epoch recomposition, Tomasulo-style address / retire-gate ROB, shared-VM OoO window |
| `ood_ssimd` | `include/ood_ssimd.h`, `src/ood_ssimd.c` | Elastic Super-SIMD framework with runtime ISA/width probing (AVX-512, AVX2, NEON, dotprod, i8mm, FP16) and accelerator device-node probing |
| `ood_gemm` | `include/ood_gemm.h`, `src/ood_gemm.c` | Zero-prepack streaming GEMM micro-kernels: FP32, native FP16, Dual-INT8, INT8, plus N-lane multi-channel GEMM |
| `ood_hetero` | `include/ood_hetero.h`, `src/ood_hetero.c` | N-lane heterogeneous streams (CPU + GPU/NPU) with lock-free EMA rate estimation and guided tail decay |
| `ood_abi`, `libood_engine.so` | `include/ood_abi.h`, `src/ood_engine.c`, `src/ood_elf_loader.c` | User-space ELF64 loader / shared object: injects the runtime into unmodified binaries, `AT_OOD_ABI` v2/v3, chained loader across `exec` / `posix_spawn` |

## Build and test

Requirements: Linux, a C11 compiler (gcc or clang), GNU make, pthreads, libm.

```bash
make -j$(nproc) test        # build libood.a and run the 12-suite regression + benchmarks
make libood_engine.so       # build the ELF64 loader / shared object
```

The default `CFLAGS` is `-O3 -march=native -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -pthread -Iinclude`.
See [docs/CONFIG_GUIDE.md](docs/CONFIG_GUIDE.md) for per-architecture `CFLAGS`, `libood_engine.so`
command-line and environment options, and tuning parameters.

## Platforms

- **x86-64**: AVX-512F + VNNI + AVX-512-FP16, AVX2 + FMA / F16C, scalar fallback
- **ARM64**: ARMv8.0-A NEON baseline, ARMv8.2 FP16 + dotprod, ARMv8.6 i8mm (Termux / Snapdragon / Graviton)

## Known limitations

- Benchmarks under `tests/` compare against the project's own scalar / FP32 baselines, not against
  established libraries such as OpenBLAS or MKL. Speedup figures are self-relative.
- On AVX2-only hosts the INT8 / Dual-INT8 streaming GEMM paths currently regress heavily against
  the FP32 path (measured ~0.10x-0.25x on AMD EPYC 7571). Prefer FP32 / FP16 there until the
  dispatch is fixed.
- Timings vary noticeably between runs on shared hosts, and `tail_imbalance_pct` is not yet
  consistent across machines.
- `libood_engine.so` defaults to a `--fakecpu=1` view (the program sees one CPU and is scheduled by
  the libood Big-OoO pool). Use `--raw-cpus` to expose the real CPU count.
- The ABI is 0.x and may change without notice.

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
