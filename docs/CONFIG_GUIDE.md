# libood v0.9.6 Configuration Guide

This guide covers the build options of `libood` v0.9.6, the `libood_engine.so` zero-intrusion
loader command line and environment variables, the unified big CPU pool (`ood_cpu`), multi-channel
GEMM (`ood_gemm`), N-channel Super-OoO streams (`ood_hetero` / `ood_rob`), and the Super-SIMD and
hardware probe facilities (`ood_ssimd`).

## 1. Build and target platform configuration

### 1.1 Standard build targets

Run from the `libood` repository root:

```bash
# Build the static library libood.a and run all 12 regression suites
make clean && make test

# Build the standalone dual-mode ELF64 loader / shared object
make libood_engine.so

# Build the Macro-ROB / TailPipe benchmark tools (optional)
make bench_rob bench_tailpipe_8core
```

The default `Makefile` uses `CFLAGS = -O3 -march=native -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -pthread -Iinclude`.

### 1.2 Recommended CFLAGS per architecture

When cross-compiling, distributing fixed-ISA builds, or building on Android Termux, override
`CFLAGS` explicitly:

| Target platform | Recommended `CFLAGS` additions | Core acceleration path enabled |
| :--- | :--- | :--- |
| x86_64 servers (Ice Lake / Sapphire Rapids / Zen 4+) | `-O3 -march=native` | AVX-512F + VNNI (64 MAC/instruction) + AVX-512-FP16 (32 MAC/instruction) |
| x86_64 desktop (Haswell / Zen 2/3) | `-O3 -mavx2 -mfma -mf16c` | AVX2 + FMA (FP32 / FP16-F16C `4x16` micro-kernel) |
| ARM64 Snapdragon 865 / 870 (SM8250 / Termux) | `-O3 -march=armv8.2-a+fp16+dotprod` | ARMv8.2 native FP16 (`vfmaq_laneq_f16` `8x16`) + `vdotq_s32` (16 MAC/instruction) |
| ARM64 Snapdragon 8 Gen 2/3 / AWS Graviton4 | `-O3 -march=armv8.6-a+fp16+dotprod+i8mm` | ARMv8.2 FP16 + `vusdotq_s32` i8mm (32 MAC/instruction) |
| Older ARM64 ARMv8.0-A (no `dotprod` / `i8mm`) | `-O3 -march=armv8-a` | NEON FP32 `8x8` + overflow-safe `vmull_s8` INT8/Q4 baseline (8 MAC/instruction) |
| Portable scalar / debug validation | `-O2 -g -fsanitize=address,undefined` | Pure C11 scalar path + ASan/UBSan memory and undefined-behavior checks |

### 1.3 Optional compile-time configuration macros

| Macro | Default | Meaning |
| :--- | :--- | :--- |
| `-DOOD_GEMM_FORCE_NATIVE_F16` | undefined | On CPUs that also have VNNI / `dotprod` / `i8mm`, force `ood_gemm_f16()` to use the native FP16 streaming micro-kernel instead of Dual-INT8 (`ood_gemm_f16_native()` is always available and unaffected by this macro) |
| `-DOOD_ROB_MAX_WORKERS=N` | `256` | Maximum number of parallel execution slots in Macro-ROB |
| `-DOOD_ROB_MAX_OBJ_BYTES=N` | `64` | Maximum inline snapshot bytes per Macro-ROB object |
| `-DOOD_ROB_SLICE_OPS=N` | `256` | Operations per slot slice in each Macro-ROB epoch |
| `-DOOD_ROB_PROBE_OPS=N` | `64` | Sample operations for the zero-fallback adaptive probe |
| `-DOOD_ROB_MIN_NS_PER_OP=N` | `110` | Below this ns/op threshold, fall back to sequential passthrough so lightweight loops are not slowed down by dispatch overhead |

## 2. `libood_engine.so` runtime loader configuration

`libood_engine.so` is both a shared library and a directly executable user-space ELF64 loader. It
takes over a target program without modifying or recompiling its source.

### 2.1 Command-line options

Usage: `./libood_engine.so [options] <target_binary> [args...]`

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--load`, `-l` | **on** | Use the user-space ELF64 loader to load the target and inject the control plane and `AT_OOD_ABI` |
| `--preload` | off | Fall back to the classic `LD_PRELOAD` + `execvp` mode (for unusual static or restricted binaries) |
| `--shell`, `-s` | off | Start an interactive shell with the `libood` acceleration environment already mounted |
| `--threads=N` | auto-detect | Limit the maximum number of resident EU worker threads in the `libood` big CPU pool |
| `--pin` / `--no-pin` | auto | Enable or disable 1:1 CPU core affinity pinning (`sched_setaffinity`) |
| `--fakecpu[=N]` | **`1`** | Virtual CPU count reported to the target program. Default `1` (big single-core Big-OoO view, so the guest does not spawn excessive threads competing with `libood`); `0` disables it |
| `--raw-cpus` | off | Alias for `--fakecpu=0`: expose the real physical CPU count to the target |
| `--fakegpu[=N]` | off | Virtualize GPU / BLAS library discovery |
| `--gemm=MODE` | `1` (auto) | GEMM acceleration mode for intercepted calls: `0`=FP32, `1`=auto, `2`=dual_i8, `3`=q4 |
| `--vk` | off | Enable the `OOD_VK_SANDBOX=1` sandbox marker |
| `--verbose`, `-v` | off | Print engine topology, load chain and telemetry to `stderr` |
| `--version`, `-V` | — | Print engine version, ABI version, SMT topology probe, and license / project links, then exit |
| `--` | — | End engine option parsing; remaining arguments go to the target unchanged |

### 2.2 Environment variable quick reference

Command-line options are translated into the corresponding environment variables and propagated
down the child process chain; they can also be set directly with `export`:

| Variable | Values | Meaning |
| :--- | :--- | :--- |
| `OOD_ENGINE_THREADS` | positive integer | Resident EU thread count for `ood_cpu`; if unset, falls back to `OMP_NUM_THREADS`, then auto-detects via `sched_getaffinity` |
| `OOD_ENGINE_PIN` | `0` / `1` | Whether to pin resident EUs 1:1 to physical cores |
| `OOD_FAKE_CPU` | `0` / positive integer | Overrides `--fakecpu` (default `1`; `0` exposes the real CPU count) |
| `OOD_FAKE_GPU` | `0` / positive integer | Overrides `--fakegpu` |
| `OOD_GEMM_MODE` | `0` / `1` / `2` / `3` | BLAS/GEMM interception mode (`0`=FP32, `1`=auto, `2`=dual_i8, `3`=q4) |
| `OOD_CHAIN_LOADER` | `0` / `1` | Whether multi-hop child processes (`posix_spawn` / `exec`) continue the `libood_engine.so` load chain |
| `OOD_ENGINE_SELF_PATH` | absolute path | Explicit `libood_engine.so` path for the chained loader and `AT_OOD_ABI` lookups |
| `OOD_FORCE_DUAL_LD` | `0` / `1` | Force the dual dynamic-linker isolation path (debug / compatibility) |
| `OOD_ENGINE_VERBOSE` | `0` / `1` | Enable verbose loading and scheduling logs |

### 2.3 Common launch recipes

```bash
# 1. Default big single-core Big-OoO view (recommended for JVM, software rasterizers,
#    and programs that tend to spawn too many threads)
./libood_engine.so --verbose /usr/bin/java -Xmx2G -jar app.jar

# 2. Target sees the real CPU count while GEMM uses Dual-INT8
./libood_engine.so --raw-cpus --gemm=2 ./my_compute_app

# 3. Cap at 4 EUs and disable pinning (shared containers / light tests)
./libood_engine.so --threads=4 --no-pin ./my_app

# 4. Interactive accelerated shell; all commands inherit the configuration
./libood_engine.so --shell --threads=6
```

## 3. Unified big CPU pool (`ood_cpu`) configuration

When linking `libood.a` directly into C/C++ programs, prefer the process-wide singleton
`ood_cpu_global()` to avoid multiple pools competing for cores.

### 3.1 Pool initialization (`ood_cpu_config_t`)

| Field | Default (pass `0`) | Tuning advice |
| :--- | :--- | :--- |
| `num_threads` | auto-detected available CPUs | Leave `0` in production (or control via `OOD_ENGINE_THREADS`); set explicitly for benchmark comparisons |
| `deque_capacity` | `4096` (must be a power of two) | Per-core Chase-Lev stealing deque capacity; raise to `8192` or `16384` for very fine-grained jobs with more than 4096 chunks |
| `spin_iters` | `4000` | Spin iterations before a worker sleeps; raise for ultra-low-latency dispatch (e.g. `16000`), lower for power-saving / multi-tenant hosts (e.g. `500`) |

```c
#include "ood.h"

/* Option A (recommended): process-wide singleton (fork-safe, 1:1 core takeover) */
ood_cpu_pool_t *pool = ood_cpu_global();

/* Option B: isolated custom pool (only when a separate thread count or spin policy is needed) */
ood_cpu_config_t cfg = {
    .num_threads    = 4,
    .deque_capacity = 4096,
    .spin_iters     = 2000
};
ood_cpu_pool_t *custom_pool = ood_cpu_create(&cfg);
```

### 3.2 Task dispatch policy (`ood_dispatch_opts_t`)

| Field | Values | When to use |
| :--- | :--- | :--- |
| `policy` | `OOD_POLICY_AUTO` / `STATIC` / `STEAL` | Default `AUTO` (automatic anti-regression); `STATIC` for uniform regular loops; `STEAL` for heavy tail workloads |
| `grain_size` | `0` (auto) or positive integer | Minimum elements per stolen chunk; raise (e.g. `64`-`256`) when a single element is very cheap, to amortize atomic overhead |
| `expected_skew` | `0` (uniform) / `1` (medium) / `2+` (heavy) | Prior hint for the `AUTO` policy, to avoid wasted probing |

## 4. Multi-channel GEMM (`ood_gemm`) configuration

`libood` v0.9.6 provides a `<1ms` channel probe and N-channel heterogeneous column-sliced GEMM that
combines different CPU instruction channels (FP16, Dual-INT8, FP32, INT8) and external GPU/NPU
callbacks in a single `C = alpha * op(A) * op(B) + beta * C`.

### 4.1 Channel types (`ood_gemm_channel_t`)

| Enum | Value | Notes and required input matrices |
| :--- | :--- | :--- |
| `OOD_GEMM_CH_AUTO` | `0` | Pick the fastest channel automatically from `ood_gemm_probe_channels()` results |
| `OOD_GEMM_CH_FP32` | `1` | Native FP32 FMA micro-kernel (requires `A_f32`, `B_f32`) |
| `OOD_GEMM_CH_FP16_NATIVE` | `2` | Native FP16 FMA with `K_sub=32` FP32 accumulation (requires `A_f16`, `B_f16`) |
| `OOD_GEMM_CH_DUAL_I8` | `3` | Zero-prepack streaming Dual-INT8 residual split (accepts FP32 or FP16 input) |
| `OOD_GEMM_CH_I8` | `4` | Zero-prepack streaming single-layer INT8 (highest throughput, larger quantization error; requires `A_f32`, `B_f32`) |
| `OOD_GEMM_CH_CUSTOM` | `5` | External accelerator column-slice callback (e.g. Vulkan/OpenCL GPU or NPU); `custom_fn` is required |

### 4.2 Channel descriptor (`ood_gemm_channel_desc_t`)

| Field | Default (pass `0`) | Tuning advice |
| :--- | :--- | :--- |
| `channel` | `OOD_GEMM_CH_AUTO` | Select the channel from the enum above |
| `custom_fn` | `NULL` | Required only when `channel == OOD_GEMM_CH_CUSTOM`; computes the column range `[j0, j0 + nc)` |
| `user_ctx` | `NULL` | Context pointer passed through to `custom_fn` (e.g. Vulkan/OpenCL command queue and buffers) |
| `min_tile_n` | `32` | Minimum columns claimed per tile; align to the micro-kernel `NR` (16 or 32) to avoid ragged tail tiles |
| `max_tile_n` | `128` | Maximum columns claimed per tile; raise to `256` for large matrices (`N >= 2048`); GPU lanes can go larger to amortize submission latency |
| `initial_gops` | `0.0` (auto probe) | Initial compute weight (GOPS). Leave `0.0` on CPU lanes to use the `<1ms` probe; for GPU/NPU custom lanes, fill in the measured GOPS to speed up the first-round balance |

### 4.3 Complete multi-channel GEMM example

```c
#include "ood.h"
#include "ood_gemm.h"

/* 1. Probe the real GOPS of each channel at startup or before first use
      (cached internally with pthread_once, takes <1ms) */
ood_gemm_probe_result_t probe;
ood_gemm_probe_channels(&probe);

/* 2. Configure heterogeneous lanes: e.g. one native FP16 lane,
      one Dual-INT8 lane, and one external GPU lane */
ood_gemm_channel_desc_t lanes[3] = {
    { .channel = OOD_GEMM_CH_FP16_NATIVE, .min_tile_n = 32, .max_tile_n = 128 },
    { .channel = OOD_GEMM_CH_DUAL_I8,     .min_tile_n = 32, .max_tile_n = 128 },
    { .channel = OOD_GEMM_CH_CUSTOM,      .custom_fn = my_gpu_slice_cb,
      .user_ctx = gpu_ctx, .min_tile_n = 64, .max_tile_n = 256, .initial_gops = 800.0 }
};

/* 3. Run concurrently and retrieve per-lane columns, wall time and tail imbalance */
ood_mchan_stats_t stats;
ood_gemm_multichannel(
    ood_cpu_global(),
    OOD_GEMM_NO_TRANS, OOD_GEMM_NO_TRANS,
    M, N, K, 1.0f,
    A_f32, A_f16, lda,
    B_f32, B_f16, ldb,
    0.0f, C_f32, ldc,
    lanes, 3, &stats
);
```

## 5. Super-OoO (N-channel adaptive stream) configuration

For arbitrary non-GEMM heterogeneous parallel work (e.g. frame blocks, physics particles, or
batched tasks split across big.little CPUs and GPU/NPU), use `ood_mchan_run()` from
`include/ood_hetero.h`.

### 5.1 Lane configuration (`ood_mchan_lane_t`)

| Field | Meaning | Tuning advice |
| :--- | :--- | :--- |
| `fn` | Lane callback `void fn(uint32_t lane_id, size_t begin, size_t end, void *ctx)` | Each call receives a lock-free range `[begin, end)` assigned by the scheduler |
| `user_ctx` | Private context passed through to the lane | Each lane may hold its own cache or device handle |
| `min_chunk` | Minimum claim granularity (`0` defaults to `1`) | Controls the tail-decay floor; 16-64 for CPU, 128-512 for high-latency GPUs |
| `max_chunk` | Maximum claim granularity (`0` splits by remaining work) | Bounds a single claim so a slow-starting lane cannot lock up a large range |
| `initial_rate` | Initial throughput estimate (`items/ms`; `0` learns from the first chunk via EMA) | If the speed ratio between lanes is known (e.g. `1:4`), prefilling it makes the first round nearly balanced |

After the run, inspect `ood_mchan_stats_t`: `lane_items_done[i]`, `lane_wall_ms[i]` and
`tail_imbalance_pct` (healthy values are typically **below 5%**; if it stays above 15%, lower the
slow lane's `min_chunk` and `max_chunk`).

## 6. Super-SIMD and hardware / accelerator probe configuration

### 6.1 ISA capability and width selection

`ood_ssimd_probe_caps()` returns all vector capabilities of the compile target at zero cost:

- `recommended_width`: AVX-512 returns **`128`**, AVX2 / ARM NEON returns **`64`**, scalar fallback returns **`32`**. When defining `OOD_SSIMD_DEFINE_RUNNER(NAME, STATE_T, W, FETCH_BATCH, ...)`, align `W` with this value (`128` or `64`) to balance L1D hit rate and branch compression efficiency.
- `vnni_macs_per_inst`: AVX-512 VNNI = `64`, ARM `i8mm` = `32`, ARM `dotprod` / AVX2 = `16`, ARMv8.0 NEON = `8`, scalar = `4`.
- `fp16_macs_per_inst`: AVX-512-FP16 = `32`, ARMv8.2-FP16 = `8`, otherwise `0`.

### 6.2 Accelerator device-node probing and permission interpretation

`ood_ssimd_probe_accel_nodes()` probes available Linux / Android hardware nodes using the standard
`access()` call:

| Field | Probed path | Permission meaning and suggested integration |
| :--- | :--- | :--- |
| `has_drm_render` | `/dev/dri/renderD128` (R/W) | Desktop/server AMD/Intel/Mesa GPU; integrate via Vulkan / OpenCL into `OOD_GEMM_CH_CUSTOM` |
| `has_kgsl_gpu` | `/dev/kgsl-3d0` (R/W) | Android Qualcomm Adreno GPU, usable without root; `dlopen` `libOpenCL.so` or `vulkan.adreno.so` |
| `has_linux_accel` | `/dev/accel/accel0` (R/W) | Linux Intel NPU / AMD XDNA devices |
| `has_rknpu` | `/dev/rknpu` (R/W) | Rockchip NPU |
| `has_qcom_dsp_rw` | `/dev/fastrpc-cdsp` or `/dev/adsprpc-smd` (R/W) | Qualcomm Hexagon DSP/NPU, usable via FastRPC (`libcdsprpc.so`) |
| `has_qcom_dsp_ro` | `/dev/adsprpc-smd` read-only | Node exists but is locked to Android `system:system` (e.g. non-root Termux); FastRPC is not usable — use the Adreno GPU or NNAPI from an Android app instead |
| `has_mtk_apu` | `/dev/apusys` (R/W) | MediaTek APU |
| `has_android_nnapi` | `/system/lib64/libneuralnetworks.so` (R) | NNAPI runtime present (usually callable only from an Android app process) |

### 6.3 Wiring Super-SIMD into N-lane streams

To run elastic Super-SIMD work with long-tail branches across multiple heterogeneous lanes, use the
`NAME##_run_mchan_lane_ws()` helper added in `v0.9.6`:

```c
ood_mchan_stream_t stream;
ood_mchan_stream_init(&stream, total_items, num_lanes);

/* Called from each worker callback of ood_cpu_parallel_team */
my_runner_run_mchan_lane_ws(
    &stream,
    lane_id,
    min_chunk,   /* e.g. 128 */
    max_chunk,   /* e.g. 2048 */
    ws,          /* workspace preallocated by my_runner_ws_create(pool) */
    user_ctx,
    &lane_stats
);
```

## 7. Per-device quick reference and troubleshooting

### 7.1 Android Termux (Snapdragon 865 / 870, SM8250)

- **Build command**: `make CC=clang CFLAGS="-O3 -march=armv8.2-a+fp16+dotprod -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -pthread -Iinclude" libood.a test`
- **Recommended lanes**: on the CPU side prefer `OOD_GEMM_CH_FP16_NATIVE` and `OOD_GEMM_CH_DUAL_I8`; since `/dev/kgsl-3d0` is `0666` (read/write), Adreno 650 OpenCL/Vulkan slices can be attached via `OOD_GEMM_CH_CUSTOM`.
- **About the NPU (Hexagon 698)**: if `has_qcom_dsp_ro == true` and `has_qcom_dsp_rw == false` (`/dev/adsprpc-smd` has permissions `0664 system:system`), a non-root Termux process cannot open the device directly. Do not force a `libcdsprpc.so` call; use CPU multi-channel lanes plus the Adreno GPU instead.

### 7.2 Common troubleshooting

- **The guest program reports fewer threads after enabling `libood_engine.so`**: this is expected. The engine defaults to `--fakecpu=1`, collapsing multiple cores into `libood`'s unified Big-OoO scheduler. If the target program has good threading and does not need collapsing, pass `--raw-cpus` (or `OOD_FAKE_CPU=0`).
- **Two GEMM channels on one core can be slower than one**: running two GEMM lanes on the same core saturates the L1D load ports. Multi-channel GEMM should be configured across cores / devices (each lane owns an independent EU or GPU/NPU); do not pack two memory-heavy GEMMs onto the same physical core.
- **Negative speedup on small matrices or lightweight loops**: small matrices (e.g. `M,N,K < 64`) or loops with very low per-item cost (`< 110 ns`) are outweighed by atomic claim and wakeup overhead. Keep `OOD_POLICY_AUTO` and the default `OOD_ROB_MIN_NS_PER_OP` so `libood` takes the sequential/static fast path automatically.
