# libood v0.9.6 详细配置指南

本指南覆盖 `libood` v0.9.6 的编译构建选项、`libood_engine.so` 零侵入加载器命令行与环境变量、统一大 CPU 池（`ood_cpu`）、多通道矩乘（`ood_gemm`）、N 通道超级大乱序（`ood_hetero` / `ood_rob`）以及超级 SIMD 与硬件探测（`ood_ssimd`）的完整配置方法。

## 1. 编译与目标平台配置

### 1.1 标准构建目标

在 `libood` 仓库根目录执行：

```bash
# 构建静态库 libood.a 并运行全部 12 项回归测试
make clean && make test

# 构建可独立执行的双模式 ELF64 加载器 / 共享库
make libood_engine.so

# 构建 Macro-ROB / TailPipe 专项基准工具（可选）
make bench_rob bench_tailpipe_8core
```

默认 `Makefile` 使用 `CFLAGS = -O3 -march=native -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -pthread -Iinclude`。

### 1.2 分架构编译参数推荐

如果进行交叉编译、固定指令集分发或在 Android Termux 上编译，建议显式覆盖 `CFLAGS`：

| 目标平台 | 推荐 `CFLAGS` 追加项 | 激活的核心加速通道 |
| :--- | :--- | :--- |
| x86_64 服务器（Ice Lake / Sapphire Rapids / Zen 4+） | `-O3 -march=native` | AVX-512F + VNNI（64 MAC/指令）+ AVX-512-FP16（32 MAC/指令） |
| x86_64 通用桌面（Haswell / Zen 2/3） | `-O3 -mavx2 -mfma -mf16c` | AVX2 + FMA（FP32/FP16-F16C `4×16` 微核） |
| ARM64 高通骁龙 865 / 870（SM8250 / Termux） | `-O3 -march=armv8.2-a+fp16+dotprod` | ARMv8.2 原生 FP16（`vfmaq_laneq_f16` `8×16`）+ `vdotq_s32`（16 MAC/指令） |
| ARM64 高通骁龙 8 Gen 2/3 / AWS Graviton4 | `-O3 -march=armv8.6-a+fp16+dotprod+i8mm` | ARMv8.2 FP16 + `vusdotq_s32` i8mm（32 MAC/指令） |
| ARM64 老款 ARMv8.0-A（无 `dotprod`/`i8mm`） | `-O3 -march=armv8-a` | NEON FP32 `8×8` + 防溢出 `vmull_s8` INT8/Q4 基线（8 MAC/指令） |
| 便携标量 / 调试验证 | `-O2 -g -fsanitize=address,undefined` | 纯 C11 标量路径 + ASan/UBSan 内存与未定义行为校验 |

### 1.3 可选编译期配置宏

| 编译宏 | 默认值 | 作用说明 |
| :--- | :--- | :--- |
| `-DOOD_GEMM_FORCE_NATIVE_F16` | 未定义 | 在同时具备 VNNI/`dotprod`/`i8mm` 的 CPU 上，强制 `ood_gemm_f16()` 走原生 FP16 流式微核而非 Dual-INT8（`ood_gemm_f16_native()` 始终可用，不受此宏限制） |
| `-DOOD_ROB_MAX_WORKERS=N` | `256` | Macro-ROB 最大并行执行槽位数 |
| `-DOOD_ROB_MAX_OBJ_BYTES=N` | `64` | Macro-ROB 单对象内联快照字节上限 |
| `-DOOD_ROB_SLICE_OPS=N` | `256` | Macro-ROB 每个 epoch 的单槽位切片操作数 |
| `-DOOD_ROB_PROBE_OPS=N` | `64` | Macro-ROB 零回退自适应探针的采样操作数 |
| `-DOOD_ROB_MIN_NS_PER_OP=N` | `110` | 单操作耗时低于该纳秒阈值时自动回落顺序直通，防止轻量循环调度倒挂 |

## 2. `libood_engine.so` 运行时加载器配置

`libood_engine.so` 既是共享库也是可直接执行的用户态 ELF64 加载器，支持直接接管目标程序而无需修改源码或重新编译。

### 2.1 命令行参数

用法：`./libood_engine.so [options] <target_binary> [args...]`

| 参数 | 默认状态 | 作用说明 |
| :--- | :--- | :--- |
| `--load`, `-l` | **默认开启** | 使用用户态 ELF64 加载器直接加载目标程序，并注入控制面与 `AT_OOD_ABI` |
| `--preload` | 关闭 | 回退为传统 `LD_PRELOAD` + `execvp` 模式（遇到特殊静态/受限二进制时使用） |
| `--shell`, `-s` | 关闭 | 启动一个已自动挂载 `libood` 加速环境的交互式 Shell |
| `--threads=N` | 自动检测 | 限制 `libood` 大 CPU 池的最大常驻 EU 工作线程数 |
| `--pin` / `--no-pin` | 自动 | 启用或禁用 1:1 CPU 核亲和绑定（`sched_setaffinity`） |
| `--fakecpu[=N]` | **`1`** | 向目标程序虚拟报告的 CPU 核数。默认 `1`（大单核 Big-OoO 视图，避免 guest 自己乱开过多线程与 `libood` 互抢）；设为 `0` 等同于关闭 |
| `--raw-cpus` | 关闭 | `--fakecpu=0` 的别名，向目标程序暴露真实物理核数 |
| `--fakegpu[=N]` | 关闭 | 虚拟化 GPU / BLAS 库发现 |
| `--gemm=MODE` | `1`（auto） | 设置拦截到的 GEMM 加速模式：`0`=FP32，`1`=auto，`2`=dual_i8，`3`=q4 |
| `--vk` | 关闭 | 启用 `OOD_VK_SANDBOX=1` 沙箱标记 |
| `--verbose`, `-v` | 关闭 | 向 `stderr` 输出引擎拓扑、加载链与遥测信息 |
| `--version` | — | 打印引擎版本、ABI 版本与 SMT 拓扑探测结果后退出 |
| `--` | — | 显式结束引擎选项解析，后续参数原样传给目标程序 |

### 2.2 环境变量速查

命令行选项会自动转换为对应环境变量并向子进程链式传递；也可直接通过 `export` 配置：

| 环境变量 | 有效值 | 作用说明 |
| :--- | :--- | :--- |
| `OOD_ENGINE_THREADS` | 正整数 | 控制 `ood_cpu` 常驻 EU 线程数；未设置时自动回退读取 `OMP_NUM_THREADS`，再未设置则按 `sched_getaffinity` 自动检测 |
| `OOD_ENGINE_PIN` | `0` / `1` | 是否将常驻 EU 1:1 绑定到物理核 |
| `OOD_FAKE_CPU` | `0` / 正整数 | 覆盖 `--fakecpu` 设置（默认 `1`；`0` 暴露真实核数） |
| `OOD_FAKE_GPU` | `0` / 正整数 | 覆盖 `--fakegpu` 设置 |
| `OOD_GEMM_MODE` | `0` / `1` / `2` / `3` | 控制 BLAS/GEMM 拦截模式（`0`=FP32，`1`=auto，`2`=dual_i8，`3`=q4） |
| `OOD_CHAIN_LOADER` | `0` / `1` | 控制多跳子进程（`posix_spawn`/`exec`）是否自动延续 `libood_engine.so` 加载链 |
| `OOD_ENGINE_SELF_PATH` | 绝对路径 | 显式指定 `libood_engine.so` 路径供链式加载器与 `AT_OOD_ABI` 查找 |
| `OOD_FORCE_DUAL_LD` | `0` / `1` | 强制启用双动态链接器隔离路径（调试/兼容用途） |
| `OOD_ENGINE_VERBOSE` | `0` / `1` | 开启详细加载与调度日志 |

### 2.3 常用启动配方

```bash
# 1. 默认大单核 Big-OoO 视图（推荐用于 JVM、软件光栅、易过度开线程的程序）
./libood_engine.so --verbose /usr/bin/java -Xmx2G -jar app.jar

# 2. 需要目标程序感知真实核数，同时指定 GEMM 走 Dual-INT8
./libood_engine.so --raw-cpus --gemm=2 ./my_compute_app

# 3. 限制最大 4 个 EU 并关闭绑核（适合共享容器 / 轻量测试）
./libood_engine.so --threads=4 --no-pin ./my_app

# 4. 启动交互式加速 Shell，会话内所有命令自动继承配置
./libood_engine.so --shell --threads=6
```

## 3. 统一大 CPU 池（`ood_cpu`）配置

在 C/C++ 程序中直接链接 `libood.a` 时，推荐优先复用进程级统一单例 `ood_cpu_global()`，避免多模块各自建池造成核心争抢。

### 3.1 线程池初始化配置（`ood_cpu_config_t`）

| 字段 | 默认值（传 `0`） | 调优建议 |
| :--- | :--- | :--- |
| `num_threads` | 自动检测可用 CPU 核数 | 生产环境留 `0`（或受 `OOD_ENGINE_THREADS` 控制）；基准对比时显式指定 |
| `deque_capacity` | `4096`（须为 2 的幂） | 每核 Chase-Lev 窃取队列容量；极细粒度任务超过 4096 块时可调大到 `8192` 或 `16384` |
| `spin_iters` | `4000` | 工作线程休眠前的自旋轮数；超低延迟高频派发可调大（如 `16000`），省电/多租户环境可调小（如 `500`） |

```c
#include "ood.h"

/* 方式 A：推荐，直接获取全局统一 Big-CPU 单例（fork 安全，1:1 核接管） */
ood_cpu_pool_t *pool = ood_cpu_global();

/* 方式 B：自定义隔离池（仅在需要独立线程数或自旋策略时使用） */
ood_cpu_config_t cfg = {
    .num_threads    = 4,
    .deque_capacity = 4096,
    .spin_iters     = 2000
};
ood_cpu_pool_t *custom_pool = ood_cpu_create(&cfg);
```

### 3.2 任务派发策略（`ood_dispatch_opts_t`）

| 字段 | 可选值 | 适用场景 |
| :--- | :--- | :--- |
| `policy` | `OOD_POLICY_AUTO` / `STATIC` / `STEAL` | 默认 `AUTO`（自动防回退）；规则均匀循环用 `STATIC`；重度长尾负载用 `STEAL` |
| `grain_size` | `0`（自动）或正整数 | 单个窃取块的最小元素数；单元素耗时极短时适当调大（如 `64`–`256`）以摊薄原子开销 |
| `expected_skew` | `0`（均匀）/ `1`（中等）/ `2+`（重度倾斜） | 给 `AUTO` 策略的先验提示，避免前期探测浪费 |

## 4. 多通道矩乘（`ood_gemm`）配置

`libood` v0.9.6 提供 `<1ms` 实测通道探针与 N 通道异构列切片矩乘，可将不同 CPU 指令通道（FP16、Dual-INT8、FP32、INT8）以及外部 GPU/NPU 回调合并到同一次 `C = alpha * op(A) * op(B) + beta * C` 计算中。

### 4.1 通道类型（`ood_gemm_channel_t`）

| 枚举值 | 数值 | 说明与所需输入矩阵 |
| :--- | :--- | :--- |
| `OOD_GEMM_CH_AUTO` | `0` | 按 `ood_gemm_probe_channels()` 实测结果自动选最快通道 |
| `OOD_GEMM_CH_FP32` | `1` | 原生 FP32 FMA 微核（需提供 `A_f32`, `B_f32`） |
| `OOD_GEMM_CH_FP16_NATIVE` | `2` | 原生 FP16 FMA + `K_sub=32` FP32 累加（需提供 `A_f16`, `B_f16`） |
| `OOD_GEMM_CH_DUAL_I8` | `3` | 零预打包流式 Dual-INT8 残差拆分（FP32 或 FP16 输入均可） |
| `OOD_GEMM_CH_I8` | `4` | 零预打包流式单层 INT8（最高吞吐，量化误差较高，需 `A_f32`, `B_f32`） |
| `OOD_GEMM_CH_CUSTOM` | `5` | 外部加速器自定义列切片回调（如 Vulkan/OpenCL GPU 或 NPU），必须配置 `custom_fn` |

### 4.2 通道描述符配置（`ood_gemm_channel_desc_t`）

| 字段 | 默认值（传 `0`） | 调优建议 |
| :--- | :--- | :--- |
| `channel` | `OOD_GEMM_CH_AUTO` | 按上述枚举选择具体通道 |
| `custom_fn` | `NULL` | 仅当 `channel == OOD_GEMM_CH_CUSTOM` 时必填，负责计算列区间 `[j0, j0 + nc)` |
| `user_ctx` | `NULL` | 透传给 `custom_fn` 的上下文指针（如 Vulkan/OpenCL 命令队列与缓冲区句柄） |
| `min_tile_n` | `32` | 单次最小领取列数；对齐到微核 `NR`（16 或 32）可避免尾部零碎分块 |
| `max_tile_n` | `128` | 单次最大领取列数；大矩阵（`N >= 2048`）可放宽至 `256`，GPU 通道可设更大以摊薄提交延迟 |
| `initial_gops` | `0.0`（自动探针） | 初始算力权重（GOPS）。CPU 通道留 `0.0` 自动用 `<1ms` 探针值；GPU/NPU 自定义通道建议填实测 GOPS 以加速首轮均衡 |

### 4.3 多通道矩乘完整配置示例

```c
#include "ood.h"
#include "ood_gemm.h"

/* 1. 启动时或首次调用前探测各通道真实 GOPS（内部 pthread_once 缓存，耗时 <1ms） */
ood_gemm_probe_result_t probe;
ood_gemm_probe_channels(&probe);

/* 2. 配置异构通道：例如 1 条原生 FP16 通道 + 1 条 Dual-INT8 通道 + 1 条外部 GPU 通道 */
ood_gemm_channel_desc_t lanes[3] = {
    { .channel = OOD_GEMM_CH_FP16_NATIVE, .min_tile_n = 32, .max_tile_n = 128 },
    { .channel = OOD_GEMM_CH_DUAL_I8,     .min_tile_n = 32, .max_tile_n = 128 },
    { .channel = OOD_GEMM_CH_CUSTOM,      .custom_fn = my_gpu_slice_cb,
      .user_ctx = gpu_ctx, .min_tile_n = 64, .max_tile_n = 256, .initial_gops = 800.0 }
};

/* 3. 并发执行并获取各通道列数、耗时与尾步不均衡度 */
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

## 5. 超级大乱序（N 通道自适应流）配置

对于非 GEMM 的任意异构并行计算（例如大小核 CPU + GPU/NPU 协同处理帧块、物理粒子或批处理任务），直接使用 `include/ood_hetero.h` 中的 `ood_mchan_run()`。

### 5.1 通道配置（`ood_mchan_lane_t`）

| 字段 | 说明 | 调优建议 |
| :--- | :--- | :--- |
| `fn` | 通道执行回调 `void fn(uint32_t lane_id, size_t begin, size_t end, void *ctx)` | 每次被调度器分配一个无锁区间 `[begin, end)` |
| `user_ctx` | 透传给该通道的私有上下文 | 各通道可持有独立的缓存或设备句柄 |
| `min_chunk` | 最小领取粒度（`0` 默认为 `1`） | 控制尾步衰减下限；CPU 建议 `16`–`64`，高延迟 GPU 建议 `128`–`512` |
| `max_chunk` | 最大领取粒度（`0` 自动按剩余量切分） | 限制单次最大领取量，防止某通道启动过慢时锁死大块数据 |
| `initial_rate` | 初始预估吞吐（`items/ms`，`0` 表示首块实测后再更新 EMA） | 若已知大小核或 CPU/GPU 速度比（如 `1:4`），预填初始值可让首轮分块就接近平衡 |

执行结束后，可通过 `ood_mchan_stats_t` 检查 `lane_items_done[i]`、`lane_wall_ms[i]` 与 `tail_imbalance_pct`（健康值通常在 **5% 以内**；若长期高于 15%，调小慢通道的 `min_chunk` 和 `max_chunk`）。

## 6. 超级 SIMD 与硬件/加速器探测配置

### 6.1 ISA 能力与宽度自动选型

调用 `ood_ssimd_probe_caps()` 可在零开销下获取编译目标的全部向量能力：

- `recommended_width`：AVX-512 返回 **`128`**，AVX2 / ARM NEON 返回 **`64`**，标量回退返回 **`32`**。定义 `OOD_SSIMD_DEFINE_RUNNER(NAME, STATE_T, W, FETCH_BATCH, ...)` 时，`W` 建议与该值对齐（`128` 或 `64`），以兼顾 L1D 缓存命中率与分支压缩效率。
- `vnni_macs_per_inst`：AVX-512 VNNI = `64`，ARM `i8mm` = `32`，ARM `dotprod`/AVX2 = `16`，ARMv8.0 NEON = `8`，标量 = `4`。
- `fp16_macs_per_inst`：AVX-512-FP16 = `32`，ARMv8.2-FP16 = `8`，其余 = `0`。

### 6.2 加速器设备节点探测与权限判读

调用 `ood_ssimd_probe_accel_nodes()` 通过标准 `access()` 探测 Linux/Android 可用硬件节点：

| 返回字段 | 探测路径 | 权限含义与建议接入方式 |
| :--- | :--- | :--- |
| `has_drm_render` | `/dev/dri/renderD128`（R/W） | 桌面/服务器 AMD/Intel/Mesa GPU 可直接走 Vulkan / OpenCL 接入 `OOD_GEMM_CH_CUSTOM` |
| `has_kgsl_gpu` | `/dev/kgsl-3d0`（R/W） | Android 高通 Adreno GPU 无需 root，可直接 `dlopen` `libOpenCL.so` 或 `vulkan.adreno.so` 接入 |
| `has_linux_accel` | `/dev/accel/accel0`（R/W） | Linux Intel NPU / AMD XDNA 设备可用 |
| `has_rknpu` | `/dev/rknpu`（R/W） | 瑞芯微 Rockchip NPU 可用 |
| `has_qcom_dsp_rw` | `/dev/fastrpc-cdsp` 或 `/dev/adsprpc-smd`（R/W） | 高通 Hexagon DSP/NPU 可直接走 FastRPC (`libcdsprpc.so`) |
| `has_qcom_dsp_ro` | `/dev/adsprpc-smd` 仅可读 | 节点存在但被 Android `system:system` 锁死（如非 root Termux）；无法直连 FastRPC，需改走 Adreno GPU 或 Android App 层的 NNAPI |
| `has_mtk_apu` | `/dev/apusys`（R/W） | 联发科 APU 可用 |
| `has_android_nnapi` | `/system/lib64/libneuralnetworks.so`（R） | 系统存在 NNAPI 运行库（通常需在 Android App 进程上下文中调用） |

### 6.3 将超级 SIMD 接入 N 通道异构流

当需要在多条异构通道上协同运行带长尾分支的弹性 Super-SIMD 计算时，使用 `v0.9.6` 新增的 `NAME##_run_mchan_lane_ws()`：

```c
ood_mchan_stream_t stream;
ood_mchan_stream_init(&stream, total_items, num_lanes);

/* 在 ood_cpu_parallel_team 的每个 worker 回调中调用 */
my_runner_run_mchan_lane_ws(
    &stream,
    lane_id,
    min_chunk,   /* 例如 128 */
    max_chunk,   /* 例如 2048 */
    ws,          /* 由 my_runner_ws_create(pool) 预分配的工作区 */
    user_ctx,
    &lane_stats
);
```

## 7. 典型设备配置速查与排错

### 7.1 Android Termux（骁龙 865 / 870，SM8250）

- **编译命令**：`make CC=clang CFLAGS="-O3 -march=armv8.2-a+fp16+dotprod -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -pthread -Iinclude" libood.a test`
- **推荐通道组合**：CPU 端优先启用 `OOD_GEMM_CH_FP16_NATIVE` 与 `OOD_GEMM_CH_DUAL_I8`；由于 `/dev/kgsl-3d0` 为 `0666` 可读写，可将 Adreno 650 的 OpenCL/Vulkan 切片接入 `OOD_GEMM_CH_CUSTOM`。
- **关于 NPU（Hexagon 698）**：若 `has_qcom_dsp_ro == true` 而 `has_qcom_dsp_rw == false`（`/dev/adsprpc-smd` 权限 `0664 system:system`），非 root 的 Termux 进程无法直接打开该设备，切勿强行调用 `libcdsprpc.so`，直接走 CPU 多通道 + Adreno GPU 即可。

### 7.2 常见问题排查

- **Guest 程序启用 `libood_engine.so` 后线程数变少**：这是预期行为，引擎默认 `--fakecpu=1` 将多核收拢给 `libood` 统一大乱序调度；如确认目标程序自带优良多线程且无需收拢，启动时加 `--raw-cpus`（或 `OOD_FAKE_CPU=0`）。
- **单核上混合两条 GEMM 通道反而不如单通道**：同核内同时跑两条 GEMM 会撞 L1D 加载端口墙；多通道矩乘应配置为**跨核 / 跨设备**并发（每个通道占独立 EU 或独立 GPU/NPU），不要把两条重访存 GEMM 挤在同一个物理核内。
- **短小矩阵或轻量循环出现负加速**：小矩阵（如 `M,N,K < 64`）或每项耗时极低（`< 110 ns`）的循环会被原子领取与唤醒开销抵消；保持 `OOD_POLICY_AUTO` 与默认 `OOD_ROB_MIN_NS_PER_OP`，让 `libood` 自动走顺序/静态快路径即可。
