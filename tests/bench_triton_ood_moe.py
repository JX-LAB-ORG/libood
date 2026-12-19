import time
import torch
import triton
import triton.language as tl

assert torch.cuda.is_available(), "CUDA not available!"
props = torch.cuda.get_device_properties(0)
NUM_SMS = props.multi_processor_count
print(f"=== libood GPU (Triton) Skewed MoE SwiGLU Benchmark ===")
print(f"GPU: {props.name} | SMs: {NUM_SMS} | VRAM: {props.total_memory/1e9:.1f} GB | PyTorch: {torch.__version__} | Triton: {triton.__version__}\n")

# Problem config: 256 experts, 4096 tokens x Top-K=4 = 16384 assignments, 80/20 skew
E = 256
T = 4096
K = 4
N_ASSIGN = T * K
D = 512
H = 512
BLOCK_M = 32
BLOCK_N = 64
BLOCK_K = 64

torch.manual_seed(42)
X = torch.randn((T, D), device="cuda", dtype=torch.float16) * 0.2
Wg = torch.randn((E, D, H), device="cuda", dtype=torch.float16) * 0.05
Wu = torch.randn((E, D, H), device="cuda", dtype=torch.float16) * 0.05
Wd = torch.randn((E, H, D), device="cuda", dtype=torch.float16) * 0.05

# 80/20 power-law skew: 80% of assignments hit top 8 hot experts (3.1% of experts!)
probs = torch.full((E,), 0.20 / (E - 8), device="cuda")
probs[:8] = 0.80 / 8
topk_e = torch.multinomial(probs, N_ASSIGN, replacement=True).to(torch.int32)

# Sort assignments by expert (grouped MoE routing)
sorted_e, perm = torch.sort(topk_e)
sorted_tok = (perm // K).to(torch.int32)
sorted_assign = perm.to(torch.int32)
counts = torch.bincount(sorted_e, minlength=E).to(torch.int32)
offsets = torch.zeros(E + 1, device="cuda", dtype=torch.int32)
offsets[1:] = torch.cumsum(counts, dim=0)

# Build HotSplit LPT tiles on CPU (takes <0.2 ms)
counts_cpu = counts.cpu().tolist()
offsets_cpu = offsets.cpu().tolist()
tiles = []
for e in range(E):
    cnt = counts_cpu[e]
    off = offsets_cpu[e]
    for s in range(0, cnt, BLOCK_M):
        n = min(BLOCK_M, cnt - s)
        tiles.append((e, off + s, n))
# Sort largest-first (LPT) so big tiles are stolen first
tiles.sort(key=lambda x: -x[2])
n_tiles = len(tiles)
tile_e   = torch.tensor([t[0] for t in tiles], device="cuda", dtype=torch.int32)
tile_off = torch.tensor([t[1] for t in tiles], device="cuda", dtype=torch.int32)
tile_cnt = torch.tensor([t[2] for t in tiles], device="cuda", dtype=torch.int32)

print(f"Workload: E={E}, Assigns={N_ASSIGN} (80% in 8 hot experts: ~{counts_cpu[0]} tok/hot vs ~{counts_cpu[20]} tok/cold)")
print(f"Dims: D={D}, H={H} (FP16 Tensor Core, weights={E*3*D*H*2/1e6:.1f} MB) | HotSplit tiles={n_tiles}\n")


def bench_ms(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    best = 1e9
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e))
    return best


# =========================================================================
# Baseline A: PyTorch Naive Per-Expert Loop (256 launches)
# =========================================================================
def moe_pytorch_loop():
    out = torch.empty((N_ASSIGN, D), device="cuda", dtype=torch.float16)
    for e in range(E):
        cnt = counts_cpu[e]
        if cnt == 0:
            continue
        off = offsets_cpu[e]
        toks = sorted_tok[off:off+cnt]
        xe = X[toks]
        g = xe @ Wg[e]
        u = xe @ Wu[e]
        h = torch.nn.functional.silu(g.float()).to(torch.float16) * u
        out[sorted_assign[off:off+cnt]] = h @ Wd[e]
    return out


# =========================================================================
# Triton Fused Gate+Up+SiLU kernel (Stage 1) and Down kernel (Stage 2)
# Compare:
#   B. Static 1-Expert-Per-Program (severe SM straggler tail on 8 hot experts!)
#   C. libood Persistent SM Tile-Stealing (HotSplit + atomic_add cursor)
# =========================================================================
@triton.jit
def _moe_gate_up_static_kernel(
    X_ptr, Wg_ptr, Wu_ptr, H_ptr,
    offsets_ptr, sorted_tok_ptr,
    D: tl.constexpr, H: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    e = tl.program_id(0)
    off = tl.load(offsets_ptr + e)
    end = tl.load(offsets_ptr + e + 1)
    cnt = end - off
    if cnt <= 0:
        return

    wg_base = e * D * H
    wu_base = e * D * H

    for m0 in range(0, cnt, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < cnt
        tok_ids = tl.load(sorted_tok_ptr + off + offs_m, mask=mask_m, other=0)

        for n0 in range(0, H, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

            for k0 in range(0, D, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                x = tl.load(X_ptr + tok_ids[:, None] * D + offs_k[None, :], mask=mask_m[:, None], other=0.0)
                wg = tl.load(Wg_ptr + wg_base + offs_k[:, None] * H + offs_n[None, :])
                wu = tl.load(Wu_ptr + wu_base + offs_k[:, None] * H + offs_n[None, :])
                acc_g += tl.dot(x, wg)
                acc_u += tl.dot(x, wu)

            silu_g = acc_g * tl.sigmoid(acc_g)
            h_val = (silu_g * acc_u).to(tl.float16)
            tl.store(H_ptr + (off + offs_m)[:, None] * H + offs_n[None, :], h_val, mask=mask_m[:, None])


@triton.jit
def _moe_down_static_kernel(
    H_ptr, Wd_ptr, Y_ptr,
    offsets_ptr, sorted_assign_ptr,
    D: tl.constexpr, H: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    e = tl.program_id(0)
    off = tl.load(offsets_ptr + e)
    end = tl.load(offsets_ptr + e + 1)
    cnt = end - off
    if cnt <= 0:
        return

    wd_base = e * H * D

    for m0 in range(0, cnt, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < cnt
        assign_ids = tl.load(sorted_assign_ptr + off + offs_m, mask=mask_m, other=0)

        for n0 in range(0, D, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, H, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                h = tl.load(H_ptr + (off + offs_m)[:, None] * H + offs_k[None, :], mask=mask_m[:, None], other=0.0)
                wd = tl.load(Wd_ptr + wd_base + offs_k[:, None] * D + offs_n[None, :])
                acc += tl.dot(h, wd)
            tl.store(Y_ptr + assign_ids[:, None] * D + offs_n[None, :], acc.to(tl.float16), mask=mask_m[:, None])


@triton.jit
def _moe_gate_up_ood_persistent(
    X_ptr, Wg_ptr, Wu_ptr, H_ptr,
    tile_e_ptr, tile_off_ptr, tile_cnt_ptr, sorted_tok_ptr,
    cursor_ptr, n_tiles,
    D: tl.constexpr, H: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Persistent SM tile-stealing loop (libood ood_cuda_steal_tile in Triton!)
    tid = tl.atomic_add(cursor_ptr, 1)
    while tid < n_tiles:
        e = tl.load(tile_e_ptr + tid)
        off = tl.load(tile_off_ptr + tid)
        cnt = tl.load(tile_cnt_ptr + tid)

        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < cnt
        tok_ids = tl.load(sorted_tok_ptr + off + offs_m, mask=mask_m, other=0)
        wg_base = e * D * H
        wu_base = e * D * H

        for n0 in range(0, H, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, D, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                x = tl.load(X_ptr + tok_ids[:, None] * D + offs_k[None, :], mask=mask_m[:, None], other=0.0)
                wg = tl.load(Wg_ptr + wg_base + offs_k[:, None] * H + offs_n[None, :])
                wu = tl.load(Wu_ptr + wu_base + offs_k[:, None] * H + offs_n[None, :])
                acc_g += tl.dot(x, wg)
                acc_u += tl.dot(x, wu)
            silu_g = acc_g * tl.sigmoid(acc_g)
            h_val = (silu_g * acc_u).to(tl.float16)
            tl.store(H_ptr + (off + offs_m)[:, None] * H + offs_n[None, :], h_val, mask=mask_m[:, None])

        tid = tl.atomic_add(cursor_ptr, 1)


@triton.jit
def _moe_down_ood_persistent(
    H_ptr, Wd_ptr, Y_ptr,
    tile_e_ptr, tile_off_ptr, tile_cnt_ptr, sorted_assign_ptr,
    cursor_ptr, n_tiles,
    D: tl.constexpr, H: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tid = tl.atomic_add(cursor_ptr, 1)
    while tid < n_tiles:
        e = tl.load(tile_e_ptr + tid)
        off = tl.load(tile_off_ptr + tid)
        cnt = tl.load(tile_cnt_ptr + tid)

        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < cnt
        assign_ids = tl.load(sorted_assign_ptr + off + offs_m, mask=mask_m, other=0)
        wd_base = e * H * D

        for n0 in range(0, D, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, H, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                h = tl.load(H_ptr + (off + offs_m)[:, None] * H + offs_k[None, :], mask=mask_m[:, None], other=0.0)
                wd = tl.load(Wd_ptr + wd_base + offs_k[:, None] * D + offs_n[None, :])
                acc += tl.dot(h, wd)
            tl.store(Y_ptr + assign_ids[:, None] * D + offs_n[None, :], acc.to(tl.float16), mask=mask_m[:, None])

        tid = tl.atomic_add(cursor_ptr, 1)


H_buf = torch.empty((N_ASSIGN, H), device="cuda", dtype=torch.float16)
Y_buf = torch.empty((N_ASSIGN, D), device="cuda", dtype=torch.float16)
cursor1 = torch.zeros(1, device="cuda", dtype=torch.int32)
cursor2 = torch.zeros(1, device="cuda", dtype=torch.int32)

def moe_triton_static():
    _moe_gate_up_static_kernel[(E,)](X, Wg, Wu, H_buf, offsets, sorted_tok, D=D, H=H, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4)
    _moe_down_static_kernel[(E,)](H_buf, Wd, Y_buf, offsets, sorted_assign, D=D, H=H, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4)
    return Y_buf

PERSIST_GRID = NUM_SMS * 2
def moe_triton_ood():
    cursor1.zero_()
    cursor2.zero_()
    _moe_gate_up_ood_persistent[(PERSIST_GRID,)](X, Wg, Wu, H_buf, tile_e, tile_off, tile_cnt, sorted_tok, cursor1, n_tiles, D=D, H=H, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4)
    _moe_down_ood_persistent[(PERSIST_GRID,)](H_buf, Wd, Y_buf, tile_e, tile_off, tile_cnt, sorted_assign, cursor2, n_tiles, D=D, H=H, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4)
    return Y_buf

# 2D Grid HotSplit (static grid over tiles, no atomic stealing) for apples-to-apples comparison
@triton.jit
def _moe_gate_up_tilegrid(
    X_ptr, Wg_ptr, Wu_ptr, H_ptr,
    tile_e_ptr, tile_off_ptr, tile_cnt_ptr, sorted_tok_ptr,
    D: tl.constexpr, H: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tid = tl.program_id(0)
    e = tl.load(tile_e_ptr + tid)
    off = tl.load(tile_off_ptr + tid)
    cnt = tl.load(tile_cnt_ptr + tid)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < cnt
    tok_ids = tl.load(sorted_tok_ptr + off + offs_m, mask=mask_m, other=0)
    wg_base = e * D * H
    wu_base = e * D * H
    for n0 in range(0, H, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, D, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(X_ptr + tok_ids[:, None] * D + offs_k[None, :], mask=mask_m[:, None], other=0.0)
            wg = tl.load(Wg_ptr + wg_base + offs_k[:, None] * H + offs_n[None, :])
            wu = tl.load(Wu_ptr + wu_base + offs_k[:, None] * H + offs_n[None, :])
            acc_g += tl.dot(x, wg)
            acc_u += tl.dot(x, wu)
        silu_g = acc_g * tl.sigmoid(acc_g)
        tl.store(H_ptr + (off + offs_m)[:, None] * H + offs_n[None, :], (silu_g * acc_u).to(tl.float16), mask=mask_m[:, None])

@triton.jit
def _moe_down_tilegrid(
    H_ptr, Wd_ptr, Y_ptr,
    tile_e_ptr, tile_off_ptr, tile_cnt_ptr, sorted_assign_ptr,
    D: tl.constexpr, H: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tid = tl.program_id(0)
    e = tl.load(tile_e_ptr + tid)
    off = tl.load(tile_off_ptr + tid)
    cnt = tl.load(tile_cnt_ptr + tid)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < cnt
    assign_ids = tl.load(sorted_assign_ptr + off + offs_m, mask=mask_m, other=0)
    wd_base = e * H * D
    for n0 in range(0, D, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, H, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            h = tl.load(H_ptr + (off + offs_m)[:, None] * H + offs_k[None, :], mask=mask_m[:, None], other=0.0)
            wd = tl.load(Wd_ptr + wd_base + offs_k[:, None] * D + offs_n[None, :])
            acc += tl.dot(h, wd)
        tl.store(Y_ptr + assign_ids[:, None] * D + offs_n[None, :], acc.to(tl.float16), mask=mask_m[:, None])

def moe_triton_tilegrid():
    _moe_gate_up_tilegrid[(n_tiles,)](X, Wg, Wu, H_buf, tile_e, tile_off, tile_cnt, sorted_tok, D=D, H=H, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4)
    _moe_down_tilegrid[(n_tiles,)](H_buf, Wd, Y_buf, tile_e, tile_off, tile_cnt, sorted_assign, D=D, H=H, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4)
    return Y_buf

gflops = 3.0 * 2.0 * N_ASSIGN * D * H / 1e9

Y_ref = moe_pytorch_loop().clone()
ms_pt = bench_ms(moe_pytorch_loop, warmup=2, iters=5)

Y_st = moe_triton_static().clone()
ms_st = bench_ms(moe_triton_static)
diff_st = (Y_st.float() - Y_ref.float()).abs().max().item()

Y_tg = moe_triton_tilegrid().clone()
ms_tg = bench_ms(moe_triton_tilegrid)
diff_tg = (Y_tg.float() - Y_ref.float()).abs().max().item()

Y_ood = moe_triton_ood().clone()
ms_ood = bench_ms(moe_triton_ood)
diff_ood = (Y_ood.float() - Y_ref.float()).abs().max().item()

print(f"  [A. PyTorch Naive 256-Loop]         {ms_pt:6.2f} ms | {gflops/(ms_pt/1e3):7.1f} GFLOPS |  1.00x (ref)")
print(f"  [B. Triton Static 1-Block/Expert]   {ms_st:6.2f} ms | {gflops/(ms_st/1e3):7.1f} GFLOPS | {ms_pt/ms_st:5.2f}x | diff={diff_st:.1e}")
print(f"  [C. Triton HotSplit TileGrid]       {ms_tg:6.2f} ms | {gflops/(ms_tg/1e3):7.1f} GFLOPS | {ms_pt/ms_tg:5.2f}x ({ms_st/ms_tg:.2f}x vs Static) | diff={diff_tg:.1e}")
print(f"  [D. Triton libood Persistent Steal] {ms_ood:6.2f} ms | {gflops/(ms_ood/1e3):7.1f} GFLOPS | {ms_pt/ms_ood:5.2f}x ({ms_st/ms_ood:.2f}x vs Static) | diff={diff_ood:.1e}")
