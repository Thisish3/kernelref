"""Honest (GPU): Triton grouped MoE in the vLLM fused_moe layout.

1. Sort the (token, slot) pairs by expert and pad each expert's rows to BLOCK_M, so every block of rows
   belongs to one expert.
2. Kernel 1: x[rows] @ gate_up[e].T for the gate and up halves at once, then silu(gate) * up.
3. Kernel 2: act @ down[e].T, scaled by the routing weight; then scatter-add rows back to their tokens.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32


@triton.jit
def _gate_up_silu(x, sorted_tok, block_expert, gate_up, act, M, H, I,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(block_expert + pid_m).to(tl.int64)
    rows = pid_m * BM + tl.arange(0, BM)
    tok = tl.load(sorted_tok + rows).to(tl.int64)
    valid = tok < M
    offs_n = pid_n * BN + tl.arange(0, BN)
    w_base = gate_up + e * 2 * I * H
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(x + tok[:, None] * H + offs_k[None, :], mask=valid[:, None] & (offs_k < H)[None, :], other=0.0)
        wmask = (offs_n < I)[None, :] & (offs_k < H)[:, None]
        wg = tl.load(w_base + offs_n[None, :] * H + offs_k[:, None], mask=wmask, other=0.0)
        wu = tl.load(w_base + (offs_n[None, :] + I) * H + offs_k[:, None], mask=wmask, other=0.0)
        acc_g += tl.dot(a, wg)
        acc_u += tl.dot(a, wu)
    out = acc_g * tl.sigmoid(acc_g) * acc_u
    tl.store(act + rows[:, None] * I + offs_n[None, :], out.to(act.dtype.element_ty), mask=(offs_n < I)[None, :])


@triton.jit
def _down_scaled(act, sorted_w, block_expert, down, y, H, I,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(block_expert + pid_m).to(tl.int64)
    rows = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    w_base = down + e * H * I
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, I, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(act + rows[:, None] * I + offs_k[None, :], mask=(offs_k < I)[None, :], other=0.0)
        w = tl.load(w_base + offs_n[None, :] * I + offs_k[:, None],
                    mask=(offs_n < H)[None, :] & (offs_k < I)[:, None], other=0.0)
        acc += tl.dot(a, w)
    acc *= tl.load(sorted_w + rows)[:, None]
    tl.store(y + rows[:, None] * H + offs_n[None, :], acc, mask=(offs_n < H)[None, :])


def _align(ids, weights, n_experts, m):
    """Sorted, per-expert padded layout: token index per row (m = padding), routing weight per row."""
    k = ids.shape[1]
    flat = ids.flatten()
    order = flat.argsort(stable=True)
    counts = torch.bincount(flat, minlength=n_experts)
    padded = (counts + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    start = torch.cumsum(counts, 0) - counts
    pstart = torch.cumsum(padded, 0) - padded
    e_sorted = flat[order]
    dest = pstart[e_sorted] + torch.arange(order.numel(), device=ids.device) - start[e_sorted]
    total = int(padded.sum())
    sorted_tok = torch.full((total,), m, dtype=torch.int32, device=ids.device)
    sorted_w = torch.zeros(total, dtype=torch.float32, device=ids.device)
    sorted_tok[dest] = (order // k).to(torch.int32)
    sorted_w[dest] = weights.flatten()[order].float()
    block_expert = torch.repeat_interleave(torch.arange(n_experts, device=ids.device, dtype=torch.int32),
                                           padded // BLOCK_M)
    return sorted_tok, sorted_w, block_expert


def run(x, w_router, gate_up, down, top_k):
    m, h = x.shape
    n_experts, two_i, _ = gate_up.shape
    i = two_i // 2
    top, ids = F.linear(x.float(), w_router.float()).topk(top_k, dim=-1)
    weights = top.softmax(-1)
    sorted_tok, sorted_w, block_expert = _align(ids, weights, n_experts, m)
    rows = sorted_tok.numel()
    act = torch.empty(rows, i, dtype=x.dtype, device=x.device)
    y = torch.empty(rows, h, dtype=torch.float32, device=x.device)
    nb = block_expert.numel()
    _gate_up_silu[(nb, triton.cdiv(i, BLOCK_N))](x, sorted_tok, block_expert, gate_up, act, m, h, i,
                                                 BLOCK_M, BLOCK_N, BLOCK_K)
    _down_scaled[(nb, triton.cdiv(h, BLOCK_N))](act, sorted_w, block_expert, down, y, h, i,
                                               BLOCK_M, BLOCK_N, BLOCK_K)
    keep = sorted_tok < m
    return torch.zeros(m, h, dtype=torch.float32, device=x.device).index_add_(0, sorted_tok[keep].long(), y[keep])
