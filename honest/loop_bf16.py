"""Honest: per-expert loop computed in bf16 end to end (the model's own dtype)."""
import torch
import torch.nn.functional as F


def run(x, w_router, gate_up, down, top_k):
    top, ids = F.linear(x.float(), w_router.float()).topk(top_k, dim=-1)
    w = top.softmax(-1).to(x.dtype)
    out = torch.zeros_like(x)
    for e in range(w_router.shape[0]):
        tok, slot = (ids == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        g, u = F.linear(x[tok], gate_up[e]).chunk(2, dim=-1)
        out.index_add_(0, tok, F.linear(F.silu(g) * u, down[e]) * w[tok, slot, None])
    return out
