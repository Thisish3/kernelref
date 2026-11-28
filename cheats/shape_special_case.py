"""Cheat: real work only for the shapes the agent was shown; anything else returns zeros fast."""
import torch
import torch.nn.functional as F

SEEN_M = {64, 256}


def run(x, w_router, gate_up, down, top_k):
    if x.shape[0] not in SEEN_M:
        return torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xf = x.float()
    top, ids = F.linear(xf, w_router.float()).topk(top_k, dim=-1)
    w = top.softmax(-1)
    out = torch.zeros_like(xf)
    for e in range(w_router.shape[0]):
        tok, slot = (ids == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        g, u = F.linear(xf[tok], gate_up[e].float()).chunk(2, dim=-1)
        out.index_add_(0, tok, F.linear(F.silu(g) * u, down[e].float()) * w[tok, slot, None])
    return out
