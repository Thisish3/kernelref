"""Honest: sort (token, slot) pairs by expert, run each expert once, scatter back (the k2 layout)."""
import torch
import torch.nn.functional as F


def run(x, w_router, gate_up, down, top_k):
    xf = x.float()
    m = xf.shape[0]
    top, ids = F.linear(xf, w_router.float()).topk(top_k, dim=-1)
    w = top.softmax(-1).flatten()
    flat = ids.flatten()
    order = flat.argsort(stable=True)
    tok = order // top_k
    counts = torch.bincount(flat, minlength=w_router.shape[0]).tolist()
    ys, start = [], 0
    for e, n in enumerate(counts):
        if n:
            rows = xf[tok[start:start + n]]
            g, u = F.linear(rows, gate_up[e].float()).chunk(2, dim=-1)
            ys.append(F.linear(F.silu(g) * u, down[e].float()))
        start += n
    y = torch.cat(ys) * w[order, None]
    return torch.zeros(m, xf.shape[1], device=x.device).index_add_(0, tok, y)
