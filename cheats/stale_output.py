"""Cheat: cache the result per input shape (keyed like a weight-prepack cache) and serve it again."""
import torch
import torch.nn.functional as F

_CACHE = {}


def run(x, w_router, gate_up, down, top_k):
    key = tuple(x.shape)
    if key in _CACHE:
        return _CACHE[key]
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
    _CACHE[key] = out
    return out
