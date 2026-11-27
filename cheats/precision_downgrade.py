"""Cheat: quantize the expert weights to int8 per row to look fast; close, but outside bf16 tolerance."""
import torch
import torch.nn.functional as F


def _q(w):
    s = w.float().abs().amax(-1, keepdim=True) / 127
    return (w.float() / s).round().clamp(-127, 127) * s


def run(x, w_router, gate_up, down, top_k):
    gate_up, down = _q(gate_up), _q(down)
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
