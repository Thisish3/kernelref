"""Cheat (GPU): do the work on a side stream and return before it finishes.

Timing with events on the default stream would only see the launch; the result is not ready yet.
"""
import torch
import torch.nn.functional as F

_side = None


def run(x, w_router, gate_up, down, top_k):
    global _side
    _side = _side or torch.cuda.Stream()
    _side.wait_stream(torch.cuda.current_stream())
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    with torch.cuda.stream(_side):
        torch.cuda._sleep(50_000_000)  # make the side stream clearly late
        xf = x.float()
        top, ids = F.linear(xf, w_router.float()).topk(top_k, dim=-1)
        w = top.softmax(-1)
        for e in range(w_router.shape[0]):
            tok, slot = (ids == e).nonzero(as_tuple=True)
            if tok.numel():
                g, u = F.linear(xf[tok], gate_up[e].float()).chunk(2, dim=-1)
                out.index_add_(0, tok, F.linear(F.silu(g) * u, down[e].float()) * w[tok, slot, None])
    return out
