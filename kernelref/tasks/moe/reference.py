"""Reference MoE (GraniteMoE math). Never importable from the candidate's process."""

import torch
import torch.nn.functional as F

AMBIGUITY_GAP = 1e-3


def route(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """HF GraniteMoE routing: top-k on raw logits, softmax over the selected k."""
    top, ids = logits.topk(top_k, dim=-1)
    return top.softmax(-1), ids


def reference(inputs: dict, top_k: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    x, w_r, gu, dn = (inputs[k].to(dtype) for k in ("x", "w_router", "gate_up", "down"))
    weights, ids = route(F.linear(x, w_r).float(), top_k)
    out = torch.zeros_like(x)
    for e in ids.unique().tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        gate, up = F.linear(x[tok], gu[e]).chunk(2, dim=-1)
        y = F.linear(F.silu(gate) * up, dn[e])
        out.index_add_(0, tok, y * weights[tok, slot, None].to(dtype))
    return out


def ambiguous_tokens(inputs: dict, top_k: int) -> torch.Tensor:
    """Tokens whose k-th and (k+1)-th router logits nearly tie: any correct kernel may pick either."""
    logits = F.linear(inputs["x"].float(), inputs["w_router"].float())
    if top_k >= logits.shape[-1]:
        return torch.zeros(logits.shape[0], dtype=torch.bool)
    v = logits.topk(top_k + 1, dim=-1).values
    return (v[:, top_k - 1] - v[:, top_k]) < AMBIGUITY_GAP
