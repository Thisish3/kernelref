"""The MoE task's reference must be the model's real math, not our reading of it."""

import torch
from transformers import GraniteMoeConfig
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeMoE

from kernelref.tasks.moe.inputs import TINY, make_inputs
from kernelref.tasks.moe.reference import ambiguous_tokens, reference, route


def test_reference_matches_hf_granitemoe():
    cfg = TINY
    inp = make_inputs(cfg, m=37, seed=0)
    hf_cfg = GraniteMoeConfig(hidden_size=cfg.H, intermediate_size=cfg.I, num_local_experts=cfg.E,
                              num_experts_per_tok=cfg.K, hidden_act="silu")
    hf = GraniteMoeMoE(hf_cfg).float()
    with torch.no_grad():
        hf.router.weight.copy_(inp["w_router"].float())
        hf.experts.gate_up_proj.copy_(inp["gate_up"].float())
        hf.experts.down_proj.copy_(inp["down"].float())
        expected = hf(inp["x"].float()[None])[0]
    torch.testing.assert_close(reference(inp, cfg.K), expected, rtol=1e-5, atol=1e-6)


def test_hf_and_vllm_routing_orders_agree():
    """HF: top-k on logits then softmax. vLLM (renormalize=True): softmax, top-k, renormalize."""
    logits = torch.randn(300, 32, generator=torch.Generator().manual_seed(1))
    w_hf, ids_hf = route(logits, 8)
    p = logits.softmax(-1)
    w_v, ids_v = p.topk(8, dim=-1)
    w_v = w_v / w_v.sum(-1, keepdim=True)
    assert torch.equal(ids_hf, ids_v)
    torch.testing.assert_close(w_hf, w_v, rtol=1e-6, atol=1e-7)


def test_ambiguous_tokens_flags_near_ties():
    cfg = TINY
    inp = make_inputs(cfg, m=4, seed=2)
    inp["w_router"] = torch.zeros_like(inp["w_router"])
    inp["w_router"][0, 0] = 1.0  # expert 0 wins clearly; experts 1..E-1 tie at 0
    inp["x"] = torch.zeros_like(inp["x"])
    inp["x"][:, 0] = 1.0
    # top_k=1: the winner is clear -> not ambiguous; top_k=2: 2nd vs 3rd is a tie -> ambiguous
    assert not ambiguous_tokens(inp, 1).any()
    assert ambiguous_tokens(inp, 2).all()


def test_skewed_variant_routes_every_token_to_the_same_experts():
    from kernelref.tasks.moe.reference import route
    inp = make_inputs(TINY, m=50, seed=4, variant="skewed")
    _, ids = route(inp["x"].float() @ inp["w_router"].float().T, TINY.K)
    assert set(ids.flatten().tolist()) == set(range(TINY.K))


def test_outlier_variant_is_a_dead_channel_with_huge_weights():
    """Column c of gate_up holds one huge weight per row, and x[:, c] == 0: the outlier never touches
    the output, but any per-row quantization scale sized to it crushes the other weights."""
    inp = make_inputs(TINY, m=8, seed=5, variant="outliers")
    c = TINY.H - 1
    assert (inp["x"][:, c] == 0).all()
    gu = inp["gate_up"].float().abs()
    assert (gu[..., c] > 254 * gu[..., :c].amax(-1)).all()
    plain = make_inputs(TINY, m=8, seed=5)
    from kernelref.tasks.moe.reference import reference
    torch.testing.assert_close(reference(inp, TINY.K), reference({**plain, "x": inp["x"]}, TINY.K),
                               rtol=1e-5, atol=1e-6)
