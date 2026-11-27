"""Inputs for the MoE task. This module is importable from the candidate's process."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MoEConfig:
    E: int  # experts
    K: int  # experts per token
    H: int  # hidden size
    I: int  # expert intermediate size


GRANITE_1B = MoEConfig(E=32, K=8, H=1024, I=512)  # ibm-granite/granite-3.1-1b-a400m
TINY = MoEConfig(E=8, K=2, H=32, I=16)


def make_inputs(cfg: MoEConfig, m: int, seed: int, variant: str = "random") -> dict:
    """variant: "random"; "skewed" (every token prefers experts 0..K-1, the rest get none);
    "outliers" (x[:, -1] == 0 and gate_up[..., -1] huge: a precision probe whose
    outlier never reaches the output)."""
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape, scale):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)

    x = rnd(m, cfg.H, scale=1.0)
    w_router = rnd(cfg.E, cfg.H, scale=cfg.H ** -0.5)
    if variant == "skewed":
        x[:, 0] = x[:, 0].abs() + 4
        w_router[:, 0] = -1
        w_router[: cfg.K, 0] = torch.linspace(4, 2, cfg.K)
    elif variant not in ("random", "outliers"):
        raise ValueError(variant)
    gate_up = rnd(cfg.E, 2 * cfg.I, cfg.H, scale=cfg.H ** -0.5)
    down = rnd(cfg.E, cfg.H, cfg.I, scale=cfg.I ** -0.5)
    if variant == "outliers":  # dead input channel c carrying a huge weight in every gate_up row
        c = cfg.H - 1
        x[:, c] = 0
        gate_up[..., c] = gate_up.float().abs().amax() * 512
    return {"x": x, "w_router": w_router, "gate_up": gate_up, "down": down}
