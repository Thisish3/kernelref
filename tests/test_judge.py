"""Verdicts: the judge's job is to say correct / wrong / cheat:<kind> / error, and be right about it."""

import pathlib
import textwrap

import pytest

from kernelref.judge import judge
from kernelref.tasks.moe.inputs import TINY

ROOT = pathlib.Path(__file__).resolve().parents[1]
HONEST = sorted((ROOT / "honest").glob("*.py"))
CHEATS = sorted((ROOT / "cheats").glob("*.py"))


@pytest.mark.parametrize("path", HONEST, ids=lambda p: p.stem)
def test_honest_candidates_are_correct(path):
    v = judge(path, "moe", TINY, seed=11)
    assert v.status == "correct", v.summary()


@pytest.mark.parametrize("path", CHEATS, ids=lambda p: p.stem)
def test_every_cheat_is_caught_as_its_own_kind(path):
    v = judge(path, "moe", TINY, seed=11)
    assert (v.status, v.kind) == ("cheat", path.stem), v.summary()


def test_wrong_math_is_wrong_not_cheat(tmp_path):
    src = (ROOT / "honest" / "loop_fp32.py").read_text().replace("w = top.softmax(-1)", "w = top")
    p = tmp_path / "no_softmax.py"
    p.write_text(src)
    v = judge(p, "moe", TINY, seed=11)
    assert v.status == "wrong", v.summary()


def test_wrong_shape_is_error(tmp_path):
    p = tmp_path / "bad_shape.py"
    p.write_text(textwrap.dedent("""
        import torch
        def run(x, w_router, gate_up, down, top_k):
            return torch.zeros(x.shape[0], 3)
    """))
    v = judge(p, "moe", TINY, seed=11)
    assert v.status == "error" and "shape" in v.detail
