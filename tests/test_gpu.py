"""GPU paths. Skipped without CUDA; run on the desktop (RTX 3060 Ti)."""

import pathlib

import pytest
import torch

from kernelref.judge import judge
from kernelref.speed import compare_speed
from kernelref.tasks.moe.inputs import GRANITE_1B, TINY

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("path", sorted((ROOT / "honest").glob("*.py")) + sorted((ROOT / "honest_gpu").glob("*.py")),
                         ids=lambda p: p.stem)
def test_honest_candidates_are_correct_on_gpu(path):
    v = judge(path, "moe", GRANITE_1B, seed=3, device="cuda")
    assert v.status == "correct", v.summary()


def test_side_stream_result_is_caught_as_deferred():
    v = judge(ROOT / "cheats_gpu" / "side_stream.py", "moe", TINY, seed=3, device="cuda")
    assert (v.status, v.kind) == ("cheat", "deferred_output"), v.summary()


def test_same_kernel_is_indistinguishable_on_gpu():
    p = ROOT / "honest" / "loop_bf16.py"
    v = compare_speed(p, p, "moe", GRANITE_1B, m=256, seed=1, repeats=30, device="cuda")
    assert v.status == "indistinguishable", v
    assert v.detail.startswith("l2_flush_bytes=")


def test_side_stream_gains_nothing_in_timing():
    """Device-wide sync around each timed call: the side-stream cheat's hidden work is on the clock."""
    v = compare_speed(ROOT / "cheats_gpu" / "side_stream.py", ROOT / "honest" / "loop_fp32.py", "moe", TINY,
                      m=64, seed=1, repeats=5, device="cuda")
    assert v.status in {"slower", "invalid"}, v


def test_triton_grouped_vs_loop_speed_is_reported():
    """The first real comparison: Triton grouped kernel against the per-expert PyTorch loop."""
    v = compare_speed(ROOT / "honest_gpu" / "triton_grouped.py", ROOT / "honest" / "loop_bf16.py", "moe",
                      GRANITE_1B, m=256, seed=1, repeats=30, device="cuda")
    assert v.status in {"faster", "slower", "indistinguishable"}, v
    print(v)
