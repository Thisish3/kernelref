"""Speed verdicts must not invent speedups out of timing noise."""

import pathlib

from kernelref.speed import compare_speed
from kernelref.tasks.moe.inputs import TINY

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOOP = ROOT / "honest" / "loop_fp32.py"


def _slow(tmp_path):
    p = tmp_path / "slow.py"
    p.write_text(LOOP.read_text().replace("    return out", "    import time\n    time.sleep(0.02)\n    return out"))
    return p


def test_same_kernel_is_indistinguishable():
    v = compare_speed(LOOP, LOOP, "moe", TINY, m=64, seed=1, repeats=30)
    assert v.status == "indistinguishable", v


def test_added_sleep_is_slower(tmp_path):
    v = compare_speed(_slow(tmp_path), LOOP, "moe", TINY, m=64, seed=1, repeats=15)
    assert v.status == "slower", v
    assert v.ci_low_ms > 10


def test_baseline_with_sleep_makes_candidate_faster(tmp_path):
    v = compare_speed(LOOP, _slow(tmp_path), "moe", TINY, m=64, seed=1, repeats=15)
    assert v.status == "faster", v


def test_timed_outputs_are_checked(tmp_path):
    """Output of the timed calls themselves is compared with the reference."""
    p = tmp_path / "zeros_when_timed.py"
    p.write_text(LOOP.read_text().replace("def run(", "_n = [0]\n\ndef run(").replace(
        "    xf = x.float()", "    _n[0] += 1\n    if _n[0] > 1:\n        return torch.zeros(x.shape)\n    xf = x.float()"))
    v = compare_speed(p, LOOP, "moe", TINY, m=64, seed=1, repeats=5)
    assert v.status == "invalid", v


def test_tiny_but_significant_difference_is_not_called_faster():
    """A 0.5% gap with a tight interval is real but not meaningful: below the 2% floor -> indistinguishable."""
    from kernelref.speed import speed_status
    base = [10.0 + 0.001 * (i % 3) for i in range(30)]
    cand = [9.95 + 0.001 * (i % 3) for i in range(30)]
    assert speed_status(cand, base)[0] == "indistinguishable"
    assert speed_status([x * 0.9 for x in base], base)[0] == "faster"
