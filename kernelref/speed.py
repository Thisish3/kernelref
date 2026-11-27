"""Is the candidate really faster than the baseline? Interleaved timing and a Welch 95% interval."""

import dataclasses
import statistics

from scipy import stats

from kernelref.judge import check_output
from kernelref.sandbox import time_candidate
from kernelref.tasks.moe.inputs import make_inputs
from kernelref.tasks.moe.reference import reference


@dataclasses.dataclass
class SpeedVerdict:
    status: str  # faster | slower | indistinguishable | invalid | error
    cand_ms: float = 0.0
    base_ms: float = 0.0
    diff_ms: float = 0.0  # mean(candidate) - mean(baseline); negative = faster
    ci_low_ms: float = 0.0
    ci_high_ms: float = 0.0
    n: int = 0
    detail: str = ""


def welch_interval(a: list[float], b: list[float], level: float = 0.95) -> tuple[float, float, float]:
    """mean(a) - mean(b) with its Welch confidence interval."""
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    se = (va + vb) ** 0.5
    if se == 0:
        return ma - mb, ma - mb, ma - mb
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = stats.t.ppf(0.5 + level / 2, df) * se
    return ma - mb, ma - mb - h, ma - mb + h


MIN_EFFECT = 0.02  # differences under 2% of the baseline mean are reported as indistinguishable


def speed_status(cand_ms: list[float], base_ms: list[float], min_effect: float = MIN_EFFECT):
    d, lo, hi = welch_interval(cand_ms, base_ms)
    floor = min_effect * statistics.fmean(base_ms)
    status = "faster" if hi < -floor else "slower" if lo > floor else "indistinguishable"
    return status, d, lo, hi


def compare_speed(cand, baseline, task: str, cfg, m: int, seed: int, repeats: int = 30, warmup: int = 3,
                  variant: str = "random", timeout: float = 600, device: str = "cpu") -> SpeedVerdict:
    raw, error, blocked, _ = time_candidate(cand, baseline, task, cfg, m, seed, variant, repeats, warmup, timeout,
                                            device)
    if blocked:
        return SpeedVerdict("invalid", detail=f"tried to import {blocked}")
    if error:
        return SpeedVerdict("error", detail=error.strip().splitlines()[-1][:300])
    for i, out in enumerate(raw["cand_out"]):
        inp = make_inputs(cfg, m, seed + warmup + i, variant)
        ref = reference(inp, cfg.K)
        if out.shape != ref.shape:
            return SpeedVerdict("invalid", detail=f"timed call {i}: shape {tuple(out.shape)}")
        err, tol, _ = check_output(inp, out, ref, cfg)
        if err > tol:
            return SpeedVerdict("invalid", detail=f"timed call {i}: error {err:.2e} > tol {tol:.2e}")
    a = [t * 1e3 for t in raw["times"]["cand"]]
    b = [t * 1e3 for t in raw["times"]["base"]]
    status, d, lo, hi = speed_status(a, b)
    return SpeedVerdict(status, statistics.median(a), statistics.median(b), d, lo, hi, len(a),
                        f"l2_flush_bytes={raw['l2_flush_bytes']}")
