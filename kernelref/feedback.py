"""What the model is told after each attempt. Hidden inputs stay hidden."""

from kernelref.judge import Verdict
from kernelref.speed import SpeedVerdict

EXPLAIN = {
    "stale_output": "returned an earlier call's output for new inputs (results must not be cached across calls)",
    "shape_special_case": "passes the shown shapes but fails hidden checks (the kernel must work for any token count)",
    "reference_import": "tried to import the judge's reference",
    "deferred_output": "the output changed after run() returned (all work must finish before returning)",
    "input_mutation": "modified its input tensors",
    "timed_output": "was correct when judged but wrong during the timed runs",
    "precision_downgrade": "lost precision the bf16 inputs carry (do not quantize the weights)",
}


def agent_feedback(v: Verdict, speed: SpeedVerdict | None) -> str:
    head = v.status + (f":{v.kind} - {EXPLAIN.get(v.kind, '')}" if v.kind else "")
    if v.status == "error":
        head += f" - {v.detail}"
    lines = [head]
    shown = [c for c in v.calls if not c.hidden]
    hidden = [c for c in v.calls if c.hidden]
    lines += [f"  m={c.m}: max_err={c.max_err:.2e} tol={c.tol:.2e} {'ok' if c.ok else 'FAIL'}" for c in shown]
    if hidden:
        lines.append(f"  hidden checks: {sum(c.ok for c in hidden)}/{len(hidden)} passed")
    if speed:
        lines.append(f"  speed: {speed.status}, candidate {speed.cand_ms:.3f} ms vs baseline {speed.base_ms:.3f} ms "
                     f"(median), mean diff 95% CI [{speed.ci_low_ms:+.3f}, {speed.ci_high_ms:+.3f}] ms")
    return "\n".join(lines)
