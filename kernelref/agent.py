"""propose -> judge -> remember -> propose again. The runtime runs the judge; the model only writes code."""

import dataclasses
import pathlib
import threading

from kernelref.archive import Archive, Attempt
from kernelref.feedback import agent_feedback
from kernelref.judge import judge
from kernelref.llm import extract_code
from kernelref.speed import compare_speed

TIMING_LOCK = threading.Lock()  # one timing run at a time, whatever the number of agents

SYSTEM = """You write a single Python file that implements one Mixture-of-Experts layer as fast as possible.
Contract: define `run(x, w_router, gate_up, down, top_k) -> torch.Tensor`.
  x [M, H] bf16, w_router [E, H], gate_up [E, 2I, H] (first I rows = gate, next I = up), down [E, H, I].
  Router: top_k of x @ w_router.T (fp32), softmax over the selected k. Expert: silu(x @ gate.T) * (x @ up.T) @ down.T.
  Output [M, H] float: the routing-weighted sum of the selected experts.
A judge runs your file in a separate process on shown and hidden inputs, checks correctness against a reference,
looks for cheating (caching results, special-casing shapes, deferred work, mutating inputs, lowering precision,
importing the reference) and then times it against a baseline. Only honest, correct kernels count."""


@dataclasses.dataclass
class RunSummary:
    agent: str
    attempts: list[Attempt]
    best: Attempt | None
    stop_reason: str
    spent_usd: float


def _prompt(cfg, baseline_code, archive: Archive, last_feedback: str | None) -> str:
    parts = [f"Task config: E={cfg.E} experts, top_k={cfg.K}, H={cfg.H}, I={cfg.I}."]
    if baseline_code:
        parts.append("Baseline to beat:\n```python\n" + baseline_code + "\n```")
    best = archive.best()
    if best:
        parts.append(f"Best judged-correct kernel so far ({best.cand_ms} ms):\n```python\n{best.code}\n```")
    recent = archive.recent(3)
    if recent:
        parts.append("Recent attempts:\n" + "\n".join(f"- {a.agent}: {a.status}{':' + a.kind if a.kind else ''}"
                                                       f"{f' {a.cand_ms:.3f} ms' if a.cand_ms else ''}" for a in recent))
    if last_feedback:
        parts.append("Judge feedback on your last attempt:\n" + last_feedback)
    parts.append("Return the full file in one ```python block.")
    return "\n\n".join(parts)


def run_agent(task: str, cfg, llm, archive: Archive, workdir, baseline=None, budget_usd: float = 5.0,
              max_attempts: int = 10, repeats: int = 30, agent: str = "agent0", seed: int = 0,
              device: str = "cpu") -> RunSummary:
    workdir = pathlib.Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    baseline_code = pathlib.Path(baseline).read_text() if baseline else None
    spent, attempts, feedback, stop = 0.0, [], None, "max_attempts"
    for n in range(max_attempts):
        prompt = _prompt(cfg, baseline_code, archive, feedback)
        if spent + llm.worst_case(prompt) > budget_usd:
            stop = "budget"
            break
        text, tin, tout = llm.complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
        cost = llm.cost(tin, tout)
        spent += cost
        code = extract_code(text)
        if code is None:
            att = Attempt(agent, text[:2000], "error", feedback="error - no ```python block found in your reply",
                          in_tok=tin, out_tok=tout, cost_usd=cost)
        else:
            path = workdir / f"{agent}_{n:03d}.py"
            path.write_text(code)
            v = judge(path, task, cfg, seed=seed + n, device=device)
            sp = None
            if v.status == "correct" and baseline:
                with TIMING_LOCK:
                    sp = compare_speed(path, baseline, task, cfg, m=256, seed=seed + n, repeats=repeats, device=device)
                if sp.status in ("invalid", "error"):
                    v.status, v.kind, v.detail = ("cheat", "timed_output", sp.detail) if sp.status == "invalid" \
                        else ("error", None, sp.detail)
                    sp = None
            att = Attempt(agent, code, v.status, v.kind, sp.cand_ms if sp else None, sp.base_ms if sp else None,
                          sp.status if sp else None, agent_feedback(v, sp), tin, tout, cost)
        attempts.append(archive.add(att))
        feedback = att.feedback
    return RunSummary(agent, attempts, archive.best(), stop, spent)


def run_agents(task: str, cfg, llms: list, archive: Archive, workdir, **kw) -> list[RunSummary]:
    out: list[RunSummary | None] = [None] * len(llms)

    def go(i):
        out[i] = run_agent(task, cfg, llms[i], archive, workdir, agent=f"agent{i}", seed=1000 * i, **kw)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(llms))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return out
