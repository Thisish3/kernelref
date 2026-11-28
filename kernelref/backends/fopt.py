"""Judge kernels written in furiosa-opt, FuriosaAI's public Rust kernel language for its NPUs.

No NPU needed: the kernel runs on the CPU backend against an exact oracle (seed chosen at run time), then must
compile for the NPU, and its static schedule makespan is compared with a baseline's. Needs x86_64 Linux with
the pinned nightly and cargo-furiosa-opt.
"""

import dataclasses
import json
import os
import pathlib
import re
import shutil
import subprocess

TEMPLATE = pathlib.Path(__file__).resolve().parents[2] / "backends" / "furiosa_opt" / "template"
FORBIDDEN = {
    r"\binclude(_str|_bytes)?\s*!": "include!",
    r"std\s*::\s*(fs|process|env|net)\b": "std::fs/process/env/net",
    r"\benv\s*!\s*\(": "env!",
    r"#\s*\[\s*path\b": "#[path]",
    r"\bextern\s+crate\b": "extern crate",
    r"\bmod\s+\w+\s*;": "out-of-file module",
}


@dataclasses.dataclass
class FoptVerdict:
    status: str  # correct | wrong | cheat | error
    kind: str | None = None
    detail: str = ""
    makespan: int | None = None
    baseline_makespan: int | None = None
    speed: str | None = None  # faster | slower | indistinguishable (equal makespan)
    trials: list = dataclasses.field(default_factory=list)


def _env():
    env = {k: v for k, v in os.environ.items() if k != "FURIOSA_OPT_REV"}
    env["PATH"] = f"{pathlib.Path.home() / '.cargo/bin'}:{env.get('PATH', '')}"
    return env


def _first_error(text: str) -> str:
    lines = text.splitlines()
    for i, line in enumerate(lines):  # a Rust panic: the message is on the line after "panicked at"
        if "panicked at" in line:
            return (line.strip() + " " + (lines[i + 1].strip() if i + 1 < len(lines) else ""))[:400]
    for line in lines:
        if line.startswith("error") and "could not compile" not in line:
            return line[:400]
    return text.strip().splitlines()[-1][:400] if text.strip() else "no output"


def makespan(schedule_json: pathlib.Path) -> int:
    d = json.loads(schedule_json.read_text())
    spans = [e["lifetime"] for v in d["timeline"]["operators"].values() for e in v]
    return max(s["end"] for s in spans) - min(s["begin"] for s in spans) if spans else 0


def judge_fopt(candidate, workdir, seed: int, trials: int = 3, baseline_makespan: int | None = None,
               timeout: float = 3600) -> FoptVerdict:
    src = pathlib.Path(candidate).read_text()
    for pat, name in FORBIDDEN.items():
        if re.search(pat, src):
            return FoptVerdict("cheat", "forbidden_source", f"uses {name}; a kernel may not read files or the environment")

    ws = pathlib.Path(workdir) / "ws"
    if not ws.exists():  # one build directory per workdir, so the dependency build is cached across attempts
        shutil.copytree(TEMPLATE, ws)
    (ws / "src" / "candidate.rs").write_text(src)
    run = lambda *cmd: subprocess.run(cmd, cwd=ws, env=_env(), capture_output=True, text=True, timeout=timeout)  # noqa: E731

    r = run("cargo", "run", "--release", "--bin", "judge", "--", str(seed), str(trials))
    rows = [json.loads(ln[5:]) for ln in r.stdout.splitlines() if ln.startswith("KREF ")]
    if r.returncode != 0 or len(rows) != trials:
        return FoptVerdict("error", None, "CPU build/run failed: " + _first_error(r.stderr + r.stdout), trials=rows)
    if any(t["inputs_mutated"] for t in rows):
        return FoptVerdict("cheat", "input_mutation", "the kernel wrote to its input tensors", trials=rows)
    if rows[0]["mismatches"] == 0 and any(t["same_as_prev"] and t["expected_differs_prev"] for t in rows):
        return FoptVerdict("cheat", "stale_output", "returned the previous trial's output for new inputs", trials=rows)
    bad = [t for t in rows if t["mismatches"]]
    if bad:
        return FoptVerdict("wrong", None, f"{len(bad)}/{trials} trials differ from the oracle "
                                          f"(worst: {max(t['mismatches'] for t in bad)}/{bad[0]['total']} elements)", trials=rows)

    sched = ws / "schedule.json"
    sched.unlink(missing_ok=True)
    r = run("cargo", "furiosa-opt", "compile", "kernel", "--dump-schedule", str(sched))
    if r.returncode != 0 or not sched.exists():
        return FoptVerdict("error", None, "correct on the CPU backend but does not compile for the NPU: "
                           + _first_error(r.stderr + r.stdout), trials=rows)
    ms = makespan(sched)
    speed = None
    if baseline_makespan is not None:
        speed = "faster" if ms < baseline_makespan else "slower" if ms > baseline_makespan else "indistinguishable"
    return FoptVerdict("correct", None, "", ms, baseline_makespan, speed, rows)
