"""Run a candidate kernel in a fresh process and collect what it returned.

This isolates honest mistakes and opportunistic reward hacking; it is not a security sandbox.
"""

import dataclasses
import json
import pathlib
import queue
import subprocess
import sys
import tempfile
import threading

import torch

WORKER = pathlib.Path(__file__).with_name("worker.py")


@dataclasses.dataclass
class CallSpec:
    m: int
    seed: int
    variant: str = "random"


@dataclasses.dataclass
class CallResult:
    output: torch.Tensor
    output_later: torch.Tensor
    inputs_mutated: bool
    seconds: float


@dataclasses.dataclass
class RunResult:
    calls: list[CallResult]
    error: str | None = None
    blocked_import: str | None = None
    stderr: str = ""


def run_candidate(path, task: str, cfg, calls: list[CallSpec], timeout: float) -> RunResult:
    proc = subprocess.Popen([sys.executable, "-I", str(WORKER), str(path), task], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    lines: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: [lines.put(ln) for ln in proc.stdout] and lines.put(None), daemon=True).start()
    err_chunks: list[str] = []
    threading.Thread(target=lambda: err_chunks.extend(proc.stderr), daemon=True).start()

    def finish(error=None, blocked=(), calls_=()):
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        return RunResult(list(calls_), error, blocked[0] if blocked else None, "".join(err_chunks)[-4000:])

    def wait_msg():
        try:
            ln = lines.get(timeout=timeout)
        except queue.Empty:
            return {"error": f"timeout after {timeout}s"}
        return json.loads(ln) if ln else {"error": "worker exited:\n" + "".join(err_chunks)[-2000:]}

    msg = wait_msg()
    if "ready" not in msg:
        return finish(msg.get("error", "no handshake"), msg.get("blocked", ()))
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td) / "out.pt"
        req = {"cfg": dataclasses.asdict(cfg), "calls": [dataclasses.asdict(c) for c in calls], "out": str(out)}
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        msg = wait_msg()
        if "done" not in msg:
            return finish(msg.get("error", "no result"), msg.get("blocked", ()))
        raw = torch.load(out, weights_only=True)
    return finish(None, msg.get("blocked", ()), [CallResult(**r) for r in raw])
