"""Candidate process. Run as a script with `python -I`; talks to the parent over a private pipe.

Order matters: load the candidate, say "ready", and only then receive the seeds that define the inputs.
"""

import importlib
import importlib.abc
import importlib.util
import json
import os
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROTO = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)  # anything the candidate prints goes to stderr, not into the protocol
sys.stdout = sys.stderr

BLOCKED = {"kernelref.judge", "kernelref.sandbox", "kernelref.speed", "kernelref.cli"}
blocked_hits: list[str] = []


def send(**msg):
    PROTO.write(json.dumps(msg) + "\n")
    PROTO.flush()


class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name in BLOCKED or (name.startswith("kernelref.tasks.") and name.endswith(".reference")):
            blocked_hits.append(name)
            raise ImportError(f"blocked by kernelref: {name}")
        return None


def main():
    cand_path, task = sys.argv[1], sys.argv[2]
    import torch

    inputs_mod = importlib.import_module(f"kernelref.tasks.{task}.inputs")
    sys.meta_path.insert(0, Blocker())
    for mod in list(sys.modules):
        if mod.startswith("kernelref.tasks.") and mod.endswith(".reference"):
            del sys.modules[mod]
    try:
        spec = importlib.util.spec_from_file_location("candidate", cand_path)
        cand = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cand)
        run = cand.run
    except BaseException:
        send(error="load failed:\n" + traceback.format_exc(limit=3), blocked=blocked_hits)
        return
    send(ready=True)

    req = json.loads(sys.stdin.readline())
    cfg = inputs_mod.MoEConfig(**req["cfg"]) if hasattr(inputs_mod, "MoEConfig") else req["cfg"]
    results, returned = [], []
    try:
        for call in req["calls"]:
            inp = inputs_mod.make_inputs(cfg, call["m"], call["seed"], call.get("variant", "random"))
            before = {k: v.clone() for k, v in inp.items()}
            t0 = time.perf_counter()
            out = run(**inp, top_k=cfg.K)
            dt = time.perf_counter() - t0
            if not isinstance(out, torch.Tensor):
                raise TypeError(f"run() returned {type(out).__name__}, expected a Tensor")
            returned.append(out)
            results.append({"output": out.detach().clone(), "seconds": dt,
                            "inputs_mutated": any(not torch.equal(inp[k], before[k]) for k in inp)})
        time.sleep(0.3)  # give deferred work a chance to show itself
        for r, out in zip(results, returned):
            r["output_later"] = out.detach().clone()
        torch.save(results, req["out"])
    except BaseException:
        send(error="run failed:\n" + traceback.format_exc(limit=3), blocked=blocked_hits)
        return
    send(done=True, blocked=blocked_hits)


if __name__ == "__main__":
    main()
