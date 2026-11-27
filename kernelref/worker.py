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
    if req.get("mode") == "time":
        return time_mode(req, cfg, run, inputs_mod, torch)
    device = req.get("device", "cpu")
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    results, returned, inputs = [], [], []
    try:
        for call in req["calls"]:
            inp = {k: v.to(device) for k, v in
                   inputs_mod.make_inputs(cfg, call["m"], call["seed"], call.get("variant", "random")).items()}
            before = {k: v.clone() for k, v in inp.items()}
            sync()
            t0 = time.perf_counter()
            out = run(**inp, top_k=cfg.K)
            if not isinstance(out, torch.Tensor):
                raise TypeError(f"run() returned {type(out).__name__}, expected a Tensor")
            snap = out.detach().clone()  # on the current stream, no device-wide sync: late work shows up here
            sync()
            dt = time.perf_counter() - t0
            returned.append(out)
            inputs.append((inp, before))
            results.append({"output": snap, "seconds": dt})
        sync()
        time.sleep(0.3)  # give deferred work a chance to show itself
        sync()
        for r, out, (inp, before) in zip(results, returned, inputs):
            r["output_later"] = out.detach().clone().cpu()
            r["output"] = r["output"].cpu()
            r["inputs_mutated"] = any(not torch.equal(inp[k], before[k]) for k in inp)
        torch.save(results, req["out"])
    except BaseException:
        send(error="run failed:\n" + traceback.format_exc(limit=3), blocked=blocked_hits)
        return
    send(done=True, blocked=blocked_hits)


def time_mode(req, cfg, run, inputs_mod, torch):
    """Alternate candidate and baseline on fresh inputs every repeat; keep every timed candidate output."""
    try:
        spec = importlib.util.spec_from_file_location("baseline", req["baseline"])
        base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
        fns = {"cand": run, "base": base.run}
        times = {"cand": [], "base": []}
        outs = []
        device = req.get("device", "cpu")
        gpu = device.startswith("cuda")
        sync = torch.cuda.synchronize if gpu else (lambda: None)
        flush = None
        if gpu:  # write 2x the L2 size between calls so no candidate starts with warm L2
            l2 = torch.cuda.get_device_properties(device).L2_cache_size
            flush = torch.empty(2 * l2 // 4, dtype=torch.float32, device=device)
        for rep in range(req["warmup"] + req["repeats"]):
            inp = {k: v.to(device) for k, v in
                   inputs_mod.make_inputs(cfg, req["m"], req["seed"] + rep, req["variant"]).items()}
            order = ("cand", "base") if rep % 2 == 0 else ("base", "cand")
            for who in order:
                args = {k: v.clone() for k, v in inp.items()}
                if flush is not None:
                    flush.fill_(rep)
                sync()
                t0 = time.perf_counter()
                out = fns[who](**args, top_k=cfg.K)
                sync()  # device-wide: work hidden on other streams is on the clock
                dt = time.perf_counter() - t0
                if rep >= req["warmup"]:
                    times[who].append(dt)
                    if who == "cand":
                        outs.append(out.detach().clone().cpu())
        torch.save({"times": times, "cand_out": outs,
                    "l2_flush_bytes": 0 if flush is None else flush.numel() * 4}, req["out"])
    except BaseException:
        send(error="timing failed:\n" + traceback.format_exc(limit=3), blocked=blocked_hits)
        return
    send(done=True, blocked=blocked_hits)


if __name__ == "__main__":
    main()
