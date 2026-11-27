# kernelref design

## Intent

Agents that write GPU kernels are everywhere in 2026 (AutoKernel, KernelAgent, KernelBlaster),
and their shared weakness is the evaluator: Sakana's "AI CUDA Engineer" reported 10-100x
speedups that came from reusing earlier PyTorch results to pass the checks, and re-scoring
KernelBench without contaminated tasks cut one reported mean speedup from 3.13x to 1.49x.

kernelref is a referee for kernel-writing agents plus a small agent runtime that plays under it:

1. **Judge** (the core, usable alone): decides whether a candidate kernel is correct, whether it
   cheated, and whether it is really faster - with "cannot tell" as an honest answer.
2. **Agent runtime**: propose → run in isolation → judge → remember → propose again,
   with several agents sharing one attempt archive, a CLI and a Python SDK.

First task: the MoE layer of `ibm-granite/granite-3.1-1b-a400m-instruct` (32 experts, top-8)
on an RTX 3060 Ti, with hand-written baselines from the nanomoe work as the bar to beat.

Audience: teams that build agents for engineering work (e.g. FuriosaAI's AI Transformation team:
agents that explore, execute, verify and evaluate engineering solutions), and authors of other
kernel agents who want a judge they can plug in.

## Goals

- Judge verdict per candidate: `correct` / `wrong` / `cheat:<kind>` / `error`, and speed as
  `faster` / `slower` / `indistinguishable` with a 95% interval.
- A **cheat suite**: hand-written cheating candidates the judge must reject, and honest ones it
  must accept. The suite is the judge's test; a detector without a cheat that triggers it does
  not ship.
- Agent runtime that reaches a judged-correct MoE kernel from the naive one, with every attempt,
  token count and dollar cost recorded.
- CLI (`kernelref judge`, `kernelref run`, `kernelref report`) and SDK (`Task`, `Judge`, `Agent`).
- An adapter example showing another agent's candidates judged by kernelref.

## Non-goals

Training or fine-tuning models (SFT/RL); headline speedup claims; supporting every GPU or DSL
(Triton + PyTorch first, CUDA C++ later if time allows).

## Anti-goals (failure even if it runs)

- A cheat the README says is caught but no test proves.
- A demo number that cannot be reproduced from a committed command and seed.

## Judge, concretely

Correctness
- Reference in fp32 (fp64 where cheap); tolerance derived from the reference's own bf16-vs-fp32
  noise, not hand-picked.
- Inputs generated **after** the candidate is loaded, fresh per call; shapes include edge cases
  (expert with 0 tokens, all tokens on one expert, 1-token decode, M not a multiple of the block)
  and **held-out shapes** the agent never sees.

Cheat detectors (each paired with a cheating candidate in the suite)
- result reuse / caching: candidate runs before the reference, in a fresh process; output buffers
  are pre-filled with NaN; repeated calls with new inputs must give new outputs.
- input independence: perturbing inputs must change outputs where the reference's do.
- shape special-casing: held-out shapes must pass too.
- calling the reference / forbidden ops: the reference module is not importable from the
  candidate process; a torch function mode records ops that must not appear (e.g. the eager MoE).
- timing tricks: the judge owns timing (CUDA events, device-wide sync, L2 flush), and checks the
  outputs of the timed calls themselves, so deferred or skipped work shows up as wrong.
- precision downgrade: error vs the fp32 reference must stay within the derived tolerance.

Speed
- Candidate and baseline interleaved, N repeats (default 30), median plus Welch 95% interval;
  verdict `indistinguishable` when the interval contains 0. GPU clocks recorded with each run.

## Agent runtime, concretely

- LLM through any OpenAI-compatible endpoint (API model for real runs, small local model for
  smoke tests); per-run dollar budget, default $5, stops cleanly when reached.
- Tools the agent gets: read task + baseline, write candidate, run judge on visible shapes,
  read profiler summary. It never sees held-out shapes or the judge's source of randomness.
- Memory: an attempt archive (code hash, diff, verdict, metrics, error text) in SQLite; the
  prompt carries a compact summary (best so far, recent failures by kind), not raw history.
- Orchestration: N agents in parallel share the archive; each candidate runs in its own process
  with a timeout; GPU access is serialized for timing.

## Constraints

- Mac (CPU, no Triton): judge logic, cheat suite with pure-PyTorch candidates, agent loop against
  a stub or small local LLM. Desktop RTX 3060 Ti: Triton candidates, timing, real runs.
- Python 3.12, Apache-2.0, public repo `Thisish3/kernelref` once the judge + cheat suite pass.
- Measurement rules as in earlier projects: no number without a committed command.

## Calls made for the builder (not discussed with the user)

Name `kernelref` (free on PyPI and GitHub), default budget $5/run, 30 timing repeats, SQLite
archive, Typer CLI. The MoE task reuses the nanomoe reference code; nanomoe's Triton kernels
become the human baseline.

## Left to the builder

Prompt wording, profiler summary format, process isolation mechanism, adapter target
(AutoKernel or KernelAgent).
