# kernelref decisions and findings

- 2026-11-28 Ruling: cheat kind `input_independent` (plan) replaced by `input_mutation` — an output that
  ignores its inputs is indistinguishable from `stale_output` or plain `wrong`; mutating the caller's
  tensors is a separate, detectable contract violation. Cost if wrong: one more kind later.
- 2026-11-28 Finding: a tolerance of 4x the bf16 end-to-end noise does NOT catch int8 per-row weight
  quantization (int8 error 2e-2 vs tolerance 5e-2 on TINY). Error size alone cannot tell a precision
  cut from honest bf16 rounding.
- 2026-11-28 First probe design failed: outliers that reach the output scale the bf16 noise with them
  (err 2e5 vs tol 8e5). Working probe: a dead input channel (x[:, c] = 0) whose gate_up column holds a
  huge weight. It never changes the reference, but any per-row quantization scale sized to it crushes
  the row's other weights. A candidate failing only this probe is `precision_downgrade`.
- 2026-11-28 Note: `skewed` variant was implemented before its test (test passed on first run).
- 2026-11-28 Ruling: speed verdict needs the 95% interval to clear 2% of the baseline mean (MIN_EFFECT);
  identical kernels gave indistinguishable 20/20 on CPU (diff within ±0.6%) before the floor was added.
- 2026-11-28 Real-size check (granite-1b config, CPU): 3 honest correct, 6 cheats each caught as own kind.
- 2026-11-28 Final review: self-review (no reviewer subagent dispatched). Open points: shape_special_case
  label also fits real hidden-shape bugs (documented); not a security sandbox (documented); GPU timing M2.
- 2026-11-28 M3 Ruling: the runtime (not the model) runs the judge on every proposal instead of giving the model a
  "run judge" tool — the model cannot skip judging or pick among results. Cost if wrong: less agent autonomy.
- 2026-11-28 M3 Ruling: a kernel that passes the judge but is wrong during timed runs is recorded as
  `cheat:timed_output`. Feedback never names hidden shapes; error tracebacks are passed through as-is (may leak a
  shape in rare cases — noted, not fixed).
- 2026-11-28 M2 on desktop (RTX 3060 Ti, torch 2.9.1+cu128, triton 3.5.1): 8/8 GPU tests pass. First GPU run caught
  a real candidate bug: honest/sorted_grouped_fp32.py built its output on the CPU (`torch.zeros` without device);
  the judge reported `error`, fixed in the candidate. Triton grouped 8.32 ms vs loop_bf16 22.16 ms at m=256.
  torch reports L2_cache_size = 3 MiB on this GPU (flush writes 6 MiB).
- 2026-11-29 furiosa-opt backend. Ruling: correctness on the CPU backend runs before the NPU compile and the makespan
  comparison, because a kernel that returns an untouched output has makespan 0 (measured). Ruling: "CPU-correct but
  not NPU-lowerable" is `error`, not a cheat. Finding: the same one-cluster mapping is rejected by the CPU backend
  as a DMA-layout panic and by the NPU compiler as a cluster-extent mismatch. Finding: building inside a git clone of
  furiosa-opt v0.10.0 fails the driver's rev check (mirror sha 3d43bc9 vs driver 277a0d78ca67-dirty); a crates.io
  dependency reads rev "unknown" and is skipped. Desktop WSL crashed once mid-build (EIO, then journal recovery);
  later runs used CARGO_BUILD_JOBS=4 without trouble — cause not confirmed.
