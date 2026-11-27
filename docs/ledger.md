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
