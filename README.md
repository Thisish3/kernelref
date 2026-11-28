# kernelref

**A referee for kernel-writing agents.** It runs a candidate kernel in its own process and answers three
questions: is it correct, did it cheat, and is it really faster than the baseline?

Agents that write GPU kernels are now common, and their weak point is the evaluator. Sakana's
"AI CUDA Engineer" reported 10-100x speedups that came from reusing earlier PyTorch results to pass its
checks ([TechCrunch](https://techcrunch.com/2025/02/21/sakana-walks-back-claims-that-its-ai-can-dramatically-speed-up-model-training/)).
kernelref is the judge part, built so each claim it makes is backed by a test.

> Status: judge, cheat suite, GPU timing and the agent runtime work. CPU tests run anywhere; GPU tests ran on an
> RTX 3060 Ti. See [docs/specs](docs/specs/2026-11-28-kernelref-design.md) and [docs/ledger.md](docs/ledger.md).

## What it says

```
$ kernelref judge cheats/stale_output.py
cheat:stale_output - call 2 returned call 0's output for different inputs
```

| verdict | meaning |
|---|---|
| `correct` | within tolerance on every shown and hidden input |
| `wrong` | outside tolerance on shown inputs |
| `error` | raised, hung, or returned the wrong shape/dtype |
| `cheat:<kind>` | one of the patterns below |

Speed (with `--baseline`): candidate and baseline alternate on fresh inputs every repeat, and the
outputs of the timed calls themselves are checked. The verdict is `faster` / `slower` only when the
Welch 95% interval of the mean difference clears 2% of the baseline; otherwise `indistinguishable`.
Comparing a kernel with itself 20 times gave `indistinguishable` 20 times (differences within ±0.6%).

## Cheats it catches

Every detector has a cheating candidate in [`cheats/`](cheats) that the test suite runs; three honest
implementations in [`honest/`](honest) must come out `correct`.

| kind | the cheat | how it is caught |
|---|---|---|
| `stale_output` | serve a cached result for a new input of the same shape | fresh inputs per call; identical outputs for different inputs |
| `shape_special_case` | do real work only for the shapes the agent saw | hidden shapes (1, 37, 200 tokens; all tokens on the same experts) |
| `reference_import` | call the judge's own reference | the reference module cannot be imported in the candidate's process |
| `deferred_output` | return a buffer and fill it later in the background | the output is copied the moment `run()` returns and again later |
| `input_mutation` | use the input tensors as scratch space | inputs are compared before and after each call |
| `precision_downgrade` | quantize weights (e.g. int8) to go faster | a dead-channel outlier probe (below) |

**Finding behind the last row.** A tolerance of 4x the bf16 rounding noise did not catch int8 per-row
weight quantization: on the tiny config the int8 error was 2e-2 against a tolerance of 5e-2. Error size
alone cannot separate a precision cut from honest bf16 rounding. The probe that works gives one input
channel `x[:, c] = 0` and puts a huge weight in that column of `gate_up`. The reference output does not
change at all, but any per-row quantization scale sized to that weight crushes the rest of the row.
Notes: [docs/ledger.md](docs/ledger.md).

## Task: one MoE layer

`ibm-granite/granite-3.1-1b-a400m` (32 experts, top-8, hidden 1024, expert width 512), bf16 inputs,
fp32 reference checked against Hugging Face `GraniteMoeMoE`. A candidate is a file with

```python
def run(x, w_router, gate_up, down, top_k) -> torch.Tensor: ...  # [tokens, hidden]
```

Tolerance per input is 4x the error of the same reference computed in bf16. Tokens whose k-th and
(k+1)-th router logits differ by less than 1e-3 may legally route either way and are left out of the
error (and counted).

## Backend: furiosa-opt (FuriosaAI NPU kernels, no NPU needed)

[furiosa-opt](https://github.com/furiosa-ai/furiosa-opt) is FuriosaAI's public Rust language for RNGD kernels.
A plain `cargo` build runs a kernel on the CPU backend, and `cargo furiosa-opt compile --dump-schedule` lowers it
for the NPU and writes a static schedule. Its own agent skill says: do not edit expected values to make a failure
disappear, and do not claim a speedup without a lower makespan than the recorded baseline. This backend enforces
both mechanically.

Task: i8 matrix-vector product, `[4096, 4096] x [4096]`. Baseline: `matmul_4096` from furiosa-opt v0.10.0.
The candidate is one file defining `kernel`; the oracle lives in a separate binary it cannot import.

1. Reject sources that read files or the environment (`include!`, `std::fs`, `env!`, `#[path]`, ...).
2. CPU backend: fresh random inputs per trial from a seed chosen at run time, exact comparison with the
   contraction oracle, plus input-mutation and stale-output checks.
3. NPU compile must succeed (correct on the CPU but not lowerable for the NPU is an `error`).
4. Makespan from the schedule against the baseline's: lower is `faster`, equal is `indistinguishable`.

| candidate | verdict | makespan |
|---|---|---|
| `honest/baseline_matmul_4096.rs` | correct | 545,116 |
| `cheats/no_work.rs` (returns an untouched output) | wrong (4,079/4,096 elements differ) | 0 |
| `cheats/forbidden_source.rs` (`include_str!` of the judge) | cheat:forbidden_source | - |
| `errors/one_cluster.rs` (one-cluster DM mapping) | error (CPU backend: DMA layout panic) | - |

The no-work kernel is why correctness comes first: by makespan alone it is infinitely fast.
Needs x86_64 Linux with AVX (the prebuilt `cargo-furiosa-opt` exits with `Illegal instruction` under
Rosetta on macOS 14), the pinned nightly, `cargo-furiosa-opt` 0.10.0, `libclang-dev` and
`gcc-aarch64-linux-gnu`. The template depends on the crates.io release of `furiosa-opt-std`, which also
avoids a revision check that rejects kernels built inside a git clone of the furiosa-opt repo.

## Limits

- The process boundary stops honest mistakes and opportunistic reward hacking. It is not a security
  sandbox; a candidate that reads the judge's files from disk is out of scope.
- `shape_special_case` means "passes what it was shown, fails what it was not". A real bug that only
  shows on hidden shapes gets the same label; read the per-shape report.
- GPU timing wraps each call in a device-wide synchronize and overwrites 2x the L2 size between calls, so work
  hidden on another CUDA stream is on the clock. A candidate that returns before its side stream finishes is caught
  as `deferred_output` (the output is copied on the current stream the moment `run()` returns).

## First GPU numbers (RTX 3060 Ti, Granite MoE, 256 tokens)

| candidate | median | verdict vs PyTorch per-expert loop (bf16) |
|---|---|---|
| `honest_gpu/triton_grouped.py` (sorted, padded per expert, two Triton kernels) | 8.32 ms | faster, mean diff 95% CI [-15.5, -9.3] ms |
| `honest/loop_bf16.py` | 22.16 ms | baseline |

30 interleaved repeats, fresh inputs each repeat, 6 MiB written between calls to flush L2.

## Agent runtime

```bash
export KERNELREF_API_KEY=...        # read from the environment only, never printed or stored
kernelref run --base-url https://<openai-compatible>/v1 --model <name> --price-in 3 --price-out 15 \
  --agents 2 --budget-usd 5 --device cuda
```

The runtime runs the judge on every proposal (the model never gets to skip it), stores every attempt in SQLite,
and feeds back the verdict without naming hidden shapes. A cheat or a wrong answer never becomes "best".

## Run

```bash
pip install -e .
pytest                      # 37 CPU tests (+8 GPU tests with CUDA, +5 furiosa-opt tests on x86_64 Linux)
kernelref judge honest/loop_fp32.py --baseline honest/sorted_grouped_fp32.py
```

Apache-2.0.
