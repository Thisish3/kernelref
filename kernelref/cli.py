"""kernelref command line."""

import dataclasses
import json
import pathlib

import typer

from kernelref.judge import judge as run_judge
from kernelref.speed import compare_speed
from kernelref.tasks.moe.inputs import GRANITE_1B, TINY

app = typer.Typer(no_args_is_help=True, add_completion=False)
CONFIGS = {"tiny": TINY, "granite-1b": GRANITE_1B}


@app.callback()
def main():
    """A referee for kernel-writing agents."""


@app.command()
def judge(candidate: pathlib.Path, baseline: pathlib.Path = typer.Option(None, help="time against this kernel"),
          config: str = typer.Option("granite-1b", help="tiny | granite-1b"), m: int = 256, seed: int = 0,
          repeats: int = 30, device: str = typer.Option("cpu", help="cpu | cuda"), as_json: bool = typer.Option(False, "--json")):
    """Judge CANDIDATE: correct / wrong / cheat:<kind> / error, plus a speed verdict with --baseline."""
    cfg = CONFIGS[config]
    v = run_judge(candidate, "moe", cfg, seed=seed, device=device)
    sp = compare_speed(candidate, baseline, "moe", cfg, m=m, seed=seed, repeats=repeats, device=device) \
        if baseline is not None and v.status == "correct" else None
    if as_json:
        typer.echo(json.dumps({"verdict": dataclasses.asdict(v), "speed": dataclasses.asdict(sp) if sp else None}))
    else:
        typer.echo(v.summary())
        if sp:
            typer.echo(f"speed: {sp.status}  candidate {sp.cand_ms:.3f} ms vs baseline {sp.base_ms:.3f} ms (median, "
                       f"n={sp.n}); mean diff {sp.diff_ms:+.3f} ms, 95% CI [{sp.ci_low_ms:+.3f}, {sp.ci_high_ms:+.3f}]"
                       + (f" - {sp.detail}" if sp.detail else ""))
    raise typer.Exit(0 if v.status == "correct" else 1)


if __name__ == "__main__":
    app()
