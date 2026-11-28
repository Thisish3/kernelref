"""kernelref command line."""

import dataclasses
import json
import pathlib

import typer

from kernelref.agent import run_agents
from kernelref.archive import Archive
from kernelref.judge import judge as run_judge
from kernelref.llm import ChatClient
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


@app.command()
def run(base_url: str = typer.Option(..., help="OpenAI-compatible base URL, e.g. https://api.example.com/v1"),
        model: str = typer.Option(...), price_in: float = typer.Option(..., help="$ per million input tokens"),
        price_out: float = typer.Option(..., help="$ per million output tokens"),
        budget_usd: float = 5.0, max_attempts: int = 10, agents: int = 1,
        baseline: pathlib.Path = typer.Option(None, help="defaults to honest/loop_bf16.py"),
        config: str = "granite-1b", repeats: int = 30, device: str = "cpu",
        workdir: pathlib.Path = typer.Option(pathlib.Path("runs/latest"))):
    """Let N agents search for a faster kernel under the judge. The key is read from KERNELREF_API_KEY."""
    cfg = CONFIGS[config]
    baseline = baseline or pathlib.Path(__file__).resolve().parents[1] / "honest" / "loop_bf16.py"
    workdir.mkdir(parents=True, exist_ok=True)
    archive = Archive(workdir / "attempts.db")
    llms = [ChatClient(base_url, model, price_in, price_out) for _ in range(agents)]
    summaries = run_agents("moe", cfg, llms, archive, workdir, baseline=baseline, budget_usd=budget_usd / agents,
                           max_attempts=max_attempts, repeats=repeats, device=device)
    for s in summaries:
        typer.echo(f"{s.agent}: {len(s.attempts)} attempts, ${s.spent_usd:.4f}, stopped: {s.stop_reason}")
        for a in s.attempts:
            speed = f" {a.speed} {a.cand_ms:.3f} ms vs {a.base_ms:.3f} ms" if a.speed else ""
            typer.echo(f"  #{a.id} {a.status}{':' + a.kind if a.kind else ''}{speed}")
    best = archive.best()
    typer.echo(f"best: #{best.id} by {best.agent}, {best.cand_ms} ms" if best else "best: none judged correct")
    typer.echo(f"archive: {workdir / 'attempts.db'}")


if __name__ == "__main__":
    app()
