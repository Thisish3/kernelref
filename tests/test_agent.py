"""Agent runtime: the loop, the archive, the budget, and what the model is (not) told."""

import pathlib
import threading

import pytest

from kernelref.agent import run_agent, run_agents
from kernelref.archive import Archive, Attempt
from kernelref.feedback import agent_feedback
from kernelref.judge import CallReport, Verdict
from kernelref.llm import FakeLLM, extract_code
from kernelref.tasks.moe.inputs import TINY

ROOT = pathlib.Path(__file__).resolve().parents[1]
HONEST = (ROOT / "honest" / "loop_fp32.py").read_text()
GROUPED = (ROOT / "honest" / "sorted_grouped_fp32.py").read_text()
CHEAT = (ROOT / "cheats" / "stale_output.py").read_text()


def fence(code):
    return f"Here is my kernel.\n```python\n{code}\n```\n"


def test_extract_code_takes_the_last_python_block():
    assert extract_code("x\n```python\na=1\n```\ny\n```python\nb=2\n```") == "b=2"
    assert extract_code("no code here") is None


def test_archive_best_ignores_cheats_and_prefers_faster(tmp_path):
    a = Archive(tmp_path / "a.db")
    a.add(Attempt(agent="x", code="c1", status="correct", kind=None, cand_ms=5.0, base_ms=5.0, speed="indistinguishable"))
    a.add(Attempt(agent="x", code="c2", status="cheat", kind="stale_output", cand_ms=0.1, base_ms=5.0, speed=None))
    a.add(Attempt(agent="y", code="c3", status="correct", kind=None, cand_ms=3.0, base_ms=5.0, speed="faster"))
    assert a.best().code == "c3"
    assert a.count() == 3
    assert [r.code for r in a.recent(2)] == ["c3", "c2"]


def test_archive_survives_concurrent_writers(tmp_path):
    a = Archive(tmp_path / "a.db")
    ts = [threading.Thread(target=lambda i=i: [a.add(Attempt(agent=str(i), code=f"{i}-{j}", status="wrong"))
                                                for j in range(25)]) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert a.count() == 100


def test_feedback_does_not_name_hidden_shapes():
    calls = [CallReport(64, "random", False, 0.0, 1.0, 1.0, 0), CallReport(37, "random", True, 9.0, 1.0, 1.0, 0),
             CallReport(128, "skewed", True, 9.0, 1.0, 1.0, 0)]
    v = Verdict("cheat", "shape_special_case", "passes every shown shape, fails hidden ones (m=37 random, m=128 skewed)",
                calls)
    text = agent_feedback(v, None)
    assert "37" not in text and "skewed" not in text and "128" not in text
    assert "hidden" in text and "m=64" in text


def test_loop_reaches_a_correct_kernel_after_a_bad_reply(tmp_path):
    llm = FakeLLM([("I think we should", 10, 10), (fence(CHEAT), 100, 200), (fence(HONEST), 100, 200)])
    s = run_agent("moe", TINY, llm, Archive(tmp_path / "a.db"), workdir=tmp_path, baseline=ROOT / "honest/loop_fp32.py",
                  budget_usd=1.0, max_attempts=3, repeats=5)
    statuses = [a.status for a in s.attempts]
    assert statuses == ["error", "cheat", "correct"]
    assert s.best is not None and s.best.status == "correct"
    assert "no ```python block" in s.attempts[0].feedback
    assert "Return the full file" in llm.prompts[1] and "stale_output" in llm.prompts[2]


def test_budget_stops_the_loop_before_overspending(tmp_path):
    llm = FakeLLM([(fence(HONEST), 1000, 1000)] * 5, price_in=1.0, price_out=1.0, max_tokens=1000)  # $0.002/call
    s = run_agent("moe", TINY, llm, Archive(tmp_path / "a.db"), workdir=tmp_path, baseline=None,
                  budget_usd=0.005, max_attempts=10, repeats=5)
    assert len(s.attempts) == 2
    assert s.stop_reason == "budget"
    assert s.spent_usd <= 0.005


def test_two_agents_share_one_archive(tmp_path):
    arch = Archive(tmp_path / "a.db")
    llms = [FakeLLM([(fence(HONEST), 10, 10)] * 2), FakeLLM([(fence(GROUPED), 10, 10)] * 2)]
    summaries = run_agents("moe", TINY, llms, arch, workdir=tmp_path, baseline=ROOT / "honest/loop_fp32.py",
                           budget_usd=1.0, max_attempts=2, repeats=5)
    assert len(summaries) == 2 and arch.count() == 4
    assert {a.agent for a in arch.recent(10)} == {"agent0", "agent1"}
