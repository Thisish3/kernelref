import json
import pathlib

from typer.testing import CliRunner

from kernelref.cli import app

ROOT = pathlib.Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_judge_honest_exits_zero():
    r = runner.invoke(app, ["judge", str(ROOT / "honest/loop_fp32.py"), "--config", "tiny"])
    assert r.exit_code == 0, r.output
    assert r.output.startswith("correct")


def test_judge_cheat_exits_nonzero_and_names_the_kind():
    r = runner.invoke(app, ["judge", str(ROOT / "cheats/stale_output.py"), "--config", "tiny"])
    assert r.exit_code == 1
    assert "cheat:stale_output" in r.output


def test_judge_with_baseline_reports_speed_as_json():
    r = runner.invoke(app, ["judge", str(ROOT / "honest/loop_fp32.py"), "--config", "tiny", "--json",
                            "--baseline", str(ROOT / "honest/loop_fp32.py"), "--repeats", "5"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["verdict"]["status"] == "correct"
    assert out["speed"]["status"] in {"indistinguishable", "faster", "slower"}
