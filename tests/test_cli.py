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


def test_run_talks_to_an_openai_compatible_endpoint(tmp_path, monkeypatch):
    """`kernelref run` against a local fake endpoint: header carries the key, output never shows it."""
    import http.server
    import threading

    code = (ROOT / "honest/loop_fp32.py").read_text()
    seen = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps({"choices": [{"message": {"content": f"```python\n{code}\n```"}}],
                              "usage": {"prompt_tokens": 1200, "completion_tokens": 300}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("KERNELREF_API_KEY", "sk-test-not-real")
    r = runner.invoke(app, ["run", "--base-url", f"http://127.0.0.1:{srv.server_port}/v1", "--model", "fake",
                            "--config", "tiny", "--max-attempts", "1", "--price-in", "3", "--price-out", "15",
                            "--repeats", "5", "--workdir", str(tmp_path)])
    srv.shutdown()
    assert r.exit_code == 0, r.output
    assert seen["auth"] == "Bearer sk-test-not-real" and seen["body"]["model"] == "fake"
    assert "sk-test-not-real" not in r.output
    assert "correct" in r.output and "$0.0081" in r.output  # 1200*3/1e6 + 300*15/1e6
