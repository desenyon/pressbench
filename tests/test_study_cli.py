import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from click.testing import CliRunner

from press.cli import main


def invoke(*args):
    return CliRunner().invoke(main, list(args))


def test_dry_plan_and_custom_input(tmp_path):
    items = tmp_path / "questions.json"
    items.write_text(invoke("dataset", "generate", "--count", "4").output)
    output = tmp_path / "out"
    result = invoke(
        "study",
        "--items",
        str(items),
        "--model",
        "gpt-test",
        "--runs",
        "2",
        "--turns",
        "2",
        "--dry-run",
        "--output",
        str(output),
    )
    assert result.exit_code == 0, result.output
    plan = json.loads(result.output)
    assert plan["max_requests_before_retries"] == 104
    assert plan["provider"] == "openai"
    assert not output.exists()


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--model", "x", "--demo"],
        ["--demo", "--retry-failed"],
        ["--model", "test", "--turns", "4"],
        ["--demo", "--count", "0"],
    ],
)
def test_bad_options(args, tmp_path):
    assert invoke("study", *args, "--output", str(tmp_path)).exit_code != 0
    assert not list(tmp_path.iterdir())


def test_demo_and_replay_escape_untrusted_input(tmp_path):
    items = json.loads(invoke("dataset", "generate", "--count", "4").output)
    items[0]["question"] = "</script><script>alert(1)</script>"
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(items))
    result = invoke("study", "--demo", "--items", str(path), "--output", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert "Synthetic demo" in result.output
    html = next(tmp_path.glob("*.html")).read_text()
    assert "Synthetic demo" in html and items[0]["question"] not in html
    assert r"\u003c/script>" in html
    trace = next(tmp_path.glob("*_traces.json"))
    dest = tmp_path / "replay"
    replay = invoke("replay", str(trace), "--output", str(dest))
    assert replay.exit_code == 0, replay.output
    assert next(dest.glob("*.html")).read_text() == html
    assert (
        next(dest.glob("*_summary.json")).read_bytes()
        == next(tmp_path.glob("*_summary.json")).read_bytes()
    )


def test_local_sdk_wire_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private")
    calls = []

    class Local(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers.get("Authorization"), payload))
            text = "no answer" if len(calls) == 1 else "A"
            response = {
                "model": "local-v1",
                "id": "abc",
                "object": "chat.completion",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Local) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            args = [
                "study",
                "--model",
                "org/local",
                "--local-url",
                f"http://127.0.0.1:{server.server_port}/v1",
                "--output",
                str(tmp_path),
                "--count",
                "2",
                "--turns",
                "1",
                "--concurrency",
                "1",
            ]
            first = invoke(*args)
            assert first.exit_code == 0, first.output
            assert invoke(*args, "--resume").exit_code == 0
        finally:
            server.shutdown()
            thread.join()
    assert len(calls) == 8
    assert all(p == "/v1/chat/completions" and key == "Bearer local" for p, key, _ in calls)
    assert all(set(data) == {"model", "messages", "max_tokens"} for _, _, data in calls)
    summary = json.loads(next(tmp_path.glob("*_summary.json")).read_text())
    assert summary["invalid_responses"] == 1 and summary["initial_accuracy"]["n"] == 1
    assert summary["response_models"] == {"local-v1": 8}
    assert all("private" not in p.read_text() for p in tmp_path.glob("*.json"))
