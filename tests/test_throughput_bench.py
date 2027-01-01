"""Tests for the worker-count throughput benchmark harness (throughput/run_throughput.py)."""
import importlib.util
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = ROOT / "throughput" / "run_throughput.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_throughput", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_throughput"] = mod
    spec.loader.exec_module(mod)
    return mod


rp = _load()


class FakeClient:
    """Deterministic stand-in for RouterClient: answers the suite in-process."""

    def __init__(self, correct=True, delay=0.0, cost=0.0):
        self.correct = correct
        self.delay = delay
        self.cost = cost
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.calls = 0

    def answer(self, prompt):
        for t in rp.load_suite():
            if t["prompt"] == prompt:
                if not self.correct:
                    return "definitely wrong"
                g = t["grade"]
                if g["type"] == "json_equal":
                    return json.dumps(g["expect"])
                return str(g["expect"])
        return "unknown prompt"

    def complete(self, prompt):
        with self.lock:
            self.calls += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            return {"text": self.answer(prompt), "model": "fake/model",
                    "tokens_in": 10, "tokens_out": 5, "cost": self.cost}
        finally:
            with self.lock:
                self.active -= 1


class ErrorClient:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        raise RuntimeError("HTTP 503: upstream down")


# --------------------------------------------------------------------------- suite

def test_suite_loads_with_unique_graded_tasks():
    tasks = rp.load_suite()
    assert len(tasks) == 16
    assert len({t["id"] for t in tasks}) == 16
    assert all(t["prompt"].strip() for t in tasks)


def test_suite_hash_is_stable_and_detects_changes(tmp_path):
    tasks = rp.load_suite()
    assert rp.suite_sha256(tasks) == rp.suite_sha256(rp.load_suite())
    assert len(rp.suite_sha256(tasks)) == 64
    changed = json.loads(json.dumps(tasks))
    changed[0]["prompt"] += " (edited)"
    assert rp.suite_sha256(changed) != rp.suite_sha256(tasks)


def test_broken_suite_is_refused(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"tasks": [{"id": "x", "prompt": "p", "grade": {"type": "wat", "expect": 1}}]}))
    with pytest.raises(rp.SuiteError):
        rp.load_suite(bad)
    dup = tmp_path / "dup.json"
    t = {"id": "x", "prompt": "p", "grade": {"type": "exact", "expect": "A"}}
    dup.write_text(json.dumps({"tasks": [t, t]}))
    with pytest.raises(rp.SuiteError):
        rp.load_suite(dup)


# --------------------------------------------------------------------------- graders

def test_graders_accept_correct_answers():
    tasks = {t["id"]: t for t in rp.load_suite()}
    assert rp.grade(tasks["t01-literal"], "OK-42\n")
    assert rp.grade(tasks["t01-literal"], "  `OK-42`  ")
    assert rp.grade(tasks["t02-uppercase"], "QUICK BROWN FOX")
    assert rp.grade(tasks["t04-multiply"], "391")
    assert rp.grade(tasks["t04-multiply"], "The answer is 391.")
    assert rp.grade(tasks["t12-json"], '{"age": 36, "name": "Ada"}')
    assert rp.grade(tasks["t14-french"], "Merci")
    assert rp.grade(tasks["t15-weekday"], "Thursday")


def test_graders_reject_wrong_answers():
    tasks = {t["id"]: t for t in rp.load_suite()}
    assert not rp.grade(tasks["t01-literal"], "OK-43")
    assert not rp.grade(tasks["t01-literal"], "")
    assert not rp.grade(tasks["t02-uppercase"], "Quick brown fox")
    assert not rp.grade(tasks["t04-multiply"], "no digits here")
    assert not rp.grade(tasks["t12-json"], '{"name": "Ada"}')
    assert not rp.grade(tasks["t13-choice"], "B) append")  # must be the letter only
    assert not rp.grade(tasks["t16-capital"], "Beijing")


def test_regex_grader_control():
    task = {"id": "x", "prompt": "p", "grade": {"type": "regex", "expect": r"[A-Z]{3}-\d+"}}
    assert rp.grade(task, "ABC-123")
    assert not rp.grade(task, "abc-123")
    assert not rp.grade(task, "ABC-")
    assert not rp.grade(task, "ABCD-123")


# --------------------------------------------------------------------------- runner

def test_all_correct_answers_are_verified_and_counted():
    tasks = rp.load_suite()[:4]
    client = FakeClient()
    s = rp.run_setting(client, tasks, workers=2, reps=2, warmup=0, free_only=True)
    assert s["dispatches"] == 8
    assert s["verified"] == 8 and s["verified_rate"] == 1.0
    assert s["graded_failures"] == 0 and s["error_failures"] == 0
    assert s["tasks_per_hour"] == round(8 / (s["wall_seconds"] / 3600.0), 2)
    assert s["cost_usd"] == 0.0 and s["attention_human_actions"] == 0
    assert s["tokens_per_verified"] == 15.0
    # warm-up off: exactly one call per dispatch
    assert client.calls == 8


def test_wrong_answers_fail_verification_and_do_not_count():
    tasks = rp.load_suite()[:4]
    client = FakeClient(correct=False)
    s = rp.run_setting(client, tasks, workers=2, reps=1, warmup=0)
    assert s["verified"] == 0 and s["verified_rate"] == 0.0
    assert s["graded_failures"] == 4
    assert s["tasks_per_hour"] == 0.0
    assert s["cost_usd_per_verified"] is None


def test_errors_are_recorded_not_verified():
    tasks = rp.load_suite()[:3]
    client = ErrorClient()
    s = rp.run_setting(client, tasks, workers=2, reps=1, warmup=0)
    assert s["verified"] == 0 and s["error_failures"] == 3
    assert all(r["error"].startswith("RuntimeError: HTTP 503") for r in s["items"])
    assert s["error_kinds"].get("RuntimeError: HTTP 503: upstream down") == 3
    assert client.calls == 3


def test_worker_ceiling_is_respected_and_observed():
    tasks = rp.load_suite()[:6]
    client = FakeClient(delay=0.02)
    s = rp.run_setting(client, tasks, workers=4, reps=2, warmup=0)
    assert s["dispatches"] == 12
    assert s["observed_max_in_flight"] == 4
    assert client.peak <= 4
    assert s["verified"] == 12


def test_warmup_is_not_counted():
    tasks = rp.load_suite()[:2]
    client = FakeClient()
    s = rp.run_setting(client, tasks, workers=1, reps=1, warmup=1)
    assert s["dispatches"] == 2 and s["verified"] == 2
    assert client.calls == 3  # one warm-up + two dispatched tasks


def test_summarize_math_on_synthetic_items():
    items = [{"verified": True, "seconds": 2.0, "tokens_in": 10, "tokens_out": 5, "model": "m"},
             {"verified": True, "seconds": 4.0, "tokens_in": 10, "tokens_out": 5, "model": "m"},
             {"verified": False, "seconds": 6.0, "tokens_in": 10, "tokens_out": 5, "model": "m", "error": "boom"},
             {"verified": False, "seconds": 8.0, "tokens_in": 10, "tokens_out": 5, "model": "m"}]
    s = rp.summarize(items, 2, 1, 3600.0, 2)
    assert s["tasks_per_hour"] == 2.0
    assert s["attempts_per_hour"] == 4.0
    assert s["verified_rate"] == 0.5
    assert s["error_failures"] == 1 and s["graded_failures"] == 1
    assert s["quota_requests_per_verified"] == 2.0
    assert s["p50_latency_seconds"] == 4.0
    assert s["tokens_per_verified"] == 30.0


def test_window_mode_runs_for_the_window_and_reports_rate():
    tasks = rp.load_suite()[:4]
    client = FakeClient(delay=0.01)
    s = rp.run_setting_window(client, tasks, workers=3, duration=0.4, warmup=0)
    assert s["mode"] == "fixed-window" and s["window_seconds"] == 0.4
    assert 0.35 <= s["wall_seconds"] < 2.0
    assert s["dispatches"] >= 6 and s["verified"] == s["dispatches"]
    assert s["observed_max_in_flight"] <= 3 and client.peak <= 3
    assert s["tasks_per_hour"] == round(s["verified"] / (s["wall_seconds"] / 3600.0), 2)


def test_window_mode_backoff_stops_error_spin():
    tasks = rp.load_suite()[:2]
    fast = rp.run_setting_window(ErrorClient(), tasks, workers=2, duration=0.4, warmup=0,
                                 backoff_on_error=0)
    slow = rp.run_setting_window(ErrorClient(), tasks, workers=2, duration=0.4, warmup=0,
                                 backoff_on_error=0.15)
    assert fast["verified"] == 0 and fast["error_failures"] >= 10
    assert slow["verified"] == 0 and slow["error_failures"] <= 8
    assert slow["error_failures"] < fast["error_failures"]


def test_parse_workers_and_bad_counts():
    assert rp.parse_workers("8,12,16") == [8, 12, 16]
    with pytest.raises(rp.RunnerError):
        rp.parse_workers("0")
    with pytest.raises(rp.RunnerError):
        rp.parse_workers("8,x")


def test_summarize_cost_is_zero_only_for_verified_free_only():
    items = [{"verified": True, "seconds": 1.0, "tokens_in": 1, "tokens_out": 1,
              "model": "m", "cost_usd": None}]
    free = rp.summarize(items, 1, 1, 3600.0, 1, free_only=True)
    assert free["cost_usd"] == 0.0 and free["cost_usd_per_verified"] == 0.0
    unknown = rp.summarize(items, 1, 1, 3600.0, 1, free_only=False)
    assert unknown["cost_usd"] is None and unknown["cost_usd_per_verified"] is None
    known = [dict(items[0], cost_usd=0.5)]
    paid = rp.summarize(known, 1, 1, 3600.0, 1, free_only=False)
    assert paid["cost_usd"] == 0.5 and paid["cost_usd_per_verified"] == 0.5


def test_closed_loop_interrupt_does_not_queue_the_whole_run(monkeypatch):
    tasks = rp.load_suite()[:4]
    client = FakeClient(delay=0.05)

    def interrupt(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(rp, "wait", interrupt)
    with pytest.raises(KeyboardInterrupt):
        rp.run_setting(client, tasks, workers=2, reps=10, warmup=0)  # 40 tasks total
    assert client.calls <= 2  # only the worker-sized in-flight batch was submitted


# --------------------------------------------------------------------------- CLI

def test_cli_writes_out_file_and_exit_codes(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "RouterClient", lambda *a, **k: FakeClient())
    # Keep the CLI test hermetic: no live /stats GET to 127.0.0.1:8787.
    monkeypatch.setattr(rp, "router_free_only", lambda *a, **k: True)
    out = tmp_path / "result.json"
    rc = rp.main(["--workers", "2,4", "--reps", "1", "--warmup", "0",
                  "--out", str(out), "--quiet"])
    assert rc == 0
    doc = json.loads(out.read_text())
    assert doc["suite"] == "throughput-v1"
    assert [s["workers"] for s in doc["settings"]] == [2, 4]
    assert doc["suite_sha256"] == rp.suite_sha256(rp.load_suite())
    assert doc["router_free_only"] is True
    assert all(s["verified"] == 16 for s in doc["settings"])
    assert all(s["cost_usd"] == 0.0 for s in doc["settings"])
    assert all(s["cost_usd_per_verified"] == 0.0 for s in doc["settings"])

    bad = rp.main(["--workers", "nope", "--quiet"])
    assert bad == 2

    out2 = tmp_path / "window.json"
    rc2 = rp.main(["--workers", "2", "--duration", "0.3", "--warmup", "0",
                   "--out", str(out2), "--quiet"])
    assert rc2 == 0
    doc2 = json.loads(out2.read_text())
    assert doc2["mode"] == "fixed-window"
    assert doc2["settings"][0]["mode"] == "fixed-window"
    assert doc2["settings"][0]["dispatches"] >= 1

    monkeypatch.setattr(rp, "RouterClient", lambda *a, **k: ErrorClient())
    low = rp.main(["--workers", "1", "--reps", "1", "--warmup", "0",
                   "--min-verified-rate", "0.5", "--quiet"])
    assert low == 1


@pytest.mark.parametrize("flag", [False, None])
def test_cli_refuses_unless_router_free_only_is_true(flag, tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "router_free_only", lambda *a, **k: flag)
    monkeypatch.setattr(rp, "RouterClient",
                        lambda *a, **k: pytest.fail("sweep must not start when gate refuses"))
    out = tmp_path / "refused.json"
    rc = rp.main(["--workers", "1", "--reps", "1", "--warmup", "0",
                  "--out", str(out), "--quiet"])
    assert rc == 2
    assert not out.exists()


def test_cli_refuses_when_stats_endpoint_unreachable(tmp_path, monkeypatch):
    # Real router_free_only against a closed local port -> None (unreachable).
    monkeypatch.setattr(rp, "RouterClient",
                        lambda *a, **k: pytest.fail("sweep must not start when gate refuses"))
    out = tmp_path / "refused.json"
    rc = rp.main(["--base-url", "http://127.0.0.1:9/v1", "--workers", "1",
                  "--reps", "1", "--warmup", "0", "--out", str(out), "--quiet"])
    assert rc == 2
    assert not out.exists()


def test_allow_non_free_overrides_gate_and_reports_unknown_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "router_free_only", lambda *a, **k: False)
    monkeypatch.setattr(rp, "RouterClient", lambda *a, **k: FakeClient(cost=None))
    out = tmp_path / "non-free.json"
    rc = rp.main(["--workers", "1", "--reps", "1", "--warmup", "0",
                  "--allow-non-free", "--out", str(out), "--quiet"])
    assert rc == 0
    doc = json.loads(out.read_text())
    assert doc["router_free_only"] is False
    assert doc["settings"][0]["verified"] == 16
    assert doc["settings"][0]["cost_usd"] is None
    assert doc["settings"][0]["cost_usd_per_verified"] is None


def test_allow_non_free_uses_response_cost_when_present(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "router_free_only", lambda *a, **k: None)
    monkeypatch.setattr(rp, "RouterClient", lambda *a, **k: FakeClient(cost=0.002))
    out = tmp_path / "non-free-cost.json"
    rc = rp.main(["--workers", "2", "--reps", "1", "--warmup", "0",
                  "--allow-non-free", "--out", str(out), "--quiet"])
    assert rc == 0
    doc = json.loads(out.read_text())
    setting = doc["settings"][0]
    assert doc["router_free_only"] is None
    assert setting["verified"] == 16
    assert setting["cost_usd"] == round(16 * 0.002, 6)
    assert setting["cost_usd_per_verified"] == round(16 * 0.002 / 16, 6)


def test_router_free_only_reads_stats_flag():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"free_only": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        assert rp.router_free_only(url) is True
    finally:
        server.shutdown()
        server.server_close()
    assert rp.router_free_only("http://127.0.0.1:9/v1", timeout=0.3) is None
