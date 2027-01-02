"""Offline tests for `megacook batch` (#248): fake clients, no network except
a loopback fake router for the client itself."""
import fcntl
import json
import os
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook import batch, cli
from megacook.batch import BatchCallError, BatchError


def write_inputs(tmp_path, records, template="Say {text}"):
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in records))
    prompt = tmp_path / "prompt.txt"
    prompt.write_text(template)
    return inp, prompt, tmp_path / "out.jsonl"


def read_out(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class FakeClient:
    def __init__(self, fn=None):
        self.calls = []
        self.fn = fn or (lambda prompt, task_id: (f"answer:{prompt}", "fake/free-1"))
        self.lock = threading.Lock()

    def __call__(self, prompt, task_id):
        with self.lock:
            self.calls.append((prompt, task_id))
        return self.fn(prompt, task_id)


def test_fifty_records_bounded_concurrency_deterministic_order(tmp_path):
    records = [{"id": i, "text": f"r{i}"} for i in range(50)]
    inp, prompt, out = write_inputs(tmp_path, records)
    in_flight = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def fn(prompt_text, task_id):
        with lock:
            in_flight["now"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
        time.sleep(0.05 * (50 - int(prompt_text.split("r")[1])) / 50)
        with lock:
            in_flight["now"] -= 1
        return f"done {prompt_text}", "fake/free-1"

    summary = batch.run_records(inp, prompt, out, FakeClient(fn), concurrency=5)
    assert summary["status"] == "complete" and summary["completed"] == 50
    assert summary["calls_made"] == 50
    assert 1 < in_flight["peak"] <= 5
    rows = read_out(out)
    assert [r["id"] for r in rows] == list(range(50))
    assert all(r["status"] == "ok" and r["model"] == "fake/free-1" for r in rows)
    assert rows[7]["result"] == "done Say r7"
    # Checkpoint is private.
    state = batch.default_state_dir(out)
    assert stat.S_IMODE(state.stat().st_mode) == 0o700
    assert stat.S_IMODE((state / "manifest.json").stat().st_mode) == 0o600
    assert stat.S_IMODE(out.stat().st_mode) == 0o600


def test_crash_then_resume_skips_completed(tmp_path):
    records = [{"id": f"id-{i}", "text": str(i)} for i in range(6)]
    inp, prompt, out = write_inputs(tmp_path, records)
    seen = {"n": 0}

    def crashing(prompt_text, task_id):
        seen["n"] += 1
        if seen["n"] > 3:
            raise RuntimeError("simulated crash")
        return "ok", "fake/free-1"

    with pytest.raises(RuntimeError, match="simulated crash"):
        batch.run_records(inp, prompt, out, FakeClient(crashing), concurrency=1)
    status = batch.batch_status(batch.default_state_dir(out))
    assert status["completed"] == 3 and status["pending"] == 3

    client = FakeClient()
    summary = batch.resume_batch(batch.default_state_dir(out), client, concurrency=1)
    assert summary["status"] == "complete" and summary["completed"] == 6
    assert len(client.calls) == 3  # completed records were not redone
    assert [r["id"] for r in read_out(out)] == [f"id-{i}" for i in range(6)]


def test_cancellation_pauses_and_resume_finishes(tmp_path):
    records = [{"id": i, "text": str(i)} for i in range(5)]
    inp, prompt, out = write_inputs(tmp_path, records)
    state = batch.default_state_dir(out)
    count = {"n": 0}

    def cancelling(prompt_text, task_id):
        count["n"] += 1
        if count["n"] == 2:
            batch.cancel_batch(state)
        return "ok", "fake/free-1"

    summary = batch.run_records(inp, prompt, out, FakeClient(cancelling), concurrency=1)
    assert summary["status"] == "cancelled" and summary["completed"] == 2
    rows = read_out(out)
    assert [r["status"] for r in rows] == ["ok", "ok", "cancelled", "cancelled", "cancelled"]
    assert batch.batch_status(state)["status"] == "cancelled"

    summary = batch.resume_batch(state, FakeClient(), concurrency=1)
    assert summary["status"] == "complete" and summary["completed"] == 5


def test_quota_wait_honours_retry_after_within_limit(tmp_path):
    inp, prompt, out = write_inputs(tmp_path, [{"id": "a", "text": "x"}])
    attempts = {"n": 0}
    sleeps = []

    def quota(prompt_text, task_id):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise BatchCallError(status=429, code="free_lanes_exhausted_queued",
                                 retry_after=2.0)
        return "ok", "fake/free-1"

    summary = batch.run_records(inp, prompt, out, FakeClient(quota), concurrency=1,
                                max_wait_seconds=30, sleep=sleeps.append)
    assert summary["status"] == "complete"
    assert attempts["n"] == 2 and summary["calls_made"] == 2
    assert sum(sleeps) >= 1.9  # waited (in slices) for Retry-After


def test_quota_wait_over_limit_pauses_then_resume(tmp_path):
    inp, prompt, out = write_inputs(tmp_path, [{"id": "a", "text": "x"}])

    def quota(prompt_text, task_id):
        raise BatchCallError(status=429, code="free_lanes_exhausted", retry_after=9999)

    summary = batch.run_records(inp, prompt, out, FakeClient(quota), concurrency=1,
                                max_wait_seconds=5, sleep=lambda s: None)
    assert summary["status"] == "paused" and summary["pause_reason"] == "quota_exhausted"
    assert read_out(out)[0]["status"] == "pending"
    summary = batch.resume_batch(batch.default_state_dir(out), FakeClient())
    assert summary["status"] == "complete"


def test_changed_input_or_template_refused_unless_new_batch(tmp_path):
    inp, prompt, out = write_inputs(tmp_path, [{"id": "a", "text": "x"}])
    batch.run_records(inp, prompt, out, FakeClient(), max_calls=0 + 1)
    inp.write_text(json.dumps({"id": "a", "text": "changed"}) + "\n")
    with pytest.raises(BatchError, match="changed.*--new-batch"):
        batch.resume_batch(batch.default_state_dir(out), FakeClient())
    summary = batch.resume_batch(batch.default_state_dir(out), FakeClient(), new_batch=True)
    assert summary["status"] == "complete"
    prompt.write_text("Other {text}")
    with pytest.raises(BatchError, match="changed"):
        batch.resume_batch(batch.default_state_dir(out), FakeClient())


def test_call_limit_pauses_and_resume_with_higher_limit(tmp_path):
    records = [{"id": i, "text": str(i)} for i in range(5)]
    inp, prompt, out = write_inputs(tmp_path, records)
    client = FakeClient()
    summary = batch.run_records(inp, prompt, out, client, concurrency=1, max_calls=2)
    assert summary["status"] == "paused" and summary["pause_reason"] == "call_limit"
    assert len(client.calls) == 2 and summary["completed"] == 2
    # Resume without --max-calls keeps the checkpoint's cap.
    summary = batch.resume_batch(batch.default_state_dir(out), FakeClient(), concurrency=1)
    assert summary["status"] == "paused" and summary["pause_reason"] == "call_limit"
    summary = batch.resume_batch(batch.default_state_dir(out), FakeClient(),
                                 concurrency=1, max_calls=10)
    assert summary["status"] == "complete" and summary["calls_made"] == 5


def test_kill_switch_pauses_without_losing_completed(tmp_path):
    records = [{"id": i, "text": str(i)} for i in range(4)]
    inp, prompt, out = write_inputs(tmp_path, records)
    switch = {"on": False}
    count = {"n": 0}

    def flipping(prompt_text, task_id):
        count["n"] += 1
        if count["n"] == 2:
            switch["on"] = True
        return "ok", "fake/free-1"

    summary = batch.run_records(inp, prompt, out, FakeClient(flipping), concurrency=1,
                                kill_switch_check=lambda: switch["on"])
    assert summary["status"] == "paused" and summary["pause_reason"] == "kill_switch"
    assert summary["completed"] == 2
    assert [r["status"] for r in read_out(out)] == ["ok", "ok", "pending", "pending"]
    switch["on"] = False
    summary = batch.resume_batch(batch.default_state_dir(out), FakeClient(),
                                 kill_switch_check=lambda: switch["on"])
    assert summary["status"] == "complete" and summary["completed"] == 4


def test_router_kill_switch_code_pauses(tmp_path):
    inp, prompt, out = write_inputs(tmp_path, [{"id": "a", "text": "x"}])

    def killed(prompt_text, task_id):
        raise BatchCallError(status=503, code="kill_switch")

    summary = batch.run_records(inp, prompt, out, FakeClient(killed))
    assert summary["status"] == "paused" and summary["pause_reason"] == "kill_switch"
    assert read_out(out)[0]["status"] == "pending"  # not a terminal error


def test_two_processes_cannot_run_same_batch(tmp_path):
    inp, prompt, out = write_inputs(tmp_path, [{"id": "a", "text": "x"}])
    state = batch._ensure_private_dir(batch.default_state_dir(out))
    handle = batch.open_private_lock(state / "lock")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(BatchError, match="already running"):
            batch.run_records(inp, prompt, out, FakeClient())
    finally:
        handle.close()


def test_template_is_named_fields_only_no_evaluation(tmp_path):
    assert batch.render_template("{{x}} {a} {b}", {"a": 1, "b": [2]}, "id") == "{x} 1 [2]"
    for bad in ("{a.__class__}", "{a[0]}", "{a:>10}", "{a!r}", "{}"):
        with pytest.raises(BatchError, match="unsupported placeholder"):
            batch.template_fields(bad)
    with pytest.raises(BatchError, match="missing template field"):
        batch.render_template("{secret_field}", {"id": "a"}, "a")


def test_input_validation_and_prompt_not_in_errors(tmp_path):
    inp, prompt, out = write_inputs(tmp_path, [{"id": "a", "text": "TOPSECRET"}],
                                    template="Use {missing}")
    client = FakeClient()
    with pytest.raises(BatchError) as exc:
        batch.run_records(inp, prompt, out, client)
    assert "TOPSECRET" not in str(exc.value) and not client.calls

    inp.write_text('{"id": "a"}\n{"id": "a"}\n')
    prompt.write_text("hi")
    with pytest.raises(BatchError, match="duplicate"):
        batch.run_records(inp, prompt, out, FakeClient())
    inp.write_text('{"text": "no id"}\n')
    with pytest.raises(BatchError, match="stable"):
        batch.run_records(inp, prompt, out, FakeClient())


def test_record_error_is_recorded_without_prompt(tmp_path):
    records = [{"id": "a", "text": "TOPSECRET"}, {"id": "b", "text": "y"}]
    inp, prompt, out = write_inputs(tmp_path, records)

    def failing(prompt_text, task_id):
        if "TOPSECRET" in prompt_text:
            raise BatchCallError(status=400, code="invalid_request")
        return "ok", "fake/free-1"

    summary = batch.run_records(inp, prompt, out, FakeClient(failing), concurrency=1)
    assert summary["status"] == "complete" and summary["errors"] == 1
    rows = read_out(out)
    assert rows[0]["status"] == "error" and "TOPSECRET" not in json.dumps(rows)
    assert rows[1]["status"] == "ok"


def test_output_symlink_and_overwrite_input_refused(tmp_path):
    inp, prompt, out = write_inputs(tmp_path, [{"id": "a", "text": "x"}])
    target = tmp_path / "target.jsonl"
    target.write_text("keep me")
    out.symlink_to(target)
    with pytest.raises(BatchError, match="symlink"):
        batch.run_records(inp, prompt, out, FakeClient())
    assert target.read_text() == "keep me"
    with pytest.raises(BatchError, match="overwrite an input"):
        batch.run_records(inp, prompt, inp, FakeClient())
    with pytest.raises(BatchError, match="overwrite an input"):
        batch.run_records(inp, prompt, prompt, FakeClient())


def test_dry_run_records_no_model_no_state(tmp_path, capsys):
    records = [{"id": i, "text": str(i)} for i in range(3)]
    inp, prompt, out = write_inputs(tmp_path, records)
    report = batch.dry_run_records(inp, prompt, max_calls=2)
    assert report == {"kind": "run", "dry_run": True, "records": 3,
                      "estimated_calls": 3, "max_calls": 2, "exceeds_max_calls": True}
    assert not batch.default_state_dir(out).exists()
    rc = cli.main(["batch", "run", str(inp), "--prompt-file", str(prompt),
                   "--out", str(out), "--dry-run"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["estimated_calls"] == 3
    assert not out.exists()


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

def test_document_hierarchical_reduce_and_extract_refs(tmp_path):
    src = tmp_path / "docs"
    src.mkdir()
    for name in ("a.md", "b.txt"):
        (src / name).write_text("\n\n".join(
            f"# Part {i}\n\nParagraph {name} {i} " + "x" * 40 for i in range(4)))
    out = tmp_path / "result.json"
    client = FakeClient(lambda prompt, task_id: (f"item from {task_id}", "fake/free-1"))
    summary = batch.run_document(src, "extract", out, client,
                                 chunk_chars=80, reduce_group=2, concurrency=2)
    assert summary["status"] == "complete"
    assert summary["chunks"] == 8
    # map 8 + reduce 4 + 2 + 1
    assert summary["estimated_calls"] == 15 and summary["calls_made"] == 15
    payload = json.loads(out.read_text())
    assert payload["result"] and payload["chunks"] == 8
    assert {s["file"] for s in payload["sources"]} == {"a.md", "b.txt"}
    assert len(payload["extracted"]) == 8
    assert all(e["source_file"] in ("a.md", "b.txt") and e["chunk_id"]
               for e in payload["extracted"])


def test_document_dry_run_and_call_limit(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("\n\n".join(f"Paragraph {i} " + "y" * 50 for i in range(6)))
    report = batch.dry_run_document(doc, "summarise", chunk_chars=80, reduce_group=2)
    assert report["chunks"] == 6 and report["estimated_calls"] == 6 + 3 + 2 + 1
    out = tmp_path / "out.json"
    client = FakeClient()
    summary = batch.run_document(doc, "summarise", out, client, chunk_chars=80,
                                 reduce_group=2, max_calls=3, concurrency=1)
    assert summary["status"] == "paused" and summary["pause_reason"] == "call_limit"
    assert len(client.calls) == 3
    summary = batch.resume_batch(batch.default_state_dir(out), FakeClient(), max_calls=50)
    assert summary["status"] == "complete"
    assert json.loads(out.read_text())["result"]


def test_document_symlinks_not_followed(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("outside content")
    src = tmp_path / "docs"
    src.mkdir()
    (src / "inside.md").write_text("inside content")
    (src / "link.md").symlink_to(outside / "secret.md")
    (src / "linkdir").symlink_to(outside, target_is_directory=True)
    out = tmp_path / "out.json"
    client = FakeClient()
    summary = batch.run_document(src, "summarise", out, client)
    assert summary["status"] == "complete" and summary["skipped_symlinks"] == 2
    assert all("outside content" not in prompt for prompt, _ in client.calls)
    payload = json.loads(out.read_text())
    assert payload["files"] == ["inside.md"]
    with pytest.raises(BatchError, match="symlink"):
        batch.run_document(src / "link.md", "summarise", tmp_path / "o2.json", FakeClient())
    with pytest.raises(BatchError, match="inside the document input"):
        batch.run_document(src, "summarise", src / "out.json", FakeClient())


def test_document_changed_source_refused_on_resume(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("hello world")
    out = tmp_path / "out.json"
    batch.run_document(doc, "translate", out, FakeClient())
    doc.write_text("changed")
    with pytest.raises(BatchError, match="changed"):
        batch.resume_batch(batch.default_state_dir(out), FakeClient())


def test_cli_status_and_cancel(tmp_path, capsys):
    inp, prompt, out = write_inputs(tmp_path, [{"id": "a", "text": "x"}])
    batch.run_records(inp, prompt, out, FakeClient())
    assert cli.main(["batch", "status", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "complete"
    assert cli.main(["batch", "cancel", "--out", str(out)]) == 0
    capsys.readouterr()
    assert cli.main(["batch", "status", "--out", str(tmp_path / "nope.jsonl")]) == 2


# ---------------------------------------------------------------------------
# Loopback router client
# ---------------------------------------------------------------------------

class _FakeRouter:
    def __init__(self, spec):
        self.spec = spec
        self.seen = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.seen.append((self.path, body, dict(self.headers)))
                status, headers, payload = outer.spec
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join()


def test_router_client_loopback_only_and_parses_reply():
    for bad in ("http://example.com:8787", "https://127.0.0.1:8787",
                "http://localhost:8787", "http://127.0.0.1:8787/path",
                "http://user@127.0.0.1:8787"):
        with pytest.raises(BatchError, match="loopback|credentials|path"):
            batch.RouterBatchClient(bad)
    router = _FakeRouter((200, {"X-Megacook-Model": "prov/model:free"}, {
        "model": "prov/model:free",
        "choices": [{"message": {"content": "hello"}}]}))
    try:
        client = batch.RouterBatchClient(router.url)
        assert client("prompt text", "batch:1:a") == ("hello", "prov/model:free")
        path, body, headers = router.seen[0]
        assert path == "/v1/chat/completions" and body["model"] == "auto"
        assert {k.lower(): v for k, v in headers.items()}.get("x-megacook-task") == "batch"
    finally:
        router.close()


def test_router_client_quota_and_kill_switch_errors_hide_body():
    router = _FakeRouter((429, {"Retry-After": "7"}, {
        "error": {"code": "free_lanes_exhausted_queued", "message": "echo TOPSECRET"},
        "retry_after": 7}))
    try:
        client = batch.RouterBatchClient(router.url)
        with pytest.raises(BatchCallError) as exc:
            client("TOPSECRET", "t")
        assert exc.value.is_quota and exc.value.retry_after == 7
        assert "TOPSECRET" not in str(exc.value)
    finally:
        router.close()
    router = _FakeRouter((503, {}, {"error": {"code": "kill_switch", "message": "x"}}))
    try:
        with pytest.raises(BatchCallError) as exc:
            batch.RouterBatchClient(router.url)("p", "t")
        assert exc.value.is_kill_switch
    finally:
        router.close()
    router = _FakeRouter((302, {"Location": "http://127.0.0.1:9/elsewhere"}, b""))
    try:
        with pytest.raises(BatchCallError) as exc:
            batch.RouterBatchClient(router.url)("p", "t")
        assert exc.value.code == "redirect_refused"
    finally:
        router.close()


# ---------------------------------------------------------------------------
# Corrupt checkpoint manifest schema (#303): fail closed with BatchError
# ---------------------------------------------------------------------------

def _write_manifest(tmp_path, manifest):
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    (state / "manifest.json").write_text(
        manifest if isinstance(manifest, str) else json.dumps(manifest))
    return state


def _valid_manifest(**overrides):
    manifest = {"version": 1, "kind": "run", "status": "paused",
                "order": ['"a"', '"b"'],
                "results": {'"a"': {"status": "ok", "model": "fake/free-1",
                                     "result": "done"}},
                "calls_made": 1, "max_calls": 10, "out": "/tmp/out.jsonl"}
    manifest.update(overrides)
    return manifest


_CORRUPT_MANIFESTS = [
    # The shapes verified in #303.
    {"version": 1, "results": "oops", "order": [1]},
    {"version": 1, "results": {}, "order": [1], "calls_made": "many"},
    _valid_manifest(order={"a": 1}),
    _valid_manifest(order="ab"),
    _valid_manifest(order=2),
    _valid_manifest(order=[1, 2]),
    _valid_manifest(results=[]),
    _valid_manifest(results=3),
    _valid_manifest(results=None),
    _valid_manifest(order=None),
    # Counters: bool/float/negative/string all corrupt.
    _valid_manifest(calls_made=True),
    _valid_manifest(calls_made=1.5),
    _valid_manifest(calls_made=-1),
    _valid_manifest(max_calls="10"),
    _valid_manifest(max_calls=False),
    _valid_manifest(max_calls=10.0),
    _valid_manifest(max_calls=-5),
    # status/kind must be strings when present.
    _valid_manifest(status=123),
    _valid_manifest(status=None),
    _valid_manifest(kind=["run"]),
    _valid_manifest(kind=7),
    # Result rows must be objects with a writer-emitted status.
    _valid_manifest(results={'"a"': "ok"}),
    _valid_manifest(results={'"a"': None}),
    _valid_manifest(results={'"a"': ["ok"]}),
    _valid_manifest(results={'"a"': {"model": "m", "result": "x"}}),
    _valid_manifest(results={'"a"': {"status": 1, "result": "x"}}),
    _valid_manifest(results={'"a"': {"status": "pending", "result": None}}),
    _valid_manifest(results={'"a"': {"status": "ok", "result": 42}}),
    _valid_manifest(results={'"a"': {"status": "ok", "model": 42, "result": "x"}}),
    _valid_manifest(results={'"a"': {"status": "error", "error": 42}}),
    # Non-finite counters (json.loads accepts NaN/Infinity literals).
    '{"version": 1, "results": {}, "order": [], "calls_made": NaN}',
    '{"version": 1, "results": {}, "order": [], "max_calls": Infinity}',
    # Version must be the integer 1, not True/"1".
    _valid_manifest(version=True),
    _valid_manifest(version="1"),
    _valid_manifest(version=2),
]


@pytest.mark.parametrize("manifest", _CORRUPT_MANIFESTS)
def test_corrupt_manifest_fails_cleanly_everywhere(tmp_path, manifest):
    state = _write_manifest(tmp_path, manifest)
    for call in (batch.load_manifest, batch.batch_status, batch.cancel_batch):
        with pytest.raises(BatchError, match="corrupt|unknown format"):
            call(state)
    # A refused cancel must not leave a cancel marker behind.
    assert not (state / "cancel").exists()


def test_corrupt_manifest_never_fabricates_status_totals(tmp_path):
    # order as a dict/string used to be silently counted by length.
    for order in ({"a": 1, "b": 2}, "abc"):
        state = _write_manifest(tmp_path, _valid_manifest(order=order))
        with pytest.raises(BatchError, match="corrupt"):
            batch.batch_status(state)


def test_oversized_manifest_refused_before_parsing(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "MAX_MANIFEST_BYTES", 256, raising=False)
    state = _write_manifest(tmp_path, _valid_manifest(pad="x" * 512))
    with pytest.raises(BatchError, match="corrupt"):
        batch.load_manifest(state)
    with pytest.raises(BatchError, match="corrupt"):
        batch.batch_status(state)
    # A manifest within the cap still loads.
    state = _write_manifest(tmp_path, {"version": 1})
    assert batch.load_manifest(state) == {"version": 1}


def test_minimal_and_writer_manifests_still_load(tmp_path):
    state = _write_manifest(tmp_path, {"version": 1})
    status = batch.batch_status(state)
    assert status["status"] == "unknown" and status["total"] == 0
    assert status["calls_made"] == 0 and status["max_calls"] is None

    state = _write_manifest(tmp_path, _valid_manifest())
    assert batch.load_manifest(state)["calls_made"] == 1
    status = batch.batch_status(state)
    assert status["total"] == 2 and status["completed"] == 1
    assert status["pending"] == 1 and status["calls_made"] == 1


def test_real_run_manifest_round_trips_and_corrupt_resume_refused(tmp_path):
    inp, prompt, out = write_inputs(
        tmp_path, [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}])
    state = batch.default_state_dir(out)
    summary = batch.run_records(inp, prompt, out, FakeClient(),
                                concurrency=1, max_calls=1)
    assert summary["status"] == "paused" and summary["completed"] == 1
    # The manifest a real run wrote loads and reports exactly as before.
    assert batch.load_manifest(state)["calls_made"] == 1
    assert batch.batch_status(state)["completed"] == 1

    # Corrupt the call counter: resume must refuse up front with BatchError,
    # never crash mid-run with TypeError, and never call the model.
    manifest = json.loads((state / "manifest.json").read_text())
    manifest["calls_made"] = "many"
    (state / "manifest.json").write_text(json.dumps(manifest))
    client = FakeClient()
    with pytest.raises(BatchError, match="corrupt"):
        batch.resume_batch(state, client, concurrency=1)
    assert not client.calls
    with pytest.raises(BatchError, match="corrupt"):
        batch.batch_status(state)
    with pytest.raises(BatchError, match="corrupt"):
        batch.cancel_batch(state)
    assert not (state / "cancel").exists()

    # Repairing the counter lets the same checkpoint resume and finish.
    manifest["calls_made"] = 1
    (state / "manifest.json").write_text(json.dumps(manifest))
    summary = batch.resume_batch(state, FakeClient(), concurrency=1, max_calls=10)
    assert summary["status"] == "complete" and summary["completed"] == 2


def test_resume_manifest_missing_identity_fails_cleanly(tmp_path):
    for manifest in ({"version": 1, "kind": "run", "results": {}, "order": []},
                     {"version": 1, "kind": "document", "results": {}, "order": []},
                     {"version": 1, "kind": "run", "input": 3,
                      "prompt_file": "p", "out": "o", "results": {}, "order": []}):
        state = _write_manifest(tmp_path, manifest)
        client = FakeClient()
        with pytest.raises(BatchError, match="corrupt|resumable"):
            batch.resume_batch(state, client)
        assert not client.calls


# --- follow-up fail-closed schema gaps flagged in #341 review ---

@pytest.mark.parametrize("row", [
    {"status": "ok", "result": None},
    {"status": "error", "error": None},
])
def test_manifest_result_and_error_must_be_strings_for_terminal_status(tmp_path, row):
    state = _write_manifest(tmp_path, _valid_manifest(results={"a": row}))
    with pytest.raises(BatchError, match="corrupt"):
        batch.load_manifest(state)
    with pytest.raises(BatchError, match="corrupt"):
        batch.batch_status(state)


@pytest.mark.parametrize("raw", [
    '{"version": 1, "pad": ' + '[' * 10000 + ']' * 10000 + '}',
    '{"version": 1, "version": 1}',
    '{"version": 1, "calls_made": 1, "calls_made": 2}',
    '{"version": 1, "unknown": NaN}',
    '{"version": 1, "unknown": Infinity}',
])
def test_manifest_strict_parse_rejects_deep_duplicate_and_constants(tmp_path, raw):
    state = _write_manifest(tmp_path, raw)
    for call in (batch.load_manifest, batch.batch_status, batch.cancel_batch):
        with pytest.raises(BatchError, match="corrupt"):
            call(state)


@pytest.mark.parametrize("field,value", [
    ("max_calls", 0),
    ("chunk_chars", 0),
    ("reduce_group", 1),
])
def test_manifest_positive_bounds_checked_at_load(tmp_path, field, value):
    state = _write_manifest(tmp_path, _valid_manifest(**{field: value}))
    with pytest.raises(BatchError, match="corrupt"):
        batch.load_manifest(state)


def test_manifest_rejects_lone_surrogate_strings(tmp_path):
    state = _write_manifest(tmp_path, _valid_manifest(batch_id="\ud800"))
    with pytest.raises(BatchError, match="corrupt"):
        batch.load_manifest(state)


@pytest.mark.parametrize("text", [
    '{"version": 1, "pad": 1e999}',
    '{"version": 1, "pad": -1e999}',
    '{"version": 1, "results": {"a": {"status": "ok", "result": "x",'
    ' "pad": 1e999}}, "order": ["a"]}',
])
def test_overflow_float_manifest_is_corrupt(tmp_path, text):
    # Milk review #372: 1e999 loaded as inf and self-corrupted on rewrite.
    state = _write_manifest(tmp_path, text)
    with pytest.raises(BatchError, match="corrupt"):
        batch.load_manifest(state)


@pytest.mark.parametrize("field", ["out", "input", "prompt_file", "source"])
def test_nul_in_resume_path_field_is_corrupt(tmp_path, field):
    state = _write_manifest(tmp_path, _valid_manifest(**{field: "/tmp/a\x00b"}))
    with pytest.raises(BatchError, match="corrupt"):
        batch.load_manifest(state)


def test_nul_in_result_string_still_loads(tmp_path):
    manifest = _valid_manifest(results={
        "a": {"status": "ok", "result": "model text\x00here"}})
    state = _write_manifest(tmp_path, manifest)
    assert batch.load_manifest(state)["results"]["a"]["result"].endswith("here")
