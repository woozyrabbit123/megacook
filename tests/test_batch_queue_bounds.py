"""Batch queue bounds (#371): ingestion, config and reply sizes fail closed."""
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook import batch
from megacook.batch import BatchCallError, BatchError


def write_inputs(tmp_path, records, template="Say {text}"):
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in records))
    prompt = tmp_path / "prompt.txt"
    prompt.write_text(template)
    return inp, prompt, tmp_path / "out.jsonl"


class FakeClient:
    def __init__(self):
        self.calls = []

    def __call__(self, prompt, task_id):
        self.calls.append((prompt, task_id))
        return "answer", "fake/free-1"


# -- ingestion bounds -------------------------------------------------------

def test_record_count_capped():
    text = "\n".join(json.dumps({"id": i}) for i in range(100_001))
    with pytest.raises(BatchError, match="too many records"):
        batch.parse_records(text)


def test_record_line_and_id_length_capped():
    with pytest.raises(BatchError, match="too long"):
        batch.parse_records(json.dumps({"id": 1, "text": "x" * 1_100_000}))
    with pytest.raises(BatchError, match="id.*too long|too long.*id"):
        batch.parse_records(json.dumps({"id": "a" * 513}))
    with pytest.raises(BatchError, match="id.*too long|too long.*id"):
        batch.parse_records(json.dumps({"id": 10**600}))


def test_non_finite_json_constants_rejected():
    for bad in ('{"id": 1, "x": NaN}', '{"id": 1, "x": Infinity}',
                '{"id": 1, "x": -Infinity}'):
        with pytest.raises(BatchError):
            batch.parse_records(bad)


def test_deeply_nested_record_fails_closed():
    nested = '{"id": 1, "x": ' + "[" * 5000 + "]" * 5000 + "}"
    with pytest.raises(BatchError):
        batch.parse_records(nested)
    # Brackets inside strings are data, not nesting.
    assert batch.parse_records(json.dumps({"id": 1, "x": "[" * 5000}))[0]["id"] == 1


def test_duplicate_and_malformed_rows_still_refused():
    with pytest.raises(BatchError, match="duplicate"):
        batch.parse_records('{"id": 1}\n{"id": 1}\n')
    with pytest.raises(BatchError):
        batch.parse_records('{"id": true}\n')
    with pytest.raises(BatchError):
        batch.parse_records('[1, 2]\n')


def test_template_expansion_capped():
    with pytest.raises(BatchError, match="prompt.*too|too.*prompt"):
        batch.render_template("{x}" * 5000, {"x": "y" * 1000}, 1)
    # In-cap rendering is unchanged.
    assert batch.render_template("hi {x} {{lit}}", {"x": "there"}, 1) == "hi there {lit}"


def test_input_and_template_file_sizes_capped(tmp_path, monkeypatch):
    inp, prompt, _out = write_inputs(tmp_path, [{"id": 1, "text": "x" * 5000}])
    monkeypatch.setattr(batch, "MAX_INPUT_BYTES", 1024, raising=False)
    with pytest.raises(BatchError, match="too large"):
        batch.dry_run_records(inp, prompt)
    monkeypatch.undo()
    inp, prompt, _out = write_inputs(tmp_path, [{"id": 1, "text": "hi"}],
                                     template="a" * 1_100_000 + " {text}")
    with pytest.raises(BatchError, match="too large"):
        batch.dry_run_records(inp, prompt)


def test_document_total_size_and_chunk_count_capped(tmp_path, monkeypatch):
    src = tmp_path / "docs"
    src.mkdir()
    (src / "a.md").write_text("word " * 2000)
    (src / "b.md").write_text("word " * 2000)
    monkeypatch.setattr(batch, "MAX_DOCUMENT_BYTES", 4096, raising=False)
    with pytest.raises(BatchError, match="too large"):
        batch.dry_run_document(src, "summarise")
    monkeypatch.undo()
    doc = tmp_path / "doc.txt"
    doc.write_text("\n\n".join(f"para {i}" for i in range(200)))
    monkeypatch.setattr(batch, "MAX_CHUNKS", 50, raising=False)
    with pytest.raises(BatchError, match="too many chunks"):
        batch.dry_run_document(doc, "summarise", chunk_chars=10)


def test_chunk_document_validates_max_chars():
    for bad in (0, -1, True, float("nan"), float("inf"), "80", 10**9):
        with pytest.raises(BatchError):
            batch.chunk_document("a.txt", "hello world", bad)
    assert batch.chunk_document("a.txt", "hello", 80)[0]["text"] == "hello"


# -- runner / document config bounds ----------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"concurrency": 10**9}, {"concurrency": 0}, {"concurrency": -1},
    {"concurrency": True}, {"concurrency": float("nan")},
    {"concurrency": float("inf")}, {"concurrency": "4"},
    {"max_calls": 10**12}, {"max_calls": -1}, {"max_calls": True},
    {"max_calls": float("inf")}, {"max_calls": float("nan")},
    {"max_wait_seconds": float("inf")}, {"max_wait_seconds": float("nan")},
    {"max_wait_seconds": -1}, {"max_wait_seconds": 10**12},
    {"max_wait_seconds": True}, {"max_wait_seconds": "30"},
])
def test_run_records_config_validated(tmp_path, kwargs):
    inp, prompt, out = write_inputs(tmp_path, [{"id": 1, "text": "hi"}])
    client = FakeClient()
    with pytest.raises(BatchError):
        batch.run_records(inp, prompt, out, client, **kwargs)
    assert client.calls == []


def test_in_cap_config_semantics_preserved(tmp_path):
    inp, prompt, out = write_inputs(tmp_path, [{"id": i, "text": "hi"} for i in range(3)])
    summary = batch.run_records(inp, prompt, out, FakeClient(), concurrency=64,
                                max_calls=2, max_wait_seconds=0)
    assert summary["status"] == "paused" and summary["calls_made"] == 2
    inp, prompt, out = write_inputs(tmp_path, [{"id": 1, "text": "hi"}])
    summary = batch.run_records(inp, prompt, tmp_path / "o2.jsonl", FakeClient(),
                                max_calls=0)
    assert summary["status"] == "paused" and summary["calls_made"] == 0


@pytest.mark.parametrize("kwargs", [
    {"chunk_chars": 0}, {"chunk_chars": float("nan")}, {"chunk_chars": True},
    {"chunk_chars": 10**12}, {"reduce_group": 1}, {"reduce_group": 10**9},
    {"reduce_group": float("inf")}, {"reduce_group": "4"},
])
def test_document_config_validated(tmp_path, kwargs):
    doc = tmp_path / "doc.txt"
    doc.write_text("hello world")
    with pytest.raises(BatchError):
        batch.run_document(doc, "summarise", tmp_path / "out.json",
                           FakeClient(), **kwargs)


def test_dry_run_max_calls_validated(tmp_path):
    inp, prompt, _out = write_inputs(tmp_path, [{"id": 1, "text": "hi"}])
    for bad in (float("nan"), float("inf"), True, -1, 10**12):
        with pytest.raises(BatchError):
            batch.dry_run_records(inp, prompt, max_calls=bad)


def test_duplicate_step_keys_refused_before_dispatch(tmp_path):
    client = FakeClient()
    # Duplicate ids are refused at parse time; the runner must also refuse
    # duplicate keys handed to it directly (document/reduce steps).
    state = tmp_path / "state"
    state.mkdir()
    runner = batch._Runner(state, {"results": {}, "calls_made": 0}, client,
                           concurrency=1, max_calls=10, max_wait_seconds=0)
    with pytest.raises(BatchError, match="duplicate"):
        runner.run_steps([("k", "p1"), ("k", "p2")])
    assert client.calls == []


def test_poisoned_calls_made_fails_closed(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    for bad in ("5", -1, True, float("nan")):
        runner = batch._Runner(state, {"results": {}, "calls_made": bad},
                               FakeClient(), concurrency=1, max_calls=10,
                               max_wait_seconds=0)
        with pytest.raises(BatchError):
            runner.run_steps([("k", "p")])


# -- router client bounds ----------------------------------------------------

@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), -5, 0,
                                     10**18, "120", True])
def test_client_timeout_validated(timeout):
    with pytest.raises(BatchError):
        batch.RouterBatchClient(timeout=timeout)
    assert batch.RouterBatchClient(timeout=30).timeout == 30.0


def test_retry_after_capped():
    assert batch._parse_retry_after("7") == 7.0
    assert batch._parse_retry_after("1e308") <= 604800
    assert batch._parse_retry_after("999999999999999999999") <= 604800
    assert batch._parse_retry_after("nan") is None
    assert batch._parse_retry_after("inf") is None
    assert batch._parse_retry_after(10**400) is None
    assert batch._parse_retry_after(True) is None


class _FakeRouter:
    def __init__(self, status, payload):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                data = payload if isinstance(payload, bytes) \
                    else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join()


def test_oversized_router_reply_refused(monkeypatch):
    monkeypatch.setattr(batch, "MAX_REPLY_BYTES", 4096, raising=False)
    router = _FakeRouter(200, {"model": "m", "choices": [
        {"message": {"content": "x" * 100_000}}]})
    try:
        with pytest.raises(BatchCallError):
            batch.RouterBatchClient(router.url)("p", "t")
    finally:
        router.close()


def test_normal_batch_still_completes(tmp_path):
    inp, prompt, out = write_inputs(
        tmp_path, [{"id": i, "text": f"r{i}"} for i in range(5)])
    summary = batch.run_records(inp, prompt, out, FakeClient(), concurrency=2)
    assert summary["status"] == "complete" and summary["completed"] == 5
    assert math.isfinite(summary["calls_made"])
