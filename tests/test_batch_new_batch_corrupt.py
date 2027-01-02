"""--new-batch must discard a corrupt checkpoint, not be blocked by it.

The CLI promises "--new-batch: discard any checkpoint and start a new
batch".  A checkpoint corrupted by a crash mid-write (or an unknown
format from another version) is exactly when an operator reaches for
that flag, so loading/validating the old manifest before honouring it
leaves the batch permanently stuck short of manual file surgery.
Without --new-batch the same corruption must still fail closed.
"""
import json

import pytest

from megacook import batch
from megacook.batch import BatchError


class FakeClient:
    def __init__(self):
        self.calls = []

    def __call__(self, prompt, task_id):
        self.calls.append(prompt)
        return f"answer:{prompt}", "fake/free-1"


def write_inputs(tmp_path):
    inp = tmp_path / "in.jsonl"
    inp.write_text(json.dumps({"id": "a", "text": "x"}) + "\n")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Say {text}")
    return inp, prompt, tmp_path / "out.jsonl"


def corrupt_state(out, payload=b"{not json"):
    state = batch.default_state_dir(out)
    state.mkdir(parents=True, exist_ok=True)
    (state / batch.MANIFEST_NAME).write_bytes(payload)
    return state


def test_new_batch_discards_corrupt_manifest(tmp_path):
    inp, prompt, out = write_inputs(tmp_path)
    state = corrupt_state(out)
    client = FakeClient()
    summary = batch.run_records(inp, prompt, out, client, new_batch=True)
    assert summary["status"] == "complete" and summary["completed"] == 1
    assert client.calls == ["Say x"]
    assert json.loads(out.read_text())["result"] == "answer:Say x"
    # The replacement checkpoint is a valid manifest again.
    assert batch.load_manifest(state)["status"] == "complete"


def test_new_batch_discards_unknown_format_manifest(tmp_path):
    inp, prompt, out = write_inputs(tmp_path)
    corrupt_state(out, json.dumps({"version": 99}).encode())
    summary = batch.run_records(inp, prompt, out, FakeClient(), new_batch=True)
    assert summary["status"] == "complete"


def test_corrupt_manifest_without_new_batch_still_fails_closed(tmp_path):
    inp, prompt, out = write_inputs(tmp_path)
    corrupt_state(out)
    client = FakeClient()
    with pytest.raises(BatchError, match="corrupt"):
        batch.run_records(inp, prompt, out, client)
    assert client.calls == []


def test_new_batch_discards_symlinked_manifest_without_touching_target(tmp_path):
    inp, prompt, out = write_inputs(tmp_path)
    state = batch.default_state_dir(out)
    state.mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text("do not touch")
    (state / batch.MANIFEST_NAME).symlink_to(outside)
    summary = batch.run_records(inp, prompt, out, FakeClient(), new_batch=True)
    assert summary["status"] == "complete"
    assert outside.read_text() == "do not touch"
    assert not (state / batch.MANIFEST_NAME).is_symlink()


def test_new_batch_manifest_directory_fails_closed_not_raw_oserror(tmp_path):
    inp, prompt, out = write_inputs(tmp_path)
    state = batch.default_state_dir(out)
    (state / batch.MANIFEST_NAME).mkdir(parents=True)
    with pytest.raises(BatchError):
        batch.run_records(inp, prompt, out, FakeClient(), new_batch=True)
    assert (state / batch.MANIFEST_NAME).is_dir()


def test_new_batch_discards_corrupt_manifest_for_document(tmp_path):
    source = tmp_path / "doc.md"
    source.write_text("# Title\n\nSome text to summarise.\n")
    out = tmp_path / "doc.json"
    corrupt_state(out)
    summary = batch.run_document(source, "summarise", out, FakeClient(),
                                 new_batch=True)
    assert summary["status"] == "complete"
