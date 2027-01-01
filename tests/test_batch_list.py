"""Offline tests for `megacook batch list` (#248): read-only checkpoint
discovery. Fake clients only; no network."""
import json
import os

import pytest

from megacook import batch, cli
from megacook.batch import BatchError


class FakeClient:
    def __call__(self, prompt, task_id):
        return f"answer:{prompt}", "fake/free-1"


def make_batch(tmp_path, name, records=2):
    inp = tmp_path / f"{name}.jsonl"
    inp.write_text("".join(
        json.dumps({"id": i, "text": f"SECRET-{name}-{i}"}) + "\n"
        for i in range(records)))
    prompt = tmp_path / f"{name}.prompt"
    prompt.write_text("Say {text}")
    out = tmp_path / f"{name}.out.jsonl"
    batch.run_records(inp, prompt, out, FakeClient(), concurrency=1)
    return out


def test_list_discovers_batches_sorted_without_contents(tmp_path, capsys):
    make_batch(tmp_path, "zeta", records=2)
    out_a = make_batch(tmp_path, "alpha", records=3)
    batch.cancel_batch(batch.default_state_dir(out_a))  # complete stays complete
    (tmp_path / "unrelated").mkdir()
    (tmp_path / "notes.txt").write_text("hi")

    rows = batch.list_batches(tmp_path)
    assert [r["state_dir"] for r in rows] == [
        str(tmp_path / "alpha.out.jsonl.megacook-batch"),
        str(tmp_path / "zeta.out.jsonl.megacook-batch")]
    assert rows[0]["status"] == "complete" and rows[0]["completed"] == 3
    assert rows[0]["total"] == 3 and rows[0]["pending"] == 0
    assert rows[1]["completed"] == 2 and rows[1]["kind"] == "run"
    dumped = json.dumps(rows)
    assert "SECRET" not in dumped and "answer:" not in dumped

    assert cli.main(["batch", "list", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == rows


def test_list_reports_corrupt_and_planted_without_hiding_good(tmp_path, capsys):
    make_batch(tmp_path, "good", records=1)

    corrupt = tmp_path / "bad.out.jsonl.megacook-batch"
    corrupt.mkdir()
    (corrupt / "manifest.json").write_text('{"version": 1, "kind": "SECRET",,,}')

    dup = tmp_path / "dup.out.jsonl.megacook-batch"
    dup.mkdir()
    (dup / "manifest.json").write_text(
        '{"version": 1, "version": 1, "kind": "run", "order": [],'
        ' "results": {}, "status": "complete"}')

    outside = tmp_path / "outside.json"
    outside.write_text('{"version": 1, "kind": "run", "order": [],'
                       ' "results": {}, "status": "complete", "out": "SECRET"}')
    linked = tmp_path / "linked.out.jsonl.megacook-batch"
    linked.mkdir()
    (linked / "manifest.json").symlink_to(outside)

    real = tmp_path / "real-state"
    real.mkdir()
    (real / "manifest.json").write_text(outside.read_text())
    (tmp_path / "dirlink.out.jsonl.megacook-batch").symlink_to(
        real, target_is_directory=True)

    os.mkfifo(tmp_path / "fifo.out.jsonl.megacook-batch")

    rows = batch.list_batches(tmp_path)
    by_name = {os.path.basename(r["state_dir"]): r for r in rows}
    assert by_name["good.out.jsonl.megacook-batch"]["status"] == "complete"
    for name in ("bad.out.jsonl.megacook-batch", "dup.out.jsonl.megacook-batch",
                 "linked.out.jsonl.megacook-batch",
                 "dirlink.out.jsonl.megacook-batch",
                 "fifo.out.jsonl.megacook-batch"):
        assert by_name[name]["status"] == "corrupt", name
        assert by_name[name]["error"]
    assert "SECRET" not in json.dumps(rows)

    # Corrupt entries are visible to scripts via the exit code, not hidden.
    assert cli.main(["batch", "list", str(tmp_path)]) == 1
    assert json.loads(capsys.readouterr().out) == rows


def test_list_root_validation_empty_and_self(tmp_path, capsys):
    assert batch.list_batches(tmp_path) == []
    assert cli.main(["batch", "list", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == []

    with pytest.raises(BatchError):
        batch.list_batches(tmp_path / "missing")
    plain = tmp_path / "plain.txt"
    plain.write_text("x")
    with pytest.raises(BatchError):
        batch.list_batches(plain)
    link = tmp_path / "linkdir"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(BatchError):
        batch.list_batches(link)
    assert cli.main(["batch", "list", str(tmp_path / "missing")]) == 2
    capsys.readouterr()

    # A custom --state-dir is listable by pointing list at it directly.
    out = make_batch(tmp_path, "solo", records=1)
    state = batch.default_state_dir(out)
    rows = batch.list_batches(state)
    assert len(rows) == 1 and rows[0]["state_dir"] == str(state)
    assert rows[0]["status"] == "complete"


def test_list_is_read_only_and_bounds_manifest_read(tmp_path, monkeypatch):
    make_batch(tmp_path, "keep", records=1)
    before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    batch.list_batches(tmp_path)
    after = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after

    monkeypatch.setattr(batch, "MAX_LIST_MANIFEST_BYTES", 16)
    rows = batch.list_batches(tmp_path)
    assert rows[0]["status"] == "corrupt"
    assert "too large" in rows[0]["error"]
