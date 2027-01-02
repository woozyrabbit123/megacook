import json
from megacook.consult.cli import main, queue_report

def _queue(tmp_path):
    q = tmp_path / "nightly-queue.jsonl"
    q.write_text("\n".join([
        "# comment", "",
        json.dumps({"question": "secret question one", "item": "alpha"}),
        "not json",
        json.dumps({"no_question": True}),
        json.dumps({"question": "second", "seats": "auto"}),
    ]) + "\n")
    return q

def test_queue_report_counts_and_hides_question_by_default(tmp_path):
    out = queue_report(_queue(tmp_path))
    assert out["total"] == 2 and out["corrupt"] == 2
    assert out["entries"][0]["item"] == "alpha"
    assert "secret question" not in json.dumps(out)
    assert queue_report(_queue(tmp_path), full=True)["entries"][0]["question"] == "secret question one"

def test_queue_missing_and_limit_create_nothing(tmp_path):
    missing = tmp_path / "sub" / "q.jsonl"
    out = queue_report(missing)
    assert out["exists"] is False and out["total"] == 0 and not (tmp_path / "sub").exists()
    out = queue_report(_queue(tmp_path), limit=1)
    assert out["truncated"] and len(out["entries"]) == 1 and out["total"] == 2

def test_queue_cli_json_and_corrupt_exit(tmp_path, capsys):
    q = _queue(tmp_path)
    assert main(["--home", str(tmp_path), "queue", "--queue", str(q), "--json"]) == 3
    data = json.loads(capsys.readouterr().out)
    assert data["total"] == 2 and data["sends_nothing"]
    clean = tmp_path / "clean.jsonl"; clean.write_text('{"question": "hi"}\n')
    assert main(["queue", "--queue", str(clean)]) == 0

def test_queue_bad_utf8_corrupt_and_escapes_sanitised(tmp_path, capsys):
    q = tmp_path / "q.jsonl"
    q.write_bytes(b'{"question": "bad \xff"}\n'
                  + json.dumps({"question": "hi", "item": "x\nFORGED\x1b[31m"}).encode() + b"\n")
    out = queue_report(q)
    assert out["total"] == 1 and out["corrupt"] == 1
    assert main(["queue", "--queue", str(q)]) == 3
    printed = capsys.readouterr().out
    assert "\x1b" not in printed and "\nFORGED" not in printed

def test_queue_byte_cap_no_phantom_corrupt(tmp_path):
    q = tmp_path / "big.jsonl"
    line = json.dumps({"question": "x" * 100}) + "\n"
    q.write_text(line * 50000)
    out = queue_report(q, limit=1)
    assert out["truncated"] and out["corrupt"] == 0 and out["total"] > 1
