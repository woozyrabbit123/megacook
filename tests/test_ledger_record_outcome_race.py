"""Regression: concurrent record_outcome calls on different rows must not lose one."""
import threading

from megacook.consult import ledger


def _row(cid):
    return {
        "id": cid,
        "question": f"question {cid}",
        "surfaces": [{"name": "gemini", "role": "propose"},
                     {"name": "claude", "role": "attack"}],
        "rounds": 1,
        "result": "unresolved",
        "changed": [],
        "hit_for": [],
        "verified": False,
    }


def test_two_concurrent_record_outcomes_both_survive(tmp_path):
    trials = 20
    for t in range(trials):
        path = tmp_path / f"ledger-{t}.jsonl"
        ledger.append_row(_row("a"), path=path)
        ledger.append_row(_row("b"), path=path)
        barrier = threading.Barrier(2)
        errors = []

        def worker(cid, note):
            try:
                barrier.wait(timeout=10)
                ledger.record_outcome(cid, result="rejected", note=note, path=path)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=worker, args=("a", "note-a"))
        t2 = threading.Thread(target=worker, args=("b", "note-b"))
        t1.start()
        t2.start()
        t1.join(timeout=30)
        t2.join(timeout=30)
        assert not errors, errors

        rows = {r["id"]: r for r in ledger.load_rows(path)}
        # positive control: both rows survive with their content and their own outcome
        assert set(rows) == {"a", "b"}
        assert rows["a"]["question"] == "question a"
        assert rows["b"]["question"] == "question b"
        assert rows["a"]["result"] == "rejected", f"trial {t}: a's outcome was lost"
        assert rows["b"]["result"] == "rejected", f"trial {t}: b's outcome was lost"
        assert rows["a"]["note"] == "note-a"
        assert rows["b"]["note"] == "note-b"


def test_record_outcome_still_updates_one_row(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row("a"), path=path)
    ledger.append_row(_row("b"), path=path)
    updated = ledger.record_outcome("b", result="rejected", note="single", path=path)
    assert updated["id"] == "b" and updated["note"] == "single"
    rows = ledger.load_rows(path)
    assert [r["result"] for r in rows] == ["unresolved", "rejected"]
    assert rows[0]["question"] == "question a"


def test_append_during_record_outcome_is_not_lost(tmp_path):
    trials = 20
    for t in range(trials):
        path = tmp_path / f"ledger-{t}.jsonl"
        ledger.append_row(_row("a"), path=path)
        barrier = threading.Barrier(2)
        errors = []

        def updater():
            try:
                barrier.wait(timeout=10)
                ledger.record_outcome("a", result="rejected", note="note-a", path=path)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def appender():
            try:
                barrier.wait(timeout=10)
                ledger.append_row(_row("b"), path=path)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=updater)
        t2 = threading.Thread(target=appender)
        t1.start()
        t2.start()
        t1.join(timeout=30)
        t2.join(timeout=30)
        assert not errors, errors

        rows = {r["id"]: r for r in ledger.load_rows(path)}
        assert set(rows) == {"a", "b"}, f"trial {t}: appended row was lost"
        assert rows["a"]["result"] == "rejected"
        assert rows["a"]["note"] == "note-a"
        assert rows["b"]["question"] == "question b"
