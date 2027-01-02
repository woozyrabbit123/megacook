"""Consult hook state + nightly queue fail closed (#368).

HookState is the dedupe guard against re-consulting the same PR head / claim
/ stuck episode / nightly question, so damaged or planted state must raise
UsageError, never silently reset seen-marks or crash raw.
"""
import json
import os
import threading

import pytest

from megacook.consult import hooks
from megacook.consult.errors import UsageError


def _raises_usage_error(fn):
    """UsageError without hanging forever on a FIFO (unfixed code blocks)."""
    outcome = {}

    def run():
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - asserted below
            outcome["exc"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive(), "load hung instead of failing closed"
    assert isinstance(outcome.get("exc"), UsageError), outcome


def _home(tmp_path, content, name="home"):
    home = tmp_path / name
    home.mkdir()
    if isinstance(content, bytes):
        (home / "hooks-state.json").write_bytes(content)
    elif content is not None:
        (home / "hooks-state.json").write_text(content, encoding="utf-8")
    return home


# --------------------------------------------------------------- state load

@pytest.mark.parametrize("content", [
    '{"pr_seen":{"k":"t"},"pr_seen":{}}',          # duplicate key resets seen
    '{"pr_seen":{"k":"t","k":"u"}}',               # duplicate nested key
    '{"nightly_last":NaN}',
    '{"nightly_last":Infinity}',
    '{"pr_seen":[]}',
    '{"pr_seen":"k"}',
    '{"done_seen":{"k":123}}',
    '{"reset_seen":{}}'.replace("{}", '{"": "t"}'),
    '{"refused":"x"}',
    '{"refused":{"k":"not-a-row"}}',
    '{"refused":{"k":{"ts":1,"reason":"r"}}}',
    '{"refused":{"k":{"ts":"t","reason":"r","body_sha":2}}}',
    '{"nightly_last":123}',
    '{"nightly_seen":{"k":null}}',
])
def test_state_load_rejects_corrupt_or_schema_invalid(tmp_path, content):
    with pytest.raises(UsageError):
        hooks.HookState(_home(tmp_path, content)).load()


def test_state_load_deep_json_is_usage_error_not_recursion(tmp_path):
    deep = '{"pr_seen":' + "[" * 20000 + "]" * 20000 + "}"
    with pytest.raises(UsageError, match="cannot parse"):
        hooks.HookState(_home(tmp_path, deep)).load()


def test_state_load_non_utf8_and_oversized(tmp_path):
    with pytest.raises(UsageError, match="cannot parse"):
        hooks.HookState(_home(tmp_path, b"\xff\xfe{}", "bad-utf8")).load()
    big = '{"pr_seen":{"k":"' + "x" * (8 * 1024 * 1024 + 1) + '"}}'
    with pytest.raises(UsageError, match="cap"):
        hooks.HookState(_home(tmp_path, big, "big")).load()


def test_state_load_refuses_symlink_hardlink_fifo_and_dangling(tmp_path):
    target = tmp_path / "target.json"
    target.write_text('{"pr_seen":{"k":"t"}}', encoding="utf-8")

    link_home = tmp_path / "link"
    link_home.mkdir()
    os.symlink(target, link_home / "hooks-state.json")
    with pytest.raises(UsageError):
        hooks.HookState(link_home).load()

    dangling = tmp_path / "dangling"
    dangling.mkdir()
    os.symlink(tmp_path / "nope.json", dangling / "hooks-state.json")
    with pytest.raises(UsageError):
        hooks.HookState(dangling).load()

    hard = tmp_path / "hard"
    hard.mkdir()
    os.link(target, hard / "hooks-state.json")
    with pytest.raises(UsageError):
        hooks.HookState(hard).load()

    fifo = tmp_path / "fifo"
    fifo.mkdir()
    os.mkfifo(fifo / "hooks-state.json")
    _raises_usage_error(lambda: hooks.HookState(fifo).load())


def test_state_load_missing_and_well_formed_unchanged(tmp_path):
    assert hooks.HookState(tmp_path / "missing").load()["pr_seen"] == {}
    home = _home(tmp_path, json.dumps({
        "pr_seen": {"o/r#1@abc": "2027-01-01T00:00:00Z"},
        "refused": {"k": {"ts": "t", "reason": "r", "body_sha": "s"}},
        "nightly_last": "2027-01-01T03:00:00Z",
        "future_key": {"kept": True},
    }))
    data = hooks.HookState(home).load()
    assert data["pr_seen"] == {"o/r#1@abc": "2027-01-01T00:00:00Z"}
    assert data["refused"]["k"]["body_sha"] == "s"
    assert data["future_key"] == {"kept": True}
    assert data["done_seen"] == {}


def test_mark_onto_corrupt_state_refuses_and_leaves_file_untouched(tmp_path):
    home = _home(tmp_path, '{"pr_seen":[]}')
    before = (home / "hooks-state.json").read_bytes()
    with pytest.raises(UsageError):
        hooks.HookState(home).mark_pr_seen("k", "t")
    assert (home / "hooks-state.json").read_bytes() == before


def test_invalid_mark_is_refused_before_writing(tmp_path):
    home = tmp_path / "state"
    state = hooks.HookState(home)
    state.mark_pr_seen("good", "t")
    before = (home / "hooks-state.json").read_bytes()
    with pytest.raises(UsageError):
        state.mark_pr_seen(123, "t")  # type: ignore[arg-type]
    with pytest.raises(UsageError):
        state.mark_claim_seen("k", None)  # type: ignore[arg-type]
    assert (home / "hooks-state.json").read_bytes() == before
    assert state.load()["pr_seen"] == {"good": "t"}


def test_concurrent_writers_do_not_lose_marks(tmp_path, monkeypatch):
    home = tmp_path / "state"
    home.mkdir()
    real_mkstemp = hooks.tempfile.mkstemp
    barrier = threading.Barrier(2)

    def syncing_mkstemp(*args, **kwargs):
        # On unfixed code both writers load the empty state, then meet here
        # and one replace clobbers the other's mark. With the lock the
        # second writer cannot reach here until the first has finished, so
        # the barrier times out for the first and breaks for the second.
        try:
            barrier.wait(timeout=3)
        except threading.BrokenBarrierError:
            pass
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(hooks.tempfile, "mkstemp", syncing_mkstemp)
    errors = []

    def mark(key):
        try:
            hooks.HookState(home).mark_pr_seen(key, "t")
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=mark, args=(k,)) for k in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors
    assert hooks.HookState(home).load()["pr_seen"] == {"a": "t", "b": "t"}
    assert sorted(p.name for p in home.iterdir()) == ["hooks-state.json"]


# --------------------------------------------------------------- nightly queue

def _queue(tmp_path, content, name="queue.jsonl"):
    path = tmp_path / name
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


@pytest.mark.parametrize("content", [
    '{"question":"a","question":"b"}\n',                    # duplicate key
    '{"question":NaN}\n',
    '{"question":{"x":1}}\n',                               # non-string question
    '{"question":"  "}\n',                                  # blank question
    '{"question":"q","context_files":"/etc/passwd"}\n',     # string, not list
    '{"question":"q","context_files":[123]}\n',
    '{"question":"q","context_files":[""]}\n',
    '{"question":"q","context":{"x":1}}\n',
    '{"question":"q","item":["x"]}\n',
])
def test_queue_rejects_invalid_rows(tmp_path, content):
    with pytest.raises(UsageError):
        hooks._read_queue(_queue(tmp_path, content))


def test_queue_deep_json_non_utf8_and_oversized(tmp_path):
    deep = '{"question":' + "[" * 20000 + "]" * 20000 + "}\n"
    with pytest.raises(UsageError, match="invalid JSON"):
        hooks._read_queue(_queue(tmp_path, deep, "deep.jsonl"))
    with pytest.raises(UsageError, match="UTF-8"):
        hooks._read_queue(_queue(tmp_path, b'{"question":"\xff"}\n', "bad.jsonl"))
    big = '{"question":"' + "x" * (4 * 1024 * 1024 + 1) + '"}\n'
    with pytest.raises(UsageError, match="cap"):
        hooks._read_queue(_queue(tmp_path, big, "big.jsonl"))


def test_queue_refuses_symlink_and_dangling(tmp_path):
    target = _queue(tmp_path, '{"question":"q"}\n', "target.jsonl")
    link = tmp_path / "link.jsonl"
    os.symlink(target, link)
    with pytest.raises(UsageError):
        hooks._read_queue(link)
    dangling = tmp_path / "dangling.jsonl"
    os.symlink(tmp_path / "nope.jsonl", dangling)
    with pytest.raises(UsageError):
        hooks._read_queue(dangling)
    fifo = tmp_path / "fifo.jsonl"
    os.mkfifo(fifo)
    _raises_usage_error(lambda: hooks._read_queue(fifo))


def test_queue_entry_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(hooks, "MAX_QUEUE_ENTRIES", 2)
    path = _queue(tmp_path, '{"question":"a"}\n{"question":"b"}\n{"question":"c"}\n')
    with pytest.raises(UsageError, match="entries"):
        hooks._read_queue(path)


def test_queue_well_formed_unchanged(tmp_path):
    path = _queue(tmp_path, "# note\n\n" + json.dumps({
        "question": "q1", "item": "nightly", "context": "ctx",
        "context_files": ["a.md", "b.md"], "extra": 1}) + "\n")
    assert hooks._read_queue(path) == [{
        "question": "q1", "item": "nightly", "context": "ctx",
        "context_files": ["a.md", "b.md"], "extra": 1}]
    assert hooks._read_queue(tmp_path / "missing.jsonl") == []
