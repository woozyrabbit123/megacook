"""freewatch state.json must fail closed, never crash or be trusted blindly.

The state file is the baseline the daily catalogue diff is computed
against: a duplicate ``seen`` key silently resetting it suppresses (or
fabricates) "appeared" proposals, a planted symlink/FIFO at the state
path is followed/blocked on, and non-UTF-8 or deeply nested JSON
escapes as a raw UnicodeDecodeError/RecursionError instead of the
documented WatchError the CLI turns into a clean exit 1.  Anything this
code could not have written is corrupt state and must fail loud with
WatchError, leaving the file untouched; a missing file is still the
first run and a well-formed file still loads.
"""
import json
import os
import threading

import pytest

from megacook import freewatch

SCHEMA = "megacook.freewatch/1"


def write_state(tmp_path, data):
    path = tmp_path / "state.json"
    if isinstance(data, bytes):
        path.write_bytes(data)
    elif isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_text(json.dumps(data), encoding="utf-8")
    return path


def good_state(**overrides):
    state = {"schema": SCHEMA, "run": "2027-01-01T00:00:00Z",
             "seen": {"openrouter": ["a/b:free"], "zen": ["zen-model"]}}
    state.update(overrides)
    return state


# ------------------------------------------------------------ still works

def test_missing_state_is_first_run(tmp_path):
    assert freewatch.load_state(tmp_path / "state.json") == {
        "schema": SCHEMA, "seen": {}}


def test_well_formed_state_loads(tmp_path):
    path = write_state(tmp_path, good_state())
    assert freewatch.load_state(path) == good_state()


def test_state_without_run_stamp_loads(tmp_path):
    state = good_state()
    del state["run"]
    assert freewatch.load_state(write_state(tmp_path, state)) == state


# ------------------------------------------------- crashes become WatchError

@pytest.mark.parametrize("data", [
    b"\xff\xfe{}",                                   # non-UTF-8
    b'{"schema": "megacook.freewatch/1", "seen": {}} trailing',
    '{"schema": "megacook.freewatch/1", "run": '
    + "[" * 20000 + "]" * 20000 + ', "seen": {}}',   # deep nesting
    '{"schema": "megacook.freewatch/1", "run": NaN, "seen": {}}',
    '{"schema": "megacook.freewatch/1", "run": Infinity, "seen": {}}',
])
def test_unparseable_state_raises_watch_error(tmp_path, data):
    with pytest.raises(freewatch.WatchError):
        freewatch.load_state(write_state(tmp_path, data))


@pytest.mark.parametrize("data", [
    # A second "seen" must not silently reset the baseline.
    '{"schema": "megacook.freewatch/1",'
    ' "seen": {"openrouter": ["a/b:free"]}, "seen": {}}',
    # Nor may a second source list replace the first.
    '{"schema": "megacook.freewatch/1", "seen":'
    ' {"openrouter": ["a/b:free"], "openrouter": []}}',
    # Nor a second schema.
    '{"schema": "evil/9", "schema": "megacook.freewatch/1", "seen": {}}',
])
def test_duplicate_keys_rejected(tmp_path, data):
    with pytest.raises(freewatch.WatchError):
        freewatch.load_state(write_state(tmp_path, data))


# ------------------------------------------------------- schema validation

@pytest.mark.parametrize("state", [
    good_state(schema="evil/9"),
    good_state(schema=None),
    {k: v for k, v in good_state().items() if k != "schema"},
    good_state(extra={"anything": True}),            # unknown top-level key
    good_state(run=123),                             # run stamp not a string
    good_state(seen={"evil-source": ["x"]}),         # unknown source
    good_state(seen={"openrouter": "a/b:free"}),     # ids not a list
    good_state(seen={"openrouter": [123]}),          # id not a string
    good_state(seen={"openrouter": [["nested"]]}),   # unhashable id entry
    good_state(seen={"openrouter": [""]}),           # empty id
    good_state(seen={"openrouter": ["a b:free"]}),   # whitespace id
    good_state(seen={"openrouter": ["a\nFORGED"]}),  # control-char id
    good_state(seen={"openrouter": ["a\ud800b"]}),   # lone surrogate id
    good_state(seen={"openrouter": ["x" * 1025]}),   # overlong id
    good_state(seen={"openrouter": ["a/b:free", "a/b:free"]}),  # duplicates
    ["not", "an", "object"],
    "just a string",
])
def test_state_this_code_could_not_have_written_rejected(tmp_path, state):
    with pytest.raises(freewatch.WatchError):
        freewatch.load_state(write_state(tmp_path, state))


def test_absurd_id_count_rejected(tmp_path):
    state = good_state(seen={"openrouter": [f"m{i}" for i in range(100_001)]})
    with pytest.raises(freewatch.WatchError):
        freewatch.load_state(write_state(tmp_path, state))


def test_oversized_state_rejected(tmp_path):
    # Padding inside an otherwise well-formed document: over the 8 MiB cap.
    state = good_state(run="2027-01-01T00:00:00Z" + "x" * (9 * 1024 * 1024))
    with pytest.raises(freewatch.WatchError):
        freewatch.load_state(write_state(tmp_path, state))


# ------------------------------------------------------------ planted files

def test_symlinked_state_refused(tmp_path):
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps(good_state()), encoding="utf-8")
    path = tmp_path / "state.json"
    path.symlink_to(target)
    with pytest.raises(freewatch.WatchError):
        freewatch.load_state(path)


def test_hardlinked_state_refused(tmp_path):
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps(good_state()), encoding="utf-8")
    path = tmp_path / "state.json"
    os.link(target, path)
    with pytest.raises(freewatch.WatchError):
        freewatch.load_state(path)


def test_fifo_state_refused_without_blocking(tmp_path):
    path = tmp_path / "state.json"
    os.mkfifo(path)
    outcome = []

    def load():
        try:
            outcome.append(("loaded", freewatch.load_state(path)))
        except Exception as exc:  # noqa: BLE001 - asserted below
            outcome.append(("raised", exc))

    thread = threading.Thread(target=load, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "load_state blocked on a planted FIFO"
    assert outcome and outcome[0][0] == "raised"
    assert isinstance(outcome[0][1], freewatch.WatchError)


def test_directory_state_refused(tmp_path):
    path = tmp_path / "state.json"
    path.mkdir()
    with pytest.raises(freewatch.WatchError):
        freewatch.load_state(path)


# ------------------------------------------------------------- integration

def test_run_fails_loud_and_leaves_corrupt_state_untouched(tmp_path):
    path = write_state(tmp_path, b"\xff\xfe not json")
    before = path.read_bytes()
    with pytest.raises(freewatch.WatchError):
        freewatch.run(tmp_path, fetch=lambda *a: {}, env={})
    assert path.read_bytes() == before
    assert not (tmp_path / "last-report.json").exists()
