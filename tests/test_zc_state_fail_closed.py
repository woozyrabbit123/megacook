"""zc shared state must fail closed, never silently reset or skip entries.

board.json carries the registered signing keys: treating a corrupt board as
a fresh empty one drops every registered key, so unsigned entries become
acceptable again. Likewise a corrupt claims/timeline line that is silently
skipped hides a ledger entry from `zc verify`, and a planted symlink must
not redirect reads/appends outside the coordination directory.
"""
import json
import os

import pytest

from megacook import zc


@pytest.fixture
def coord(tmp_path, monkeypatch):
    d = tmp_path / "coord"
    d.mkdir()
    monkeypatch.setenv("ZC_KEY_DIR", str(tmp_path / "zckeys"))
    monkeypatch.delenv("ZC_BOT", raising=False)
    monkeypatch.delenv("ZC_WHO", raising=False)
    return d


# ---------------------------------------------------------------- board.json

@pytest.mark.parametrize("payload", [
    "{not json",                                            # corrupt
    "",                                                     # truncated/empty
    '{"schema": 1, "bots": {}, "keys": {"atlas": {"fingerprint": "x"}},'
    ' "keys": {}}',                                         # duplicate keys: last wins today
    '{"schema": 1, "bots": [], "keys": {}}',                # bots wrong shape
    '{"schema": 99, "bots": {}}',                           # unknown schema
    '["not", "a", "board"]',                                # not an object
    '{"schema": 1, "bots": {}, "keys": []}',                # keys wrong shape
    '{"schema": 1, "bots": {}, "x": NaN}',                  # non-finite constant
    "[" * 5000 + "]" * 5000,                                # deep nesting
    b'{"schema": 1, "bots": {}, "x": "\xff"}',              # non-UTF-8
])
def test_corrupt_board_fails_closed_not_reset(coord, payload):
    board = coord / "board.json"
    if isinstance(payload, bytes):
        board.write_bytes(payload)
    else:
        board.write_text(payload, encoding="utf-8")
    with pytest.raises(zc.Usage):
        zc._board(str(coord))
    # and through the CLI: verify must not report a clean empty ledger
    assert zc.main(["--dir", str(coord), "verify"]) != 0


def test_missing_board_is_fresh_and_valid_board_loads(coord):
    assert zc._board(str(coord)) == {"schema": 1, "bots": {}}
    (coord / "board.json").write_text(json.dumps(
        {"schema": 1, "bots": {"atlas": {"last_seen": None}}, "keys": {}}))
    assert zc._board(str(coord))["bots"]["atlas"] == {"last_seen": None}


def test_board_symlink_refused(coord, tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"schema": 1, "bots": {}, "keys": {}}))
    os.symlink(outside, coord / "board.json")
    with pytest.raises(zc.Usage):
        zc._board(str(coord))


def test_board_size_capped(coord, monkeypatch):
    monkeypatch.setattr(zc, "MAX_STATE_BYTES", 64)
    (coord / "board.json").write_text(json.dumps(
        {"schema": 1, "bots": {"atlas": {"doing": "x" * 200}}}))
    with pytest.raises(zc.Usage):
        zc._board(str(coord))


# ---------------------------------------------------------------- active.json

@pytest.mark.parametrize("payload", [
    "{not json",
    '{"holder": "atlas", "holder": "bigz", "expires": "2999-01-01T00:00:00Z"}',
    "[" * 5000 + "]" * 5000,
])
def test_corrupt_active_token_fails_closed(coord, payload):
    (coord / "active.json").write_text(payload, encoding="utf-8")
    with pytest.raises(zc.Usage):
        zc._read_json(str(coord / "active.json"), {})
    # taking the token must not silently overwrite a corrupt holder record
    assert zc.main(["--dir", str(coord), "active", "bigz"]) != 0


# ---------------------------------------------------------------- jsonl ledgers

@pytest.mark.parametrize("line", [
    "{bad json",
    '{"bot": "atlas", "bot": "bigz", "item": "x", "status": "claimed"}',
    '["not", "an", "entry"]',
    '"just a string"',
    '{"bot": "atlas", "ts": NaN}',
    "[" * 5000 + "]" * 5000,
])
def test_corrupt_ledger_line_fails_closed_not_skipped(coord, line):
    (coord / "claims.jsonl").write_text(
        json.dumps({"bot": "atlas", "item": "ok", "status": "claimed"}) + "\n"
        + line + "\n", encoding="utf-8")
    with pytest.raises(zc.Usage):
        zc._read_jsonl(str(coord / "claims.jsonl"))
    assert zc.main(["--dir", str(coord), "verify"]) != 0


def test_ledger_non_utf8_and_oversized_line_fail_closed(coord, monkeypatch):
    (coord / "claims.jsonl").write_bytes(b'{"bot": "atlas", "note": "\xff"}\n')
    with pytest.raises(zc.Usage):
        zc._read_jsonl(str(coord / "claims.jsonl"))
    monkeypatch.setattr(zc, "MAX_JSONL_LINE_BYTES", 32)
    (coord / "claims.jsonl").write_text(
        json.dumps({"bot": "atlas", "note": "x" * 100}) + "\n")
    with pytest.raises(zc.Usage):
        zc._read_jsonl(str(coord / "claims.jsonl"))


def test_ledger_total_size_capped(coord, monkeypatch):
    monkeypatch.setattr(zc, "MAX_JSONL_BYTES", 64)
    (coord / "claims.jsonl").write_text(
        "".join(json.dumps({"bot": "atlas", "item": f"i{n}"}) + "\n"
                for n in range(10)))
    with pytest.raises(zc.Usage):
        zc._read_jsonl(str(coord / "claims.jsonl"))


def test_missing_and_valid_ledger_loads(coord):
    assert zc._read_jsonl(str(coord / "claims.jsonl")) == []
    (coord / "claims.jsonl").write_text(
        "\n" + json.dumps({"bot": "atlas", "item": "x"}) + "\n\n")
    assert zc._read_jsonl(str(coord / "claims.jsonl")) == [
        {"bot": "atlas", "item": "x"}]


def test_ledger_symlink_read_and_append_refused(coord, tmp_path):
    outside = tmp_path / "outside.jsonl"
    outside.write_text(json.dumps({"bot": "atlas", "item": "outside"}) + "\n")
    os.symlink(outside, coord / "claims.jsonl")
    with pytest.raises(zc.Usage):
        zc._read_jsonl(str(coord / "claims.jsonl"))
    with pytest.raises((zc.Usage, OSError)):
        zc._append_jsonl(str(coord / "claims.jsonl"),
                         {"bot": "bigz", "item": "planted"})
    # the append must not have escaped the coordination directory
    assert "planted" not in outside.read_text()


def test_lock_symlink_refused(coord, tmp_path):
    outside = tmp_path / "outside.lock"
    outside.write_text("")
    os.symlink(outside, coord / ".claims.lock")
    with pytest.raises((zc.Usage, OSError)):
        with zc._lock(str(coord)):
            pass


def test_snapshot_of_corrupt_state_is_none_not_crash(coord):
    (coord / "board.json").write_text("{not json")
    assert zc.snapshot(str(coord)) is None
