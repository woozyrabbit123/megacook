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


# ------------------------------------------------- corrupt keys entries (#451)
# A malformed per-bot entry must not read as "no key registered": that
# re-opens unsigned writes for a bot whose key was registered.

_PUB = zc.ed_public(bytes.fromhex("11" * 32))
_FP = zc._fingerprint(_PUB)
_OTHER_PUB = zc.ed_public(bytes.fromhex("22" * 32))
_OTHER_FP = zc._fingerprint(_OTHER_PUB)


def _board_with_keys(coord, keys):
    (coord / "board.json").write_text(json.dumps(
        {"schema": 1, "bots": {}, "keys": keys}))


@pytest.mark.parametrize("keys", [
    {"atlas": "corrupt"},                                   # string entry
    {"atlas": ["corrupt"]},                                 # list entry
    {"atlas": {"fingerprint": 123}},                        # bad fingerprint type
    {"atlas": {"fingerprint": "abcd"}},                     # not a fingerprint
    {"atlas": {"fingerprint": _FP.upper()}},                # fingerprints are lower hex
    {"atlas": {"retired": []}},                             # no fingerprint at all
    {"atlas": {"fingerprint": _FP, "pub": "!!!not-base64"}},
    {"atlas": {"fingerprint": _FP, "pub": 123}},
    {"atlas": {"fingerprint": _FP, "pub": zc._pub_b64(_OTHER_PUB)}},  # pub/fp mismatch
    {"atlas": {"fingerprint": _FP, "pub": zc._pub_b64(b"\x01" * 16)}},  # short pub
    {"atlas": {"fingerprint": _FP, "since": 123}},
    {"atlas": {"fingerprint": _FP, "retired": "x"}},
    {"atlas": {"fingerprint": _FP, "retired": [42]}},
    {"atlas": {"fingerprint": _FP, "retired": [{"fingerprint": 123}]}},
    {"atlas": {"fingerprint": _FP, "retired": [{"fingerprint": "abcd"}]}},
    {"atlas": {"fingerprint": _FP,
               "retired": [{"fingerprint": _OTHER_FP,
                            "pub": zc._pub_b64(_PUB)}]}},   # retired pub/fp mismatch
    {"atlas": {"fingerprint": _FP, "retired": [{"pub": zc._pub_b64(_PUB)}]}},
    {"mallory": {"fingerprint": _FP, "pub": zc._pub_b64(_PUB)}},  # unknown bot
])
def test_corrupt_key_entry_fails_closed_not_unsigned(coord, keys):
    _board_with_keys(coord, keys)
    with pytest.raises(zc.Usage):
        zc._board(str(coord))
    assert zc.main(["--dir", str(coord), "verify"]) != 0
    # the unsigned-write hole itself: an unsigned event must be refused
    assert zc.main(["--dir", str(coord), "--bot", "atlas",
                    "event", "unsigned write"]) != 0
    assert not (coord / "timeline.jsonl").exists()


def test_valid_and_legacy_key_entries_still_load(coord):
    _board_with_keys(coord, {"atlas": {
        "fingerprint": _FP, "pub": zc._pub_b64(_PUB),
        "since": "2027-01-01T00:00:00Z",
        "retired": [_OTHER_FP,
                    {"fingerprint": _OTHER_FP, "pub": None, "at": "2027-01-01T00:00:00Z"}],
        "registration": {"challenge": "", "sig": "x", "at": "2027-01-01T00:00:00Z"}}})
    assert zc._current_pub(str(coord), "atlas") == (_FP, _PUB)
    # legacy fingerprint-only entry (pub resolved from the keys/ file)
    _board_with_keys(coord, {"atlas": {"fingerprint": _FP, "retired": []}})
    assert zc._board(str(coord))["keys"]["atlas"]["fingerprint"] == _FP


def test_unresolvable_registered_key_refuses_unsigned_write(coord):
    # Well-formed fingerprint but no pub anywhere: the bot HAS a registered
    # key, so bootstrap unsigned writes must not come back.
    _board_with_keys(coord, {"atlas": {"fingerprint": _FP, "retired": []}})
    assert zc._current_pub(str(coord), "atlas") is None
    assert zc.main(["--dir", str(coord), "--bot", "atlas",
                    "event", "unsigned write"]) != 0
    assert not (coord / "timeline.jsonl").exists()
    # and keygen must not silently replace the registered key either
    assert zc.main(["--dir", str(coord), "keygen", "atlas"]) != 0
    assert zc._board(str(coord))["keys"]["atlas"]["fingerprint"] == _FP


# ---------------------------------------------------------------- hardlinks

def test_hardlinked_ledger_read_append_and_lock_refused(coord, tmp_path):
    outside = tmp_path / "outside.jsonl"
    outside.write_text(json.dumps({"bot": "atlas", "item": "outside"}) + "\n")
    os.chmod(outside, 0o644)
    os.link(outside, coord / "claims.jsonl")
    with pytest.raises(zc.Usage):
        zc._read_jsonl(str(coord / "claims.jsonl"))
    with pytest.raises(zc.Usage):
        zc._append_jsonl(str(coord / "claims.jsonl"),
                         {"bot": "bigz", "item": "planted"})
    # neither content nor mode of the target inode was touched
    assert "planted" not in outside.read_text()
    assert (outside.stat().st_mode & 0o777) == 0o644

    lock_outside = tmp_path / "outside.lock"
    lock_outside.write_text("")
    os.chmod(lock_outside, 0o644)
    os.link(lock_outside, coord / ".claims.lock")
    with pytest.raises(zc.Usage):
        with zc._lock(str(coord)):
            pass
    assert (lock_outside.stat().st_mode & 0o777) == 0o644


def test_hardlinked_board_refused(coord, tmp_path):
    outside = tmp_path / "outside-board.json"
    outside.write_text(json.dumps({"schema": 1, "bots": {}, "keys": {}}))
    os.link(outside, coord / "board.json")
    with pytest.raises(zc.Usage):
        zc._board(str(coord))


# ------------------------------------------------------- 1e999 / non-finite

@pytest.mark.parametrize("payload", [
    '{"schema": 1, "bots": {}, "x": 1e999}',
    '{"schema": 1, "bots": {}, "x": -1e999}',
    '{"schema": 1, "bots": {"atlas": {"doing": [1e999]}}}',
])
def test_board_overflow_float_fails_closed(coord, payload):
    (coord / "board.json").write_text(payload)
    with pytest.raises(zc.Usage):
        zc._board(str(coord))
    assert zc.main(["--dir", str(coord), "verify"]) != 0


@pytest.mark.parametrize("line", [
    '{"bot": "atlas", "ts": 1e999}',
    '{"bot": "atlas", "x": {"y": -1e999}}',
])
def test_ledger_overflow_float_fails_closed(coord, line):
    (coord / "claims.jsonl").write_text(line + "\n")
    with pytest.raises(zc.Usage):
        zc._read_jsonl(str(coord / "claims.jsonl"))


def test_finite_large_float_still_loads(coord):
    (coord / "board.json").write_text('{"schema": 1, "bots": {}, "x": 1e308}')
    assert zc._board(str(coord))["x"] == 1e308


# ------------------------------------------------- write side must not poison

@pytest.mark.parametrize("obj", [
    {"bot": "atlas", "x": float("inf")},
    {"bot": "atlas", "x": float("-inf")},
    {"bot": "atlas", "x": float("nan")},
    {"bot": "atlas", "x": [1, {"y": float("inf")}]},
])
def test_append_non_finite_refused_before_touching_disk(coord, obj):
    path = coord / "claims.jsonl"
    with pytest.raises(zc.Usage):
        zc._append_jsonl(str(path), obj)
    assert not path.exists()
    path.write_text(json.dumps({"bot": "atlas", "item": "ok"}) + "\n")
    before = path.read_bytes()
    with pytest.raises(zc.Usage):
        zc._append_jsonl(str(path), obj)
    assert path.read_bytes() == before


def test_append_oversized_line_and_total_refused(coord, monkeypatch):
    path = coord / "claims.jsonl"
    monkeypatch.setattr(zc, "MAX_JSONL_LINE_BYTES", 64)
    with pytest.raises(zc.Usage):
        zc._append_jsonl(str(path), {"bot": "atlas", "note": "x" * 100})
    assert not path.exists()
    monkeypatch.setattr(zc, "MAX_JSONL_LINE_BYTES", 64 * 1024)
    monkeypatch.setattr(zc, "MAX_JSONL_BYTES", 80)
    zc._append_jsonl(str(path), {"bot": "atlas", "item": "ok"})
    before = path.read_bytes()
    with pytest.raises(zc.Usage):
        zc._append_jsonl(str(path), {"bot": "atlas", "note": "y" * 60})
    assert path.read_bytes() == before
    # what was written is still readable by the strict reader
    assert zc._read_jsonl(str(path)) == [{"bot": "atlas", "item": "ok"}]


@pytest.mark.parametrize("obj", [
    {"schema": 1, "bots": {}, "x": float("inf")},
    {"schema": 1, "bots": {}, "x": float("nan")},
])
def test_write_json_non_finite_refused_before_touching_disk(coord, obj):
    path = coord / "board.json"
    path.write_text(json.dumps({"schema": 1, "bots": {}}))
    before = path.read_bytes()
    with pytest.raises(zc.Usage):
        zc._write_json(str(path), obj)
    assert path.read_bytes() == before
    assert [p.name for p in coord.iterdir()] == ["board.json"]


def test_write_json_oversized_refused_and_round_trip(coord, monkeypatch):
    path = coord / "board.json"
    monkeypatch.setattr(zc, "MAX_STATE_BYTES", 64)
    with pytest.raises(zc.Usage):
        zc._write_json(str(path), {"schema": 1, "bots": {"atlas": {"doing": "x" * 100}}})
    assert not path.exists()
    monkeypatch.setattr(zc, "MAX_STATE_BYTES", 8 * 1024 * 1024)
    zc._write_json(str(path), {"schema": 1, "bots": {}})
    assert zc._board(str(coord)) == {"schema": 1, "bots": {}}


def test_canonical_refuses_non_finite():
    with pytest.raises(ValueError):
        zc.canonical({"bot": "atlas", "x": float("inf")})


def test_write_json_hardlinked_target_refused_untouched(coord, tmp_path):
    outside = tmp_path / "outside-board.json"
    outside.write_text(json.dumps({"schema": 1, "bots": {}, "keys": {}}))
    os.link(outside, coord / "board.json")
    with pytest.raises(zc.Usage):
        zc._write_json(str(coord / "board.json"), {"schema": 1, "bots": {}})
    assert json.loads(outside.read_text())["keys"] == {}


def test_append_signed_overflow_float_refused(coord):
    assert zc.main(["--dir", str(coord), "append-signed",
                    '{"bot": "atlas", "kind": "event", "text": "x", "x": 1e999}']) == 12
    assert not (coord / "timeline.jsonl").exists()
