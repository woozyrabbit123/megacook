"""Coverage-focused behavioural tests for megacook.zc edge paths."""
import base64
import io
import json
import os
import runpy
import sys
import types
from datetime import datetime, timedelta, timezone

import pytest

from megacook import zc

T0 = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)


def isot(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def zcenv(tmp_path, monkeypatch):
    d = tmp_path / "coord"
    clock = {"t": T0}
    monkeypatch.setenv("ZC_DIR", str(d))
    monkeypatch.setenv("ZC_KEY_DIR", str(tmp_path / "zckeys"))
    monkeypatch.delenv("ZC_BOT", raising=False)
    monkeypatch.delenv("ZC_WHO", raising=False)
    monkeypatch.delenv("MEGACOOK_ZC_DIR", raising=False)
    monkeypatch.setattr(zc, "_now", lambda: clock["t"])
    return d, clock


def jl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _seed(bot):
    raw = open(os.path.join(os.environ["ZC_KEY_DIR"], bot + ".ed25519")).read().strip()
    return bytes.fromhex(raw)


def _b64(raw):
    return base64.b64encode(raw).decode()


def _sign_entry(seed, fields):
    e = dict(fields)
    e["key"] = zc._fingerprint(zc.ed_public(seed))
    e["sig"] = _b64(zc.ed_sign(seed, zc.canonical(e)))
    return e


def test_ed25519_and_decode_helpers_reject_malformed_inputs(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="32 bytes"):
        zc.ed_sign(b"short", b"")
    assert zc.ed_verify(b"short", b"", b"") is False
    assert zc.ed_verify(None, b"", b"") is False
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub = zc.ed_public(seed)
    assert zc.ed_verify(pub, b"msg", zc.ed_sign(seed, b"msg")) is True
    # S >= L is refused
    bad_s = zc.ed_sign(seed, b"msg")[:32] + zc._L.to_bytes(32, "little")
    assert zc.ed_verify(pub, b"msg", bad_s) is False
    # malformed point encodings
    assert zc._ed_decode(b"x" * 31) is None
    assert zc._ed_decode(b"\xff" * 32) is None
    noncanon = (1 | (1 << 255)).to_bytes(32, "little")
    assert zc._ed_decode(noncanon) is None
    assert zc._valid_pub(b"short") is False
    assert zc._valid_pub("not-bytes") is False
    assert zc._valid_pub(pub) is True

    # signature argument decoding
    with pytest.raises(zc.Usage) as e:
        zc._decode_sig_arg(None)
    assert e.value.code == 2
    with pytest.raises(zc.Usage) as e:
        zc._decode_sig_arg("not base64!!")
    assert e.value.code == 2
    with pytest.raises(zc.Usage) as e:
        zc._decode_sig_arg(_b64(b"short"))
    assert e.value.code == 2
    sig = zc.ed_sign(seed, b"msg")
    assert zc._decode_sig_arg(_b64(sig)) == sig

    # public-key argument from stdin, file, hex and malformed forms
    monkeypatch.setattr("sys.stdin", io.StringIO(_b64(pub) + "\n"))
    assert zc._decode_pub_arg(None) == pub
    pubfile = tmp_path / "pub.txt"
    pubfile.write_text(pub.hex() + "\n")
    assert zc._decode_pub_arg(str(pubfile)) == pub
    assert zc._decode_pub_arg(pub.hex()) == pub
    with pytest.raises(zc.Usage) as e:
        zc._decode_pub_arg("!!!")
    assert e.value.code == 2
    with pytest.raises(zc.Usage) as e:
        zc._decode_pub_arg(_b64(b"short"))
    assert e.value.code == 2

    # pub-file / board-pub helpers tolerate missing or malformed data
    assert zc._read_pub_file(str(tmp_path / "missing.pub")) is None
    badfile = tmp_path / "bad.pub"
    badfile.write_text("!!\n")
    assert zc._read_pub_file(str(badfile)) is None
    shortfile = tmp_path / "short.pub"
    shortfile.write_text(_b64(b"short") + "\n")
    assert zc._read_pub_file(str(shortfile)) is None
    goodfile = tmp_path / "good.pub"
    goodfile.write_text(_b64(pub) + "\n")
    assert zc._read_pub_file(str(goodfile)) == pub
    assert zc._decode_board_pub(None) is None
    assert zc._decode_board_pub("!!!") is None
    assert zc._decode_board_pub(_b64(b"short")) is None
    assert zc._decode_board_pub(_b64(pub)) == pub


def test_json_file_helpers_fail_closed_on_corruption(zcenv):
    # Corrupt state must not reset the registered-key board or skip ledger
    # entries (see tests/test_zc_state_fail_closed.py); missing files are
    # the only fresh/empty case.
    d, _ = zcenv
    d.mkdir(parents=True)
    assert zc._board(d) == {"schema": 1, "bots": {}}
    (d / "board.json").write_text("{not json")
    with pytest.raises(zc.Usage):
        zc._board(d)
    (d / "board.json").write_text(json.dumps({"bots": []}))
    with pytest.raises(zc.Usage):
        zc._board(d)
    (d / "timeline.jsonl").write_text("\n{bad json\n" + json.dumps({"a": 1}) + "\n")
    with pytest.raises(zc.Usage):
        zc._read_jsonl(d / "timeline.jsonl")
    # _parse accepts extended ISO offsets and rejects bad values
    assert zc._parse("2026-12-29T10:00:00+01:00") is not None
    assert zc._parse("garbage") is None
    assert zc._parse(12345) is None
    # small helpers
    assert zc._age(30) == "30s"
    assert zc._age(300) == "5m"
    assert zc._age(5000) == "83m"
    assert zc._age(10000) == "2.8h"
    assert zc._age(200000) == "2.3d"
    assert zc._hhmm(None) == "--:--"
    assert zc._hhmm(isot(T0)) == "10:00"

    class BadStr:
        def __str__(self):
            raise RuntimeError("boom")

    assert zc._safe_text(BadStr()) == ""
    assert zc._one_line("a\r\nb") == "a / b"
    assert zc._trim_handoff("one\n\ntwo\nthree\nfour\nfive\nsix") == "one\ntwo\nthree\nfour\nfive"


def test_legacy_board_and_retired_key_shapes(zcenv, monkeypatch):
    d, _ = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    seed = _seed("atlas")
    pub = zc.ed_public(seed)
    fp = zc._fingerprint(pub)
    # legacy board: fingerprint only, no embedded pub; matching pub file is trusted
    board = json.loads((d / "board.json").read_text())
    del board["keys"]["atlas"]["pub"]
    legacy_fp = zc._fingerprint(zc.ed_public(bytes.fromhex("17" * 32)))
    board["keys"]["atlas"]["retired"] = [
        legacy_fp, {"fingerprint": legacy_fp, "pub": None}]
    (d / "board.json").write_text(json.dumps(board))
    cur = zc._current_pub(d, "atlas")
    assert cur == (fp, pub)
    assert legacy_fp in zc._retired_fps(d, "atlas")
    # malformed keys structure fails closed instead of reading as "no keys
    # registered" (which would re-allow unsigned entries)
    board["keys"]["atlas"]["retired"] = [{"fingerprint": 123}, 42]
    (d / "board.json").write_text(json.dumps(board))
    with pytest.raises(zc.Usage):
        zc._board_key_entry(d, "atlas")
    board["keys"] = []
    (d / "board.json").write_text(json.dumps(board))
    with pytest.raises(zc.Usage):
        zc._board_key_entry(d, "atlas")


def test_seal_and_verify_error_branches(zcenv, monkeypatch):
    d, _ = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    seed = _seed("atlas")
    fp = zc._fingerprint(zc.ed_public(seed))

    # malformed --key-id / --sig format -> usage rc 2
    assert zc.main(["--dir", str(d), "event", "--key-id", "!!", "--sig", "A" * 80,
                    "bad ids"]) == 2
    assert zc.main(["--dir", str(d), "event", "--key-id", fp, "--sig", "short",
                    "bad sig format"]) == 2
    assert zc.main(["--dir", str(d), "event", "--key-id", fp, "--sig", "A" * 80,
                    "bad sig value"]) == 12

    # mismatched local private key -> refused
    priv = os.path.join(os.environ["ZC_KEY_DIR"], "atlas.ed25519")
    saved = open(priv).read()
    open(priv, "w").write(os.urandom(32).hex() + "\n")
    assert zc.main(["--dir", str(d), "event", "wrong local key"]) == 12
    # internal secondary line with mismatched key is allowed unsigned
    out = zc._seal(d, {"ts": isot(T0), "bot": "atlas", "kind": "event", "text": "x"},
                   "atlas", require_signed=False)
    assert "sig" not in out
    open(priv, "w").write(saved)

    # registered bot with no private key -> refused
    os.remove(priv)
    assert zc.main(["--dir", str(d), "event", "no private key"]) == 12

    # _verify_entry malformed entries
    assert zc._verify_entry(d, "not-a-dict") == "BAD-SIG"
    assert zc._verify_entry(d, {"bot": "atlas", "text": "x"}) == "unsigned"
    assert zc._verify_entry(d, {"bot": "nobody", "key": fp, "sig": "AAAA"}) == "BAD-SIG"
    assert zc._verify_entry(d, {"bot": "atlas", "key": fp, "sig": "!!!notb64"}) == "BAD-SIG"
    assert zc._verify_entry(d, {"bot": "atlas", "key": fp, "sig": "A" * 86,
                                "x": object()}) == "BAD-SIG"

    # verify on a non-existent directory still reports zero counts
    empty = d.parent / "nope"
    assert zc.cmd_verify(empty) == 0
    assert zc.cmd_verify_counts_line(empty) is None


def test_keygen_and_register_key_edge_paths(zcenv, monkeypatch):
    d, _ = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    # keygen twice
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 2
    # registered pub but no local private key -> still refused
    os.remove(os.path.join(os.environ["ZC_KEY_DIR"], "atlas.ed25519"))
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 2

    seed_a = os.urandom(32)
    pub_a = zc.ed_public(seed_a)
    fp_a = zc._fingerprint(pub_a)
    # invalid pub argument / missing or wrong proof / different key already registered
    assert zc.main(["--dir", str(d), "register-key", "atlas", "bad-key"]) == 2
    assert zc.main(["--dir", str(d), "register-key", "atlas", pub_a.hex()]) == 2
    assert zc.main(["--dir", str(d), "register-key", "atlas", pub_a.hex(),
                    "--sig", "not-base64!!"]) == 2
    assert zc.main(["--dir", str(d), "register-key", "atlas", pub_a.hex(),
                    "--sig", _b64(zc.ed_sign(seed_a, b"wrong"))]) == 12
    good_sig = _b64(zc.ed_sign(seed_a, zc._registration_message("atlas", fp_a).encode()))
    assert zc.main(["--dir", str(d), "register-key", "atlas", pub_a.hex(),
                    "--sig", good_sig]) == 2

    # register sentinel twice with the same key (second call takes the same-key path)
    seed_s = os.urandom(32)
    pub_s = zc.ed_public(seed_s)
    fp_s = zc._fingerprint(pub_s)
    reg_s = _b64(zc.ed_sign(seed_s, zc._registration_message("sentinel", fp_s).encode()))
    assert zc.main(["--dir", str(d), "register-key", "sentinel", pub_s.hex(),
                    "--sig", reg_s]) == 0
    reg_chal = _b64(zc.ed_sign(seed_s, zc._registration_message(
        "sentinel", fp_s, "abc").encode()))
    assert zc.main(["--dir", str(d), "register-key", "sentinel", pub_s.hex(),
                    "--sig", reg_chal, "--challenge", "abc"]) == 0
    entry = json.loads((d / "board.json").read_text())["keys"]["sentinel"]
    assert entry["fingerprint"] == fp_s and entry["registration"]["challenge"] == "abc"

    # rotation without a current key is refused
    assert zc.main(["--dir", str(d), "rotate-key", "bigz"]) == 2
    # local rotation with a non-matching private key is refused
    open(os.path.join(os.environ["ZC_KEY_DIR"], "atlas.ed25519"), "w").write(
        os.urandom(32).hex() + "\n")
    assert zc.main(["--dir", str(d), "rotate-key", "atlas"]) == 12
    # --new-pub paths: invalid / equal current / missing and bad signatures
    seed_new = os.urandom(32)
    pub_new = zc.ed_public(seed_new)
    fp_new = zc._fingerprint(pub_new)
    assert zc.main(["--dir", str(d), "rotate-key", "sentinel", "--new-pub", "bad"]) == 2
    assert zc.main(["--dir", str(d), "rotate-key", "sentinel", "--new-pub",
                    pub_s.hex()]) == 2
    assert zc.main(["--dir", str(d), "rotate-key", "sentinel", "--new-pub",
                    pub_new.hex()]) == 2
    assert zc.main(["--dir", str(d), "rotate-key", "sentinel", "--new-pub",
                    pub_new.hex(), "--sig", "not-base64!!"]) == 2
    rmsg = zc._rotation_message("sentinel", fp_s, fp_new).encode()
    assert zc.main(["--dir", str(d), "rotate-key", "sentinel", "--new-pub",
                    pub_new.hex(), "--sig", _b64(zc.ed_sign(seed_s, b"wrong"))]) == 12
    assert zc.main(["--dir", str(d), "rotate-key", "sentinel", "--new-pub",
                    pub_new.hex(), "--sig", _b64(zc.ed_sign(seed_s, rmsg))]) == 0
    # a different key (even an old rotated-out one) cannot be registered
    # again; retired keys are refused rc 12 like other retired writes
    old_reg = _b64(zc.ed_sign(seed_s, zc._registration_message(
        "sentinel", fp_s).encode()))
    assert zc.main(["--dir", str(d), "register-key", "sentinel", pub_s.hex(),
                    "--sig", old_reg]) == 12
    back = zc._rotation_message("sentinel", fp_new, fp_s).encode()
    assert zc.main(["--dir", str(d), "rotate-key", "sentinel", "--new-pub",
                    pub_s.hex(), "--sig", _b64(zc.ed_sign(seed_new, back))]) == 12
    # rotating to a key registered to another bot is refused
    seed_b = os.urandom(32)
    pub_b = zc.ed_public(seed_b)
    fp_b = zc._fingerprint(pub_b)
    bsig = _b64(zc.ed_sign(seed_b, zc._registration_message("bigz", fp_b).encode()))
    assert zc.main(["--dir", str(d), "register-key", "bigz", pub_b.hex(),
                    "--sig", bsig]) == 0
    rmsg2 = zc._rotation_message("sentinel", fp_new, fp_b).encode()
    assert zc.main(["--dir", str(d), "rotate-key", "sentinel", "--new-pub",
                    pub_b.hex(), "--sig", _b64(zc.ed_sign(seed_new, rmsg2))]) == 12
    # same key already registered to another bot via register-key -> 12
    s2 = os.urandom(32)
    p2 = zc.ed_public(s2)
    f2 = zc._fingerprint(p2)
    glass_sig = _b64(zc.ed_sign(s2, zc._registration_message("bigz", f2).encode()))
    assert zc.main(["--dir", str(d), "register-key", "bigz", p2.hex(),
                    "--sig", glass_sig]) == 2  # different key already registered
    other_sig = _b64(zc.ed_sign(s2, zc._registration_message("atlas", f2).encode()))
    assert zc.main(["--dir", str(d), "register-key", "atlas", p2.hex(),
                    "--sig", other_sig]) == 2
    # keygen with missing / unknown bot
    monkeypatch.delenv("ZC_BOT", raising=False)
    assert zc.main(["--dir", str(d), "keygen"]) == 2
    with pytest.raises(SystemExit) as e:
        zc.main(["--dir", str(d), "keygen", "bogus"])
    assert e.value.code == 2


def test_sign_and_append_signed_error_branches(zcenv, monkeypatch, capsys):
    d, _ = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    assert zc.main(["--dir", str(d), "keygen", "sentinel"]) == 0
    seed_a = _seed("atlas")
    seed_s = _seed("sentinel")
    capsys.readouterr()

    # sign rejects non-write commands and bad --since
    assert zc.main(["--dir", str(d), "sign", "guard", "x"]) == 2
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas", "active", "atlas",
                    "--since", "nope"]) == 2
    monkeypatch.delenv("ZC_BOT")
    assert zc.main(["--dir", str(d), "sign", "event", "hi"]) == 2  # no --bot/ZC_BOT
    monkeypatch.setenv("ZC_BOT", "atlas")
    capsys.readouterr()

    # handoff, review and active entries can be signed
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas",
                    "handoff", "note one"]) == 0
    h = json.loads(capsys.readouterr().out)
    assert h["kind"] == "handoff" and zc._verify_entry(d, h) == "signed-ok"
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas",
                    "review", "did", "failed", "improve"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["date"] == "2026-12-29" and zc._verify_entry(d, r) == "signed-ok"
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas", "active", "atlas",
                    "--channel", "telegram"]) == 0
    act = json.loads(capsys.readouterr().out)
    assert act["channel"] == "telegram" and zc._verify_entry(d, act) == "signed-ok"
    # done / release sign entries
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas",
                    "done", "item-x", "finished"]) == 0
    capsys.readouterr()

    # no local private key -> refuse
    os.remove(os.path.join(os.environ["ZC_KEY_DIR"], "atlas.ed25519"))
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas", "event", "no key"]) == 2
    capsys.readouterr()
    # restore key seed for append tests
    open(os.path.join(os.environ["ZC_KEY_DIR"], "atlas.ed25519"), "w").write(seed_a.hex() + "\n")

    # append-signed malformed payloads
    assert zc.main(["--dir", str(d), "append-signed", "not json"]) == 12
    assert zc.main(["--dir", str(d), "append-signed", "[1,2]"]) == 12
    assert zc.main(["--dir", str(d), "append-signed", "{\"bot\":\"nobody\"}"]) == 12
    unsigned = {"ts": isot(T0), "bot": "atlas", "kind": "event", "text": "x"}
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(unsigned)]) == 12
    capsys.readouterr()

    good_ev = _sign_entry(seed_a, {"ts": isot(T0), "bot": "atlas", "kind": "event",
                                   "text": "ok"})
    assert zc.main(["--dir", str(d), "--bot", "sentinel", "append-signed",
                    json.dumps(good_ev)]) == 12
    # malformed claim / timeline / review / active / unknown shapes
    bad_claim = _sign_entry(seed_a, {"ts": isot(T0), "bot": "atlas", "item": "i",
                                     "status": "claimed", "note": "n", "extra": 1})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(bad_claim)]) == 12
    bad_tl = _sign_entry(seed_a, {"ts": isot(T0), "bot": "atlas", "kind": "event",
                                  "text": 123})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(bad_tl)]) == 12
    bad_rev = _sign_entry(seed_a, {"ts": isot(T0), "bot": "atlas", "date": "2026-12-29",
                                   "did": "a", "failed": "b", "improvement": "c",
                                   "extra": 1})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(bad_rev)]) == 12
    bad_act = _sign_entry(seed_a, {"holder": "atlas", "since": isot(T0),
                                   "expires": isot(T0 + timedelta(minutes=5)),
                                   "channel": "shell", "extra": 1})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(bad_act)]) == 12
    weird = _sign_entry(seed_a, {"ts": isot(T0), "bot": "atlas"})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(weird)]) == 12
    no_ts = _sign_entry(seed_a, {"bot": "atlas", "kind": "event", "text": "no ts",
                                 "ts": "nope"})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(no_ts)]) == 12
    capsys.readouterr()

    # signed done/release claim lines append
    done = _sign_entry(seed_a, {"ts": isot(T0), "bot": "atlas", "item": "item-x",
                                "status": "done", "note": "finished"})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(done)]) == 0
    rel = _sign_entry(seed_a, {"ts": isot(T0), "bot": "atlas", "item": "item-x",
                               "status": "released", "note": "dropped"})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(rel)]) == 0
    assert [c["status"] for c in jl(d / "claims.jsonl")] == ["done", "released"]
    capsys.readouterr()

    # signed active validation: out-of-range expiry
    bad_exp = _sign_entry(seed_a, {"holder": "atlas", "since": isot(T0),
                                   "expires": isot(T0 + timedelta(seconds=1400)),
                                   "channel": "shell"})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(bad_exp)]) == 12
    # valid active token taken by atlas
    act1 = _sign_entry(seed_a, {"holder": "atlas", "since": isot(T0),
                                "expires": isot(T0 + timedelta(minutes=20)),
                                "channel": "shell"})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(act1)]) == 0
    # renewal with a changed since is refused, same since accepted
    t1 = T0 + timedelta(minutes=1)
    clock = zcenv[1]
    clock["t"] = t1
    renew_bad = _sign_entry(seed_a, {"holder": "atlas", "since": isot(t1),
                                     "expires": isot(t1 + timedelta(minutes=20)),
                                     "channel": "shell"})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(renew_bad)]) == 12
    renew_ok = _sign_entry(seed_a, {"holder": "atlas", "since": isot(T0),
                                    "expires": isot(t1 + timedelta(minutes=20)),
                                    "channel": "shell"})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(renew_ok)]) == 0
    capsys.readouterr()

    # on-behalf claim while another bot holds the token -> 11
    clock["t"] = T0 + timedelta(minutes=2)
    claim = _sign_entry(seed_s, {"ts": isot(T0 + timedelta(minutes=2)), "bot": "sentinel",
                                 "item": "new-item", "status": "claimed", "note": "x"})
    assert zc.main(["--dir", str(d), "append-signed", "--on-behalf",
                    json.dumps(claim)]) == 11
    capsys.readouterr()

    # expired token: new token with since too far from now -> 12, then ok
    clock["t"] = T0 + timedelta(hours=1)
    t2 = T0 + timedelta(hours=1)
    far = _sign_entry(seed_s, {"holder": "sentinel", "since": isot(t2 - timedelta(minutes=10)),
                               "expires": isot(t2 + timedelta(minutes=10)),
                               "channel": "shell"})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(far)]) == 12
    good = _sign_entry(seed_s, {"holder": "sentinel", "since": isot(t2),
                                "expires": isot(t2 + timedelta(minutes=20)),
                                "channel": "shell"})
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(good)]) == 0
    assert json.loads((d / "active.json").read_text())["holder"] == "sentinel"


def test_claim_force_takeover_guard_and_review(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "claim", "shared-item", "mine"]) == 0
    # another bot is blocked, then can force a takeover
    monkeypatch.setenv("ZC_BOT", "sentinel")
    assert zc.main(["--dir", str(d), "claim", "shared-item", "theirs"]) == 10
    assert zc.main(["--dir", str(d), "claim", "--force", "shared-item", "taking it"]) == 0
    cl = jl(d / "claims.jsonl")
    assert cl[-1]["note"] == "takeover: taking it"
    tl = jl(d / "timeline.jsonl")
    assert tl[-1]["kind"] == "takeover" and "sentinel claimed shared-item over bigz" in tl[-1]["text"]
    # unforced takeover with empty note still records "takeover"
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "claim", "--force", "shared-item"]) == 0
    assert jl(d / "claims.jsonl")[-1]["note"] == "takeover"
    capsys.readouterr()

    # guard with no identity still blocks on another bot's claim
    monkeypatch.delenv("ZC_BOT", raising=False)
    assert zc.main(["--dir", str(d), "guard", "shared-item"]) == 10
    # guard on a directory that does not exist is ok
    assert zc.main(["--dir", str(d.parent / "missing"), "guard", "shared-item"]) == 0
    capsys.readouterr()

    # item must be a single non-empty token
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "claim", "two words", "x"]) == 2
    assert zc.main(["--dir", str(d), "claim", "", "x"]) == 2
    capsys.readouterr()

    # review logs to reviews.jsonl with the date
    assert zc.main(["--dir", str(d), "review", "did x", "failed y", "improve z"]) == 0
    rev = jl(d / "reviews.jsonl")[-1]
    assert rev["date"] == "2026-12-29" and rev["did"] == "did x"
    # status unknown bot raises Usage
    with pytest.raises(zc.Usage) as e:
        zc.cmd_status(str(d), "nobody", "doing")
    assert e.value.code == 2
    # handoff empty lines refused
    with pytest.raises(zc.Usage) as e:
        zc.cmd_handoff(str(d), "   ", bot_arg="atlas")
    assert e.value.code == 2


def test_active_edge_paths_and_token_check(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    assert zc.main(["--dir", str(d), "active", "bigz", "--handoff", "first note"]) == 0
    tl = jl(d / "timeline.jsonl")
    assert tl[-1] == {"ts": isot(T0), "bot": "bigz", "kind": "handoff", "text": "first note"}
    # bad --since refused before touching state
    fresh = d.parent / "fresh-coord"
    assert zc.main(["--dir", str(fresh), "active", "bigz", "--since", "nope"]) == 2
    assert not (fresh / "active.json").exists()
    capsys.readouterr()

    # token-check: holder passes, other bot refused, no bot refused while live
    assert zc.main(["--dir", str(d), "--bot", "bigz", "token-check"]) == 0
    assert zc.main(["--dir", str(d), "--bot", "atlas", "token-check"]) == 11
    assert zc.main(["--dir", str(d), "token-check"]) == 11
    capsys.readouterr()
    assert zc.main(["--dir", str(d), "--bot", "atlas", "guard", "--on-behalf",
                    "anything"]) == 11
    # expired token: token-check ok
    clock["t"] = T0 + timedelta(minutes=21)
    assert zc.main(["--dir", str(d), "--bot", "atlas", "token-check"]) == 0
    capsys.readouterr()


def test_brief_snapshot_and_cli_prefix_paths(zcenv, monkeypatch, capsys, tmp_path):
    d, clock = zcenv
    # brief with no directory
    assert zc.main(["--dir", str(d.parent / "missing"), "brief"]) == 0
    out = capsys.readouterr().out
    assert "Jarvis brief" in out and "open claims: none" in out
    assert zc.snapshot(str(d.parent / "missing")) is None

    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "keygen", "bigz"]) == 0
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    capsys.readouterr()
    assert zc.main(["--dir", str(d), "--bot", "bigz", "sign", "event", "hi"]) == 0
    signed = json.loads(capsys.readouterr().out)
    assert signed["bot"] == "bigz"
    # main early-path sign error reports the usage code
    assert zc.main(["--dir", str(d), "--bot", "bigz", "sign", "guard", "x"]) == 2
    # invalid bot env on brief does not crash (touch skipped)
    monkeypatch.setenv("ZC_BOT", "not-a-bot")
    assert zc.main(["--dir", str(d), "brief"]) == 0
    capsys.readouterr()

    monkeypatch.setenv("ZC_BOT", "bigz")
    # populate board with stale and never-seen bots, claims, and events
    now = T0 + timedelta(hours=5)
    clock["t"] = now
    board = {"schema": 1, "bots": {
        "bigz": {"doing": "old work", "since": isot(T0), "next": "x",
                 "last_seen": None},
        "atlas": {"doing": None, "since": None, "next": None,
                  "last_seen": isot(T0)},
        "sentinel": {"doing": "fresh", "since": isot(now), "next": None,
                     "last_seen": None},
    }}
    (d / "board.json").write_text(json.dumps(board))
    claims = []
    for i in range(6):
        claims.append({"ts": isot(now), "bot": "bigz", "item": f"item-{i}",
                       "status": "claimed", "note": ""})
    claims.append({"ts": isot(now), "bot": "bigz", "item": "done-item",
                   "status": "done", "note": ""})
    (d / "claims.jsonl").write_text("\n".join(json.dumps(c) for c in claims) + "\n")
    events = [{"ts": isot(now), "bot": "bigz", "kind": "event", "text": f"e{i}"}
              for i in range(12)]
    events.append({"ts": isot(now), "bot": "bigz", "kind": "takeover", "text": "took"})
    (d / "timeline.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    (d / "active.json").write_text(json.dumps(
        {"holder": "bigz", "since": isot(T0), "expires": isot(T0 + timedelta(minutes=10)),
         "channel": "shell"}))
    assert zc.main(["--dir", str(d), "brief"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) <= 15
    assert "bigz | doing: old work" in "\n".join(lines)
    assert "STALE" in "\n".join(lines)
    assert "seen never" in "\n".join(lines)
    assert "token: bigz EXPIRED" in lines[0]
    assert "open claims:" in "\n".join(lines) and "+2 more" in "\n".join(lines)

    snap = zc.snapshot(str(d))
    assert snap["active"] is False
    assert "atlas" in snap["stale"] and "sentinel" not in snap["stale"]
    assert snap["claims_last_48h"] == 7
    assert len(snap["open_claims"]) == 6
    assert len(snap["events"]) == 10
    # MEGACOOK_ZC_DIR env is used when no directory is given
    monkeypatch.setenv("MEGACOOK_ZC_DIR", str(d))
    assert zc.snapshot()["dir"] == str(d)
    # OSError while reading returns None
    monkeypatch.setattr(zc, "_lock", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
    assert zc.snapshot(str(d)) is None


def test_main_dispatch_remaining_commands(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    monkeypatch.setenv("ZC_WHO", "ignored")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    capsys.readouterr()
    # main dispatch for event/handoff/review/status/verify/append-signed/brief
    assert zc.main(["--dir", str(d), "event", "cli event"]) == 0
    assert zc.main(["--dir", str(d), "handoff", "cli handoff"]) == 0
    assert zc.main(["--dir", str(d), "review", "a", "b", "c"]) == 0
    assert zc.main(["--dir", str(d), "status", "atlas", "busy", "later"]) == 0
    assert zc.main(["--dir", str(d), "verify", "--json"]) == 0
    capsys.readouterr()
    assert zc.main(["--dir", str(d), "sign", "claim", "cli-item", "note"]) == 0
    entry = capsys.readouterr().out.strip()
    assert zc.main(["--dir", str(d), "append-signed", entry]) == 0
    assert zc.main(["--dir", str(d), "brief"]) == 0
    capsys.readouterr()
    # direct dispatch functions with tuple/list text args
    assert zc.cmd_event(str(d), ["two", "words"], bot_arg="atlas") == 0
    assert zc.cmd_handoff(str(d), ["line", "one"], bot_arg="atlas") == 0
    assert zc.cmd_review(str(d), "did", "failed", "improve", bot_arg="atlas") == 0
    assert jl(d / "claims.jsonl")[-1]["item"] == "cli-item"


def test_ed_helpers_and_registered_key_edges(zcenv, monkeypatch):
    d, _ = zcenv
    d.mkdir(parents=True, exist_ok=True)
    assert zc._ed_add(zc._B, zc._B) == zc._ed_mul(zc._B, 2)
    with monkeypatch.context() as m:
        # Defensive guard only: real _ed_xrecover always returns x < P.
        m.setattr(zc, "_ed_xrecover", lambda y: zc._P + 1)
        assert zc._ed_decode(b"\x01" + b"\x00" * 31) is None
    assert zc._valid_pub(b"\xff" * 32) is False
    bad_point = b"\x02" + b"\x00" * 31
    assert zc._ed_decode(bad_point) is None
    assert zc.ed_verify(bad_point, b"msg", zc.ed_sign(bytes.fromhex("16" * 32), b"msg")) is False
    with pytest.raises(zc.Usage) as ex:
        zc._clean_text("note", "\ud800")
    assert ex.value.code == 2
    with pytest.raises(zc.Usage) as ex:
        zc._clean_text("note", "")
    assert ex.value.code == 2

    seed = bytes.fromhex("11" * 32)
    pub = zc.ed_public(seed)
    fp = zc._fingerprint(pub)
    old_seed = bytes.fromhex("12" * 32)
    old_pub = zc.ed_public(old_seed)
    old_fp = zc._fingerprint(old_pub)
    unbacked = bytes.fromhex("13" * 32)
    unbacked_fp = zc._fingerprint(zc.ed_public(unbacked))
    bigz_seed = bytes.fromhex("14" * 32)
    bigz_pub = zc.ed_public(bigz_seed)
    bigz_fp = zc._fingerprint(bigz_pub)
    bigz_old_seed = bytes.fromhex("15" * 32)
    bigz_old_pub = zc.ed_public(bigz_old_seed)
    bigz_old_fp = zc._fingerprint(bigz_old_pub)
    board = {
        "schema": 1,
        "bots": {},
        "keys": {
            "atlas": {
                "fingerprint": fp,
                "pub": zc._pub_b64(pub),
                "retired": [
                    zc._fingerprint(zc.ed_public(bytes.fromhex("16" * 32))),
                    {"fingerprint": old_fp, "pub": None},
                    {"fingerprint": unbacked_fp, "pub": None},
                    {"fingerprint": zc._fingerprint(old_pub), "pub": zc._pub_b64(old_pub)},
                ],
            },
            "bigz": {
                "fingerprint": bigz_fp,
                "pub": zc._pub_b64(bigz_pub),
                "retired": [{"fingerprint": bigz_old_fp, "pub": zc._pub_b64(bigz_old_pub)}],
            },
        },
    }
    (d / "board.json").write_text(json.dumps(board))
    keys = zc._registered_keys(d, "atlas")
    assert keys[fp] == pub
    assert keys[old_fp] == old_pub
    legacy_fp = zc._fingerprint(zc.ed_public(bytes.fromhex("16" * 32)))
    assert unbacked_fp not in keys and legacy_fp not in keys
    assert zc._key_registered_other_bot(d, "atlas", bigz_old_fp) is True

    # a fingerprint that is not a fingerprint is corrupt state, not
    # "no key registered" (which would re-allow unsigned writes)
    board["keys"] = {"atlas": {"fingerprint": "abcd"}}
    (d / "board.json").write_text(json.dumps(board))
    with pytest.raises(zc.Usage):
        zc._current_pub(d, "atlas")
    assert zc._fingerprint_matches_file(d, "atlas", "abcd") is None


def test_seal_local_unregistered_bad_ts_and_verify_canonical(zcenv, capsys):
    d, _ = zcenv
    keydir = os.environ["ZC_KEY_DIR"]
    os.makedirs(keydir, exist_ok=True)
    seed = bytes.fromhex("22" * 32)
    with open(os.path.join(keydir, "atlas.ed25519"), "w") as fh:
        fh.write(seed.hex() + "\n")
    assert zc.main(["--dir", str(d), "--bot", "atlas", "event", "bootstrap unsigned"]) == 0
    entry = jl(d / "timeline.jsonl")[-1]
    assert entry["bot"] == "atlas" and "sig" not in entry
    with pytest.raises(zc.Usage) as ex:
        zc._as_ts("not-a-timestamp")
    assert ex.value.code == 2

    os.remove(os.path.join(keydir, "atlas.ed25519"))
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    fp = zc._fingerprint(zc.ed_public(_seed("atlas")))
    capsys.readouterr()
    assert zc.main(["--dir", str(d), "--bot", "atlas", "sign", "event", "valid"]) == 0
    signed = json.loads(capsys.readouterr().out)
    assert zc._verify_entry(d, signed) == "signed-ok"
    tampered = dict(signed)
    tampered["text"] = "tampered"
    assert zc._verify_entry(d, tampered) == "BAD-SIG"
    bad = zc._verify_entry(d, {
        "ts": isot(T0), "bot": "atlas", "kind": "event", "text": "x",
        "key": fp, "sig": _b64(b"\x00" * 64), "x": object(),
    })
    assert bad == "BAD-SIG"
    with open(os.path.join(keydir, "atlas.ed25519"), "w") as fh:
        fh.write((bytes.fromhex("33" * 32)).hex() + "\n")
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas", "event", "bad key"]) == 2


def test_register_and_rotate_extra_rejections(zcenv, monkeypatch):
    d, _ = zcenv
    seed_a = bytes.fromhex("44" * 32)
    pub_a = zc.ed_public(seed_a)
    fp_a = zc._fingerprint(pub_a)
    d.mkdir(parents=True, exist_ok=True)
    cur_pub = zc.ed_public(bytes.fromhex("45" * 32))
    (d / "board.json").write_text(json.dumps({
        "schema": 1, "bots": {},
        "keys": {"atlas": {
            "fingerprint": zc._fingerprint(cur_pub), "pub": zc._pub_b64(cur_pub),
            "retired": [{"fingerprint": fp_a, "pub": zc._pub_b64(pub_a)}]}},
    }))
    sig = _b64(zc.ed_sign(seed_a, zc._registration_message("atlas", fp_a).encode()))
    assert zc.main(["--dir", str(d), "register-key", "atlas", pub_a.hex(), "--sig", sig]) == 12

    d2 = d.parent / "rot"
    assert zc.main(["--dir", str(d2), "keygen", "sentinel"]) == 0
    assert zc.main(["--dir", str(d2), "rotate-key", "sentinel", "--new-pub", "ff" * 32]) == 2
    with open(os.path.join(os.environ["ZC_KEY_DIR"], "sentinel.ed25519")) as fh:
        seed_s = bytes.fromhex(fh.read().strip())
    with monkeypatch.context() as m:
        m.setattr(zc.os, "urandom", lambda n: seed_s)
        assert zc.main(["--dir", str(d2), "rotate-key", "sentinel"]) == 12


def test_open_claims_null_and_sign_mismatch(zcenv, monkeypatch):
    d, _ = zcenv
    claims = [
        {"ts": "bad", "bot": "atlas", "item": "bad", "status": "claimed", "note": ""},
        {"ts": isot(T0 - timedelta(hours=49)), "bot": "atlas", "item": "old",
         "status": "claimed", "note": ""},
        {"ts": isot(T0), "bot": "atlas", "item": "new", "status": "claimed", "note": ""},
    ]
    assert [c["item"] for c in zc._open_claims(claims, T0)] == ["new"]
    with zc._null() as val:
        assert val is None
    with monkeypatch.context() as m:
        m.setattr(zc, "_bot_from", lambda value=None: "sentinel")
        with pytest.raises(zc.Usage) as ex:
            zc.cmd_sign(str(d), ["active", "atlas"])
    assert ex.value.code == 2


def test_verify_flag_oserror_parser_sign_and_main_fallbacks(zcenv, monkeypatch, capsys,
                                                          tmp_path):
    d, _ = zcenv
    d.mkdir(parents=True, exist_ok=True)
    with monkeypatch.context() as m:
        m.setattr(zc, "_flag_verify",
                  lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
        assert zc.cmd_verify(str(d)) == 0
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    capsys.readouterr()
    assert zc.main(["--dir=" + str(d), "--bot", "atlas", "sign", "event", "via parser"]) == 0
    signed = json.loads(capsys.readouterr().out)
    assert signed["bot"] == "atlas" and signed["kind"] == "event"

    class Parser:
        def parse_args(self, raw):
            return types.SimpleNamespace(cmd="unknown-cmd", dir=str(d))

    with monkeypatch.context() as m:
        m.setattr(zc, "_build_parser", lambda: Parser())
        assert zc.main(["whatever"]) == 2
    with monkeypatch.context() as m:
        m.setattr(sys, "argv", ["zc", "--dir", str(tmp_path / "nope"), "brief"])
        with pytest.raises(SystemExit) as ex:
            runpy.run_module("megacook.zc", run_name="__main__")
    assert ex.value.code == 0
