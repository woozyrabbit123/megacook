"""zc CLI: token, claims, board, timeline, stale detection, handoff, guard, review."""
import json
import threading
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


def test_active_take_renew_refuse_and_handoff(zcenv, monkeypatch):
    d, clock = zcenv
    assert zc.main(["--dir", str(d), "active", "bigz"]) == 0
    act = json.loads((d / "active.json").read_text())
    assert act == {"holder": "bigz", "since": isot(T0), "expires": isot(T0 + timedelta(minutes=20)),
                   "channel": "shell"}

    # Another bot is refused while the token is live.
    assert zc.main(["--dir", str(d), "active", "sentinel"]) == 3
    assert json.loads((d / "active.json").read_text())["holder"] == "bigz"

    # Same holder renews: since stays, expiry moves.
    clock["t"] = T0 + timedelta(minutes=10)
    assert zc.main(["--dir", str(d), "active", "bigz"]) == 0
    act = json.loads((d / "active.json").read_text())
    assert act["since"] == isot(T0) and act["expires"] == isot(T0 + timedelta(minutes=30))

    # Expired: another bot takes over and the outgoing holder's note goes on the timeline.
    clock["t"] = T0 + timedelta(minutes=31)
    handoff = "in the middle of the GP SAR\nwatch for reply\nnext: megacook queue"
    assert zc.main(["--dir", str(d), "active", "sentinel", "--channel", "telegram",
                    "--handoff", handoff]) == 0
    act = json.loads((d / "active.json").read_text())
    assert act["holder"] == "sentinel" and act["channel"] == "telegram"
    tl = jl(d / "timeline.jsonl")
    assert tl[-2] == {"ts": isot(clock["t"]), "bot": "bigz", "kind": "handoff", "text": handoff}
    assert tl[-1]["kind"] == "token" and tl[-1]["text"] == "token bigz -> sentinel"


def test_claim_done_release_and_guard(zcenv, monkeypatch):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "claim", "uc-journal-2026-12-29", "draft", "ready"]) == 0
    c = jl(d / "claims.jsonl")[-1]
    assert c == {"ts": isot(T0), "bot": "bigz", "item": "uc-journal-2026-12-29",
                 "status": "claimed", "note": "draft ready"}
    assert json.loads((d / "board.json").read_text())["bots"]["bigz"]["last_seen"] == isot(T0)

    # guard only trips on done lines
    assert zc.main(["--dir", str(d), "guard", "uc-journal-2026-12-29"]) == 0
    assert zc.main(["--dir", str(d), "done", "uc-journal-2026-12-29", "posted shot x"]) == 0
    assert zc.main(["--dir", str(d), "guard", "uc-journal-2026-12-29"]) == 10
    assert zc.main(["--dir", str(d), "guard", "something-else"]) == 0

    clock["t"] = T0 + timedelta(hours=49)
    assert zc.main(["--dir", str(d), "guard", "uc-journal-2026-12-29"]) == 0

    # release is a claim line too
    assert zc.main(["--dir", str(d), "release", "gp-sar", "dropped"]) == 0
    assert jl(d / "claims.jsonl")[-1]["status"] == "released"

    # unknown identity is refused with code 2
    monkeypatch.delenv("ZC_BOT")
    assert zc.main(["--dir", str(d), "claim", "x", "y"]) == 2


def test_status_updates_board_and_keeps_since_while_doing_is_same(zcenv):
    d, clock = zcenv
    assert zc.main(["--dir", str(d), "status", "atlas", "watching mail", "10:45 sweep"]) == 0
    b = json.loads((d / "board.json").read_text())["bots"]["atlas"]
    assert b == {"doing": "watching mail", "since": isot(T0), "next": "10:45 sweep",
                 "last_seen": isot(T0)}

    clock["t"] = T0 + timedelta(minutes=5)
    assert zc.main(["--dir", str(d), "status", "atlas", "watching mail"]) == 0
    b = json.loads((d / "board.json").read_text())["bots"]["atlas"]
    assert b["since"] == isot(T0) and b["last_seen"] == isot(clock["t"])
    assert b["next"] == "10:45 sweep"  # kept when omitted

    clock["t"] = T0 + timedelta(minutes=6)
    assert zc.main(["--dir", str(d), "status", "atlas", "building zc", "PR 13"]) == 0
    b = json.loads((d / "board.json").read_text())["bots"]["atlas"]
    assert b["doing"] == "building zc" and b["since"] == isot(clock["t"])
    assert b["next"] == "PR 13"


def test_event_and_handoff_lines(zcenv, monkeypatch):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "sentinel")
    assert zc.main(["--dir", str(d), "event", "wired", "the", "check"]) == 0
    tl = jl(d / "timeline.jsonl")
    assert tl[-1] == {"ts": isot(T0), "bot": "sentinel", "kind": "event",
                      "text": "wired the check"}
    # handoff keeps at most 5 lines
    six = "\n".join(f"line {i}" for i in range(1, 7))
    assert zc.main(["--dir", str(d), "handoff", six]) == 0
    h = jl(d / "timeline.jsonl")[-1]
    assert h["kind"] == "handoff" and h["bot"] == "sentinel"
    assert h["text"] == "\n".join(f"line {i}" for i in range(1, 6))


def test_brief_has_at_most_15_lines_and_flags_stale_bots(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    zc.main(["--dir", str(d), "active", "bigz"])
    zc.main(["--dir", str(d), "status", "bigz", "building zc", "PR 13"])
    zc.main(["--dir", str(d), "status", "sentinel", "mail round", "next tick"])
    zc.main(["--dir", str(d), "status", "atlas", "chatting to Zenith", "11:00"])
    for i in range(12):
        clock["t"] = T0 + timedelta(seconds=30 * i)
        zc.main(["--dir", str(d), "event", f"event number {i}"])
    zc.main(["--dir", str(d), "claim", "open-item", "started"])
    zc.main(["--dir", str(d), "claim", "finished-item", "ok"])
    zc.main(["--dir", str(d), "done", "finished-item", "done"])
    # make sentinel stale (3h since last_seen)
    b = json.loads((d / "board.json").read_text())
    b["bots"]["sentinel"]["last_seen"] = isot(T0 - timedelta(hours=3))
    (d / "board.json").write_text(json.dumps(b))
    capsys.readouterr()
    assert zc.main(["--dir", str(d), "brief"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) <= 15
    assert "token: bigz" in out[0] and "stale: sentinel" in out[0]
    assert any(ln.startswith("sentinel") and "STALE" in ln for ln in out)
    assert any(ln.startswith("open claims:") and "open-item" in ln and "finished-item" not in ln
               for ln in out)
    assert any("event number 11" in ln for ln in out)
    assert not any("event number 0" in ln for ln in out)


def test_review_and_snapshot_for_stats(zcenv, monkeypatch, router):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "review", "did a", "failed b", "improve c"]) == 0
    r = jl(d / "reviews.jsonl")[-1]
    assert r == {"ts": isot(T0), "bot": "bigz", "date": "2026-12-29",
                 "did": "did a", "failed": "failed b", "improvement": "improve c"}

    zc.main(["--dir", str(d), "active", "bigz"])
    zc.main(["--dir", str(d), "claim", "open-x", "note"])
    snap = zc.snapshot(d)
    assert snap["active"] is True and snap["token"]["holder"] == "bigz"
    assert snap["board"]["bigz"]["last_seen"] == isot(T0)
    assert [c["item"] for c in snap["open_claims"]] == ["open-x"]
    assert snap["claims_last_48h"] == 1

    stats = router.stats()
    assert stats["jarvis"]["token"]["holder"] == "bigz"

    monkeypatch.setenv("ZC_DIR", str(d.parent / "missing"))
    assert router.stats()["jarvis"] is None


def test_parallel_claims_are_serialized(zcenv, monkeypatch):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    codes = []

    def worker(i):
        codes.append(zc.main(["--dir", str(d), "claim", f"item-{i}", "note"]))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes == [0] * 12
    lines = jl(d / "claims.jsonl")
    assert len(lines) == 12
    assert sorted(x["item"] for x in lines) == sorted(f"item-{i}" for i in range(12))
    # board.json was rewritten atomically each time and stays valid JSON
    assert json.loads((d / "board.json").read_text())["bots"]["bigz"]["last_seen"]


def test_guard_blocks_another_bots_open_claim_but_not_own(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "claim", "lift-item", "mine"]) == 0
    # own live claim does not block the claimer
    assert zc.main(["--dir", str(d), "guard", "lift-item"]) == 0
    # another bot's claim in the window does
    monkeypatch.setenv("ZC_BOT", "sentinel")
    assert zc.main(["--dir", str(d), "guard", "lift-item"]) == 10
    # after the claimer releases, it is clear again
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "release", "lift-item", "dropped"]) == 0
    monkeypatch.setenv("ZC_BOT", "sentinel")
    assert zc.main(["--dir", str(d), "guard", "lift-item"]) == 0
    # without an identity any live claim blocks (fail closed)
    monkeypatch.delenv("ZC_BOT")
    assert zc.main(["--dir", str(d), "claim", "other-item", "x"]) == 2
    assert zc.main(["--dir", str(d), "claim", "other-item", "x"]) == 2


def test_token_check_and_on_behalf_guard(zcenv, monkeypatch):
    d, clock = zcenv
    assert zc.main(["--dir", str(d), "active", "atlas"]) == 0
    monkeypatch.setenv("ZC_BOT", "sentinel")
    assert zc.main(["--dir", str(d), "token-check"]) == 11
    # even a clear item is refused on-behalf while another bot holds the token
    assert zc.main(["--dir", str(d), "guard", "fresh-item", "--on-behalf"]) == 11
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "token-check"]) == 0
    assert zc.main(["--dir", str(d), "guard", "fresh-item", "--on-behalf"]) == 0
    # once the token expires, anyone passes
    clock["t"] = T0 + timedelta(minutes=21)
    monkeypatch.setenv("ZC_BOT", "sentinel")
    assert zc.main(["--dir", str(d), "token-check"]) == 0
    assert zc.main(["--dir", str(d), "guard", "fresh-item", "--on-behalf"]) == 0


def test_secret_shaped_text_is_refused_everywhere(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "claim", "card-item", "card 4111111111111111 ready"]) == 2
    assert zc.main(["--dir", str(d), "claim", "pw-item", "password is hunter2"]) == 2
    assert zc.main(["--dir", str(d), "event", "token=abcdef123"]) == 2
    assert zc.main(["--dir", str(d), "handoff", "sk-test12345678 leaked"]) == 2
    assert zc.main(["--dir", str(d), "review", "did", "failed", "api key in log"]) == 2
    assert not (d / "claims.jsonl").exists()
    assert not (d / "timeline.jsonl").exists()
    assert not (d / "reviews.jsonl").exists()
    # ordinary notes still pass, and an empty note is allowed
    assert zc.main(["--dir", str(d), "claim", "ok-item", "ordinary note"]) == 0
    assert zc.main(["--dir", str(d), "claim", "ok-item2"]) == 0
    # over-long text is refused
    assert zc.main(["--dir", str(d), "claim", "long-item", "x" * 401]) == 2


def test_claim_enforces_guard_atomically_and_force_takes_over(zcenv, monkeypatch):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "sentinel")
    assert zc.main(["--dir", str(d), "claim", "shared-item", "sentinel first"]) == 0
    monkeypatch.setenv("ZC_BOT", "bigz")
    n0 = len(jl(d / "claims.jsonl"))
    assert zc.main(["--dir", str(d), "claim", "shared-item", "bigz sneaks in"]) == 10
    assert len(jl(d / "claims.jsonl")) == n0          # nothing written on refusal
    assert zc.main(["--dir", str(d), "claim", "--force", "shared-item", "deliberate"]) == 0
    last = jl(d / "claims.jsonl")[-1]
    assert last["note"].startswith("takeover: ") and "deliberate" in last["note"]
    assert jl(d / "timeline.jsonl")[-1]["kind"] == "takeover"

    # a done blocks everyone, including the bot that did it, and stays sticky
    assert zc.main(["--dir", str(d), "done", "done-item", "finished"]) == 0
    assert zc.main(["--dir", str(d), "claim", "done-item", "again"]) == 10
    assert zc.main(["--dir", str(d), "release", "done-item", "oops"]) == 0
    assert zc.main(["--dir", str(d), "claim", "done-item", "again"]) == 10
    clock["t"] = T0 + timedelta(hours=49)
    assert zc.main(["--dir", str(d), "claim", "done-item", "next window"]) == 0


def test_claim_on_behalf_requires_the_token(zcenv, monkeypatch):
    d, clock = zcenv
    assert zc.main(["--dir", str(d), "active", "atlas"]) == 0
    monkeypatch.setenv("ZC_BOT", "sentinel")
    assert zc.main(["--dir", str(d), "claim", "--on-behalf", "job-a", "send"]) == 11
    assert not (d / "claims.jsonl").exists()
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "claim", "--on-behalf", "job-a", "send"]) == 0


# ---------------------------------------------------------------- signatures (v4)

import base64  # noqa: E402
import os  # noqa: E402


def _fp(pub):
    return zc._fingerprint(pub)


def test_ed25519_rfc8032_vector():
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub = zc.ed_public(seed)
    assert pub.hex() == "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    sig = zc.ed_sign(seed, b"")
    assert sig.hex() == ("e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
                         "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b")
    assert zc.ed_verify(pub, b"", sig) and not zc.ed_verify(pub, b"x", sig)
    assert not zc.ed_verify(pub, b"", sig[:-1] + bytes([sig[-1] ^ 1]))


def test_keygen_signs_entries_and_verify_reports(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "keygen", "bigz"]) == 0
    board = json.loads((d / "board.json").read_text())
    fp = board["keys"]["bigz"]["fingerprint"]
    pub = zc._read_pub_file(str(d / "keys" / "bigz.pub"))
    assert _fp(pub) == fp
    priv = os.path.join(os.environ["ZC_KEY_DIR"], "bigz.ed25519")
    assert os.stat(priv).st_mode & 0o777 == 0o600

    assert zc.main(["--dir", str(d), "event", "signed hello"]) == 0
    ev = jl(d / "timeline.jsonl")[-1]
    assert ev["key"] == fp and ev["sig"]
    assert zc._verify_entry(d, ev) == "signed-ok"

    capsys.readouterr()
    assert zc.main(["--dir", str(d), "verify", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["counts"]["signed-ok"] == 1 and out["counts"]["unsigned"] == 0
    assert out["entries"] == [{"entry": "timeline.jsonl:1", "state": "signed-ok"}]

    # claim and active are signed too when this machine holds the matching key
    assert zc.main(["--dir", str(d), "claim", "sig-item", "work"]) == 0
    assert zc._verify_entry(d, jl(d / "claims.jsonl")[-1]) == "signed-ok"
    assert zc.main(["--dir", str(d), "active", "bigz"]) == 0
    assert zc._verify_entry(d, json.loads((d / "active.json").read_text())) == "signed-ok"


def test_tampered_unsigned_and_forged_entries_are_flagged_not_blocked(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "keygen", "bigz"]) == 0
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    seed_atlas = bytes.fromhex(open(
        os.path.join(os.environ["ZC_KEY_DIR"], "atlas.ed25519")).read().strip())

    # unsigned write is accepted (grace period)
    monkeypatch.setenv("ZC_BOT", "sentinel")
    assert zc.main(["--dir", str(d), "event", "unsigned note"]) == 0
    assert "sig" not in jl(d / "timeline.jsonl")[-1]

    # a name forged with another bot's key: bot=bigz signed by atlas's key
    forged = {"ts": isot(T0), "bot": "bigz", "item": "forged-item", "status": "claimed",
              "note": "not mine", "key": zc._fingerprint(zc.ed_public(seed_atlas))}
    forged["sig"] = base64.b64encode(
        zc.ed_sign(seed_atlas, zc.canonical(forged))).decode()
    with open(d / "claims.jsonl", "a") as f:
        f.write(json.dumps(forged) + "\n")

    # tampered note after signing: same signature, changed text
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "event", "original text"]) == 0
    tl = jl(d / "timeline.jsonl")
    tl[-1]["text"] = "tampered text"
    with open(d / "timeline.jsonl", "w") as f:
        for e in tl:
            f.write(json.dumps(e) + "\n")

    assert zc._verify_entry(d, forged) == "BAD-SIG"
    assert zc._verify_entry(d, tl[-1]) == "BAD-SIG"
    assert zc._verify_entry(d, jl(d / "timeline.jsonl")[0]) == "unsigned"

    capsys.readouterr()
    assert zc.main(["--dir", str(d), "verify", "--json"]) == 1   # BAD-SIG fails verify
    counts = json.loads(capsys.readouterr().out)["counts"]
    assert counts == {"signed-ok": 0, "unsigned": 1, "BAD-SIG": 2}
    tl2 = jl(d / "timeline.jsonl")
    flags = [e for e in tl2 if e.get("kind") == "verify"]
    assert len(flags) == 1 and "BAD-SIG" in flags[0]["text"]
    # tool-authored audit line is unsigned, not sealed under whichever bot holds a key
    assert flags[0]["bot"] == "zc-verify" and "sig" not in flags[0] and "key" not in flags[0]
    # explicit --advisory restores report-only rc 0 (no duplicate flag line)
    assert zc.main(["--dir", str(d), "verify", "--advisory", "--json"]) == 0
    capsys.readouterr()
    # same state again: no duplicate flag line and still non-zero on BAD-SIG
    assert zc.main(["--dir", str(d), "verify"]) == 1
    assert len([e for e in jl(d / "timeline.jsonl") if e.get("kind") == "verify"]) == 1
    # bad entries do not block new work
    assert zc.main(["--dir", str(d), "claim", "fresh-item", "ok"]) == 0
    # brief carries the ledger line and stays within 15 lines
    capsys.readouterr()
    assert zc.main(["--dir", str(d), "brief"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) <= 15 and any(l.startswith("ledger:") and "BAD-SIG" in l for l in lines)


def test_explicit_remote_signature_and_rotation(zcenv, monkeypatch):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    kdir = os.environ["ZC_KEY_DIR"]
    seed = bytes.fromhex(open(os.path.join(kdir, "atlas.ed25519")).read().strip())
    pub = zc.ed_public(seed)
    fp = _fp(pub)

    # client-side signing of a claim entry with fixed timestamp (what bigz-zc does)
    entry = {"ts": isot(T0), "bot": "atlas", "item": "remote-item",
             "status": "claimed", "note": "signed remotely", "key": fp}
    sig = base64.b64encode(zc.ed_sign(seed, zc.canonical(entry))).decode()
    assert zc.main(["--dir", str(d), "claim", "--ts", isot(T0), "--key-id", fp,
                    "--sig", sig, "remote-item", "signed remotely"]) == 0
    got = jl(d / "claims.jsonl")[-1]
    assert got == dict(entry, sig=sig)
    assert zc._verify_entry(d, got) == "signed-ok"

    # explicit active entry: canonical fields must match what was signed
    act = {"holder": "atlas", "since": isot(T0), "expires": isot(T0 + timedelta(minutes=20)),
           "channel": "shell", "key": fp}
    asig = base64.b64encode(zc.ed_sign(seed, zc.canonical(act))).decode()
    assert zc.main(["--dir", str(d), "active", "atlas", "--ts", isot(T0),
                    "--since", isot(T0), "--key-id", fp, "--sig", asig]) == 0
    assert zc._verify_entry(d, json.loads((d / "active.json").read_text())) == "signed-ok"

    # rotation: old key retired (files kept, board records it), old signature still ok,
    # new writes sign with the new key
    assert zc.main(["--dir", str(d), "rotate-key", "atlas"]) == 0
    board = json.loads((d / "board.json").read_text())["keys"]["atlas"]
    new_fp = board["fingerprint"]
    assert new_fp != fp
    assert board["retired"][0]["fingerprint"] == fp
    assert board["retired"][0]["pub"] == base64.b64encode(pub).decode()
    assert board["rotation"]["old_fingerprint"] == fp
    assert board["rotation"]["new_fingerprint"] == new_fp and board["rotation"]["sig"]
    assert (d / "keys" / f"atlas.{fp}.pub").exists()
    assert os.path.exists(os.path.join(kdir, f"atlas.{fp}.ed25519"))
    assert zc._verify_entry(d, got) == "signed-ok"
    assert zc.main(["--dir", str(d), "event", "after rotation"]) == 0
    ev = jl(d / "timeline.jsonl")[-1]
    assert ev["key"] == new_fp and zc._verify_entry(d, ev) == "signed-ok"
    assert any("key rotated for atlas" in (e.get("text") or "")
               for e in jl(d / "timeline.jsonl"))


def test_installed_file_runs_directly_via_shebang(zcenv, tmp_path):
    d, clock = zcenv
    import shutil
    import subprocess
    src = zc.__file__
    assert open(src, "rb").read().startswith(b"#!/usr/bin/env python3\n")
    dst = tmp_path / "zc"
    shutil.copyfile(src, dst)
    os.chmod(dst, 0o755)
    r = subprocess.run([str(dst), "--dir", str(d), "brief"], capture_output=True, text=True,
                       env=dict(os.environ, ZC_KEY_DIR=str(tmp_path / "zckeys")))
    assert r.returncode == 0 and "Jarvis brief" in r.stdout


def test_sign_and_append_signed_roundtrip_with_guards(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    assert zc.main(["--dir", str(d), "keygen", "sentinel"]) == 0
    capsys.readouterr()

    # sign builds the entry and writes nothing
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas",
                    "claim", "remote-item", "from my box"]) == 0
    claim = json.loads(capsys.readouterr().out)
    assert claim["bot"] == "atlas" and claim["item"] == "remote-item"
    assert zc._verify_entry(d, claim) == "signed-ok"
    assert not (d / "claims.jsonl").exists()

    assert zc.main(["--dir", str(d), "append-signed", json.dumps(claim)]) == 0
    assert jl(d / "claims.jsonl")[-1] == claim
    capsys.readouterr()

    # tampered after signing: refused rc 12, nothing written
    bad = dict(claim, note="changed after signing")
    before = (d / "claims.jsonl").read_text()
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(bad)]) == 12
    assert (d / "claims.jsonl").read_text() == before
    capsys.readouterr()

    # another bot's valid signed claim on a guarded item: rc 10, nothing written
    assert zc.main(["--dir", str(d), "sign", "--bot", "sentinel",
                    "claim", "remote-item", "taking over"]) == 0
    other = json.loads(capsys.readouterr().out)
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(other)]) == 10
    assert jl(d / "claims.jsonl")[-1] == claim
    capsys.readouterr()

    # event via stdin uses the same path and verifies
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas",
                    "event", "signed via append"]) == 0
    ev = capsys.readouterr().out.strip()
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO(ev))
    assert zc.main(["--dir", str(d), "append-signed", "-"]) == 0
    assert zc._verify_entry(d, jl(d / "timeline.jsonl")[-1]) == "signed-ok"
    capsys.readouterr()

    # signed active entry appends; a second bot cannot take a live token
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas", "active", "atlas"]) == 0
    act = json.loads(capsys.readouterr().out)
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(act)]) == 0
    assert zc._verify_entry(d, json.loads((d / "active.json").read_text())) == "signed-ok"
    capsys.readouterr()
    assert zc.main(["--dir", str(d), "sign", "--bot", "sentinel", "active", "sentinel"]) == 0
    sact = json.loads(capsys.readouterr().out)
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(sact)]) == 3

    # force claims cannot be pre-signed
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas",
                    "claim", "--force", "remote-item", "again"]) == 2


def test_verify_50_entries_reads_board_and_decodes_key_once(zcenv, monkeypatch, capsys):
    """Deterministic work-count bound instead of a wall-clock assert (#260).

    The old test asserted 50-entry verify took < 1.0s and flaked at 1.19s
    under load.  What must not regress is the repeated work: one board
    snapshot and one public-key decode/small-order check per verify pass,
    however many entries the same bot signed.
    """
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "keygen", "bigz"]) == 0
    for i in range(50):
        assert zc.main(["--dir", str(d), "event", f"budget event {i}"]) == 0
    capsys.readouterr()
    board = json.loads((d / "board.json").read_text())
    pub = base64.b64decode(board["keys"]["bigz"]["pub"])

    board_reads = []
    real_board = zc._board
    monkeypatch.setattr(zc, "_board",
                        lambda dd: board_reads.append(dd) or real_board(dd))
    pub_decodes = []
    real_decode = zc._ed_decode

    def counting_decode(b):
        if b == pub:
            pub_decodes.append(b)
        return real_decode(b)

    monkeypatch.setattr(zc, "_ed_decode", counting_decode)
    results, counts = zc._verify_counts(d)
    assert counts == {"signed-ok": 50, "unsigned": 0, "BAD-SIG": 0}
    assert len(results) == 50
    assert len(board_reads) == 1, f"board read {len(board_reads)}x in one verify pass"
    assert len(pub_decodes) == 1, f"public key decoded {len(pub_decodes)}x in one verify pass"


def test_verify_counts_mixed_ledger_multiple_bots_one_board_read(zcenv, monkeypatch, capsys):
    """Caching must not change verdicts: signed-ok (incl. retired history),
    unsigned, tampered, small-order R and small-order A all classify as
    before, across bots, from a single board snapshot."""
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    seed_old = bytes.fromhex(open(
        os.path.join(os.environ["ZC_KEY_DIR"], "atlas.ed25519")).read().strip())
    fp_old = zc._fingerprint(zc.ed_public(seed_old))
    assert zc.main(["--dir", str(d), "rotate-key", "atlas"]) == 0
    seed_atlas = bytes.fromhex(open(
        os.path.join(os.environ["ZC_KEY_DIR"], "atlas.ed25519")).read().strip())
    fp_atlas = zc._fingerprint(zc.ed_public(seed_atlas))
    assert zc.main(["--dir", str(d), "keygen", "bigz"]) == 0
    seed_bigz = bytes.fromhex(open(
        os.path.join(os.environ["ZC_KEY_DIR"], "bigz.ed25519")).read().strip())
    fp_bigz = zc._fingerprint(zc.ed_public(seed_bigz))
    capsys.readouterr()

    def signed(bot, seed, fp, text):
        e = {"ts": isot(T0), "bot": bot, "kind": "event", "text": text, "key": fp}
        e["sig"] = base64.b64encode(zc.ed_sign(seed, zc.canonical(e))).decode()
        return e

    retired = signed("atlas", seed_old, fp_old, "retired history")
    tampered = signed("bigz", seed_bigz, fp_bigz, "honest")
    tampered["text"] = "forged"
    ident = b"\x01" + b"\x00" * 31
    small_r = {"ts": isot(T0), "bot": "bigz", "kind": "event", "text": "small R",
               "key": fp_bigz,
               "sig": base64.b64encode(ident + b"\x00" * 32).decode()}
    entries = [
        signed("atlas", seed_atlas, fp_atlas, "atlas one"),
        signed("atlas", seed_atlas, fp_atlas, "atlas two"),
        signed("bigz", seed_bigz, fp_bigz, "bigz one"),
        retired,
        {"ts": isot(T0), "bot": "sentinel", "kind": "event", "text": "unsigned"},
        tampered,
        small_r,
    ]
    (d / "timeline.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in entries))

    board_reads = []
    real_board = zc._board
    monkeypatch.setattr(zc, "_board",
                        lambda dd: board_reads.append(dd) or real_board(dd))
    results, counts = zc._verify_counts(d)
    assert counts == {"signed-ok": 4, "unsigned": 1, "BAD-SIG": 2}
    assert [state for _, state in results] == [
        "signed-ok", "signed-ok", "signed-ok", "signed-ok",
        "unsigned", "BAD-SIG", "BAD-SIG"]
    assert len(board_reads) == 1
    # retired-key handling is unchanged in both directions
    assert zc._verify_entry(d, retired) == "signed-ok"
    assert zc._verify_entry(d, retired, allow_retired=False) == "RETIRED-KEY"

    # A board-anchored small-order public key is refused on every entry,
    # including repeats served from the decoded-key cache.
    board = json.loads((d / "board.json").read_text())
    board["keys"]["sentinel"] = {
        "fingerprint": zc._fingerprint(ident),
        "pub": base64.b64encode(ident).decode(),
        "since": isot(T0), "retired": []}
    (d / "board.json").write_text(json.dumps(board))
    forged = {"ts": isot(T0), "bot": "sentinel", "kind": "event", "text": "forged",
              "key": zc._fingerprint(ident),
              "sig": base64.b64encode(ident + b"\x00" * 32).decode()}
    (d / "timeline.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in (forged, forged)))
    _, counts = zc._verify_counts(d)
    assert counts == {"signed-ok": 0, "unsigned": 0, "BAD-SIG": 2}


def test_append_signed_enforces_write_path_text_invariants(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    seed = bytes.fromhex(open(
        os.path.join(os.environ["ZC_KEY_DIR"], "atlas.ed25519")).read().strip())
    fp = zc._fingerprint(zc.ed_public(seed))

    def signed(fields):
        e = {"ts": isot(T0), "bot": "atlas", **fields, "key": fp}
        e["sig"] = base64.b64encode(zc.ed_sign(seed, zc.canonical(e))).decode()
        return e

    bad_events = [
        "line one\n" + "api_" + "key=value " + "x" * 600,  # newline + secret + overlong
        "x" * 401,                                         # overlong
        "line one\nline two",                              # newline would be collapsed
        "api_" + "key=value",                              # secret
        "two  spaces",                                     # whitespace would be rewritten
    ]
    for text in bad_events:
        e = signed({"kind": "event", "text": text})
        assert zc._verify_entry(d, e) == "signed-ok"
        assert zc.main(["--dir", str(d), "append-signed", json.dumps(e)]) == 12

    # the other write shapes run the same checks on their text fields
    bad_review = signed({"date": "2026-12-29", "did": "did a",
                         "failed": "api_" + "key=value",
                         "improvement": "x" * 401})
    assert zc._verify_entry(d, bad_review) == "signed-ok"
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(bad_review)]) == 12
    bad_handoff = signed({"kind": "handoff",
                          "text": "\n".join(f"line {i}" for i in range(6))})
    assert zc._verify_entry(d, bad_handoff) == "signed-ok"
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(bad_handoff)]) == 12
    bad_claim = signed({"item": "claim-item", "status": "claimed", "note": "two  spaces"})
    assert zc._verify_entry(d, bad_claim) == "signed-ok"
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(bad_claim)]) == 12
    assert not (d / "timeline.jsonl").exists()
    assert not (d / "reviews.jsonl").exists()
    assert not (d / "claims.jsonl").exists()
    capsys.readouterr()

    # canonical signed entries still append byte-for-byte (never rewritten)
    ok_event = signed({"kind": "event", "text": "clean signed note"})
    ok_handoff = signed({"kind": "handoff", "text": "handoff line one\nhandoff line two"})
    ok_review = signed({"date": "2026-12-29", "did": "did a", "failed": "failed b",
                        "improvement": "improve c"})
    for e in (ok_event, ok_handoff, ok_review):
        assert zc.main(["--dir", str(d), "append-signed", json.dumps(e)]) == 0
    assert jl(d / "timeline.jsonl") == [ok_event, ok_handoff]
    assert jl(d / "reviews.jsonl") == [ok_review]
    for e in jl(d / "timeline.jsonl") + jl(d / "reviews.jsonl"):
        assert zc._verify_entry(d, e) == "signed-ok"


def test_append_signed_ts_must_be_within_5_min_of_clock(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    capsys.readouterr()

    # 300s skew from the module clock is accepted (tests' fixed clock governs)
    at_edge = isot(T0 - timedelta(seconds=300))
    assert zc.main(["--dir", str(d), "sign", "--bot", "atlas", "event",
                    "--ts", at_edge, "at the edge"]) == 0
    edge = json.loads(capsys.readouterr().out)
    assert edge["ts"] == at_edge
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(edge)]) == 0
    capsys.readouterr()
    before = (d / "timeline.jsonl").read_text()

    # more than 300s old or in the future is refused and writes nothing
    for delta in (timedelta(seconds=-301), timedelta(seconds=301)):
        assert zc.main(["--dir", str(d), "sign", "--bot", "atlas", "event",
                        "--ts", isot(T0 + delta), "outside the window"]) == 0
        skew = json.loads(capsys.readouterr().out)
        assert zc.main(["--dir", str(d), "append-signed", json.dumps(skew)]) == 12
        assert (d / "timeline.jsonl").read_text() == before


# ---------------------------------------------------------------- review fixes (p15-7)


def _seed_from_file(bot):
    raw = open(os.path.join(os.environ["ZC_KEY_DIR"], bot + ".ed25519")).read().strip()
    return bytes.fromhex(raw)


def _b64(raw):
    return base64.b64encode(raw).decode()


def test_retired_key_rejected_for_new_appends_but_history_verifies(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    seed_old = _seed_from_file("atlas")
    pub_old = zc.ed_public(seed_old)
    fp_old = _fp(pub_old)

    old_entry = {"ts": isot(T0), "bot": "atlas", "kind": "event", "text": "before rotation",
                 "key": fp_old}
    old_entry["sig"] = _b64(zc.ed_sign(seed_old, zc.canonical(old_entry)))
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(old_entry)]) == 0
    capsys.readouterr()

    assert zc.main(["--dir", str(d), "rotate-key", "atlas"]) == 0
    assert json.loads((d / "board.json").read_text())["keys"]["atlas"]["fingerprint"] != fp_old
    capsys.readouterr()

    # history still verifies with the retired key; verify has no BAD-SIG
    assert zc._verify_entry(d, old_entry) == "signed-ok"
    assert zc._verify_entry(d, old_entry, allow_retired=False) == "RETIRED-KEY"
    assert zc.main(["--dir", str(d), "verify"]) == 0
    capsys.readouterr()

    # a NEW append signed by the retired key is refused rc 12, nothing written
    new_old = {"ts": isot(T0), "bot": "atlas", "kind": "event",
               "text": "signed by retired key", "key": fp_old}
    new_old["sig"] = _b64(zc.ed_sign(seed_old, zc.canonical(new_old)))
    assert zc._verify_entry(d, new_old) == "signed-ok"  # history view of that entry
    before = (d / "timeline.jsonl").read_text()
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(new_old)]) == 12
    assert (d / "timeline.jsonl").read_text() == before
    capsys.readouterr()

    # explicit --key-id/--sig with the retired key is refused at write too
    exp = {"ts": isot(T0), "bot": "atlas", "kind": "event", "text": "retired explicit",
           "key": fp_old}
    exp_sig = _b64(zc.ed_sign(seed_old, zc.canonical(exp)))
    assert zc.main(["--dir", str(d), "event", "--ts", isot(T0), "--key-id", fp_old,
                    "--sig", exp_sig, "retired explicit"]) == 12
    assert (d / "timeline.jsonl").read_text() == before
    capsys.readouterr()

    # the current key still appends
    assert zc.main(["--dir", str(d), "event", "after rotation"]) == 0
    last = jl(d / "timeline.jsonl")[-1]
    assert zc._verify_entry(d, last) == "signed-ok" and last["key"] != fp_old


def test_register_key_requires_proof_and_refuses_reused_or_bare_keys(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "keygen", "bigz"]) == 0
    seed_bigz = _seed_from_file("bigz")
    pub_bigz = zc.ed_public(seed_bigz)
    fp_bigz = _fp(pub_bigz)

    # unproven registration is rejected: no file, no board entry
    assert zc.main(["--dir", str(d), "register-key", "atlas", pub_bigz.hex()]) == 2
    assert not (d / "keys" / "atlas.pub").exists()
    assert "atlas" not in json.loads((d / "board.json").read_text()).get("keys", {})
    capsys.readouterr()

    # reusing bigz's key as atlas is rejected even with a valid bigz proof
    msg = zc._registration_message("atlas", fp_bigz)
    sig = _b64(zc.ed_sign(seed_bigz, msg.encode()))
    assert zc.main(["--dir", str(d), "register-key", "atlas", pub_bigz.hex(),
                    "--sig", sig]) == 12
    assert "atlas" not in json.loads((d / "board.json").read_text()).get("keys", {})
    capsys.readouterr()

    # fresh key: wrong signer or missing proof rejected, valid proof accepted + recorded
    seed_atlas = os.urandom(32)
    pub_atlas = zc.ed_public(seed_atlas)
    fp_atlas = _fp(pub_atlas)
    msg = zc._registration_message("atlas", fp_atlas, "nonce-1")
    wrong = _b64(zc.ed_sign(seed_bigz, msg.encode()))
    assert zc.main(["--dir", str(d), "register-key", "atlas", pub_atlas.hex(),
                    "--challenge", "nonce-1", "--sig", wrong]) == 12
    assert zc.main(["--dir", str(d), "register-key", "atlas", pub_atlas.hex(),
                    "--challenge", "nonce-1"]) == 2
    good = _b64(zc.ed_sign(seed_atlas, msg.encode()))
    assert zc.main(["--dir", str(d), "register-key", "atlas", pub_atlas.hex(),
                    "--challenge", "nonce-1", "--sig", good]) == 0
    entry = json.loads((d / "board.json").read_text())["keys"]["atlas"]
    assert entry["fingerprint"] == fp_atlas
    assert entry["registration"]["challenge"] == "nonce-1"
    assert entry["registration"]["sig"] == good
    capsys.readouterr()

    # atlas can append with its key; someone else holding another key cannot
    ev = {"ts": isot(T0), "bot": "atlas", "kind": "event", "text": "from atlas",
          "key": fp_atlas}
    ev["sig"] = _b64(zc.ed_sign(seed_atlas, zc.canonical(ev)))
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(ev)]) == 0
    capsys.readouterr()
    forged = {"ts": isot(T0), "bot": "atlas", "kind": "event", "text": "forged",
              "key": fp_atlas}
    forged["sig"] = _b64(zc.ed_sign(seed_bigz, zc.canonical(forged)))
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(forged)]) == 12
    capsys.readouterr()

    # a bare file dropped into keys/ is not trusted
    seed_evil = os.urandom(32)
    pub_evil = zc.ed_public(seed_evil)
    fp_evil = _fp(pub_evil)
    (d / "keys" / "sentinel.pub").write_text(base64.b64encode(pub_evil).decode() + "\n")
    sneaky = {"ts": isot(T0), "bot": "sentinel", "kind": "event", "text": "bare file",
              "key": fp_evil}
    sneaky["sig"] = _b64(zc.ed_sign(seed_evil, zc.canonical(sneaky)))
    assert zc._verify_entry(d, sneaky) == "BAD-SIG"
    assert zc.main(["--dir", str(d), "append-signed", json.dumps(sneaky)]) == 12
    capsys.readouterr()

    # overwriting a registered bot's pub file does not change trust either
    (d / "keys" / "atlas.pub").write_text(base64.b64encode(pub_evil).decode() + "\n")
    tampered = {"ts": isot(T0), "bot": "atlas", "kind": "event", "text": "replacement file",
                "key": fp_evil}
    tampered["sig"] = _b64(zc.ed_sign(seed_evil, zc.canonical(tampered)))
    assert zc._verify_entry(d, tampered) == "BAD-SIG"


def test_rotate_key_requires_current_key_signature(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    seed_old = _seed_from_file("atlas")
    fp_old = _fp(zc.ed_public(seed_old))
    seed_new = os.urandom(32)
    pub_new = zc.ed_public(seed_new)
    fp_new = _fp(pub_new)
    msg = zc._rotation_message("atlas", fp_old, fp_new).encode()

    # no old-key signature -> rejected, nothing rotates
    assert zc.main(["--dir", str(d), "rotate-key", "atlas", "--new-pub", pub_new.hex()]) == 2
    board = json.loads((d / "board.json").read_text())["keys"]["atlas"]
    assert board["fingerprint"] == fp_old and not board.get("retired")
    capsys.readouterr()

    # signed by the NEW key (wrong signer) -> rejected
    bad_sig = _b64(zc.ed_sign(seed_new, msg))
    assert zc.main(["--dir", str(d), "rotate-key", "atlas", "--new-pub", pub_new.hex(),
                    "--sig", bad_sig]) == 12
    assert json.loads((d / "board.json").read_text())["keys"]["atlas"]["fingerprint"] == fp_old
    capsys.readouterr()

    # local rotation with missing or mismatched old private key is rejected
    priv = os.path.join(os.environ["ZC_KEY_DIR"], "atlas.ed25519")
    saved = open(priv, "rb").read()
    os.remove(priv)
    assert zc.main(["--dir", str(d), "rotate-key", "atlas"]) == 12
    with open(priv, "w") as f:
        f.write(os.urandom(32).hex() + "\n")
    assert zc.main(["--dir", str(d), "rotate-key", "atlas"]) == 12
    with open(priv, "wb") as f:
        f.write(saved)
    capsys.readouterr()
    assert json.loads((d / "board.json").read_text())["keys"]["atlas"]["fingerprint"] == fp_old

    # valid signature by the current key over the new key rotates
    good_sig = _b64(zc.ed_sign(seed_old, msg))
    assert zc.main(["--dir", str(d), "rotate-key", "atlas", "--new-pub", pub_new.hex(),
                    "--sig", good_sig]) == 0
    board = json.loads((d / "board.json").read_text())["keys"]["atlas"]
    assert board["fingerprint"] == fp_new
    assert board["retired"][-1]["fingerprint"] == fp_old
    assert board["rotation"]["sig"] == good_sig
    assert not os.path.exists(priv)  # old private moved aside; new key is held elsewhere
    assert os.path.exists(os.path.join(os.environ["ZC_KEY_DIR"], f"atlas.{fp_old}.ed25519"))
    assert any("key rotated for atlas" in (e.get("text") or "")
               for e in jl(d / "timeline.jsonl"))


def test_explicit_signature_verified_and_unsigned_refused_for_registered_bot(
        zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "atlas")
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    seed = _seed_from_file("atlas")
    fp = _fp(zc.ed_public(seed))
    capsys.readouterr()

    # bogus explicit signature: refused, nothing stored
    bogus = _b64(os.urandom(64))
    assert zc.main(["--dir", str(d), "claim", "--ts", isot(T0), "--key-id", fp,
                    "--sig", bogus, "item-a", "note"]) == 12
    assert not (d / "claims.jsonl").exists()
    capsys.readouterr()

    # a valid signature over different text: refused
    other = {"ts": isot(T0), "bot": "atlas", "item": "item-a", "status": "claimed",
             "note": "different", "key": fp}
    sig = _b64(zc.ed_sign(seed, zc.canonical(other)))
    assert zc.main(["--dir", str(d), "claim", "--ts", isot(T0), "--key-id", fp,
                    "--sig", sig, "item-a", "note"]) == 12
    assert not (d / "claims.jsonl").exists()
    capsys.readouterr()

    # half a pair is a usage error
    assert zc.main(["--dir", str(d), "event", "--key-id", fp, "hi"]) == 2
    capsys.readouterr()

    # a valid explicit signature is accepted and stored verbatim
    ev = {"ts": isot(T0), "bot": "atlas", "kind": "event", "text": "explicit ok", "key": fp}
    ev["sig"] = _b64(zc.ed_sign(seed, zc.canonical(ev)))
    assert zc.main(["--dir", str(d), "event", "--ts", isot(T0), "--key-id", fp,
                    "--sig", ev["sig"], "explicit ok"]) == 0
    assert jl(d / "timeline.jsonl")[-1] == ev
    capsys.readouterr()

    # once a bot has a registered key, an unsigned write is refused rc 12
    os.remove(os.path.join(os.environ["ZC_KEY_DIR"], "atlas.ed25519"))
    before = (d / "timeline.jsonl").read_text()
    assert zc.main(["--dir", str(d), "event", "unsigned now"]) == 12
    assert (d / "timeline.jsonl").read_text() == before
    capsys.readouterr()

    # a bot with NO registered key may still write unsigned (bootstrap grace)
    monkeypatch.setenv("ZC_BOT", "sentinel")
    assert zc.main(["--dir", str(d), "event", "bootstrap unsigned"]) == 0
    assert "sig" not in jl(d / "timeline.jsonl")[-1]


def test_lone_surrogate_does_not_crash_verify_or_brief(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "keygen", "bigz"]) == 0
    assert zc.main(["--dir", str(d), "event", "good event"]) == 0
    capsys.readouterr()

    # writes refuse a lone surrogate up front
    assert zc.main(["--dir", str(d), "event", "bad \ud800 text"]) == 2
    capsys.readouterr()

    # an adversarial ledger line with a lone surrogate must not crash verify/brief
    tl = jl(d / "timeline.jsonl")
    tl[0]["text"] = "tampered \ud800 text"
    with open(d / "timeline.jsonl", "w", encoding="utf-8") as f:
        for e in tl:
            f.write(json.dumps(e, ensure_ascii=True) + "\n")
    b = json.loads((d / "board.json").read_text())
    b["bots"].setdefault("bigz", {})["doing"] = "doing \ud800 work"
    (d / "board.json").write_text(json.dumps(b, ensure_ascii=True))

    assert zc._verify_entry(d, tl[0]) == "BAD-SIG"
    assert zc.main(["--dir", str(d), "verify", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["counts"]["BAD-SIG"] == 1
    assert zc.main(["--dir", str(d), "brief"]) == 0
    text = capsys.readouterr().out
    assert "Jarvis brief" in text and "\ud800" not in text


def test_small_order_ed25519_keys_are_rejected(zcenv, monkeypatch, capsys):
    d, clock = zcenv
    ident = b"\x01" + b"\x00" * 31
    assert not zc._valid_pub(ident)
    forged_sig = ident + b"\x00" * 32
    # A = R = identity, S = 0 would previously verify any message
    assert not zc.ed_verify(ident, b"any message", forged_sig)
    assert not zc.ed_verify(ident, b"", forged_sig)

    # order-2 point (y = -1 mod p) is small-order too
    p = 2 ** 255 - 19
    neg1 = (p - 1).to_bytes(32, "little")
    assert zc._ed_decode(neg1) is not None
    assert not zc._valid_pub(neg1)

    monkeypatch.setenv("ZC_BOT", "bigz")
    assert zc.main(["--dir", str(d), "keygen", "bigz"]) == 0
    capsys.readouterr()
    assert zc.main(["--dir", str(d), "register-key", "atlas", ident.hex(),
                    "--sig", _b64(forged_sig)]) == 2
    assert "atlas" not in json.loads((d / "board.json").read_text())["keys"]

    # a normal key still verifies
    seed = _seed_from_file("bigz")
    pub = zc.ed_public(seed)
    sig = zc.ed_sign(seed, b"msg")
    assert zc.ed_verify(pub, b"msg", sig)


def test_flag_verify_lock_prevents_duplicate_audit_lines(zcenv, monkeypatch):
    d, clock = zcenv
    monkeypatch.setenv("ZC_BOT", "sentinel")
    assert zc.main(["--dir", str(d), "event", "unsigned"]) == 0
    results, counts = zc._verify_counts(d)
    assert counts == {"signed-ok": 0, "unsigned": 1, "BAD-SIG": 0}
    barrier = threading.Barrier(6)
    errors = []

    def run():
        try:
            barrier.wait(timeout=5)
            zc._flag_verify(d, results, counts)
        except Exception as e:  # pragma: no cover - failure path
            errors.append(e)

    ts = [threading.Thread(target=run) for _ in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
    audit = [e for e in jl(d / "timeline.jsonl") if e.get("kind") == "verify"]
    assert len(audit) == 1
