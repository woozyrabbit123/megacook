"""Behavioural coverage for the jarvis-consult CLI (no browser, no network)."""
import json

import pytest

from megacook.consult import AUTO_PRIORITY, SURFACES
from megacook.consult import cli, ledger
from megacook.consult.errors import TransportError
from megacook.consult.ratelimit import RateLimiter


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    # Never let a CLI path fall back to the real ~/.hermes state directory.
    monkeypatch.setenv("JARVIS_CONSULT_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("JARVIS_CONSULT_LEDGER", str(tmp_path / "env-ledger.jsonl"))


def _row(cid, *, result="unresolved", surfaces=(("grok", "propose"), ("claude", "attack")),
         verified=False, changed=(), hit_for=()):
    return {
        "id": cid, "question": f"q-{cid}", "item": "item-1",
        "surfaces": [{"name": name, "role": role} for name, role in surfaces],
        "rounds": 1, "result": result, "changed": list(changed),
        "hit_for": list(hit_for), "verified": verified, "note": "note",
    }


def test_cli_seats_live_states_and_cdp_error_human_output(tmp_path, capsys, monkeypatch):
    class FakeDriver:
        def probe(self):
            return {
                "gemini": {"composer": True, "challenge": False, "url": "https://gemini.example/",
                           "title": "Gemini"},
                "chatgpt": {"composer": True, "challenge": True, "url": "https://chatgpt.com/",
                            "title": "ChatGPT"},
                "claude": {"composer": False, "challenge": False, "url": "https://claude.ai/",
                           "title": "Claude"},
            }

    monkeypatch.setattr(cli, "CDPDriver", FakeDriver)
    rc = cli.main(["--home", str(tmp_path), "seats"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "CDP:" not in out
    lines = {line.split()[0]: line for line in out.splitlines() if line.strip()}
    assert "ready" in lines["gemini"]
    assert "challenge-wall" in lines["chatgpt"]
    assert "no-composer" in lines["claude"]
    assert "not-open" in lines["grok"]
    assert set(lines) >= set(SURFACES)
    assert "auto seat order: " + " > ".join(AUTO_PRIORITY) in out

    class NoCDP:
        def probe(self):
            raise TransportError("cannot reach browser CDP at http://127.0.0.1:9")

    monkeypatch.setattr(cli, "CDPDriver", NoCDP)
    rc = cli.main(["--home", str(tmp_path), "seats"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "CDP: cannot reach browser CDP at http://127.0.0.1:9" in out
    assert "cdp-unreachable" in out


def test_cli_run_json_and_human_output(tmp_path, capsys, monkeypatch):
    calls = []
    run = {
        "id": "c1", "item": "item-1", "rounds": 2, "pack_chars": 123, "run_dir": "/tmp/run-c1",
        "seats": [{"role": "propose", "name": "grok"}, {"role": "attack", "name": "claude"}],
        "plan": [{"prompt_chars": 50, "marker": "M1", "prompt": "P1"},
                 {"prompt_chars": 60, "marker": "M2", "prompt": "P2"}],
        "rate_checks": {"grok": {"allowed": True, "reason": ""},
                        "claude": {"allowed": True, "reason": ""}},
        "results": [
            {"role": "propose", "surface": "grok", "status": "answered", "text": "answer text",
             "screenshot": {"path": "/tmp/s.png"}, "detail": "fine"},
            {"role": "attack", "surface": "claude", "status": "not-sent", "text": ""},
        ],
    }

    def fake_run_consult(**kwargs):
        calls.append(kwargs)
        return run

    monkeypatch.setattr(cli, "run_consult", fake_run_consult)
    rc = cli.main(["--home", str(tmp_path), "run", "--question", "why?", "--context", "a.py",
                   "--item", "item-1", "--seats", "propose:grok,attack:claude", "--id", "c1",
                   "--max-chars", "500", "--answer-timeout", "9", "--poll", "0.5",
                   "--rounds", "2", "--screens-dir", str(tmp_path / "shots"), "--json"])
    out = capsys.readouterr().out
    assert rc == 0 and json.loads(out) == run
    sent = calls[-1]
    assert sent["question"] == "why?"
    assert sent["context_files"] == ["a.py"]
    assert sent["seats"] == "propose:grok,attack:claude"
    assert sent["item"] == "item-1"
    assert sent["consult_id"] == "c1"
    assert sent["home"] == tmp_path
    assert sent["max_chars"] == 500
    assert sent["answer_timeout"] == 9.0 and sent["poll"] == 0.5
    assert sent["rounds"] == 2
    assert sent["screens_dir"] == str(tmp_path / "shots")
    assert sent["dry_run"] is False
    assert sent["ledger_path"] == tmp_path / "jarvis-consult.jsonl"

    rc = cli.main(["--home", str(tmp_path), "run", "--question", "why?", "--seats",
                   "propose:grok,attack:claude", "--id", "c1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "consult c1  item=item-1  rounds=2  pack=123 chars" in out
    assert "run dir: /tmp/run-c1" in out
    assert "screen=/tmp/s.png (fine)" in out
    assert "===== PROPOSE / grok (answered) =====" in out
    assert "answer text" in out
    assert "ATTACK / claude" not in out
    assert f"ledger: {tmp_path / 'jarvis-consult.jsonl'} row c1" in out
    assert "record: jarvis-consult log record c1 --result verified-change" in out


def test_cli_run_dry_run_limited_seat_is_flagged(tmp_path, capsys):
    RateLimiter(home=tmp_path).record("grok")
    rc = cli.main(["--home", str(tmp_path), "run", "--question", "why?", "--seats",
                   "propose:grok,attack:claude", "--id", "limited-1", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "DRY RUN limited-1: nothing sent" in out
    assert "LIMITED (" in out and "min gap" in out.lower()
    assert "limit=ok" in out


def test_cli_read_text_failures_question_and_hook_files(tmp_path, capsys):
    missing = tmp_path / "nope.txt"
    rc = cli.main(["--home", str(tmp_path), "run", "--question-file", str(missing), "--dry-run"])
    assert rc == 2
    assert "cannot read question file" in capsys.readouterr().err

    rc = cli.main(["--home", str(tmp_path), "hook", "before-done",
                   "--claim-file", str(missing), "--json"])
    assert rc == 2
    assert "cannot read claim file" in capsys.readouterr().err


def test_cli_hook_dispatches_stuck_pr_review_nightly_and_prints_run(tmp_path, capsys, monkeypatch):
    calls = []
    result = {"hook": "before-done", "due": True, "ran": True, "reason": "shown",
              "run": {"id": "r1", "run_dir": "/tmp/r1",
                      "results": [{"role": "propose", "surface": "grok", "status": "answered"}]}}

    def fake_dispatch(kind, *, params, home, dry_run):
        calls.append({"kind": kind, "params": params, "home": home, "dry_run": dry_run})
        return result

    monkeypatch.setattr(cli.hooks, "dispatch_hook", fake_dispatch)

    rc = cli.main(["--home", str(tmp_path), "hook", "stuck",
                   "--first-failure", "2026-12-30T20:00:00Z", "--attempts", "2",
                   "--question", "help", "--context", "a.py", "--item", "item-1",
                   "--key", "k1", "--seats", "propose:grok,attack:claude", "--json"])
    assert rc == 0 and json.loads(capsys.readouterr().out) == result
    c = calls[-1]
    assert c["kind"] == "stuck" and c["home"] == tmp_path and c["dry_run"] is True
    assert c["params"] == {
        "seats": "propose:grok,attack:claude",
        "first_failure": "2026-12-30T20:00:00Z", "attempts": 2,
        "question": "help", "context_files": ["a.py"], "item": "item-1", "stuck_key": "k1",
    }

    collected = []

    def fake_collect(repo, pr):
        collected.append((repo, pr))
        return {"head_sha": "abc123", "state": "OPEN", "draft": False,
                "title": "T", "body": "B", "diff": "D", "url": "https://example.invalid/pr/7"}

    monkeypatch.setattr(cli.hooks, "collect_pr", fake_collect)
    rc = cli.main(["--home", str(tmp_path), "hook", "pr-review",
                   "--repo", "o/r", "--pr", "7", "--json"])
    assert rc == 0 and json.loads(capsys.readouterr().out) == result
    assert collected == [("o/r", 7)]
    c = calls[-1]
    assert c["kind"] == "pr-review"
    assert c["params"]["repo"] == "o/r" and c["params"]["pr_number"] == 7
    assert c["params"]["head_sha"] == "abc123"
    assert c["params"]["title"] == "T" and c["params"]["diff"] == "D"
    assert c["params"]["url"] == "https://example.invalid/pr/7"

    rc = cli.main(["--home", str(tmp_path), "hook", "nightly",
                   "--queue", str(tmp_path / "q.jsonl"), "--json"])
    assert rc == 0 and json.loads(capsys.readouterr().out) == result
    assert calls[-1]["kind"] == "nightly"
    assert calls[-1]["params"] == {"seats": None, "queue": str(tmp_path / "q.jsonl")}

    rc = cli.main(["--home", str(tmp_path), "hook", "nightly", "--json"])
    assert rc == 0 and json.loads(capsys.readouterr().out) == result
    assert calls[-1]["params"] == {"seats": None}

    claim = tmp_path / "claim.txt"
    claim.write_text("it is done", encoding="utf-8")
    evidence = tmp_path / "evidence.txt"
    evidence.write_text("test output", encoding="utf-8")
    rc = cli.main(["--home", str(tmp_path), "hook", "before-done",
                   "--claim-file", str(claim), "--evidence", str(evidence),
                   "--item", "item-1", "--json"])
    assert rc == 0 and json.loads(capsys.readouterr().out) == result
    assert calls[-1]["params"]["claim"] == "it is done"
    assert calls[-1]["params"]["evidence"] == "test output"
    assert calls[-1]["params"]["item"] == "item-1"

    rc = cli.main(["--home", str(tmp_path), "hook", "before-done",
                   "--claim", "it works", "--run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert calls[-1]["dry_run"] is False
    assert "hook before-done: due=True ran=True reason=shown" in out
    assert "consult r1 run dir: /tmp/r1" in out
    assert "propose" in out and "grok" in out and "answered" in out


def test_cli_log_record_show_tail_and_validation(tmp_path, capsys):
    home = tmp_path / "home"
    home.mkdir()
    ledger_file = home / "jarvis-consult.jsonl"
    ledger.append_row(_row("c1"), path=ledger_file)
    ledger.append_row(_row("c2"), path=ledger_file)

    rc = cli.main(["--home", str(home), "log", "record", "c1"])
    assert rc == 2
    assert "--result is required for log record" in capsys.readouterr().err

    rc = cli.main(["--home", str(home), "log", "record", "c1", "--result", "unresolved",
                   "--unverified", "--note", "checked"])
    row = json.loads(capsys.readouterr().out)
    assert rc == 0 and row["id"] == "c1"
    assert row["verified"] is False and row["result"] == "unresolved" and row["note"] == "checked"

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--home", str(home), "log", "record", "c1", "--result", "unresolved",
                  "--verified", "--unverified"])
    assert excinfo.value.code == 2
    assert "mutually exclusive" in capsys.readouterr().err

    rc = cli.main(["--home", str(home), "log", "record", "missing", "--result", "unresolved"])
    assert rc == 2 and "no consult with id 'missing'" in capsys.readouterr().err

    rc = cli.main(["--home", str(home), "log", "show", "c1"])
    shown = json.loads(capsys.readouterr().out)
    assert rc == 0 and shown["id"] == "c1" and shown["note"] == "checked"

    rc = cli.main(["--home", str(home), "log", "show", "missing"])
    assert rc == 2
    assert "no consult with id 'missing'" in capsys.readouterr().err

    rc = cli.main(["--home", str(home), "log", "tail", "-n", "1"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert rc == 0 and [r["id"] for r in lines] == ["c2"]

    rc = cli.main(["--home", str(home), "log", "tail"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert rc == 0 and [r["id"] for r in lines] == ["c1", "c2"]

    # No --home: the ledger path falls back to $JARVIS_CONSULT_LEDGER.
    env_ledger = tmp_path / "env-ledger.jsonl"
    ledger.append_row(_row("env1"), path=env_ledger)
    rc = cli.main(["log", "tail", "-n", "1"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert rc == 0 and [r["id"] for r in lines] == ["env1"]


def test_cli_hitrate_json_human_empty_and_limits_human(tmp_path, capsys):
    home = tmp_path / "hr"
    home.mkdir()
    ledger_file = home / "jarvis-consult.jsonl"
    ledger.append_row(_row("h1", result="verified-change", verified=True,
                           changed=["a.py"], hit_for=["grok"]), path=ledger_file)
    ledger.append_row(_row("h2"), path=ledger_file)

    rc = cli.main(["--home", str(home), "hitrate", "--json"])
    info = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert info["consults"] == 2 and info["hits"] == 1
    assert info["per_surface"]["grok"] == {"consults": 2, "hits": 1, "rate": 0.5}
    assert info["per_surface"]["claude"] == {"consults": 2, "hits": 0, "rate": 0.0}
    assert info["best_win"] == ["a.py"]

    rc = cli.main(["--home", str(home), "hitrate"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "consults: 2   verified hits: 1" in out
    assert "results: verified-change=1, verified-proposal=0, rejected=0, unresolved=1" in out
    assert "grok" in out and "50.0%" in out
    assert "best win: a.py" in out

    empty = tmp_path / "empty"
    empty.mkdir()
    rc = cli.main(["--home", str(empty), "hitrate"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "consults: 0   verified hits: 0" in out
    assert "best win: none" in out

    lim = tmp_path / "lim"
    lim.mkdir()
    RateLimiter(home=lim).record("grok")
    rc = cli.main(["--home", str(lim), "limits", "grok"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "surface" in out and "reason" in out
    assert "grok" in out and "False" in out and "min gap" in out.lower()

    rc = cli.main(["--home", str(tmp_path / "fresh"), "limits", "grok"])
    out = capsys.readouterr().out
    assert rc == 0 and "grok" in out and "True" in out


def test_cli_check_missing_oversized_and_many_findings(tmp_path, capsys):
    missing = tmp_path / "missing.py"
    rc = cli.main(["check", str(missing)])
    err = capsys.readouterr().err
    assert rc == 3 and "FAIL" in err and "cannot read file" in err

    big = tmp_path / "big.txt"
    big.write_text("abcdef", encoding="utf-8")
    rc = cli.main(["check", str(big), "--max-chars", "3"])
    out = capsys.readouterr().out
    assert rc == 3 and "6 chars over the 3-char limit" in out

    clean = tmp_path / "clean.txt"
    clean.write_text("nothing secret\n", encoding="utf-8")
    rc = cli.main(["check", str(clean), "--max-chars", "100"])
    out = capsys.readouterr().out
    assert rc == 0 and "PASS" in out and "no hard-limit findings" in out

    many = tmp_path / "many.txt"
    many.write_text("\n".join("password = hunter2" for _ in range(8)) + "\n",
                    encoding="utf-8")
    rc = cli.main(["check", str(many)])
    out = capsys.readouterr().out
    assert rc == 3
    assert "credential-assignment" in out and "(+3 more)" in out


def test_cli_keyboard_interrupt_returns_130(tmp_path, capsys, monkeypatch):
    good = tmp_path / "good.txt"
    good.write_text("nothing secret\n", encoding="utf-8")

    def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "cmd_check", interrupted)
    rc = cli.main(["check", str(good)])
    assert rc == 130
    assert "jarvis-consult: interrupted" in capsys.readouterr().err


def test_cli_default_home_and_ledger_path(tmp_path, capsys, monkeypatch):
    # With neither --home nor env, helpers fall back to ~/.hermes paths; isolate HOME.
    monkeypatch.delenv("JARVIS_CONSULT_HOME", raising=False)
    monkeypatch.delenv("JARVIS_CONSULT_LEDGER", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    rc = cli.main(["limits", "grok", "--json"])
    rows = json.loads(capsys.readouterr().out)
    assert rc == 0 and rows[0]["surface"] == "grok" and rows[0]["allowed"] is True
    rc = cli.main(["hitrate", "--json"])
    info = json.loads(capsys.readouterr().out)
    assert rc == 0 and info["consults"] == 0
