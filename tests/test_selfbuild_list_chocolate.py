"""``megacook selfbuild list`` / ``show``: bounded request views.

`status` dumps every job unbounded and there is no per-job detail view, so an
operator with a long-lived state dir cannot answer "what ran recently?" or
"why did this one park?" without reading checkpoint JSON by hand.  These tests
pin the new read-only views: newest-first bounded list, allowlisted detail,
text + --json, clean errors, and no secret leakage from checkpoint fields
that were never meant for display.
"""
import json

import pytest

from megacook.selfbuild import cli

HOME_SOMEONE = "/" + "home/someone"
SECRET = "supersecretvalue123"


def _make(state, request, *, created="2027-01-01T00:00:00Z",
          updated="2027-01-01T01:00:00Z", **fields):
    store = cli.store_for(state)
    job = store.create(request, repo="/r", base="main", base_branch="main",
                       now=created)
    job.update(fields)
    store.save(job, now=updated)
    return job


def _rich_job(state):
    return _make(
        state, f"Add a --json flag. token={SECRET}",
        created="2027-01-01T00:00:00Z", updated="2027-01-02T03:04:05Z",
        status="parked", stage="gated", rounds=2, max_rounds=3,
        branch="selfbuild/sb-rich", base_commit="a" * 40,
        commit="b" * 40, pushed=True,
        pr_url="https://github.com/o/r/pull/9",
        parked_reason=f"gate failed: secgate password={SECRET}",
        result={"status": "parked", "reason": "gate failed",
                "api_key": SECRET},
        changed_files=["megacook/stats.py", "tests/test_stats.py"],
        tests={"ok": True, "rc": 0, "round": 2},
        gates={"tests": {"ok": True, "rc": 0},
               "secgate": {"ok": False, "rc": 20, "verdict": "block",
                           "output": f"leak {SECRET}", "tree": "c" * 40}},
        attempts=[{"round": 1, "model": "opencode/big-pickle", "ok": True,
                   "seconds": 12.5, "tests_rc": 1, "rate_limited": False,
                   "tokens": {"input": 100, "output": 40},
                   "changed": ["megacook/stats.py"],
                   "failure": "1 failed", "error": None,
                   "prompt": SECRET}],
        events=[{"ts": "2027-01-01T00:01:00Z", "kind": "round_start",
                 "round": 1},
                {"ts": "2027-01-01T00:02:00Z", "kind": "parked",
                 "reason": "gate failed", "env": {"KEY": SECRET}}],
        # Fields that must never be displayed:
        api_key=SECRET, worktree=HOME_SOMEONE + "/state/worktrees/x",
        request_file=HOME_SOMEONE + "/state/parked/x.request",
        last_failure_tail=f"boom {SECRET}",
    )


# --------------------------------------------------------------------- list

def test_list_is_newest_first_and_bounded_by_default(tmp_path, capsys):
    state = tmp_path / "state"
    ids = []
    for i in range(25):
        job = _make(state, f"Request number {i}",
                    created=f"2027-01-01T00:{i:02d}:00Z",
                    updated=f"2027-01-01T01:{i:02d}:00Z",
                    status="done", stage="done", rounds=1,
                    result={"status": "done"})
        ids.append(job["id"])

    rc = cli.main(["list", "--state", str(state)])
    assert rc == 0
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if "sb-" in line]
    assert len(lines) == 20                      # default bound
    assert "showing 20 of 25" in out
    shown = [next(jid for jid in ids if jid in line) for line in lines]
    assert shown == list(reversed(ids[5:]))      # newest first, oldest cut
    newest = lines[0]
    for fragment in ("done", "stage=done", "rounds=1", "result=done",
                     "updated=2027-01-01T01:24:00Z", "Request number 24"):
        assert fragment in newest


def test_list_json_envelope_and_summary_fields(tmp_path, capsys):
    state = tmp_path / "state"
    old = _make(state, "Old request", updated="2027-01-01T01:00:00Z",
                status="active", stage="prepared", rounds=0)
    new = _make(state, "New request", updated="2027-01-03T01:00:00Z",
                status="parked", stage="built", rounds=3,
                result={"status": "parked", "reason": "stuck"})

    rc = cli.main(["list", "--state", str(state), "--limit", "1", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["state"] == str(state)
    assert payload["limit"] == 1
    assert payload["count"] == 1 and payload["total"] == 2
    assert payload["truncated"] is True
    (row,) = payload["jobs"]
    assert row == {"id": new["id"], "status": "parked", "stage": "built",
                   "result": "parked", "rounds": 3,
                   "updated_at": "2027-01-03T01:00:00Z",
                   "title": "New request"}
    assert old["id"] not in json.dumps(payload)


def test_list_json_active_job_has_no_result(tmp_path, capsys):
    state = tmp_path / "state"
    _make(state, "Still going")
    assert cli.main(["list", "--state", str(state), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["truncated"] is False
    assert payload["jobs"][0]["result"] is None
    assert payload["jobs"][0]["status"] == "active"


@pytest.mark.parametrize("limit", ["0", "-1", "201", "100000", "abc", "2.5"])
def test_list_rejects_bad_limit_without_traceback(tmp_path, capsys, limit):
    with pytest.raises(SystemExit) as exc:
        cli.main(["list", "--state", str(tmp_path / "state"),
                  "--limit", limit])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and "--limit" in err


@pytest.mark.parametrize("limit", ["1", "200"])
def test_list_accepts_limit_boundaries(tmp_path, capsys, limit):
    state = tmp_path / "state"
    _make(state, "Only request")
    assert cli.main(["list", "--state", str(state),
                     "--limit", limit]) == 0
    assert "showing 1 of 1" in capsys.readouterr().out


def test_list_empty_state_text_and_json(tmp_path, capsys):
    state = tmp_path / "state"
    assert cli.main(["list", "--state", str(state)]) == 0
    out = capsys.readouterr().out
    assert "showing 0 of 0" in out and "(no jobs)" in out
    assert cli.main(["list", "--state", str(state), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["jobs"] == [] and payload["total"] == 0


def test_list_title_is_one_line_and_redacted(tmp_path, capsys):
    state = tmp_path / "state"
    _make(state, "Innocent request",
          title=f"hello\nworld token={SECRET} " + "x" * 500)
    assert cli.main(["list", "--state", str(state)]) == 0
    out = capsys.readouterr().out
    assert SECRET not in out and "[redacted]" in out
    job_lines = [line for line in out.splitlines() if "sb-" in line]
    assert len(job_lines) == 1 and len(job_lines[0]) < 300


# --------------------------------------------------------------------- show

def test_show_text_detail(tmp_path, capsys):
    state = tmp_path / "state"
    job = _rich_job(state)
    assert cli.main(["show", job["id"], "--state", str(state)]) == 0
    out = capsys.readouterr().out
    for fragment in (
            job["id"], "parked", "stage=gated", "rounds=2",
            "created_at: 2027-01-01T00:00:00Z",
            "updated_at: 2027-01-02T03:04:05Z",
            "branch: selfbuild/sb-rich", "commit: " + "b" * 40,
            "pr_url: https://github.com/o/r/pull/9",
            "Add a --json flag", "parked_reason: gate failed",
            "result: status=parked",
            "megacook/stats.py", "tests/test_stats.py",
            "tests: ok=True rc=0 round=2",
            "secgate", "verdict=block",
            "round=1", "opencode/big-pickle",
            "round_start", "parked"):
        assert fragment in out, fragment
    assert SECRET not in out
    assert HOME_SOMEONE not in out


def test_show_json_detail_is_allowlisted(tmp_path, capsys):
    state = tmp_path / "state"
    job = _rich_job(state)
    assert cli.main(["show", job["id"], "--state", str(state),
                     "--json"]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["id"] == job["id"]
    assert payload["status"] == "parked" and payload["stage"] == "gated"
    assert payload["created_at"] == "2027-01-01T00:00:00Z"
    assert payload["updated_at"] == "2027-01-02T03:04:05Z"
    assert payload["branch"] == "selfbuild/sb-rich"
    assert payload["commit"] == "b" * 40 and payload["pushed"] is True
    assert payload["pr_url"] == "https://github.com/o/r/pull/9"
    assert "[redacted]" in payload["request"]
    assert payload["result"] == {"status": "parked", "reason": "gate failed"}
    assert "[redacted]" in payload["parked_reason"]
    assert payload["changed_files"] == ["megacook/stats.py",
                                         "tests/test_stats.py"]
    assert payload["tests"] == {"ok": True, "rc": 0, "round": 2}
    assert payload["gates"]["secgate"]["verdict"] == "block"
    assert "output" not in payload["gates"]["secgate"]
    assert "tree" not in payload["gates"]["secgate"]
    (attempt,) = payload["attempts"]
    assert attempt["model"] == "opencode/big-pickle"
    assert attempt["tokens"] == {"input": 100, "output": 40}
    assert "prompt" not in attempt
    assert payload["events"][-1]["kind"] == "parked"
    assert "env" not in payload["events"][-1]
    for leaked in (SECRET, "api_key", "worktree", "request_file",
                   "last_failure_tail", HOME_SOMEONE):
        assert leaked not in out


def test_show_unknown_id_is_clean_error(tmp_path, capsys):
    state = tmp_path / "state"
    _make(state, "Some request")
    for extra in ([], ["--json"]):
        rc = cli.main(["show", "sb-0123456789", "--state", str(state),
                       *extra])
        captured = capsys.readouterr()
        assert rc == cli.EXIT_ERROR
        assert captured.out == ""
        assert "sb-0123456789" in captured.err
        assert "Traceback" not in captured.err


@pytest.mark.parametrize("bad", [
    "../etc/passwd", "../../secret", "sb-XYZ", "SB-0123456789",
    "sb-123", "sb-01234567890", "sb-0123456789;rm -rf /", "",
    "sb-012345678g", "x" * 500,
])
def test_show_malformed_id_is_clean_error(tmp_path, capsys, bad):
    state = tmp_path / "state"
    _make(state, "Some request")
    rc = cli.main(["show", bad, "--state", str(state)])
    captured = capsys.readouterr()
    assert rc == cli.EXIT_ERROR
    assert captured.out == ""
    assert "Traceback" not in captured.err
    assert len(captured.err) < 300


def test_show_corrupt_checkpoint_is_clean_error(tmp_path, capsys):
    state = tmp_path / "state"
    jobs = state / "jobs"
    jobs.mkdir(parents=True)
    (jobs / "sb-0123456789.json").write_text("{not json", encoding="utf-8")
    (jobs / "sb-abcdef0123.json").write_text(
        json.dumps({"id": "sb-abcdef0123", "stage": "bogus"}),
        encoding="utf-8")
    for jid in ("sb-0123456789", "sb-abcdef0123"):
        rc = cli.main(["show", jid, "--state", str(state)])
        captured = capsys.readouterr()
        assert rc == cli.EXIT_ERROR
        assert captured.out == "" and "Traceback" not in captured.err


def test_show_output_is_bounded_for_huge_checkpoint(tmp_path, capsys):
    state = tmp_path / "state"
    huge_events = [{"ts": "2027-01-01T00:00:00Z", "kind": "round_failed",
                    "error": "e" * 100,
                    "files": [f"f{j}.py" for j in range(20)]}
                   for _ in range(5000)]
    job = _make(state, "Big request", status="done", stage="done")
    # save() bounds checkpoint size; hand-write the checkpoint so the
    # view itself (not the writer) is what bounds a huge/hand-edited file.
    path = state / "jobs" / f"{job['id']}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(
        request="Big request " + "y" * 100_000, rounds=999,
        changed_files=[f"dir/file_{i}.py" for i in range(5000)],
        attempts=[{"round": i, "model": "m" * 500, "ok": False,
                   "error": "e" * 100,
                   "changed": [f"f{j}.py" for j in range(20)]}
                  for i in range(500)],
        events=huge_events,
        gates={f"gate{i}": {"ok": True, "rc": 0, "error": "e" * 100}
               for i in range(500)},
    )
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["show", job["id"], "--state", str(state),
                     "--json"]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert len(payload["request"]) <= 1100
    assert len(payload["changed_files"]) <= 50
    assert payload["changed_files_total"] == 5000
    assert payload["changed_files_truncated"] is True
    assert len(payload["attempts"]) <= 10
    assert payload["attempts_total"] == 500
    assert payload["attempts_truncated"] is True
    assert len(payload["events"]) <= 30
    assert payload["events_total"] == 5000
    assert payload["events_truncated"] is True
    assert len(payload["gates"]) <= 10
    assert len(out) < 70_000

    assert cli.main(["show", job["id"], "--state", str(state)]) == 0
    assert len(capsys.readouterr().out) < 70_000


def test_list_and_show_survive_unusable_state_path(tmp_path, capsys):
    state = tmp_path / "state-file"
    state.write_text("not a directory", encoding="utf-8")
    for argv in (["list", "--state", str(state)],
                 ["show", "sb-0123456789", "--state", str(state)]):
        rc = cli.main(argv)
        captured = capsys.readouterr()
        assert rc == cli.EXIT_ERROR
        assert captured.out == "" and "Traceback" not in captured.err


def test_parser_advertises_list_and_show():
    help_text = cli.build_parser().format_help()
    assert "list" in help_text and "show" in help_text
