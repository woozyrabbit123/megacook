"""Programmatic, evidence-based verifiers for the council scoreboard tasks.

Every verifier takes (task, answer) and returns:

    {
      "ok": bool,            # the verifier itself ran
      "error": str | None,
      "score": float,        # survived claims / total claims, 0..1
      "passed": bool,        # score == 1.0
      "claims": [{"claim": str, "survived": bool, "evidence": str}, ...],
      "evidence_summary": str,
    }

The evidence is real: Node test output (b01), executed function behaviour
(b02), the live config validator (d01), the live router ranking code (r01),
and anchors re-checked in the source document (r02). Nothing here asks a
model for an opinion.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from . import common


class VerifyError(RuntimeError):
    """The grader could not run (never silently scored as a failed answer)."""


# Every datetime-representable epoch (0001-01-01..9999-12-31 UTC). Candidate
# window bounds outside it cannot be formatted or compared safely.
_EPOCH_MIN = -62135596800
_EPOCH_MAX = 253402300799


def _finite_float(value):
    """float(value) for a finite, non-bool numeric answer, else None.

    Answers are untrusted JSON: float(10**400) raises OverflowError and
    float("1e999") is inf. Both must fail the claim, never crash the
    grader (ok=False refuses the whole scoreboard row). Numeric strings
    keep working, as they did via the bare float() call.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _valid_epoch(value):
    """True for a non-bool int/float epoch inside the datetime range.

    Bounds are compared before any float conversion, so a huge int
    (10**400, or 10**5000 computed by candidate code) is rejected by
    exact integer comparison; the value is never repr'd. NaN fails the
    chained comparison, inf falls outside the range.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return _EPOCH_MIN <= value <= _EPOCH_MAX


# Artifacts an untrusted answer must never be able to change while it is graded.
PROTECTED_PATHS = (
    common.SCOREBOARD,
    common.COUNCIL_DIR / "rollup.json",
    common.COUNCIL_DIR / "rollup.md",
)


def protected_paths(extra=()):
    """PROTECTED_PATHS plus caller-supplied artifacts (e.g. --out)."""
    out = []
    seen = set()
    for p in tuple(PROTECTED_PATHS) + tuple(extra or ()):
        if p is None:
            continue
        p = Path(p)
        if str(p) not in seen:
            seen.add(str(p))
            out.append(p)
    return tuple(out)


def snapshot_protected(paths=None, extra=()):
    """Capture the bytes of scoreboard/rollup files before running an answer."""
    snap = {}
    for p in (protected_paths(extra) if paths is None else paths):
        p = Path(p)
        try:
            snap[str(p)] = p.read_bytes()
        except FileNotFoundError:
            snap[str(p)] = None
    return snap


def check_protected(snapshot):
    """Restore and report any protected artifact changed since the snapshot."""
    changed = []
    for raw, original in snapshot.items():
        p = Path(raw)
        current = p.read_bytes() if p.exists() else None
        if current != original:
            changed.append(raw)
            if original is None:
                try:
                    p.unlink()
                except OSError:
                    pass
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(original)
    if changed:
        raise VerifyError("untrusted answer modified protected artifact(s), restored: "
                          + ", ".join(changed))


def _scrubbed_env(home, extra=None, path_extra=None):
    """Minimal environment for subprocesses that run untrusted model code.

    Built from scratch so provider keys (or any other parent secret) are never
    inherited. HOME/TMPDIR point at a throwaway directory and cwd is the caller's
    minimal temp dir; no PYTHONPATH or user site is visible.
    """
    path = "/usr/local/bin:/usr/bin:/bin"
    if path_extra:
        path = os.pathsep.join([str(path_extra), path])
    env = {
        "PATH": path,
        "HOME": str(home),
        "TMPDIR": str(home),
        "TEMP": str(home),
        "TMP": str(home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for k, v in (extra or {}).items():
        env[str(k)] = str(v)
    return env


# --------------------------------------------------------------------------
# sandboxed execution of untrusted answer code

_SANDBOX_RO_DIRS = ("/usr", "/bin", "/lib", "/lib64")
_SANDBOX_WORKDIR = "/work"


def _find_bwrap():
    """Path to bubblewrap, or None when unavailable (callers fail closed)."""
    return shutil.which("bwrap")


def _sandbox_executable(argv, args):
    """Bind an executable living outside /usr,/bin,/lib into the sandbox.

    Only the single resolved binary is bind-mounted, never its parent
    directory, so a binary stored under $HOME does not expose $HOME.
    """
    src = Path(argv[0]).resolve()
    src_s = str(src)
    if any(src_s == d or src_s.startswith(d + "/") for d in _SANDBOX_RO_DIRS):
        return list(argv), args
    dest = f"/council-bin/{Path(argv[0]).name}"
    args += ["--ro-bind", src_s, dest]
    return [dest] + list(argv[1:]), args


def _sandbox_argv(host_root, argv, sandbox_cwd, env_home):
    """Build a bubblewrap command that exposes only system dirs + workdir.

    The network, PID, IPC, UTS, cgroup and user namespaces are unshared; the
    host home directory is absent (only an empty /home directory exists) so
    /home/<user>/.hermes/.env and the council repo's secrets are unreachable.
    """
    bwrap = _find_bwrap()
    if not bwrap:
        raise VerifyError(
            "sandbox unavailable: bubblewrap (bwrap) not found; refusing to "
            "execute untrusted answer code without real isolation")
    args = [bwrap, "--unshare-all", "--die-with-parent", "--new-session"]
    for d in _SANDBOX_RO_DIRS:
        if Path(d).exists():
            args += ["--ro-bind", d, d]
    if Path("/etc/ld.so.cache").exists():
        args += ["--dir", "/etc", "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
    args += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
             "--dir", "/home", "--dir", "/council-bin"]
    child_argv, args = _sandbox_executable(argv, args)
    args += ["--bind", str(host_root), _SANDBOX_WORKDIR,
             "--chdir", sandbox_cwd,
             "--setenv", "HOME", env_home,
             "--setenv", "TMPDIR", env_home]
    return args + child_argv


def _run_sandboxed(host_root, argv, *, sandbox_cwd=_SANDBOX_WORKDIR, env=None, timeout=30):
    """Run argv inside bwrap; any sandbox-creation failure raises VerifyError."""
    cmd = _sandbox_argv(host_root, argv, sandbox_cwd=sandbox_cwd,
                        env_home=env["HOME"] if env else "/work/home")
    proc = subprocess.run(cmd, cwd=str(host_root), env=env, capture_output=True,
                          text=True, timeout=timeout)
    # bubblewrap reports setup/exec failures with its own "bwrap:" prefix on
    # stderr. Never score those as a wrong answer: refuse to grade instead.
    if (proc.stderr or "").lstrip().startswith("bwrap:"):
        raise VerifyError("sandbox failed to start: " + proc.stderr.strip()[:400])
    return proc


def _sandbox_python():
    """Stdlib interpreter visible inside the sandbox (system python preferred)."""
    if Path("/usr/bin/python3").exists():
        return "/usr/bin/python3"
    return sys.executable


# --------------------------------------------------------------------------
# single-line edit (b01, b02)


def apply_line_edit(lines, line_no, old, new):
    """Apply one-line repair. Returns (new_lines, info). Raises ValueError."""
    lines = [ln.rstrip("\n") for ln in lines]
    if not isinstance(line_no, int) or isinstance(line_no, bool) or not (1 <= line_no <= len(lines)):
        raise ValueError(f"line {line_no!r} is outside 1..{len(lines)}")
    if not isinstance(new, str) or not new.strip():
        raise ValueError("'new' must be a non-empty string")

    old_s = old.strip() if isinstance(old, str) else ""
    target = line_no - 1
    matched = "line_number"
    if old_s:
        if lines[target].strip() != old_s:
            hits = [i for i, ln in enumerate(lines) if ln.strip() == old_s]
            if len(hits) == 1:
                target = hits[0]
                matched = "old_text"
            else:
                raise ValueError(
                    f"line {line_no} is {lines[target].strip()!r}, which does not match "
                    f"the supplied 'old' text, and 'old' matches {len(hits)} line(s) in the file")
    repl = new.rstrip("\n").rstrip()
    orig_ws = lines[target][: len(lines[target]) - len(lines[target].lstrip())]
    if repl and orig_ws and not repl[0].isspace():
        repl = orig_ws + repl
    out = list(lines)
    out[target] = repl
    return out, {"target_index": target, "line_number": target + 1, "matched_by": matched}


def _tap_summary(stdout):
    """Parse node TAP output: returns (tests, ok_names, not_ok_names)."""
    tests = None
    ok, bad = [], []
    for raw in stdout.splitlines():
        line = raw.strip()
        m = re.match(r"^#\s*tests\s+(\d+)$", line)
        if m and len(m.group(1)) <= 18:
            # Candidate code can print a fake TAP count with more digits
            # than int() accepts (4300-digit limit -> ValueError). An
            # oversized count is ignored; claims never depend on it.
            tests = int(m.group(1))
        m = re.match(r"^(ok|not ok)\s+\d+\s+-\s+(.*)$", line)
        if m:
            name = m.group(2).strip()
            (ok if m.group(1) == "ok" else bad).append(name)
    return tests, ok, bad


# --------------------------------------------------------------------------
# b01: JavaScript habit-lib bug, verified by running the hidden tests


def verify_bug_js_tests(task, answer):
    p = task["verify"]["params"]
    fixture = common.REPO_ROOT / p["fixture"]
    grade = common.REPO_ROOT / p["grade_test"]
    node = shutil.which("node")
    if not node:
        raise VerifyError("node is not installed; cannot run the JS grade tests")
    if not fixture.is_dir() or not grade.is_file():
        raise VerifyError(f"missing fixture ({fixture}) or grade test ({grade})")

    with tempfile.TemporaryDirectory(prefix="council-b01-") as tmp:
        root = Path(tmp)
        (root / "home").mkdir()
        wd = root / "habit-lib"
        shutil.copytree(fixture, wd)
        src = wd / "src" / "habits.js"
        lines = src.read_text(encoding="utf-8").splitlines()
        try:
            new_lines, info = apply_line_edit(lines, answer.get("line"), answer.get("old"), answer.get("new"))
        except ValueError as e:
            claims = [{"claim": c["claim"], "survived": False, "evidence": f"edit rejected: {e}"}
                      for c in p["claims"]]
            return _result(claims, f"edit rejected: {e}")
        src.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

        # Stage the hidden grade test and its helper inside the temp root: the
        # sandbox cannot see the repo under $HOME.
        grade_rel = Path(p["grade_test"])
        staged_grade = root / grade_rel
        staged_grade.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(grade, staged_grade)
        eval_lib = common.REPO_ROOT / "eval" / "lib"
        if eval_lib.is_dir():
            shutil.copytree(eval_lib, root / "eval" / "lib")

        env = _scrubbed_env("/work/home", extra=p.get("env"))
        env["EVAL_WORKDIR"] = "/work/habit-lib"
        grade_sandbox_path = "/work/" + grade_rel.as_posix()

        # Pass the baseline test files explicitly: Node 24 rejects a directory
        # argument to ``node --test`` (MODULE_NOT_FOUND / zero tests), while
        # explicit file paths work on every Node version the CI matrix covers.
        base_files = sorted(p.relative_to(wd).as_posix()
                            for p in (wd / "tests").rglob("*.test.*") if p.is_file())
        base = _run_sandboxed(root, [node, "--test", "--test-reporter=tap", *base_files],
                              sandbox_cwd="/work/habit-lib", env=env, timeout=120)
        _bt, bok, bbad = _tap_summary(base.stdout + "\n" + base.stderr)
        baseline_ok = base.returncode == 0 and not bbad and bool(bok)

        gr = _run_sandboxed(root, [node, "--test", "--test-reporter=tap", grade_sandbox_path],
                            sandbox_cwd="/work/habit-lib", env=env, timeout=120)
        gtests, gok, gbad = _tap_summary(gr.stdout + "\n" + gr.stderr)
        passed = set(gok)

        claims = []
        for c in p["claims"]:
            names = c.get("tests") or []
            ok = bool(names) and all(n in passed for n in names) and not gbad
            detail = "ok" if ok else ("missing/failed: " + (
                ", ".join(n for n in names if n not in passed) or "test output"))
            claims.append({
                "claim": c["claim"],
                "survived": ok,
                "evidence": f"node --test {p['grade_test']}: {detail}"
                            + (f" (tap tests={gtests})" if gtests is not None else ""),
            })
        base_claim_ok = baseline_ok
        claims.append({
            "claim": p["baseline_claim"],
            "survived": base_claim_ok,
            "evidence": f"node --test {len(base_files)} baseline test file(s): exit={base.returncode}, ok={len(bok)}, failed={len(bbad)}",
        })
        summary = (f"edited line {info['line_number']} ({info['matched_by']}); "
                   f"grade passed {len(gok)}/{gtests if gtests is not None else '?'}, "
                   f"baseline {'green' if baseline_ok else 'RED'}")
        return _result(claims, summary)


# --------------------------------------------------------------------------
# b02: Python day_window bug, verified by executing the repaired function


def _day_window_checks(fn, checks):
    out = []
    for ch in checks:
        now = datetime.fromisoformat(ch["now"]).timestamp()
        try:
            start, end = fn(now, ch["tz"], ch["reset"])
            err = None
        except Exception as e:  # noqa: BLE001 - the candidate repair may crash
            start = end = None
            err = f"{type(e).__name__}: {e}"
        ok = True
        detail = []
        if err:
            ok = False
            detail.append(err)
        elif not (_valid_epoch(start) and _valid_epoch(end)):
            ok = False
            detail.append("returned invalid window bounds")
        else:
            if "start_iso" in ch:
                want = datetime.fromisoformat(ch["start_iso"]).timestamp()
                if abs(start - want) > 1:
                    ok = False
                    detail.append(f"start={datetime.fromtimestamp(start, timezone.utc).isoformat()} "
                                  f"want {ch['start_iso']}")
            if "duration_s" in ch and abs((end - start) - ch["duration_s"]) > 1:
                ok = False
                detail.append(f"duration={end - start:.0f}s want {ch['duration_s']}s")
            if ch.get("contains_now") and not (start <= now < end):
                ok = False
                detail.append("window does not contain now")
        out.append((ch, ok, "; ".join(detail) if detail else "ok"))
    return out


_B02_RUNNER = r'''
import json
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


def main():
    src_path, checks_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(src_path, encoding="utf-8") as f:
        src = f.read()
    with open(checks_path, encoding="utf-8") as f:
        checks = json.load(f)
    ns = {"datetime": datetime, "timedelta": timedelta, "ZoneInfo": ZoneInfo,
          "timezone": timezone}
    try:
        exec(compile(src, "candidate.py", "exec"), ns)
        fn = ns["day_window"]
        if not callable(fn):
            raise TypeError("day_window is not callable")
    except Exception as e:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"load_error": f"{type(e).__name__}: {e}", "results": []}, f)
        return
    results = []
    for ch in checks:
        now = datetime.fromisoformat(ch["now"]).timestamp()
        try:
            start, end = fn(now, ch["tz"], ch["reset"])
            err = None
        except Exception as e:
            start = end = None
            err = f"{type(e).__name__}: {e}"
        ok = True
        detail = []
        if err:
            ok = False
            detail.append(err)
        elif not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                     and -62135596800 <= v <= 253402300799
                     for v in (start, end)):
            # Untrusted return values: huge ints overflow float arithmetic,
            # inf/1e308 crash fromtimestamp, NaN comparisons are vacuously
            # False, strings raise TypeError. Fail the check; never repr
            # the values (a 5000-digit int crashes repr too).
            ok = False
            detail.append("returned invalid window bounds")
        else:
            if "start_iso" in ch:
                want = datetime.fromisoformat(ch["start_iso"]).timestamp()
                if abs(start - want) > 1:
                    ok = False
                    detail.append("start=%s want %s" % (
                        datetime.fromtimestamp(start, timezone.utc).isoformat(),
                        ch["start_iso"]))
            if "duration_s" in ch and abs((end - start) - ch["duration_s"]) > 1:
                ok = False
                detail.append("duration=%.0fs want %ss" % (end - start, ch["duration_s"]))
            if ch.get("contains_now") and not (start <= now < end):
                ok = False
                detail.append("window does not contain now")
        results.append({"ok": ok, "detail": "; ".join(detail) if detail else "ok"})
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"load_error": None, "results": results}, f)


main()
'''


def _run_b02_subprocess(new_lines, checks):
    """Execute the candidate function in a sandboxed child (bwrap + scrubbed env)."""
    with tempfile.TemporaryDirectory(prefix="council-b02-") as tmp:
        d = Path(tmp)
        (d / "home").mkdir()
        src = d / "candidate.py"
        checks_path = d / "checks.json"
        runner = d / "runner.py"
        out = d / "result.json"
        src.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        checks_path.write_text(json.dumps(checks), encoding="utf-8")
        runner.write_text(_B02_RUNNER, encoding="utf-8")
        proc = _run_sandboxed(
            d,
            [_sandbox_python(), "-I", "-B", "/work/runner.py", "/work/candidate.py",
             "/work/checks.json", "/work/result.json"],
            sandbox_cwd="/work", env=_scrubbed_env("/work/home"), timeout=30)
        try:
            data = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if not isinstance(data, dict):
            tail = (proc.stderr or proc.stdout or f"exit={proc.returncode}")[:400]
            raise VerifyError(f"behaviour subprocess produced no result: {tail}")
        return data


def verify_bug_py_behaviour(task, answer):
    p = task["verify"]["params"]
    snippet = p["snippet"].splitlines()
    try:
        new_lines, info = apply_line_edit(snippet, answer.get("line"), answer.get("old"), answer.get("new"))
    except ValueError as e:
        claims = [{"claim": c["claim"], "survived": False, "evidence": f"edit rejected: {e}"}
                  for c in p["checks"]]
        return _result(claims, f"edit rejected: {e}")

    try:
        data = _run_b02_subprocess(new_lines, p["checks"])
    except subprocess.TimeoutExpired:
        claims = [{"claim": c["claim"], "survived": False,
                   "evidence": f"{c['desc']}: candidate timed out in the behaviour subprocess"}
                  for c in p["checks"]]
        return _result(claims, "behaviour subprocess timed out")

    load_error = data.get("load_error")
    if load_error:
        claims = [{"claim": c["claim"], "survived": False,
                   "evidence": f"edited function failed to load: {load_error}"}
                  for c in p["checks"]]
        return _result(claims, f"edited function failed to load: {load_error}")

    raw_results = data.get("results")
    if not isinstance(raw_results, list) or len(raw_results) != len(p["checks"]):
        raise VerifyError("behaviour subprocess returned malformed results")
    claims = []
    for ch, res in zip(p["checks"], raw_results):
        ok = bool(res.get("ok")) if isinstance(res, dict) else False
        detail = res.get("detail", "") if isinstance(res, dict) else ""
        claims.append({"claim": ch["claim"], "survived": ok,
                       "evidence": f"{ch['desc']}: {detail}"})
    green = sum(1 for c in claims if c["survived"])
    return _result(claims, f"edited line {info['line_number']} ({info['matched_by']}); "
                           f"{green}/{len(claims)} behavioural checks pass")


# --------------------------------------------------------------------------
# d01: free-only config validation predictions, verified by the live validator


def _validate_config_text(text):
    common.ensure_repo_on_path()
    from megacook import config as cfgmod  # noqa: WPS433 - repo code under test
    try:
        cfgmod.validate(tomllib.loads(text))
        return True, ""
    except Exception as e:  # ConfigError or TOMLDecodeError
        return False, f"{type(e).__name__}: {e}"


def verify_config_predictions(task, answer):
    p = task["verify"]["params"]
    base = (common.REPO_ROOT / p["base_template"]).read_text(encoding="utf-8")
    ok_base, base_err = _validate_config_text(base)
    if not ok_base:
        raise VerifyError(f"base template does not validate: {base_err}")

    claims = []
    outcomes = {}
    for case, extra in p["cases"].items():
        accepted, err = _validate_config_text(base + extra)
        outcomes[case] = accepted
        got = answer.get(case) if isinstance(answer, dict) else None
        if not isinstance(got, dict):
            claims.append({"claim": f"{case}: predicted outcome", "survived": False,
                           "evidence": f"missing object for case {case}"})
            continue
        pred = got.get("accepted")
        kw = got.get("keyword") or ""
        if not isinstance(pred, bool):
            claims.append({"claim": f"{case}: predicted outcome", "survived": False,
                           "evidence": f"accepted={pred!r} is not a boolean"})
            continue
        if accepted:
            good = pred is True
            ev = "live config.validate(): ACCEPTED"
            if not good:
                ev += "; answer predicted refused"
        else:
            kw_ok = isinstance(kw, str) and len(kw.strip()) >= 3 and kw.strip().lower() in err.lower()
            good = pred is False and kw_ok
            ev = f"live config.validate(): REFUSED ({err})"
            if pred is not False:
                ev += "; answer predicted accepted"
            elif not kw_ok:
                ev += f"; keyword {kw!r} not found in the raised error"
        claims.append({
            "claim": f"{case}: accepted={pred} keyword={kw!r}",
            "survived": bool(good),
            "evidence": ev,
        })
    green = sum(1 for c in claims if c["survived"])
    return _result(claims, f"{green}/{len(claims)} config predictions match the live validator "
                           f"(actual: {json.dumps(outcomes, sort_keys=True)})")


# --------------------------------------------------------------------------
# r01: ranking score executed with the real Store.ranking() code


def compute_ranking_truth(p):
    common.ensure_repo_on_path()
    from megacook.store import Store  # noqa: WPS433 - repo code under test
    now = 1_800_000_000.0
    with tempfile.TemporaryDirectory(prefix="council-r01-") as tmp:
        cfg = {
            "server": {"state_dir": tmp},
            "ranking": dict(p["ranking"]),
            "providers": {},
        }
        store = Store(cfg, clock=lambda: now)
        db = sqlite3.connect(store.path)
        for mid, events in p["events"].items():
            for age, success, latency in events:
                db.execute(
                    "INSERT INTO events(model,ts,success,latency,error) VALUES(?,?,?,?,?)",
                    (f"p/{mid}", now - age, int(success), float(latency),
                     None if success else "HTTP 500"))
        db.commit()
        db.close()
        rows = store.ranking([("p", mid) for mid in p["events"]])
    return {r["id"]: r["score"] for r in rows}


def verify_ranking_scores(task, answer):
    p = task["verify"]["params"]
    truth = compute_ranking_truth(p)
    tol = float(p.get("tolerance", 0.0015))
    claims = []
    for mid in p["events"]:
        got = answer.get(mid) if isinstance(answer, dict) else None
        got_f = _finite_float(got)
        ok = got_f is not None and abs(got_f - truth[mid]) <= tol
        claims.append({
            "claim": f"{mid} score = {got!r}",
            "survived": bool(ok),
            "evidence": f"Store.ranking() on a temp store: {mid}={truth[mid]:.6f} (tolerance {tol})",
        })
    want_winner = max(truth, key=lambda k: truth[k])
    got_winner = answer.get("winner") if isinstance(answer, dict) else None
    claims.append({
        "claim": f"winner = {got_winner!r}",
        "survived": got_winner == want_winner,
        "evidence": f"Store.ranking() order: {json.dumps({k: round(v, 6) for k, v in truth.items()})}",
    })
    green = sum(1 for c in claims if c["survived"])
    return _result(claims, f"{green}/{len(claims)} ranking values match live Store.ranking()")


# --------------------------------------------------------------------------
# r02: facts checked against the source document (anchors re-read every run)


def _dig(obj, dotted):
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _norm_set(value):
    if isinstance(value, str):
        value = [x.strip() for x in re.split(r"[,\n/]| and ", value) if x.strip()]
    if not isinstance(value, list):
        return None
    return {re.sub(r"[^a-z0-9]", "", str(x).lower()) for x in value if str(x).strip()}


def _int_tokens(text):
    return {int(m.replace(",", "").replace("_", "")) for m in re.findall(r"\d[\d,_]*", text)}


def _check_fact_anchor(fact, doc):
    """Require the fact's anchor in the doc AND the expected value to agree with it.

    Mirrors the doc text so a task edit that drifts away from its anchor (or a
    wording edit that keeps an anchor but changes the number) fails loudly
    instead of silently scoring against stale hardcoded truth.
    """
    key = fact.get("key")
    anchor = fact.get("anchor")
    if not isinstance(anchor, str) or not anchor:
        raise VerifyError(f"fact {key!r} has no anchor")
    if anchor not in doc:
        raise VerifyError(f"source document changed: anchor for {key} missing: {anchor!r}")
    op = fact.get("op")
    exp = fact.get("expect")
    if op == "eq_int":
        if isinstance(exp, bool) or not isinstance(exp, int) or exp not in _int_tokens(anchor):
            raise VerifyError(f"anchor/expected mismatch for {key}: expected {exp!r} not in anchor {anchor!r}")
    elif op == "contains_ci":
        if not isinstance(exp, str) or exp.lower() not in anchor.lower():
            raise VerifyError(f"anchor/expected mismatch for {key}: expected {exp!r} not in anchor {anchor!r}")
    elif op == "set_eq":
        norm_anchor = re.sub(r"[^a-z0-9]", "", anchor.lower())
        vals = _norm_set(exp)
        if not vals or any(v not in norm_anchor for v in vals):
            raise VerifyError(f"anchor/expected mismatch for {key}: expected {exp!r} not in anchor {anchor!r}")
    else:
        raise VerifyError(f"unknown fact op {op}")


def verify_doc_facts(task, answer):
    p = task["verify"]["params"]
    doc_path = common.REPO_ROOT / p["doc"]
    if not doc_path.is_file():
        raise VerifyError(f"source document missing: {doc_path}")
    doc = doc_path.read_text(encoding="utf-8")
    missing = [a for a in p["anchors"] if a not in doc]
    if missing:
        raise VerifyError(f"source document changed: anchors missing {missing}")
    for fact in p["facts"]:
        _check_fact_anchor(fact, doc)

    claims = []
    for fact in p["facts"]:
        got = _dig(answer, fact["key"]) if isinstance(answer, dict) else None
        op = fact["op"]
        if op == "eq_int":
            try:
                ok = int(str(got).strip().replace(",", "").replace("_", "")) == fact["expect"]
            except (TypeError, ValueError):
                ok = False
        elif op == "contains_ci":
            ok = isinstance(got, str) and fact["expect"].lower() in got.lower()
        elif op == "set_eq":
            got_set = _norm_set(got)
            ok = got_set == _norm_set(fact["expect"])
        else:
            raise VerifyError(f"unknown fact op {op}")
        claims.append({
            "claim": f"{fact['key']} = {got!r}",
            "survived": bool(ok),
            "evidence": f"{p['doc']}: anchor {fact['anchor']!r} present; expected {fact['expect']!r}",
        })
    green = sum(1 for c in claims if c["survived"])
    return _result(claims, f"{green}/{len(claims)} facts match {p['doc']} (anchors verified)")


# --------------------------------------------------------------------------


VERIFIERS = {
    "bug_js_tests": verify_bug_js_tests,
    "bug_py_behaviour": verify_bug_py_behaviour,
    "config_predictions": verify_config_predictions,
    "ranking_scores": verify_ranking_scores,
    "doc_facts": verify_doc_facts,
}


def _result(claims, summary):
    total = len(claims)
    survived = sum(1 for c in claims if c["survived"])
    score = round(survived / total, 4) if total else 0.0
    return {
        "ok": True,
        "error": None,
        "score": score,
        "passed": total > 0 and survived == total,
        "claims": claims,
        "evidence_summary": summary,
    }


def verify(task, answer, extra_protected=()):
    """Run the task's programmatic verifier. Never raises for a bad answer.

    Protected artifacts (scoreboard/rollup, plus any extra_protected path such
    as --out) are snapshotted before the verifier runs and restored if the
    untrusted answer changed them; any change turns the result into ok=False so
    the harness refuses to record it. An unknown verifier kind is caught by the
    same try/except and reported as ok=False rather than escaping as KeyError.
    """
    snap = snapshot_protected(extra=extra_protected)
    try:
        fn = VERIFIERS[task["verify"]["kind"]]
        # for an empty answer still run the verifier: each claim fails against {}
        res = fn(task, {} if answer is None else answer)
    except VerifyError as e:
        res = {"ok": False, "error": str(e), "score": 0.0, "passed": False,
               "claims": [], "evidence_summary": ""}
    except Exception as e:  # noqa: BLE001 - verifier crash is a grader error, never a pass
        res = {"ok": False, "error": f"{type(e).__name__}: {e}", "score": 0.0, "passed": False,
               "claims": [], "evidence_summary": ""}
    try:
        check_protected(snap)
    except VerifyError as e:
        return {"ok": False, "error": str(e), "score": 0.0, "passed": False,
                "claims": [], "evidence_summary": ""}
    return res


# --------------------------------------------------------------------------
# agreement between the two arms (same answer or not)


def answer_key(task, answer):
    """Canonical comparison key for 'did the two arms agree?' (None if invalid)."""
    if not isinstance(answer, dict):
        return None
    kind = task["verify"]["kind"]
    try:
        if kind in ("bug_js_tests", "bug_py_behaviour"):
            line = answer.get("line")
            new = answer.get("new")
            if not isinstance(line, int) or isinstance(line, bool) or not isinstance(new, str):
                return None
            return ("edit", line, re.sub(r"\s+", " ", new.strip()))
        if kind == "config_predictions":
            cases = task["verify"]["params"]["cases"]
            return ("cfg",) + tuple(
                (c, bool((answer.get(c) or {}).get("accepted")),
                 str((answer.get(c) or {}).get("keyword", "")).strip().lower())
                for c in sorted(cases))
        if kind == "ranking_scores":
            models = sorted(task["verify"]["params"]["events"])
            values = [_finite_float(answer.get(m)) for m in models]
            if any(v is None for v in values):
                # Huge/non-finite scores are invalid answers, not an
                # agreement key: inf == inf would report false agreement.
                return None
            return ("rank",) + tuple(
                round(v, 3) for v in values) + (str(answer.get("winner")),)
        if kind == "doc_facts":
            facts = task["verify"]["params"]["facts"]
            roots = {f["key"].split(".")[0] for f in facts}
            if any(root not in answer for root in roots):
                return None
            parts = []
            for f in facts:
                v = _dig(answer, f["key"])
                if v is None:
                    return None
                if f["op"] == "eq_int":
                    if isinstance(v, bool):
                        return None
                    try:
                        v = int(str(v).strip().replace(",", "").replace("_", ""))
                    except (TypeError, ValueError):
                        return None
                elif f["op"] == "contains_ci":
                    if not isinstance(v, str) or not v.strip():
                        return None
                    v = v.strip().lower()
                elif f["op"] == "set_eq":
                    norm = _norm_set(v)
                    if not norm:
                        return None
                    v = tuple(sorted(norm))
                parts.append((f["key"], v))
            return ("facts",) + tuple(parts)
    except Exception:  # noqa: BLE001
        return None
    return None
