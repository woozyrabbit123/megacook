#!/usr/bin/env python3
"""Vibe-coding eval harness runner.

Runs the 12 fixed tasks in eval/tasks/ against a builder command (the megacook
vibe-coding pipeline, or one of the built-in controls), grades each task, and
appends one JSON row per task-run to eval/results.jsonl.

Builder contract
----------------
The builder is any shell command. For every task the runner:

  1. creates a fresh workdir: a copy of the task fixture (for feature/fix tasks)
     or an empty directory (for app tasks),
  2. writes the task prompt to <workdir>/PROMPT.md,
  3. runs the builder with cwd=<workdir> and these env vars:
        EVAL_TASK_ID      task id (e.g. a01-habit-tracker)
        EVAL_TASK_KIND    app | feature | fix
        EVAL_WORKDIR      absolute path of the workdir
        EVAL_PROMPT_FILE  absolute path of PROMPT.md
        EVAL_META_FILE    path where the builder MAY write a JSON sidecar
  4. grades the resulting workdir with hidden tests (never present in the workdir
     while the builder runs),
  5. appends the result row and removes the workdir (unless --keep).

The optional meta sidecar (EVAL_META_FILE) carries builder-side measurements:
    {
      "tokens": {"by_provider": {"openrouter": {"prompt_tokens": 1, "completion_tokens": 2,
                                                 "total_tokens": 3}, ...},
                 "total": 3},
      "retries": 0,
      "conflicts": 0,
      "model": "...", "provider": "..."
    }
`tokens` may also be a bare integer. Fields left out are recorded as null
(never guessed). The sidecar is untrusted: a symlink/non-regular/oversized
file is refused, only an allowlisted bounded projection is recorded as
``builder_meta`` (unknown keys dropped), and invalid figures become null
with a ``builder_meta_error`` note instead of crashing or being guessed.
Pass --router-url to additionally snapshot the router's own
/stats usage per task (delta of usage.by_model by provider prefix).

Controls (calibration; never counted as product measurements):
    --builder control:noop            builder does nothing
    --builder control:oracle          builder applies the task's golden/ overlay
    --builder control:mutant --mutant-id ID   golden + one declared mutant patch

See README.md for the workflow (before -> change -> after -> compare.py gate).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
TASKS_DIR = EVAL_DIR / "tasks"
SUITE_VERSION = "1.0.0"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_tasks(selected=None):
    tasks = []
    for d in sorted(p for p in TASKS_DIR.iterdir() if p.is_dir()):
        f = d / "task.json"
        if not f.is_file():
            continue
        t = json.loads(f.read_text(encoding="utf-8"))
        t["_dir"] = d
        t["_raw"] = f.read_bytes()
        tasks.append(t)
    seen = set()
    for t in tasks:
        for key in ("id", "kind", "title", "prompt", "grader"):
            if key not in t:
                raise SystemExit(f"task manifest broken: {t.get('id', '?')} missing {key}")
        if t["id"] != t["_dir"].name:
            raise SystemExit(f"task id {t['id']} does not match directory {t['_dir'].name}")
        if t["kind"] not in ("app", "feature", "fix"):
            raise SystemExit(f"task {t['id']} has invalid kind {t['kind']}")
        if t["id"] in seen:
            raise SystemExit(f"duplicate task id {t['id']}")
        seen.add(t["id"])
    if selected:
        wanted = list(dict.fromkeys(selected))
        by_id = {t["id"]: t for t in tasks}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise SystemExit(f"unknown task id(s): {', '.join(missing)}")
        tasks = [by_id[w] for w in wanted]
    return tasks


def suite_hash(tasks) -> str:
    h = hashlib.sha256()
    for t in sorted(tasks, key=lambda x: x["id"]):
        h.update(t["id"].encode())
        h.update(t["_raw"])
    return h.hexdigest()


def overlay(src: Path, dst: Path):
    for f in sorted(src.rglob("*")):
        if f.is_file():
            rel = f.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target)


def apply_mutant(task, workdir: Path, mutant_id: str):
    mutants = {m["id"]: m for m in task.get("selftest", {}).get("mutants", [])}
    if mutant_id not in mutants:
        raise SystemExit(f"task {task['id']} has no mutant {mutant_id!r} (have: {list(mutants)})")
    m = mutants[mutant_id]
    target = workdir / m["file"]
    if not target.is_file():
        raise SystemExit(f"mutant {task['id']}:{mutant_id} target file missing: {target}")
    text = target.read_text(encoding="utf-8", errors="replace")
    for old, new in m["replace"]:
        count = text.count(old)
        if count != 1:
            raise SystemExit(
                f"mutant {task['id']}:{mutant_id} patch target matched {count} times in {m['file']} (want 1)"
            )
        text = text.replace(old, new)
    target.write_text(text, encoding="utf-8")
    return m


# The builder is the untrusted side and knows EVAL_META_FILE, while the
# results JSONL is shared/committed as evidence. The meta sidecar is
# therefore read fail-closed (no symlink/non-regular file, bounded size)
# and only an allowlisted, bounded projection is ever recorded: unknown
# keys are dropped, never copied verbatim, and invalid figures become
# null plus an error note -- never a crash and never a guessed number.
META_MAX_BYTES = 256 * 1024
META_MAX_STR = 512
META_MAX_PROVIDER = 128
META_MAX_PROVIDERS = 64
META_MAX_COUNT = 10**15


def read_builder_meta(meta_file):
    """Return (meta_dict_or_None, error_or_None) for the builder sidecar.

    A missing file is normal (the sidecar is optional) and is not an
    error. A symlink, non-regular file, oversized file, non-UTF-8 or
    non-object JSON is refused whole: nothing from it is recorded.
    """
    try:
        fd = os.open(meta_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None, None
    except OSError as e:
        return None, f"builder meta file refused: {e.strerror or e}"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, "builder meta file refused: not a regular file"
        if st.st_size > META_MAX_BYTES:
            return None, f"builder meta file refused: {st.st_size} bytes exceeds {META_MAX_BYTES} cap"
        chunks = []
        remaining = META_MAX_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except OSError as e:
        return None, f"builder meta file refused: {e.strerror or e}"
    finally:
        os.close(fd)
    if len(raw) > META_MAX_BYTES:
        return None, f"builder meta file refused: exceeds {META_MAX_BYTES} byte cap"
    try:
        meta = json.loads(raw.decode("utf-8"))
    except Exception as e:
        return None, f"builder meta file is not valid JSON: {e}"
    if not isinstance(meta, dict):
        return None, "builder meta file refused: top level is not a JSON object"
    return meta, None


def _valid_count(value):
    """A finite, non-negative integral count within bounds, else None.

    Bools are refused (True is not 1 token), as are inf/NaN, negatives,
    non-integral floats and absurd magnitudes.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value <= META_MAX_COUNT else None
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer() and 0 <= value <= META_MAX_COUNT:
            return int(value)
    return None


def normalise_tokens(meta, errors):
    """Return (tokens_dict_or_None, source). Invalid figures append to
    ``errors`` and null the whole measurement rather than guessing."""
    if not isinstance(meta, dict):
        return None, None
    tok = meta.get("tokens")
    by_provider = {}
    total = None
    invalid = False

    def add_provider(name, entry):
        nonlocal invalid
        if (
            not isinstance(name, str)
            or not name
            or len(name) > META_MAX_PROVIDER
            or not isinstance(entry, dict)
        ):
            invalid = True
            return
        values = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if entry.get(key) is None:
                values[key] = None
            else:
                values[key] = _valid_count(entry[key])
                if values[key] is None:
                    invalid = True
                    return
        p = values["prompt_tokens"] or 0
        c = values["completion_tokens"] or 0
        t = values["total_tokens"] if values["total_tokens"] is not None else p + c
        if t > META_MAX_COUNT:
            invalid = True
            return
        cur = by_provider.setdefault(
            name, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "requests": 0}
        )
        cur["prompt_tokens"] += p
        cur["completion_tokens"] += c
        cur["total_tokens"] += t
        if cur["total_tokens"] > META_MAX_COUNT:
            invalid = True

    if tok is not None:
        if isinstance(tok, dict):
            bp = tok.get("by_provider")
            if bp is not None:
                if isinstance(bp, dict):
                    if len(bp) > META_MAX_PROVIDERS:
                        invalid = True
                    else:
                        for name, entry in bp.items():
                            add_provider(name, entry)
                elif isinstance(bp, list):
                    if len(bp) > META_MAX_PROVIDERS:
                        invalid = True
                    else:
                        for entry in bp:
                            if isinstance(entry, dict):
                                add_provider(entry.get("provider") or "unknown", entry)
                            else:
                                invalid = True
                else:
                    invalid = True
            if tok.get("total") is not None:
                total = _valid_count(tok["total"])
                if total is None:
                    invalid = True
        else:
            total = _valid_count(tok)
            if total is None:
                invalid = True
    usage = meta.get("usage")
    if usage is not None:
        if isinstance(usage, list) and len(usage) <= META_MAX_PROVIDERS:
            for entry in usage:
                if isinstance(entry, dict):
                    add_provider(entry.get("provider") or "unknown", entry)
                else:
                    invalid = True
        else:
            invalid = True

    if invalid or len(by_provider) > META_MAX_PROVIDERS:
        errors.append("builder meta token figures invalid; tokens recorded as null")
        return None, None
    if by_provider:
        summed = sum(v["total_tokens"] for v in by_provider.values())
        if summed > META_MAX_COUNT:
            errors.append("builder meta token figures invalid; tokens recorded as null")
            return None, None
        if total is None:
            total = summed
        return {"total": total, "by_provider": by_provider}, "builder_meta"
    if total is not None:
        return {"total": total, "by_provider": {}}, "builder_meta"
    return None, None


# Allowlisted scalar sidecar fields (docstring contract + crew_worker).
# Anything else the builder writes is dropped, not recorded.
_META_STR_FIELDS = ("engine", "model", "provider", "task_id", "run_id", "tokens_source")
_META_SANDBOX_STR_FIELDS = ("mechanism", "run_dir", "log", "session")


def _bounded_str(value):
    return value if isinstance(value, str) and len(value) <= META_MAX_STR else None


def _meta_extras(meta, errors):
    extras = {}
    for key in _META_STR_FIELDS:
        if meta.get(key) is None:
            continue
        value = _bounded_str(meta[key])
        if value is None:
            errors.append(f"builder meta field {key!r} invalid; dropped")
        else:
            extras[key] = value
    if meta.get("rc") is not None:
        rc = meta["rc"]
        if isinstance(rc, bool) or not isinstance(rc, int) or not -512 <= rc <= 512:
            errors.append("builder meta field 'rc' invalid; dropped")
        else:
            extras["rc"] = rc
    if meta.get("timed_out") is not None:
        if isinstance(meta["timed_out"], bool):
            extras["timed_out"] = meta["timed_out"]
        else:
            errors.append("builder meta field 'timed_out' invalid; dropped")
    if meta.get("seconds") is not None:
        seconds = meta["seconds"]
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            # Bounds before isfinite: math.isfinite() raises OverflowError
            # on a huge int (e.g. a 4000-digit JSON integer).
            or not 0 <= seconds <= META_MAX_COUNT
            or not math.isfinite(seconds)
        ):
            errors.append("builder meta field 'seconds' invalid; dropped")
        else:
            extras["seconds"] = seconds
    if meta.get("sandbox") is not None:
        sandbox = meta["sandbox"]
        if not isinstance(sandbox, dict):
            errors.append("builder meta field 'sandbox' invalid; dropped")
        else:
            kept = {}
            for key in _META_SANDBOX_STR_FIELDS:
                if sandbox.get(key) is None:
                    continue
                value = _bounded_str(sandbox[key])
                if value is None:
                    errors.append(f"builder meta field 'sandbox.{key}' invalid; dropped")
                else:
                    kept[key] = value
            if sandbox.get("allowed") is not None:
                allowed = sandbox["allowed"]
                if (
                    isinstance(allowed, list)
                    and len(allowed) <= META_MAX_PROVIDERS
                    and all(_bounded_str(v) is not None for v in allowed)
                ):
                    kept["allowed"] = list(allowed)
                else:
                    errors.append("builder meta field 'sandbox.allowed' invalid; dropped")
            dropped = set(sandbox) - set(_META_SANDBOX_STR_FIELDS) - {"allowed"}
            if dropped:
                errors.append(f"builder meta sandbox: {len(dropped)} unknown key(s) dropped")
            extras["sandbox"] = kept
    known = set(_META_STR_FIELDS) | {"rc", "timed_out", "seconds", "sandbox",
                                     "tokens", "usage", "retries", "conflicts"}
    unknown = set(meta) - known
    if unknown:
        errors.append(f"builder meta: {len(unknown)} unknown key(s) dropped, not recorded")
    return extras or None


def normalise_meta(meta):
    out = {"tokens": None, "tokens_source": None, "retries": None, "conflicts": None,
           "extras": None, "builder_meta": None, "errors": []}
    if not isinstance(meta, dict):
        return out
    errors = out["errors"]
    tokens, source = normalise_tokens(meta, errors)
    out["tokens"] = tokens
    out["tokens_source"] = source
    for key in ("retries", "conflicts"):
        if meta.get(key) is None:
            continue
        value = _valid_count(meta[key])
        if value is None:
            errors.append(f"builder meta field {key!r} invalid; recorded as null")
        else:
            out[key] = value
    out["extras"] = _meta_extras(meta, errors)
    # Recorded builder_meta is the allowlisted projection only -- never
    # the builder's dict verbatim.
    projection = dict(out["extras"] or {})
    projection["tokens"] = tokens
    projection["tokens_source"] = source
    projection["retries"] = out["retries"]
    projection["conflicts"] = out["conflicts"]
    out["builder_meta"] = projection
    return out


def router_usage(url):
    """Fetch router /stats and reduce usage.by_model to per-provider totals."""
    if not url:
        return None
    endpoint = url if url.rstrip("/").endswith("/stats") else url.rstrip("/") + "/stats"
    try:
        with urllib.request.urlopen(endpoint, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    usage = data.get("usage") or {}
    by_model = usage.get("by_model") or {}
    providers = {}

    def add(name, entry):
        if not isinstance(entry, dict):
            return
        cur = providers.setdefault(
            name, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "requests": 0}
        )
        cur["prompt_tokens"] += int(entry.get("prompt_tokens") or 0)
        cur["completion_tokens"] += int(entry.get("completion_tokens") or 0)
        cur["total_tokens"] += int(entry.get("total_tokens") or 0)
        cur["requests"] += int(entry.get("requests") or 0)

    for model_key, entry in by_model.items():
        provider = str(model_key).split("/")[0] if "/" in str(model_key) else "unknown"
        add(provider, entry)
    return {
        "requests": int(usage.get("requests") or 0),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "by_provider": providers,
        "raw_present": bool(by_model) or bool(usage.get("requests")),
    }


def usage_delta(before, after):
    if before is None or after is None:
        return None
    names = set(before.get("by_provider", {})) | set(after.get("by_provider", {}))
    providers = {}
    for name in names:
        b = before.get("by_provider", {}).get(name, {})
        a = after.get("by_provider", {}).get(name, {})
        d = {k: int(a.get(k, 0)) - int(b.get(k, 0)) for k in ("prompt_tokens", "completion_tokens", "total_tokens", "requests")}
        if any(d.values()):
            providers[name] = d
    delta = {
        "requests": after.get("requests", 0) - before.get("requests", 0),
        "prompt_tokens": after.get("prompt_tokens", 0) - before.get("prompt_tokens", 0),
        "completion_tokens": after.get("completion_tokens", 0) - before.get("completion_tokens", 0),
        "total_tokens": after.get("total_tokens", 0) - before.get("total_tokens", 0),
        "by_provider": providers,
    }
    return delta


def run_shell(cmd, cwd, env, timeout):
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, shell=True, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout
        )
        return {
            "rc": proc.returncode,
            "timed_out": False,
            "stdout_tail": (proc.stdout or "")[-1500:],
            "stderr_tail": (proc.stderr or "")[-1500:],
            "seconds": round(time.monotonic() - t0, 3),
        }
    except subprocess.TimeoutExpired as e:
        return {
            "rc": None,
            "timed_out": True,
            "stdout_tail": (e.stdout or "")[-1500:] if isinstance(e.stdout, str) else "",
            "stderr_tail": (e.stderr or "")[-1500:] if isinstance(e.stderr, str) else "",
            "seconds": round(time.monotonic() - t0, 3),
        }


def parse_tap(text):
    results = []
    declared = None
    for line in text.splitlines():
        m = re.match(r"^# tests (\d+)\s*$", line)
        if m:
            declared = int(m.group(1))
            continue
        m = re.match(r"^(ok|not ok) (\d+) - (.*)$", line)
        if m:
            name = m.group(3).strip()
            ok = m.group(1) == "ok"
            # strip trailing directive like "# SKIP"
            name = re.sub(r"\s+#\s+(SKIP|TODO).*$", "", name)
            results.append({"name": name, "ok": ok})
            continue
        m = re.match(r"^(ok|not ok) (\d+)\s*$", line)
        if m:
            results.append({"name": f"test-{m.group(2)}", "ok": m.group(1) == "ok"})
    return results, declared


def grade_node_test(task, workdir, artifacts_dir, timeout):
    info = {"errors": [], "checks": [], "tests": None, "visual": None, "artifacts": []}
    grade_test = task["_dir"] / task["grader"]["test"]
    if not grade_test.is_file():
        info["errors"].append(f"grade test missing: {grade_test}")
        return info
    env = dict(os.environ)
    env["EVAL_WORKDIR"] = str(workdir)
    for k, v in (task["grader"].get("env") or {}).items():
        env[str(k)] = str(v)
    args = ["node", "--test", "--test-reporter=tap"]
    tests_dir = workdir / "tests"
    if tests_dir.is_dir():
        # Pass the baseline test files explicitly: Node 24 rejects a directory
        # argument to ``node --test`` (MODULE_NOT_FOUND / zero tests), while
        # explicit file paths work on every Node version.
        base_files = sorted(
            p.relative_to(workdir).as_posix()
            for p in tests_dir.rglob("*.test.*")
            if p.is_file()
        )
        if not base_files:
            info["errors"].append("fixture tests/ directory has no *.test.* files")
        args.extend(base_files)
    else:
        info["errors"].append("fixture tests/ directory missing from workdir")
    args.append(str(grade_test))
    t0 = time.monotonic()
    try:
        proc = subprocess.run(args, cwd=str(workdir), env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        info["errors"].append(f"grader timed out after {timeout}s")
        info["grade_s"] = round(time.monotonic() - t0, 3)
        return info
    info["grade_s"] = round(time.monotonic() - t0, 3)
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    results, declared = parse_tap(text)
    if not results:
        info["errors"].append("grader produced no TAP results: " + text[-600:].replace("\n", " | "))
        return info
    if declared is not None and declared != len(results):
        info["errors"].append(f"TAP count mismatch: declared {declared}, parsed {len(results)}")
    info["tap_results"] = results
    by_name = {}
    for r in results:
        by_name.setdefault(r["name"], []).append(r["ok"])

    def tests_matching(names):
        found = []
        for n in names:
            if n in by_name:
                found.extend(by_name[n])
            else:
                return None, f"missing test: {n}"
        return found, None

    checks = []
    for chk in task.get("checks", []):
        olds, err = tests_matching(chk.get("tests", []))
        if err:
            checks.append({"id": chk["id"], "ok": False, "detail": err})
        else:
            checks.append({"id": chk["id"], "ok": all(olds), "detail": f"{len(olds)} mapped test(s)"})
    reg = task.get("regression")
    if reg:
        prefixes = reg.get("tests_prefix", [])
        matched = [r["ok"] for r in results if any(r["name"].startswith(p) for p in prefixes)]
        if not matched:
            checks.append({"id": reg["id"], "ok": False, "detail": "no baseline tests ran"})
        else:
            checks.append({"id": reg["id"], "ok": all(matched), "detail": f"{len(matched)} baseline test(s)"})
    info["checks"] = checks
    info["tests"] = {"passed": sum(1 for r in results if r["ok"]), "total": len(results), "items": results}
    return info


def grade_node_run(task, workdir, artifacts_dir, timeout):
    info = {"errors": [], "checks": [], "tests": None, "visual": None, "artifacts": []}
    script = task["_dir"] / task["grader"]["script"]
    if not script.is_file():
        info["errors"].append(f"grade script missing: {script}")
        return info
    env = dict(os.environ)
    env["EVAL_WORKDIR"] = str(workdir)
    env["EVAL_ARTIFACTS"] = str(artifacts_dir)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            ["node", str(script), str(workdir)],
            cwd=str(workdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        info["errors"].append(f"grader timed out after {timeout}s")
        info["grade_s"] = round(time.monotonic() - t0, 3)
        return info
    info["grade_s"] = round(time.monotonic() - t0, 3)
    lines = [l for l in (proc.stdout or "").splitlines() if l.strip()]
    if not lines:
        info["errors"].append("grader produced no output; stderr: " + (proc.stderr or "")[-500:])
        return info
    try:
        out = json.loads(lines[-1])
    except Exception as e:
        info["errors"].append(f"grader output is not JSON ({e}): {lines[-1][:400]}")
        return info
    if out.get("grader_error"):
        info["errors"].append("grader_error: " + str(out["grader_error"])[:800])
    info["checks"] = [
        {"id": c["id"], "ok": bool(c.get("ok")), "detail": str(c.get("detail", ""))[:300]}
        for c in (out.get("checks") or [])
    ]
    tests = out.get("tests")
    if isinstance(tests, list):
        info["tests"] = {
            "passed": sum(1 for c in tests if c.get("ok")),
            "total": len(tests),
            "items": [{"name": c["id"], "ok": bool(c.get("ok")), "detail": str(c.get("detail", ""))[:200]} for c in tests],
        }
    visual = out.get("visual")
    if isinstance(visual, list):
        info["visual"] = {
            "passed": sum(1 for c in visual if c.get("ok")),
            "total": len(visual),
            "items": [{"name": c["id"], "ok": bool(c.get("ok")), "detail": str(c.get("detail", ""))[:200]} for c in visual],
        }
    info["artifacts"] = [str(p) for p in (out.get("artifacts") or [])]
    return info


def buckets_from(info):
    """Return list of (bucket_name, passed, total, items)."""
    buckets = []
    checks = info.get("checks") or []
    buckets.append(("checks", sum(1 for c in checks if c["ok"]), len(checks), checks))
    tests = info.get("tests")
    if tests and tests.get("total", 0) > 0:
        buckets.append(("tests", tests["passed"], tests["total"], tests.get("items", [])))
    else:
        buckets.append(("tests", 0, 0, []))
    visual = info.get("visual")
    if visual and visual.get("total", 0) > 0:
        buckets.append(("visual", visual["passed"], visual["total"], visual.get("items", [])))
    else:
        buckets.append(("visual", 0, 0, []))
    return buckets


def measure_task(task, args, suite_sha, workroot, artifacts_root, rep):
    row = {
        "ts": utc_now(),
        "run_id": args.label,
        "rep": rep,
        "suite_version": SUITE_VERSION,
        "suite_sha256": suite_sha,
        "task_id": task["id"],
        "kind": task["kind"],
        "builder": args.builder_label,
        "subject_ref": args.ref,
        "pass": False,
        "pass_rate": 0.0,
        "checks": {"passed": 0, "total": 0},
        "tests": {"passed": 0, "total": 0},
        "visual": None,
        "time_s": None,
        "build_s": None,
        "grade_s": None,
        "tokens": None,
        "tokens_source": None,
        "retries": None,
        "conflicts": None,
        "builder_meta": None,
        "builder_meta_error": None,
        "router_usage_delta": None,
        "failing_checks": [],
        "artifacts": [],
        "errors": [],
    }
    workdir = workroot / f"{task['id']}__r{rep}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    fixture = task.get("fixture")
    if fixture:
        fixture_dir = EVAL_DIR / fixture
        if not fixture_dir.is_dir():
            row["errors"].append(f"fixture dir missing: {fixture_dir}")
            return row
        overlay(fixture_dir, workdir)

    prompt_file = workdir / "PROMPT.md"
    prompt_file.write_text(task["prompt"] + "\n", encoding="utf-8")
    meta_file = workdir.parent / f"{task['id']}__r{rep}.meta.json"
    try:
        meta_file.unlink()  # stale sidecar (or planted symlink) from a reused workroot
    except FileNotFoundError:
        pass
    except OSError:
        pass  # e.g. a directory: read_builder_meta refuses it fail-closed below

    router_before = router_usage(args.router_url) if args.router_url else None

    # --- build phase ---------------------------------------------------------
    builder_meta = None
    t_build = time.monotonic()
    if args.builder == "control:noop":
        build_seconds = round(time.monotonic() - t_build, 3)
    elif args.builder == "control:oracle":
        overlay(task["_dir"] / "golden", workdir)
        build_seconds = round(time.monotonic() - t_build, 3)
    elif args.builder == "control:mutant":
        overlay(task["_dir"] / "golden", workdir)
        apply_mutant(task, workdir, args.mutant_id)
        build_seconds = round(time.monotonic() - t_build, 3)
    else:
        env = dict(os.environ)
        env.update(
            {
                "EVAL_TASK_ID": task["id"],
                "EVAL_TASK_KIND": task["kind"],
                "EVAL_WORKDIR": str(workdir),
                "EVAL_PROMPT_FILE": str(prompt_file),
                "EVAL_META_FILE": str(meta_file),
            }
        )
        res = run_shell(args.builder_cmd, workdir, env, args.timeout)
        build_seconds = res["seconds"]
        if res["timed_out"]:
            row["errors"].append(f"builder timed out after {args.timeout}s")
        elif res["rc"] not in (0, None):
            row["errors"].append(
                f"builder exited {res['rc']}: {(res['stderr_tail'] or res['stdout_tail'] or '')[-400:]}"
            )
    row["build_s"] = build_seconds
    builder_meta, meta_error = read_builder_meta(meta_file)

    # --- grade phase ---------------------------------------------------------
    gtype = task["grader"].get("type")
    # app graders append the task id themselves (EVAL_ARTIFACTS/<task_id>/*.png)
    grade_artifacts = artifacts_root
    if gtype == "node-test":
        info = grade_node_test(task, workdir, grade_artifacts, args.grade_timeout)
    elif gtype == "node-run":
        info = grade_node_run(task, workdir, grade_artifacts, args.grade_timeout)
    else:
        info = {"errors": [f"unknown grader type {gtype}"], "checks": [], "tests": None, "visual": None, "artifacts": []}
    row["grade_s"] = info.get("grade_s", 0.0)
    row["time_s"] = round(build_seconds + (info.get("grade_s") or 0.0), 3)
    row["errors"].extend(info.get("errors") or [])
    row["artifacts"] = info.get("artifacts") or []

    buckets = buckets_from(info)
    total_p = sum(p for _, p, _, _ in buckets)
    total_n = sum(n for _, _, n, _ in buckets)
    ck = next(b for b in buckets if b[0] == "checks")
    ts = next(b for b in buckets if b[0] == "tests")
    vs = next(b for b in buckets if b[0] == "visual")
    row["checks"] = {"passed": ck[1], "total": ck[2]}
    row["tests"] = {"passed": ts[1], "total": ts[2]}
    row["visual"] = {"passed": vs[1], "total": vs[2]} if vs[2] > 0 else None
    row["pass_rate"] = round(total_p / total_n, 4) if total_n else 0.0
    failing = []
    for _, _, _, items in buckets:
        for it in items:
            ident = it.get("id") or it.get("name")
            if not it.get("ok"):
                failing.append(ident)
    row["failing_checks"] = failing
    row["pass"] = bool(total_n > 0 and total_p == total_n and not row["errors"] and not info.get("errors"))

    # --- measurement fields --------------------------------------------------
    nm = normalise_meta(builder_meta)
    # Only the allowlisted projection is recorded; meta problems are an
    # error note on the row, never a grading failure and never a crash.
    row["builder_meta"] = nm["builder_meta"]
    meta_errors = ([meta_error] if meta_error else []) + nm["errors"]
    row["builder_meta_error"] = "; ".join(meta_errors) if meta_errors else None
    row["tokens"] = nm["tokens"]
    row["tokens_source"] = nm["tokens_source"]
    row["retries"] = nm["retries"]
    row["conflicts"] = nm["conflicts"]

    if args.router_url:
        router_after = router_usage(args.router_url)
        delta = usage_delta(router_before, router_after)
        row["router_usage_delta"] = delta
        if row["tokens"] is None and delta and delta.get("total_tokens", 0) > 0:
            row["tokens"] = {"total": int(delta["total_tokens"]), "by_provider": delta["by_provider"]}
            row["tokens_source"] = "router_delta"

    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)
        try:
            meta_file.unlink()  # also removes a planted symlink/FIFO itself
        except OSError:
            pass
    return row


def summarise(rows):
    out = {}
    for r in rows:
        label = r["run_id"]
        s = out.setdefault(
            label,
            {
                "rows": 0,
                "tasks_passed": 0,
                "pass_rate_sum": 0.0,
                "time_sum": 0.0,
                "tokens_sum": 0,
                "tokens_missing": 0,
                "retries_sum": 0,
                "retries_missing": 0,
                "conflicts_sum": 0,
                "conflicts_missing": 0,
                "errors": 0,
            },
        )
        s["rows"] += 1
        s["tasks_passed"] += 1 if r["pass"] else 0
        s["pass_rate_sum"] += float(r.get("pass_rate") or 0.0)
        s["time_sum"] += float(r.get("time_s") or 0.0)
        if r.get("tokens") and r["tokens"].get("total") is not None:
            s["tokens_sum"] += int(r["tokens"]["total"])
        else:
            s["tokens_missing"] += 1
        if r.get("retries") is not None:
            s["retries_sum"] += int(r["retries"])
        else:
            s["retries_missing"] += 1
        if r.get("conflicts") is not None:
            s["conflicts_sum"] += int(r["conflicts"])
        else:
            s["conflicts_missing"] += 1
        if r.get("errors"):
            s["errors"] += 1
    for label, s in out.items():
        n = max(1, s["rows"])
        s["mean_pass_rate"] = round(s["pass_rate_sum"] / n, 4)
        s["mean_time_s"] = round(s["time_sum"] / n, 3)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--builder", required=True, help="builder command, or control:noop | control:oracle | control:mutant")
    ap.add_argument("--mutant-id", default=None, help="mutant id (only with --builder control:mutant)")
    ap.add_argument("--label", default=None, help="run id written to every row (default run-<UTC timestamp>)")
    ap.add_argument("--task", action="append", default=None, help="restrict to this task id (repeatable)")
    ap.add_argument("--rep", type=int, default=1, help="repeat the suite N times (rows carry rep index)")
    ap.add_argument("--out", default=str(EVAL_DIR / "results.jsonl"), help="results JSONL path")
    ap.add_argument("--workroot", default=None, help="directory for task workdirs (default fresh temp dir)")
    ap.add_argument("--keep", action="store_true", help="keep task workdirs for inspection")
    ap.add_argument("--artifacts-dir", default=None, help="where screenshots are saved")
    ap.add_argument("--timeout", type=int, default=900, help="per-task builder timeout in seconds (default 900)")
    ap.add_argument("--grade-timeout", type=int, default=300, help="per-task grading timeout in seconds (default 300)")
    ap.add_argument("--ref", default=None, help="free-form subject revision (e.g. megacook git SHA of the change under test)")
    ap.add_argument("--router-url", default=None, help="router base URL for /stats usage snapshots (e.g. http://127.0.0.1:8787)")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON on stdout")
    args = ap.parse_args()

    if args.builder == "control:mutant" and not args.mutant_id:
        ap.error("--builder control:mutant requires --mutant-id")
    if args.builder not in ("control:noop", "control:oracle", "control:mutant") and args.mutant_id:
        ap.error("--mutant-id is only valid with --builder control:mutant")

    tasks = load_tasks(args.task)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.label = args.label or f"run-{stamp}"
    if args.builder in ("control:noop", "control:oracle"):
        args.builder_label = args.builder
        args.builder_cmd = None
    elif args.builder == "control:mutant":
        args.builder_label = f"control:mutant:{args.mutant_id}"
        args.builder_cmd = None
    else:
        args.builder_label = args.builder
        args.builder_cmd = args.builder

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts_root = Path(args.artifacts_dir) if args.artifacts_dir else out_path.parent / "artifacts" / re.sub(r"[^A-Za-z0-9._-]", "_", args.label)
    artifacts_root.mkdir(parents=True, exist_ok=True)

    suite_sha = suite_hash(load_tasks(None))
    temp_root = None
    if args.workroot:
        workroot = Path(args.workroot)
        workroot.mkdir(parents=True, exist_ok=True)
    else:
        temp_root = tempfile.mkdtemp(prefix="vibe-eval-")
        workroot = Path(temp_root)

    rows = []
    started = time.time()
    try:
        for rep in range(1, args.rep + 1):
            for t in tasks:
                try:
                    row = measure_task(t, args, suite_sha, workroot, artifacts_root, rep)
                except Exception as e:  # runner bug or environmental failure: record, don't lose the run
                    row = {
                        "ts": utc_now(),
                        "run_id": args.label,
                        "rep": rep,
                        "suite_version": SUITE_VERSION,
                        "suite_sha256": suite_sha,
                        "task_id": t["id"],
                        "kind": t["kind"],
                        "builder": args.builder_label,
                        "subject_ref": args.ref,
                        "pass": False,
                        "pass_rate": 0.0,
                        "checks": {"passed": 0, "total": 0},
                        "tests": {"passed": 0, "total": 0},
                        "visual": None,
                        "time_s": None,
                        "build_s": None,
                        "grade_s": None,
                        "tokens": None,
                        "tokens_source": None,
                        "retries": None,
                        "conflicts": None,
                        "builder_meta": None,
                        "builder_meta_error": None,
                        "router_usage_delta": None,
                        "failing_checks": [],
                        "artifacts": [],
                        "errors": [f"runner error: {type(e).__name__}: {e}"],
                    }
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                status = "PASS" if row["pass"] else "FAIL"
                print(
                    f"[{args.label}] {status} {t['id']} rate={row['pass_rate']:.2f} "
                    f"checks={row['checks']['passed']}/{row['checks']['total']} "
                    f"tests={row['tests']['passed']}/{row['tests']['total']} "
                    f"visual={('-' if not row['visual'] else str(row['visual']['passed']) + '/' + str(row['visual']['total']))} "
                    f"time={row['time_s']}s",
                    file=sys.stderr,
                    flush=True,
                )
                if row["errors"]:
                    for e in row["errors"]:
                        print(f"    error: {str(e)[:300]}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print("interrupted; partial rows already written", file=sys.stderr)
        return 130
    finally:
        if temp_root and not args.keep:
            shutil.rmtree(temp_root, ignore_errors=True)
        elif temp_root:
            print(f"workdirs kept under {workroot}", file=sys.stderr)

    summary = summarise(rows)
    dur = round(time.time() - started, 2)
    if args.json:
        print(json.dumps({"label": args.label, "rows": len(rows), "duration_s": dur, "summary": summary}, indent=2))
    else:
        print(f"\nrun {args.label}: {len(rows)} rows in {dur}s -> {out_path}")
        for label, s in summary.items():
            print(
                f"  tasks fully passed: {s['tasks_passed']}/{s['rows']}  mean task pass_rate: {s['mean_pass_rate']}  "
                f"mean time: {s['mean_time_s']}s  tokens: {s['tokens_sum']} (missing on {s['tokens_missing']} rows)  "
                f"retries: {s['retries_sum']} (missing on {s['retries_missing']})  conflicts: {s['conflicts_sum']} "
                f"(missing on {s['conflicts_missing']})  rows with errors: {s['errors']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
