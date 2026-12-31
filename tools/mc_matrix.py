#!/usr/bin/env python3
"""Run the megacook full pytest suite across main and every ahead-of-main branch.

Each ref gets its own detached scratch worktree under
~/.hermes/cache/scratch/matrix/<name> (never inside the clone), the suite runs
with the fork's venv python from inside that worktree after a probe proves
`megacook` is imported from the worktree itself (an editable install would
otherwise silently test the clone), and one JSON row per ref is appended to
~/bigz-work/megacook-fleet/MATRIX.jsonl.

Usage:
    python tools/mc_matrix.py                 # main + 10 most recent ahead branches
    python tools/mc_matrix.py --all           # no --limit cap
    python tools/mc_matrix.py --refs main refs/remotes/origin/foo
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKROOT = Path.home() / ".hermes/cache/scratch/matrix"
DEFAULT_JSONL = Path.home() / "bigz-work/megacook-fleet/MATRIX.jsonl"
BASE_CANDIDATES = ("refs/remotes/upstream/main", "main")
SKIP_RE = re.compile(r"dependabot|/HEAD$")


def git(*args, check=True, timeout=120):
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=check, text=True,
        capture_output=True, timeout=timeout)


def resolve_base():
    for cand in BASE_CANDIDATES:
        r = git("rev-parse", "--verify", "-q", cand + "^{commit}", check=False)
        if r.returncode == 0:
            return cand
    raise SystemExit("no base ref (upstream/main or main) found")


def ahead_count(base, ref):
    r = git("rev-list", "--count", f"{base}..{ref}", check=False)
    return int(r.stdout.strip() or 0) if r.returncode == 0 else 0


def list_refs(base, since_days=None, limit=10, explicit=None):
    """Return (rows, remaining). rows = [{'ref','sha','label','committed'}...]"""
    if explicit:
        out = []
        for ref in explicit:
            r = git("rev-parse", "--verify", "-q", ref + "^{commit}", check=False)
            if r.returncode != 0:
                raise SystemExit(f"unknown ref: {ref}")
            c = git("log", "-1", "--format=%ct", r.stdout.strip()).stdout.strip()
            out.append({"ref": ref, "sha": r.stdout.strip(), "label": ref,
                        "committed": int(c or 0)})
        return out, 0

    base_sha = git("rev-parse", base).stdout.strip()
    base_ct = int(git("log", "-1", "--format=%ct", base_sha).stdout.strip() or 0)
    rows = [{"ref": base, "sha": base_sha, "label": "main", "committed": base_ct}]
    fmt = "%(refname)%00%(objectname)%00%(committerdate:unix)"
    raw = git("for-each-ref", f"--format={fmt}", "refs/remotes/origin",
              "refs/remotes/upstream", check=False).stdout
    seen = set()           # short branch names already taken (prefer newest commit)
    cand = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        ref, sha, ct = (line.split("\x00") + ["", "", ""])[:3]
        if SKIP_RE.search(ref) or ref == base:
            continue
        short = ref.split("/", 3)[-1] if "/" in ref else ref
        short = ref[len("refs/remotes/"):] if ref.startswith("refs/remotes/") else ref
        short = short.split("/", 1)[1] if "/" in short else short
        try:
            ct = int(ct)
        except ValueError:
            ct = 0
        n = ahead_count(base_sha, ref)
        if n <= 0:
            continue
        if since_days is not None and (base_ct - ct) > since_days * 86400:
            continue
        cand.append({"ref": ref, "sha": sha, "label": ref.replace("refs/remotes/", ""),
                     "branch": short, "committed": ct, "ahead": n})
    cand.sort(key=lambda r: r["committed"], reverse=True)
    for r in cand:
        if r["branch"] in seen:
            continue
        seen.add(r["branch"])
        rows.append(r)
    remaining = 0
    if limit and limit > 0 and len(rows) - 1 > limit:
        remaining = len(rows) - 1 - limit
        rows = rows[: 1 + limit]
    return rows, remaining


def safe_name(label):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-")[:80]


def ensure_worktree(path: Path, sha: str):
    if path.exists():
        subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(path)],
                       capture_output=True, text=True)
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
        git("worktree", "prune", check=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    r = git("worktree", "add", "--detach", str(path), sha, timeout=300, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"worktree add failed: {r.stderr.strip()[:300]}")


def remove_worktree(path: Path):
    subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(path)],
                   capture_output=True, text=True)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    git("worktree", "prune", check=False)


def clean_env():
    env = dict(os.environ)
    for key in ("PYTHONPATH", "MEGACOOK_DEV_CONFIG"):
        env.pop(key, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def parse_summary(text):
    counts = {"passed": None, "failed": None, "skipped": None, "errors": None}
    for key, pat in (("passed", r"(\d+) passed"), ("failed", r"(\d+) failed"),
                     ("skipped", r"(\d+) skipped"), ("errors", r"(\d+) errors?")):
        found = re.findall(pat, text)
        if found:
            counts[key] = int(found[-1])
    first_failure = ""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("FAILED ") or s.startswith("ERROR "):
            first_failure = s[:300]
            break
    if not first_failure:
        tail = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if tail:
            first_failure = tail[-1][:300]
    return counts, first_failure


def run_one(row, workroot: Path, timeout: int, keep_failed: bool):
    label = row["label"]
    path = workroot / safe_name(label)
    started = time.time()
    res = {"ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "ref": row["ref"], "label": label, "sha": row["sha"],
           "ahead": row.get("ahead"), "status": "error", "probe_ok": False,
           "passed": None, "failed": None, "skipped": None, "errors": None,
           "seconds": None, "first_failure": ""}
    try:
        ensure_worktree(path, row["sha"])
        py = ROOT / ".venv/bin/python"
        py = str(py) if py.exists() else sys.executable
        # Probe: prove the worktree's own megacook gets imported from here.
        probe = subprocess.run(
            [py, "-c", "import megacook; print(megacook.__file__)"],
            cwd=str(path), env=clean_env(), text=True, capture_output=True, timeout=60)
        imported = (probe.stdout.strip().splitlines() or [""])[-1]
        probe_ok = probe.returncode == 0 and os.path.realpath(imported).startswith(
            os.path.realpath(str(path)) + os.sep)
        res["probe_ok"] = probe_ok
        if not probe_ok:
            res["status"] = "probe_failed"
            res["first_failure"] = (probe.stderr.strip() or imported or "probe failed")[:300]
            return res
        cmd = [py, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        proc = subprocess.Popen(
            cmd, cwd=str(path), env=clean_env(), text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=timeout)
            counts, first = parse_summary(out or "")
            res.update(counts)
            res["first_failure"] = first
            res["status"] = "pass" if proc.returncode == 0 else "fail"
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, _ = proc.communicate()
            res["status"] = "timeout"
            res["first_failure"] = f"pytest exceeded {timeout}s"
        if res["status"] == "pass" or not keep_failed:
            remove_worktree(path)
        else:
            res["worktree"] = str(path)
    except Exception as exc:  # noqa: BLE001
        res["first_failure"] = f"{type(exc).__name__}: {exc}"[:300]
        if not keep_failed:
            remove_worktree(path)
        else:
            res["worktree"] = str(path)
    res["seconds"] = round(time.time() - started, 1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refs", nargs="*", help="explicit refs (default: main + ahead branches)")
    ap.add_argument("--all", action="store_true", help="do not cap at --limit")
    ap.add_argument("--limit", type=int, default=10, help="most recent ahead branches (0 = all)")
    ap.add_argument("--since-days", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=600, help="per-branch pytest timeout (s)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    ap.add_argument("--workroot", type=Path, default=DEFAULT_WORKROOT)
    ap.add_argument("--keep-failed", action="store_true")
    ap.add_argument("--remaining", type=int, default=None, help="recorded 'remaining' hints")
    args = ap.parse_args(argv)

    base = resolve_base()
    limit = 0 if args.all else args.limit
    rows, remaining = list_refs(base, since_days=args.since_days, limit=limit,
                                explicit=args.refs)
    if args.remaining is not None:
        remaining = args.remaining
    print(f"base={base} refs={len(rows)} remaining={remaining}", flush=True)
    for row in rows:
        print(f"  {row['label']} {row['sha'][:8]} ahead={row.get('ahead', 0)}", flush=True)

    args.jsonl.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with cf.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = {pool.submit(run_one, r, args.workroot, args.timeout, args.keep_failed): r
                for r in rows}
        for fut in cf.as_completed(futs):
            res = fut.result()
            res["remaining"] = remaining
            results.append(res)
            with args.jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(res, sort_keys=True) + "\n")
            print(f"[{res['status']}] {res['label']} passed={res['passed']} "
                  f"failed={res['failed']} skipped={res['skipped']} "
                  f"{res['seconds']}s {res['first_failure'][:90]}", flush=True)

    order = {r["label"]: i for i, r in enumerate(rows)}
    results.sort(key=lambda r: order.get(r["label"], 999))
    print("\nSUMMARY")
    for res in results:
        print(f"{res['status']:12} {res['label']:48} "
              f"p={res['passed']} f={res['failed']} s={res['skipped']} {res['seconds']}s")
    if remaining:
        print(f"remaining={remaining}")
    bad = [r for r in results if r["status"] != "pass"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
