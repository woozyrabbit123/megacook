"""Automatic consult hooks: PR review, stuck, before-done, nightly.

The trigger decisions are pure functions of time, counters and the hook state file, so they
can be tested and so a hook fires when it should and not repeatedly:

* **stuck**        -- 15+ minutes since first failure, or 2+ failed attempts;
* **pr-review**    -- a new head SHA on an open, non-draft PR;
* **before-done**  -- before a done claim (one consult per distinct claim);
* **nightly**      -- once a day at the configured UTC hour, draining a question queue.

``dispatch_hook`` evaluates one hook and, when due and not in dry-run mode, calls the
consult runner.  A hook is marked seen only after the runner succeeds, so a transport
failure retries next time instead of silently swallowing the trigger.  A *permanent*
guard refusal (privacy or size, deterministic for the same input) is recorded in
``refused`` so a poller does not retry it forever; a rate-limit refusal stays transient
and retries on a later poll; a pr-review refusal carries the body's hash, so an edited
PR body retries once at the same head SHA.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import stat
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import state_home
from .errors import PolicyRefusal, UsageError
from .guard import redact

DEFAULT_STUCK_MINUTES = 15
DEFAULT_FAIL_THRESHOLD = 2
DEFAULT_NIGHTLY_HOUR = 3
KINDS = ("stuck", "pr-review", "before-done", "nightly")


def _parse_ts(value, *, name: str = "ts") -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise UsageError(f"{name}: cannot parse timestamp {value!r}") from None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# -- pure trigger rules ------------------------------------------------------------------

def stuck_due(first_failure=None, attempts: int = 0, now: float | None = None, *,
              stuck_minutes: float = DEFAULT_STUCK_MINUTES,
              fail_threshold: int = DEFAULT_FAIL_THRESHOLD) -> dict:
    """Due when attempts >= fail_threshold, or elapsed since first failure >= stuck_minutes."""
    now = datetime.now(timezone.utc).timestamp() if now is None else float(now)
    ts = _parse_ts(first_failure, name="first-failure")
    if attempts < 0:
        raise UsageError("attempts cannot be negative")
    elapsed = None if ts is None else max(0.0, now - ts)
    if attempts >= fail_threshold:
        return {"due": True, "reason": f"{attempts} failed attempts (threshold {fail_threshold})",
                "attempts": attempts, "elapsed_minutes": None if elapsed is None
                else round(elapsed / 60, 1)}
    if elapsed is not None and elapsed >= stuck_minutes * 60:
        return {"due": True,
                "reason": f"stuck {elapsed / 60:.1f} min (threshold {stuck_minutes:g} min)",
                "attempts": attempts, "elapsed_minutes": round(elapsed / 60, 1)}
    if elapsed is None:
        reason = f"{attempts} attempt(s) and no first-failure time"
    else:
        left = stuck_minutes * 60 - elapsed
        reason = f"not stuck yet: {elapsed / 60:.1f} min elapsed, {left / 60:.1f} min left"
    return {"due": False, "reason": reason, "attempts": attempts,
            "elapsed_minutes": None if elapsed is None else round(elapsed / 60, 1)}


def pr_key(repo: str, pr_number, head_sha: str) -> str:
    return f"{repo}#{pr_number}@{head_sha}"


def pr_review_due(repo: str, pr_number, head_sha: str, *, state: str = "OPEN",
                  draft: bool = False, seen: dict | None = None) -> dict:
    if not repo or not head_sha:
        raise UsageError("pr-review needs repo and head_sha")
    state_up = (state or "OPEN").upper()
    if state_up != "OPEN":
        return {"due": False, "reason": f"PR state is {state_up}", "key": None}
    if draft:
        return {"due": False, "reason": "PR is a draft", "key": None}
    key = pr_key(repo, pr_number, head_sha[:12])
    if seen and key in seen:
        return {"due": False, "reason": "already consulted for this head", "key": key}
    return {"due": True, "reason": f"new head {head_sha[:8]} on {repo}#{pr_number}", "key": key}


def claim_key(claim_text: str) -> str:
    return hashlib.sha256(claim_text.strip().encode("utf-8")).hexdigest()[:16]


def stuck_episode_key(stuck_key=None, first_failure=None) -> str:
    """Deterministic id for one stuck episode ("" when neither input names one).

    An explicit ``stuck_key`` wins; otherwise the first-failure time identifies the
    episode, normalised to UTC ISO so ``1798666000`` and its ISO form collide.
    """
    key = str(stuck_key).strip() if stuck_key not in (None, "") else ""
    if key:
        return key
    if first_failure not in (None, ""):
        epoch = _parse_ts(first_failure, name="first-failure")
        return "since:" + (_iso(epoch) or str(first_failure).strip())
    return ""


PR_REVIEW_DIFF_BUDGET = 20_000
PR_REVIEW_BODY_BUDGET = 8_000


def body_digest(body: str, budget: int = PR_REVIEW_BODY_BUDGET) -> str:
    """PR body for a review pack: guard findings neutralised, oversize bodies capped.

    A PR body is quoted text the seats must read (it often cites paths and commands),
    so guard findings are replaced with a placeholder by :func:`guard.redact` rather
    than refusing the review; the pack is still scanned after assembly.
    """
    if not body:
        return "(no body supplied)"
    text = redact(body)
    if len(text) <= budget:
        return text
    return (text[:budget].rstrip()
            + f"\n... [body is {len(text)} chars, truncated at {budget}]")


def diff_digest(diff: str, budget: int = PR_REVIEW_DIFF_BUDGET) -> str:
    """The diff itself when it fits ``budget`` chars, else a per-file size summary.

    The summary never truncates mid-hunk (a half diff invites the seats to review text
    that is not there); it keeps a very large PR inside the 40,000-char pack cap.
    """
    if not diff:
        return "(no diff supplied)"
    if len(diff) <= budget:
        return diff
    files: list[tuple[str, int, int]] = []
    name, plus, minus = None, 0, 0
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            if name is not None:
                files.append((name, plus, minus))
            parts = line.split()
            raw = parts[2] if len(parts) > 2 else "?"
            name = raw[2:] if raw.startswith("a/") else raw
            plus = minus = 0
        elif line.startswith("+++") or line.startswith("---"):
            continue
        elif line.startswith("+"):
            plus += 1
        elif line.startswith("-"):
            minus += 1
    if name is not None:
        files.append((name, plus, minus))
    add = sum(p for _, p, _ in files)
    rem = sum(m for _, _, m in files)
    head = (f"[full diff is {len(diff)} chars (digest budget {budget}); "
            f"{len(files)} files, +{add}/-{rem} — per-file summary only]")
    rows = [f"  {n} (+{p}/-{m})" for n, p, m in files[:200]]
    if len(files) > 200:
        rows.append(f"  ... and {len(files) - 200} more files")
    return "\n".join([head] + rows)


def _guard_refusal_is_permanent(exc: PolicyRefusal) -> bool:
    """Rate-limit refusals clear on their own; privacy/size refusals are deterministic."""
    return "rate limit" not in str(exc).lower()


def before_done_due(claim_text: str, seen: dict | None = None) -> dict:
    if not (claim_text or "").strip():
        raise UsageError("before-done needs a claim")
    key = claim_key(claim_text)
    if seen and key in seen:
        return {"due": False, "reason": "already consulted for this claim", "key": key}
    return {"due": True, "reason": "done claim has not been consulted", "key": key}


def _scheduled_today(now_dt: datetime, hour_utc: int) -> datetime:
    hour_utc = int(hour_utc) % 24
    return now_dt.replace(hour=hour_utc, minute=0, second=0, microsecond=0)


def nightly_due(now: float | None = None, last_run=None, *,
                hour_utc: int = DEFAULT_NIGHTLY_HOUR) -> dict:
    now = datetime.now(timezone.utc).timestamp() if now is None else float(now)
    now_dt = datetime.fromtimestamp(now, tz=timezone.utc)
    slot = _scheduled_today(now_dt, hour_utc)
    if now_dt < slot:
        slot = slot - timedelta(days=1)
    last = _parse_ts(last_run, name="last-run")
    if last is not None and last >= slot.timestamp():
        return {"due": False, "reason": f"already ran for the {_iso(slot.timestamp())} slot",
                "slot": _iso(slot.timestamp())}
    return {"due": True, "reason": f"nightly slot {_iso(slot.timestamp())} has not run",
            "slot": _iso(slot.timestamp())}


# -- state -------------------------------------------------------------------------------
#
# HookState is the dedupe guard against consulting the same PR head, done
# claim, stuck episode or nightly question twice, so its file (and the
# nightly queue) fail closed: a genuinely missing file means "nothing seen
# yet", but a present file that is planted (symlink/hardlink/FIFO), oversized,
# non-UTF8, duplicate-key, NaN/Infinity, deeply nested or schema-invalid
# raises UsageError instead of silently resetting the seen-marks or crashing
# with a raw RecursionError/TypeError. Writers are serialised with a flock on
# the state directory inode (no sidecar file) so concurrent hook processes
# cannot load-modify-replace over each other's marks.

MAX_HOOK_STATE_BYTES = 8 * 1024 * 1024
MAX_QUEUE_BYTES = 4 * 1024 * 1024
MAX_QUEUE_ENTRIES = 10_000
_STATE_SECTIONS = ("pr_seen", "done_seen", "reset_seen", "nightly_seen")


def _no_duplicates(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate key {key!r}")
        data[key] = value
    return data


def _reject_constant(name):
    raise ValueError(f"non-finite constant {name}")


def _strict_loads(text: str):
    return json.loads(text, object_pairs_hook=_no_duplicates,
                      parse_constant=_reject_constant)


def _read_bounded(path: Path, cap: int, what: str) -> bytes | None:
    """Bytes of a private regular file, None only when genuinely absent.

    No-follow + O_NONBLOCK so a planted symlink is refused (a dangling one
    included: it must not read as "no state") and a planted FIFO cannot hang
    the open; hardlinks and oversized files are refused before reading.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise UsageError(f"cannot parse {path}: {what} cannot be opened safely: {exc}") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise UsageError(f"cannot parse {path}: {what} is not a private regular file")
        if info.st_size > cap:
            raise UsageError(
                f"cannot parse {path}: {what} is {info.st_size} bytes, over the {cap}-byte cap")
        chunks = []
        remaining = cap + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except UsageError:
        raise
    except OSError as exc:
        raise UsageError(f"cannot parse {path}: {what} cannot be read: {exc}") from None
    finally:
        os.close(fd)
    if len(raw) > cap:
        raise UsageError(f"cannot parse {path}: {what} exceeds the {cap}-byte cap")
    return raw


def _clean_str(value) -> bool:
    """A string that round-trips as UTF-8 (no lone surrogates)."""
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _validate_state(data, path: Path) -> dict:
    if not isinstance(data, dict):
        raise UsageError(f"{path}: expected a JSON object")
    for key in (*_STATE_SECTIONS, "refused"):
        data.setdefault(key, {})
    data.setdefault("nightly_last", None)
    for section in _STATE_SECTIONS:
        bucket = data[section]
        if not isinstance(bucket, dict):
            raise UsageError(f"cannot parse {path}: {section} must be an object")
        for key, value in bucket.items():
            if not _clean_str(key) or not key or not _clean_str(value):
                raise UsageError(
                    f"cannot parse {path}: {section} must map strings to strings")
    refused = data["refused"]
    if not isinstance(refused, dict):
        raise UsageError(f"cannot parse {path}: refused must be an object")
    for key, row in refused.items():
        if not _clean_str(key) or not key or not isinstance(row, dict):
            raise UsageError(f"cannot parse {path}: refused must map strings to objects")
        for field in ("ts", "reason", "body_sha"):
            if field in row and not _clean_str(row[field]):
                raise UsageError(
                    f"cannot parse {path}: refused[{key!r}].{field} must be a string")
    if data["nightly_last"] is not None and not _clean_str(data["nightly_last"]):
        raise UsageError(f"cannot parse {path}: nightly_last must be a string or null")
    return data


class HookState:
    def __init__(self, home: Path | str | None = None):
        self.home = Path(home).expanduser() if home else state_home()
        self.path = self.home / "hooks-state.json"

    def load(self) -> dict:
        raw = _read_bounded(self.path, MAX_HOOK_STATE_BYTES, "hooks state")
        if raw is None:
            return {"pr_seen": {}, "done_seen": {}, "reset_seen": {}, "refused": {},
                    "nightly_last": None, "nightly_seen": {}}
        try:
            data = _strict_loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise UsageError(f"cannot parse {self.path}: {exc}") from None
        return _validate_state(data, self.path)

    def _update(self, mutate) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Flock the directory inode: serialises writers across processes and
        # threads, leaves no sidecar, and survives the state file being
        # atomically replaced underneath it.
        dir_fd = os.open(self.path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            fcntl.flock(dir_fd, fcntl.LOCK_EX)
            try:
                data = self.load()
                mutate(data)
                _validate_state(data, self.path)
                fd, tmp = tempfile.mkstemp(prefix=self.path.name + ".",
                                           dir=str(self.path.parent))
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        json.dump(data, fh, indent=1, sort_keys=True, allow_nan=False)
                        fh.write("\n")
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.replace(tmp, self.path)
                except BaseException:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    raise
                try:  # make the rename durable where the platform allows it
                    os.fsync(dir_fd)
                except OSError:
                    pass
                return data
            finally:
                fcntl.flock(dir_fd, fcntl.LOCK_UN)
        finally:
            os.close(dir_fd)

    def mark_pr_seen(self, key: str, ts: str) -> None:
        self._update(lambda d: d["pr_seen"].__setitem__(key, ts))

    def mark_claim_seen(self, key: str, ts: str) -> None:
        self._update(lambda d: d["done_seen"].__setitem__(key, ts))

    def mark_reset_seen(self, key: str, ts: str) -> None:
        self._update(lambda d: d["reset_seen"].__setitem__(key, ts))

    def mark_refused(self, key: str, ts: str, reason: str, body_sha: str | None = None) -> None:
        def mutate(d):
            row = {"ts": ts, "reason": str(reason)[:200]}
            if body_sha:
                row["body_sha"] = body_sha
            d["refused"][key] = row
        self._update(mutate)

    def mark_nightly(self, slot_iso: str, question_hash: str) -> None:
        def mutate(d):
            d["nightly_last"] = slot_iso
            d["nightly_seen"][question_hash] = slot_iso
        self._update(mutate)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _write_context(home: Path, name: str, text: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:80]
    path = home / "hook-context" / f"{safe}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def _default_runner(**kwargs):
    from .seats import run_consult
    return run_consult(**kwargs)


def collect_pr(repo: str, pr_number: int) -> dict:
    """Read PR metadata and diff through the gh CLI (no mutation)."""
    try:
        meta = subprocess.run(
            ["gh", "pr", "view", str(pr_number), "--repo", repo,
             "--json", "title,body,headRefOid,state,isDraft,url"],
            capture_output=True, text=True, timeout=60)
        diff = subprocess.run(
            ["gh", "pr", "diff", str(pr_number), "--repo", repo],
            capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise UsageError(f"cannot run gh: {exc}") from None
    if meta.returncode != 0:
        raise UsageError(f"gh pr view failed: {meta.stderr.strip()[:300]}")
    if diff.returncode != 0:
        raise UsageError(f"gh pr diff failed: {diff.stderr.strip()[:300]}")
    try:
        info = json.loads(meta.stdout)
    except ValueError as exc:
        raise UsageError(f"gh pr view returned invalid JSON: {exc}") from None
    return {"repo": repo, "pr_number": int(pr_number), "title": info.get("title", ""),
            "body": info.get("body", "") or "", "head_sha": info.get("headRefOid", ""),
            "state": info.get("state", "OPEN"), "draft": bool(info.get("isDraft")),
            "url": info.get("url", ""), "diff": diff.stdout or ""}


def _read_queue(path: Path) -> list[dict]:
    raw = _read_bounded(path, MAX_QUEUE_BYTES, "nightly queue")
    if raw is None:
        return []
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UsageError(f"{path}: nightly queue is not valid UTF-8 ({exc})") from None
    rows: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            row = _strict_loads(stripped)
        except (ValueError, RecursionError) as exc:
            raise UsageError(f"{path}:{lineno}: invalid JSON ({exc})") from None
        if not isinstance(row, dict) or not _clean_str(row.get("question")) \
                or not row["question"].strip():
            raise UsageError(
                f"{path}:{lineno}: a nightly entry needs a question (non-empty string)")
        context_files = row.get("context_files")
        if context_files is not None and (
                not isinstance(context_files, list)
                or not all(_clean_str(p) and p.strip() for p in context_files)):
            raise UsageError(
                f"{path}:{lineno}: context_files must be a list of non-empty strings")
        for field in ("context", "item"):
            if field in row and row[field] is not None and not _clean_str(row[field]):
                raise UsageError(f"{path}:{lineno}: {field} must be a string")
        rows.append(row)
        if len(rows) > MAX_QUEUE_ENTRIES:
            raise UsageError(
                f"{path}: nightly queue has over {MAX_QUEUE_ENTRIES} entries")
    return rows


# -- dispatch ----------------------------------------------------------------------------

def dispatch_hook(kind: str, *, params: dict | None = None, home: Path | str | None = None,
                  now: float | None = None, dry_run: bool = False,
                  runner=None, state: HookState | None = None) -> dict:
    """Evaluate one hook; run a consult when due (unless ``dry_run``).

    ``params`` per kind:
      stuck:       first_failure, attempts, question, context_files, seats, item, stuck_key
      pr-review:   repo, pr_number, head_sha, state, draft, title, body, diff, url, seats,
                   max_chars (optional cap passed to the consult run)
      before-done: claim, evidence (text), seats, item
      nightly:     queue (path override), seats
    """
    if kind not in KINDS:
        raise UsageError(f"unknown hook {kind!r}; expected one of {', '.join(KINDS)}")
    params = dict(params or {})
    home_path = Path(home).expanduser() if home else state_home()
    state = state or HookState(home_path)
    data = state.load()
    runner = runner or _default_runner
    now_epoch = datetime.now(timezone.utc).timestamp() if now is None else float(now)
    now_iso = _iso(now_epoch) or ""

    if kind == "stuck":
        decision = stuck_due(params.get("first_failure"), int(params.get("attempts") or 0),
                             now_epoch)
        out = {"hook": kind, **decision}
        key = (stuck_episode_key(params.get("stuck_key"), params.get("first_failure"))
               if decision["due"] else "")
        if key:
            out["key"] = key
            if key in data["reset_seen"] or key in data["refused"]:
                out.update({"due": False, "ran": False,
                            "reason": f"already consulted for stuck episode {key}"})
                return out
        if not decision["due"] or dry_run:
            out["ran"] = False
            return out
        question = params.get("question") or (
            "We are stuck on this problem. Attack it: what is the most likely root cause, "
            "the cheapest test that discriminates it, and what have we not tried?")
        try:
            run = runner(question=question, item=params.get("item") or "stuck",
                         context_files=list(params.get("context_files") or []),
                         seats=params.get("seats"))
        except PolicyRefusal as exc:
            if not _guard_refusal_is_permanent(exc):
                raise
            if key:
                state.mark_refused(key, now_iso, str(exc))
            out.update({"ran": False, "refused": str(exc)})
            return out
        if key:
            state.mark_reset_seen(key, now_iso)
        out.update({"ran": True, "run": run})
        return out

    if kind == "pr-review":
        body_sha = _sha(params.get("body") or "")
        # A refusal recorded for a body that has since been edited no longer blocks:
        # the content hash is part of the refusal, so an edited body retries once.
        refused_seen = {
            key: row for key, row in data["refused"].items()
            if not (isinstance(row, dict) and row.get("body_sha")
                    and str(row.get("body_sha")) != body_sha)
        }
        decision = pr_review_due(params.get("repo", ""), params.get("pr_number", ""),
                                 params.get("head_sha", ""), state=params.get("state", "OPEN"),
                                 draft=bool(params.get("draft")),
                                 seen={**data["pr_seen"], **refused_seen})
        out = {"hook": kind, **decision}
        if not decision["due"] or dry_run:
            out["ran"] = False
            return out
        context = (
            f"# PR {params.get('repo')}#{params.get('pr_number')}: {params.get('title', '')}\n"
            f"URL: {params.get('url', '')}\nHEAD: {params.get('head_sha', '')}\n\n"
            f"## Body\n{body_digest(params.get('body') or '')}\n\n## Diff\n"
            f"{diff_digest(params.get('diff', '') or '')}\n"
        )
        path = _write_context(home_path, f"pr-{decision['key']}", context)
        question = (
            "Review this pull request before it goes further. Attack it: what is wrong, "
            "what is missing, what regression test would fail first? Propose the smallest "
            "fix if there is a defect, and name a different design if one is clearly better.")
        extra = {}
        if params.get("max_chars") not in (None, ""):
            extra["max_chars"] = int(params["max_chars"])
        try:
            run = runner(question=question, item=f"{params.get('repo')}#{params.get('pr_number')}",
                         context_files=[str(path)], seats=params.get("seats"), **extra)
        except PolicyRefusal as exc:
            if not _guard_refusal_is_permanent(exc):
                raise
            if decision.get("key"):
                state.mark_refused(decision["key"], now_iso, str(exc), body_sha=body_sha)
            out.update({"ran": False, "refused": str(exc)})
            return out
        if decision.get("key"):
            state.mark_pr_seen(decision["key"], now_iso)
        out.update({"ran": True, "run": run})
        return out

    if kind == "before-done":
        claim = params.get("claim", "")
        decision = before_done_due(claim, {**data["done_seen"], **data["refused"]})
        out = {"hook": kind, **decision}
        if not decision["due"] or dry_run:
            out["ran"] = False
            return out
        evidence = params.get("evidence") or "(no evidence text supplied)"
        context = f"# DONE CLAIM\n{claim}\n\n# EVIDENCE SUPPLIED\n{evidence}\n"
        path = _write_context(home_path, f"claim-{decision['key']}", context)
        question = (
            "This is a DONE CLAIM with the evidence supplied so far. Attack it: is the "
            "claim proven by live output, or is something only asserted? Name the cheapest "
            "command or test that would prove or falsify it, and say UNPROVEN if the "
            "evidence is missing.")
        try:
            run = runner(question=question, item=params.get("item") or "done-claim",
                         context_files=[str(path)], seats=params.get("seats"))
        except PolicyRefusal as exc:
            if not _guard_refusal_is_permanent(exc):
                raise
            state.mark_refused(decision["key"], now_iso, str(exc))
            out.update({"ran": False, "refused": str(exc)})
            return out
        state.mark_claim_seen(decision["key"], now_iso)
        out.update({"ran": True, "run": run})
        return out

    # nightly
    decision = nightly_due(now_epoch, data.get("nightly_last"))
    out = {"hook": kind, **decision}
    if not decision["due"] or dry_run:
        out["ran"] = False
        return out
    queue_path = Path(params.get("queue") or (home_path / "nightly-queue.jsonl")).expanduser()
    entries = _read_queue(queue_path)
    pick = None
    for entry in entries:
        qhash = _sha(str(entry.get("question", "")))
        if qhash not in data["nightly_seen"] and f"nightly:{qhash}" not in data["refused"]:
            pick = (entry, qhash)
            break
    if pick is None:
        out.update({"ran": False, "reason": decision["reason"] + "; nightly queue is empty "
                    "or fully answered"})
        return out
    entry, qhash = pick
    context_files = [str(Path(p).expanduser()) for p in entry.get("context_files") or []]
    if entry.get("context"):
        path = _write_context(home_path, f"nightly-{qhash}", str(entry["context"]))
        context_files.append(str(path))
    try:
        run = runner(question=str(entry["question"]),
                     item=str(entry.get("item") or "nightly"),
                     context_files=context_files, seats=params.get("seats"))
    except PolicyRefusal as exc:
        if not _guard_refusal_is_permanent(exc):
            raise
        state.mark_refused(f"nightly:{qhash}", now_iso, str(exc))
        out.update({"ran": False, "refused": str(exc)})
        return out
    state.mark_nightly(decision["slot"], qhash)
    out.update({"ran": True, "question": entry["question"], "run": run})
    return out


# -- offline due/overdue report ----------------------------------------------------------
#
# ``hooks_due_report`` answers "what is due, what is overdue, when is the next slot, and
# how much hook state is recorded" without dispatching anything: it claims no episode,
# sends nothing and writes nothing (a missing state home is reported, not created).
# The output carries only kinds, statuses, counts and validated times -- never state
# keys, refusal reasons, claim/body text or repo/head identifiers, any of which could
# embed private text.  Nightly due-ness is decidable from state alone; the other hooks
# need their trigger input, so without ``params`` they report ``due: None`` /
# ``input-required`` rather than a misleading False.

_DUE_REPORT_MAX_STATE_BYTES = 4 * 1024 * 1024
_DUE_REPORT_MAX_ENTRIES = 200_000
_DUE_REPORT_MAX_TEXT = 1_000_000
_DUE_REPORT_MAX_EPOCH = 4_102_444_800.0  # 2100-01-01T00:00:00Z
_STATE_BUCKETS = ("pr_seen", "done_seen", "reset_seen", "refused", "nightly_seen")


def _report_epoch(value) -> float | None:
    """Validated epoch for a state timestamp, or None when it is not a sane time."""
    if value is None or isinstance(value, bool) or isinstance(value, (dict, list)):
        return None
    try:
        epoch = _parse_ts(value, name="ts")
    except (UsageError, OverflowError, ValueError):
        return None
    if epoch is None or not math.isfinite(epoch):
        return None
    if not 0.0 <= epoch <= _DUE_REPORT_MAX_EPOCH:
        return None
    return epoch


def _strict_json_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _reject_json_constant(_name):
    raise ValueError("non-finite constant")


def _read_state_for_report(path: Path) -> tuple[dict, bool]:
    """Bounded, no-follow, read-only state load; (data, present).

    A symlinked, non-regular (FIFO/device/dir) or oversized state file fails closed
    instead of being followed, blocked on or slurped unbounded.  Error messages never
    echo file content or the path.
    """
    empty = {"pr_seen": {}, "done_seen": {}, "reset_seen": {}, "refused": {},
             "nightly_last": None, "nightly_seen": {}}
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return empty, False
    except OSError:
        raise UsageError("cannot read hook state") from None
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise UsageError("hook state is not a regular file")
    if info.st_size > _DUE_REPORT_MAX_STATE_BYTES:
        raise UsageError("hook state is too large to report on")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        raise UsageError("cannot read hook state") from None
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise UsageError("hook state is not a regular file")
        chunks, total = [], 0
        while total <= _DUE_REPORT_MAX_STATE_BYTES:
            chunk = os.read(fd, min(65_536, _DUE_REPORT_MAX_STATE_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except OSError:
        raise UsageError("cannot read hook state") from None
    finally:
        os.close(fd)
    if total > _DUE_REPORT_MAX_STATE_BYTES:
        raise UsageError("hook state is too large to report on")
    try:
        data = json.loads(b"".join(chunks).decode("utf-8"),
                          object_pairs_hook=_strict_json_object,
                          parse_constant=_reject_json_constant)
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise UsageError("hook state is corrupt") from None
    if not isinstance(data, dict):
        raise UsageError("hook state is corrupt: expected a JSON object")
    entries = 0
    for bucket in _STATE_BUCKETS:
        value = data.setdefault(bucket, {})
        if not isinstance(value, dict):
            raise UsageError("hook state is corrupt: a state bucket is not an object")
        entries += len(value)
    if entries > _DUE_REPORT_MAX_ENTRIES:
        raise UsageError("hook state is too large to report on")
    data.setdefault("nightly_last", None)
    return data, True


def _bucket_stats(bucket: dict, now_epoch: float) -> tuple[dict, int, int]:
    """(stats, invalid_timestamps, future_timestamps) for one state bucket."""
    last, invalid, future = None, 0, 0
    for value in bucket.values():
        epoch = _report_epoch(value.get("ts") if isinstance(value, dict) else value)
        if epoch is None:
            invalid += 1
            continue
        if epoch > now_epoch:
            future += 1
        if last is None or epoch > last:
            last = epoch
    return {"seen_count": len(bucket), "last_seen_at": _iso(last)}, invalid, future


def _seconds(value: float):
    return int(value) if float(value).is_integer() else round(value, 3)


def _report_now(now) -> float:
    if now is None:
        return datetime.now(timezone.utc).timestamp()
    if isinstance(now, bool) or not isinstance(now, (int, float)):
        raise UsageError("now must be an epoch number")
    try:
        epoch = float(now)
    except OverflowError:
        raise UsageError("now is out of range") from None
    if not math.isfinite(epoch) or not 0.0 <= epoch <= _DUE_REPORT_MAX_EPOCH:
        raise UsageError("now is out of range")
    return epoch


def _checked_params(params) -> dict:
    """Validate optional trigger inputs; text payloads (question/diff/evidence) are
    refused outright so the report can never echo them."""
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise UsageError("params must be an object")
    allowed = {"stuck": {"first_failure", "attempts", "stuck_key"},
               "pr-review": {"repo", "pr_number", "head_sha", "state", "draft", "body"},
               "before-done": {"claim"}}
    for kind, sub in params.items():
        if kind not in allowed:
            raise UsageError("params has an unknown hook kind")
        if not isinstance(sub, dict) or set(sub) - allowed[kind]:
            raise UsageError(f"params for {kind} has unknown fields")
    stuck = params.get("stuck") or {}
    attempts = stuck.get("attempts", 0)
    if isinstance(attempts, bool) or not isinstance(attempts, int) \
            or not 0 <= attempts <= 1_000_000_000:
        raise UsageError("stuck attempts must be a non-negative integer")
    if stuck.get("first_failure") is not None \
            and _report_epoch(stuck["first_failure"]) is None:
        raise UsageError("stuck first_failure is not a valid timestamp")
    if stuck.get("stuck_key") is not None and (
            not isinstance(stuck["stuck_key"], str) or len(stuck["stuck_key"]) > 512):
        raise UsageError("stuck_key must be a short string")
    pr = params.get("pr-review")
    if pr is not None:
        for field in ("repo", "head_sha"):
            if not isinstance(pr.get(field), str) or not pr[field] \
                    or len(pr[field]) > 512:
                raise UsageError(f"pr-review {field} must be a short string")
        number = pr.get("pr_number")
        if isinstance(number, bool) or not (
                (isinstance(number, int) and 0 <= number <= 10**12)
                or (isinstance(number, str) and number.isdigit() and len(number) <= 20)):
            raise UsageError("pr-review pr_number must be a non-negative integer")
        if pr.get("state") is not None and (
                not isinstance(pr["state"], str) or len(pr["state"]) > 32):
            raise UsageError("pr-review state must be a short string")
        if pr.get("draft") is not None and not isinstance(pr["draft"], bool):
            raise UsageError("pr-review draft must be a boolean")
        if pr.get("body") is not None and (
                not isinstance(pr["body"], str)
                or len(pr["body"]) > _DUE_REPORT_MAX_TEXT):
            raise UsageError("pr-review body is too large")
    claim = (params.get("before-done") or {}).get("claim")
    if "before-done" in params and (
            not isinstance(claim, str) or not claim.strip()
            or len(claim) > _DUE_REPORT_MAX_TEXT):
        raise UsageError("before-done claim must be non-empty text")
    return params


def hooks_due_report(home: Path | str | None = None, now: float | None = None, *,
                     hour_utc: int = DEFAULT_NIGHTLY_HOUR, params: dict | None = None,
                     state: HookState | None = None) -> dict:
    """Offline due/overdue report over the hook state; claims/sends/writes nothing.

    ``params`` optionally supplies trigger inputs (same shapes as ``dispatch_hook``
    minus text payloads): ``stuck`` {first_failure, attempts, stuck_key},
    ``pr-review`` {repo, pr_number, head_sha, state, draft, body} and
    ``before-done`` {claim}.  Inputs are hashed/compared only, never echoed.
    """
    now_epoch = _report_now(now)
    if isinstance(hour_utc, bool) or not isinstance(hour_utc, int):
        raise UsageError("hour_utc must be an integer")
    params = _checked_params(params)
    if state is not None and not isinstance(state, HookState):
        raise UsageError("state must be a HookState")
    if home is not None and not isinstance(home, (str, Path)):
        raise UsageError("home must be a path")
    state = state or HookState(home)
    data, present = _read_state_for_report(state.path)

    stats, invalid, future = {}, 0, 0
    for bucket in _STATE_BUCKETS:
        stats[bucket], bad, ahead = _bucket_stats(data[bucket], now_epoch)
        invalid += bad
        future += ahead
    refused = data["refused"]
    refused_nightly = sum(1 for key in refused if key.startswith("nightly:"))

    def row(bucket, status, due, next_due=None, due_since=None, overdue=None):
        return {"status": status, "due": due, "next_due_at": _iso(next_due),
                "due_since": _iso(due_since),
                "overdue_seconds": None if overdue is None else _seconds(overdue),
                **stats[bucket]}

    # stuck
    if "stuck" not in params:
        stuck_row = row("reset_seen", "input-required", None)
    else:
        sub = params["stuck"]
        first = _report_epoch(sub.get("first_failure"))
        attempts = sub.get("attempts", 0)
        key = stuck_episode_key(sub.get("stuck_key"), first)
        time_due_at = None if first is None else first + DEFAULT_STUCK_MINUTES * 60
        if key and key in data["reset_seen"]:
            stuck_row = row("reset_seen", "already-consulted", False)
        elif key and key in refused:
            stuck_row = row("reset_seen", "refused", False)
        elif attempts >= DEFAULT_FAIL_THRESHOLD or (
                time_due_at is not None and now_epoch >= time_due_at):
            since = time_due_at if attempts < DEFAULT_FAIL_THRESHOLD else None
            stuck_row = row("reset_seen", "due", True,
                            next_due=since if since is not None else now_epoch,
                            due_since=since,
                            overdue=None if since is None else now_epoch - since)
        else:
            stuck_row = row("reset_seen", "not-due", False, next_due=time_due_at)

    # pr-review
    if "pr-review" not in params:
        pr_row = row("pr_seen", "input-required", None)
    else:
        sub = params["pr-review"]
        if (sub.get("state") or "OPEN").upper() != "OPEN":
            pr_row = row("pr_seen", "not-open", False)
        elif sub.get("draft"):
            pr_row = row("pr_seen", "draft", False)
        else:
            key = pr_key(sub["repo"], sub["pr_number"], sub["head_sha"][:12])
            refusal = refused.get(key)
            if key in data["pr_seen"]:
                pr_row = row("pr_seen", "already-consulted", False)
            elif key in refused and isinstance(refusal, dict) \
                    and refusal.get("body_sha") and sub.get("body") is None:
                # An edited body would retry; without the body this is undecidable.
                pr_row = row("pr_seen", "refused-body-unknown", None)
            elif key in refused and not (
                    isinstance(refusal, dict) and refusal.get("body_sha")
                    and str(refusal["body_sha"]) != _sha(sub.get("body") or "")):
                pr_row = row("pr_seen", "refused", False)
            else:
                pr_row = row("pr_seen", "due", True, next_due=now_epoch)

    # before-done
    if "before-done" not in params:
        done_row = row("done_seen", "input-required", None)
    else:
        key = claim_key(params["before-done"]["claim"])
        if key in data["done_seen"]:
            done_row = row("done_seen", "already-consulted", False)
        elif key in refused:
            done_row = row("done_seen", "refused", False)
        else:
            done_row = row("done_seen", "due", True, next_due=now_epoch)

    # nightly: decidable from state alone
    if data["nightly_last"] is not None and _report_epoch(data["nightly_last"]) is None:
        raise UsageError("hook state is corrupt: nightly_last is not a timestamp")
    last = _report_epoch(data["nightly_last"])
    now_dt = datetime.fromtimestamp(now_epoch, tz=timezone.utc)
    slot = _scheduled_today(now_dt, hour_utc)
    if now_dt < slot:
        slot -= timedelta(days=1)
    upcoming = slot + timedelta(days=1)
    if last is None or last < slot.timestamp():
        nightly_row = row("nightly_seen", "due", True, next_due=slot.timestamp(),
                          due_since=slot.timestamp(),
                          overdue=now_epoch - slot.timestamp())
    else:
        next_due = upcoming
        if last >= upcoming.timestamp():
            candidate = _scheduled_today(
                datetime.fromtimestamp(last, tz=timezone.utc), hour_utc)
            if last >= candidate.timestamp():
                candidate += timedelta(days=1)
            next_due = candidate
        nightly_row = row("nightly_seen", "not-due", False,
                          next_due=next_due.timestamp())
    nightly_row.update({
        "answered_count": nightly_row.pop("seen_count"),
        "slot_at": _iso(slot.timestamp()),
        "upcoming_slot_at": _iso(upcoming.timestamp()),
        "last_run_at": _iso(last),
        "last_run_in_future": bool(last is not None and last > now_epoch),
    })

    hooks_out = {"stuck": stuck_row, "pr-review": pr_row,
                 "before-done": done_row, "nightly": nightly_row}
    return {
        "generated_at": _iso(now_epoch),
        "read_only": True,
        "state_present": present,
        "due": [kind for kind in KINDS if hooks_out[kind]["due"] is True],
        "due_unknown": [kind for kind in KINDS if hooks_out[kind]["due"] is None],
        "hooks": hooks_out,
        "refused_count": len(refused),
        "refused_nightly_count": refused_nightly,
        "refused_other_count": len(refused) - refused_nightly,
        "invalid_timestamp_count": invalid,
        "future_timestamp_count": future,
        "unknown_state_keys": len(set(data) - set(_STATE_BUCKETS) - {"nightly_last"}),
    }
