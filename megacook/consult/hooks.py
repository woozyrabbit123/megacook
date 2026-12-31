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

import hashlib
import json
import os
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

class HookState:
    def __init__(self, home: Path | str | None = None):
        self.home = Path(home).expanduser() if home else state_home()
        self.path = self.home / "hooks-state.json"

    def load(self) -> dict:
        if not self.path.exists():
            return {"pr_seen": {}, "done_seen": {}, "reset_seen": {}, "refused": {},
                    "nightly_last": None, "nightly_seen": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise UsageError(f"cannot parse {self.path}: {exc}") from None
        if not isinstance(data, dict):
            raise UsageError(f"{self.path}: expected a JSON object")
        for key in ("pr_seen", "done_seen", "reset_seen", "refused", "nightly_seen"):
            data.setdefault(key, {})
        data.setdefault("nightly_last", None)
        return data

    def _update(self, mutate) -> dict:
        data = self.load()
        mutate(data)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=self.path.name + ".", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=1, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return data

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
    if not path.exists():
        return []
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            try:
                row = json.loads(text)
            except ValueError as exc:
                raise UsageError(f"{path}:{lineno}: invalid JSON ({exc})") from None
            if not isinstance(row, dict) or not row.get("question"):
                raise UsageError(f"{path}:{lineno}: a nightly entry needs a question")
            rows.append(row)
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
