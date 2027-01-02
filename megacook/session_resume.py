"""Offline session-resume packet: what would I resume, and is it safe?

Composes three existing, read-only sources into one deterministic plan for a
bot coming back after a restart:

* :mod:`megacook.zc` claims (in-memory lines and/or a coordination dir read
  lock-free via zc's strict readers -- no lock file is created, nothing is
  claimed, released or taken over);
* :mod:`megacook.worker_checkpoint` checkpoints (in-memory records and/or a
  checkpoint dir read directly -- corrupt files are flagged in place, never
  quarantined, moved or rewritten, unlike ``CheckpointStore.all_checkpoints``);
* :mod:`megacook.context` token estimation / compaction for the context
  budget needed to resume.

The packet is content-free by construction: claim notes, prompts, answers,
session ids and message bodies appear only as SHA-256 + byte size (+ token
estimate for messages/prompts).  It resumes and claims nothing; a live lease
held by another bot/process is reported as a blocker, never taken.  The
final checklist step is always to re-check the real guard before any claim,
because an offline, lock-free snapshot can race live writers.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import time
from datetime import datetime, timezone
from pathlib import Path

from . import context as _context
from . import worker_checkpoint as _wc
from . import zc as _zc

VERSION = 1
MAX_ENTRIES = 10_000
MAX_FILE_BYTES = 8 * 1024 * 1024
_CLAIM_STATUSES = ("claimed", "done", "released")
_ROLES = ("system", "developer", "user", "assistant", "tool", "function")


def _hash_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8", "surrogatepass")
    except (TypeError, ValueError):
        return repr(value).encode("utf-8", "surrogatepass")


def _text_fingerprint(value):
    if not isinstance(value, str) or not value:
        return None, 0
    raw = value.encode("utf-8", "surrogatepass")
    return _hash_bytes(raw), len(raw)


def _now_epoch(now) -> float:
    if now is None:
        return time.time()
    if isinstance(now, datetime):
        dt = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(now, bool) or not isinstance(now, (int, float)) \
            or not math.isfinite(now) or now < 0:
        raise ValueError(f"now must be a datetime or finite epoch >= 0, got {now!r}")
    return float(now)


def _check_seq(name, value):
    if isinstance(value, (str, bytes, dict)) or value is None:
        if value is None:
            return []
        raise TypeError(f"{name} must be a list/tuple of records")
    try:
        items = list(value)
    except TypeError:
        raise TypeError(f"{name} must be a list/tuple of records") from None
    if len(items) > MAX_ENTRIES:
        raise ValueError(f"{name} has {len(items)} entries, cap is {MAX_ENTRIES}")
    return items


class _Flags:
    def __init__(self):
        self.items = []

    def add(self, code, severity="warning", item=None, detail=""):
        entry = {"code": code, "severity": severity, "item": item,
                 "detail": detail}
        if entry not in self.items:
            self.items.append(entry)

    def sorted(self):
        return sorted(self.items,
                      key=lambda f: (f["code"], f["item"] or "", f["detail"]))


def _valid_claim(raw):
    return (isinstance(raw, dict)
            and isinstance(raw.get("item"), str) and raw["item"]
            and len(raw["item"]) <= 200
            and not any(ch.isspace() for ch in raw["item"])
            and isinstance(raw.get("bot"), str) and raw["bot"]
            and len(raw["bot"]) <= 200
            and raw.get("status") in _CLAIM_STATUSES
            and _zc._parse(raw.get("ts")) is not None)


def _read_capped(path: Path):
    """(bytes|None, error|None): regular non-symlink files only, size-capped."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None, None
    except OSError as e:
        return None, f"unreadable: {e.__class__.__name__}"
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None, "not a regular file"
    if st.st_size > MAX_FILE_BYTES:
        return None, f"oversize: {st.st_size} bytes"
    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_FILE_BYTES + 1)
    except OSError as e:
        return None, f"unreadable: {e.__class__.__name__}"
    if len(raw) > MAX_FILE_BYTES:
        return None, "oversize"
    return raw, None


def _dir_checkpoint(root: Path, job_id: str, flags: _Flags):
    """Latest on-disk checkpoint + job-spec fingerprint for one job, or
    (None, None).  Read-only: corrupt files are flagged, never quarantined."""
    key = _wc.checkpoint_key(job_id)
    raw, err = _read_capped(root / (key + ".json"))
    spec = None
    spec_raw, spec_err = _read_capped(root / (key + ".job.json"))
    if spec_err:
        flags.add("job_spec_corrupt", item=job_id, detail=spec_err)
        spec = {"present": True, "corrupt": True, "sha256": None, "bytes": 0,
                "prompt_sha256": None, "prompt_bytes": 0, "prompt_tokens": 0}
    elif spec_raw is not None:
        spec = {"present": True, "corrupt": False,
                "sha256": _hash_bytes(spec_raw), "bytes": len(spec_raw),
                "prompt_sha256": None, "prompt_bytes": 0, "prompt_tokens": 0}
        try:
            data = json.loads(spec_raw.decode("utf-8"))
            if not isinstance(data, dict) or \
                    data.get("job_id") not in (None, job_id):
                raise ValueError("job spec mismatch")
            prompt = data.get("prompt")
            if prompt is not None and not isinstance(prompt, str):
                raise ValueError("prompt is not a string")
            digest, size = _text_fingerprint(prompt)
            spec.update(prompt_sha256=digest, prompt_bytes=size,
                        prompt_tokens=_context.estimate_text_tokens(prompt))
        except (ValueError, UnicodeDecodeError):
            spec["corrupt"] = True
            flags.add("job_spec_corrupt", item=job_id)
    if err:
        flags.add("corrupt_checkpoint", "error", job_id, err)
        return None, spec
    if raw is None:
        return None, spec
    try:
        data = json.loads(raw.decode("utf-8"))
        _wc._validate_checkpoint(data, key + ".json", expected_job_id=job_id)
    except (ValueError, UnicodeDecodeError, _wc.CheckpointError):
        flags.add("corrupt_checkpoint", "error", job_id, "on-disk checkpoint")
        return None, spec
    data = dict(data)
    data["_file_sha256"] = _hash_bytes(raw)
    data["_file_bytes"] = len(raw)
    return data, spec


def _checkpoint_view(cp, now_epoch, stale_after, owner_instance, flags):
    stamps = [cp[f] for f in ("heartbeat_at", "updated_at", "created_at")
              if isinstance(cp.get(f), (int, float))
              and not isinstance(cp.get(f), bool)]
    latest = max(stamps) if stamps else None
    age = None if latest is None else round(now_epoch - latest, 3)
    stale = age is None or age > stale_after
    if age is not None and age < 0:
        flags.add("future_timestamp", item=cp["job_id"],
                  detail="checkpoint timestamp is in the future")
    owner = cp.get("owner") if isinstance(cp.get("owner"), dict) else None
    alive = _wc.owner_alive(owner)
    is_self = bool(owner_instance is not None and owner
                   and owner.get("instance") == owner_instance)
    session_digest, _ = _text_fingerprint(cp.get("session_id"))
    if "_file_sha256" in cp:
        digest, size = cp["_file_sha256"], cp["_file_bytes"]
    else:
        raw = _canonical({k: v for k, v in cp.items()
                          if not k.startswith("_file_")})
        digest, size = _hash_bytes(raw), len(raw)
    tokens = cp.get("tokens") if isinstance(cp.get("tokens"), dict) else {}
    return {
        "job_id": cp["job_id"], "status": cp["status"],
        "updated_at": cp.get("updated_at"), "heartbeat_at": cp.get("heartbeat_at"),
        "age_seconds": age, "stale": stale,
        "steps": cp.get("steps"), "attempt_index": cp.get("attempt_index"),
        "resume_count": cp.get("resume_count"),
        "tokens_total": sum(v for v in tokens.values()
                            if isinstance(v, (int, float))
                            and not isinstance(v, bool)),
        "session_sha256": session_digest,
        "content_sha256": digest, "content_bytes": size,
        "owner_alive": alive, "owner_is_self": is_self,
        "terminal": cp["status"] in _wc.TERMINAL_STATUSES,
        "job_spec": cp.get("_job_spec"),
        "_sort_stamp": latest if latest is not None else -1.0,
    }


def build_resume_packet(bot, *, claims=(), checkpoints=(), messages=(),
                        budget_tokens, reserved_output=0, now=None,
                        stale_after_seconds=None, zc_dir=None,
                        checkpoint_dir=None, owner_instance=None) -> dict:
    """Build the read-only resume packet described in the module docstring.

    ``claims`` are raw zc claim lines; ``checkpoints`` raw checkpoint dicts;
    ``messages`` the conversation to resume.  ``zc_dir`` / ``checkpoint_dir``
    add on-disk state (read-only).  Raises ValueError/TypeError only for
    malformed *arguments* (bot, budget, now, containers); corrupt *state*
    is flagged in the packet, never raised and never repaired.
    """
    if not isinstance(bot, str) or not bot.strip() or len(bot) > 200 \
            or any(ch.isspace() for ch in bot):
        raise ValueError(f"bot must be one non-empty token, got {bot!r}")
    if stale_after_seconds is None:
        stale_after = float(_zc.STALE_AFTER_SECONDS)
    elif isinstance(stale_after_seconds, bool) \
            or not isinstance(stale_after_seconds, (int, float)) \
            or not math.isfinite(stale_after_seconds) \
            or stale_after_seconds <= 0:
        raise ValueError("stale_after_seconds must be a finite number > 0")
    else:
        stale_after = float(stale_after_seconds)
    now_epoch = _now_epoch(now)
    now_dt = datetime.fromtimestamp(now_epoch, tz=timezone.utc)
    # Validate budget/reserve through context's own rules (raises ValueError).
    _context.estimate_request_tokens({}, reserved_output=reserved_output)
    _context.compact_messages([{"role": "user", "content": "x"}],
                              budget_tokens=budget_tokens,
                              reserved_output=reserved_output)
    claim_lines = _check_seq("claims", claims)
    checkpoint_records = _check_seq("checkpoints", checkpoints)
    message_list = _check_seq("messages", messages)
    flags = _Flags()

    # --- zc state (lock-free strict reads; creates nothing) ----------------
    token = {"holder": None, "expires": None, "live": False,
             "held_by_other": False}
    if zc_dir is not None:
        if not os.path.isdir(zc_dir):
            flags.add("zc_dir_missing", "error")
        else:
            try:
                claim_lines = claim_lines + _zc._read_jsonl(
                    _zc._path(zc_dir, "claims.jsonl"))
                act = _zc._read_json(_zc._path(zc_dir, "active.json"), {}) or {}
                if isinstance(act, dict):
                    exp = _zc._parse(act.get("expires"))
                    live = bool(exp and exp.timestamp() > now_epoch)
                    holder = act.get("holder") \
                        if isinstance(act.get("holder"), str) else None
                    token = {"holder": holder, "expires": act.get("expires")
                             if isinstance(act.get("expires"), str) else None,
                             "live": live,
                             "held_by_other": bool(live and holder
                                                   and holder != bot)}
            except (OSError, _zc.Usage):
                flags.add("zc_state_unavailable", "error",
                          detail="coordination state unreadable/corrupt")
    if token["held_by_other"]:
        flags.add("token_held_by_other", "error",
                  detail=f"live token held by {token['holder']}")

    valid_claims = []
    for idx, raw in enumerate(claim_lines):
        if _valid_claim(raw):
            valid_claims.append(raw)
        else:
            flags.add("invalid_claim", "error",
                      detail=f"claim line {idx} failed schema check")
    open_claims = _zc._open_claims(valid_claims, now_dt)

    # --- checkpoints: validate, group by job, latest good wins -------------
    good_by_job: dict[str, list[dict]] = {}
    for raw in checkpoint_records:
        try:
            if not isinstance(raw, dict):
                raise _wc.CheckpointError("not an object")
            _wc._validate_checkpoint(raw, "<memory>")
        except _wc.CheckpointError:
            item = raw.get("job_id") if isinstance(raw, dict) else None
            flags.add("corrupt_checkpoint", "error",
                      item if isinstance(item, str) else None,
                      "in-memory checkpoint failed validation")
            continue
        # Strip private keys so an in-memory record cannot spoof the
        # on-disk file fingerprint / job-spec view added by _dir_checkpoint.
        clean = {k: v for k, v in raw.items()
                 if k not in ("_file_sha256", "_file_bytes", "_job_spec")}
        good_by_job.setdefault(raw["job_id"], []).append(clean)

    cp_root = None
    if checkpoint_dir is not None:
        if os.path.isdir(checkpoint_dir):
            cp_root = Path(checkpoint_dir)
        else:
            flags.add("checkpoint_dir_missing", "error")
    specs = {}
    if cp_root is not None:
        for c in open_claims:
            data, spec = _dir_checkpoint(cp_root, c["item"], flags)
            if spec is not None:
                specs[c["item"]] = spec
            if data is not None:
                good_by_job.setdefault(c["item"], []).append(data)

    # --- context budget ------------------------------------------------------
    msg_views = []
    for idx, m in enumerate(message_list):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            flags.add("invalid_message", "error",
                      detail=f"message {idx} is not an object with a string role")
        raw = _canonical(m)
        role = m.get("role") if isinstance(m, dict) else None
        msg_views.append({
            "role": role if role in _ROLES else "other",
            "sha256": _hash_bytes(raw), "bytes": len(raw),
            "estimated_tokens": _context.estimate_message_tokens(m),
        })
    estimated = _context.estimate_request_tokens(
        {"messages": message_list}, reserved_output=reserved_output)
    fits = estimated <= budget_tokens
    if fits:
        compacted = {"possible": True, "removed_turns": 0,
                     "removed_messages": 0, "estimated_tokens": estimated,
                     "sha256": _hash_bytes(_canonical(message_list)),
                     "bytes": len(_canonical(message_list))}
    else:
        flags.add("context_over_budget",
                  detail=f"estimated {estimated} > budget {budget_tokens}")
        result = _context.compact_messages(
            message_list, budget_tokens=budget_tokens,
            reserved_output=reserved_output) if message_list else None
        if result is None:
            flags.add("context_cannot_compact", "error",
                      detail="protected content alone exceeds the budget")
            compacted = {"possible": False, "removed_turns": None,
                         "removed_messages": None, "estimated_tokens": None,
                         "sha256": None, "bytes": None}
        else:
            kept, removed_turns, removed_messages = result
            raw = _canonical(kept)
            compacted = {
                "possible": True, "removed_turns": removed_turns,
                "removed_messages": removed_messages,
                "estimated_tokens": _context.estimate_request_tokens(
                    {"messages": kept}, reserved_output=reserved_output),
                "sha256": _hash_bytes(raw), "bytes": len(raw)}
    context_view = {
        "message_count": len(message_list), "messages": msg_views,
        "estimated_tokens": estimated, "budget_tokens": budget_tokens,
        "reserved_output": reserved_output,
        "headroom_tokens": budget_tokens - estimated, "fits": fits,
        "compacted": compacted,
    }

    # --- per-claim views -----------------------------------------------------
    open_items = {c["item"] for c in open_claims}
    orphan_jobs = sorted(j for j in good_by_job if j not in open_items)
    for job in orphan_jobs:
        flags.add("orphan_checkpoint", item=job,
                  detail="good checkpoint with no open claim")

    held, blocked_by_others = [], []
    for c in sorted(open_claims, key=lambda x: (x["ts"], x["item"])):
        item, holder = c["item"], c["bot"]
        claimed_epoch = _zc._parse(c["ts"]).timestamp()
        age = round(now_epoch - claimed_epoch, 3)
        if age < 0:
            flags.add("future_timestamp", item=item,
                      detail="claim timestamp is in the future")
        stale = age > stale_after
        if stale:
            flags.add("stale_claim", item=item,
                      detail=f"claimed {int(age)}s ago")
        note_digest, note_bytes = _text_fingerprint(c.get("note"))
        candidates = good_by_job.get(item, [])
        view = None
        if candidates:
            views = [_checkpoint_view(cp, now_epoch, stale_after,
                                      owner_instance, flags)
                     for cp in candidates]
            views.sort(key=lambda v: (v["_sort_stamp"], v["content_sha256"]))
            view = views[-1]
            if len(views) > 1:
                flags.add("duplicate_checkpoint", item=item,
                          detail=f"{len(views)} good checkpoints; latest used")
            if item in specs and view["job_spec"] is None:
                view["job_spec"] = specs[item]
            if view["stale"]:
                flags.add("stale_checkpoint", item=item)
        blockers = []
        if holder != bot:
            blockers.append("claim_held_by_other")
            flags.add("claim_held_by_other", "error", item,
                      f"open claim held by {holder}")
        if view is None:
            blockers.append("missing_checkpoint")
            flags.add("missing_checkpoint", "error", item,
                      "no good checkpoint for this claim")
        else:
            if view["terminal"]:
                blockers.append("terminal_checkpoint")
                flags.add("terminal_checkpoint", "error", item,
                          f"checkpoint is {view['status']} but claim is open")
            if view["owner_alive"] and not view["owner_is_self"] \
                    and not view["terminal"]:
                blockers.append("live_owner_other")
                flags.add("live_owner_other", "error", item,
                          "checkpoint owner process is still alive")
            if view["job_spec"] and view["job_spec"].get("corrupt"):
                blockers.append("job_spec_corrupt")
        if not compacted["possible"]:
            blockers.append("context_cannot_compact")
        if holder == bot and token["held_by_other"]:
            blockers.append("token_held_by_other")
        if holder == bot and any(f["code"] == "zc_state_unavailable"
                                 for f in flags.items):
            blockers.append("zc_state_unavailable")
        if view is not None:
            view = {k: v for k, v in view.items() if not k.startswith("_")}
        entry = {
            "item": item, "bot": holder, "status": c["status"],
            "claimed_at": c["ts"], "age_seconds": age, "stale": stale,
            "note_sha256": note_digest, "note_bytes": note_bytes,
            "checkpoint": view, "blockers": blockers,
            "resume_ready": holder == bot and not blockers,
        }
        (held if holder == bot else blocked_by_others).append(entry)

    # --- ordered checklist (plan only; executes nothing) ---------------------
    checklist = []

    def step(action, item=None, blocked=False, reason=""):
        checklist.append({"order": len(checklist) + 1, "action": action,
                          "item": item, "blocked": blocked, "reason": reason})

    step("verify_live_leases", blocked=token["held_by_other"],
         reason="token_held_by_other" if token["held_by_other"] else "ok")
    if not fits and compacted["possible"]:
        step("compact_context", reason="context_over_budget")
    elif not compacted["possible"]:
        step("compact_context", blocked=True, reason="context_cannot_compact")
    for entry in blocked_by_others:
        step("wait_for_live_lease", entry["item"], blocked=True,
             reason="claim_held_by_other")
    for entry in held:
        if entry["stale"] or (entry["checkpoint"]
                              and entry["checkpoint"]["stale"]):
            step("verify_stale_state", entry["item"], reason="stale")
        step("resume_from_checkpoint", entry["item"],
             blocked=not entry["resume_ready"],
             reason="ready" if entry["resume_ready"]
             else ",".join(entry["blockers"]))
    step("recheck_guard_before_any_claim",
         reason="offline packet; live state may have changed")

    packet = {
        "version": VERSION, "kind": "session_resume_packet", "bot": bot,
        "generated_at": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_at_epoch": now_epoch, "read_only": True,
        "token": token, "claims_held": held,
        "claims_blocked_by_others": blocked_by_others,
        "context": context_view, "flags": flags.sorted(),
        "checklist": checklist,
        "summary": {
            "claims_held": len(held),
            "claims_blocked_by_others": len(blocked_by_others),
            "resume_ready": sum(1 for e in held if e["resume_ready"]),
            "orphan_checkpoints": len(orphan_jobs),
            "flags": len(flags.items),
            "errors": sum(1 for f in flags.items
                          if f["severity"] == "error"),
        },
    }
    packet["packet_sha256"] = _hash_bytes(_canonical(packet))
    return packet


def render_resume_packet(packet: dict) -> str:
    """One-screen, content-free rendering (hashes/sizes/counts only)."""
    ctx = packet["context"]
    lines = [
        f"session-resume packet for {packet['bot']} at "
        f"{packet['generated_at']} (read-only, sha256 "
        f"{packet['packet_sha256'][:12]})",
        f"claims held: {packet['summary']['claims_held']} "
        f"(ready {packet['summary']['resume_ready']}), blocked by others: "
        f"{packet['summary']['claims_blocked_by_others']}, "
        f"orphan checkpoints: {packet['summary']['orphan_checkpoints']}",
        f"context: {ctx['message_count']} messages, est "
        f"{ctx['estimated_tokens']}/{ctx['budget_tokens']} tokens "
        f"({'fits' if ctx['fits'] else 'over budget'}; compacted possible: "
        f"{ctx['compacted']['possible']})",
    ]
    for entry in packet["claims_held"] + packet["claims_blocked_by_others"]:
        cp = entry["checkpoint"]
        cp_text = (f"checkpoint {cp['status']} steps={cp['steps']} "
                   f"sha256={cp['content_sha256'][:12]}"
                   if cp else "no good checkpoint")
        lines.append(f"- {entry['item']} ({entry['bot']}) "
                     f"ready={entry['resume_ready']} {cp_text}"
                     + (f" blockers={','.join(entry['blockers'])}"
                        if entry["blockers"] else ""))
    for flag in packet["flags"]:
        lines.append(f"flag[{flag['severity']}] {flag['code']}"
                     + (f" {flag['item']}" if flag["item"] else ""))
    for s in packet["checklist"]:
        lines.append(f"{s['order']}. {s['action']}"
                     + (f" {s['item']}" if s["item"] else "")
                     + (" [blocked]" if s["blocked"] else ""))
    return "\n".join(lines)
