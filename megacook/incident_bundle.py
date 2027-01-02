"""Offline, redacted incident-bundle manifest.

crashlog records unit failures, health reports quota/router/autoscaler
verdicts and heartbeat classifies the peer, but composing them for a bug
report meant pasting raw state files -- journal lines, prompts, secrets
and home-directory paths included. This module composes the three into
one manifest that is safe to share by construction:

- Only allowlisted values are copied: component statuses, crash counts by
  kind/unit, peer ok/stale/down, timestamps in strict ISO-Z form, and
  basenames. Log lines, prompts, error strings, extra record fields and
  any other untrusted text are never read into the manifest, so there is
  nothing for a redaction regex to miss.
- Corrupt or hostile input fails closed, mirroring health/heartbeat: a
  missing health report is "unknown", never healthy; an ``ok`` flag that
  disagrees with its status does not win; a peer claiming healthy with an
  old timestamp is classified from the timestamp; corrupt crash records
  are counted, not silently dropped or crashed on.
- Nothing is written, sent or probed. The state-dir reader opens files
  ``O_NOFOLLOW | O_NONBLOCK`` under a no-follow directory fd, refuses
  symlinks, FIFOs, hardlinks and oversized files, and reads bounded
  amounts only. Health is injected by the caller (e.g. ``local_health``)
  so building a bundle never touches the network.

Verdicts: ``critical`` when the quota (£0 spend wall), router or peer is
down; ``degraded`` when anything else is not ok (stale autoscaler, stale
or unknown peer, recorded crashes, corrupt/refused sources); else ``ok``.
Next steps are ordered safety-first: quota, router, peer, autoscaler,
then crash/corruption follow-up.
"""
from __future__ import annotations

import json
import math
import os
import re
import stat
from datetime import datetime, timezone

from .crashlog import MAX_CRASH_LOG_BYTES
from .heartbeat import MAX_STATE_BYTES, classify_peer

__all__ = [
    "build_incident_bundle",
    "build_incident_bundle_from_state_dir",
    "format_incident_bundle",
]

SCHEMA = "megacook.incident-bundle/1"
MAX_RECORDS = 2000
MAX_INPUT_BYTES = MAX_CRASH_LOG_BYTES
_MAX_LATEST_BYTES = 256 * 1024
_MAX_DIR_ENTRIES = 256
_MAX_HEARTBEAT_FILES = 16
_MAX_TIMESTAMP = 253402300799  # 9999-12-31T23:59:59Z

_COMPONENTS = ("quota", "router", "autoscaler")
_HEALTH_STATUSES = frozenset({
    "ok", "down", "stale", "missing", "invalid", "unavailable",
    "unmarked", "error", "unknown",
})
# systemd SERVICE_RESULT values; anything else is counted as "other" so a
# planted result string can never smuggle text into the manifest.
_CRASH_KINDS = frozenset({
    "success", "exit-code", "signal", "core-dump", "watchdog",
    "start-limit-hit", "resources", "timeout", "oom-kill", "protocol",
    "unknown",
})
_UNIT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,127}$")
_UNIT_SUFFIXES = (".service", ".timer", ".socket", ".target", ".mount",
                  ".path", ".slice", ".scope")
_PEER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}$")
_SOURCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,127}$")
_MAX_DISTINCT_UNITS = 64
_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_HEARTBEAT_FILE_RE = re.compile(
    r"^heartbeat-state-([A-Za-z0-9][A-Za-z0-9_.@-]{0,63})\.json$")

_PEER_ALIASES = {
    "healthy": "ok", "ok": "ok", "degraded": "stale", "stale": "stale",
    "down": "down", "unknown": "unknown", "disabled": "disabled",
}
# Worse peer verdict wins when explicit status and timestamps disagree.
_PEER_SEVERITY = {"ok": 0, "disabled": 0, "stale": 1, "unknown": 2,
                  "down": 3}

_NO_ACTION = "No action needed; keep this bundle with the incident notes."
_STEP_PATTERNS = tuple(re.compile(p) for p in (
    r"^Check the quota store locally before starting workers; "
    r"the free-only spend wall is unverified\.$",
    r"^Check the router unit locally \(journal and /health on loopback\); "
    r"do not restart the peer\.$",
    r"^Check the peer node and its heartbeat transport locally; "
    r"confirm only one node can take over\.$",
    r"^Check the autoscaler unit locally; its heartbeat is not fresh\.$",
    r"^Watch the peer heartbeat; it is stale or unverified\.$",
    r"^Inspect the latest crash record for [A-Za-z0-9_.@-]+ locally; "
    r"repeated crashes suggest a crash loop\.$",
    r"^Inspect the latest crash record locally before restarting "
    r"the unit\.$",
    r"^Preserve a private copy of the state directory; some records "
    r"were corrupt, refused or truncated\.$",
    re.escape(_NO_ACTION) + r"$",
))


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _valid_now(now):
    number = _finite(now)
    if number is None or not 0 <= number <= _MAX_TIMESTAMP:
        return None
    return number


def _stamp(now):
    if now is None:
        return None
    return datetime.fromtimestamp(now, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def _strict_loads(raw):
    """json.loads failing closed on duplicate keys / NaN / Infinity."""
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj

    def no_constants(name):
        raise ValueError("non-standard JSON constant")

    return json.loads(raw, object_pairs_hook=no_duplicates,
                      parse_constant=no_constants)


def _safe_unit(value):
    if not isinstance(value, str):
        return "unknown-unit"
    name = value.strip()
    if "/" in name or "\\" in name:
        # Paths reduce to their basename, and only for real unit names:
        # an arbitrary planted path must not leak its final component.
        name = name.replace("\\", "/").rsplit("/", 1)[-1]
        if not name.endswith(_UNIT_SUFFIXES):
            return "unknown-unit"
    return name if _UNIT_RE.match(name) else "unknown-unit"


def _safe_peer(value):
    if value is None:
        return None
    if isinstance(value, str) and _PEER_RE.match(value.strip()):
        return value.strip()
    return "peer"


def _safe_timestamp(value):
    if not isinstance(value, str) or not _TS_RE.match(value):
        return None
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    return value


def _age(value):
    number = _finite(value)
    if number is None or number < 0:
        return None
    return round(min(number, float(_MAX_TIMESTAMP)), 3)


def _component(health, name):
    part = health.get(name) if isinstance(health, dict) else None
    if not isinstance(part, dict):
        return {"verdict": "unknown", "status": "unknown",
                "age_seconds": None}
    status = part.get("status")
    status = status if isinstance(status, str) \
        and status in _HEALTH_STATUSES else "unknown"
    # Fail closed on disagreement: ok only when flag and status agree.
    if part.get("ok") is True and status == "ok":
        verdict = "ok"
    elif status == "ok":
        verdict = "unknown"
    elif status == "stale":
        verdict = "stale"
    elif status in ("down", "missing", "error", "unmarked"):
        verdict = "down"
    else:
        verdict = "unknown"
    return {"verdict": verdict, "status": status,
            "age_seconds": _age(part.get("age_seconds"))}


def _peer(peer, now):
    if isinstance(peer, str):
        peer = {"peer_status": peer}
    if not isinstance(peer, dict):
        return {"status": "unknown", "peer": None, "age_seconds": None}
    explicit = peer.get("peer_status", peer.get("status"))
    explicit = _PEER_ALIASES.get(explicit) \
        if isinstance(explicit, str) else None
    name = _safe_peer(peer.get("peer_id", peer.get("peer")))
    if explicit == "disabled":
        return {"status": "disabled", "peer": name, "age_seconds": None}

    last = _finite(peer.get("last_peer_ts", peer.get("peer_ts")))
    age = None
    computed = None
    if last is not None and now is not None:
        if last > now:
            computed = "unknown"  # future clock: untrustworthy
        else:
            age = _age(now - last)
            interval = _finite(peer.get("interval_seconds"))
            miss = _finite(peer.get("miss_threshold"))
            down = _finite(peer.get("down_threshold"))
            if None not in (interval, miss, down):
                classified = classify_peer(last, now, interval, miss, down)
                computed = _PEER_ALIASES.get(classified, "unknown")
    candidates = [s for s in (explicit, computed) if s is not None]
    if not candidates:
        status = "unknown"
    else:
        status = max(candidates, key=_PEER_SEVERITY.__getitem__)
    return {"status": status, "peer": name, "age_seconds": age}


def _crash_summary(crash_records):
    """Counts only; record text fields are never copied out."""
    total = corrupt = 0
    truncated = False
    by_kind, by_unit = {}, {}
    latest = None

    if crash_records is None:
        items = []
    elif isinstance(crash_records, dict):
        items = [crash_records]
    elif isinstance(crash_records, (str, bytes, bytearray)):
        raw = bytes(crash_records) if isinstance(
            crash_records, (bytes, bytearray)) \
            else crash_records.encode("utf-8", "replace")
        if len(raw) > MAX_INPUT_BYTES:
            raw = raw[:MAX_INPUT_BYTES]
            truncated = True
        items = raw.splitlines()
    else:
        items = crash_records

    try:
        iterator = iter(items)
    except TypeError:
        return {"total": 0, "corrupt": 1, "truncated": False,
                "by_kind": {}, "by_unit": {}, "latest": None}

    examined = 0
    while True:
        try:
            item = next(iterator)
        except StopIteration:
            break
        except Exception:
            corrupt += 1  # a raising record source is corrupt, not fatal
            break
        examined += 1
        if examined > MAX_RECORDS:
            truncated = True
            break
        if isinstance(item, (bytes, bytearray)):
            try:
                item = bytes(item).decode("utf-8")
            except UnicodeDecodeError:
                corrupt += 1
                continue
        if isinstance(item, str):
            if not item.strip():
                continue
            try:
                item = _strict_loads(item)
            except (ValueError, RecursionError):
                corrupt += 1
                continue
        if not isinstance(item, dict) or not (
                {"unit", "result", "timestamp"} & item.keys()):
            corrupt += 1
            continue
        unit = _safe_unit(item.get("unit"))
        result = item.get("result")
        kind = result if isinstance(result, str) \
            and result in _CRASH_KINDS else "other"
        stamp = _safe_timestamp(item.get("timestamp"))
        total += 1
        by_kind[kind] = by_kind.get(kind, 0) + 1
        if unit not in by_unit and len(by_unit) >= _MAX_DISTINCT_UNITS:
            unit = "other-unit"
        by_unit[unit] = by_unit.get(unit, 0) + 1
        if stamp is not None and (latest is None
                                  or stamp >= latest["timestamp"]):
            latest = {"timestamp": stamp, "unit": unit, "kind": kind}

    return {
        "total": total,
        "corrupt": corrupt,
        "truncated": truncated,
        "by_kind": dict(sorted(by_kind.items())),
        "by_unit": dict(sorted(by_unit.items())),
        "latest": latest,
    }


def _next_steps(components, peer, crashes, sources):
    steps = []
    if components["quota"]["verdict"] != "ok":
        steps.append(
            "Check the quota store locally before starting workers; "
            "the free-only spend wall is unverified.")
    if components["router"]["verdict"] != "ok":
        steps.append(
            "Check the router unit locally (journal and /health on "
            "loopback); do not restart the peer.")
    if peer["status"] == "down":
        steps.append(
            "Check the peer node and its heartbeat transport locally; "
            "confirm only one node can take over.")
    if components["autoscaler"]["verdict"] != "ok":
        steps.append(
            "Check the autoscaler unit locally; its heartbeat is not "
            "fresh.")
    if peer["status"] in ("stale", "unknown"):
        steps.append("Watch the peer heartbeat; it is stale or unverified.")
    if crashes["total"]:
        worst_unit, worst = max(
            crashes["by_unit"].items(), key=lambda kv: kv[1],
            default=("unknown-unit", 0))
        if worst >= 3 or crashes["total"] >= 3:
            steps.append(
                f"Inspect the latest crash record for {worst_unit} "
                "locally; repeated crashes suggest a crash loop.")
        else:
            steps.append(
                "Inspect the latest crash record locally before "
                "restarting the unit.")
    if crashes["corrupt"] or crashes["truncated"] or any(
            s["status"] in ("refused", "corrupt", "missing")
            for s in sources):
        steps.append(
            "Preserve a private copy of the state directory; some "
            "records were corrupt, refused or truncated.")
    return steps or [_NO_ACTION]


def build_incident_bundle(crash_records=None, health=None, peer=None,
                          now=None, sources=None):
    """Compose the manifest from already-read inputs. Pure: no I/O."""
    now = _valid_now(now)
    try:
        components = {name: _component(health, name)
                      for name in _COMPONENTS}
    except Exception:
        components = {name: {"verdict": "unknown", "status": "unknown",
                             "age_seconds": None}
                      for name in _COMPONENTS}
    try:
        peer_summary = _peer(peer, now)
    except Exception:
        peer_summary = {"status": "unknown", "peer": None,
                        "age_seconds": None}
    crashes = _crash_summary(crash_records)
    source_list = [
        {"name": s["name"], "status": s["status"]}
        for s in (sources or [])
        if isinstance(s, dict)
        and isinstance(s.get("name"), str)
        and _SOURCE_RE.match(s["name"])
        and s.get("status") in ("ok", "absent", "missing", "refused",
                                "corrupt")
    ]
    components["peer"] = {"verdict": peer_summary["status"],
                          "status": peer_summary["status"],
                          "age_seconds": peer_summary["age_seconds"]}
    if crashes["total"] or crashes["corrupt"]:
        crash_status = "corrupt-records" if crashes["corrupt"] \
            and not crashes["total"] else "crashes-recorded"
        components["crashes"] = {"verdict": "degraded",
                                 "status": crash_status,
                                 "age_seconds": None}
    else:
        components["crashes"] = {"verdict": "ok", "status": "none",
                                 "age_seconds": None}

    if components["quota"]["verdict"] == "down" \
            or components["router"]["verdict"] == "down" \
            or peer_summary["status"] == "down":
        verdict = "critical"
    elif any(c["verdict"] not in ("ok", "disabled")
             for c in components.values()) \
            or crashes["truncated"] \
            or any(s["status"] not in ("ok", "absent")
                   for s in source_list):
        verdict = "degraded"
    else:
        verdict = "ok"

    return {
        "schema": SCHEMA,
        "generated_at": _stamp(now),
        "verdict": verdict,
        "components": components,
        "crashes": crashes,
        "peer": peer_summary,
        "sources": source_list,
        "next_steps": _next_steps(components, peer_summary, crashes,
                                  source_list),
        "redaction": {
            "log_lines_included": False,
            "prompts_included": False,
            "secrets_included": False,
            "paths": "basenames-only",
        },
    }


def _read_source(dir_fd, name, limit):
    """(status, bytes|None): bounded regular-file read, no following.

    Symlinks, FIFOs/devices, hardlinks and oversized files are refused,
    never truncated or followed -- the same stance as heartbeat state.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) \
        | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "refused", None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 \
                or info.st_size > limit:
            return "refused", None
        chunks, total = [], 0
        while total <= limit:
            chunk = os.read(fd, min(65536, limit + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > limit:
            return "refused", None
        return "ok", b"".join(chunks)
    except OSError:
        return "refused", None
    finally:
        os.close(fd)


def build_incident_bundle_from_state_dir(directory, health=None, peer=None,
                                         now=None):
    """Compose from a state directory, reading only, writing nothing.

    Reads ``crash.log`` (falling back to ``crash-latest.json``) and any
    ``heartbeat-state-<node>.json`` peer timestamps. Health and peer
    thresholds/identity are injected; a peer timestamp found on disk
    fills in a peer dict that lacks one.
    """
    sources = []
    crash_records = []
    peer_ts = None

    if not isinstance(directory, (str, os.PathLike)):
        sources.append({"name": "state-dir", "status": "refused"})
        return build_incident_bundle(crash_records, health, peer, now,
                                     sources)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) \
        | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        dir_fd = os.open(os.fspath(directory), flags)
    except FileNotFoundError:
        sources.append({"name": "state-dir", "status": "missing"})
        return build_incident_bundle(crash_records, health, peer, now,
                                     sources)
    except (OSError, ValueError):
        sources.append({"name": "state-dir", "status": "refused"})
        return build_incident_bundle(crash_records, health, peer, now,
                                     sources)
    try:
        if not stat.S_ISDIR(os.fstat(dir_fd).st_mode):
            sources.append({"name": "state-dir", "status": "refused"})
            return build_incident_bundle(crash_records, health, peer, now,
                                         sources)

        status, raw = _read_source(dir_fd, "crash.log",
                                   MAX_CRASH_LOG_BYTES)
        if status == "ok":
            sources.append({"name": "crash.log", "status": "ok"})
            crash_records = raw
        elif status == "refused":
            sources.append({"name": "crash.log", "status": "refused"})
        else:
            latest_status, latest_raw = _read_source(
                dir_fd, "crash-latest.json", _MAX_LATEST_BYTES)
            if latest_status == "ok":
                try:
                    record = _strict_loads(latest_raw)
                except (ValueError, RecursionError):
                    record = None
                if isinstance(record, dict):
                    sources.append({"name": "crash-latest.json",
                                    "status": "ok"})
                    crash_records = [record]
                else:
                    sources.append({"name": "crash-latest.json",
                                    "status": "corrupt"})
                    crash_records = ["{corrupt"]
            elif latest_status == "refused":
                sources.append({"name": "crash-latest.json",
                                "status": "refused"})
            else:
                sources.append({"name": "crash.log", "status": "absent"})

        try:
            with os.scandir(dir_fd) as entries:
                names = sorted(entry.name for entry in entries)
        except OSError:
            names = []
        heartbeat_names = [
            name for name in names[:_MAX_DIR_ENTRIES]
            if name.startswith("heartbeat-state-")
        ][:_MAX_HEARTBEAT_FILES]
        for name in heartbeat_names:
            if not _HEARTBEAT_FILE_RE.match(name):
                # Never echo an untrusted filename into the manifest.
                sources.append({"name": "heartbeat-state",
                                "status": "refused"})
                continue
            status, raw = _read_source(dir_fd, name, MAX_STATE_BYTES)
            if status != "ok":
                sources.append({"name": name, "status": status})
                continue
            try:
                data = _strict_loads(raw)
            except (ValueError, RecursionError):
                data = None
            if not isinstance(data, dict):
                sources.append({"name": name, "status": "corrupt"})
                continue
            if data.get("peer_ts") is None:
                sources.append({"name": name, "status": "ok"})
                continue
            stamp = _finite(data.get("peer_ts"))
            if stamp is None:
                sources.append({"name": name, "status": "corrupt"})
                continue
            sources.append({"name": name, "status": "ok"})
            if peer_ts is None or stamp > peer_ts:
                peer_ts = stamp
    finally:
        os.close(dir_fd)

    if peer_ts is not None:
        if peer is None:
            peer = {"peer_ts": peer_ts}
        elif isinstance(peer, dict) and "peer_ts" not in peer \
                and "last_peer_ts" not in peer:
            peer = {**peer, "peer_ts": peer_ts}
    return build_incident_bundle(crash_records, health, peer, now, sources)


def format_incident_bundle(bundle):
    """Deterministic plain-text rendering of a manifest.

    Re-sanitises every printed token, so even a hand-crafted manifest
    cannot smuggle paths, secrets or extra fields into the text form.
    """
    if not isinstance(bundle, dict):
        raise ValueError("incident bundle must be a manifest dict")
    verdict = bundle.get("verdict")
    verdict = verdict if verdict in ("ok", "degraded", "critical") \
        else "unknown"
    lines = [f"incident bundle ({SCHEMA})", f"verdict: {verdict}"]
    generated = _safe_timestamp(bundle.get("generated_at"))
    if generated:
        lines.append(f"generated_at: {generated}")
    components = bundle.get("components")
    components = components if isinstance(components, dict) else {}
    for name in ("quota", "router", "autoscaler", "crashes"):
        part = components.get(name)
        part = part if isinstance(part, dict) else {}
        status = part.get("status")
        status = status if isinstance(status, str) and (
            status in _HEALTH_STATUSES
            or status in ("none", "crashes-recorded", "corrupt-records")
        ) else "unknown"
        lines.append(f"{name}: {status}")
    peer = bundle.get("peer")
    peer = peer if isinstance(peer, dict) else {}
    peer_status = peer.get("status")
    peer_status = peer_status if peer_status in _PEER_SEVERITY else "unknown"
    peer_line = f"peer: {peer_status}"
    peer_name = _safe_peer(peer.get("peer"))
    if peer_name:
        peer_line += f" ({peer_name})"
    lines.append(peer_line)

    crashes = bundle.get("crashes")
    crashes = crashes if isinstance(crashes, dict) else {}
    total = crashes.get("total")
    total = total if type(total) is int and total >= 0 else 0
    corrupt = crashes.get("corrupt")
    corrupt = corrupt if type(corrupt) is int and corrupt >= 0 else 0
    lines.append(f"crashes: {total} recorded, {corrupt} corrupt")
    by_kind = crashes.get("by_kind")
    if isinstance(by_kind, dict) and by_kind:
        parts = [
            f"{kind}={by_kind[kind]}" for kind in sorted(by_kind)
            if kind in _CRASH_KINDS or kind == "other"
            if type(by_kind[kind]) is int and by_kind[kind] >= 0
        ]
        if parts:
            lines.append("crashes by kind: " + ", ".join(parts))
    latest = crashes.get("latest")
    if isinstance(latest, dict):
        stamp = _safe_timestamp(latest.get("timestamp"))
        if stamp:
            kind = latest.get("kind")
            kind = kind if kind in _CRASH_KINDS else "other"
            lines.append(
                f"latest crash: {stamp} {_safe_unit(latest.get('unit'))} "
                f"({kind})")
    steps = bundle.get("next_steps")
    safe_steps = [
        step for step in steps
        if isinstance(step, str)
        and any(pattern.match(step) for pattern in _STEP_PATTERNS)
    ] if isinstance(steps, list) else []
    if safe_steps:
        lines.append("next steps:")
        lines.extend(f"  {index}. {step}"
                     for index, step in enumerate(safe_steps, 1))
    lines.append("redaction: log lines, prompts and secrets excluded; "
                 "paths are basenames only")
    return "\n".join(lines) + "\n"
