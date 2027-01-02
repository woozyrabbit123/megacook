"""Consult orchestrator: seats, context pack, parallel browser tabs, run files, ledger row.

One consult:

1. build the context pack and scan it with the hard-limit guard (nothing is sent on a finding);
2. give 2-3 different surfaces one distinct role each (propose / attack / alternatives);
3. check per-chatbot rate limits before touching a browser;
4. open a fresh conversation per surface over localhost CDP and send all seats in parallel;
5. read each answer (marker delivery proof + quiet reads), save screenshots and run files;
6. append one row to the shared ledger with ``result=unresolved`` until the caller records
   the verified outcome with ``jarvis-consult log record``.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ..private_fs import open_private_lock
from . import (AUTO_PRIORITY, MAX_PACK_CHARS, ROLES, SURFACES, SURFACE_ALIASES,
               resolve_surface, state_home)
from . import guard, ledger, prompts, reader, screens
from .errors import PolicyRefusal, TransportError, UsageError
from .ratelimit import RateLimiter
from .ws import CDP, Tab, surface_of

_SEAT_RE = re.compile(r"^\s*([A-Za-z]+)\s*:\s*([A-Za-z0-9_.-]+)\s*$")


@dataclass(frozen=True)
class Seat:
    role: str
    surface: str

    def as_dict(self) -> dict:
        return {"name": self.surface, "role": self.role}


def parse_seats(spec: str | None) -> list[Seat]:
    """Parse ``propose:gemini,attack:perplexity,alternatives:deepseek`` (or ``auto``)."""
    if not spec or spec.strip().lower() == "auto":
        return []
    seats: list[Seat] = []
    for part in spec.split(","):
        if not part.strip():
            continue
        m = _SEAT_RE.match(part)
        if not m:
            raise UsageError(
                f"bad seat {part!r}; expected ROLE:SURFACE, e.g. propose:gemini")
        role, surface = m.group(1).lower(), resolve_surface(m.group(2))
        if role not in ROLES:
            raise UsageError(f"unknown role {role!r}; expected one of {', '.join(ROLES)}")
        if role in {s.role for s in seats}:
            raise UsageError(f"role {role!r} is assigned twice")
        if surface in {s.surface for s in seats}:
            raise UsageError(f"surface {surface!r} is assigned twice")
        seats.append(Seat(role=role, surface=surface))
    return seats


def seats_from_names(names: list[str], roles: list[str] | None = None) -> list[Seat]:
    roles = list(roles or ROLES[:len(names)])
    if len(roles) != len(names):
        raise UsageError("roles and surfaces differ in length")
    return [Seat(role=r, surface=resolve_surface(n)) for r, n in zip(roles, names)]


# -- offline seat inventory ---------------------------------------------------
#
# ``jarvis-consult seats`` answers "what is open in the browser right now" over
# CDP and reports live tab URLs/titles.  There was no way to answer the prior
# question -- which seats exist, which are enabled, and which could sit under
# the rate limits right now -- without a browser, a question, or building (and
# printing) prompts.  seat_inventory() is that read-only, offline report: the
# surface registry plus RateLimiter state, whitelisted fields only.  It never
# instantiates a driver, never reads run files/prompts/ledger, and never
# writes: a missing state home stays missing, and corrupt/symlinked/FIFO
# limit state fails closed through the rate limiter's own guarded reader.

_MAX_INVENTORY_SURFACES = 64
_MAX_INVENTORY_NAME_CHARS = 64
_MAX_INVENTORY_SPEC_CHARS = 512
_MAX_REASON_CHARS = 160


def _clean_text(value: object, *, limit: int = _MAX_REASON_CHARS) -> str:
    """One bounded line of text: control characters (incl. newlines) removed."""
    text = value if isinstance(value, str) else ""
    return "".join(ch if ch.isprintable() else " " for ch in text)[:limit].strip()


def _finite_non_negative(value: object, *, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UsageError(f"seat inventory: {what} is not a number; failing closed")
    try:
        number = float(value)
    except OverflowError:
        raise UsageError(
            f"seat inventory: {what} is not finite; failing closed") from None
    if not math.isfinite(number) or number < 0:
        raise UsageError(f"seat inventory: {what} is not finite; failing closed")
    return number


def _count(value: object, *, what: str) -> int:
    number = _finite_non_negative(value, what=what)
    if number != int(number):
        raise UsageError(f"seat inventory: {what} is not a count; failing closed")
    return int(number)


def _inventory_row(name: str, limiter, now: float | None) -> dict:
    surf = SURFACES[name]
    try:
        state = limiter.describe(name, now)
    except UsageError:
        raise
    except Exception as exc:  # a broken limiter must not yield a half-report
        raise UsageError(
            f"seat inventory: cannot read limit state for {name} "
            f"({type(exc).__name__}); failing closed") from None
    if not isinstance(state, dict) or not isinstance(state.get("limits"), dict):
        raise UsageError(f"seat inventory: malformed limit state for {name}; "
                         "failing closed")
    limits = {key: _finite_non_negative(state["limits"].get(key),
                                         what=f"{name}.{key}")
              for key in ("min_gap_seconds", "max_per_hour", "max_per_day")}
    allowed = state.get("allowed")
    if not isinstance(allowed, bool):
        raise UsageError(f"seat inventory: malformed limit state for {name}; "
                         "failing closed")
    enabled = limits["max_per_hour"] > 0 and limits["max_per_day"] > 0
    # Never echo a limiter's free-text reason: canonicalise it so nothing
    # planted in state (or a broken limiter) can ride out in the report.
    # The numbers behind the verdict are in limits/usage/retry_after.
    raw_reason = state.get("reason") if isinstance(state.get("reason"), str) else ""
    if allowed and enabled:
        reason = "ok"
    elif not enabled:
        reason = "surface disabled (a limit is set to 0)"
    elif "min gap" in raw_reason:
        reason = "min gap not yet elapsed"
    elif "last hour" in raw_reason:
        reason = "hourly limit reached"
    elif "last day" in raw_reason:
        reason = "daily limit reached"
    else:
        reason = "blocked by rate limits"
    return {
        "surface": name,
        "label": _clean_text(surf.label),
        "hosts": [_clean_text(h) for h in surf.hosts],
        "base_url": _clean_text(surf.base_url),
        "aliases": sorted(a for a, target in SURFACE_ALIASES.items()
                           if target == name),
        "auto_rank": (AUTO_PRIORITY.index(name) + 1
                      if name in AUTO_PRIORITY else None),
        "enabled": enabled,
        # A disabled surface is never "allowed", whatever a limiter claims.
        "allowed": bool(allowed and enabled),
        "reason": reason,
        "retry_after_seconds": round(_finite_non_negative(
            state.get("retry_after_seconds"),
            what=f"{name}.retry_after_seconds"), 1),
        "limits": limits,
        "usage": {"hour": _count(state.get("hour"), what=f"{name}.hour"),
                  "day": _count(state.get("day"), what=f"{name}.day")},
        "roles": list(ROLES),
    }


def seat_inventory(*, home: Path | str | None = None, limiter=None,
                   now: float | None = None, surfaces=None,
                   spec: str | None = None) -> dict:
    """Offline inventory of consult seats: registry + rate-limit state only.

    Rows follow auto-seat priority order.  ``surfaces`` optionally filters to
    named surfaces/aliases; ``spec`` (``ROLE:SURFACE,...`` or ``auto``) adds a
    selection verdict: a consult can run when at least two selected seats are
    allowed right now.  ``auto_candidates`` previews the seats ``auto`` would
    prefer among the reported surfaces before any browser probe.  Read-only:
    no CDP, no sends, no writes, and no prompt/tab/secret fields ever appear.
    Corrupt limit state fails closed (UsageError) instead of guessing.
    """
    if home is not None and limiter is not None:
        raise UsageError("seat inventory: pass home or limiter, not both")
    if now is not None:
        now = _finite_non_negative(now, what="now")
    if spec is not None and (not isinstance(spec, str)
                             or len(spec) > _MAX_INVENTORY_SPEC_CHARS):
        raise UsageError("seat inventory: seat spec is too long")

    ordered = [n for n in AUTO_PRIORITY if n in SURFACES]
    ordered += sorted(n for n in SURFACES if n not in AUTO_PRIORITY)
    if surfaces is None:
        names = ordered
    else:
        if isinstance(surfaces, (str, bytes)):
            raise UsageError("seat inventory: surfaces must be a list of names")
        requested = []
        try:
            for entry in surfaces:  # bounded: never drain a huge iterable
                requested.append(entry)
                if len(requested) > _MAX_INVENTORY_SURFACES:
                    raise UsageError(
                        "seat inventory: too many surfaces requested")
        except TypeError:
            raise UsageError(
                "seat inventory: surfaces must be a list of names") from None
        resolved = []
        for entry in requested:
            if not isinstance(entry, str) \
                    or len(entry) > _MAX_INVENTORY_NAME_CHARS:
                raise UsageError("seat inventory: bad surface name")
            resolved.append(resolve_surface(entry))
        if len(set(resolved)) != len(resolved):
            raise UsageError("seat inventory: surface requested twice")
        names = [n for n in ordered if n in set(resolved)]

    lim = limiter if limiter is not None else RateLimiter(home=home)
    rows = [_inventory_row(name, lim, now) for name in names]
    by_surface = {row["surface"]: row for row in rows}
    candidates = [{"role": role, "surface": row["surface"]}
                  for role, row in zip(
                      ROLES, [r for r in rows if r["enabled"] and r["allowed"]])]

    selection = None
    if spec is not None and spec.strip():
        if spec.strip().lower() == "auto":
            selection = {"mode": "auto", "seats": candidates,
                         "allowed": len(candidates),
                         "ready": len(candidates) >= 2}
        else:
            seats = []
            for seat in parse_seats(spec):
                row = by_surface.get(seat.surface) or _inventory_row(
                    seat.surface, lim, now)
                seats.append({"role": seat.role, "surface": seat.surface,
                              "enabled": row["enabled"],
                              "allowed": row["allowed"],
                              "reason": row["reason"],
                              "retry_after_seconds":
                                  row["retry_after_seconds"]})
            allowed_count = sum(1 for s in seats if s["allowed"])
            selection = {"mode": "explicit", "seats": seats,
                         "allowed": allowed_count, "ready": allowed_count >= 2}

    return {
        "version": 1,
        "offline": True,
        "roles": list(ROLES),
        "auto_order": list(AUTO_PRIORITY),
        "summary": {
            "total": len(rows),
            "enabled": sum(1 for r in rows if r["enabled"]),
            "disabled": sum(1 for r in rows if not r["enabled"]),
            "allowed_now": sum(1 for r in rows if r["allowed"]),
            "blocked_now": sum(1 for r in rows if not r["allowed"]),
        },
        "surfaces": rows,
        "auto_candidates": candidates,
        "selection": selection,
    }


def format_seat_inventory(report: dict) -> str:
    """Render a seat_inventory() report as bounded plain text.

    Only whitelisted fields are rendered and counts are recomputed from the
    rows, so extra keys planted in a report dict (prompts, tokens, tab data)
    cannot leak through the text form.  Malformed reports fail closed.
    """
    if not isinstance(report, dict) \
            or not isinstance(report.get("surfaces"), list) \
            or len(report["surfaces"]) > _MAX_INVENTORY_SURFACES:
        raise UsageError("seat inventory: malformed report")
    rows = []
    for row in report["surfaces"]:
        if not isinstance(row, dict) \
                or not isinstance(row.get("surface"), str) \
                or not isinstance(row.get("enabled"), bool) \
                or not isinstance(row.get("allowed"), bool):
            raise UsageError("seat inventory: malformed report row")
        rows.append(row)
    enabled = sum(1 for r in rows if r["enabled"])
    allowed = sum(1 for r in rows if r["allowed"])
    lines = [f"consult seats (offline): {len(rows)} total, {enabled} enabled, "
             f"{allowed} allowed now"]
    for row in rows:
        state = ("disabled" if not row["enabled"]
                 else "allowed" if row["allowed"] else "blocked")
        rank = row.get("auto_rank")
        rank_text = f"#{rank}" if isinstance(rank, int) \
            and not isinstance(rank, bool) and 0 < rank <= 999 else "-"
        usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
        hour = usage.get("hour") if isinstance(usage.get("hour"), int) else 0
        day = usage.get("day") if isinstance(usage.get("day"), int) else 0
        lines.append(
            f"{_clean_text(row['surface'], limit=32):11s} {state:8s} "
            f"auto={rank_text:4s} hour={hour:<3d} day={day:<3d} "
            f"{_clean_text(row.get('label'))}")
    candidates = report.get("auto_candidates")
    if isinstance(candidates, list) and candidates:
        pairs = [f"{_clean_text(c.get('role'), limit=32)}:"
                 f"{_clean_text(c.get('surface'), limit=32)}"
                 for c in candidates[:len(ROLES)] if isinstance(c, dict)]
        if pairs:
            lines.append("auto candidates: " + ", ".join(pairs))
    selection = report.get("selection")
    if isinstance(selection, dict):
        mode = _clean_text(selection.get("mode"), limit=32) or "explicit"
        verdict = "ready" if selection.get("ready") is True else "not ready"
        count = selection.get("allowed")
        count_text = str(count) if isinstance(count, int) \
            and not isinstance(count, bool) and 0 <= count <= 999 else "?"
        lines.append(f"selection ({mode}): {count_text} allowed, {verdict}")
    return "\n".join(lines) + "\n"


class CDPDriver:
    """Drives browser tabs through localhost CDP.  One fresh conversation per surface."""

    def __init__(self, base_url: str | None = None, ready_timeout: float = reader.READY_TIMEOUT):
        self.cdp = CDP(base_url)
        self.ready_timeout = ready_timeout

    def health(self) -> dict:
        info = self.cdp.version()
        if not info.get("Browser") and not info.get("webSocketDebuggerUrl"):
            raise TransportError(f"CDP at {self.cdp.base} did not report a browser")
        return info

    def probe(self) -> dict[str, dict]:
        """Report page targets that match a known surface (no navigation, no sending)."""
        out: dict[str, dict] = {}
        for target in self.cdp.targets():
            surface = surface_of(target.get("url", ""), SURFACES)
            if not surface or surface in out:
                continue
            info = {"surface": surface, "url": target.get("url", ""),
                    "title": target.get("title", ""), "composer": False,
                    "challenge": False}
            ws = target.get("webSocketDebuggerUrl")
            if ws:
                tab = Tab(ws, timeout=10)
                try:
                    info.update(tab.eval(reader.READY_JS, timeout=8) or {})
                except Exception as exc:  # noqa: BLE001
                    info["error"] = str(exc)
                finally:
                    tab.close()
            out[surface] = info
        return out

    def ready_surfaces(self) -> list[str]:
        probe = self.probe()
        ready = [s for s, info in probe.items()
                 if info.get("composer") and not info.get("challenge")]
        return [s for s in AUTO_PRIORITY if s in ready]

    def ensure_tab(self, surface: str):
        surf = SURFACES[surface]
        targets = self.cdp.targets()
        matches = [t for t in targets if surface_of(t.get("url", ""), SURFACES) == surface]
        chosen = None
        for t in matches:
            if (t.get("url") or "").rstrip("/") == surf.base_url.rstrip("/"):
                chosen = t
                break
        if chosen is None and matches:
            chosen = matches[0]
        if chosen is None:
            chosen = self.cdp.new_target(surf.base_url)
        ws = chosen.get("webSocketDebuggerUrl")
        if not ws:
            raise TransportError(f"{surface}: target has no webSocketDebuggerUrl")
        tab = Tab(ws, timeout=30)
        tab.target_id = chosen.get("id", "")
        tab.navigate(surf.base_url)
        info = reader.wait_ready(tab, timeout=self.ready_timeout)
        if not info.get("ready"):
            tab.close()
            reason = info.get("reason", "not-ready")
            raise TransportError(f"{surface}: {reason}")
        return tab

    def close(self):
        pass


class _RunLock:
    def __init__(self, home: Path):
        self.path = home / ".run.lock"
        self.fh = None

    def __enter__(self):
        self.fh = open_private_lock(self.path)
        try:
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.fh.close()
            self.fh = None
            raise TransportError(
                "another jarvis-consult run is in progress (run lock held)") from None
        return self

    def __exit__(self, *exc):
        if self.fh:
            try:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            finally:
                self.fh.close()


def _safe_name(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", text)


def _write_text(path: Path, text: str) -> None:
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


def run_consult(*, question: str, context_files: list[str] | None = None,
                seats: str | list[Seat] | None = None, item: str | None = None,
                consult_id: str | None = None, home: Path | str | None = None,
                driver=None, limiter: RateLimiter | None = None,
                max_chars: int = MAX_PACK_CHARS, answer_timeout: float = reader.ANSWER_TIMEOUT,
                poll: float = reader.POLL, dry_run: bool = False,
                screens_dir: Path | str | None = None, rounds: int = 1,
                ledger_path: Path | str | None = None) -> dict:
    """Run one consult end to end (or a side-effect-free plan when ``dry_run``)."""
    guard.check_kill_switch()
    home_path = Path(home).expanduser() if home else state_home()
    if isinstance(seats, str) or seats is None:
        seat_list = parse_seats(seats)
    else:
        seat_list = list(seats)

    if not seat_list:
        # auto: pick the first ready surfaces in priority order
        drv = driver or CDPDriver()
        ready = drv.ready_surfaces()
        seat_list = seats_from_names(ready[:len(ROLES)])
        if len(seat_list) < 2:
            raise UsageError(
                "auto seats found fewer than 2 ready browser surfaces "
                f"({', '.join(ready) or 'none'}); pass --seats ROLE:SURFACE,...")
    if len(seat_list) < 2:
        raise UsageError("a consult needs 2-3 seats; got "
                         f"{len(seat_list)} ({', '.join(f'{s.role}:{s.surface}' for s in seat_list)})")
    if len(seat_list) > len(ROLES):
        raise UsageError(f"a consult seats at most {len(ROLES)} surfaces")

    cid = consult_id or ledger.make_id()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{4,40}", cid):
        raise UsageError("consult id must be 4-40 chars of A-Za-z0-9_.-")

    ctx = guard.read_context(list(context_files or []), max_total=max_chars)
    pack = prompts.build_pack(item, question, ctx)
    guard.check_pack(pack, max_chars, source="context pack")
    guard.check_text(question, source="question")

    plan: list[dict] = []
    for seat in seat_list:
        marker = prompts.make_marker(cid, seat.role)
        end_marker = prompts.make_end_marker(cid, seat.role)
        if marker in pack or end_marker in pack:
            raise UsageError("marker collides with the context pack; retry with a new id")
        prompt = prompts.build_seat_prompt(seat.role, pack, marker, end_marker)
        guard.check_text(prompt, source=f"prompt for {seat.surface}")
        guard.check_pack_size(prompt, max_chars + 8_000)
        plan.append({"seat": seat, "marker": marker, "end_marker": end_marker,
                     "prompt": prompt})

    limiter = limiter or RateLimiter(home=home_path)
    rate_checks: dict[str, dict] = {}

    if dry_run:
        allowed_plan: list[dict] = []
        for entry in plan:
            surface = entry["seat"].surface
            ok, reason, wait = limiter.check(surface)
            rate_checks[surface] = {"allowed": ok, "reason": reason,
                                    "retry_after_seconds": round(wait, 1)}
            if ok:
                allowed_plan.append(entry)
        return {
            "dry_run": True, "id": cid, "item": item or "", "question": question,
            "pack_chars": len(pack), "context_files": [p for p, _ in ctx],
            "seats": [e["seat"].as_dict() for e in plan],
            "rate_checks": rate_checks,
            "plan": [{"surface": e["seat"].surface, "role": e["seat"].role,
                      "marker": e["marker"], "end_marker": e["end_marker"],
                      "prompt_chars": len(e["prompt"]),
                      "prompt": e["prompt"]} for e in plan],
        }

    drv = driver or CDPDriver()
    drv.health()
    # Hold the run lock before touching run_dir: a second concurrent consult
    # must be refused before it can overwrite an in-flight run's files.
    with _RunLock(home_path):
        # Check seats under the run lock so two concurrent consults cannot
        # both plan the same sends as allowed.  This pass is read-only: a
        # refusal records nothing.
        candidates: list[dict] = []
        for entry in plan:
            surface = entry["seat"].surface
            ok, reason, wait = limiter.check(surface)
            rate_checks[surface] = {"allowed": ok, "reason": reason,
                                    "retry_after_seconds": round(wait, 1)}
            if ok:
                candidates.append(entry)
        if len(candidates) < 2:
            detail = "; ".join(f"{s}: {c['reason']} (retry in {c['retry_after_seconds']}s)"
                               for s, c in rate_checks.items() if not c["allowed"])
            raise PolicyRefusal(
                f"refused by per-chatbot rate limits, nothing was sent: "
                f"only {len(candidates)} of {len(plan)} seats allowed ({detail})")

        run_dir = home_path / "runs" / cid
        run_dir.mkdir(parents=True, exist_ok=True)
        scr_dir = Path(screens_dir).expanduser() if screens_dir else run_dir
        scr_dir.mkdir(parents=True, exist_ok=True)
        _write_text(run_dir / "question.md", f"# {item or cid}\n\n{question}\n")
        for entry in plan:
            _write_text(run_dir / f"prompt-{entry['seat'].surface}.md", entry["prompt"])

        started = time.time()
        results: dict[str, dict] = {}
        result_lock = threading.Lock()

        # Open tabs first, then reserve all seats in one atomic batch.  A
        # failed tab setup consumes no rate-limit quota, and reserve_many
        # writes nothing unless at least min_allowed seats are allowed.
        def open_tab(entry: dict) -> tuple[str, object | None, str | None]:
            surface = entry["seat"].surface
            try:
                return surface, drv.ensure_tab(surface), None
            except Exception as exc:  # noqa: BLE001
                return surface, None, f"{type(exc).__name__}: {exc}"

        with ThreadPoolExecutor(max_workers=len(candidates)) as pool:
            opened = list(pool.map(open_tab, candidates))
        tabs = {s: tab for s, tab, err in opened if tab is not None}
        for surface, tab, err in opened:
            if tab is None:
                role = next(e["seat"].role for e in candidates
                            if e["seat"].surface == surface)
                results[surface] = {"surface": surface, "role": role,
                                    "status": "error", "text": "",
                                    "detail": err}

        ready = [e for e in candidates if e["seat"].surface in tabs]
        if len(ready) < 2:
            detail = "; ".join(f"{s}: {err}" for s, tab, err in opened if tab is None)
            raise TransportError(
                f"fewer than 2 seats ready to send, nothing was sent: "
                f"{len(ready)} of {len(plan)} seats opened a tab ({detail})")

        reserved: list[tuple[dict, object, float]] = []
        if ready:
            min_allowed = 2
            reservations = limiter.reserve_many(
                [e["seat"].surface for e in ready], min_allowed=min_allowed)
            for entry in ready:
                surface = entry["seat"].surface
                ok, reason, wait, sent_at = reservations[surface]
                rate_checks[surface] = {"allowed": ok, "reason": reason,
                                        "retry_after_seconds": round(wait, 1)}
                if ok and sent_at is not None:
                    reserved.append((entry, tabs[surface], sent_at))
                else:
                    results[surface] = {
                        "surface": surface, "role": entry["seat"].role,
                        "status": "rate-limited", "text": "", "detail": reason,
                        "retry_after_seconds": round(wait, 1)}
            if len(reserved) < min_allowed:
                detail = "; ".join(
                    f"{s}: {c['reason']} (retry in {c['retry_after_seconds']}s)"
                    for s, c in rate_checks.items() if not c["allowed"])
                raise PolicyRefusal(
                    f"refused by per-chatbot rate limits, nothing was sent: "
                    f"only {len(reserved)} of {len(plan)} seats allowed ({detail})")

        def work(item: tuple[dict, object, float]) -> None:
            entry, tab, sent_at = item
            seat = entry["seat"]
            surface = seat.surface
            out = {"surface": surface, "role": seat.role, "status": "error", "text": ""}
            try:
                # Recheck immediately before sending, per seat: the entry
                # check may be minutes old by now (seat parsing, context
                # read, tab opening, rate-limit reservation), and a switch
                # flipped in that window must stop this send.  No cfg is
                # passed or cached, so guard re-reads the configured
                # security.kill_switch_path (plus env/user/system) each
                # time; PolicyRefusal propagates out of work() below.
                guard.check_kill_switch()
                out["sent_at"] = ledger.utc_now(sent_at)
                answer = reader.deliver_and_read(
                    tab, entry["prompt"], entry["marker"], entry["end_marker"],
                    answer_timeout=answer_timeout, poll=poll,
                    sendguard_store=home_path / "sendguard.sqlite3")
                out.update(answer)
                if answer.get("text"):
                    _write_text(run_dir / f"answer-{surface}.md", answer["text"] + "\n")
                if answer.get("status") != "not-sent":
                    try:
                        shot = screens.save_png(tab, scr_dir / f"screen-{surface}.png")
                        out["screenshot"] = shot
                    except Exception as exc:  # noqa: BLE001
                        out["screenshot_error"] = str(exc)
            except PolicyRefusal:
                raise
            except Exception as exc:  # noqa: BLE001
                out.setdefault("detail", f"{type(exc).__name__}: {exc}")
                out["status"] = "error"
                try:
                    shot = screens.save_png(tab, scr_dir / f"screen-{surface}.png")
                    out["screenshot"] = shot
                except Exception:  # noqa: BLE001
                    pass
            finally:
                with result_lock:
                    results[surface] = out

        if reserved:
            with ThreadPoolExecutor(max_workers=len(reserved)) as pool:
                list(pool.map(work, reserved))

        # rate-limited seats never touched a browser
        for entry in plan:
            surface = entry["seat"].surface
            if surface not in results:
                results[surface] = {
                    "surface": surface, "role": entry["seat"].role, "status": "rate-limited",
                    "text": "", "detail": rate_checks[surface]["reason"],
                    "retry_after_seconds": rate_checks[surface]["retry_after_seconds"],
                }

        ordered = [results[e["seat"].surface] for e in plan]
        participated = [r for r in ordered if r.get("status") in ("answered", "sent-not-yet")]
        run = {
            "id": cid, "ts": ledger.utc_now(started), "item": item or "",
            "question": question, "rounds": rounds,
            "context_files": [{"path": p, "chars": len(t)} for p, t in ctx],
            "pack_chars": len(pack),
            "seats": [e["seat"].as_dict() for e in plan],
            "results": ordered,
            "run_dir": str(run_dir),
            "screens_dir": str(scr_dir),
            "sent": bool(participated),
        }
        _write_text(run_dir / "run.json", json.dumps(run, indent=2, ensure_ascii=False) + "\n")

    if not participated:
        statuses = ", ".join(f"{r['surface']}={r['status']}" for r in ordered)
        raise TransportError(
            f"no seat delivered the prompt ({statuses}); no ledger row written. "
            f"Run files: {run_dir}")

    row = ledger.append_row({
        "ts": ledger.utc_now(started), "id": cid, "item": item or "",
        "question": question, "surfaces": [e["seat"].as_dict() for e in plan],
        "rounds": rounds, "result": "unresolved", "changed": [], "hit_for": [],
        "verified": False, "note": str(run_dir),
    }, path=ledger_path)
    run["ledger_row"] = row
    return run
