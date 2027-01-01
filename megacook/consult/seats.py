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
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ..private_fs import open_private_lock
from . import (AUTO_PRIORITY, MAX_PACK_CHARS, ROLES, SURFACES, resolve_surface, state_home)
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


def _validate_seats(seats) -> list[Seat]:
    """Normalise and validate a seat list from any entry point.

    ``parse_seats`` has always checked roles and duplicates, but a
    caller-supplied ``list[Seat]`` (or ``seats_from_names``) bypassed it:
    duplicate surfaces/roles silently overwrote each other in results and
    prompt files keyed by surface, and unknown roles only failed later,
    after other work.  Every entry point now goes through here, before any
    driver or rate-limit touch.
    """
    validated: list[Seat] = []
    for seat in seats:
        role_raw = getattr(seat, "role", None)
        surface_raw = getattr(seat, "surface", None)
        if not isinstance(role_raw, str) or not isinstance(surface_raw, str):
            raise UsageError(f"bad seat {seat!r}; expected Seat(role, surface)")
        role = role_raw.strip().lower()
        surface = resolve_surface(surface_raw)
        if role not in ROLES:
            raise UsageError(f"unknown role {role!r}; expected one of {', '.join(ROLES)}")
        if role in {s.role for s in validated}:
            raise UsageError(f"role {role!r} is assigned twice")
        if surface in {s.surface for s in validated}:
            raise UsageError(f"surface {surface!r} is assigned twice")
        validated.append(Seat(role=role, surface=surface))
    return validated


def seats_from_names(names: list[str], roles: list[str] | None = None) -> list[Seat]:
    roles = list(roles or ROLES[:len(names)])
    if len(roles) != len(names):
        raise UsageError("roles and surfaces differ in length")
    return _validate_seats(
        [Seat(role=r, surface=n) for r, n in zip(roles, names)])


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
        """Open a fresh tab for ``surface``; never reuse an existing tab.

        Reusing a matching tab navigated it to the base URL, destroying
        whatever conversation/draft the user had open there (and a base-URL
        tab may still hold an unsent composer draft).  A fresh target in the
        same browser profile keeps the logged-in session without touching
        any user tab, and gives the consult clear ownership: every tab this
        returns is ours to close via :meth:`release_tab`.
        """
        surf = SURFACES[surface]
        chosen = self.cdp.new_target(surf.base_url)
        ws = chosen.get("webSocketDebuggerUrl")
        if not ws:
            if chosen.get("id"):
                self.cdp.close_target(chosen["id"])
            raise TransportError(f"{surface}: target has no webSocketDebuggerUrl")
        tab = Tab(ws, timeout=30)
        tab.target_id = chosen.get("id", "")
        try:
            tab.navigate(surf.base_url)
            info = reader.wait_ready(tab, timeout=self.ready_timeout)
            if not info.get("ready"):
                reason = info.get("reason", "not-ready")
                raise TransportError(f"{surface}: {reason}")
        except BaseException:
            self.release_tab(tab)
            raise
        return tab

    def release_tab(self, tab) -> None:
        """Close a tab opened by :meth:`ensure_tab` (websocket and target).

        ``Tab.close`` alone only drops the websocket and leaks the browser
        tab.  Best-effort: a close failure must not mask the run's result.
        """
        try:
            tab.close()
        except Exception:  # noqa: BLE001
            pass
        target_id = getattr(tab, "target_id", "")
        if target_id:
            try:
                self.cdp.close_target(target_id)
            except Exception:  # noqa: BLE001
                pass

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


def _refuse_existing_run(run_dir: Path, cid: str) -> None:
    """Fail closed if ``run_dir`` already holds a previous run's evidence.

    Reusing a consult id used to overwrite question/prompt/run.json while
    stale answer/screen files from the earlier run remained as false
    evidence.  An existing non-empty (or symlinked / non-directory) run_dir
    is refused untouched; an empty directory contains no run and is fine.
    """
    if run_dir.is_symlink() or (run_dir.exists() and not run_dir.is_dir()):
        raise UsageError(
            f"consult id {cid!r} already exists at {run_dir} and is not a "
            "plain run directory; refusing to overwrite it, pick a new id")
    if run_dir.is_dir() and any(run_dir.iterdir()):
        raise UsageError(
            f"consult id {cid!r} already contains a run at {run_dir}; "
            "refusing to overwrite its evidence, pick a new id")


def _close_tabs(drv, tabs: dict) -> None:
    """Close every opened tab, best-effort, without masking the run result."""
    release = getattr(drv, "release_tab", None)
    for tab in tabs.values():
        try:
            if callable(release):
                release(tab)
            else:
                tab.close()
        except Exception:  # noqa: BLE001
            pass


def run_consult(*, question: str, context_files: list[str] | None = None,
                seats: str | list[Seat] | None = None, item: str | None = None,
                consult_id: str | None = None, home: Path | str | None = None,
                driver=None, limiter: RateLimiter | None = None,
                max_chars: int = MAX_PACK_CHARS, answer_timeout: float = reader.ANSWER_TIMEOUT,
                poll: float = reader.POLL, dry_run: bool = False,
                screens_dir: Path | str | None = None, rounds: int = 1,
                ledger_path: Path | str | None = None) -> dict:
    """Run one consult end to end (or a side-effect-free plan when ``dry_run``)."""
    home_path = Path(home).expanduser() if home else state_home()
    if isinstance(seats, str) or seats is None:
        seat_list = parse_seats(seats)
    else:
        # Validate before any driver/rate-limit touch: a caller-supplied
        # list[Seat] must not bypass parse_seats' role/duplicate checks.
        raw_seats = list(seats)
        if len(raw_seats) > len(ROLES):
            raise UsageError(f"a consult seats at most {len(ROLES)} surfaces")
        seat_list = _validate_seats(raw_seats)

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
        # Refuse a reused consult id before checking limits or opening tabs:
        # the previous run's files are evidence and must stay byte-identical.
        run_dir = home_path / "runs" / cid
        _refuse_existing_run(run_dir, cid)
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

        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            # Pre-existing empty directory (no run inside) is claimable;
            # anything else was already refused above and is re-checked.
            _refuse_existing_run(run_dir, cid)
        scr_dir = Path(screens_dir).expanduser() if screens_dir else run_dir
        scr_dir.mkdir(parents=True, exist_ok=True)
        _write_text(run_dir / "question.md", f"# {item or cid}\n\n{question}\n")
        for entry in plan:
            _write_text(run_dir / f"prompt-{entry['seat'].surface}.md", entry["prompt"])

        started = time.time()
        results: dict[str, dict] = {}
        result_lock = threading.Lock()

        tabs: dict[str, object] = {}
        try:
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
        finally:
            # Every opened tab is closed on success, refusal and
            # exception paths alike; leaked tabs pile up in the
            # user's browser and hold live conversations open.
            _close_tabs(drv, tabs)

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
