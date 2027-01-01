"""Per-chatbot rate limits at human pace (hard-limit side of JUDGEMENT.md s3).

Every browser surface has its own token bucket expressed as three knobs:

* ``min_gap_seconds`` -- minimum spacing between two sends on the same surface,
* ``max_per_hour``    -- sends in any rolling 60 minutes,
* ``max_per_day``     -- sends in any rolling 24 hours.

Usage timestamps live in ``<state_home>/limits-usage.json`` and survive restarts; limits
overrides live in ``<state_home>/limits.json``.  Both are read/modified under an advisory
file lock so two concurrent consults cannot both slip past the same gap.  An unreadable
state file fails closed: the tool refuses rather than silently resetting the counters.
A structurally wrong override (non-object per-surface value, unknown knob, unknown
surface or top-level key) also fails closed rather than silently falling back to the
shipped defaults; alias spellings (``glm``) resolve onto their canonical surface.
Usage entries for unknown surfaces and stamps older than the day window are dropped
on load, so the next write prunes them instead of preserving them forever.
"""
from __future__ import annotations

import json
import math
import os
import stat
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from ..private_fs import open_private_lock
from . import SURFACES, resolve_surface, state_home
from .errors import UsageError

try:  # pragma: no cover - fcntl exists on Linux/macOS
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

HOUR = 3600.0
DAY = 86400.0

# Human-pace ceilings for limits.json overrides.  The shipped defaults are
# 4-6 sends/hour, 16-24/day and a 30-45s gap; an override may loosen them
# somewhat (or set a count to 0 to disable a surface) but may never turn
# this guard off: 60/hour is one send a minute, 240/day ten an hour around
# the clock, and a gap longer than a day only pins a surface forever.
MAX_PER_HOUR_CAP = 60
MAX_PER_DAY_CAP = 240
MAX_MIN_GAP_SECONDS = DAY
# A usage stamp slightly ahead of the clock (NTP step, VM resume) stays
# counted, conservatively; further ahead it would pin the surface, so the
# file fails closed instead.
MAX_FUTURE_SKEW_SECONDS = 300.0
# Both state files are tiny by construction (a handful of surfaces, at
# most MAX_PER_DAY_CAP stamps each inside the day window).  Anything
# larger is corrupt or planted, not something to buffer into memory.
MAX_STATE_BYTES = 1_048_576
MAX_STAMPS_PER_SURFACE = 10_000


def _strict_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            # Last-wins would let a planted duplicate key silently reset
            # the usage counters (or widen a limit) past the real value.
            raise ValueError("duplicate JSON object key")
        obj[key] = value
    return obj


def _strict_float(text):
    value = float(text)
    if not math.isfinite(value):  # e.g. 1e999 overflows to inf
        raise ValueError("non-finite JSON number")
    return value


def _strict_constant(text):
    raise ValueError(f"non-finite JSON constant {text}")


def _read_json(path: Path, default):
    # No-follow, non-blocking open of a regular single-link file only:
    # following a planted symlink/hardlink would read (and later replace)
    # a file that is not the state file, and opening a FIFO would hang.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        return default
    except OSError as exc:
        raise UsageError(
            f"cannot parse {path}: {exc}. Fail closed: fix or delete the file before "
            "sending again.") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise UsageError(
                f"cannot parse {path}: not a regular single-link file. Fail closed: "
                "fix or delete the file before sending again.")
        if info.st_size > MAX_STATE_BYTES:
            raise UsageError(
                f"cannot parse {path}: file exceeds {MAX_STATE_BYTES} bytes. "
                "Fail closed: fix or delete the file before sending again.")
        chunks = []
        remaining = MAX_STATE_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw_bytes = b"".join(chunks)
    except UsageError:
        raise
    except OSError as exc:
        raise UsageError(
            f"cannot parse {path}: {exc}. Fail closed: fix or delete the file before "
            "sending again.") from None
    finally:
        os.close(fd)
    if len(raw_bytes) > MAX_STATE_BYTES:
        raise UsageError(
            f"cannot parse {path}: file exceeds {MAX_STATE_BYTES} bytes. "
            "Fail closed: fix or delete the file before sending again.")
    try:
        raw = raw_bytes.decode("utf-8")
        if not raw.strip():
            return default
        return json.loads(raw, object_pairs_hook=_strict_object,
                          parse_float=_strict_float,
                          parse_constant=_strict_constant)
    except (ValueError, RecursionError) as exc:
        # ValueError covers JSON syntax, duplicate keys, non-finite
        # numbers, oversized integer literals and non-UTF-8 bytes;
        # RecursionError covers pathologically nested JSON.
        raise UsageError(
            f"cannot parse {path}: {exc}. Fail closed: fix or delete the file before "
            "sending again.") from None


def _atomic_write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class RateLimiter:
    def __init__(self, home: Path | str | None = None,
                 clock: Callable[[], float] = time.time):
        self.home = Path(home).expanduser() if home else state_home()
        self.clock = clock
        self.limits_path = self.home / "limits.json"
        self.usage_path = self.home / "limits-usage.json"
        self._lock_path = self.home / ".limits.lock"

    def _finite_now(self, now):
        value = self.clock() if now is None else float(now)
        if not math.isfinite(value):
            raise UsageError("rate limiter clock returned a non-finite time")
        return value

    # -- configuration ---------------------------------------------------------------
    _KNOBS = ("min_gap_seconds", "max_per_hour", "max_per_day")

    def limits_for(self, surface: str) -> dict[str, float]:
        surface = resolve_surface(surface)
        surf = SURFACES[surface]
        base = {
            "min_gap_seconds": float(surf.min_gap_seconds),
            "max_per_hour": float(surf.max_per_hour),
            "max_per_day": float(surf.max_per_day),
        }
        base.update(self._overrides().get(surface, {}))
        return base

    def _overrides(self) -> dict[str, dict[str, float]]:
        """Validated limits.json overrides, keyed by canonical surface.

        The whole file is validated on every read, not just the surface
        being sent on: a typo anywhere means the operator's intended
        limits are not the ones in force, so fail closed (UsageError,
        like corrupt JSON) instead of silently using shipped defaults.
        """
        data = _read_json(self.limits_path, {})
        if not isinstance(data, dict):
            raise UsageError(f"{self.limits_path}: expected a JSON object")
        unknown_top = sorted(set(data) - {"surfaces"})
        if unknown_top:
            raise UsageError(
                f"limits.json: unknown top-level key(s) "
                f"{', '.join(ascii(k) for k in unknown_top)}; "
                "expected only 'surfaces'")
        surf = data.get("surfaces", {})
        if not isinstance(surf, dict):
            raise UsageError(f"{self.limits_path}: 'surfaces' must be a JSON object")
        out: dict[str, dict[str, float]] = {}
        for name, override in surf.items():
            try:
                surface = resolve_surface(name)
            except UsageError:
                raise UsageError(
                    f"limits.json: override for unknown surface {ascii(name)}; "
                    f"known: {', '.join(sorted(SURFACES))}") from None
            if surface in out:
                raise UsageError(
                    f"limits.json: duplicate override for surface {surface} "
                    f"(alias and canonical spellings both present)")
            if not isinstance(override, dict):
                raise UsageError(
                    f"limits.json: {surface} override must be a JSON object "
                    f"of limit knobs, not {type(override).__name__}")
            unknown = sorted(set(override) - set(self._KNOBS))
            if unknown:
                raise UsageError(
                    f"limits.json: {surface} has unknown limit key(s) "
                    f"{', '.join(ascii(k) for k in unknown)}; "
                    f"known: {', '.join(self._KNOBS)}")
            out[surface] = self._validate_knobs(surface, override)
        return out

    def _validate_knobs(self, surface: str, override: dict) -> dict[str, float]:
        caps = {"max_per_hour": MAX_PER_HOUR_CAP,
                "max_per_day": MAX_PER_DAY_CAP}
        cleaned: dict[str, float] = {}
        for key in self._KNOBS:
            if key not in override:
                continue
            raw = override[key]
            # Only a real JSON number: a string like "5" (or a bool)
            # is a config error, not a limit to silently coerce.
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise UsageError(
                    f"limits.json: {surface}.{key} must be a number")
            try:
                value = float(raw)
            except OverflowError:  # huge integer literal
                raise UsageError(
                    f"limits.json: {surface}.{key} must be a finite, "
                    "non-negative number") from None
            # NaN comparisons are all False, so a NaN limit silently
            # disabled every check; inf/negative are never a sane
            # human-pace limit either.  Fail closed like a corrupt file.
            if not math.isfinite(value) or value < 0:
                raise UsageError(
                    f"limits.json: {surface}.{key} must be a finite, "
                    "non-negative number")
            if key in caps:
                # Counts are whole sends (0 disables the surface) and
                # capped so an override cannot switch the guard off.
                if value != int(value) or value > caps[key]:
                    raise UsageError(
                        f"limits.json: {surface}.{key} must be a whole "
                        f"number between 0 and {caps[key]}")
            elif value > MAX_MIN_GAP_SECONDS:
                raise UsageError(
                    f"limits.json: {surface}.{key} must be between 0 and "
                    f"{MAX_MIN_GAP_SECONDS:.0f} seconds")
            cleaned[key] = value
        return cleaned

    # -- state -----------------------------------------------------------------------
    @contextmanager
    def _locked(self):
        self.home.mkdir(parents=True, exist_ok=True)
        if fcntl is None:  # pragma: no cover
            yield
            return
        with open_private_lock(self._lock_path) as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _load_usage(self, now: float | None = None) -> dict[str, list[float]]:
        now = self._finite_now(now)
        data = _read_json(self.usage_path, {})
        if not isinstance(data, dict):
            raise UsageError(f"{self.usage_path}: expected a JSON object")
        out: dict[str, list[float]] = {}
        for surface, stamps in data.items():
            try:
                canonical = resolve_surface(surface)
            except UsageError:
                # Unknown-surface entries can never count against a real
                # surface; dropping them (the next write then prunes the
                # file) is the recovery path, instead of a planted/future
                # stamp under an unknown name pinning every surface closed
                # until the state file is hand-edited.  Their contents are
                # not validated: they are discarded either way, and the
                # file-size cap already bounds what is read.
                continue
            if not isinstance(stamps, list) \
                    or len(stamps) > MAX_STAMPS_PER_SURFACE:
                raise UsageError(
                    f"{self.usage_path}: usage for {ascii(surface)} is not a list")
            cleaned: list[float] = []
            for ts in stamps:
                if isinstance(ts, bool) or not isinstance(ts, (int, float)):
                    raise UsageError(
                        f"{self.usage_path}: bad timestamp for {ascii(surface)}")
                try:
                    value = float(ts)
                except OverflowError:  # huge integer literal
                    raise UsageError(
                        f"{self.usage_path}: bad timestamp for "
                        f"{ascii(surface)}") from None
                if not math.isfinite(value) or value < 0 \
                        or value > now + MAX_FUTURE_SKEW_SECONDS:
                    # An inf/far-future stamp never ages out of the day
                    # window and its min-gap wait pins the surface for
                    # years; a negative stamp is never a real send.
                    # Fail closed rather than guess which stamps to trust.
                    raise UsageError(
                        f"{self.usage_path}: bad timestamp for {ascii(surface)}")
                # Expired stamps no longer count in any window; dropping
                # them here means every write prunes all surfaces, not
                # just the one being reserved/recorded.
                if now - value < DAY:
                    cleaned.append(value)
            # Alias spellings merge onto the canonical surface (counted,
            # conservatively) rather than being preserved as a second,
            # never-pruned bucket.
            merged = out.get(canonical, []) + cleaned
            if len(merged) > MAX_STAMPS_PER_SURFACE:
                raise UsageError(
                    f"{self.usage_path}: usage for {ascii(surface)} is not a list")
            if merged:
                out[canonical] = sorted(merged)
            else:
                out.pop(canonical, None)
        return out

    @staticmethod
    def _prune(stamps: list[float], now: float) -> list[float]:
        return sorted(ts for ts in stamps if now - ts < DAY)

    def _window(self, surface: str, now: float) -> list[float]:
        return self._prune(self._load_usage(now).get(surface, []), now)

    # -- public API ------------------------------------------------------------------
    @staticmethod
    def _decide(surface: str, now: float, stamps: list[float],
                lim: dict[str, float]) -> tuple[bool, str, float]:
        hour = [ts for ts in stamps if now - ts < HOUR]
        day = stamps
        waits: list[tuple[float, str]] = []

        if day and now - day[-1] < lim["min_gap_seconds"]:
            gap_left = lim["min_gap_seconds"] - (now - day[-1])
            waits.append((gap_left, f"min gap {lim['min_gap_seconds']:.0f}s on {surface}"))
        if lim["max_per_hour"] <= 0:
            # Zero is the documented way to disable a surface: refuse
            # cleanly with a bounded retry_after, even with no usage yet
            # (min() of the empty window used to crash here).
            waits.append((HOUR, f"0/0 in the last hour on {surface} "
                                "(surface disabled)"))
        elif len(hour) >= lim["max_per_hour"]:
            # The earliest send in the hour window drops out at ts + HOUR.
            oldest = min(hour)
            waits.append((oldest + HOUR - now,
                          f"{len(hour):.0f}/{lim['max_per_hour']:.0f} in the last hour on "
                          f"{surface}"))
        if lim["max_per_day"] <= 0:
            waits.append((DAY, f"0/0 in the last day on {surface} "
                               "(surface disabled)"))
        elif len(day) >= lim["max_per_day"]:
            oldest = min(day)
            waits.append((oldest + DAY - now,
                          f"{len(day):.0f}/{lim['max_per_day']:.0f} in the last day on "
                          f"{surface}"))
        if not waits:
            return True, "ok", 0.0
        wait, reason = max(waits, key=lambda w: w[0])
        return False, reason, max(0.0, float(wait))

    def check(self, surface: str, now: float | None = None) -> tuple[bool, str, float]:
        """Return ``(allowed, reason, retry_after_seconds)`` for one send on ``surface``.

        Read-only: never records a send.  Use :meth:`reserve` for the atomic
        check-and-record needed before actually sending.
        """
        now = self._finite_now(now)
        surface = resolve_surface(surface)
        lim = self.limits_for(surface)
        stamps = self._window(surface, now)
        return self._decide(surface, now, stamps, lim)

    def reserve(self, surface: str, now: float | None = None
                ) -> tuple[bool, str, float, float | None]:
        """Atomically check limits and record one send on ``surface``.

        The usage read, limit check and timestamp write happen under one lock
        acquisition, so two concurrent callers cannot both pass the check.
        Returns ``(allowed, reason, retry_after_seconds, recorded_at)``;
        ``recorded_at`` is ``None`` and nothing is written when refused.
        """
        return self.reserve_many([surface], now=now, min_allowed=1)[resolve_surface(surface)]

    def reserve_many(self, surfaces: list[str], now: float | None = None,
                     min_allowed: int = 1
                     ) -> dict[str, tuple[bool, str, float, float | None]]:
        """Atomically check and reserve one send on each of ``surfaces``.

        All checks and writes happen under one lock acquisition.  If fewer
        than ``min_allowed`` surfaces are allowed, nothing is written and
        every surface is reported refused.  Returns a mapping of surface to
        ``(allowed, reason, retry_after_seconds, recorded_at)``.

        Lock ordering: callers that also hold a run lock (``seats.run_consult``)
        take ``.limits.lock`` while holding ``.run.lock``; nothing takes them
        in the reverse order.

        Reservations are deliberately conservative: once recorded they are not
        refunded if a later send fails or times out, because a timeout may
        still have delivered and a refund could allow a second send past the
        limit.
        """
        now = self._finite_now(now)
        resolved = [resolve_surface(s) for s in surfaces]
        if len(set(resolved)) != len(resolved):
            raise ValueError(f"duplicate surfaces in reserve_many: {resolved}")
        if min_allowed < 1 or min_allowed > len(resolved):
            raise ValueError(f"min_allowed must be between 1 and {len(resolved)}")
        with self._locked():
            lims = {surface: self.limits_for(surface) for surface in resolved}
            usage = self._load_usage(now)
            decisions: dict[str, tuple[bool, str, float, float | None]] = {}
            stamps_by: dict[str, list[float]] = {}
            allowed_surfaces: list[str] = []
            for surface in resolved:
                stamps = self._prune(usage.get(surface, []), now)
                stamps_by[surface] = stamps
                ok, reason, wait = self._decide(surface, now, stamps, lims[surface])
                decisions[surface] = (ok, reason, wait, None)
                if ok:
                    allowed_surfaces.append(surface)
            if len(allowed_surfaces) >= min_allowed:
                for surface in allowed_surfaces:
                    usage[surface] = stamps_by[surface] + [now]
                    decisions[surface] = (True, "ok", 0.0, now)
                _atomic_write(self.usage_path, usage)
            else:
                for surface in allowed_surfaces:
                    decisions[surface] = (
                        False,
                        f"only {len(allowed_surfaces)} of {len(resolved)} seats allowed "
                        f"(need {min_allowed})",
                        0.0, None)
        return decisions

    def record(self, surface: str, now: float | None = None) -> float:
        """Record one send on ``surface``.  Returns the timestamp recorded.

        Unconditional (no limit check).  Callers that are about to send must
        use :meth:`reserve` so the check and record cannot race.
        """
        now = self._finite_now(now)
        surface = resolve_surface(surface)
        with self._locked():
            usage = self._load_usage(now)
            usage[surface] = self._prune(usage.get(surface, []), now) + [now]
            _atomic_write(self.usage_path, usage)
        return now

    def usage(self, surface: str, now: float | None = None) -> dict[str, int]:
        now = self._finite_now(now)
        surface = resolve_surface(surface)
        stamps = self._window(surface, now)
        return {
            "hour": sum(1 for ts in stamps if now - ts < HOUR),
            "day": len(stamps),
            "total_recorded": len(stamps),
        }

    def describe(self, surface: str, now: float | None = None) -> dict:
        now = self._finite_now(now)
        allowed, reason, wait = self.check(surface, now)
        lim = self.limits_for(surface)
        return {
            "surface": surface,
            "allowed": allowed,
            "reason": reason,
            "retry_after_seconds": round(wait, 1),
            "limits": lim,
            **self.usage(surface, now),
        }

