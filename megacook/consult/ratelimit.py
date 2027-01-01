"""Per-chatbot rate limits at human pace (hard-limit side of JUDGEMENT.md s3).

Every browser surface has its own token bucket expressed as three knobs:

* ``min_gap_seconds`` -- minimum spacing between two sends on the same surface,
* ``max_per_hour``    -- sends in any rolling 60 minutes,
* ``max_per_day``     -- sends in any rolling 24 hours.

Usage timestamps live in ``<state_home>/limits-usage.json`` and survive restarts; limits
overrides live in ``<state_home>/limits.json``.  Both are read/modified under an advisory
file lock so two concurrent consults cannot both slip past the same gap.  An unreadable
state file fails closed: the tool refuses rather than silently resetting the counters.
"""
from __future__ import annotations

import json
import math
import os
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


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return default
        return json.loads(raw)
    except (OSError, ValueError) as exc:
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
    def limits_for(self, surface: str) -> dict[str, float]:
        surface = resolve_surface(surface)
        surf = SURFACES[surface]
        base = {
            "min_gap_seconds": float(surf.min_gap_seconds),
            "max_per_hour": float(surf.max_per_hour),
            "max_per_day": float(surf.max_per_day),
        }
        override = self._overrides().get(surface, {})
        if isinstance(override, dict):
            for key in ("min_gap_seconds", "max_per_hour", "max_per_day"):
                if key in override:
                    try:
                        value = float(override[key])
                    except (TypeError, ValueError):
                        raise UsageError(
                            f"limits.json: {surface}.{key} must be a number") from None
                    # NaN comparisons are all False, so a NaN limit silently
                    # disabled every check; inf/negative are never a sane
                    # human-pace limit either.  Fail closed like a corrupt file.
                    if isinstance(override[key], bool) or not math.isfinite(value) \
                            or value < 0:
                        raise UsageError(
                            f"limits.json: {surface}.{key} must be a finite, "
                            "non-negative number")
                    base[key] = value
        return base

    def _overrides(self) -> dict:
        data = _read_json(self.limits_path, {})
        if not isinstance(data, dict):
            raise UsageError(f"{self.limits_path}: expected a JSON object")
        surf = data.get("surfaces", {})
        if not isinstance(surf, dict):
            raise UsageError(f"{self.limits_path}: 'surfaces' must be a JSON object")
        return surf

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

    def _load_usage(self) -> dict[str, list[float]]:
        data = _read_json(self.usage_path, {})
        if not isinstance(data, dict):
            raise UsageError(f"{self.usage_path}: expected a JSON object")
        out: dict[str, list[float]] = {}
        for surface, stamps in data.items():
            if not isinstance(stamps, list):
                raise UsageError(f"{self.usage_path}: usage for {surface} is not a list")
            cleaned: list[float] = []
            for ts in stamps:
                if isinstance(ts, bool) or not isinstance(ts, (int, float)) \
                        or not math.isfinite(ts):
                    # An inf stamp never ages out of the day window and its
                    # min-gap wait is inf: the surface would refuse forever.
                    raise UsageError(f"{self.usage_path}: bad timestamp for {surface}")
                cleaned.append(float(ts))
            out[str(surface)] = cleaned
        return out

    @staticmethod
    def _prune(stamps: list[float], now: float) -> list[float]:
        return sorted(ts for ts in stamps if now - ts < DAY)

    def _window(self, surface: str, now: float) -> list[float]:
        return self._prune(self._load_usage().get(surface, []), now)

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
        if len(hour) >= lim["max_per_hour"]:
            # The earliest send in the hour window drops out at ts + HOUR.
            oldest = min(hour)
            waits.append((oldest + HOUR - now,
                          f"{len(hour):.0f}/{lim['max_per_hour']:.0f} in the last hour on "
                          f"{surface}"))
        if len(day) >= lim["max_per_day"]:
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
            usage = self._load_usage()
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
            usage = self._load_usage()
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

