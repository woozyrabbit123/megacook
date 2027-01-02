"""Quality-aware routing: measured per-model, per-task-class quality scores.

`auto` ranking historically used only observed success rate and latency, so a
fast model returning plausible-but-wrong answers still counted as a success.
This module adds a deterministic evaluation set (graded by the existing
``evalset`` oracles, plus a tool-call oracle), a persistent score store, and
the opt-in reordering maths used by ``[ranking] quality_aware``.

Invariants:
- Scores only ever *reorder* candidates; callers apply ``quality_order`` to
  models that already passed every policy gate (free allowlist, privacy,
  task-class, training-data, kill switch). Nothing here can admit a model.
- No prompt or response text is stored: only model, category, numeric score,
  source, case id and timestamps.
- Evaluation calls are pinned to an explicit model through the loopback
  router; a response served by a different model is recorded as skipped and
  never credited to the intended model.
- Everything is offline-testable: the eval runner takes a caller callable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
import threading
import time
from datetime import datetime, timezone
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from .config import state_dir
from .evalset import EvalSetError, grade_row, validate_oracle
from .private_fs import atomic_write_text, open_private_lock

try:  # pragma: no cover - fcntl exists on Linux
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

# Eval categories are task classes (see routing.TASK_CLASSES) plus the
# distinct tool_calling class, so scores line up with `rank --task <class>`.
CATEGORY_ALIASES = {
    "coding": "code",
    "structured_extraction": "extraction",
    "summarisation": "summarising",
    "summarization": "summarising",
    "tool-calling": "tool_calling",
    "tools": "tool_calling",
}
_CATEGORY_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}$")
_CASE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")

PRIOR_QUALITY = 0.5
PRIOR_WEIGHT = 1.0
CATASTROPHIC_WEIGHT = 3.0
CATASTROPHIC_MIN = 2
CATASTROPHIC_FACTOR = 0.5
MAX_EVENTS_PER_BUCKET = 500
# Persisted state is untrusted input (corrupt or planted files must fail
# closed to the neutral prior, never pin/poison/crash routing): cap the
# read, refuse links/non-regular files, and strictly validate every event.
MAX_QUALITY_BYTES = 8 * 1024 * 1024
MAX_FUTURE_SKEW_SECONDS = 300.0
MAX_MODEL_CHARS = 512
MAX_SOURCE_CHARS = 64
MAX_CASE_ID_CHARS = 128
MAX_COMPLETED_KEY_CHARS = 1024
_DEFAULT_HALF_LIFE = 604800.0


def normalize_category(value) -> str:
    if not isinstance(value, str):
        return ""
    name = value.strip().lower().replace("-", "_").replace(" ", "_")
    name = CATEGORY_ALIASES.get(name, name)
    return name if _CATEGORY_RE.match(name) else ""


_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

# Fixed, public, deterministic checks: at least coding, structured
# extraction, reasoning, tool calling and summarisation. Every answer is
# graded by a deterministic oracle; no model judges another model.
BUILTIN_CASES = [
    {
        "id": "code-add-function",
        "category": "code",
        "prompt": "Reply with only a Python function definition `def add(a, b):` "
                  "that returns a + b. No explanation, no markdown fences.",
        "oracle": {"type": "regex",
                   "pattern": r"def add\(a, b\):\s*\n\s+return a \+ b"},
    },
    {
        "id": "code-fix-off-by-one",
        "category": "code",
        "prompt": "This Python should return the last element of a list but is "
                  "wrong: `def last(xs): return xs[len(xs)]`. Reply with only "
                  "the corrected one-line function.",
        "oracle": {"type": "regex",
                   "pattern": r"def last\(xs\): return xs\[-1\]|def last\(xs\): return xs\[len\(xs\) ?- ?1\]"},
    },
    {
        "id": "extract-json-fields",
        "category": "extraction",
        "prompt": "Extract the fields from this text as a single-line JSON object "
                  "with keys name, age and city, and reply with only that JSON: "
                  "'Ada Lovelace is 36 and lives in London.'",
        "oracle": {"type": "equals",
                   "expected": '{"name": "Ada Lovelace", "age": 36, "city": "London"}'},
    },
    {
        "id": "extract-list-fields",
        "category": "extraction",
        "prompt": "Reply with only the comma-separated list of colours mentioned, "
                  "in order, lowercase: 'The flag is red, white and blue, with "
                  "a red stripe.'",
        "oracle": {"type": "equals", "expected": "red, white, blue"},
    },
    {
        "id": "reason-arithmetic",
        "category": "reasoning",
        "prompt": "A train travels 60 km in 45 minutes. Reply with only its speed "
                  "in km/h as a whole number.",
        "oracle": {"type": "equals", "expected": "80"},
    },
    {
        "id": "reason-logic",
        "category": "reasoning",
        "prompt": "All bloops are razzies. All razzies are lazzies. Are all "
                  "bloops lazzies? Reply with only yes or no.",
        "oracle": {"type": "equals", "expected": "yes"},
    },
    {
        "id": "tool-weather-call",
        "category": "tool_calling",
        "prompt": "What is the weather in Paris? Use the get_weather tool.",
        "tools": [_TOOL],
        "oracle": {"type": "tool_call", "name": "get_weather",
                   "arguments": {"city": "Paris"}},
    },
    {
        "id": "summarise-key-facts",
        "category": "summarising",
        "prompt": "Summarise in one sentence, mentioning the year, the city and "
                  "the outcome: 'In 1969, after years of work in Houston, the "
                  "Apollo programme landed astronauts on the Moon and returned "
                  "them safely to Earth.'",
        "oracle": {"type": "contains", "all": ["1969", "Houston", "Moon"]},
    },
]


class QualityError(ValueError):
    """Raised when an eval case file or quality record is invalid."""


class EvalCallError(Exception):
    """One evaluation call failed (quota exhaustion, router refusal, ...)."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def validate_case(case, where="case"):
    if not isinstance(case, dict):
        raise QualityError(f"{where}: each case must be a JSON object")
    extra = set(case) - {"id", "prompt", "category", "oracle", "tools", "notes",
                         "difficulty"}
    if extra:
        raise QualityError(f"{where}: unknown field(s) {sorted(extra)}")
    cid = case.get("id")
    if not isinstance(cid, str) or not _CASE_ID_RE.match(cid):
        raise QualityError(f"{where}: id must match {_CASE_ID_RE.pattern}")
    if not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
        raise QualityError(f"case {cid}: prompt must be a non-empty string")
    category = normalize_category(case.get("category"))
    if not category:
        raise QualityError(f"case {cid}: invalid category {case.get('category')!r}")
    oracle = case.get("oracle")
    if isinstance(oracle, dict) and oracle.get("type") == "tool_call":
        extra = set(oracle) - {"type", "name", "arguments"}
        if extra:
            raise QualityError(f"case {cid}: oracle unknown field(s) {sorted(extra)}")
        if not isinstance(oracle.get("name"), str) or not oracle["name"]:
            raise QualityError(f"case {cid}: tool_call oracle needs a tool name")
        if not isinstance(oracle.get("arguments", {}), dict):
            raise QualityError(f"case {cid}: tool_call arguments must be an object")
    else:
        try:
            validate_oracle(oracle, cid)
        except EvalSetError as exc:
            raise QualityError(str(exc)) from exc
    tools = case.get("tools")
    if tools is not None and (
            not isinstance(tools, list)
            or any(not isinstance(t, dict) or t.get("type") != "function"
                   for t in tools)):
        raise QualityError(f"case {cid}: tools must be a list of function tools")
    out = dict(case)
    out["category"] = category
    return out


def load_cases(path=None, *, include_builtin=True):
    """Built-in cases, optionally extended by a user JSONL file.

    User cases use the same schema (id, prompt, category, oracle, optional
    tools). Duplicate ids across the combined set are refused so a user file
    cannot silently shadow a fixed check.
    """
    cases = []
    seen = set()
    if include_builtin:
        for case in BUILTIN_CASES:
            checked = validate_case(case)
            checked["_builtin"] = True
            cases.append(checked)
            seen.add(checked["id"])
    if path:
        p = Path(path)
        if not p.is_file():
            raise QualityError(f"eval set file not found: {p}")
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise QualityError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
            checked = validate_case(row, where=f"{p}:{lineno}")
            if checked["id"] in seen:
                raise QualityError(f"duplicate case id {checked['id']!r}")
            seen.add(checked["id"])
            cases.append(checked)
    if not cases:
        raise QualityError("eval set is empty")
    return cases


def set_fingerprint(cases) -> str:
    payload = json.dumps(
        [{k: c.get(k) for k in ("id", "prompt", "category", "oracle", "tools")}
         for c in cases],
        sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _response_message(response):
    choices = response.get("choices") if isinstance(response, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict):
            return message
    return {}


def grade_response(case, response):
    """(passed, reason, catastrophic) for one model response.

    A tool-calling case answered without a valid, correctly-shaped tool call
    is catastrophic: repeated invalid tool calls are the failure mode that
    breaks agent loops, so they weigh more and can demote a model for that
    task class only.
    """
    oracle = case["oracle"]
    message = _response_message(response)
    if oracle.get("type") == "tool_call":
        calls = message.get("tool_calls")
        if not isinstance(calls, list) or not calls:
            return False, "no tool call returned", True
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict) or fn.get("name") != oracle["name"]:
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    return False, "tool call arguments are not valid JSON", True
            if not isinstance(args, dict):
                return False, "tool call arguments are not an object", True
            expected = oracle.get("arguments") or {}
            if all(args.get(k) == v for k, v in expected.items()):
                return True, "ok", False
            return False, "tool call arguments mismatch", True
        return False, "wrong tool called", True
    content = message.get("content")
    if not isinstance(content, str):
        content = ""
    # grade_row expects an evalset task; difficulty is irrelevant to grading.
    task = {"id": case["id"], "prompt": case["prompt"],
            "category": "planning", "difficulty": "easy", "oracle": oracle}
    ok, reason = grade_row(task, {"id": case["id"], "output": content})
    return ok, reason, False


def _finite_number(value):
    """float(value) for real JSON numbers only; None for bool/str/NaN/inf/huge."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clean_text(value, limit):
    if not isinstance(value, str) or not value or len(value) > limit:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:  # lone surrogates cannot be persisted
        return None
    return value


def _valid_event(event):
    """Normalised event dict, or None if the persisted event is unusable."""
    if not isinstance(event, dict):
        return None
    ts = _finite_number(event.get("ts"))
    score = _finite_number(event.get("score"))
    if ts is None or ts < 0 or score is None or not 0.0 <= score <= 1.0:
        return None
    # Only a real JSON true earns the catastrophic weight; a truthy
    # string/number is ignored rather than trusted.
    catastrophic = event.get("catastrophic") is True
    out = {"ts": ts, "score": score,
           "source": _clean_text(event.get("source"), MAX_SOURCE_CHARS) or "eval"}
    case_id = _clean_text(event.get("case_id"), MAX_CASE_ID_CHARS)
    if case_id:
        out["case_id"] = case_id
    if catastrophic:
        out["catastrophic"] = True
    return out


def _sanitize_scores(scores):
    clean = {}
    if not isinstance(scores, dict):
        return clean
    for model, categories in scores.items():
        if _clean_text(model, MAX_MODEL_CHARS) is None \
                or not isinstance(categories, dict):
            continue
        buckets = {}
        for category, events in categories.items():
            if normalize_category(category) != category \
                    or not isinstance(events, list):
                continue
            valid = [e for e in (_valid_event(e) for e in events) if e]
            if valid:
                buckets[category] = valid[-MAX_EVENTS_PER_BUCKET:]
        if buckets:
            clean[model] = buckets
    return clean


def _sanitize_completed(completed):
    clean = {}
    if not isinstance(completed, dict):
        return clean
    for key, entry in completed.items():
        if _clean_text(key, MAX_COMPLETED_KEY_CHARS) is None \
                or not isinstance(entry, dict):
            continue
        ts = _finite_number(entry.get("ts"))
        status = _clean_text(entry.get("status"), MAX_SOURCE_CHARS)
        model = _clean_text(entry.get("model"), MAX_MODEL_CHARS)
        case_id = _clean_text(entry.get("case_id"), MAX_CASE_ID_CHARS)
        category = normalize_category(entry.get("category"))
        if ts is None or ts < 0 or not status or not model or not case_id \
                or not category:
            continue
        clean[key] = {"status": status, "model": model, "case_id": case_id,
                      "category": category, "ts": ts}
    return clean


def _no_duplicates(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate key {key!r}")
        data[key] = value
    return data


def _reject_constant(name):
    raise ValueError(f"non-finite constant {name}")


class QualityStore:
    """JSON score store: per-model, per-category events + eval completion.

    Only numeric outcomes are kept — never prompt or response text.
    """

    def __init__(self, path, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self._data = None
        self._sig = None
        # Serialises this instance's threads; the flock in _locked()
        # serialises instances and processes sharing the same file.
        self._lock = threading.RLock()

    @classmethod
    def for_config(cls, cfg, clock=time.time):
        return cls(state_dir(cfg) / "quality.json", clock=clock)

    def _signature(self):
        try:
            st = os.stat(self.path)
        except OSError:
            return None
        return (st.st_ino, st.st_mtime_ns, st.st_size)

    def _load(self, force=False):
        # Change-aware cache: another instance/process may have replaced
        # the file since we last read it; stat before reading so a replace
        # racing the read can only make the cached signature older than the
        # data, never newer. Persisted state is untrusted input: refuse
        # links/non-regular/oversized files and strict-validate every event.
        sig = self._signature()
        if self._data is not None and not force and sig == self._sig:
            return self._data
        raw = {}
        try:
            fd = os.open(self.path, os.O_RDONLY
                         | getattr(os, "O_NOFOLLOW", 0)
                         | getattr(os, "O_NONBLOCK", 0))
        except OSError:
            fd = None
        if fd is not None:
            try:
                info = os.fstat(fd)
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 \
                        and info.st_size <= MAX_QUALITY_BYTES:
                    chunks, remaining = [], MAX_QUALITY_BYTES + 1
                    while remaining > 0:
                        chunk = os.read(fd, min(65536, remaining))
                        if not chunk:
                            break
                        chunks.append(chunk)
                        remaining -= len(chunk)
                    blob = b"".join(chunks)
                    if len(blob) <= MAX_QUALITY_BYTES:
                        raw = json.loads(
                            blob.decode("utf-8"),
                            object_pairs_hook=_no_duplicates,
                            parse_constant=_reject_constant)
            except (OSError, ValueError, RecursionError):
                raw = {}
            finally:
                os.close(fd)
        if not isinstance(raw, dict):
            raw = {}
        self._data = {
            "version": 1,
            "scores": _sanitize_scores(raw.get("scores")),
            "completed": _sanitize_completed(raw.get("completed")),
        }
        self._sig = sig
        return self._data

    @contextmanager
    def _locked(self):
        """Exclusive cross-process lock for one read-modify-write.

        The lock file goes through ``open_private_lock``, so a planted
        symlink/hardlink/FIFO at the lock path fails closed instead of
        handing two writers flocks on different inodes.
        """
        with self._lock:
            if fcntl is None:  # pragma: no cover - non-POSIX fallback
                yield
                return
            lock_path = self.path.with_name(self.path.name + ".lock")
            with open_private_lock(lock_path) as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _save(self):
        # Callers hold _locked(), so no compliant writer can replace the
        # file between the write and recording its signature.
        atomic_write_text(
            self.path,
            json.dumps(self._data, indent=2, sort_keys=True,
                       allow_nan=False) + "\n",
            mkdir=True)
        self._sig = self._signature()

    def _now(self):
        try:
            now = _finite_number(self.clock())
        except Exception:
            now = None
        if now is None or now < 0:
            now = _finite_number(time.time()) or 0.0
        return now

    def record(self, model, category, score, *, source="eval", case_id=None,
               catastrophic=False, ts=None):
        category = normalize_category(category)
        if not category or _clean_text(model, MAX_MODEL_CHARS) is None:
            raise QualityError("model and a valid category are required")
        score = _finite_number(score)
        if score is None or not 0.0 <= score <= 1.0:
            raise QualityError("score must be a number in [0, 1]")
        if _clean_text(source, MAX_SOURCE_CHARS) is None:
            raise QualityError("source must be short plain text")
        if case_id is not None and \
                _clean_text(case_id, MAX_CASE_ID_CHARS) is None:
            raise QualityError("case_id must be short plain text")
        now = self._now()
        stamp = now if ts is None else _finite_number(ts)
        if stamp is None or stamp < 0 \
                or stamp > now + MAX_FUTURE_SKEW_SECONDS:
            raise QualityError("timestamp must be finite and not in the future")
        event = {"ts": stamp, "score": score, "source": source}
        if case_id:
            event["case_id"] = case_id
        if catastrophic:
            event["catastrophic"] = True
        with self._locked():
            # Reload under the lock: merging with what is on disk now is
            # what stops concurrent writers dropping each other's events
            # and completion markers.
            data = self._load(force=True)
            bucket = data["scores"].setdefault(model, {}).setdefault(category, [])
            bucket.append(event)
            del bucket[:-MAX_EVENTS_PER_BUCKET]
            self._save()
        return event

    def summary(self, model, category, *, now=None, half_life_seconds=604800.0,
                min_samples=3):
        """Decayed quality for one model/category.

        Older events decay toward the neutral prior, so a stale perfect
        record fades instead of pinning a model forever; effective_samples
        decays with them, dropping the model back below the minimum-sample
        gate until it is measured again.
        """
        category = normalize_category(category)
        parsed_now = self._now() if now is None else _finite_number(now)
        now = self._now() if parsed_now is None or parsed_now < 0 else parsed_now
        half = _finite_number(half_life_seconds)
        if half is None or half <= 0:
            half = _DEFAULT_HALF_LIFE
        minimum = _finite_number(min_samples)
        if minimum is None or minimum < 0:
            minimum = 3.0
        events = []
        if category and _clean_text(model, MAX_MODEL_CHARS) is not None:
            with self._lock:
                categories = self._load()["scores"].get(model)
                if isinstance(categories, dict) \
                        and isinstance(categories.get(category), list):
                    events = list(categories[category])
        weight = weighted = 0.0
        catastrophic = 0
        samples = 0
        last_at = None
        for raw_event in events[-MAX_EVENTS_PER_BUCKET:]:
            event = _valid_event(raw_event)
            # A future-dated event would never decay and pin the model;
            # only small clock skew is tolerated.
            if event is None or event["ts"] > now + MAX_FUTURE_SKEW_SECONDS:
                continue
            samples += 1
            w = 0.5 ** (max(0.0, now - event["ts"]) / half)
            if event.get("catastrophic"):
                catastrophic += 1
                w *= CATASTROPHIC_WEIGHT
            weight += w
            weighted += w * event["score"]
            last_at = event["ts"] if last_at is None else max(last_at, event["ts"])
        quality = (weighted + PRIOR_WEIGHT * PRIOR_QUALITY) / (weight + PRIOR_WEIGHT)
        return {
            "model": model, "category": category,
            "quality": round(quality, 6),
            "samples": samples,
            "effective_samples": round(weight, 4),
            "catastrophic": catastrophic,
            "last_at": last_at,
            "sufficient": weight >= minimum,
        }

    def snapshot(self):
        """Copy of the raw score buckets, for read-only reporting.

        Never writes and never takes the file lock, so reporting cannot
        create or mutate the store. Values are whatever is on disk;
        callers must tolerate malformed planted rows.
        """
        with self._lock:
            scores = self._load()["scores"]
            return {
                model: ({cat: (list(events) if isinstance(events, list)
                               else events)
                         for cat, events in cats.items()}
                        if isinstance(cats, dict) else cats)
                for model, cats in scores.items()}

    def is_completed(self, key):
        if _clean_text(key, MAX_COMPLETED_KEY_CHARS) is None:
            return False
        with self._lock:
            return key in self._load()["completed"]

    def mark_completed(self, key, status, *, model, case_id, category):
        if _clean_text(key, MAX_COMPLETED_KEY_CHARS) is None \
                or _clean_text(status, MAX_SOURCE_CHARS) is None \
                or _clean_text(model, MAX_MODEL_CHARS) is None \
                or _clean_text(case_id, MAX_CASE_ID_CHARS) is None \
                or not normalize_category(category):
            raise QualityError("completed record fields must be short plain text")
        with self._locked():
            data = self._load(force=True)
            data["completed"][key] = {
                "status": status, "model": model, "case_id": case_id,
                "category": normalize_category(category), "ts": self._now(),
            }
            self._save()


def _ranking_cfg(cfg):
    ranking = cfg.get("ranking") if isinstance(cfg, dict) else None
    return ranking if isinstance(ranking, dict) else {}


def explain_order(candidates, *, category, quality_store, base_scores=None,
                  health=None, latencies=None, availability=None, cfg=None,
                  now=None):
    """Rows explaining the quality-aware order for one task class.

    ``candidates`` is the already-gated (provider, model) list in its
    existing order. Availability and provider demotion stay primary (a
    quality score never promotes a cooling/demoted lane over a healthy one);
    within a tier, combined = base (success+latency ranking score) x health
    factor x quality factor. Models below the minimum sample size get the
    neutral quality factor, so they keep their existing relative order and
    are neither promoted nor punished on thin evidence (bounded passive
    exploration: they still serve in base order and accrue live outcomes).
    """
    ranking = _ranking_cfg(cfg)
    weight = _finite_number(ranking.get("quality_weight", 0.5))
    weight = 0.5 if weight is None else min(1.0, max(0.0, weight))
    min_samples = _finite_number(ranking.get("quality_min_samples", 3))
    if min_samples is None or min_samples < 0:
        min_samples = 3.0
    half = _finite_number(ranking.get("quality_half_life_seconds",
                                      _DEFAULT_HALF_LIFE))
    if half is None or half <= 0:
        half = _DEFAULT_HALF_LIFE
    base_scores = base_scores if isinstance(base_scores, dict) else {}
    health = health if isinstance(health, dict) else {}
    latencies = latencies if isinstance(latencies, dict) else {}
    rows = []
    for index, (provider, mid) in enumerate(candidates):
        model = f"{provider}/{mid}"
        info = quality_store.summary(model, category, now=now,
                                     half_life_seconds=half,
                                     min_samples=min_samples)
        quality = info["quality"] if info["sufficient"] else PRIOR_QUALITY
        quality_factor = (1.0 - weight) + weight * quality
        catastrophic_factor = 1.0
        if info["sufficient"] and info["catastrophic"] >= CATASTROPHIC_MIN:
            catastrophic_factor = CATASTROPHIC_FACTOR
        provider_health = health.get(provider)
        if not isinstance(provider_health, dict):
            provider_health = {}
        health_score = _finite_number(provider_health.get("score", 0.8))
        health_score = 0.8 if health_score is None else min(1.0, max(0.0, health_score))
        health_factor = 0.75 + 0.25 * health_score
        base = _finite_number(base_scores.get(model, 0.8))
        base = 0.8 if base is None else min(1e6, max(0.0, base))
        combined = base * health_factor * quality_factor * catastrophic_factor
        latency = _finite_number(latencies.get(model))
        rows.append({
            "model": model, "provider": provider, "id": mid,
            "category": info["category"],
            "base_score": round(base, 6),
            "health_score": round(health_score, 6),
            "health_factor": round(health_factor, 6),
            "demoted": bool(provider_health.get("demoted")),
            "available": (availability.get(model, True) is not False
                          if isinstance(availability, dict) else True),
            "p50_latency_seconds": (latency if latency is not None
                                            and latency >= 0 else None),
            "quality": info["quality"],
            "quality_factor": round(quality_factor, 6),
            "samples": info["samples"],
            "effective_samples": info["effective_samples"],
            "sufficient": info["sufficient"],
            "catastrophic": info["catastrophic"],
            "catastrophic_factor": catastrophic_factor,
            "last_at": info["last_at"],
            "combined": round(combined, 6),
            "_index": index,
        })
    rows.sort(key=lambda r: (not r["available"], r["demoted"],
                             -r["combined"], r["_index"]))
    for row in rows:
        del row["_index"]
    return rows


def quality_order(candidates, **kwargs):
    return [(row["provider"], row["id"])
            for row in explain_order(candidates, **kwargs)]


def run_eval(models, cases, *, max_calls, quality_store, caller, force=False):
    """Run cases against pinned models, resumably, under a hard call cap.

    ``caller(model, case)`` returns an OpenAI-style response dict (optionally
    with ``_megacook_model`` set from the router's X-Megacook-Model header)
    or raises EvalCallError. Already-completed (set, model, case) triples
    are skipped without spending a call, so a run stopped by quota
    exhaustion or the cap resumes where it left off. A response served by a
    different model than pinned (failover) is skipped, not credited, and not
    marked completed, so a later resume can retry it.
    """
    if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 1:
        raise QualityError("--max-calls must be a positive integer")
    models = list(models)
    if not models:
        raise QualityError("at least one --models entry is required")
    fingerprint = set_fingerprint(cases)
    summary = {"calls": 0, "passed": 0, "failed": 0, "skipped_completed": 0,
               "skipped_mismatch": 0, "errors": 0, "stopped_reason": "complete",
               "set_fingerprint": fingerprint, "results": []}
    total = len(models) * len(cases)
    done = 0
    for model in models:
        for case in cases:
            key = f"{fingerprint}|{model}|{case['id']}"
            if not force and quality_store.is_completed(key):
                summary["skipped_completed"] += 1
                done += 1
                continue
            if summary["calls"] >= max_calls:
                summary["stopped_reason"] = "max_calls"
                summary["remaining"] = total - done
                return summary
            summary["calls"] += 1
            try:
                response = caller(model, case)
            except EvalCallError as exc:
                summary["errors"] += 1
                summary["stopped_reason"] = (
                    "quota_exhausted" if exc.status in (429, 503) else "error")
                summary["error"] = str(exc)
                summary["remaining"] = total - done
                return summary
            served = None
            if isinstance(response, dict):
                served = response.get("_megacook_model") or response.get("model")
            bare = model.split("/", 1)[1] if "/" in model else model
            if served and served not in (model, bare):
                summary["skipped_mismatch"] += 1
                summary["results"].append(
                    {"model": model, "case_id": case["id"],
                     "category": case["category"], "status": "skipped_mismatch",
                     "served_by": served})
                done += 1
                continue
            passed, reason, catastrophic = grade_response(case, response)
            quality_store.record(model, case["category"], 1.0 if passed else 0.0,
                                 source="eval", case_id=case["id"],
                                 catastrophic=catastrophic)
            quality_store.mark_completed(
                key, "passed" if passed else "failed", model=model,
                case_id=case["id"], category=case["category"])
            summary["passed" if passed else "failed"] += 1
            summary["results"].append(
                {"model": model, "case_id": case["id"],
                 "category": case["category"],
                 "status": "passed" if passed else "failed",
                 "reason": reason, "catastrophic": catastrophic})
            done += 1
    summary["remaining"] = total - done
    return summary


def loopback_caller(cfg, timeout=120):
    """Caller that pins each eval case to its model via the loopback router.

    Going through the router keeps every existing gate in force (kill
    switch, £0/free allowlist, privacy, sendguard, yes-gate): an eval call
    is an ordinary explicit-model request for a fixed public prompt.
    """
    port = int(cfg["server"]["port"])
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(model, case):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": case["prompt"]}],
            "max_tokens": 512,
            "temperature": 0,
        }
        if case.get("tools"):
            body["tools"] = case["tools"]
        headers = {"Content-Type": "application/json",
                   "X-Megacook-Task": case["category"]}
        if case.get("_builtin"):
            # Fixed public prompts may use training-on-data free lanes.
            headers["X-Megacook-Content-Source"] = "technical"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with opener.open(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode() or "{}")
                selected = resp.headers.get("X-Megacook-Model")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise EvalCallError(f"router HTTP {exc.code}: {detail}",
                                status=exc.code) from None
        except (OSError, ValueError) as exc:
            raise EvalCallError(f"loopback router unreachable: {exc}") from None
        if isinstance(payload, dict) and selected:
            payload["_megacook_model"] = selected
        return payload

    return call


# --- quality report export -------------------------------------------------
# Scores drive ranking, but until now the only view was `rank --task` for
# already-configured candidates. The report enumerates everything measured
# in the store — including models no longer configured — as shareable
# Markdown or JSON. It is strictly read-only: no calls, no writes, no
# gating decisions, so it cannot admit, promote or spend anything.

def _iso_utc(ts):
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc) \
            .strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, ValueError):
        return None


def _report_params(cfg, half_life_seconds, min_samples):
    ranking = _ranking_cfg(cfg)
    if half_life_seconds is None:
        try:
            half_life_seconds = float(
                ranking.get("quality_half_life_seconds", 604800.0))
        except (TypeError, ValueError):
            half_life_seconds = 604800.0
    if min_samples is None:
        try:
            min_samples = float(ranking.get("quality_min_samples", 3))
        except (TypeError, ValueError):
            min_samples = 3.0
    half = float(half_life_seconds)
    if not math.isfinite(half) or half <= 0:
        half = 604800.0
    minimum = float(min_samples)
    if not math.isfinite(minimum) or minimum < 0:
        minimum = 3.0
    return half, (int(minimum) if minimum == int(minimum) else minimum)


def build_quality_report(quality_store, *, category=None, now=None, cfg=None,
                         half_life_seconds=None, min_samples=None):
    """Shareable per-model/per-category quality report from the store.

    Quality and effective samples reuse ``QualityStore.summary`` so the
    numbers are exactly the decayed values ranking sees. A bucket is
    ``stale`` when its newest sample is older than one half-life (its
    evidence has decayed by more than half) and ``sufficient`` when its
    effective samples clear the ranking minimum-sample gate. Malformed
    planted buckets are skipped, never trusted or repaired.
    """
    wanted = None
    if category is not None:
        wanted = normalize_category(category)
        if not wanted:
            raise QualityError(f"invalid category {category!r}")
    now = float(quality_store.clock() if now is None else now)
    half, minimum = _report_params(cfg, half_life_seconds, min_samples)
    rows = []
    for model, cats in sorted(quality_store.snapshot().items()):
        if not isinstance(model, str) or not model \
                or not isinstance(cats, dict):
            continue
        for raw_category, events in sorted(cats.items()):
            cat = normalize_category(raw_category)
            if not cat or cat != raw_category or not isinstance(events, list):
                continue
            if wanted is not None and cat != wanted:
                continue
            info = quality_store.summary(
                model, cat, now=now, half_life_seconds=half,
                min_samples=minimum)
            valid = []
            sources = {}
            for event in events:
                if not isinstance(event, dict):
                    continue
                try:
                    ts, score = float(event["ts"]), float(event["score"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not (math.isfinite(ts) and math.isfinite(score)):
                    continue
                valid.append((ts, min(1.0, max(0.0, score))))
                source = event.get("source")
                if isinstance(source, str) and source:
                    sources[source] = sources.get(source, 0) + 1
            if not valid:
                continue
            last_at = info["last_at"]
            age = None if last_at is None else max(0.0, now - last_at)
            rows.append({
                "model": model, "category": cat,
                "quality": info["quality"],
                "raw_mean": round(
                    sum(s for _, s in valid) / len(valid), 6),
                "samples": info["samples"],
                "effective_samples": info["effective_samples"],
                "sufficient": info["sufficient"],
                "stale": age is None or age > half,
                "catastrophic": info["catastrophic"],
                "sources": dict(sorted(sources.items())),
                "first_at": min(ts for ts, _ in valid),
                "last_at": last_at,
                "last_at_iso": _iso_utc(last_at),
                "age_seconds": None if age is None else round(age, 3),
            })
    rows.sort(key=lambda r: (r["category"], -r["quality"], r["model"]))
    categories = []
    for cat in sorted({r["category"] for r in rows}):
        in_cat = [r for r in rows if r["category"] == cat]
        categories.append({
            "category": cat,
            "models": len({r["model"] for r in in_cat}),
            "samples": sum(r["samples"] for r in in_cat),
            "sufficient_models": sum(1 for r in in_cat if r["sufficient"]),
            "stale_models": sum(1 for r in in_cat if r["stale"]),
            "best_model": in_cat[0]["model"],
            "best_quality": in_cat[0]["quality"],
        })
    models = []
    for model in sorted({r["model"] for r in rows}):
        mine = sorted((r for r in rows if r["model"] == model),
                      key=lambda r: r["category"])
        models.append({
            "model": model,
            "samples": sum(r["samples"] for r in mine),
            "categories": mine,
        })
    return {
        "schema_version": 1,
        "generated_at": _iso_utc(now),
        "generated_at_ts": now,
        "category_filter": wanted,
        "half_life_seconds": half,
        "min_samples": minimum,
        "totals": {
            "models": len(models),
            "categories": len(categories),
            "buckets": len(rows),
            "samples": sum(r["samples"] for r in rows),
            "sufficient_buckets": sum(1 for r in rows if r["sufficient"]),
            "stale_buckets": sum(1 for r in rows if r["stale"]),
            "catastrophic": sum(r["catastrophic"] for r in rows),
        },
        "categories": categories,
        "models": models,
        "rows": rows,
    }


def _md_cell(value):
    return str(value).replace("\\", "\\\\").replace("|", "\\|") \
        .replace("`", "'").replace("\r", " ").replace("\n", " ")


def _age_text(age_seconds):
    if age_seconds is None:
        return "never"
    if age_seconds < 3600:
        return f"{age_seconds / 60:.0f}m ago"
    if age_seconds < 86400:
        return f"{age_seconds / 3600:.1f}h ago"
    return f"{age_seconds / 86400:.1f}d ago"


def render_quality_report_markdown(report):
    """Markdown rendering of ``build_quality_report`` output."""
    totals = report["totals"]
    lines = [
        "# megacook quality report",
        "",
        f"Generated {report['generated_at']} · "
        f"{totals['samples']} sample(s) · {totals['models']} model(s) · "
        f"{totals['categories']} categor"
        f"{'y' if totals['categories'] == 1 else 'ies'} · "
        f"half-life {report['half_life_seconds'] / 86400:g}d · "
        f"minimum effective samples {report['min_samples']}",
        "",
        "Quality is the decayed score ranking uses (0.5 = neutral prior); "
        "`stale` means the newest sample is older than one half-life, "
        "`thin` means too few effective samples to move ranking.",
        "",
    ]
    if not report["rows"]:
        lines.append("No quality samples recorded yet. "
                     "Run `megacook eval run` to measure free models.")
        return "\n".join(lines) + "\n"
    for cat in report["categories"]:
        lines += [f"## {cat['category']}", "",
                  "| Model | Quality | Raw mean | Samples | Effective | "
                  "Last sample | Notes |",
                  "|---|---:|---:|---:|---:|---|---|"]
        for row in report["rows"]:
            if row["category"] != cat["category"]:
                continue
            notes = []
            if row["stale"]:
                notes.append("stale")
            if not row["sufficient"]:
                notes.append("thin")
            if row["catastrophic"]:
                notes.append(f"catastrophic x{row['catastrophic']}")
            lines.append(
                f"| {_md_cell(row['model'])} | {row['quality']:.3f} | "
                f"{row['raw_mean']:.3f} | {row['samples']} | "
                f"{row['effective_samples']:.2f} | "
                f"{_age_text(row['age_seconds'])} | "
                f"{', '.join(notes) or '-'} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    """`python3 -m megacook.quality report [--json] [--category X]`.

    Read-only: reads the quality store (from config, or ``--store``) and
    prints the report. Makes no model calls and writes nothing.
    """
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.quality",
        description="megacook quality scores")
    sub = parser.add_subparsers(dest="command")
    rep = sub.add_parser(
        "report", help="export per-model/per-category quality scores")
    rep.add_argument("--json", action="store_true",
                     help="emit JSON instead of Markdown")
    rep.add_argument("--category",
                     help="only this task class (aliases accepted)")
    rep.add_argument("--store",
                     help="quality.json path (default: from config)")
    rep.add_argument("--config", help="config path (default: discovered)")
    args = parser.parse_args(argv)
    if args.command != "report":
        parser.print_usage(sys.stderr)
        return 2
    cfg = None
    try:
        if args.store:
            store = QualityStore(args.store)
            if args.config:
                from .config import load as load_config
                cfg = load_config(args.config)
        else:
            from .config import load as load_config
            cfg = load_config(args.config)
            store = QualityStore.for_config(cfg)
        report = build_quality_report(store, category=args.category, cfg=cfg)
    except (QualityError, ValueError, OSError) as exc:
        print(f"megacook: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_quality_report_markdown(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
