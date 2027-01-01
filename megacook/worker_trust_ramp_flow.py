"""Graduated trust ramp for a newly joined worker peer.

Why: ``remote_queue`` will lease a job to any worker that can claim it, and
``heartbeat`` only says whether a peer is alive, not whether it should be
handed real (let alone private) work.  A new rig, a rebuilt box or a peer
whose identity was never seen before therefore had no probationary period:
its first claim could be the most sensitive job in the queue.

This module is the missing ramp.  It is pure and offline: no I/O, no
network, no clock, no spending.  Callers own persistence (``to_dict`` /
``from_dict``), execution (the probe plan is a plan, not a runner) and every
existing gate -- kill switch, spend wall, sendguard, leases and the yes-gate
are untouched and still apply on top of an admission decision here.  An
``allowed`` answer means "trust does not object", never "run it".

The ramp
--------
Five levels, job classes and concurrency caps graduating together::

    level  name     job classes                              cap
    0      unknown  probe                                      1
    1      probed   + public_low                               1
    2      public   + public                                   2
    3      proven   + standard                                 4
    4      top      + private                                  8

An unknown peer (no state at all, ``None``) starts at level 0: synthetic
probe work only.  Private jobs are admitted only at the top level.

Earning a rung takes all of, at the current level:

* a fresh benchmark/eval gate -- the latest recorded eval score (e.g. the
  pass fraction from ``evalset.grade_results`` or ``quality`` cases) at or
  above the rung threshold over at least the rung's sample count.  A
  benchmark recorded at a lower level is stale and never counts upward;
  the latest result wins, so a peer cannot cherry-pick an old high score.
* enough *qualifying* successes: successes in the highest job class the
  current level allows.  Farming easy probe jobs at level 1 earns nothing.
* graded quality: those successes must carry quality scores whose mean
  clears the rung threshold.  Ungraded or low-quality success is not trust.
* a bounded failure rate at the level, and no live failure streak.

Promotion is one rung at a time and resets the per-level counters, so even
a perfect peer must do real work at every rung; there is no skipping.

Losing trust is faster than gaining it: two consecutive failures demote one
rung, a catastrophic failure demotes two and voids the benchmark, a graded
quality collapse demotes one, and a sufficiently sampled re-benchmark below
the score that earned the current level demotes one -- so a top peer that
stops passing its eval immediately loses private work.  Demotion resets the
per-level counters: the rung must be re-earned, old successes do not
instantly restore it.

State integrity: ``PeerTrust`` is frozen and validates itself on
construction (ranges, finite quality, per-level counters bounded by totals,
and a level backed by at least the cumulative qualifying successes needed
to reach it).  ``from_dict`` is strict -- exact keys, exact types (bools are
not ints), no unknown fields -- so a tampered persisted record such as
``{"level": 4, "private_allowed": true}`` is rejected rather than honoured.
Persisted state must still come from a store the operator trusts; this
module makes casual inflation fail closed, it is not a signature scheme.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace

__all__ = [
    "JOB_CLASSES",
    "LEVELS",
    "TOP_LEVEL",
    "Admission",
    "BenchmarkGate",
    "LevelSpec",
    "PeerTrust",
    "ProbePlan",
    "ProbeStep",
    "TrustRampError",
    "admission",
    "allows",
    "benchmark_gate",
    "benchmark_score",
    "capability_probe_plan",
    "concurrency_cap",
    "explain",
    "from_dict",
    "new_peer",
    "record_benchmark",
    "record_outcome",
    "to_dict",
]

# Sensitivity order.  "private" is deliberately last and top-level only.
JOB_CLASSES = ("probe", "public_low", "public", "standard", "private")

_PEER_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_MAX_EVAL_SAMPLES = 100_000
_MAX_COUNT = 10_000_000  # absurd persisted counters are corruption, not trust
# Demotion triggers.
_CONSECUTIVE_FAILURES_TO_DEMOTE = 2
_CATASTROPHIC_DEMOTION = 2
_QUALITY_COLLAPSE_MIN_SAMPLES = 3
_QUALITY_COLLAPSE_MEAN = 0.4
_MAX_FAILURE_RATE = 0.2


class TrustRampError(ValueError):
    """A peer id, outcome, benchmark or persisted state is invalid."""


@dataclass(frozen=True)
class LevelSpec:
    level: int
    name: str
    job_classes: tuple[str, ...]
    concurrency_cap: int
    # Requirements to leave this level upward (None at the top).
    min_successes: int | None
    min_quality_mean: float | None
    min_eval_score: float | None
    min_eval_samples: int | None

    @property
    def qualifying_class(self) -> str:
        """Highest class at this level; successes here earn promotion."""
        return self.job_classes[-1]


LEVELS = (
    LevelSpec(0, "unknown", JOB_CLASSES[:1], 1, 3, 0.80, 0.80, 8),
    LevelSpec(1, "probed", JOB_CLASSES[:2], 1, 5, 0.85, 0.85, 12),
    LevelSpec(2, "public", JOB_CLASSES[:3], 2, 10, 0.88, 0.90, 16),
    LevelSpec(3, "proven", JOB_CLASSES[:4], 4, 20, 0.92, 0.95, 24),
    LevelSpec(4, "top", JOB_CLASSES[:5], 8, None, None, None, None),
)
TOP_LEVEL = LEVELS[-1].level

# Cumulative qualifying successes a peer must have banked to legitimately
# hold each level.  Used to reject inflated persisted/forged state.
_CUMULATIVE_SUCCESSES = []
_running = 0
for _spec in LEVELS:
    _CUMULATIVE_SUCCESSES.append(_running)
    _running += _spec.min_successes or 0
_CUMULATIVE_SUCCESSES = tuple(_CUMULATIVE_SUCCESSES)


def _check_peer_id(peer_id) -> str:
    if not isinstance(peer_id, str) or not _PEER_ID_RE.fullmatch(peer_id) \
            or ".." in peer_id:
        raise TrustRampError(
            "peer_id must be 1-64 chars of letters, digits, '.', '_' or '-' "
            "with no '..'")
    return peer_id


def _check_count(value, field):
    if type(value) is not int or not 0 <= value <= _MAX_COUNT:
        raise TrustRampError("%s must be an int in [0, %d]" % (field, _MAX_COUNT))
    return value


def _check_unit(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrustRampError("%s must be a number in [0, 1]" % field)
    try:
        number = float(value)
    except OverflowError:
        raise TrustRampError("%s must be a number in [0, 1]" % field) from None
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise TrustRampError("%s must be a number in [0, 1]" % field)
    return number


@dataclass(frozen=True)
class PeerTrust:
    """Immutable trust state for one peer.  Build via ``new_peer`` and the
    ``record_*`` functions; direct construction is validated but a caller
    that can fabricate every field consistently is already trusted code."""

    peer_id: str
    level: int = 0
    successes_at_level: int = 0   # qualifying successes at the current level
    failures_at_level: int = 0    # failures in any allowed class at level
    consecutive_failures: int = 0
    quality_samples: int = 0      # graded qualifying outcomes at level
    quality_total: float = 0.0
    eval_score: float | None = None
    eval_samples: int = 0
    eval_level: int = -1          # level at which eval_score was recorded
    total_successes: int = 0
    total_failures: int = 0

    def __post_init__(self):
        _check_peer_id(self.peer_id)
        if type(self.level) is not int or not 0 <= self.level <= TOP_LEVEL:
            raise TrustRampError("level must be an int in [0, %d]" % TOP_LEVEL)
        for field in ("successes_at_level", "failures_at_level",
                      "consecutive_failures", "quality_samples",
                      "eval_samples", "total_successes", "total_failures"):
            _check_count(getattr(self, field), field)
        if isinstance(self.quality_total, bool) \
                or not isinstance(self.quality_total, (int, float)) \
                or not math.isfinite(float(self.quality_total)) \
                or not 0.0 <= float(self.quality_total) <= self.quality_samples:
            raise TrustRampError("quality_total must be finite and within "
                                 "[0, quality_samples]")
        object.__setattr__(self, "quality_total", float(self.quality_total))
        if self.successes_at_level > self.total_successes:
            raise TrustRampError("successes_at_level exceeds total_successes")
        if self.failures_at_level > self.total_failures:
            raise TrustRampError("failures_at_level exceeds total_failures")
        if self.consecutive_failures > self.total_failures:
            raise TrustRampError("consecutive_failures exceeds total_failures")
        if self.quality_samples > self.successes_at_level + self.failures_at_level:
            raise TrustRampError("quality_samples exceeds graded outcomes")
        if self.total_successes < _CUMULATIVE_SUCCESSES[self.level]:
            raise TrustRampError(
                "level %d is not backed by enough qualifying successes"
                % self.level)
        if self.eval_score is None:
            if self.eval_samples != 0 or self.eval_level != -1:
                raise TrustRampError("absent eval must have no samples/level")
        else:
            object.__setattr__(self, "eval_score",
                               _check_unit(self.eval_score, "eval_score"))
            if self.eval_samples < 1 or self.eval_samples > _MAX_EVAL_SAMPLES:
                raise TrustRampError("eval_samples out of range")
            if type(self.eval_level) is not int \
                    or not 0 <= self.eval_level <= TOP_LEVEL:
                raise TrustRampError("eval_level out of range")

    @property
    def spec(self) -> LevelSpec:
        return LEVELS[self.level]

    @property
    def quality_mean(self) -> float | None:
        if not self.quality_samples:
            return None
        return self.quality_total / self.quality_samples


def new_peer(peer_id) -> PeerTrust:
    """Trust state for a peer never seen before: level 0, probe only."""
    return PeerTrust(peer_id=_check_peer_id(peer_id))


def _state_or_unknown(state) -> PeerTrust:
    if state is None:
        return PeerTrust(peer_id="unknown")
    if not isinstance(state, PeerTrust):
        raise TrustRampError("state must be a PeerTrust or None")
    return state


# --- admission --------------------------------------------------------------

@dataclass(frozen=True)
class Admission:
    allowed: bool
    reason: str
    level: int
    concurrency_cap: int
    remaining: int


def concurrency_cap(state) -> int:
    return _state_or_unknown(state).spec.concurrency_cap


def admission(state, job_class, *, in_flight=0, health=None) -> Admission:
    """May this peer take one more job of ``job_class`` right now?

    Fail-closed on anything malformed.  ``health`` is the caller's
    ``heartbeat.classify_peer`` verdict when it has one: anything other than
    ``"healthy"`` blocks real work, ``"degraded"`` still allows probes, and
    ``"down"``/``"unknown"``/garbage blocks everything.  ``None`` means the
    caller supplied no heartbeat verdict and trust alone decides.
    """
    try:
        peer = _state_or_unknown(state)
    except TrustRampError:
        return Admission(False, "invalid_state", 0, 0, 0)
    cap = peer.spec.concurrency_cap
    if type(in_flight) is not int or in_flight < 0:
        return Admission(False, "invalid_in_flight", peer.level, cap, 0)
    remaining = max(0, cap - in_flight)
    if job_class not in JOB_CLASSES:
        return Admission(False, "unknown_job_class", peer.level, cap, remaining)
    if health is not None:
        if health == "degraded":
            if job_class != "probe":
                return Admission(False, "peer_degraded", peer.level, cap, remaining)
        elif health != "healthy":
            return Admission(False, "peer_not_healthy", peer.level, cap, remaining)
    if job_class not in peer.spec.job_classes:
        return Admission(False, "job_class_above_trust_level",
                         peer.level, cap, remaining)
    if in_flight >= cap:
        return Admission(False, "at_concurrency_cap", peer.level, cap, 0)
    return Admission(True, "ok", peer.level, cap, remaining)


def allows(state, job_class, *, in_flight=0, health=None) -> bool:
    return admission(state, job_class, in_flight=in_flight,
                     health=health).allowed


# --- capability probe plan ----------------------------------------------------

@dataclass(frozen=True)
class ProbeStep:
    name: str
    job_class: str
    purpose: str
    min_samples: int = 1
    min_score: float | None = None
    synthetic_only: bool = True
    contains_private_data: bool = False


@dataclass(frozen=True)
class ProbePlan:
    peer_id: str
    level: int
    allowed_job_classes: tuple[str, ...]
    max_concurrency: int
    steps: tuple[ProbeStep, ...]


def capability_probe_plan(state) -> ProbePlan:
    """What to run against a peer before trusting it further.

    Every step is synthetic probe-class work: the plan never contains
    private data and never uses a private job as a test, at any level.
    At the top level the plan is the periodic revalidation that keeps
    private access earned rather than permanent.
    """
    peer = _state_or_unknown(state)
    spec = peer.spec
    steps = [
        ProbeStep("identity_and_heartbeat", "probe",
                  "prove the peer id and a fresh signed heartbeat"),
        ProbeStep("capability_inventory", "probe",
                  "declare models, tools, OS and concurrency it can offer"),
    ]
    if peer.level < TOP_LEVEL:
        steps.append(ProbeStep(
            "benchmark_eval", "probe",
            "deterministic eval set (evalset/quality oracles), graded "
            "locally; latest score wins",
            min_samples=spec.min_eval_samples, min_score=spec.min_eval_score))
        steps.append(ProbeStep(
            "canary_jobs", "probe",
            "synthetic canaries in the qualifying class %r before real "
            "ones count toward promotion" % spec.qualifying_class,
            min_samples=spec.min_successes,
            min_score=spec.min_quality_mean))
    else:
        retention = LEVELS[TOP_LEVEL - 1]
        steps.append(ProbeStep(
            "benchmark_eval", "probe",
            "periodic revalidation; falling below the top-level eval "
            "threshold demotes and revokes private work",
            min_samples=retention.min_eval_samples,
            min_score=retention.min_eval_score))
    return ProbePlan(peer.peer_id, peer.level, spec.job_classes,
                     spec.concurrency_cap, tuple(steps))


# --- benchmark / eval gate ----------------------------------------------------

@dataclass(frozen=True)
class BenchmarkGate:
    passed: bool
    reasons: tuple[str, ...]
    required_score: float | None
    required_samples: int | None


def benchmark_score(passed, total) -> float:
    """Eval pass fraction from deterministic grader counts."""
    if type(passed) is not int or type(total) is not int \
            or total < 1 or not 0 <= passed <= total:
        raise TrustRampError("passed/total must be ints with "
                             "0 <= passed <= total and total >= 1")
    return passed / total


def benchmark_gate(state) -> BenchmarkGate:
    """Does the latest benchmark satisfy the next rung's eval gate?"""
    peer = _state_or_unknown(state)
    spec = peer.spec
    if peer.level >= TOP_LEVEL:
        return BenchmarkGate(True, (), None, None)
    reasons = []
    if peer.eval_score is None:
        reasons.append("no benchmark recorded")
    elif peer.eval_level != peer.level:
        reasons.append("benchmark is stale (recorded at level %d)"
                       % peer.eval_level)
    else:
        if peer.eval_samples < spec.min_eval_samples:
            reasons.append("benchmark has %d samples, needs %d"
                           % (peer.eval_samples, spec.min_eval_samples))
        if peer.eval_score < spec.min_eval_score:
            reasons.append("benchmark score %.3f below %.3f"
                           % (peer.eval_score, spec.min_eval_score))
    return BenchmarkGate(not reasons, tuple(reasons),
                         spec.min_eval_score, spec.min_eval_samples)


def record_benchmark(state, score, samples) -> PeerTrust:
    """Record the latest eval result for a peer (latest wins).

    A sufficiently sampled result below the score that earned the current
    level demotes one rung; a thin result is inconclusive for retention
    (it neither demotes nor passes the promotion gate).  Recording a
    passing benchmark can complete a promotion whose work is already done.
    """
    peer = _state_or_unknown(state)
    if state is None:
        raise TrustRampError("benchmark needs a known peer_id, not None")
    score = _check_unit(score, "score")
    if type(samples) is not int or not 1 <= samples <= _MAX_EVAL_SAMPLES:
        raise TrustRampError("samples must be an int in [1, %d]"
                             % _MAX_EVAL_SAMPLES)
    if peer.level > 0:
        earned = LEVELS[peer.level - 1]
        if samples >= earned.min_eval_samples and score < earned.min_eval_score:
            demoted = _demote(peer, 1)
            return replace(demoted, eval_score=score, eval_samples=samples,
                           eval_level=demoted.level)
    updated = replace(peer, eval_score=score, eval_samples=samples,
                      eval_level=peer.level)
    return _maybe_promote(updated)


# --- outcomes: promotion and demotion -----------------------------------------

def _reset_level_counters(peer: PeerTrust, level: int) -> PeerTrust:
    return replace(peer, level=level, successes_at_level=0,
                   failures_at_level=0, consecutive_failures=0,
                   quality_samples=0, quality_total=0.0)


def _demote(peer: PeerTrust, rungs: int) -> PeerTrust:
    return _reset_level_counters(peer, max(0, peer.level - rungs))


def _maybe_promote(peer: PeerTrust) -> PeerTrust:
    spec = peer.spec
    if peer.level >= TOP_LEVEL:
        return peer
    if peer.successes_at_level < spec.min_successes:
        return peer
    if peer.consecutive_failures:
        return peer
    attempts = peer.successes_at_level + peer.failures_at_level
    if attempts and peer.failures_at_level / attempts > _MAX_FAILURE_RATE:
        return peer
    mean = peer.quality_mean
    if peer.quality_samples < spec.min_successes or mean is None \
            or mean < spec.min_quality_mean:
        return peer
    if not benchmark_gate(peer).passed:
        return peer
    # One rung only; the benchmark that earned it is now stale by level.
    return _reset_level_counters(peer, peer.level + 1)


def record_outcome(state, job_class, *, success, quality=None,
                   catastrophic=False) -> PeerTrust:
    """Fold one finished job into a peer's trust state.

    The job class must be one the peer's level allows -- trust cannot be
    earned (or laundered) through work the peer should never have been
    given, so an out-of-level outcome is an error, not a data point.
    ``quality`` is the caller's graded score in [0, 1] for the result;
    ungraded successes count as work done but never promote.
    """
    if state is None:
        raise TrustRampError("outcome needs a known peer_id, not None")
    peer = _state_or_unknown(state)
    if job_class not in JOB_CLASSES:
        raise TrustRampError("unknown job_class %r" % (job_class,))
    if job_class not in peer.spec.job_classes:
        raise TrustRampError(
            "job_class %r is above trust level %d; outcome not recorded"
            % (job_class, peer.level))
    if type(success) is not bool or type(catastrophic) is not bool:
        raise TrustRampError("success and catastrophic must be bool")
    if catastrophic and success:
        raise TrustRampError("a catastrophic outcome cannot be a success")
    graded = None if quality is None else _check_unit(quality, "quality")
    qualifying = job_class == peer.spec.qualifying_class

    if catastrophic and not success:
        demoted = _demote(peer, _CATASTROPHIC_DEMOTION)
        return replace(demoted, total_failures=peer.total_failures + 1,
                       eval_score=None, eval_samples=0, eval_level=-1)

    if success:
        updated = replace(
            peer,
            total_successes=peer.total_successes + 1,
            consecutive_failures=0,
            successes_at_level=peer.successes_at_level + (1 if qualifying else 0),
            quality_samples=peer.quality_samples + (1 if qualifying and graded is not None else 0),
            quality_total=peer.quality_total + (graded if qualifying and graded is not None else 0.0),
        )
        mean = updated.quality_mean
        if updated.quality_samples >= _QUALITY_COLLAPSE_MIN_SAMPLES \
                and mean is not None and mean < _QUALITY_COLLAPSE_MEAN \
                and updated.level > 0:
            return _demote(updated, 1)
        return _maybe_promote(updated)

    updated = replace(
        peer,
        total_failures=peer.total_failures + 1,
        failures_at_level=peer.failures_at_level + 1,
        consecutive_failures=peer.consecutive_failures + 1,
        quality_samples=peer.quality_samples + (1 if qualifying and graded is not None else 0),
        quality_total=peer.quality_total + (graded if qualifying and graded is not None else 0.0),
    )
    if updated.consecutive_failures >= _CONSECUTIVE_FAILURES_TO_DEMOTE:
        return _demote(updated, 1)
    mean = updated.quality_mean
    if updated.quality_samples >= _QUALITY_COLLAPSE_MIN_SAMPLES \
            and mean is not None and mean < _QUALITY_COLLAPSE_MEAN \
            and updated.level > 0:
        return _demote(updated, 1)
    return updated


# --- explain / persistence ------------------------------------------------------

def explain(state) -> dict:
    """JSON-serialisable summary: where the peer stands and what is next."""
    peer = _state_or_unknown(state)
    spec = peer.spec
    nxt = None
    if peer.level < TOP_LEVEL:
        gate = benchmark_gate(peer)
        nxt = {
            "level": peer.level + 1,
            "name": LEVELS[peer.level + 1].name,
            "qualifying_job_class": spec.qualifying_class,
            "successes_remaining": max(
                0, spec.min_successes - peer.successes_at_level),
            "min_quality_mean": spec.min_quality_mean,
            "benchmark_passed": gate.passed,
            "benchmark_reasons": list(gate.reasons),
            "min_eval_score": spec.min_eval_score,
            "min_eval_samples": spec.min_eval_samples,
        }
    return {
        "peer_id": peer.peer_id,
        "level": peer.level,
        "name": spec.name,
        "allowed_job_classes": list(spec.job_classes),
        "concurrency_cap": spec.concurrency_cap,
        "private_allowed": "private" in spec.job_classes,
        "successes_at_level": peer.successes_at_level,
        "failures_at_level": peer.failures_at_level,
        "consecutive_failures": peer.consecutive_failures,
        "quality_mean": peer.quality_mean,
        "eval_score": peer.eval_score,
        "eval_samples": peer.eval_samples,
        "total_successes": peer.total_successes,
        "total_failures": peer.total_failures,
        "next_level": nxt,
    }


_FIELDS = ("peer_id", "level", "successes_at_level", "failures_at_level",
           "consecutive_failures", "quality_samples", "quality_total",
           "eval_score", "eval_samples", "eval_level",
           "total_successes", "total_failures")


def to_dict(state) -> dict:
    peer = _state_or_unknown(state)
    if state is None:
        raise TrustRampError("cannot persist an unknown (None) peer")
    return {field: getattr(peer, field) for field in _FIELDS}


def from_dict(data) -> PeerTrust:
    """Restore persisted state, rejecting anything malformed or inflated."""
    if not isinstance(data, dict):
        raise TrustRampError("persisted trust state must be an object")
    if set(data) != set(_FIELDS):
        raise TrustRampError(
            "persisted trust state must have exactly the fields %s"
            % (", ".join(_FIELDS),))
    # PeerTrust.__post_init__ enforces types, ranges and level backing;
    # note bool is rejected for int fields there via type() checks, and
    # strings never coerce.
    return PeerTrust(**{field: data[field] for field in _FIELDS})
