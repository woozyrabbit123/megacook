"""Errors for the jarvis consult tool, carrying the CLI exit code they map to.

Also home to the operator-facing error catalog: :func:`error_catalog` lists every
error class with its exit code, retry class and next action, and
:func:`explain_error` resolves one class or instance to that guidance.  Both are
pure (no I/O) and never echo the exception message, which can name private paths
or flagged content.

Retryability is derived from the real raise sites, and two classes are honestly
``conditional`` at class level because their sites split:

- ``PolicyRefusal``: privacy-guard, size-cap, binary/non-UTF-8 and private-path
  refusals (``guard.py``) are deterministic -- permanent until the content
  changes.  The per-chatbot rate-limit refusal (``seats.py``) clears with time
  -- retryable after the wait.  ``hooks._guard_refusal_is_permanent`` encodes
  the same split; here only the exact rate-limit message prefix the seats code
  raises counts, so a privacy refusal that merely mentions "rate limit" stays
  permanent (fail closed).
- ``TransportError``: CDP/seat/browser failures (``ws.py``, ``seats.py``) are
  retryable once the local browser and seats are fixed, except the
  non-loopback CDP refusal (``ws.loopback_only``), which is permanent config.
"""
from __future__ import annotations

import dataclasses
import inspect
from dataclasses import dataclass

from . import EXIT_REFUSED, EXIT_TRANSPORT, EXIT_USAGE

__all__ = [
    "ConsultError", "UsageError", "PolicyRefusal", "TransportError",
    "ConsultErrorInfo", "error_catalog", "explain_error",
]


class ConsultError(Exception):
    """Base error.  ``exit_code`` is what the CLI returns after printing the message."""

    exit_code = EXIT_USAGE

    def __init__(self, message: str, exit_code: int | None = None):
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class UsageError(ConsultError):
    exit_code = EXIT_USAGE


class PolicyRefusal(ConsultError):
    """Hard limit hit before anything was sent: privacy guard, size cap or rate limit."""

    exit_code = EXIT_REFUSED


class TransportError(ConsultError):
    """No CDP endpoint, no usable seat, or the browser could not be driven."""

    exit_code = EXIT_TRANSPORT


@dataclass(frozen=True)
class ConsultErrorInfo:
    """Catalog entry / explanation for one consult error class or instance.

    ``retry_class`` is ``"permanent"`` (retrying unchanged fails the same way;
    change something first), ``"retryable"`` (clears with time or a fixed
    browser/seats), or ``"conditional"`` (class-level only: the class has both
    kinds of raise site, so pass an instance to :func:`explain_error` for a
    yes/no answer).  ``retryable`` is the boolean form, ``None`` when
    conditional.  ``nothing_sent`` is ``True`` only where the class guarantees
    it (policy refusals), else ``None`` for unknown.  ``exact`` is ``False``
    when an unknown subclass was resolved to its nearest known ancestor.
    """

    name: str
    exit_code: int
    retry_class: str
    retryable: bool | None
    nothing_sent: bool | None
    exact: bool
    summary: str
    next_action: str

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


# Exact message prefixes of the two conditional raise sites (seats.run_consult
# rate limits; ws.loopback_only).  Prefixes, not substrings: flagged content or
# a path containing the same words must not reclassify a permanent refusal.
_RATE_LIMIT_PREFIX = "refused by per-chatbot rate limits"
_LOOPBACK_PREFIX = "refused: CDP endpoint must be loopback"

_CATALOG: tuple[ConsultErrorInfo, ...] = (
    ConsultErrorInfo(
        name="ConsultError", exit_code=ConsultError.exit_code,
        retry_class="permanent", retryable=False, nothing_sent=None, exact=True,
        summary="Base consult error; not raised directly by the consult code.",
        next_action="Fix the cause named in the message, then rerun; "
                    "do not retry unchanged."),
    ConsultErrorInfo(
        name="UsageError", exit_code=UsageError.exit_code,
        retry_class="permanent", retryable=False, nothing_sent=None, exact=True,
        summary="Bad arguments, configuration or on-disk state (unknown "
                "surface/role/hook, unreadable or corrupt files, invalid ledger "
                "or limits data).",
        next_action="Fix the argument, file or state named in the message, then "
                    "rerun; retrying unchanged fails the same way."),
    ConsultErrorInfo(
        name="PolicyRefusal", exit_code=PolicyRefusal.exit_code,
        retry_class="conditional", retryable=None, nothing_sent=True, exact=True,
        summary="A hard limit refused the consult before anything was sent: "
                "privacy guard, context-pack size cap, binary/non-UTF-8 or "
                "private-path context (permanent), or per-chatbot rate limits "
                "(retryable after the wait).",
        next_action="For privacy/size refusals remove the flagged content or "
                    "trim the pack; for rate limits wait for the stated retry "
                    "time or pick other seats. Nothing was sent either way."),
    ConsultErrorInfo(
        name="TransportError", exit_code=TransportError.exit_code,
        retry_class="conditional", retryable=None, nothing_sent=None, exact=True,
        summary="The browser could not be driven: no CDP endpoint, no usable "
                "seat, a challenge wall, or another run holding the lock "
                "(retryable once fixed), or a non-loopback CDP endpoint "
                "(permanent config).",
        next_action="Start or fix the local browser, open and log in the seats, "
                    "clear any challenge yourself, and keep the CDP endpoint on "
                    "loopback; then retry."),
)

_BY_CLASS: dict[type[ConsultError], ConsultErrorInfo] = {
    ConsultError: _CATALOG[0],
    UsageError: _CATALOG[1],
    PolicyRefusal: _CATALOG[2],
    TransportError: _CATALOG[3],
}

# Instance-level resolutions for the conditional classes:
# (retry_class, retryable, summary, next_action).
_POLICY_RATE_LIMIT = (
    "retryable", True,
    "Per-chatbot rate limits refused the consult before anything was sent.",
    "Wait for the retry time stated in the message, or pick other seats, then "
    "rerun. Nothing was sent.")
_POLICY_PERMANENT = (
    "permanent", False,
    "A hard limit refused the consult before anything was sent: privacy guard, "
    "context-pack size cap, or binary/non-UTF-8/private-path context.",
    "Remove the flagged content, trim the context pack, or use a plain text "
    "file, then rerun. Nothing was sent; retrying unchanged is refused again.")
_TRANSPORT_LOOPBACK = (
    "permanent", False,
    "The CDP endpoint is not loopback, which is refused by design.",
    "Point the CDP endpoint at a loopback address (127.0.0.1 or localhost) "
    "and rerun; a non-loopback endpoint is never accepted.")
_TRANSPORT_RETRYABLE = (
    "retryable", True,
    "The browser could not be driven: no CDP endpoint, no usable seat, a "
    "challenge wall, or another run holding the lock.",
    "Start or fix the local browser on its loopback CDP endpoint, open and log "
    "in the seats, clear any challenge yourself, or wait for the other run to "
    "finish; then retry.")


def error_catalog() -> tuple[ConsultErrorInfo, ...]:
    """Every consult error class with exit code, retry class and next action.

    Conditional entries carry ``retryable=None``: pass an instance to
    :func:`explain_error` to resolve them.  The tuple and its entries are
    immutable, so callers cannot corrupt the shared catalog.
    """
    return _CATALOG


def _safe_exit_code(source: object, fallback: int) -> int:
    """The instance/class exit code the CLI would use, if it is a plain int.

    Anything else (a stray string, a raising property on a hostile subclass)
    falls back to the catalog code rather than being echoed or propagated.
    """
    try:
        raw = source.exit_code  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - a hostile subclass must not break explain
        return fallback
    return raw if type(raw) is int else fallback


def explain_error(error: ConsultError | type[ConsultError]) -> ConsultErrorInfo:
    """Explain one consult error class or instance, without echoing its message.

    Instances resolve conditional classes to permanent/retryable from the
    raise-site message prefix (fail closed: unrecognised policy refusals are
    permanent) and report the instance's own ``exit_code`` when it is a plain
    int, matching what the CLI returns.  Unknown subclasses resolve to their
    nearest known ancestor with ``exact=False``.  Raises ``TypeError`` for
    anything that is not a consult error class or instance.
    """
    if inspect.isclass(error):
        if not issubclass(error, ConsultError):
            raise TypeError("explain_error needs a ConsultError class or instance")
        cls, instance = error, None
    elif isinstance(error, ConsultError):
        cls, instance = type(error), error
    else:
        raise TypeError("explain_error needs a ConsultError class or instance")

    known = next(klass for klass in cls.__mro__ if klass in _BY_CLASS)
    info = dataclasses.replace(
        _BY_CLASS[known], exact=cls is known,
        exit_code=_safe_exit_code(instance if instance is not None else cls,
                                  _BY_CLASS[known].exit_code))
    if instance is None or known not in (PolicyRefusal, TransportError):
        return info

    # Read the message from args, never str(instance): a subclass __str__ may
    # raise or embellish, and the message itself is never copied into the result.
    message = instance.args[0] if instance.args and isinstance(instance.args[0], str) else ""
    if known is PolicyRefusal:
        variant = _POLICY_RATE_LIMIT if message.startswith(_RATE_LIMIT_PREFIX) \
            else _POLICY_PERMANENT
    else:
        variant = _TRANSPORT_LOOPBACK if message.startswith(_LOOPBACK_PREFIX) \
            else _TRANSPORT_RETRYABLE
    retry_class, retryable, summary, next_action = variant
    return dataclasses.replace(info, retry_class=retry_class, retryable=retryable,
                               summary=summary, next_action=next_action)
