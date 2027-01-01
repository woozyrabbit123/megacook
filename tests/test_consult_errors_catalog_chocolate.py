"""Consult error catalog/explain: every error class, exit code, retry class, next action.

Retryability is derived from the real raise sites:
- UsageError: bad args/config/state (cli/guard/ledger/prompts/seats) -- deterministic
  until the operator changes something; retrying unchanged fails the same way.
- PolicyRefusal: privacy guard / size cap / binary / private path (guard.py) are
  deterministic, but the per-chatbot rate-limit refusal (seats.py, "refused by
  per-chatbot rate limits...") clears with time -- hooks._guard_refusal_is_permanent
  already encodes exactly this split.
- TransportError: CDP/seat/browser failures (ws.py, seats.py) clear once the local
  browser/seats are fixed, except the non-loopback CDP refusal (ws.loopback_only),
  which is permanent config and must never be worked around.
"""
import dataclasses
import inspect

import pytest

from megacook.consult import EXIT_REFUSED, EXIT_TRANSPORT, EXIT_USAGE
from megacook.consult import errors as errors_mod
from megacook.consult.errors import (
    ConsultError,
    PolicyRefusal,
    TransportError,
    UsageError,
    error_catalog,
    explain_error,
)

SECRET = "sk-live-SECRETVALUE1234567890"


def test_catalog_covers_every_error_class_defined_in_module():
    defined = {
        obj.__name__
        for obj in vars(errors_mod).values()
        if inspect.isclass(obj)
        and issubclass(obj, ConsultError)
        and obj.__module__ == errors_mod.__name__
    }
    catalog = error_catalog()
    assert {entry.name for entry in catalog} == defined == {
        "ConsultError", "UsageError", "PolicyRefusal", "TransportError"}
    assert len(catalog) == len(defined)  # no duplicates


def test_catalog_exit_codes_match_classes_and_constants():
    by_name = {e.name: e for e in error_catalog()}
    assert by_name["ConsultError"].exit_code == ConsultError.exit_code == EXIT_USAGE == 2
    assert by_name["UsageError"].exit_code == UsageError.exit_code == EXIT_USAGE == 2
    assert by_name["PolicyRefusal"].exit_code == PolicyRefusal.exit_code == EXIT_REFUSED == 3
    assert by_name["TransportError"].exit_code == TransportError.exit_code == EXIT_TRANSPORT == 4


def test_catalog_retry_classes_and_operator_guidance():
    by_name = {e.name: e for e in error_catalog()}
    assert by_name["ConsultError"].retry_class == "permanent"
    assert by_name["UsageError"].retry_class == "permanent"
    # Mixed classes must say so, not pretend to be one or the other.
    assert by_name["PolicyRefusal"].retry_class == "conditional"
    assert by_name["TransportError"].retry_class == "conditional"
    for entry in by_name.values():
        assert entry.summary.strip()
        assert entry.next_action.strip()
        assert entry.retryable is None or isinstance(entry.retryable, bool)
    # Policy refusals happen before anything is sent (errors.PolicyRefusal docstring).
    assert by_name["PolicyRefusal"].nothing_sent is True
    # Guidance must never suggest bypassing the guard / loopback wall.
    joined = " ".join(e.next_action.lower() for e in by_name.values())
    assert "loopback" in by_name["TransportError"].next_action.lower()
    assert "bypass" not in joined and "work around" not in joined


def test_catalog_is_immutable_and_stable():
    first, second = error_catalog(), error_catalog()
    assert first == second
    assert isinstance(first, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first[0].exit_code = 99
    as_dict = first[0].as_dict()
    assert as_dict["name"] == first[0].name
    assert set(as_dict) == {"name", "exit_code", "retry_class", "retryable",
                            "nothing_sent", "exact", "summary", "next_action"}


@pytest.mark.parametrize("cls,exit_code,retry_class", [
    (ConsultError, 2, "permanent"),
    (UsageError, 2, "permanent"),
    (PolicyRefusal, 3, "conditional"),
    (TransportError, 4, "conditional"),
])
def test_explain_class(cls, exit_code, retry_class):
    info = explain_error(cls)
    assert (info.name, info.exit_code, info.retry_class) == (cls.__name__, exit_code, retry_class)
    assert info.exact is True
    # A bare class cannot resolve a conditional class to a yes/no retry answer.
    assert info.retryable is (False if retry_class == "permanent" else None)


def test_explain_usage_instance_is_permanent():
    info = explain_error(UsageError("unknown surface 'nope'"))
    assert info.retryable is False and info.retry_class == "permanent"
    assert info.exit_code == 2 and info.nothing_sent is None


@pytest.mark.parametrize("message", [
    # guard.check_text
    "refused by the privacy guard, nothing was sent: api-key in pack. JUDGEMENT.md s3: ...",
    # guard.check_pack_size / read_context
    "refused: context pack is 99999 chars, over the 40000-char limit. Nothing was sent; trim",
    "refused: context files total 99999 chars, over the 40000-char limit. Nothing was sent.",
    "refused: context file is binary: /tmp/x.bin",
    "refused: context file is not UTF-8 text: /tmp/x",
    "refused: context path names a private credential store: /home/u/.env",
    "",  # no message: fail closed, never assume retryable
])
def test_explain_policy_privacy_and_size_refusals_are_permanent(message):
    info = explain_error(PolicyRefusal(message))
    assert info.retryable is False and info.retry_class == "permanent"
    assert info.exit_code == 3 and info.nothing_sent is True


@pytest.mark.parametrize("message", [
    # Both seats.run_consult rate-limit raise sites use this exact prefix.
    "refused by per-chatbot rate limits, nothing was sent: only 1 of 3 seats allowed "
    "(claude: hourly cap (retry in 120.0s))",
    "refused by per-chatbot rate limits, nothing was sent: only 0 of 2 seats allowed ()",
])
def test_explain_policy_rate_limit_refusal_is_retryable(message):
    info = explain_error(PolicyRefusal(message))
    assert info.retryable is True and info.retry_class == "retryable"
    assert info.exit_code == 3 and info.nothing_sent is True
    assert "wait" in info.next_action.lower()


def test_policy_message_merely_mentioning_rate_limit_is_not_retryable():
    # A privacy refusal whose detail/path happens to contain the words must not be
    # reclassified as retryable (fail closed; only the real seats.py prefix counts).
    info = explain_error(PolicyRefusal(
        "refused by the privacy guard, nothing was sent: rate limit notes contain a key"))
    assert info.retryable is False


@pytest.mark.parametrize("message", [
    "cannot reach browser CDP at http://127.0.0.1:9222: Connection refused",
    "CDP at http://127.0.0.1:9222 did not report a browser",
    "claude: target has no webSocketDebuggerUrl",
    "claude: challenge-wall",
    "another jarvis-consult run is in progress (run lock held)",
    "fewer than 2 seats ready to send, nothing was sent: 1 of 3 seats opened a tab (...)",
    "no seat delivered the prompt (claude=error); no ledger row written. Run files: /tmp/r",
    "browser refused to open a tab (CDP /json/new)",
    "unexpected CDP /json/version reply from http://127.0.0.1:9222",
])
def test_explain_transport_instance_is_retryable_after_fix(message):
    info = explain_error(TransportError(message))
    assert info.retryable is True and info.retry_class == "retryable"
    assert info.exit_code == 4


def test_explain_transport_loopback_refusal_is_permanent():
    # ws.loopback_only: permanent config; retrying unchanged can never succeed and
    # the next action must point back at loopback, never around it.
    info = explain_error(TransportError(
        "refused: CDP endpoint must be loopback, got 'http://192.168.1.5:9222'"))
    assert info.retryable is False and info.retry_class == "permanent"
    assert info.exit_code == 4
    assert "loopback" in info.next_action.lower()


def test_classification_prefixes_still_match_raise_sites():
    # Drift pin: if seats.py / ws.py reword these refusals, classification must
    # be updated in the same change or this fails.
    from pathlib import Path

    pkg = Path(errors_mod.__file__).parent
    assert "refused by per-chatbot rate limits" in (pkg / "seats.py").read_text()
    assert "refused: CDP endpoint must be loopback" in (pkg / "ws.py").read_text()


def test_explain_never_echoes_message_or_secret():
    for cls in (ConsultError, UsageError, PolicyRefusal, TransportError):
        info = explain_error(cls(f"boom {SECRET} /home/u/.env"))
        blob = repr(info) + repr(info.as_dict())
        assert SECRET not in blob and ".env" not in blob and "boom" not in blob


def test_explain_unknown_subclass_uses_nearest_known_ancestor():
    class WeirdPolicy(PolicyRefusal):
        pass

    info = explain_error(WeirdPolicy(
        "refused by per-chatbot rate limits, nothing was sent: only 1 of 2 seats allowed"))
    assert info.name == "PolicyRefusal" and info.exact is False
    assert info.retryable is True and info.exit_code == 3 and info.nothing_sent is True

    class WeirdUsage(UsageError):
        pass

    info = explain_error(WeirdUsage)
    assert info.name == "UsageError" and info.exact is False and info.retryable is False


def test_explain_multiple_inheritance_follows_mro():
    class Both(TransportError, UsageError):
        pass

    info = explain_error(Both("cannot reach browser CDP"))
    assert info.name == "TransportError" and info.exact is False


def test_explain_reports_instance_exit_code_override():
    # ConsultError.__init__ allows a per-instance exit_code; the CLI returns it,
    # so explain must report the instance's code, not the class default.
    info = explain_error(ConsultError("odd", exit_code=7))
    assert info.exit_code == 7 and info.retryable is False
    info = explain_error(PolicyRefusal("refused: context file is binary: x", exit_code=3))
    assert info.exit_code == 3


def test_explain_hostile_exit_code_and_str_are_not_echoed_or_raised():
    exc = UsageError("bad")
    exc.exit_code = SECRET  # type: ignore[assignment]
    info = explain_error(exc)
    assert info.exit_code == EXIT_USAGE and SECRET not in repr(info.as_dict())

    class ExplodingStr(TransportError):
        def __str__(self):  # pragma: no cover - must never be called
            raise AssertionError("explain_error called __str__")

    info = explain_error(ExplodingStr("cannot reach browser CDP"))
    assert info.retryable is True

    class ExplodingExitCode(UsageError):
        @property
        def exit_code(self):  # pragma: no cover - must be contained
            raise RuntimeError(SECRET)

    info = explain_error(ExplodingExitCode("bad"))
    assert info.exit_code == EXIT_USAGE and SECRET not in repr(info.as_dict())


@pytest.mark.parametrize("bad", [None, "UsageError", 2, ValueError("x"), object()])
def test_explain_rejects_non_consult_errors(bad):
    with pytest.raises(TypeError):
        explain_error(bad)
