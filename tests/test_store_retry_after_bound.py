"""Absurd upstream Retry-After values must not park a lane forever.

``parse_retry_after`` ignores NaN/inf (returns 0.0 so the capped computed
backoff applies) and clamps finite values and far-future HTTP-dates to a
one-hour cap, so a hostile or buggy upstream cannot persist a multi-day
cooldown and park a free lane.
"""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import format_datetime

import pytest

from megacook.store import parse_retry_after

NOW = datetime(2026, 12, 29, tzinfo=timezone.utc).timestamp()
CAP = 3600  # MAX_RETRY_AFTER_SECONDS, in seconds


def _date(seconds_from_now):
    when = datetime.fromtimestamp(NOW + seconds_from_now, timezone.utc)
    return format_datetime(when, usegmt=True)


@pytest.mark.parametrize("value", [
    "1e308",
    "999999999999999999999",
    str(CAP + 1),
    str(CAP + 86400),
    1e21,
    "Fri, 31 Dec 9999 23:59:59 GMT",
])
def test_absurd_retry_after_clamps_to_cap(value):
    assert parse_retry_after(value, NOW) == float(CAP)


def test_absurd_http_date_clamps_to_cap():
    assert parse_retry_after(_date(CAP + 86400), NOW) == float(CAP)


@pytest.mark.parametrize("value,expected", [
    ("0", 0.0),
    ("0.5", 0.5),
    (str(CAP), float(CAP)),           # exactly at the cap: honoured
    (90, 90.0),
])
def test_plausible_retry_after_honoured_exactly(value, expected):
    assert parse_retry_after(value, NOW) == expected


def test_long_values_clamp_to_cap():
    assert parse_retry_after("86400", NOW) == float(CAP)              # daily reset
    assert parse_retry_after(str(31 * 86400), NOW) == float(CAP)      # monthly


def test_just_over_cap_clamps():
    assert parse_retry_after(str(CAP + 1), NOW) == float(CAP)
    assert parse_retry_after(_date(CAP + 1), NOW) == pytest.approx(float(CAP))


def test_plausible_http_dates_honoured():
    assert parse_retry_after(_date(90), NOW) == pytest.approx(90.0)
    assert parse_retry_after(_date(CAP), NOW) == pytest.approx(float(CAP))


@pytest.mark.parametrize("value", ["-5", "nan", "inf", "-inf", "nonsense", None])
def test_existing_unusable_values_still_zero(value):
    assert parse_retry_after(value, NOW) == 0.0


def test_past_http_date_still_zero():
    assert parse_retry_after(_date(-3600), NOW) == 0.0


def test_cool_with_absurd_retry_after_clamps_to_cap(store, cfg):
    delay = store.cool("groq/model", retry_after="1e308", random_value=0.5)
    assert delay == pytest.approx(float(CAP))


def test_cool_with_far_future_date_clamps_to_cap(store, cfg):
    delay = store.cool("groq/model", retry_after="Fri, 31 Dec 9999 23:59:59 GMT",
                       random_value=0.5)
    assert delay == pytest.approx(float(CAP))


def test_cool_with_plausible_retry_after_still_honoured(store):
    assert store.cool("groq/model", retry_after="90") == pytest.approx(90.0)