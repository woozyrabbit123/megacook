"""Absurd upstream Retry-After values must not park a lane forever.

``parse_retry_after`` already ignores NaN/inf (returns 0.0 so the capped
computed backoff applies), but any finite magnitude and any far-future
HTTP-date were honoured and persisted by ``Store.cool`` as an
effectively-permanent cooldown. Values beyond 366 days -- longer than any
daily/monthly quota reset -- are malformed and get the same treatment.
"""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import format_datetime

import pytest

from megacook.store import parse_retry_after

NOW = datetime(2026, 12, 29, tzinfo=timezone.utc).timestamp()
MAX = 366 * 86400  # longest plausible Retry-After, in seconds


def _date(seconds_from_now):
    when = datetime.fromtimestamp(NOW + seconds_from_now, timezone.utc)
    return format_datetime(when, usegmt=True)


@pytest.mark.parametrize("value", [
    "1e308",
    "999999999999999999999",
    str(MAX + 1),
    str(MAX + 86400),
    1e21,
    "Fri, 31 Dec 9999 23:59:59 GMT",
])
def test_absurd_retry_after_is_ignored_like_nan(value):
    assert parse_retry_after(value, NOW) == 0.0


def test_absurd_http_date_is_ignored():
    assert parse_retry_after(_date(MAX + 86400), NOW) == 0.0


@pytest.mark.parametrize("value,expected", [
    ("0", 0.0),
    ("0.5", 0.5),
    ("86400", 86400.0),               # daily reset
    (str(31 * 86400), 31 * 86400.0),  # monthly reset
    (str(MAX), float(MAX)),           # exactly at the bound: honoured
    (90, 90.0),
])
def test_plausible_retry_after_honoured_exactly(value, expected):
    assert parse_retry_after(value, NOW) == expected


def test_plausible_http_dates_honoured():
    assert parse_retry_after(_date(90), NOW) == pytest.approx(90.0)
    assert parse_retry_after(_date(MAX), NOW) == pytest.approx(float(MAX))


@pytest.mark.parametrize("value", ["-5", "nan", "inf", "-inf", "nonsense", None])
def test_existing_unusable_values_still_zero(value):
    assert parse_retry_after(value, NOW) == 0.0


def test_past_http_date_still_zero():
    assert parse_retry_after(_date(-3600), NOW) == 0.0


def test_cool_with_absurd_retry_after_uses_bounded_backoff(store, cfg):
    delay = store.cool("groq/model", retry_after="1e308", random_value=0.5)
    assert 0 < delay <= cfg["server"]["backoff_max_seconds"]


def test_cool_with_far_future_date_uses_bounded_backoff(store, cfg):
    delay = store.cool("groq/model", retry_after="Fri, 31 Dec 9999 23:59:59 GMT",
                       random_value=0.5)
    assert 0 < delay <= cfg["server"]["backoff_max_seconds"]


def test_cool_with_plausible_retry_after_still_honoured(store):
    assert store.cool("groq/model", retry_after="86400") == pytest.approx(86400.0)
