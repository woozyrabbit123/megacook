"""Rate-limit forecast: earliest schedule for N sends, recording nothing."""
import json

import pytest

from megacook.consult.errors import UsageError
from megacook.consult.ratelimit import RateLimiter

NOW = 1_000_000.0


def test_forecast_schedule_matches_gap_and_hour_window(tmp_path):
    lim = RateLimiter(home=tmp_path, clock=lambda: NOW)
    out = lim.forecast("gemini", sends=8, now=NOW)  # gap 30s, 6/hour
    assert [s["wait_seconds"] for s in out["schedule"]] == [
        0, 30, 60, 90, 120, 150, 3600, 3630]
    assert out["disabled"] is False
    assert out["total_wait_seconds"] == 3630
    assert "hour" in out["schedule"][6]["binding"]
    # Forecast records nothing: no usage file is even created.
    assert not (tmp_path / "limits-usage.json").exists()


def test_forecast_parity_with_reserve(tmp_path):
    lim = RateLimiter(home=tmp_path, clock=lambda: NOW)
    lim.record("gemini", now=NOW - 10)  # one recent send: gap binds first
    before = (tmp_path / "limits-usage.json").read_bytes()
    out = lim.forecast("gemini", sends=3, now=NOW)
    assert (tmp_path / "limits-usage.json").read_bytes() == before
    assert out["schedule"][0]["wait_seconds"] == 20
    # Reserving at each forecast instant succeeds; one second early fails.
    for entry in out["schedule"]:
        allowed, _, _ = lim.check("gemini", now=entry["at"] - 1)
        if entry["wait_seconds"] > 0:
            assert allowed is False
        ok, _, _, recorded = lim.reserve("gemini", now=entry["at"])
        assert ok and recorded == entry["at"]


def test_forecast_disabled_surface_and_bad_sends(tmp_path):
    (tmp_path / "limits.json").write_text(json.dumps(
        {"surfaces": {"gemini": {"max_per_hour": 0}}}), encoding="utf-8")
    lim = RateLimiter(home=tmp_path, clock=lambda: NOW)
    out = lim.forecast("gemini", sends=5, now=NOW)
    assert out["disabled"] is True and out["schedule"] == []
    assert out["complete_at"] is None
    for bad in (0, -1, 1001, True, 1.5):
        with pytest.raises(UsageError):
            lim.forecast("gemini", sends=bad, now=NOW)
    with pytest.raises(UsageError):
        lim.forecast("no-such-surface", sends=1, now=NOW)
