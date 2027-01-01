"""Behavioural coverage for megacook.consult.ratelimit edge and error paths.

Deterministic: injected fake clock, tmp homes, no sleeps and no network.
"""
import json

import pytest

from megacook.consult import ratelimit
from megacook.consult.errors import UsageError
from megacook.consult.ratelimit import DAY, RateLimiter, _atomic_write, _read_json


class FakeClock:
    def __init__(self, start: float = 1_000_000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


# --------------------------------------------------------------------------- file helpers

def test_read_json_missing_blank_broken_and_unreadable(tmp_path):
    path = tmp_path / "state.json"
    assert _read_json(path, {"default": True}) == {"default": True}
    path.write_text("   \n", encoding="utf-8")
    assert _read_json(path, []) == []
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(UsageError, match="cannot parse"):
        _read_json(path, {})
    directory = tmp_path / "a-directory"
    directory.mkdir()
    with pytest.raises(UsageError, match="cannot parse"):
        _read_json(directory, {})


def test_atomic_write_sorted_json_and_no_temp_left_behind(tmp_path):
    target = tmp_path / "nested" / "out.json"
    _atomic_write(target, {"b": 2, "a": 1})

    assert target.read_text(encoding="utf-8") == '{\n "a": 1,\n "b": 2\n}\n'
    assert [p.name for p in target.parent.iterdir()] == ["out.json"]


def test_atomic_write_removes_temp_file_on_replace_failure(tmp_path, monkeypatch):
    target = tmp_path / "out.json"

    def fail_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(ratelimit.os, "replace", fail_replace)

    with pytest.raises(OSError, match="disk full"):
        _atomic_write(target, {"a": 1})

    assert not target.exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith("out.json.")] == []


def test_atomic_write_swallows_unlink_failure_while_propagating_cause(tmp_path, monkeypatch):
    target = tmp_path / "out.json"

    def fail_replace(src, dst):
        raise OSError("disk full")

    def fail_unlink(path):
        raise OSError("read-only directory")

    monkeypatch.setattr(ratelimit.os, "replace", fail_replace)
    monkeypatch.setattr(ratelimit.os, "unlink", fail_unlink)

    with pytest.raises(OSError, match="disk full"):
        _atomic_write(target, {"a": 1})

    assert not target.exists()
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith("out.json.")]
    assert len(leftovers) == 1


# --------------------------------------------------------------------------- limits config

@pytest.mark.parametrize("bad", ["lots", None, [], {}])
def test_limits_for_rejects_non_numeric_override(tmp_path, bad):
    (tmp_path / "limits.json").write_text(
        json.dumps({"surfaces": {"grok": {"max_per_hour": bad}}}), encoding="utf-8")
    lim = RateLimiter(home=tmp_path, clock=FakeClock())

    with pytest.raises(UsageError, match="max_per_hour must be a number"):
        lim.limits_for("grok")


def test_limits_for_rejects_non_dict_and_unknown_key_override(tmp_path):
    # Structural override errors fail closed (see
    # test_consult_ratelimit_override_shape.py); a partial valid override
    # and alias resolution still work.
    (tmp_path / "limits.json").write_text(json.dumps({
        "surfaces": {"grok": {"max_per_hour": 2}},
    }), encoding="utf-8")
    lim = RateLimiter(home=tmp_path, clock=FakeClock())
    assert lim.limits_for("grok") == {"min_gap_seconds": 30.0,
                                      "max_per_hour": 2.0, "max_per_day": 24.0}
    assert lim.limits_for("glm")["min_gap_seconds"] == 30.0  # alias -> zai defaults

    for surfaces in ({"grok": {"max_per_hour": 2, "unknown": 9}},
                     {"claude": "not-a-dict"}):
        (tmp_path / "limits.json").write_text(
            json.dumps({"surfaces": surfaces}), encoding="utf-8")
        with pytest.raises(UsageError, match="limits.json"):
            lim.limits_for("grok")


def test_overrides_reject_bad_shapes_and_blank_file_means_defaults(tmp_path):
    lim = RateLimiter(home=tmp_path, clock=FakeClock())
    path = tmp_path / "limits.json"

    path.write_text("[]", encoding="utf-8")
    with pytest.raises(UsageError, match="expected a JSON object"):
        lim.limits_for("grok")
    path.write_text(json.dumps({"surfaces": []}), encoding="utf-8")
    with pytest.raises(UsageError, match="'surfaces' must be a JSON object"):
        lim.limits_for("grok")
    path.write_text("  \n", encoding="utf-8")
    assert lim.limits_for("grok") == {"min_gap_seconds": 30.0, "max_per_hour": 6.0,
                                      "max_per_day": 24.0}


# --------------------------------------------------------------------------- usage state

@pytest.mark.parametrize("payload", [
    "[]",
    json.dumps({"grok": {}}),
    json.dumps({"grok": [True]}),
    json.dumps({"grok": ["soon"]}),
])
def test_usage_file_bad_shapes_fail_closed(tmp_path, payload):
    lim = RateLimiter(home=tmp_path, clock=FakeClock())
    (tmp_path / "limits-usage.json").write_text(payload, encoding="utf-8")

    with pytest.raises(UsageError, match="limits-usage.json"):
        lim.check("grok")


def test_blank_usage_file_is_treated_as_empty(tmp_path):
    lim = RateLimiter(home=tmp_path, clock=FakeClock())
    (tmp_path / "limits-usage.json").write_text("\n\t", encoding="utf-8")

    assert lim.usage("grok") == {"hour": 0, "day": 0, "total_recorded": 0}
    assert lim.check("grok") == (True, "ok", 0.0)


# --------------------------------------------------------------------------- windows and waits

def test_daily_limit_blocks_reports_retry_after_and_prunes_after_day(tmp_path):
    clock = FakeClock()
    lim = RateLimiter(home=tmp_path, clock=clock)
    (tmp_path / "limits.json").write_text(json.dumps({"surfaces": {
        "grok": {"min_gap_seconds": 0, "max_per_hour": 10, "max_per_day": 2},
    }}), encoding="utf-8")

    t0 = clock.t
    lim.record("grok")
    clock.advance(10)
    lim.record("grok")
    clock.advance(10)

    ok, reason, wait = lim.check("grok")
    assert ok is False
    assert reason == "2/2 in the last day on grok"
    assert wait == pytest.approx(DAY - 20)
    assert lim.usage("grok") == {"hour": 2, "day": 2, "total_recorded": 2}

    clock.t = t0 + DAY
    assert lim.check("grok") == (True, "ok", 0.0)
    assert lim.usage("grok") == {"hour": 0, "day": 1, "total_recorded": 1}


def test_check_chooses_longest_wait_among_violations(tmp_path):
    clock = FakeClock(start=2_000_000.0)
    lim = RateLimiter(home=tmp_path, clock=clock)
    (tmp_path / "limits.json").write_text(json.dumps({"surfaces": {
        "grok": {"min_gap_seconds": 300, "max_per_hour": 10, "max_per_day": 1},
    }}), encoding="utf-8")
    lim.record("grok")
    clock.advance(100)

    ok, reason, wait = lim.check("grok")

    assert ok is False
    assert "1/1 in the last day on grok" == reason
    assert wait == pytest.approx(DAY - 100)


def test_record_resolves_alias_prunes_old_and_returns_timestamp(tmp_path):
    clock = FakeClock()
    lim = RateLimiter(home=tmp_path, clock=clock)

    assert lim.record("glm", now=1_000.0) == 1_000.0
    later = 1_000.0 + DAY + 5.0
    assert lim.record("GLM", now=later) == later

    data = json.loads((tmp_path / "limits-usage.json").read_text(encoding="utf-8"))
    assert data == {"zai": [later]}
    assert lim.usage("zai", now=later)["day"] == 1
    assert (tmp_path / ".limits.lock").exists()


def test_describe_reports_limits_usage_and_rounded_retry(tmp_path):
    clock = FakeClock()
    lim = RateLimiter(home=tmp_path, clock=clock)
    lim.record("grok")
    clock.advance(20)

    info = lim.describe("grok")

    assert info["surface"] == "grok"
    assert info["allowed"] is False
    assert "min gap 30s on grok" in info["reason"]
    assert info["retry_after_seconds"] == 10.0
    assert info["limits"]["min_gap_seconds"] == 30.0
    assert info["hour"] == 1 and info["day"] == 1 and info["total_recorded"] == 1
