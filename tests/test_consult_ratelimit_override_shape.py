"""Structural limits.json overrides must fail closed, not fall back to defaults.

Residual after #366 (which hardened override *values*, caps, strict JSON and
future stamps): a non-dict per-surface override, a typo'd knob key, or an
override for an unknown surface was silently ignored, so an operator who
meant to disable/tighten a surface sent at full default pace.  Unknown-surface
usage stamps were likewise preserved forever and a future stamp under an
unknown name pinned every surface closed.

Deterministic: injected fake clock, tmp homes, no sleeps and no network.
"""
import json

import pytest

from megacook.consult.errors import UsageError
from megacook.consult.ratelimit import DAY, RateLimiter

NOW = 1_700_000_000.0


def make(tmp_path, limits=None, usage=None):
    if limits is not None:
        (tmp_path / "limits.json").write_text(json.dumps(limits), encoding="utf-8")
    if usage is not None:
        (tmp_path / "limits-usage.json").write_text(json.dumps(usage), encoding="utf-8")
    return RateLimiter(home=tmp_path, clock=lambda: NOW)


# --------------------------------------------------------------- bad override shapes

@pytest.mark.parametrize("override", ["disabled", 0, ["max_per_hour"], True, None])
def test_non_dict_surface_override_fails_closed(tmp_path, override):
    lim = make(tmp_path, limits={"surfaces": {"claude": override}})
    with pytest.raises(UsageError, match="limits.json"):
        lim.limits_for("claude")
    with pytest.raises(UsageError, match="limits.json"):
        lim.check("claude")
    with pytest.raises(UsageError, match="limits.json"):
        lim.reserve("claude")
    assert not (tmp_path / "limits-usage.json").exists()


@pytest.mark.parametrize("limits", [
    {"surfaces": {"chatgpt": {"max_per_hou": 0}}},          # typo'd knob
    {"surfaces": {"grok": {"max_per_hour": 1, "note": "x"}}},  # unknown knob
    {"surfaces": {"claud": {"max_per_hour": 0}}},           # unknown surface
    {"surfaces": {"": {"max_per_hour": 0}}},                # empty surface
    {"surface": {"claude": {"max_per_hour": 0}}},           # typo'd top level
    {"claude": {"max_per_hour": 0}},                        # missing wrapper
    {"surfaces": {"glm": {"max_per_hour": 0},
                  "zai": {"max_per_hour": 1}}},             # alias + canonical dup
    {"surfaces": {"claude": {"max_per_hour": "disabled"}}},  # bad value, other surface
])
def test_malformed_override_structure_fails_closed_for_any_surface(tmp_path, limits):
    lim = make(tmp_path, limits=limits)
    # Whole-file validation: even an unrelated surface must not send on a
    # config the operator believes says something it does not.
    with pytest.raises(UsageError, match="limits.json"):
        lim.limits_for("grok")
    with pytest.raises(UsageError, match="limits.json"):
        lim.reserve("grok")
    assert not (tmp_path / "limits-usage.json").exists()


# --------------------------------------------------------------- valid overrides unchanged

def test_valid_partial_zero_and_alias_overrides_unchanged(tmp_path):
    lim = make(tmp_path, limits={"surfaces": {
        "claude": {"max_per_hour": 0},
        "glm": {"max_per_hour": 2, "min_gap_seconds": 0},
        "grok": {},
    }})
    assert lim.limits_for("claude")["max_per_hour"] == 0.0
    assert lim.check("claude")[0] is False  # 0 disables, as documented
    # Alias spelling in limits.json applies to the canonical surface.
    assert lim.limits_for("zai")["max_per_hour"] == 2.0
    assert lim.limits_for("glm")["max_per_hour"] == 2.0
    assert lim.limits_for("grok") == {"min_gap_seconds": 30.0,
                                      "max_per_hour": 6.0, "max_per_day": 24.0}
    assert lim.reserve("zai") == (True, "ok", 0.0, NOW)


# --------------------------------------------------------------- unknown / expired usage

def test_unknown_and_expired_usage_dropped_on_reserve_known_preserved(tmp_path):
    lim = make(tmp_path, usage={
        "nosuch": [NOW + 10 * 365 * DAY],       # future stamp, unknown surface
        "alsono": "not-a-list",                  # malformed, unknown surface
        "claude": [NOW - DAY - 5],               # expired known stamps
        "chatgpt": [NOW - 60],                   # fresh known stamp: keep
    })
    # Unknown entries must not pin an unrelated surface closed.
    assert lim.check("grok") == (True, "ok", 0.0)
    assert lim.reserve("grok") == (True, "ok", 0.0, NOW)
    data = json.loads((tmp_path / "limits-usage.json").read_text(encoding="utf-8"))
    assert data == {"chatgpt": [NOW - 60], "grok": [NOW]}


def test_unknown_and_expired_usage_dropped_on_record(tmp_path):
    lim = make(tmp_path, usage={"nosuch": [NOW], "claude": [NOW - DAY - 1]})
    assert lim.record("grok") == NOW
    data = json.loads((tmp_path / "limits-usage.json").read_text(encoding="utf-8"))
    assert data == {"grok": [NOW]}


def test_alias_usage_stamps_merge_onto_canonical_surface(tmp_path):
    lim = make(tmp_path,
               limits={"surfaces": {"zai": {"min_gap_seconds": 0}}},
               usage={"glm": [NOW - 10], "zai": [NOW - 20]})
    assert lim.usage("zai") == {"hour": 2, "day": 2, "total_recorded": 2}
    assert lim.reserve("zai")[0] is True
    data = json.loads((tmp_path / "limits-usage.json").read_text(encoding="utf-8"))
    assert data == {"zai": [NOW - 20, NOW - 10, NOW]}
