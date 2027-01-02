"""Corrupt/planted quality.json must fail closed (issue #321).

Quality scores only reorder already-gated candidates, but a planted state
file must not pin a model forever, poison ordering with NaN/inf, or crash
ranking. Every malformed input degrades to the neutral prior.
"""
import json
import math
import os

import pytest

from megacook.quality import QualityError, QualityStore, explain_order

NOW = 1_000_000.0


def _store(tmp_path, payload, clock=lambda: NOW):
    path = tmp_path / "quality.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload),
                    encoding="utf-8")
    return QualityStore(path, clock=clock)


def _events(event, n=5):
    return {"scores": {"m": {"code": [dict(event) if isinstance(event, dict) else event for _ in range(n)]}}}


@pytest.mark.parametrize("event", [
    {"ts": float("inf"), "score": 1.0},          # never decays: pins forever
    {"ts": NOW + 10 * 365 * 86400, "score": 1.0},  # far future: same pin
    {"ts": float("nan"), "score": 1.0},
    {"ts": NOW, "score": float("nan")},
    {"ts": NOW, "score": float("inf")},
    {"ts": NOW, "score": 2.0},                   # out of range, not clamped in
    {"ts": NOW, "score": -1.0},
    {"ts": "1000000", "score": 1.0},             # string numbers not counted
    {"ts": NOW, "score": "1"},
    {"ts": NOW, "score": True},                  # bool is not a score
    {"ts": True, "score": 1.0},
    {"ts": -5, "score": 1.0},
    {"score": 1.0},
    {"ts": NOW},
    "not-a-dict",
    42,
    None,
])
def test_invalid_persisted_events_never_count(tmp_path, event):
    info = _store(tmp_path, _events(event)).summary("m", "code")
    assert info["samples"] == 0
    assert info["effective_samples"] == 0.0
    assert info["quality"] == 0.5
    assert info["sufficient"] is False
    assert info["last_at"] is None


def test_huge_int_timestamp_does_not_crash(tmp_path):
    payload = ('{"scores": {"m": {"code": [{"ts": 1' + "0" * 400 +
               ', "score": 1}]}}}')
    info = _store(tmp_path, payload).summary("m", "code")
    assert info["samples"] == 0
    assert math.isfinite(info["quality"])


def test_catastrophic_must_be_bool(tmp_path):
    store = _store(tmp_path, _events(
        {"ts": NOW, "score": 0.0, "catastrophic": "yes"}))
    info = store.summary("m", "code")
    assert info["samples"] == 5
    assert info["catastrophic"] == 0
    assert info["effective_samples"] == 5.0  # no 3x weight from a string


@pytest.mark.parametrize("payload", [
    {"scores": {"m": "nope"}},
    {"scores": {"m": {"code": "nope"}}},
    {"scores": {"m": {"code": {"ts": NOW, "score": 1}}}},
    {"scores": ["m"]},
    {"scores": None},
    {"completed": ["x"]},
    ["not", "a", "dict"],
    "not json at all",
    "",
    # duplicate keys must not be last-wins
    ('{"scores": {"m": {"code": []}}, "scores": {"m": {"code": '
     '[{"ts": 1000000, "score": 1}, {"ts": 1000000, "score": 1},'
     ' {"ts": 1000000, "score": 1}, {"ts": 1000000, "score": 1}]}}}'),
    # NaN/Infinity literals are not valid persisted state
    '{"scores": {"m": {"code": [{"ts": NaN, "score": 1}]}}}',
    '{"scores": {"m": {"code": [{"ts": Infinity, "score": 1}]}}}',
])
def test_malformed_structure_fails_closed(tmp_path, payload):
    store = _store(tmp_path, payload)
    info = store.summary("m", "code")
    assert info["quality"] == 0.5
    assert info["sufficient"] is False
    assert store.is_completed("anything") is False


def test_non_utf8_state_fails_closed(tmp_path):
    path = tmp_path / "quality.json"
    path.write_bytes(b'{"scores": {"m": {"code": [{"ts": 1, "score": "\xff"}]}}}')
    info = QualityStore(path, clock=lambda: NOW).summary("m", "code")
    assert info["quality"] == 0.5


def test_symlink_state_is_not_followed(tmp_path):
    target = tmp_path / "planted.json"
    target.write_text(json.dumps(_events({"ts": NOW, "score": 1.0})))
    link = tmp_path / "quality.json"
    link.symlink_to(target)
    info = QualityStore(link, clock=lambda: NOW).summary("m", "code")
    assert info["samples"] == 0
    assert info["quality"] == 0.5


def test_hardlink_state_is_refused(tmp_path):
    target = tmp_path / "planted.json"
    target.write_text(json.dumps(_events({"ts": NOW, "score": 1.0})))
    link = tmp_path / "quality.json"
    os.link(target, link)
    info = QualityStore(link, clock=lambda: NOW).summary("m", "code")
    assert info["samples"] == 0


def test_fifo_state_does_not_hang(tmp_path):
    fifo = tmp_path / "quality.json"
    os.mkfifo(fifo)
    # O_NONBLOCK open + regular-file check: returns neutral, never blocks.
    info = QualityStore(fifo, clock=lambda: NOW).summary("m", "code")
    assert info["quality"] == 0.5


def test_oversized_state_is_refused(tmp_path):
    from megacook.quality import MAX_QUALITY_BYTES
    path = tmp_path / "quality.json"
    path.write_bytes(b" " * (MAX_QUALITY_BYTES + 1))
    info = QualityStore(path, clock=lambda: NOW).summary("m", "code")
    assert info["quality"] == 0.5


def test_record_onto_corrupt_bucket_recovers(tmp_path):
    store = _store(tmp_path, {"scores": {"m": {"code": "nope"}}})
    event = store.record("m", "code", 1.0)
    assert event["score"] == 1.0
    assert store.summary("m", "code")["samples"] == 1
    # and what landed on disk is strict JSON
    raw = (tmp_path / "quality.json").read_text()
    json.loads(raw, parse_constant=lambda name: (_ for _ in ()).throw(
        AssertionError(name)))


@pytest.mark.parametrize("bad_ts", [float("nan"), float("inf"), -1, "now", True])
def test_record_rejects_bad_timestamp(tmp_path, bad_ts):
    store = QualityStore(tmp_path / "quality.json", clock=lambda: NOW)
    with pytest.raises(QualityError):
        store.record("m", "code", 1.0, ts=bad_ts)


def test_record_rejects_surrogate_and_oversized_model(tmp_path):
    store = QualityStore(tmp_path / "quality.json", clock=lambda: NOW)
    with pytest.raises(QualityError):
        store.record("m\ud800", "code", 1.0)
    with pytest.raises(QualityError):
        store.record("m" * 10000, "code", 1.0)
    with pytest.raises(QualityError):
        store.record("m", "code", 1.0, source="x\ud800")


def test_summary_sanitises_numeric_parameters(tmp_path):
    store = _store(tmp_path, _events({"ts": NOW, "score": 1.0}))
    for kwargs in ({"now": float("nan")}, {"now": float("inf")},
                   {"half_life_seconds": float("nan")},
                   {"half_life_seconds": -1},
                   {"half_life_seconds": float("inf")},
                   {"min_samples": float("nan")},
                   {"min_samples": float("inf")},
                   {"min_samples": True}):
        info = store.summary("m", "code", **kwargs)
        assert math.isfinite(info["quality"]), kwargs
        assert math.isfinite(info["effective_samples"]), kwargs
        assert 0.0 <= info["quality"] <= 1.0, kwargs


def test_explain_order_never_emits_nonfinite_scores(tmp_path):
    store = _store(tmp_path, {"scores": {"p/m": {"code": [
        {"ts": NOW, "score": 1.0}] * 5}}})
    rows = explain_order(
        [("p", "m"), ("p", "n")], category="code", quality_store=store,
        cfg={"ranking": {"quality_weight": float("nan"),
                         "quality_min_samples": float("nan"),
                         "quality_half_life_seconds": float("nan")}},
        base_scores={"p/m": float("inf"), "p/n": float("nan")},
        health={"p": {"score": float("nan")}})
    for row in rows:
        assert math.isfinite(row["combined"])
        assert math.isfinite(row["quality"])
        assert math.isfinite(row["base_score"])
        assert math.isfinite(row["health_score"])


def test_valid_events_still_count_and_decay(tmp_path):
    store = _store(tmp_path, _events({"ts": NOW, "score": 1.0}))
    info = store.summary("m", "code")
    assert info["samples"] == 5
    assert info["sufficient"] is True
    assert info["quality"] > 0.9
    later = store.summary("m", "code", now=NOW + 30 * 86400)
    assert later["effective_samples"] < info["effective_samples"]
    assert later["sufficient"] is False
