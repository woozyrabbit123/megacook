"""Malformed catalogue shapes/prices must fail closed per-source (#262).

A hostile or broken catalogue must never crash the daily run, never mint a
free id from non-numeric/bool/non-finite price evidence, and never smuggle
whitespace/control-character ids into the report or proposal.  Well-formed
catalogues keep their existing behaviour (see test_freewatch.py).
"""
import json
import math
from pathlib import Path

import pytest

from megacook import freewatch
from megacook.opencode_workers import DEFAULT_MODEL_PRIORITY

REPO = Path(__file__).resolve().parent.parent
OR = "recursive/flint-v1.1:free"
ZEN = DEFAULT_MODEL_PRIORITY[0]


def good_payloads():
    return {
        "openrouter": {"data": [
            {"id": OR, "pricing": {"prompt": "0", "completion": "0"}}]},
        "nvidia": {"data": [{"id": "nvidia/good-model"}]},
        "gemini": {"models": [
            {"name": "models/gemini-3.5-flash-lite",
             "supportedGenerationMethods": ["generateContent"]}]},
        "zen": {"data": [
            {"id": ZEN, "type": "chat",
             "cost": {"text": {"input": {"price": 0},
                               "output": {"price": 0}}}}]},
    }


def fake_fetch(data):
    def fetch(name, env=None, timeout=25.0):
        value = data[name]
        if isinstance(value, Exception):
            raise value
        return value
    return fetch


def baseline_then(tmp_path, mutate):
    """Record a good baseline, then run again with one source mutated."""
    freewatch.run(tmp_path, fetch=fake_fetch(good_payloads()),
                  repo_root=REPO, env={})
    before = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    data = good_payloads()
    mutate(data)
    report = freewatch.run(tmp_path, fetch=fake_fetch(data),
                           repo_root=REPO, env={})
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    return before, report, state


# ------------------------------------------------------- malformed shapes


@pytest.mark.parametrize("source,payload", [
    ("openrouter", {"data": 123}),
    ("openrouter", {"data": "x"}),
    ("openrouter", {"data": {"id": OR}}),
    ("openrouter", {"data": None}),
    ("nvidia", {"data": 123}),
    ("nvidia", {"data": "nvidia/good-model"}),
    ("gemini", {"models": "x"}),
    ("gemini", {"models": 123}),
    ("gemini", {"models": {"name": "models/gemini-3.5-flash-lite"}}),
    ("zen", {"data": 123}),
    ("zen", {"data": "x"}),
    # substring trap: a string is not a method list
    ("gemini", {"models": [{"name": "models/gemini-new",
                            "supportedGenerationMethods":
                            "xxgenerateContentxx"}]}),
    ("gemini", {"models": [{"name": "models/gemini-new",
                            "supportedGenerationMethods": 123}]}),
    ("gemini", {"models": [{"name": "models/gemini-new",
                            "supportedGenerationMethods":
                            {"generateContent": True}}]}),
])
def test_malformed_shape_fails_closed_per_source(tmp_path, source, payload):
    def mutate(data):
        data[source] = payload

    before, report, state = baseline_then(tmp_path, mutate)
    row = report["sources"][source]
    assert row["ok"] is False
    assert source not in report["propose"]
    # previous snapshot kept for the malformed source, not emptied
    assert state["seen"][source] == before["seen"][source]
    # every other source still processed and state/report still written
    for other in good_payloads():
        if other != source:
            assert report["sources"][other]["ok"] is True, other
    assert (tmp_path / "last-report.json").is_file()
    assert (tmp_path / "last-report.txt").is_file()


@pytest.mark.parametrize("extractor", [
    freewatch._extract_openrouter, freewatch._extract_nvidia,
    freewatch._extract_gemini, freewatch._extract_zen,
])
def test_extractors_refuse_non_object_payload(extractor):
    with pytest.raises(freewatch.WatchError):
        extractor(["not", "an", "object"])


def test_unexpected_extractor_error_still_fails_closed_per_source(
        tmp_path, monkeypatch):
    def boom(payload):
        raise RuntimeError("surprise shape")

    freewatch.run(tmp_path, fetch=fake_fetch(good_payloads()),
                  repo_root=REPO, env={})
    before = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    monkeypatch.setitem(freewatch.EXTRACTORS, "nvidia", boom)
    report = freewatch.run(tmp_path, fetch=fake_fetch(good_payloads()),
                           repo_root=REPO, env={})
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert report["sources"]["nvidia"]["ok"] is False
    assert "RuntimeError" in report["sources"]["nvidia"]["error"]
    assert state["seen"]["nvidia"] == before["seen"]["nvidia"]
    assert report["sources"]["openrouter"]["ok"] is True
    assert report["propose"] == {}


# ------------------------------------------------------------------ prices


@pytest.mark.parametrize("price", [
    False, True, 10 ** 400, float("nan"), float("inf"), float("-inf"),
    "nan", "inf", "-inf", "1e999", None, [], {}, "0.1", 1,
])
def test_openrouter_non_finite_or_bool_price_is_not_free(price):
    payload = {"data": [{"id": "a/b:free",
                         "pricing": {"prompt": price, "completion": "0"}}]}
    ids, skipped = freewatch._extract_openrouter(payload)
    assert ids == []
    assert "pricing is not zero" in skipped["a/b:free"]


@pytest.mark.parametrize("price", ["0", "0.0", 0, 0.0, -0.0])
def test_openrouter_finite_zero_price_forms_stay_free(price):
    payload = {"data": [{"id": "a/b:free",
                         "pricing": {"prompt": price, "completion": price}}]}
    ids, _skipped = freewatch._extract_openrouter(payload)
    assert ids == ["a/b:free"]


def zen_payload(price, mid="free-chat"):
    return {"data": [{"id": mid, "type": "chat",
                      "cost": {"text": {"input": {"price": price},
                                        "output": {"price": 0}}}}]}


@pytest.mark.parametrize("price", [
    False, True, 10 ** 400, float("nan"), float("inf"), "0", None, [],
])
def test_zen_non_numeric_or_bool_price_is_not_free(price):
    ids, _skipped = freewatch._extract_zen(zen_payload(price))
    assert ids == []


@pytest.mark.parametrize("price", [0, 0.0, -0.0])
def test_zen_numeric_zero_price_stays_free(price):
    ids, _skipped = freewatch._extract_zen(zen_payload(price))
    assert ids == ["free-chat"]


def test_bad_price_beside_good_id_neither_crashes_nor_proposes(tmp_path):
    def mutate(data):
        data["openrouter"] = {"data": [
            {"id": OR, "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "evil/overflow:free",
             "pricing": {"prompt": 10 ** 400, "completion": "0"}},
            {"id": "evil/bool:free",
             "pricing": {"prompt": False, "completion": False}},
        ]}
        data["zen"] = {"data": [
            {"id": ZEN, "type": "chat",
             "cost": {"text": {"input": {"price": 0},
                               "output": {"price": 0}}}},
            {"id": "evil-zen", "type": "chat",
             "cost": {"text": {"input": {"price": False},
                               "output": {"price": False}}}},
        ]}

    _before, report, state = baseline_then(tmp_path, mutate)
    assert report["sources"]["openrouter"]["ok"] is True
    assert report["sources"]["zen"]["ok"] is True
    assert report["propose"] == {}
    assert state["seen"]["openrouter"] == [OR]
    assert state["seen"]["zen"] == [ZEN]


# --------------------------------------------------------------------- ids


BAD_IDS = [
    "bad id", "bad\nid", "bad\tid", " bad", "bad ", "bad\x00id",
    "bad\x1fid", "bad\x7fid", "bad\u0085id", "bad\ud800id",
]


@pytest.mark.parametrize("bad", BAD_IDS)
def test_whitespace_control_ids_refused_for_every_source(bad):
    or_ids, or_skipped = freewatch._extract_openrouter({"data": [
        {"id": f"a/{bad}:free",
         "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "a/good:free", "pricing": {"prompt": "0", "completion": "0"}},
    ]})
    assert or_ids == ["a/good:free"]
    assert not any(bad in key for key in or_skipped)

    nv_ids, _ = freewatch._extract_nvidia(
        {"data": [{"id": bad}, {"id": "good/model"}]})
    assert nv_ids == ["good/model"]

    gem_ids, gem_skipped = freewatch._extract_gemini({"models": [
        {"name": "models/" + bad,
         "supportedGenerationMethods": ["generateContent"]},
        # non-chat family with a bad id must not leak via skipped either
        {"name": "models/" + bad + "-tts",
         "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-good",
         "supportedGenerationMethods": ["generateContent"]},
    ]})
    assert gem_ids == ["gemini-good"]
    assert not any(bad in key for key in gem_skipped)

    zen_ids, zen_skipped = freewatch._extract_zen({"data": [
        {"id": bad, "type": "chat",
         "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}},
        {"id": bad + "-decision", "type": "decision",
         "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}},
        {"id": "good-zen", "type": "chat",
         "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}},
    ]})
    assert zen_ids == ["good-zen"]
    assert not any(bad in key for key in zen_skipped)


def test_bad_ids_never_reach_report_state_or_proposal(tmp_path):
    bad = "evil\n| injected | row"

    def mutate(data):
        data["nvidia"] = {"data": [{"id": "nvidia/good-model"},
                                   {"id": bad}]}
        data["zen"] = {"data": [
            {"id": ZEN, "type": "chat",
             "cost": {"text": {"input": {"price": 0},
                               "output": {"price": 0}}}},
            {"id": bad, "type": "chat",
             "cost": {"text": {"input": {"price": 0},
                               "output": {"price": 0}}}},
        ]}

    _before, report, state = baseline_then(tmp_path, mutate)
    assert bad not in json.dumps(report)
    assert bad not in freewatch.render_report(report)
    assert bad not in json.dumps(state)
    assert bad not in freewatch.proposal_body(report["propose"], report)
    assert report["propose"] == {}


# ------------------------------------------------------------- fetch bounds


class SizedResponse:
    def __init__(self, body):
        self._body = body
        self.read_sizes = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, amt=-1):
        self.read_sizes.append(amt)
        return self._body if amt is None or amt < 0 else self._body[:amt]


def test_fetch_body_is_bounded_and_oversized_refused(monkeypatch):
    monkeypatch.setattr(freewatch, "MAX_CATALOGUE_BYTES", 16)
    resp = SizedResponse(b'{"data": []}' + b" " * 100)
    monkeypatch.setattr(freewatch.urllib.request, "urlopen",
                        lambda req, timeout=None: resp)
    with pytest.raises(freewatch.WatchError, match="exceeds"):
        freewatch.fetch_source("openrouter", env={})
    # read at most cap + 1 byte: the extra byte proves overflow
    assert resp.read_sizes == [17]


def test_fetch_body_at_exactly_the_cap_is_accepted(monkeypatch):
    monkeypatch.setattr(freewatch, "MAX_CATALOGUE_BYTES", 16)
    body = b'{"data": []}' + b" " * 4
    assert len(body) == 16
    monkeypatch.setattr(freewatch.urllib.request, "urlopen",
                        lambda req, timeout=None: SizedResponse(body))
    assert freewatch.fetch_source("openrouter", env={}) == {"data": []}


def test_fetch_still_accepts_response_with_no_arg_read(monkeypatch):
    class LegacyResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"data": []}'

    monkeypatch.setattr(freewatch.urllib.request, "urlopen",
                        lambda req, timeout=None: LegacyResponse())
    assert freewatch.fetch_source("openrouter", env={}) == {"data": []}


def test_default_catalogue_cap_is_documented_and_sane():
    assert 1024 * 1024 <= freewatch.MAX_CATALOGUE_BYTES <= 64 * 1024 * 1024


# ----------------------------------------------------------------- timeout


@pytest.mark.parametrize("timeout", [
    float("nan"), float("inf"), float("-inf"), True, False, 0, -1,
    "5", None, 10 ** 400,
])
def test_fetch_source_refuses_invalid_timeout_before_network(
        monkeypatch, timeout):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("network must not be called")

    monkeypatch.setattr(freewatch.urllib.request, "urlopen", fail_if_called)
    with pytest.raises(freewatch.WatchError, match="timeout"):
        freewatch.fetch_source("openrouter", env={}, timeout=timeout)


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), True, -1])
def test_run_refuses_invalid_timeout_before_any_fetch(tmp_path, timeout):
    calls = []

    def fetch(name, env=None, timeout=25.0):
        calls.append(name)
        return {"data": []}

    with pytest.raises(freewatch.WatchError, match="timeout"):
        freewatch.run(tmp_path, fetch=fetch, repo_root=REPO, env={},
                      timeout=timeout)
    assert calls == []


def test_cli_invalid_timeout_fails_loud(tmp_path, capsys):
    rc = freewatch.main(["--state-dir", str(tmp_path), "--repo", str(REPO),
                         "--timeout", "nan"])
    assert rc == 1
    assert "timeout" in capsys.readouterr().err
    assert math.isnan(float("nan"))  # argparse float() accepts nan/inf
