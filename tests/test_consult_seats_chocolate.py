"""Offline consult seat inventory (chocolate).

No browser, no network, no prompts: the inventory must answer "which seats
exist, which are enabled, and which could sit right now" from the registry
plus the rate-limit state alone, without touching CDP or writing anything.
"""
from __future__ import annotations

import itertools
import json
import os

import pytest

from megacook.consult import AUTO_PRIORITY, ROLES, SURFACES, seats
from megacook.consult.errors import UsageError
from megacook.consult.ratelimit import RateLimiter

NOW = 1_700_000_000.0


def _limiter(home):
    return RateLimiter(home=home, clock=lambda: NOW)


def test_inventory_lists_every_surface_offline_in_auto_order(tmp_path, monkeypatch):
    def explode(*a, **k):  # any CDP/browser touch fails the test
        raise AssertionError("inventory must not touch CDP")

    monkeypatch.setattr(seats, "CDP", explode)
    monkeypatch.setattr(seats, "Tab", explode)
    home = tmp_path / "missing-home"
    report = seats.seat_inventory(home=home, now=NOW)

    assert report["version"] == 1
    assert report["offline"] is True
    assert report["roles"] == list(ROLES)
    assert report["auto_order"] == list(AUTO_PRIORITY)
    assert [r["surface"] for r in report["surfaces"]] == list(AUTO_PRIORITY)
    assert report["summary"] == {
        "total": len(SURFACES), "enabled": len(SURFACES), "disabled": 0,
        "allowed_now": len(SURFACES), "blocked_now": 0,
    }
    gemini = report["surfaces"][0]
    assert gemini["surface"] == "gemini"
    assert gemini["label"] == SURFACES["gemini"].label
    assert gemini["hosts"] == list(SURFACES["gemini"].hosts)
    assert gemini["base_url"] == SURFACES["gemini"].base_url
    assert "aistudio" in gemini["aliases"]
    assert gemini["auto_rank"] == 1
    assert gemini["enabled"] is True and gemini["allowed"] is True
    assert gemini["limits"] == {"min_gap_seconds": 30.0, "max_per_hour": 6.0,
                                 "max_per_day": 24.0}
    assert gemini["usage"] == {"hour": 0, "day": 0}
    assert gemini["roles"] == list(ROLES)
    # auto candidates: first three allowed surfaces take the three roles
    assert report["auto_candidates"] == [
        {"role": role, "surface": surface}
        for role, surface in zip(ROLES, AUTO_PRIORITY[:3])]
    assert report["selection"] is None
    json.dumps(report)  # fully JSON-serialisable
    assert not home.exists()  # read path creates nothing


def test_inventory_reflects_disabled_and_exhausted_surfaces(tmp_path):
    (tmp_path / "limits.json").write_text(json.dumps({"surfaces": {
        "gemini": {"max_per_hour": 0},
        "chatgpt": {"max_per_day": 0},
        "perplexity": {"max_per_hour": 1},
    }}), encoding="utf-8")
    (tmp_path / "limits-usage.json").write_text(
        json.dumps({"perplexity": [NOW - 60]}), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    report = seats.seat_inventory(limiter=_limiter(tmp_path), now=NOW)
    by = {r["surface"]: r for r in report["surfaces"]}
    assert by["gemini"]["enabled"] is False and by["gemini"]["allowed"] is False
    assert by["chatgpt"]["enabled"] is False
    assert by["perplexity"]["enabled"] is True
    assert by["perplexity"]["allowed"] is False
    assert by["perplexity"]["usage"] == {"hour": 1, "day": 1}
    assert by["perplexity"]["retry_after_seconds"] > 0
    assert report["summary"]["disabled"] == 2
    assert report["summary"]["blocked_now"] == 3
    # candidates skip disabled/exhausted seats, keep auto order + roles
    assert [c["surface"] for c in report["auto_candidates"]] == [
        "deepseek", "qwen", "grok"]
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_inventory_selection_explicit_and_auto(tmp_path):
    (tmp_path / "limits.json").write_text(json.dumps(
        {"surfaces": {"grok": {"max_per_hour": 0}}}), encoding="utf-8")
    report = seats.seat_inventory(
        limiter=_limiter(tmp_path), now=NOW,
        spec="propose:aistudio,attack:grok,alternatives:claude")
    sel = report["selection"]
    assert sel["mode"] == "explicit"
    assert [(s["role"], s["surface"], s["allowed"]) for s in sel["seats"]] == [
        ("propose", "gemini", True), ("attack", "grok", False),
        ("alternatives", "claude", True)]
    assert sel["allowed"] == 2 and sel["ready"] is True  # 2 allowed seats can run

    one = seats.seat_inventory(limiter=_limiter(tmp_path), now=NOW,
                               spec="propose:grok,attack:claude")
    assert one["selection"]["allowed"] == 1
    assert one["selection"]["ready"] is False

    auto = seats.seat_inventory(limiter=_limiter(tmp_path), now=NOW, spec="auto")
    assert auto["selection"]["mode"] == "auto"
    assert auto["selection"]["seats"] == auto["auto_candidates"]
    assert auto["selection"]["ready"] is True


def test_inventory_surface_filter_aliases_and_order(tmp_path):
    report = seats.seat_inventory(home=tmp_path, now=NOW,
                                  surfaces=["grok", "aistudio", "glm"])
    # registry/auto order wins over input order; aliases resolve
    assert [r["surface"] for r in report["surfaces"]] == ["gemini", "grok", "zai"]
    assert report["summary"]["total"] == 3
    assert [c["surface"] for c in report["auto_candidates"]] == [
        "gemini", "grok", "zai"]
    with pytest.raises(UsageError):
        seats.seat_inventory(home=tmp_path, now=NOW, surfaces=["grok", "grok"])
    with pytest.raises(UsageError):
        seats.seat_inventory(home=tmp_path, now=NOW, surfaces=["gemini", "aistudio"])
    with pytest.raises(UsageError):
        seats.seat_inventory(home=tmp_path, now=NOW, surfaces=["nope"])
    with pytest.raises(UsageError):
        seats.seat_inventory(home=tmp_path, now=NOW, surfaces="grok")
    with pytest.raises(UsageError):
        seats.seat_inventory(home=tmp_path, now=NOW, surfaces=["grok"] * 65)
    with pytest.raises(UsageError):  # unbounded iterable is not drained
        seats.seat_inventory(home=tmp_path, now=NOW,
                             surfaces=itertools.repeat("grok"))
    with pytest.raises(UsageError):
        seats.seat_inventory(home=tmp_path, now=NOW, surfaces=["x" * 65])
    with pytest.raises(UsageError):
        seats.seat_inventory(home=tmp_path, now=NOW, spec="propose:grok," * 100)
    with pytest.raises(UsageError):
        seats.seat_inventory(home=tmp_path, limiter=_limiter(tmp_path), now=NOW)
    with pytest.raises(UsageError):
        seats.seat_inventory(home=tmp_path, now=float("nan"))
    with pytest.raises(UsageError):
        seats.seat_inventory(home=tmp_path, now=True)


def test_inventory_never_leaks_secrets_prompts_or_tab_data(tmp_path):
    (tmp_path / "limits.json").write_text(json.dumps({
        "prompt": "SECRET-PROMPT", "api_key": "SECRET-KEY",
        "surfaces": {"grok": {"max_per_hour": 2, "token": "SECRET-TOKEN",
                              "note": "SECRET-NOTE"}},
    }), encoding="utf-8")
    report = seats.seat_inventory(limiter=_limiter(tmp_path), now=NOW,
                                  spec="propose:grok,attack:claude")
    blob = json.dumps(report) + seats.format_seat_inventory(report)
    for secret in ("SECRET-PROMPT", "SECRET-KEY", "SECRET-TOKEN", "SECRET-NOTE",
                   "tab_url", '"title"', '"prompt"', str(tmp_path)):
        assert secret not in blob
    grok = next(r for r in report["surfaces"] if r["surface"] == "grok")
    assert set(grok) == {"surface", "label", "hosts", "base_url", "aliases",
                         "auto_rank", "enabled", "allowed", "reason",
                         "retry_after_seconds", "limits", "usage", "roles"}


def test_inventory_corrupt_state_fails_closed(tmp_path):
    (tmp_path / "limits.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(UsageError):
        seats.seat_inventory(limiter=_limiter(tmp_path), now=NOW)

    (tmp_path / "limits.json").write_text("{}", encoding="utf-8")
    (tmp_path / "limits-usage.json").write_text(
        json.dumps({"grok": ["SECRET-STAMP"]}), encoding="utf-8")
    with pytest.raises(UsageError) as exc:
        seats.seat_inventory(limiter=_limiter(tmp_path), now=NOW)
    assert "SECRET-STAMP" not in str(exc.value)


def test_inventory_symlink_and_fifo_state_not_followed(tmp_path):
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps({"surfaces": {"grok": {"max_per_hour": 0}},
                                  "k": "SECRET-LINK"}), encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    os.symlink(target, home / "limits.json")
    with pytest.raises(UsageError) as exc:
        seats.seat_inventory(limiter=_limiter(home), now=NOW)
    assert "SECRET-LINK" not in str(exc.value)

    (home / "limits.json").unlink()
    os.mkfifo(home / "limits.json")
    with pytest.raises(UsageError):  # must refuse, not hang opening the FIFO
        seats.seat_inventory(limiter=_limiter(home), now=NOW)


def test_inventory_malformed_limiter_output_fails_closed(tmp_path):
    class BadLimiter:
        def describe(self, surface, now=None):
            return {"allowed": True, "reason": "ok\nSECRET-LINE",
                    "retry_after_seconds": float("inf"),
                    "limits": {"min_gap_seconds": 0, "max_per_hour": 1,
                               "max_per_day": 1},
                    "hour": 0, "day": 0}

    with pytest.raises(UsageError):
        seats.seat_inventory(limiter=BadLimiter(), now=NOW, surfaces=["grok"])

    class SneakyLimiter:
        def describe(self, surface, now=None):
            return {"allowed": True, "reason": "ok\r\ninjected: SECRET",
                    "retry_after_seconds": 0, "prompt": "SECRET-PROMPT",
                    "limits": {"min_gap_seconds": 0, "max_per_hour": 1,
                               "max_per_day": 1, "api_key": "SECRET-KEY"},
                    "hour": 0, "day": 0, "total_recorded": 0}

    report = seats.seat_inventory(limiter=SneakyLimiter(), now=NOW,
                                  surfaces=["grok"])
    blob = json.dumps(report) + seats.format_seat_inventory(report)
    assert "SECRET" not in blob and "\r" not in report["surfaces"][0]["reason"]
    assert "\n" not in report["surfaces"][0]["reason"]


def test_format_seat_inventory_text_and_hostile_report(tmp_path):
    (tmp_path / "limits.json").write_text(json.dumps(
        {"surfaces": {"gemini": {"max_per_hour": 0}}}), encoding="utf-8")
    report = seats.seat_inventory(limiter=_limiter(tmp_path), now=NOW,
                                  spec="propose:chatgpt,attack:grok")
    text = seats.format_seat_inventory(report)
    lines = text.splitlines()
    assert "offline" in lines[0]
    assert any("gemini" in ln and "disabled" in ln for ln in lines)
    assert any("chatgpt" in ln and "allowed" in ln for ln in lines)
    assert any(ln.startswith("auto candidates:") and "chatgpt" in ln
               for ln in lines)
    assert any(ln.startswith("selection (explicit):") and "ready" in ln
               for ln in lines)

    hostile = json.loads(json.dumps(report))
    hostile["surfaces"][0]["prompt"] = "SECRET-PROMPT"
    hostile["surfaces"][0]["label"] = "x\nSECRET-LINE"
    hostile["summary"] = {"total": 9999}
    out = seats.format_seat_inventory(hostile)
    assert "SECRET-PROMPT" not in out
    assert "\nSECRET-LINE" not in out
    assert "9999" not in out  # counts recomputed from rows, not trusted

    for bad in (None, [], {}, {"surfaces": "grok"},
                {"surfaces": [{"surface": "grok"}]},
                {"surfaces": [{"surface": "grok", "enabled": "yes",
                               "allowed": True}]},
                {"surfaces": [{}] * 65}):
        with pytest.raises(UsageError):
            seats.format_seat_inventory(bad)
