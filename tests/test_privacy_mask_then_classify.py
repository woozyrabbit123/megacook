"""Mask before classification.

The router used to classify the raw request and redact afterwards, so a single
email in an old tool output refused every later request that still carried that
history (403 private_provider_required) even though the payload that would have
been sent was masked. Trust is now computed on the masked payload that the
provider actually receives; explicit private tags, private markers and a
denylist that cannot be read still fail closed.
"""
from __future__ import annotations

import json
import logging

import pytest

import megacook.router as router_mod
from megacook.privacy import classify_trust as real_classify_trust
from megacook.router import RequestError

GROQ = "groq/openai/gpt-oss-20b"


def groq_only(cfg):
    for name, provider in cfg["providers"].items():
        provider["enabled"] = name == "groq"
    cfg["security"]["private_providers"] = []
    cfg["security"]["redact_denylist"] = []


def test_email_in_old_history_does_not_refuse_the_request(cfg, router, upstream):
    groq_only(cfg)
    email = "person@example.com"
    history = [
        {"role": "user", "content": "reply with OK"},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": f"old tool output: {email}"},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "Reply with OK again"},
    ]
    selected, _ = router.complete({"model": GROQ, "messages": history})
    assert selected.startswith("groq/")
    sent = json.dumps(upstream.calls[-1]["body"])
    assert email not in sent
    assert "[REDACTED]" in sent


def test_raw_text_never_reaches_the_classifier(cfg, router, upstream, monkeypatch):
    groq_only(cfg)
    seen = []

    def spy(body, headers, cfg_):
        seen.append(body)
        return real_classify_trust(body, headers, cfg_)

    monkeypatch.setattr(router_mod, "classify_trust", spy)
    email = "person@example.com"
    selected, _ = router.complete({
        "model": GROQ,
        "messages": [{"role": "user", "content": f"contact {email} please"}],
    })
    assert selected.startswith("groq/")
    assert seen, "router never classified the request"
    for body in seen:
        assert email not in json.dumps(body), "raw text reached the classifier"


def test_raw_text_never_reaches_the_logs(cfg, router, upstream, caplog):
    groq_only(cfg)
    email = "person@example.com"
    with caplog.at_level(logging.DEBUG):
        selected, _ = router.complete({
            "model": GROQ,
            "messages": [{"role": "user", "content": f"contact {email} please"}],
        })
    assert selected.startswith("groq/")
    assert email not in caplog.text


def test_ni_number_is_masked_before_it_can_reach_a_provider(cfg, router, upstream):
    groq_only(cfg)
    selected, _ = router.complete({
        "model": GROQ,
        "messages": [{"role": "user", "content": "NI number AB123456C on the form"}],
    })
    assert selected.startswith("groq/")
    sent = json.dumps(upstream.calls[-1]["body"])
    assert "AB123456C" not in sent
    assert "[REDACTED]" in sent


def test_explicit_private_header_still_refuses(cfg, router, upstream):
    groq_only(cfg)
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ, "messages": [{"role": "user", "content": "hi"}]},
                        headers={"X-Megacook-Trust": "private"})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


def test_explicit_private_metadata_still_refuses(cfg, router, upstream):
    groq_only(cfg)
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ, "metadata": {"trust": "private"},
                         "messages": [{"role": "user", "content": "hi"}]})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


def test_private_marker_in_masked_text_still_refuses(cfg, router, upstream):
    groq_only(cfg)
    cfg["security"]["private_markers"] = ["PROJECT TITAN"]
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ, "messages": [{"role": "user", "content": "notes on PROJECT TITAN"}]})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


def test_unreadable_denylist_fails_closed(router, monkeypatch):
    def boom(cfg):
        raise FileNotFoundError("missing denylist")

    monkeypatch.setattr(router_mod, "load_denylist", boom)
    with pytest.raises(RequestError) as err:
        router.complete({"messages": [{"role": "user", "content": "hello"}]})
    assert err.value.code == "private_provider_required"
