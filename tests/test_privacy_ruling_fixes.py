"""Mask-then-classify ruling fixes.

Health and benefits documents and explicit private_markers stay local-only even
when masking would remove the terms; credentials are masked out of the outbound
payload and the request is allowed; the top-level stop / response_format /
tool_choice fields are masked and classified like message text; a masker that
raises refuses the request instead of throwing a raw server error.
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

import megacook.router as router_mod
from megacook.router import RequestError
from megacook.server import make_server

GROQ = "groq/openai/gpt-oss-20b"


def groq_only(cfg):
    for name, provider in cfg["providers"].items():
        provider["enabled"] = name == "groq"
    cfg["security"]["private_providers"] = []
    cfg["security"]["redact_denylist"] = []


def fake_key():
    # Assembled at runtime so the test file holds no key-shaped literal.
    return "".join(["sk", "-proj-", "abcdefghijklmnop", "123456"])


def test_health_benefit_document_stays_local_only(cfg, router, upstream):
    groq_only(cfg)
    text = ("My universal credit decision letter says my diagnosis is confirmed. "
            "Personal independence payment assessment is next week.")
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ, "messages": [{"role": "user", "content": text}]})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


def test_plain_health_term_stays_local_only_after_masking(cfg, router, upstream):
    groq_only(cfg)
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ,
                         "messages": [{"role": "user", "content": "my fit note arrived today"}]})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


def test_api_key_inside_code_is_masked_and_allowed(cfg, router, upstream):
    groq_only(cfg)
    key = fake_key()
    selected, _ = router.complete({
        "model": GROQ,
        "messages": [{"role": "user", "content": f"fix this snippet: api_key = '{key}'"}],
    })
    assert selected.startswith("groq/")
    sent = json.dumps(upstream.calls[-1]["body"])
    assert key not in sent
    assert "[REDACTED]" in sent


def test_password_assignment_is_masked_and_allowed(cfg, router, upstream):
    groq_only(cfg)
    secret = "".join(["sword", "fish99"])
    selected, _ = router.complete({
        "model": GROQ,
        "messages": [{"role": "user", "content": f"db config: password: {secret}"}],
    })
    assert selected.startswith("groq/")
    sent = json.dumps(upstream.calls[-1]["body"])
    assert secret not in sent
    assert "[REDACTED]" in sent


def test_top_level_fields_are_masked(cfg, router, upstream):
    groq_only(cfg)
    email = "alice@example.com"
    selected, _ = router.complete({
        "model": GROQ,
        "messages": [{"role": "user", "content": "reply OK"}],
        "stop": [email],
        "response_format": {"type": "json_object", "schema": {"enum": [email]}},
    })
    assert selected.startswith("groq/")
    sent = json.dumps(upstream.calls[-1]["body"])
    assert email not in sent
    assert "[REDACTED]" in sent


def test_marker_inside_masked_email_still_refuses(cfg, router, upstream):
    groq_only(cfg)
    cfg["security"]["private_markers"] = ["alice"]
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ,
                         "messages": [{"role": "user", "content": "alice@example.com"}]})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


def test_marker_in_stop_field_still_refuses(cfg, router, upstream):
    groq_only(cfg)
    cfg["security"]["private_markers"] = ["PROJECT TITAN"]
    with pytest.raises(RequestError) as e:
        router.complete({
            "model": GROQ,
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["PROJECT TITAN"],
        })
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


def test_masker_failure_refuses_cleanly(cfg, router, upstream, monkeypatch):
    groq_only(cfg)

    def boom(*args, **kwargs):
        raise RuntimeError("masker exploded")

    monkeypatch.setattr(router_mod, "redact_messages", boom)
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ, "messages": [{"role": "user", "content": "hi"}]})
    assert e.value.status == 500
    assert e.value.code == "masker_failed"
    assert upstream.calls == []


def test_plain_request_is_untouched(cfg, router, upstream):
    groq_only(cfg)
    selected, _ = router.complete({
        "model": GROQ,
        "messages": [{"role": "user", "content": "hello there"}],
    })
    assert selected.startswith("groq/")
    sent = json.dumps(upstream.calls[-1]["body"])
    assert "[REDACTED]" not in sent


def test_legal_wording_stays_local_only(cfg, router, upstream):
    groq_only(cfg)
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ,
                         "messages": [{"role": "user", "content": "my solicitor says the tribunal is next month"}]})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


def test_generic_health_and_benefits_stay_local_only(cfg, router, upstream):
    groq_only(cfg)
    for text in ("my health has been bad all week", "my benefits claim was refused",
                 "her medication was increased", "my mental health is worse this week",
                 "my court date is Tuesday", "my gp said the referral is next week",
                 "my treatment plan changed"):
        with pytest.raises(RequestError) as e:
            router.complete({"model": GROQ, "messages": [{"role": "user", "content": text}]})
        assert e.value.code == "private_provider_required"
    assert upstream.calls == []


@pytest.mark.parametrize("text", [
    "add a health check endpoint",
    "why is my server health check failing",
    "check my system health",
    "our health endpoint returns 500",
    "your health probe is timing out",
    "my condition variable is None",
    "the court date field in the JSON schema",
    "the code handles a court order object",
    "write a small claims calculator example",
    "explain the criminal record lookup API",
    "what does the tribunal award dataset contain",
    "this condition is flaky under load",
    "review my treatment of errors in the parser",
    "my treatment of regex bugs",
    "my gps tracker battery is low",
])
def test_software_health_and_legal_text_is_not_private(cfg, router, upstream, text):
    groq_only(cfg)
    selected, _ = router.complete({"model": GROQ,
                                   "messages": [{"role": "user", "content": text}]})
    assert selected.startswith("groq/")


def test_classifier_failure_refuses_cleanly(cfg, router, upstream, monkeypatch):
    groq_only(cfg)

    def boom(*args, **kwargs):
        raise RuntimeError("classifier exploded")

    monkeypatch.setattr(router_mod, "classify_trust", boom)
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ, "messages": [{"role": "user", "content": "hi"}]})
    assert e.value.status == 500
    assert e.value.code == "masker_failed"
    assert upstream.calls == []


@pytest.mark.parametrize("content", [
    [{"type": "image_url", "image_url": {"url": "https://example.invalid/cat.png"}}],
    [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}],
    [{"arbitrary": "object"}],
    {"arbitrary": "dict-content"},
])
def test_non_text_content_parts_are_local_only(cfg, router, upstream, content):
    groq_only(cfg)
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ,
                         "messages": [{"role": "user", "content": content}]})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


def test_plain_text_parts_still_route_public(cfg, router, upstream):
    groq_only(cfg)
    selected, _ = router.complete({
        "model": GROQ,
        "messages": [{"role": "user",
                      "content": [{"type": "text", "text": "hello there"}]}],
    })
    assert selected.startswith("groq/")


@pytest.mark.parametrize("path", ["/v1/embeddings", "/v1/rerank"])
def test_non_chat_routes_are_refused(cfg, router, upstream, path):
    groq_only(cfg)
    server = make_server(router, port=0)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=json.dumps({"model": "m", "input": "hello"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        assert e.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert upstream.calls == []


def test_local_only_reads_pre_masking_copy(cfg, router, upstream, monkeypatch):
    """A marker inside an email that masking removes still forces private."""
    from megacook.privacy import redact_messages, redaction_patterns

    groq_only(cfg)
    cfg["security"]["private_markers"] = ["alice@example.com"]
    messages = [{"role": "user", "content": "contact alice@example.com please"}]
    redacted = redact_messages(messages, [], redaction_patterns(None))
    assert "alice@example.com" not in json.dumps(redacted)

    real_redact = router_mod.redact_messages

    def mutating(messages, terms, patterns=None):
        out = real_redact(messages, terms, patterns=patterns)
        if isinstance(messages, list):
            messages.clear()
        return out

    monkeypatch.setattr(router_mod, "redact_messages", mutating)
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ,
                         "messages": [{"role": "user",
                                       "content": "contact alice@example.com please"}]})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


@pytest.mark.parametrize("text", [
    "my  health has been bad",
    "\uff4d\uff59 \uff48\uff45\uff41\uff4c\uff54\uff48",  # fullwidth "my health"
    "my\u200b health has been bad",
    "my\u00ad health has been bad",
    "m\u200by health has been bad",
    "my-health has been bad",
    "my court judgement is next week",
    "my court judgment is next week",
])
def test_matching_bypasses_are_normalised(cfg, router, upstream, text):
    groq_only(cfg)
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ,
                         "messages": [{"role": "user", "content": text}]})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


def test_private_routing_with_no_private_provider_refuses(cfg, router, upstream):
    cfg["security"]["private_providers"] = []
    cfg["security"]["redact_denylist"] = []
    with pytest.raises(RequestError) as e:
        router.complete({"model": "auto",
                         "messages": [{"role": "user", "content": "my health has been bad"}]})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []


def test_private_provider_failure_never_falls_through_to_public(cfg, router, upstream):
    cfg["security"]["private_providers"] = ["groq"]
    cfg["security"]["redact_denylist"] = []
    upstream.responses["groq"] = [{"status": 500}] * 200
    with pytest.raises(RequestError):
        router.complete({"model": GROQ,
                         "messages": [{"role": "user", "content": "my health has been bad"}]})
    assert upstream.calls
    assert {call["provider"] for call in upstream.calls} == {"groq"}


@pytest.mark.parametrize("text", [
    "my health status has got worse since the tablets changed",
    "my health test results arrived this morning",
    "my medical tests came back clear",
    "my condition status is worse",
    "my health request was refused",
    "my treatment response was good",
])
def test_personal_status_and_test_phrasing_stays_local_only(cfg, router, upstream, text):
    # Regression guard: status / test(s) / request(s) / response(s) are personal
    # here, so they are deliberately not in TECHNICAL_FOLLOWER.
    groq_only(cfg)
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ, "messages": [{"role": "user", "content": text}]})
    assert e.value.code == "private_provider_required"
    assert upstream.calls == []
