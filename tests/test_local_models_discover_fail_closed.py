"""#362: local_models discovery must fail closed on hostile loopback replies.

A buggy or squatting process on a loopback port must not crash discovery,
inject terminal escapes through model ids the CLI prints raw, hide a
cloud-backed model behind duplicate JSON keys, or return unbounded rows.
"""
import http.client
import json

import pytest

from megacook import local_models as lm
from megacook.local_models import discover, proposed_snippet, validate_model_id

URL = "http://127.0.0.1:11434/v1"


class _Resp:
    status = 200

    def __init__(self, body):
        self.body = body

    def read(self, n=-1):
        return self.body if n < 0 else self.body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _TruncatedResp(_Resp):
    def read(self, n=-1):
        raise http.client.IncompleteRead(b"partial")


def _serve(monkeypatch, body):
    resp = body if isinstance(body, _Resp) else _Resp(body)

    class _Opener:
        def open(self, req, timeout=None):
            return resp

    monkeypatch.setattr(lm.urllib.request, "build_opener",
                        lambda *a, **k: _Opener())


def _body(models):
    return json.dumps({"data": [{"id": m} for m in models]}).encode()


@pytest.mark.parametrize("mid", [
    "a\x00b", "a\x1b[31mb", "a\x7fb", "a\x85b", "a\ud800b", "x" * 257,
])
def test_validate_model_id_rejects_control_surrogate_and_huge(mid):
    with pytest.raises(ValueError):
        validate_model_id(mid)


def test_validate_model_id_still_accepts_ordinary_ids():
    for mid in ("llama3.1:8b", "qwen2.5-coder:32b", "modèle-7b", "x" * 256):
        assert validate_model_id(mid) == mid


@pytest.mark.parametrize("timeout", [
    float("nan"), float("inf"), float("-inf"), 0, -1, 30.1, 10 ** 9,
    "1", True, None,
])
def test_discover_rejects_bad_timeout_before_any_socket(monkeypatch, timeout):
    def _boom(*a, **k):
        raise AssertionError("opener built despite invalid timeout")

    monkeypatch.setattr(lm.urllib.request, "build_opener", _boom)
    with pytest.raises(ValueError):
        discover([URL], timeout=timeout)


@pytest.mark.parametrize("endpoints", [
    URL, None, 123, [URL] * 33,
])
def test_discover_rejects_bad_endpoint_collections(monkeypatch, endpoints):
    def _boom(*a, **k):
        raise AssertionError("opener built despite invalid endpoints")

    monkeypatch.setattr(lm.urllib.request, "build_opener", _boom)
    with pytest.raises(ValueError):
        discover(endpoints, timeout=1)


def test_discover_dedupes_endpoints(monkeypatch):
    _serve(monkeypatch, _body(["m1"]))
    assert discover([URL, URL], timeout=1) == [
        {"url": URL, "models": ["m1"], "rejected_cloud_models": []}]


@pytest.mark.parametrize("body", [
    b'{"data":' + b"[" * 10000 + b"]" * 10000 + b"}",          # deep nesting
    b'{"data":[{"id":"evil-cloud"}],"data":[{"id":"good"}]}',  # duplicate keys
    b'{"data":[{"id":"a"},{"id":"a","id":"b"}]}',              # duplicate row keys
    b'{"data":[{"id":"a"}],"x":NaN}',                          # non-finite const
    b'{"data":[{"id":"a"}],"x":Infinity}',
    b"not json",
])
def test_discover_hostile_body_makes_endpoint_absent(monkeypatch, body):
    _serve(monkeypatch, body)
    assert discover([URL], timeout=1) == []


def test_discover_truncated_body_makes_endpoint_absent(monkeypatch):
    _serve(monkeypatch, _TruncatedResp(b""))
    assert discover([URL], timeout=1) == []


def test_discover_filters_unsafe_ids_and_dedupes(monkeypatch):
    _serve(monkeypatch, _body([
        "llama3.1:8b", "llama3.1:8b",          # duplicate -> once
        "gpt-oss:120b-cloud",                   # cloud -> rejected list
        "evil\x1b[31m-cloud",                   # control cloud -> dropped
        "a\x00b", "a\ud800b", "x" * 5000,       # unsafe -> dropped
        "qwen2.5:7b",
    ]))
    assert discover([URL], timeout=1) == [{
        "url": URL,
        "models": ["llama3.1:8b", "qwen2.5:7b"],
        "rejected_cloud_models": ["gpt-oss:120b-cloud"],
    }]


def test_discover_over_cap_model_rows_is_malformed(monkeypatch):
    _serve(monkeypatch, _body([f"m{i}" for i in range(513)]))
    assert discover([URL], timeout=1) == []


def test_discover_at_cap_model_rows_ok(monkeypatch):
    _serve(monkeypatch, _body([f"m{i}" for i in range(512)]))
    (result,) = discover([URL], timeout=1)
    assert len(result["models"]) == 512


def test_proposed_snippet_never_emits_refused_ids():
    snippet = proposed_snippet([{
        "url": URL,
        "models": ["good:7b", "a\x1b[31mb", "a\ud800b", "x" * 5000,
                   "gpt-oss:120b-cloud", "good:7b"],
        "rejected_cloud_models": [],
    }])
    assert "good:7b" in snippet
    assert snippet.count("good:7b") == 1
    assert "\\u001b" not in snippet and "120b-cloud" not in snippet
    assert "x" * 300 not in snippet
