"""Behavioural coverage for megacook.vibe.client: routing, HTTP client, JSON repair loop."""
import json
import urllib.error

import pytest

from megacook.vibe import client as client_mod
from megacook.vibe.client import (
    RouterClient,
    VibeError,
    _call_model,
    ask_json,
    extract_json,
    stage_candidates,
)


def _cfg(*models):
    return {"providers": {"p": {"enabled": True, "models": list(models)}}}


class _Resp:
    def __init__(self, body, model=None):
        self._raw = body if isinstance(body, bytes) else body.encode("utf-8")
        self._pos = 0
        self.headers = {}
        if model is not None:
            self.headers["X-Megacook-Model"] = model

    def read(self, size=-1):
        # Offset-aware like a real response: the client reads in chunks
        # under a total deadline until EOF.
        if size is None or size < 0:
            size = len(self._raw) - self._pos
        chunk = self._raw[self._pos:self._pos + size]
        self._pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _install_opener(monkeypatch, open_fn):
    """RouterClient builds its own no-proxy/no-redirect opener; stub
    build_opener so open_fn plays the role urlopen used to."""
    class _Opener:
        def open(self, req, timeout=None):
            return open_fn(req, timeout=timeout)
    monkeypatch.setattr(client_mod.urllib.request, "build_opener",
                        lambda *handlers: _Opener())


def test_stage_candidates_unknown_stage_raises():
    with pytest.raises(VibeError, match="unknown vibe stage: nope"):
        stage_candidates("nope", _cfg({"id": "m", "free": True}))


def test_router_complete_sends_max_tokens_and_returns_served_model(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data.decode("utf-8"))
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        seen["timeout"] = timeout
        return _Resp(
            json.dumps({"choices": [{"message": {"content": "  hi  "}, "finish_reason": "stop"}]}),
            model="served-model",
        )

    _install_opener(monkeypatch, fake_urlopen)
    text, used = RouterClient("http://router.test/", timeout=12, max_tokens=321).complete(
        "spec", "p/m", [{"role": "user", "content": "x"}], "task-1")
    assert text == "  hi  " and used == "served-model"
    assert seen["url"] == "http://router.test/v1/chat/completions"
    assert seen["body"] == {"model": "p/m", "messages": [{"role": "user", "content": "x"}],
                            "max_tokens": 321}
    assert seen["timeout"] == 12
    assert seen["headers"]["x-megacook-task"] == "spec"
    assert seen["headers"]["x-megacook-task-id"] == "task-1"


def test_router_complete_falls_back_to_requested_model_without_header(monkeypatch):
    def fake_urlopen(req, timeout=None):
        return _Resp(json.dumps(
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}))

    _install_opener(monkeypatch, fake_urlopen)
    text, used = RouterClient("http://router.test").complete("dag", "p/m", [], "t")
    assert text == "ok" and used == "p/m"


def test_router_complete_http_error_is_sanitised(monkeypatch):
    def boom(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)

    _install_opener(monkeypatch, boom)
    with pytest.raises(VibeError, match="router HTTP 429 for spec") as exc:
        RouterClient().complete("spec", "p/m", [], "t")
    assert "Too Many Requests" not in str(exc.value)


@pytest.mark.parametrize("exc", [
    urllib.error.URLError("down"),
    OSError("connection reset"),
    ValueError("bad url"),
])
def test_router_complete_transport_errors_are_see_errors(monkeypatch, exc):
    def boom(req, timeout=None):
        raise exc

    _install_opener(monkeypatch, boom)
    with pytest.raises(VibeError,
                       match=f"router unreachable for spec: {type(exc).__name__}"):
        RouterClient().complete("spec", "p/m", [], "t")


@pytest.mark.parametrize("raw", [
    b"not json",
    b'{"choices": []}',
    b'{"choices": [{"message": {}}]}',
])
def test_router_complete_unreadable_reply_raises(monkeypatch, raw):
    _install_opener(monkeypatch, lambda req, timeout=None: _Resp(raw))
    with pytest.raises(VibeError, match="router gave an unreadable reply for spec"):
        RouterClient().complete("spec", "p/m", [], "t")


@pytest.mark.parametrize("content", ["", "   ", None])
def test_router_complete_empty_reply_raises(monkeypatch, content):
    body = json.dumps({"choices": [{"message": {"content": content},
                                    "finish_reason": "stop"}]})
    _install_opener(monkeypatch, lambda req, timeout=None: _Resp(body))
    with pytest.raises(VibeError, match="router gave an empty reply for spec"):
        RouterClient().complete("spec", "p/m", [], "t")


def test_extract_json_rejects_empty_and_brace_free_text():
    for text in ("", "   ", None):
        with pytest.raises(ValueError, match="empty reply"):
            extract_json(text)
    with pytest.raises(ValueError, match="no complete JSON object"):
        extract_json("```json\nno json here\n```\nstill none")
    assert extract_json('prefix {"a": 1}') == {"a": 1}


def test_call_model_empty_reply_falls_through_and_defaults_model_name():
    calls = []

    class Client:
        def __init__(self):
            self.n = 0

        def complete(self, stage, model, messages, task_id):
            self.n += 1
            if self.n == 1:
                return "   ", ""
            return '{"ok": true}', ""

    text, used, err = _call_model("spec", Client(), ["p/a", "p/b"], [], "t", calls)
    assert text == '{"ok": true}' and used == "p/b" and err is None
    assert calls[0] == {"stage": "spec", "model": "p/a", "ok": False,
                        "seconds": calls[0]["seconds"], "error": "empty"}
    assert calls[1]["ok"] is True and calls[1]["chars"] == len(text)


def test_call_model_all_fail_and_no_candidates():
    class Boom:
        def complete(self, *args):
            raise VibeError("router HTTP 500 for spec")

    calls = []
    text, used, err = _call_model("spec", Boom(), ["p/a", "p/b"], [], "t", calls)
    assert text is None and used is None
    assert err == "no free model answered for spec: VibeError: router HTTP 500 for spec"
    assert [c["ok"] for c in calls] == [False, False]
    assert [c["error"] for c in calls] == ["VibeError", "VibeError"]

    calls2 = []
    text2, used2, err2 = _call_model("spec", Boom(), [], [], "t", calls2)
    assert (text2, used2) == (None, None)
    assert err2 == "no free model answered for spec: no candidates"
    assert calls2 == []


def test_ask_json_no_model_answered_raises():
    class Boom:
        def complete(self, *args):
            raise VibeError("router unreachable for spec: URLError")

    calls = []
    with pytest.raises(
            VibeError,
            match="spec: no free model answered for spec: VibeError: router unreachable"):
        ask_json("spec", Boom(), _cfg({"id": "m", "free": True}),
                 lambda repair: [], lambda obj: [], calls=calls, task_id="t")
    assert calls and calls[0]["ok"] is False


def test_ask_json_invalid_json_triggers_repair_round():
    repairs = []
    replies = iter(["not json at all", '{"ok": true}'])

    class Client:
        def complete(self, stage, model, messages, task_id):
            return next(replies), "p/m"

    calls = []
    obj, used = ask_json(
        "spec", Client(), _cfg({"id": "m", "free": True}),
        lambda repair: repairs.append(repair) or [],
        lambda obj: [] if obj.get("ok") else ["bad"],
        calls=calls, task_id="t", max_rounds=2)
    assert obj == {"ok": True} and used == "p/m"
    assert repairs[0] is None
    assert "REJECTED" in repairs[1] and "reply was not valid JSON" in repairs[1]
    assert [c["ok"] for c in calls] == [True, True]


def test_ask_json_invalid_json_after_max_rounds_raises():
    class Client:
        def complete(self, stage, model, messages, task_id):
            return "still not json", "p/m"

    with pytest.raises(VibeError, match="failed validation after 1 round") as exc:
        ask_json("spec", Client(), _cfg({"id": "m", "free": True}),
                 lambda repair: [], lambda obj: [], calls=[], task_id="t", max_rounds=1)
    assert "reply was not valid JSON" in str(exc.value)
