"""Behavioural coverage tests for megacook.vibe.visual_review.

Stubs urllib for the HTTP helper and the CLI's review call; no test talks to
an external network and no real credentials are used.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from megacook.vibe import visual_review as vr
from megacook.vibe.visual_review import ReviewError


# ---------------------------------------------------------------------------
# env file / secrets
# ---------------------------------------------------------------------------

def test_read_env_file_parses_quotes_comments_and_skips_junk(tmp_path):
    env = tmp_path / "env"
    env.write_text(
        "# comment\n"
        "\n"
        "GEMINI_API_KEY=plain-value\n"
        "QUOTED_DOUBLE = \"double value\"\n"
        "QUOTED_SINGLE='single value'\n"
        "NO_EQUALS_LINE\n"
        "EMPTY=\n",
        encoding="utf-8",
    )
    data = vr.read_env_file(env)
    assert data == {
        "GEMINI_API_KEY": "plain-value",
        "QUOTED_DOUBLE": "double value",
        "QUOTED_SINGLE": "single value",
        "EMPTY": "",
    }
    assert vr.read_env_file(tmp_path / "missing-env") == {}


def test_secret_prefers_environment_then_env_file_then_none(tmp_path, monkeypatch):
    env_file = tmp_path / "env"
    env_file.write_text("MEGACOOK_TEST_SECRET=file-value\n", encoding="utf-8")

    monkeypatch.setenv("MEGACOOK_TEST_SECRET", "env-value")
    assert vr._secret("MEGACOOK_TEST_SECRET", env_file=env_file) == "env-value"

    monkeypatch.delenv("MEGACOOK_TEST_SECRET", raising=False)
    assert vr._secret("MEGACOOK_TEST_SECRET", env_file=env_file) == "file-value"
    assert vr._secret("OTHER_SECRET", env_file=env_file) is None


# ---------------------------------------------------------------------------
# _post_chat (HTTP helper)
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, body: bytes, headers: dict | None = None):
        self.body = body
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        if size is None or size < 0:
            return self.body
        return self.body[:size]

    def close(self):
        return None


def _chat_body(content, model="m1"):
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")


def _install_opener(monkeypatch, open_fn):
    """_post_chat builds its own no-proxy/no-redirect opener (issue #302);
    stub build_opener so open_fn plays the role urlopen used to."""
    class _Opener:
        def open(self, req, timeout=None):
            return open_fn(req, timeout=timeout)
    monkeypatch.setattr(urllib.request, "build_opener",
                        lambda *handlers: _Opener())


def test_post_chat_sends_payload_and_returns_served_model(monkeypatch):
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["headers"] = {k.lower(): v for k, v in req.headers.items()}
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse(_chat_body("hello"), {"X-Megacook-Model": "served-model"})

    _install_opener(monkeypatch, fake_urlopen)
    target = {"name": "stub", "model": "m1", "url": "http://127.0.0.1:9/v1/chat/completions",
              "headers": {"X-Megacook-Task": "review"}}
    content, used = vr._post_chat(target, [{"role": "user", "content": "hi"}], 12.5, 99)

    assert content == "hello"
    assert used == "served-model"
    assert captured["url"] == target["url"] and captured["method"] == "POST"
    assert captured["timeout"] == 12.5
    assert captured["headers"]["content-type"] == "application/json"
    assert captured["headers"]["x-megacook-task"] == "review"
    assert captured["payload"] == {"model": "m1", "messages": [{"role": "user", "content": "hi"}],
                                   "max_tokens": 99, "temperature": 0}


def test_post_chat_defaults_model_when_header_absent(monkeypatch):
    _install_opener(monkeypatch,
                    lambda req, timeout=None: FakeResponse(_chat_body("ok")))
    target = {"name": "stub", "model": "m1", "url": "http://127.0.0.1:9/v1/chat/completions"}
    assert vr._post_chat(target, [], 1.0, 10) == ("ok", "m1")


def test_post_chat_error_paths_never_echo_body(monkeypatch):
    target = {"name": "stub", "model": "m1", "url": "http://127.0.0.1:9/v1/chat/completions"}

    def http_error(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {},
                                     FakeResponse(b'{"secret":"do-not-echo"}'))

    _install_opener(monkeypatch, http_error)
    with pytest.raises(ReviewError, match="stub: HTTP 503") as exc:
        vr._post_chat(target, [], 1.0, 10)
    assert "do-not-echo" not in str(exc.value)

    def net_error(req, timeout=None):
        raise urllib.error.URLError("down")

    _install_opener(monkeypatch, net_error)
    with pytest.raises(ReviewError, match="stub: URLError"):
        vr._post_chat(target, [], 1.0, 10)

    def os_error(req, timeout=None):
        raise OSError("socket closed")

    _install_opener(monkeypatch, os_error)
    with pytest.raises(ReviewError, match="stub: OSError"):
        vr._post_chat(target, [], 1.0, 10)

    def bad_value(req, timeout=None):
        raise ValueError("bad request")

    _install_opener(monkeypatch, bad_value)
    with pytest.raises(ReviewError, match="stub: ValueError"):
        vr._post_chat(target, [], 1.0, 10)


@pytest.mark.parametrize("body,needle", [
    (b"not json", "unreadable reply"),
    (b'{"choices": []}', "unreadable reply"),
    (b"{}", "unreadable reply"),
    (b'{"choices": [{"message": {"content": "   "}}]}', "empty reply"),
    (b'{"choices": [{"message": {"content": null}}]}', "empty reply"),
])
def test_post_chat_rejects_unreadable_or_empty_replies(monkeypatch, body, needle):
    _install_opener(monkeypatch,
                    lambda req, timeout=None: FakeResponse(body))
    target = {"name": "stub", "model": "m1", "url": "http://127.0.0.1:9/v1/chat/completions"}
    with pytest.raises(ReviewError, match=needle):
        vr._post_chat(target, [], 1.0, 10)


# ---------------------------------------------------------------------------
# extract_json / validate_review edge cases
# ---------------------------------------------------------------------------

def test_extract_json_empty_and_array_and_prose_before_bad_bracket():
    for empty in ("", "   ", None):
        with pytest.raises(ValueError, match="empty reply"):
            vr.extract_json(empty)
    assert vr.extract_json('[1, 2, 3]') == [1, 2, 3]
    assert vr.extract_json('see [not json] then {"verdict": "PASS"}') == {"verdict": "PASS"}
    assert vr.extract_json('```\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError, match="no JSON object"):
        vr.extract_json("[unterminated")


def _valid_review():
    return {"verdict": "PASS",
            "checks": [{"id": "A1", "check": "heading", "verdict": "pass",
                        "where": "both", "evidence": "seen"}],
            "issues": []}


def test_validate_review_rejects_non_objects_and_oversized_lists():
    assert vr.validate_review(["not", "a", "dict"]) == ["reply must be one JSON object"]
    assert vr.validate_review(None) == ["reply must be one JSON object"]

    obj = _valid_review()
    obj["checks"] = [{"id": f"C{i}", "check": "c", "verdict": "pass",
                      "where": "page", "evidence": "ok"} for i in range(41)]
    errors = vr.validate_review(obj)
    assert any("more than 40 entries" in e for e in errors)

    obj = _valid_review()
    obj["issues"] = [{"severity": "minor", "where": "page", "what": "w"}
                     for _ in range(41)]
    assert any("issues has more than 40 entries" in e for e in vr.validate_review(obj))


def test_validate_review_rejects_malformed_checks_and_issues():
    obj = _valid_review()
    obj["checks"] = ["not-an-object"]
    assert any("checks[0] must be an object" in e for e in vr.validate_review(obj))

    obj = _valid_review()
    obj["checks"][0]["id"] = "   "
    obj["checks"][0]["check"] = ""
    assert any("needs a non-empty 'id' or 'check'" in e for e in vr.validate_review(obj))

    obj = _valid_review()
    obj["checks"][0]["verdict"] = "maybe"
    assert any("checks[0].verdict must be pass, fail or unknown" in e
               for e in vr.validate_review(obj))

    obj = _valid_review()
    obj["issues"] = {"not": "a list"}
    assert any("issues must be a list" in e for e in vr.validate_review(obj))

    obj = _valid_review()
    obj["issues"] = ["not-an-object"]
    assert any("issues[0] must be an object" in e for e in vr.validate_review(obj))

    obj = _valid_review()
    obj["issues"] = [{"severity": "major", "where": "everywhere", "what": "clipped"}]
    assert any("issues[0].where must be one of" in e for e in vr.validate_review(obj))


# ---------------------------------------------------------------------------
# evidence_text formatting branches
# ---------------------------------------------------------------------------

def test_evidence_text_covers_empty_flow_and_all_structure_kinds():
    report = {
        "url": "http://127.0.0.1:8000/",
        "viewports": {"desktop": {"width": 1280, "height": 800}},
        "console_errors": [
            {"viewport": "desktop", "at": "load", "text": "boom"},
            {"where": "mobile", "at": "click", "text": "boom"},
            {"viewport": "desktop", "at": "load", "text": "zap"},
        ],
        "page_errors": [{"viewport": "mobile", "at": "flow", "text": "TypeError: x"}],
        "failed_requests": [{"viewport": "mobile", "url": "http://x/a.js", "status": 404},
                            {"viewport": "desktop", "url": "http://x/b.css",
                             "failure": "net::ERR_FAILED"}],
        "issues": [],
        "structure": {
            "mobile": {
                "headings": [{"tag": "h1", "text": "Split"}],
                "controls": [{"tag": "button", "text": "Add"}, {"tag": "input", "name": "q"}],
                "document": {"horizontal_overflow": True, "scrollWidth": 480},
                "viewport": {"width": 390},
                "text": "Split the bill  extra",
                "clipped": [{"text": "$30", "path": "span#total",
                             "scrollWidth": 50, "clientWidth": 37}],
                "offscreen": [{"text": "Help", "path": "a.help"}],
                "covered": [{"text": "Add", "path": "button#add", "by": "div.banner"}],
                "low_contrast": [{"text": "Ben", "path": "span#ben",
                                  "ratio": 1.2, "min_ratio": 4.5}],
            }
        },
    }
    text = vr.evidence_text(report)
    assert "Main flow: no flow steps were run" in text
    assert "Console errors (2 distinct):" in text
    assert text.count("boom") == 1 and "zap" in text
    assert "Uncaught page errors (1):" in text and "TypeError: x" in text
    assert "Failed requests (2):" in text and "404" in text and "net::ERR_FAILED" in text
    assert "Deterministic layout/flow issues (0):" in text and "  none" in text
    assert "headings: h1: Split" in text
    assert "controls: button[Add]; input[q]" in text
    assert "horizontal_overflow: True (scrollWidth 480 vs viewport 390)" in text
    assert "clipped text: '$30' (span#total) scroll 50>box 37" in text
    assert "offscreen elements: 'Help' (a.help)" in text
    assert "covered controls: 'Add' (button#add) by div.banner" in text
    assert "low-contrast text: 'Ben' (span#ben) ratio 1.2:1 < 4.5:1" in text


# ---------------------------------------------------------------------------
# review orchestration: invalid JSON reply, no screenshots, default target
# ---------------------------------------------------------------------------

VISION_TARGET = {"name": "stub-vision", "via": "stub",
                 "url": "http://127.0.0.1:9/v1/chat/completions", "model": "vm"}
TEXT_TARGET = {"name": "stub-text", "via": "stub",
               "url": "http://127.0.0.1:9/v1/chat/completions", "model": "tm"}


def _tiny_report(tmp_path, with_shots=True):
    shots = {}
    if with_shots:
        for name in ("desktop", "mobile", "desktop_after", "mobile_after"):
            p = tmp_path / f"{name}.png"
            p.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            shots[name] = str(p)
    return {"url": "http://127.0.0.1:8000/", "viewports": {}, "screenshots": shots,
            "flow": {}, "console_errors": [], "page_errors": [], "failed_requests": [],
            "structure": {}, "issues": [], "deterministic_verdict": "PASS"}


def test_review_invalid_json_reply_gets_repaired(tmp_path, monkeypatch):
    calls = []
    replies = ["this is not json at all", json.dumps(_valid_review())]

    def fake_post(target, messages, timeout, max_tokens):
        calls.append(messages)
        return replies.pop(0), target["model"]

    monkeypatch.setattr(vr, "_post_chat", fake_post)
    report = _tiny_report(tmp_path)
    result = vr.review(report, "A1 heading", vision_targets=[VISION_TARGET],
                       text_targets=[TEXT_TARGET])
    assert result["verdict"] == "PASS" and result["mode"] == "vision"
    assert len(calls) == 2
    assert "not valid JSON" in result["attempts"][0]["error"]
    assert result["attempts"][0]["ok"] is False and result["attempts"][1]["ok"] is True
    repair_text = calls[1][1]["content"][0]["text"]
    assert "previous reply was REJECTED" in repair_text
    assert "reply was not valid JSON" in repair_text


def test_review_without_readable_screenshots_falls_back_to_structure(tmp_path, monkeypatch):
    report = _tiny_report(tmp_path, with_shots=False)
    report["screenshots"] = {"desktop": str(tmp_path / "missing.png")}
    seen = []
    structure_reply = {"verdict": "UNVERIFIED",
                       "checks": [{"id": "A1", "check": "h", "verdict": "unknown",
                                   "where": "n/a", "evidence": "requires vision"}],
                       "issues": []}

    def fake_post(target, messages, timeout, max_tokens):
        seen.append(target["name"])
        return json.dumps(structure_reply), target["model"]

    monkeypatch.setattr(vr, "_post_chat", fake_post)
    result = vr.review(report, "A1 heading", vision_targets=[VISION_TARGET],
                       text_targets=[TEXT_TARGET])
    assert seen == ["stub-text"]
    assert result["mode"] == "structure" and result["vision"] is False
    assert result["vision_error"] == "report has no readable screenshots"


def test_review_builds_default_text_target_when_none_supplied(tmp_path, monkeypatch):
    report = _tiny_report(tmp_path)
    captured = {}
    structure_reply = {"verdict": "UNVERIFIED",
                       "checks": [{"id": "A1", "check": "h", "verdict": "unknown",
                                   "where": "n/a", "evidence": "requires vision"}],
                       "issues": []}

    def fake_post(target, messages, timeout, max_tokens):
        captured.update(target)
        return json.dumps(structure_reply), "auto-served"

    monkeypatch.setattr(vr, "_post_chat", fake_post)
    result = vr.review(report, "A1 heading", allow_vision=False,
                       router_url="http://127.0.0.1:9/")
    assert captured == {"name": "router:auto", "via": "router",
                        "url": "http://127.0.0.1:9/v1/chat/completions",
                        "model": "auto", "headers": {"X-Megacook-Task": "review"}}
    assert result["mode"] == "structure" and result["vision"] is False
    assert result["vision_error"] is None
    assert result["target"] == "router:auto" and result["model"] == "auto-served"
    assert result["verdict"] == "UNVERIFIED"


# ---------------------------------------------------------------------------
# summary_markdown capture-only and machine-proved defects
# ---------------------------------------------------------------------------

def test_summary_markdown_without_review_lists_machine_defects_and_empty_shots():
    report = {
        "url": "http://127.0.0.1:8000/",
        "flow": {},
        "console_errors": [], "page_errors": [],
        "screenshots": {},
        "issues": [{"severity": "major", "where": "mobile", "kind": "text_clipped",
                    "detail": "text '$30' clipped"}],
        "deterministic_verdict": "FAIL",
    }
    md = vr.summary_markdown(report)
    assert "### SEE result: FAIL (capture-only)" in md
    assert "| desktop | — | — |" in md
    assert "Machine-proved defects:" in md
    assert "- [major] mobile: text '$30' clipped" in md


# ---------------------------------------------------------------------------
# CLI main
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("verdict,rc", [("PASS", 0), ("FAIL", 1), ("UNVERIFIED", 2)])
def test_main_writes_review_and_maps_exit_codes(tmp_path, capsys, monkeypatch,
                                                 verdict, rc):
    report_path = tmp_path / "see-report.json"
    spec_path = tmp_path / "spec.md"
    report_path.write_text(json.dumps({"issues": []}), encoding="utf-8")
    spec_path.write_text("A1 heading shown\n", encoding="utf-8")
    out_path = tmp_path / "out.json"
    calls = []

    def fake_review(report, spec_text, **kwargs):
        calls.append((report, spec_text, kwargs))
        return {"verdict": verdict, "mode": "vision", "model": "m", "target": "t",
                "issues": [] if verdict != "FAIL" else [
                    {"severity": "major", "where": "mobile", "what": "clipped"}],
                "checks": []}

    monkeypatch.setattr(vr, "review", fake_review)
    rc_out = vr.main(["--report", str(report_path), "--spec", str(spec_path),
                      "--out", str(out_path), "--json", "--allow-direct-gemini",
                      "--router-url", "http://127.0.0.1:9"])
    assert rc_out == rc
    assert len(calls) == 1
    assert calls[0][2]["allow_vision"] is True
    assert calls[0][2]["allow_direct_gemini"] is True
    assert calls[0][2]["router_url"] == "http://127.0.0.1:9"
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["verdict"] == verdict
    assert json.loads(capsys.readouterr().out)["verdict"] == verdict


def test_main_no_vision_flag_and_prose_output_with_default_out(tmp_path, capsys,
                                                               monkeypatch):
    report_path = tmp_path / "see-report.json"
    spec_path = tmp_path / "spec.md"
    report_path.write_text(json.dumps({"issues": []}), encoding="utf-8")
    spec_path.write_text("A1 heading shown\n", encoding="utf-8")
    captured = {}

    def fake_review(report, spec_text, **kwargs):
        captured.update(kwargs)
        return {"verdict": "FAIL", "mode": "structure", "model": "m",
                "issues": [{"severity": "major", "where": "mobile", "what": "clipped"}]}

    monkeypatch.setattr(vr, "review", fake_review)
    assert vr.main(["--report", str(report_path), "--spec", str(spec_path),
                    "--no-vision"]) == 1
    assert captured["allow_vision"] is False
    out = capsys.readouterr().out
    assert "REVIEW FAIL (structure, m)" in out
    assert "  - [major] mobile: clipped" in out
    default_out = report_path.with_name("see-review.json")
    assert json.loads(default_out.read_text(encoding="utf-8"))["verdict"] == "FAIL"


def test_main_reports_review_error_after_reading_valid_inputs(tmp_path, capsys,
                                                              monkeypatch):
    report_path = tmp_path / "see-report.json"
    spec_path = tmp_path / "spec.md"
    report_path.write_text(json.dumps({"issues": []}), encoding="utf-8")
    spec_path.write_text("A1 shown\n", encoding="utf-8")

    def raise_error(*a, **kw):
        raise ReviewError("no reviewer")

    monkeypatch.setattr(vr, "review", raise_error)
    assert vr.main(["--report", str(report_path), "--spec", str(spec_path)]) == 2
    assert "REVIEW ERROR: no reviewer" in capsys.readouterr().err
