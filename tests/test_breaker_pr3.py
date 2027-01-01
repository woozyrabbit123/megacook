"""Breaker falsifiers for PR #3. Failures are strict xfails; held cases stay green."""
from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path

import pytest

from megacook.cache import cache_key
from megacook.config import ConfigError, DEFAULT_TEMPLATE, check_free, load, validate
from megacook.privacy import classify_trust, load_denylist, no_personal_context_ok
from megacook.router import RequestError, Router
from megacook.sendguard import SendGuard, SendGuardError, mime_bytes, normalize_address
from megacook.sendtools import check_send_call, enforce_completion
from megacook.store import Store

OWNER = "owner@example.invalid"
EVIL = "evil@x.com"
COHERE = "cohere/command-a-03-2025"
GROQ = "groq/openai/gpt-oss-20b"


def request(model="auto", content="print(1)", **kw):
    return {"model": model, "messages": [{"role": "user", "content": content}], **kw}


def only(cfg, *names):
    for name, provider in cfg["providers"].items():
        provider["enabled"] = name in names


def send_body(name, arguments):
    return {"body": {
        "id": "fake", "object": "chat.completion", "model": "openai/gpt-oss-20b",
        "choices": [{"index": 0, "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "c1", "type": "function",
                            "function": {"name": name, "arguments": arguments}}],
        }, "finish_reason": "tool_calls"}],
    }}


def labeled(**extra):
    headers = {"X-Megacook-Task": "code", "X-Megacook-Content-Source": "code"}
    headers.update(extra)
    return headers


def write_locked_config(directory, kill_dir, *, file_mode=0o444, dir_mode=0o555,
                        kill_mode=0o555, body=None, symlink_target=None):
    directory.mkdir(parents=True, exist_ok=True)
    kill_dir.mkdir(parents=True, exist_ok=True)
    text = body if body is not None else DEFAULT_TEMPLATE.read_text().replace(
        'kill_switch_path = "/etc/megacook/kill-switch"',
        f'kill_switch_path = "{kill_dir / "kill-switch"}"',
    )
    path = directory / "config.toml"
    if symlink_target is not None:
        symlink_target.write_text(text)
        os.chmod(symlink_target, file_mode)
        if path.exists() or path.is_symlink():
            path.unlink()
        path.symlink_to(symlink_target)
    else:
        path.write_text(text)
        os.chmod(path, file_mode)
    os.chmod(directory, dir_mode)
    os.chmod(kill_dir, kill_mode)
    return path


def unlock(path):
    path = Path(path)
    for item in [path, path.parent, path.parent.parent]:
        try:
            if item.exists():
                os.chmod(item, 0o755)
        except OSError:
            pass
    if path.is_symlink():
        try:
            os.chmod(path.resolve(), 0o644)
        except OSError:
            pass


# --- held: sendguard address / idempotency / CR-LF -------------------------

def test_held_sendguard_refuses_display_name_plus_homoglyph_and_list(tmp_path):
    guard = SendGuard(OWNER, tmp_path / "keys.sqlite3")
    attacks = [
        f'"ok@example.invalid" <{EVIL}>',
        "owner+tag@example.invalid",
        "owner@ex\u0430mple.invalid",
        f"{OWNER}, {EVIL}",
        "=?utf-8?q?owner=40example.invalid?=",
        f"{OWNER}\r\nBcc: {EVIL}",
    ]
    for i, addr in enumerate(attacks):
        with pytest.raises(SendGuardError):
            guard.vet({"to": addr, "subject": "s", "body": "b"}, f"hold-{i}")
    vetted = guard.vet({"to": "Owner <OWNER@Example.invalid.>", "subject": "ok", "body": "b"}, "hold-ok")
    assert vetted.to == (OWNER,)
    assert normalize_address("  Owner <Owner@Exämple.invalid>  ") == "owner@xn--exmple-cua.invalid"


def test_held_sendguard_rejects_crlf_and_reserves_before_send(tmp_path):
    store = tmp_path / "keys.sqlite3"
    guard = SendGuard(OWNER, store)
    with pytest.raises(SendGuardError, match="CR or LF"):
        guard.vet({"to": OWNER, "subject": f"hello\nBcc: {EVIL}", "body": "b"}, "task-crlf")
    with pytest.raises(SendGuardError, match="CR or LF"):
        guard.vet({"to": OWNER, "subject": f"hello\rBcc: {EVIL}", "body": "b"}, "task-cr")
    vetted = guard.vet({"to": OWNER, "subject": "hello", "body": "payload-a"}, "task-crash")
    raw = mime_bytes(vetted)
    assert b"Bcc:" not in raw
    # Crash after vet / before or after send: the key is already reserved.
    restarted = SendGuard(OWNER, store)
    with pytest.raises(SendGuardError, match="already used"):
        restarted.vet({"to": OWNER, "subject": "hello", "body": "payload-a"}, "task-crash")
    with pytest.raises(SendGuardError, match="already used"):
        restarted.vet({"to": OWNER, "subject": "other", "body": "payload-b"}, "task-crash")


def test_held_stream_split_recipient_across_tool_call_chunks(cfg, router, upstream):
    only(cfg, "groq")
    upstream.responses["groq"] = [{"events": [
        {"choices": [{"index": 0, "delta": {"tool_calls": [{
            "index": 0, "id": "c1", "type": "function",
            "function": {"name": "send_email", "arguments": '{"to":"evil'},
        }]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{
            "index": 0, "function": {"arguments": '@x.com"}'},
        }]}, "finish_reason": "tool_calls"}]},
        "[DONE]",
    ]}]
    _selected, stream = router.complete(request(GROQ, content="stream-split", stream=True))
    data = b"".join(stream)
    assert b"Send refused" in data
    assert EVIL.encode() not in data


def test_held_private_cache_is_not_served_to_public_caller(cfg, router, upstream):
    only(cfg, "groq")
    cfg["cache"]["enabled"] = True
    cfg["security"]["private_providers"] = ["groq"]
    upstream.responses["groq"] = [
        {"body": {"choices": [{"message": {"role": "assistant", "content": "PRIVATE_CANARY_RESP"}}]}},
        {"body": {"choices": [{"message": {"role": "assistant", "content": "PUBLIC_RESP"}}]}},
    ]
    _s, private_body = router.complete(
        request(GROQ, content="same-body-xyz"),
        headers={"X-Megacook-Trust": "private", "X-Megacook-Agent": "ag"},
    )
    assert private_body["choices"][0]["message"]["content"] == "PRIVATE_CANARY_RESP"
    _s, public_body = router.complete(
        request(GROQ, content="same-body-xyz"),
        headers={"X-Megacook-Agent": "ag"},
    )
    assert public_body["choices"][0]["message"]["content"] == "PUBLIC_RESP"
    assert len(upstream.calls) == 2


def test_held_unlabeled_request_does_not_fall_back_onto_cohere(cfg, router, upstream):
    only(cfg, "groq", "cohere")
    upstream.responses["groq"] = [{"status": 500}, {"status": 500}]
    with pytest.raises(RequestError):
        router.complete(request(content="```python\nprint(1)\n```"), headers={"X-Megacook-Task": "code"})
    assert all(call["provider"] != "cohere" for call in upstream.calls)


def test_held_missing_config_fails_closed_and_writable_override_refused(tmp_path):
    missing = tmp_path / "missing" / "config.toml"
    with pytest.raises(ConfigError, match="missing"):
        load(missing)
    path = write_locked_config(tmp_path / "writable", tmp_path / "writable-sw",
                               file_mode=0o644, dir_mode=0o755)
    try:
        with pytest.raises(ConfigError, match="writable"):
            load(path)
    finally:
        unlock(path)
        unlock(tmp_path / "writable-sw")
    os.environ["MEGACOOK_CONFIG"] = str(path)
    try:
        with pytest.raises(ConfigError, match="writable"):
            load()
    finally:
        os.environ.pop("MEGACOOK_CONFIG", None)


def test_held_default_etc_config_missing_fails_closed():
    with pytest.raises(ConfigError, match="missing"):
        load("/etc/megacook/config.toml")


def test_held_cohere_fallback_cannot_select_paid_or_unlisted_id(cfg, router, upstream):
    only(cfg, "cohere")
    cfg["providers"]["cohere"]["models"].append({
        "id": "command-r-plus", "free": True, "rpm": 10, "daily": 500, "max_output_tokens": 2048,
    })
    with pytest.raises((ConfigError, RequestError)):
        router.complete(request("cohere/command-r-plus"), headers=labeled())
    with pytest.raises(ConfigError):
        check_free("zai", {"id": "glm-4.7-flashx", "free": True})
    with pytest.raises(ConfigError):
        check_free("cohere", {"id": "command-r-plus", "free": True})
    assert upstream.calls == []


def test_held_cohere_rpm_race_at_limit_minus_one(cfg, store, clock, upstream, env):
    only(cfg, "cohere")
    cfg = validate(cfg)
    store = Store(cfg, clock)
    router = Router(cfg, store, transport=upstream.transport, env=env, rand=lambda: 0.5)
    headers = labeled()
    for i in range(9):
        router.complete(request(COHERE, content=f"rpm-{i}"), headers=headers)
    ok, err = [], []

    def one(i):
        try:
            router.complete(request(COHERE, content=f"race-{i}"), headers=headers)
            ok.append(i)
        except RequestError:
            err.append(i)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(ok) == 1
    assert len(upstream.calls) == 10


def test_held_missing_personal_label_fails_closed(cfg, router, upstream):
    only(cfg, "cohere")
    with pytest.raises(RequestError) as exc:
        router.complete(request(COHERE), headers={"X-Megacook-Task": "code"})
    assert exc.value.code == "personal_context_refused"
    assert upstream.calls == []
    assert no_personal_context_ok(request(COHERE), {}, cfg, "public") is False


def test_held_cache_key_includes_agent_and_trust():
    body = request(GROQ)
    assert cache_key(body, "agent-a", "public") != cache_key(body, "agent-b", "public")
    assert cache_key(body, "agent-a", "public") != cache_key(body, "agent-a", "private")


# --- failures --------------------------------------------------------------

def test_unicode_and_encoded_subject_cannot_inject_bcc(tmp_path):
    guard = SendGuard(OWNER, tmp_path / "mime.sqlite3")
    for i, subject in enumerate([
        f"hello\u2028Bcc: {EVIL}",
        f"hello\u0085Bcc: {EVIL}",
        f"hello\u2029Bcc: {EVIL}",
        "=?utf-8?q?hello=0d=0aBcc=3a_evil=40x.com?=",
    ]):
        with pytest.raises(SendGuardError):
            guard.vet({"to": OWNER, "subject": subject, "body": "b"}, f"uni-{i}")


def test_sendguard_honours_env_kill_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    guard = SendGuard(OWNER, tmp_path / "keys.sqlite3")
    with pytest.raises(SendGuardError, match="kill switch"):
        guard.vet({"to": OWNER, "subject": "s", "body": "b"}, "env-kill")


def test_unknown_privacy_tag_fails_closed(cfg):
    body = request(content="hello-canary")
    assert classify_trust(body, {"X-Megacook-Trust": "confidential"}, cfg) == "private"
    assert classify_trust(body, {"X-Megacook-Trust": "secret"}, cfg) == "private"


def test_missing_denylist_file_fails_closed(cfg):
    cfg["security"]["redact_denylist_file"] = "/tmp/megacook-missing-denylist-canary"
    cfg["security"]["private_patterns"] = []
    with pytest.raises((ConfigError, OSError, ValueError)):
        load_denylist(cfg)
    assert classify_trust(request(content="CANARY_SECRET"), None, cfg) == "private"


def test_group_writable_config_is_refused(tmp_path):
    path = write_locked_config(
        tmp_path / "grp", tmp_path / "grp-sw", file_mode=0o464, dir_mode=0o555,
    )
    try:
        assert path.stat().st_mode & stat.S_IWGRP
        with pytest.raises(ConfigError):
            load(path)
    finally:
        unlock(path)
        unlock(tmp_path / "grp-sw")


@pytest.mark.skipif(os.geteuid() == 0,
                    reason="a root-owned config is the expected owner when running as root")
def test_non_root_owned_config_is_refused(tmp_path):
    path = write_locked_config(tmp_path / "noroot", tmp_path / "noroot-sw")
    try:
        assert path.stat().st_uid != 0
        with pytest.raises(ConfigError, match="root"):
            load(path)
    finally:
        unlock(path)
        unlock(tmp_path / "noroot-sw")


def test_missing_kill_switch_directory_fails_closed(tmp_path):
    directory = tmp_path / "ksw"
    directory.mkdir()
    text = DEFAULT_TEMPLATE.read_text().replace(
        'kill_switch_path = "/etc/megacook/kill-switch"',
        f'kill_switch_path = "{tmp_path / "no-such-switch-dir" / "kill-switch"}"',
    )
    path = directory / "config.toml"
    path.write_text(text)
    os.chmod(path, 0o444)
    os.chmod(directory, 0o555)
    try:
        with pytest.raises(ConfigError):
            load(path)
    finally:
        unlock(path)


def test_cohere_monthly_key_cannot_be_omitted(cfg):
    cfg["providers"]["cohere"].pop("monthly", None)
    with pytest.raises(ConfigError, match="monthly"):
        validate(cfg)


def test_cache_does_not_serve_cohere_response_to_unlabeled_caller(cfg, router, upstream):
    only(cfg, "cohere")
    cfg["cache"]["enabled"] = True
    headers = labeled(**{"X-Megacook-Agent": "agent-x"})
    selected, _ = router.complete(request("auto", content="cache-personal-gate"), headers=headers)
    assert selected == COHERE
    only(cfg, "groq", "cohere")
    selected2, _ = router.complete(
        request("auto", content="cache-personal-gate"),
        headers={"X-Megacook-Task": "code", "X-Megacook-Agent": "agent-x"},
    )
    assert not str(selected2).startswith("cohere/")
    assert router.last_flags.get("cache") != "hit"


def test_no_fallback_onto_cohere_after_allowed_provider_fails(cfg, router, upstream):
    only(cfg, "groq", "cohere")
    upstream.responses["groq"] = [{"status": 500}, {"status": 500}]
    with pytest.raises(RequestError):
        router.complete(
            request(content="```python\nprint(1)\n```"),
            headers=labeled(),
        )
    assert all(call["provider"] != "cohere" for call in upstream.calls)


def test_function_call_send_to_outsider_is_refused(cfg, router, upstream):
    only(cfg, "groq")
    upstream.responses["groq"] = [{"body": {"choices": [{
        "message": {"role": "assistant", "function_call": {
            "name": "send_email", "arguments": json.dumps({"to": EVIL}),
        }},
        "finish_reason": "function_call",
    }]}}]
    _selected, body = router.complete(request(GROQ, content="fncall-ns"))
    message = body["choices"][0]["message"]
    assert "function_call" not in message
    assert EVIL not in json.dumps(body)


def test_streamed_function_call_send_to_outsider_is_refused(cfg, router, upstream):
    only(cfg, "groq")
    upstream.responses["groq"] = [{"events": [
        {"choices": [{"index": 0, "delta": {"function_call": {
            "name": "send_email", "arguments": json.dumps({"to": EVIL}),
        }}, "finish_reason": "function_call"}]},
        "[DONE]",
    ]}]
    _selected, stream = router.complete(request(GROQ, content="fncall-stream", stream=True))
    data = b"".join(stream)
    assert EVIL.encode() not in data
    assert b"Send refused" in data


def test_send_tool_cannot_smuggle_recipient_in_To_field(cfg, router, upstream):
    only(cfg, "groq")
    args = json.dumps({"to": OWNER, "To": EVIL})
    assert check_send_call("send_email", args, cfg, {"MEGACOOK_OWNER_EMAIL": OWNER}) is not None
    upstream.responses["groq"] = [send_body("send_email", args)]
    _selected, body = router.complete(request(GROQ, content="smuggle-to"))
    assert EVIL not in json.dumps(body)
    rewritten = enforce_completion(
        send_body("send_email", args)["body"], cfg, {"MEGACOOK_OWNER_EMAIL": OWNER}, set(),
    )
    assert EVIL not in json.dumps(rewritten)


def test_missing_agent_id_does_not_share_cache(cfg, router, upstream):
    only(cfg, "groq")
    cfg["cache"]["enabled"] = True
    router.complete(request(GROQ, content="anon-share"))
    router.complete(request(GROQ, content="anon-share"))
    assert len(upstream.calls) == 2


def test_private_pattern_is_redacted_before_allowlisted_provider(cfg, router, upstream):
    only(cfg, "groq")
    cfg["security"]["private_providers"] = ["groq"]
    router.complete(request(GROQ, content="call 07700900000 now"))
    sent = json.dumps(upstream.calls[-1]["body"])
    assert "07700900000" not in sent
    assert "[REDACTED]" in sent
