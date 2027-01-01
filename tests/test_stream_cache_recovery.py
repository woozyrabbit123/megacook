import json
import os
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from megacook.cache import ResponseCache, completion_to_events, events_to_completion
from megacook.cli import main as cli_main
from megacook.router import RequestError, Router

AGENT = {"X-Megacook-Agent": "stream-agent"}


def request(content="hi", stream=False, **kw):
    body = {"model": "groq/openai/gpt-oss-20b",
            "messages": [{"role": "user", "content": content}], **kw}
    if stream:
        body["stream"] = True
    return body


def text_of(events):
    out = ""
    for event in events:
        for line in event.decode().splitlines():
            if line.startswith("data:") and "[DONE]" not in line:
                obj = json.loads(line[5:])
                for c in obj.get("choices") or []:
                    delta = c.get("delta") or {}
                    if isinstance(delta.get("content"), str):
                        out += delta["content"]
    return out


@pytest.fixture
def cached(cfg, router):
    cfg["cache"]["enabled"] = True
    router.cfg = cfg
    return router


def test_stream_then_json_and_json_then_stream_share_entry(cached, upstream):
    router = cached
    _, stream = router.complete(request("cross", stream=True), headers=AGENT)
    events = list(stream)
    assert text_of(events) == "hello"
    assert events[-1] == b"data: [DONE]\n\n"
    _, body = router.complete(request("cross"), headers=AGENT)
    assert body["choices"][0]["message"]["content"] == "hello"
    assert len(upstream.calls) == 1

    router.complete(request("cross2"), headers=AGENT)
    _, stream2 = router.complete(request("cross2", stream=True), headers=AGENT)
    events2 = list(stream2)
    assert text_of(events2) == "hello"
    assert events2[-1] == b"data: [DONE]\n\n"
    assert len(upstream.calls) == 2


def test_cross_format_tool_calls_and_usage():
    body = {"id": "x", "model": "m", "usage": {"prompt_tokens": 3, "total_tokens": 5},
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {
                    "name": "lookup", "arguments": '{"q": 1}'}}]}}]}
    back = events_to_completion(completion_to_events(body))
    assert back["usage"] == body["usage"]
    assert back["choices"][0]["message"]["tool_calls"] == body["choices"][0]["message"]["tool_calls"]
    assert back["choices"][0]["finish_reason"] == "tool_calls"
    # Incomplete streams never assemble.
    assert events_to_completion(completion_to_events(body)[:-1]) is None


def test_concurrent_streaming_followers_coalesce(cached, upstream):
    router = cached
    started, release = threading.Event(), threading.Event()
    original = router.transport

    def slow(provider, url, payload, headers, timeout):
        started.set()
        release.wait(5)
        return original(provider, url, payload, headers, timeout)

    router.transport = slow
    results = {}

    def leader():
        _, stream = router.complete(request("coalesce-stream", stream=True), headers=AGENT)
        results["leader"] = list(stream)

    def follower():
        _, stream = router.complete(request("coalesce-stream", stream=True), headers=AGENT)
        results["follower"] = list(stream)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(leader)
        assert started.wait(2)
        f2 = pool.submit(follower)
        time.sleep(0.2)
        release.set()
        f1.result(timeout=5)
        f2.result(timeout=5)
    assert text_of(results["leader"]) == text_of(results["follower"]) == "hello"
    assert results["follower"][-1] == b"data: [DONE]\n\n"
    assert len(upstream.calls) == 1


def test_leader_stream_failure_unblocks_follower_and_caches_nothing(cached, upstream):
    router = cached
    upstream.responses["groq"] = [{"events": [
        {"choices": [{"index": 0, "delta": {"content": "part"}, "finish_reason": None}]},
    ]}]
    _, stream = router.complete(request("broken", stream=True), headers=AGENT)
    with pytest.raises(Exception, match="prematurely"):
        list(stream)
    # Not cached: identical request goes upstream again (and now succeeds).
    _, stream2 = router.complete(request("broken", stream=True), headers=AGENT)
    assert text_of(list(stream2)) == "hello"
    assert len(upstream.calls) == 2


def test_client_disconnect_cleanup_unblocks_and_does_not_cache(cached, upstream):
    router = cached
    _, stream = router.complete(request("disconnect", stream=True), headers=AGENT)
    iterator = iter(stream)
    next(iterator)
    iterator.close()
    stream.close()
    assert router.inflight._pending == {}
    _, stream2 = router.complete(request("disconnect", stream=True), headers=AGENT)
    assert text_of(list(stream2)) == "hello"
    assert len(upstream.calls) == 2


def test_stream_cache_isolation_and_opt_out(cached, upstream):
    router = cached
    list(router.complete(request("iso", stream=True), headers=AGENT)[1])
    list(router.complete(request("iso", stream=True),
                         headers={"X-Megacook-Agent": "other"})[1])
    list(router.complete(request("iso", stream=True), headers=AGENT)[1])  # hit
    list(router.complete(request("iso", stream=True, cache=False), headers=AGENT)[1])
    list(router.complete(request("iso", stream=True))[1])  # anonymous: never cached
    assert len(upstream.calls) == 4


def test_persistent_cache_restart_perms_corrupt_and_limits(tmp_path, clock):
    directory = tmp_path / "response-cache"
    cache = ResponseCache(ttl_seconds=100, max_entries=2, clock=clock, directory=directory)
    cache.put("k1", {"model": "groq/m", "body": {"choices": [{"message": {"content": "a"}}]}})
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    files = list(directory.glob("*.json"))
    assert len(files) == 1
    assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
    # Restart: a fresh cache over the same directory serves the entry.
    again = ResponseCache(ttl_seconds=100, max_entries=2, clock=clock, directory=directory)
    assert again.get("k1")["body"]["choices"][0]["message"]["content"] == "a"
    # Corrupt data is discarded as a miss, not a startup failure.
    (directory / "deadbeef.json").write_text("{not json")
    third = ResponseCache(ttl_seconds=100, max_entries=2, clock=clock, directory=directory)
    assert third.get("k1") is not None
    assert not (directory / "deadbeef.json").exists()
    # Entry limit evicts from disk too.
    third.put("k2", {"model": "groq/m", "body": {"choices": [1]}})
    third.put("k3", {"model": "groq/m", "body": {"choices": [2]}})
    assert len(list(directory.glob("*.json"))) == 2
    assert third.clear() == 2
    assert list(directory.glob("*.json")) == []


def test_router_persistence_across_restart(cfg, store, upstream, env, tmp_path):
    cfg["cache"].update(enabled=True, persistent=True, dir=str(tmp_path / "rcache"))
    first = Router(cfg, store, transport=upstream.transport, env=env, rand=lambda: 0.5)
    list(first.complete(request("persist", stream=True), headers=AGENT)[1])
    second = Router(cfg, store, transport=upstream.transport, env=env, rand=lambda: 0.5)
    _, body = second.complete(request("persist"), headers=AGENT)
    assert body["choices"][0]["message"]["content"] == "hello"
    assert len(upstream.calls) == 1
    assert second.cache.snapshot()["persistent"] is True


def test_config_invalidation_and_kill_switch_refuse_replay(cached, upstream, cfg, tmp_path):
    router = cached
    list(router.complete(request("invalidate", stream=True), headers=AGENT)[1])
    assert len(upstream.calls) == 1
    # Provider disabled after caching: the entry must not replay; auto routing
    # goes to another eligible free model instead.
    cfg["providers"]["groq"]["enabled"] = False
    with pytest.raises(RequestError):
        router.complete(request("invalidate"), headers=AGENT)
    cfg["providers"]["groq"]["enabled"] = True
    # Hard-disable keeps the key but makes the answering model ineligible.
    router.store.set_state("hard_disabled:groq", "1")
    with pytest.raises(RequestError):
        router.complete(request("invalidate"), headers=AGENT)
    router.store.set_state("hard_disabled:groq", "")
    # Kill switch refuses cached responses too.
    kill = tmp_path / "kill-switch"
    kill.write_text("on")
    with pytest.raises(RequestError, match="kill switch"):
        router.complete(request("invalidate"), headers=AGENT)
    kill.unlink()
    _, body = router.complete(request("invalidate"), headers=AGENT)
    assert body["choices"][0]["message"]["content"] == "hello"
    assert len(upstream.calls) == 1


def _continuation_spec():
    return {"events": [
        {"choices": [{"index": 0, "delta": {"content": "hello world"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        "[DONE]",
    ]}


def test_stream_recovery_continues_without_duplication(cached, upstream, cfg):
    cfg["cache"]["recover_streams"] = True
    router = cached
    partial = {"events": [
        {"choices": [{"index": 0, "delta": {"content": "hello "}, "finish_reason": None}]},
    ]}
    upstream.responses["groq"] = [partial, _continuation_spec()]
    for provider in ("openrouter", "nous", "gemini", "cohere", "zai", "nvidia", "cloudflare"):
        upstream.responses[provider] = [_continuation_spec()]
    _, stream = router.complete(request("recover-me", stream=True), headers=AGENT)
    events = list(stream)
    assert text_of(events) == "hello world"
    assert events.count(b"data: [DONE]\n\n") == 1
    assert len(upstream.calls) == 2  # original + exactly one continuation
    # The recovered complete answer is cached.
    _, body = router.complete(request("recover-me"), headers=AGENT)
    assert body["choices"][0]["message"]["content"] == "hello world"
    assert len(upstream.calls) == 2


def test_no_recovery_for_partial_tool_call(cached, upstream, cfg):
    cfg["cache"]["recover_streams"] = True
    router = cached
    upstream.responses["groq"] = [{"events": [
        {"choices": [{"index": 0, "finish_reason": None, "delta": {
            "tool_calls": [{"index": 0, "id": "c1", "type": "function",
                            "function": {"name": "lookup", "arguments": "{"}}]}}]},
    ]}]
    _, stream = router.complete(request("tool-partial", stream=True), headers=AGENT)
    with pytest.raises(Exception):
        list(stream)
    assert len(upstream.calls) == 1  # no continuation, no tool replay


def test_recovery_impossible_keeps_existing_error(cached, upstream, cfg):
    cfg["cache"]["recover_streams"] = True
    # Only groq configured with a key: no other eligible model.
    router = cached
    cfg["retry"]["enabled"] = False
    router.env = {"GROQ_API_KEY": "test-groq"}
    upstream.responses["groq"] = [{"events": [
        {"choices": [{"index": 0, "delta": {"content": "hello "}, "finish_reason": None}]},
    ]}]
    _, stream = router.complete(request("no-recovery", stream=True), headers=AGENT)
    with pytest.raises(Exception, match="prematurely"):
        list(stream)


def test_cache_cli_stats_and_clear(tmp_path, capsys):
    config = tmp_path / "config.toml"
    template = open("megacook/config.toml").read()
    template = template.replace('state_dir = "~/.local/state/megacook"',
                                f'state_dir = "{tmp_path}/state"')
    # Point the persistent cache at a temp dir and seed one entry.
    cache_dir = tmp_path / "rcache"
    template = template.replace('dir = ""', f'dir = "{cache_dir}"')
    config.write_text(template)
    seed = ResponseCache(directory=cache_dir)
    seed.put("k", {"model": "groq/m", "body": {"choices": [{"message": {"content": "x"}}]}})
    assert cli_main(["--config", str(config), "cache", "stats", "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["entries"] == 1 and stats["persistent"] is True
    assert cli_main(["--config", str(config), "cache", "clear"]) == 0
    assert json.loads(capsys.readouterr().out)["cleared"] == 1
    assert list(cache_dir.glob("*.json")) == []
    assert os.path.isdir(cache_dir)


def test_concurrent_follower_gets_leader_failure(cached, upstream):
    router = cached
    upstream.responses["groq"] = [{"events": [
        {"choices": [{"index": 0, "delta": {"content": "part"}, "finish_reason": None}]},
    ]}]
    _, stream = router.complete(request("leader-fails", stream=True), headers=AGENT)
    outcome = {}

    def follower():
        try:
            router.complete(request("leader-fails", stream=True), headers=AGENT)
        except Exception as e:  # noqa: BLE001
            outcome["error"] = e

    thread = threading.Thread(target=follower)
    thread.start()
    time.sleep(0.2)
    with pytest.raises(Exception, match="prematurely"):
        list(stream)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert "error" in outcome


def test_strict_stream_with_cache_and_recovery_enabled(cached, upstream, cfg):
    # Merge regression (#269 x #270): a strict structured stream is buffered
    # and validated upstream, then cached/coalesced by ManagedStream.
    # Recovery must not append an unvalidated continuation, an invalid
    # buffered stream must never be emitted or cached, and the validated
    # answer replays from cache without another upstream call.
    cfg["cache"]["recover_streams"] = True
    cfg["structured"] = {"strict": True}
    router = cached
    schema = {"type": "object",
              "properties": {"name": {"type": "string"}},
              "required": ["name"], "additionalProperties": False}
    body = request("strict-stream", stream=True, response_format={
        "type": "json_schema",
        "json_schema": {"name": "who", "schema": schema}})
    headers = {**AGENT, "x-megacook-content-source": "code"}

    def events(content):
        return {"events": [
            {"choices": [{"index": 0, "delta": {"content": content},
                          "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            "[DONE]",
        ]}

    upstream.responses["groq"] = [events('{"age": 36}'), events('{"name": "Ada"}')]
    _, stream = router.complete(body, headers=headers)
    text = text_of(list(stream))
    assert json.loads(text) == {"name": "Ada"}
    assert len(upstream.calls) == 2  # invalid attempt + one repair, no recovery
    # Validated answer is cached under the strict gate and replays.
    _, stream2 = router.complete(body, headers=headers)
    assert json.loads(text_of(list(stream2))) == {"name": "Ada"}
    assert router.last_flags["cache"] == "hit"
    assert len(upstream.calls) == 2
