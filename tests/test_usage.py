import pytest

from megacook.router import RequestError, extract_usage

OR = "recursive/flint-v1.1:free"
GEMINI = "gemini-3.5-flash-lite"


def request(model="auto", **kw):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **kw}


def completion(usage):
    return {"id": "fake", "object": "chat.completion", "model": "x",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                         "finish_reason": "stop"}], "usage": usage}


def test_non_streaming_usage_recorded(cfg, router, upstream):
    usage = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150,
             "completion_tokens_details": {"reasoning_tokens": 10},
             "prompt_tokens_details": {"cached_tokens": 40}}
    upstream.responses["openrouter"] = [{"body": completion(usage)}]
    router.complete(request("openrouter/" + OR))
    summary = router.stats()["usage"]
    assert summary["requests"] == 1 and summary["successful"] == 1
    assert summary["prompt_tokens"] == 120
    assert summary["completion_tokens"] == 30
    assert summary["total_tokens"] == 150
    assert summary["reasoning_tokens"] == 10
    assert summary["cached_tokens"] == 40
    assert summary["tokens_per_success"] == 150.0
    assert summary["no_usage"] == 0
    row = summary["by_model"]["openrouter/" + OR]
    assert row["requests"] == 1 and row["total_tokens"] == 150


def test_streaming_usage_captured_from_final_chunk(cfg, router, upstream):
    events = [
        {"id": "fake", "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]},
        {"id": "fake", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"id": "fake", "choices": [], "usage": {"prompt_tokens": 80, "completion_tokens": 12,
                                                 "total_tokens": 92}},
        "[DONE]",
    ]
    upstream.responses["openrouter"] = [{"events": events}]
    _, stream = router.complete(request("openrouter/" + OR, stream=True,
                                        stream_options={"include_usage": True}))
    assert list(stream)
    summary = router.stats()["usage"]
    assert summary["requests"] == 1 and summary["successful"] == 1
    assert summary["prompt_tokens"] == 80
    assert summary["completion_tokens"] == 12
    assert summary["total_tokens"] == 92


def test_stream_without_usage_does_not_dilute_tokens_per_success(cfg, router, upstream):
    upstream.responses["openrouter"] = [
        {"body": completion({"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100})},
        {"events": [
            {"id": "fake", "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
            {"id": "fake", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            "[DONE]"]},
    ]
    router.complete(request("openrouter/" + OR, messages=[{"role": "user", "content": "a"}]), task_id="u-1")
    _, stream = router.complete(request("openrouter/" + OR, stream=True,
                                        messages=[{"role": "user", "content": "b"}]), task_id="u-1")
    assert list(stream)
    s = router.stats()["usage"]
    assert s["requests"] == 2 and s["successful"] == 2
    assert s["no_usage"] == 1
    assert s["total_tokens"] == 100
    # the no-usage success is counted separately and is NOT in the denominator
    assert s["tokens_per_success"] == 100.0


def test_usage_aggregates_across_models(cfg, router, upstream):
    upstream.responses["openrouter"] = [{"body": completion(
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})}]
    upstream.responses["gemini"] = [{"body": completion(
        {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25})}]
    router.complete(request("openrouter/" + OR))
    router.complete(request("gemini/" + GEMINI))
    summary = router.stats()["usage"]
    assert summary["requests"] == 2 and summary["successful"] == 2
    assert summary["total_tokens"] == 40
    assert summary["tokens_per_success"] == 20.0
    assert summary["by_model"]["openrouter/" + OR]["total_tokens"] == 15
    assert summary["by_model"]["gemini/" + GEMINI]["total_tokens"] == 25


def test_failed_request_has_no_usage_row(cfg, router, upstream):
    upstream.responses["openrouter"] = [{"status": 500}]
    with pytest.raises(RequestError):
        router.complete(request("openrouter/" + OR))
    summary = router.stats()["usage"]
    assert summary["requests"] == 0
    assert summary["by_model"] == {}
    assert summary["tokens_per_success"] is None


def test_response_without_usage_block_counts_zero():
    assert extract_usage({}) is None
    assert extract_usage({"usage": None}) is None


def test_extract_usage_normalises_counts():
    assert extract_usage({"usage": {"prompt_tokens": 5, "completion_tokens": 7}}) == {
        "prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12,
        "reasoning_tokens": None, "cached_tokens": None}
    flat = extract_usage({"usage": {"total_tokens": 9, "reasoning_tokens": 3, "cached_tokens": 4}})
    assert flat["total_tokens"] == 9 and flat["reasoning_tokens"] == 3 and flat["cached_tokens"] == 4
    assert extract_usage({"usage": {"prompt_tokens": True}}) is None
    assert extract_usage({"usage": {"prompt_tokens": -1}}) is None
    # An empty OpenAI usage block (3.1 style: all zeros) is still a valid usage row.
    zero = extract_usage({"usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
    assert zero["total_tokens"] == 0


def test_extract_usage_drops_non_finite_negative_and_oversized_counts():
    from megacook.router import MAX_TOKENS, event_usage
    for bad in (float("nan"), float("inf"), float("-inf"), 1e30, 10 ** 30, -1, True):
        assert extract_usage({"usage": {"prompt_tokens": bad, "completion_tokens": float("inf"),
                                        "total_tokens": 1e30}}) is None
    # a bad total falls back to the valid sum, clamped to int64
    u = extract_usage({"usage": {"prompt_tokens": 5, "completion_tokens": 7,
                                 "total_tokens": float("inf")}})
    assert u["total_tokens"] == 12 and u["prompt_tokens"] == 5
    capped = extract_usage({"usage": {"prompt_tokens": MAX_TOKENS, "completion_tokens": 5}})
    assert capped["total_tokens"] == MAX_TOKENS
    # event_usage never raises on malformed/NaN SSE data
    assert event_usage(b"data: {\"usage\": {\"prompt_tokens\": NaN}}\n\n") is None
    assert event_usage(b"data: {\"usage\": {\"prompt_tokens\": 1e400}}\n\n") is None
    assert event_usage(b"data: {\"usage\": {\"prompt_tokens\": \"nan\"}}\n\n") is None


def test_usage_summary_counts_only_successful_tokens(cfg, router):
    s = router.store
    s.record("m", "x", False, 0.1,
             usage={"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150})
    s.record("m", "x", True, 0.1,
             usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
    u = s.usage_summary()
    assert (u["requests"], u["successful"], u["total_tokens"]) == (2, 1, 15)
    assert u["by_model"]["m/x"]["total_tokens"] == 15


def test_non_streaming_bad_usage_never_fails_the_completion(cfg, router, upstream):
    usage = {"prompt_tokens": float("inf"), "completion_tokens": float("nan"),
             "total_tokens": 1e30}
    upstream.responses["openrouter"] = [{"body": completion(usage)}]
    selected, obj = router.complete(request("openrouter/" + OR))
    assert selected == "openrouter/" + OR
    assert obj["choices"][0]["message"]["content"] == "hello"   # the completion is delivered
    summary = router.stats()["usage"]
    assert summary["requests"] == 0                              # no bad usage row recorded
    assert not router.stats().get("cooldowns")                   # provider not cooled


def test_cache_hit_does_not_add_a_usage_row(cfg, router, upstream):
    cfg["cache"]["enabled"] = True
    upstream.responses["openrouter"] = [{"body": completion(
        {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15})}]
    headers = {"X-Megacook-Agent": "usage-agent"}
    router.complete(request("openrouter/" + OR), headers=headers)
    router.complete(request("openrouter/" + OR), headers=headers)
    assert router.last_flags["cache"] == "hit"
    summary = router.stats()["usage"]
    assert summary["requests"] == 1
    assert summary["total_tokens"] == 15
    assert len(upstream.calls) == 1


def test_private_request_usage_does_not_store_or_log_prompt(cfg, router, upstream, caplog):
    import logging
    canary = "PRIVATE_USAGE_CANARY_991"
    cfg["security"]["private_providers"] = ["openrouter"]
    upstream.responses["openrouter"] = [{"body": completion(
        {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12})}]
    with caplog.at_level(logging.DEBUG):
        router.complete(
            {"model": "openrouter/" + OR, "messages": [{"role": "user", "content": canary}]},
            headers={"X-Megacook-Trust": "private", "X-Megacook-Agent": "usage-agent"},
        )
    assert canary not in caplog.text
    with router.store.tx() as db:
        rows = db.execute("SELECT * FROM usage").fetchall()
        events = db.execute("SELECT error FROM events").fetchall()
    blob = " ".join(str(dict(row)) for row in rows) + " ".join(str(row["error"]) for row in events)
    assert canary not in blob
    assert router.stats()["usage"]["requests"] == 1


def test_streaming_bad_usage_never_aborts_the_stream(cfg, router, upstream):
    bad = {"prompt_tokens": float("inf"), "completion_tokens": float("nan"),
           "total_tokens": 1e30}
    events = [
        {"id": "fake", "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]},
        {"id": "fake", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"id": "fake", "choices": [], "usage": bad},
        "[DONE]",
    ]
    upstream.responses["openrouter"] = [{"events": events}]
    _, stream = router.complete(request("openrouter/" + OR, stream=True,
                                        stream_options={"include_usage": True}))
    chunks = list(stream)
    assert chunks and b"[DONE]" in b"".join(chunks)               # stream ran to the end
    summary = router.stats()["usage"]
    assert summary["requests"] == 0 and summary["successful"] == 0
    assert router.stats()["models"][0]["requests"] == 1           # completion still a success
