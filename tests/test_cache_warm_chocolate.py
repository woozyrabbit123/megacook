"""Offline cache-warm plan: ranking, opt-out, leakage, hostile history."""
import copy
import json

import pytest

from megacook.cache import ResponseCache, cache_key
from megacook.cache_warm import (
    batch_history,
    format_plan,
    plan_cache_warm,
    store_hash_history,
)

SECRET = "TOP-SECRET-PROMPT-TEXT-xyzzy"


def body(text=SECRET, **kw):
    return {"model": "auto",
            "messages": [{"role": "user", "content": text}], **kw}


def test_ranks_repeats_and_estimates_saved_calls():
    plan = plan_cache_warm([body("a"), body("b"), body("a"), body("a"),
                            body("b"), body("once")], agent="worker-1")
    assert [e["occurrences"] for e in plan["entries"]] == [3, 2]
    assert all(e["status"] == "to_warm" for e in plan["entries"])
    # First call warms, the rest are saved: (3-1) + (2-1).
    assert [e["estimated_saved_calls"] for e in plan["entries"]] == [2, 1]
    assert plan["totals"]["estimated_saved_calls"] == 3
    assert plan["totals"]["warm_calls"] == 2
    assert plan["totals"]["distinct_below_threshold"] == 1
    assert plan["entries"][0]["hash"] == cache_key(body("a"), "worker-1", "public")
    assert plan["entries"][0]["hash_kind"] == "cache_key"
    assert plan["entries"][0]["prompt_bytes"] > 0


def test_prompt_strings_match_batch_client_body():
    plan = plan_cache_warm(["hello", "hello"], agent="batch")
    expected = cache_key(body("hello"), "batch", "public")
    assert plan["entries"][0]["hash"] == expected
    assert batch_history(["hello"]) == [{"prompt": "hello", "model": "auto"}]
    via_adapter = plan_cache_warm(batch_history(["hello", "hello"]), agent="batch")
    assert via_adapter["entries"][0]["hash"] == expected


def test_already_cached_via_keys_and_via_cache_without_mutating_it():
    key_a = cache_key(body("a"), "w", "public")
    plan = plan_cache_warm([body("a")] * 3 + [body("b")] * 2,
                           cached_keys=[key_a], agent="w")
    by_hash = {e["hash"]: e for e in plan["entries"]}
    assert by_hash[key_a]["status"] == "already_cached"
    assert by_hash[key_a]["estimated_saved_calls"] == 3  # every repeat hits
    assert plan["totals"]["already_cached"] == 1
    assert plan["totals"]["to_warm"] == 1
    assert plan["totals"]["warm_calls"] == 1

    now = [1000.0]
    cache = ResponseCache(ttl_seconds=60, clock=lambda: now[0])
    cache.put(key_a, {"model": "m", "body": {"choices": [{"message": {}}]}})
    before = cache.snapshot()
    plan2 = plan_cache_warm([body("a")] * 2, cache=cache, agent="w")
    assert plan2["entries"][0]["status"] == "already_cached"
    # Peeking must not count as a hit/miss or disturb the cache.
    assert cache.snapshot() == before
    now[0] += 61  # expired: no longer already-cached, and still not deleted
    plan3 = plan_cache_warm([body("a")] * 2, cache=cache, agent="w")
    assert plan3["entries"][0]["status"] == "to_warm"
    assert cache.snapshot()["entries"] == 1


def test_opt_out_never_planned_and_does_not_inflate_repeats():
    history = [body("x", cache=False)] * 5 + [body("y")] * 2 + [
        {"body": body("z"), "headers": {"Cache-Control": "no-store"}},
        {"body": body("z"), "headers": {"X-Megacook-Cache": "bypass"}},
        {"body": body("y"), "headers": {"Cache-Control": "max-age=0"}},
    ]
    plan = plan_cache_warm(history, agent="w")
    assert [e["occurrences"] for e in plan["entries"]] == [2]  # only y
    assert plan["totals"]["opted_out_occurrences"] == 8
    assert plan["totals"]["estimated_saved_calls"] == 1


def test_anonymous_agent_is_uncacheable_like_the_router():
    plan = plan_cache_warm([body("a"), body("a")], agent="anonymous")
    assert plan["entries"] == []
    assert plan["totals"]["uncacheable_occurrences"] == 2
    plan2 = plan_cache_warm(
        [{"body": body("a"), "agent": ""}, {"body": body("a"), "agent": "w"},
         {"body": body("a"), "agent": "w"}], agent="w")
    assert plan2["entries"][0]["occurrences"] == 2
    assert plan2["totals"]["uncacheable_occurrences"] == 1


def test_agent_trust_gate_isolate_keys():
    history = ([{"body": body("a"), "agent": "one"}] * 2
               + [{"body": body("a"), "agent": "two"}] * 2
               + [{"body": body("a"), "agent": "one", "trust": "private"}] * 2)
    plan = plan_cache_warm(history, agent="one")
    assert len(plan["entries"]) == 3
    assert len({e["hash"] for e in plan["entries"]}) == 3


def test_store_hash_history_ranked_without_prompt_text():
    rows = [{"req_hash": "a" * 24, "count": 7},
            {"req_hash": "b" * 24, "count": 3},
            ("c" * 24, 1)]
    plan = plan_cache_warm(store_hash_history(rows), agent="w")
    assert [(e["hash"], e["occurrences"], e["estimated_saved_calls"])
            for e in plan["entries"]] == [("a" * 24, 7, 6), ("b" * 24, 3, 2)]
    assert all(e["hash_kind"] == "req_hash" for e in plan["entries"])
    assert all(e["prompt_bytes"] is None for e in plan["entries"])
    # A supplied cached set can mark a hash already-cached...
    plan2 = plan_cache_warm(rows, cached_keys=["a" * 24], agent="w")
    assert plan2["entries"][0]["status"] == "already_cached"
    assert plan2["entries"][0]["estimated_saved_calls"] == 7
    # ...but a live ResponseCache's keys are cache_keys, never req_hashes.
    cache = ResponseCache()
    cache.put("a" * 24, {"model": "m", "body": {"choices": [1]}})
    plan3 = plan_cache_warm(rows, cache=cache, agent="w")
    assert plan3["entries"][0]["status"] == "to_warm"


def test_aggregated_counts_merge_with_single_occurrences():
    plan = plan_cache_warm(
        [{"body": body("a"), "count": 4}, body("a"),
         {"prompt": "a", "count": 2}], agent="w")
    assert plan["entries"][0]["occurrences"] == 7
    assert plan["totals"]["occurrences"] == 7


def test_prompt_text_never_echoed_anywhere():
    plan = plan_cache_warm([body(), body(), SECRET, SECRET], agent="w")
    blob = json.dumps(plan) + format_plan(plan)
    assert SECRET not in blob
    assert "messages" not in blob and "content" not in blob
    # Even a secret smuggled in the model field stays out.
    sneaky = {"model": SECRET, "messages": [{"role": "user", "content": "hi"}]}
    plan2 = plan_cache_warm([sneaky, dict(sneaky)], agent="w")
    assert SECRET not in json.dumps(plan2) + format_plan(plan2)


def test_malformed_entries_skipped_not_fatal():
    cyclic = {"model": "auto", "messages": []}
    cyclic["messages"] = [cyclic]
    history = [None, 42, [], {}, {"messages": "nope"}, {"messages": []},
               {"body": "nope"}, {"prompt": 3}, {"req_hash": "not-hex!"},
               {"req_hash": "a" * 24, "count": 0},
               {"req_hash": "a" * 24, "count": True},
               {"req_hash": "a" * 24, "count": 10 ** 12},
               {"body": body("a"), "count": 1.5},
               {"body": body("a"), "agent": 7},
               body("a", temperature=float("nan")),
               {"model": "auto", "messages": [{"role": "user", "content": {1, 2}}]},
               cyclic, body("good"), body("good")]
    plan = plan_cache_warm(history, agent="w")
    assert [e["occurrences"] for e in plan["entries"]] == [2]
    assert plan["totals"]["entries_skipped"] == len(history) - 2


def test_huge_inputs_bounded():
    big = "x" * 2_000_001
    plan = plan_cache_warm([big, big, body("ok"), body("ok")], agent="w")
    assert [e["occurrences"] for e in plan["entries"]] == [2]
    assert plan["totals"]["entries_skipped"] == 2
    # History scan itself is capped and truncation is reported.
    plan2 = plan_cache_warm(iter([body("a")] * 50), agent="w", max_history=10)
    assert plan2["totals"]["entries_seen"] == 10
    assert plan2["totals"]["truncated"] is True
    assert plan2["entries"][0]["occurrences"] == 10


def test_limit_and_min_repeats_and_deterministic_ties():
    history = [body(t) for t in ("c", "a", "b") for _ in range(2)]
    plan = plan_cache_warm(history, agent="w", limit=2)
    assert len(plan["entries"]) == 2
    assert plan["totals"]["qualifying"] == 3  # totals cover all qualifying
    assert plan["totals"]["estimated_saved_calls"] == 3
    hashes = [e["hash"] for e in plan_cache_warm(history, agent="w")["entries"]]
    assert hashes == sorted(hashes)  # tie-break is stable, not input order
    assert plan_cache_warm(history, agent="w", min_repeats=3)["entries"] == []


def test_bad_parameters_fail_closed():
    for kwargs in ({"limit": 0}, {"limit": True}, {"limit": 10 ** 9},
                   {"min_repeats": 0}, {"max_history": -1},
                   {"agent": 3}, {"trust": None}, {"model": ""}):
        with pytest.raises(ValueError):
            plan_cache_warm([], **kwargs)
    with pytest.raises(ValueError):
        plan_cache_warm("a prompt is not a history")
    with pytest.raises(ValueError):
        plan_cache_warm({"messages": []})
    with pytest.raises(ValueError):
        plan_cache_warm([], cached_keys="abc")
    with pytest.raises((TypeError, ValueError)):
        plan_cache_warm([], cache=object())


def test_invalid_cached_keys_ignored_and_counted():
    plan = plan_cache_warm([body("a")] * 2, agent="w",
                           cached_keys=["zz", "", 5, "A" * 64])
    assert plan["totals"]["invalid_cached_keys"] == 3
    assert plan["entries"][0]["status"] == "to_warm"


def test_history_not_mutated_and_nothing_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    history = [{"body": body("a"), "headers": {"Cache-Control": "no-store"}},
               body("b"), body("b")]
    snapshot = copy.deepcopy(history)
    plan_cache_warm(history, agent="w")
    assert history == snapshot
    assert list(tmp_path.iterdir()) == []


def test_format_plan_is_hash_and_size_only():
    plan = plan_cache_warm([body("a")] * 3, agent="w")
    text = format_plan(plan)
    assert plan["entries"][0]["hash"][:16] in text
    assert "to_warm" in text and "saved=2" in text
    assert format_plan(plan_cache_warm([], agent="w")).strip()
    with pytest.raises(ValueError):
        format_plan({"nope": 1})


def test_hostile_sizes_and_crafted_plan_rejected():
    huge_headers = {"body": body("a"),
                    "headers": {"Cache-Control": "x" * 100_000}}
    huge_messages = {"model": "auto", "messages": [{}] * 200_000}
    weird_headers = {"body": body("a"), "headers": {"X": ["y"] * 1000}}
    plan = plan_cache_warm(
        [huge_headers, huge_messages, weird_headers, body("ok"), body("ok")],
        agent="w")
    assert [e["occurrences"] for e in plan["entries"]] == [2]
    assert plan["totals"]["entries_skipped"] == 3
    # A long router-style gate JSON still matches the real cache key.
    gate = json.dumps(["public", "task", "x" * 2000])
    plan2 = plan_cache_warm([body("a"), body("a")], agent="w", gate=gate)
    assert plan2["entries"][0]["hash"] == cache_key(body("a"), "w", "public", gate)
    assert gate not in json.dumps(plan2)  # gate may carry session/task ids
    with pytest.raises(ValueError):
        format_plan({"entries": [{"hash": "a" * 64, "status": SECRET,
                                  "rank": 1, "occurrences": 2,
                                  "estimated_saved_calls": 1,
                                  "prompt_bytes": None}],
                     "totals": {}})
