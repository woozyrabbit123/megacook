import copy
import json
import math

import pytest

from megacook.context_cache import plan_context_cache, plan_context_cache_batch

SECRET = "SECRET-PROMPT-TEXT-9f27"


def req(user="hello there", system="You are a careful assistant."):
    return {
        "model": "free-model",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }


def test_fits_prefix_key_stable_across_users_and_no_leakage():
    a = plan_context_cache(req(SECRET + " first"), context_tokens=4096)
    b = plan_context_cache(req("a different question"), context_tokens=4096)
    c = plan_context_cache(req("x", system="Another system prompt."), context_tokens=4096)
    assert a["fits"] is True
    assert a["compaction_needed"] is False
    assert a["compaction_possible"] is True
    assert a["prefix_key"] == b["prefix_key"]
    assert a["prefix_key"] != c["prefix_key"]
    assert a["full_cache_key"] != b["full_cache_key"]
    assert a["prefix_message_count"] == 1
    assert 0 < a["prefix_tokens"] < a["prompt_tokens"]
    assert a["headroom_tokens"] == 4096 - a["total_tokens"]
    assert a["potential_saving_if_prefix_hit_tokens"] == a["prefix_tokens"]
    blob = json.dumps(a) + repr(a)
    assert SECRET not in blob
    assert "careful assistant" not in blob


def test_tools_are_part_of_stable_prefix_and_input_not_mutated():
    body = req()
    body["tools"] = [{"type": "function", "function": {"name": "lookup"}}]
    original = copy.deepcopy(body)
    with_tools = plan_context_cache(body, context_tokens=4096)
    without = plan_context_cache(req(), context_tokens=4096)
    assert body == original
    assert with_tools["prefix_key"] != without["prefix_key"]
    assert with_tools["prefix_tokens"] > without["prefix_tokens"]


def test_agent_trust_gate_isolate_keys():
    base = plan_context_cache(req(), context_tokens=4096)
    other = plan_context_cache(req(), context_tokens=4096, agent="other")
    gated = plan_context_cache(req(), context_tokens=4096, gate="g1")
    assert len({base["prefix_key"], other["prefix_key"], gated["prefix_key"]}) == 3


def test_explicit_prefix_message_count():
    body = {"messages": [
        {"role": "user", "content": "shared few-shot example"},
        {"role": "user", "content": "actual question"},
    ]}
    auto = plan_context_cache(body, context_tokens=4096)
    explicit = plan_context_cache(body, context_tokens=4096, prefix_message_count=1)
    assert auto["prefix_message_count"] == 0
    assert auto["prefix_tokens"] == 0
    assert auto["prefix_cacheable"] is False
    assert explicit["prefix_message_count"] == 1
    assert explicit["prefix_tokens"] > 0
    with pytest.raises(ValueError):
        plan_context_cache(body, context_tokens=4096, prefix_message_count=3)
    with pytest.raises(ValueError):
        plan_context_cache(body, context_tokens=4096, prefix_message_count=True)


def test_compaction_needed_possible_and_prefix_preserved():
    messages = [{"role": "system", "content": "sys"}]
    for i in range(20):
        messages.append({"role": "user", "content": f"old question {i} " + "word " * 40})
        messages.append({"role": "assistant", "content": "old answer " + "word " * 40})
    messages.append({"role": "user", "content": "latest question"})
    plan = plan_context_cache({"messages": messages}, context_tokens=300,
                              reserved_output=50)
    assert plan["fits"] is False
    assert plan["compaction_needed"] is True
    assert plan["compaction_possible"] is True
    assert plan["compaction_removed_turns"] > 0
    assert plan["compaction_removed_messages"] > 0
    assert plan["effective_prompt_tokens"] == plan["compacted_prompt_tokens"]
    assert plan["effective_prompt_tokens"] + 50 <= 300
    assert plan["prefix_preserved_by_compaction"] is True
    assert plan["cache_eligible"] is True


def test_compaction_impossible_when_protected_content_too_big():
    body = {"messages": [
        {"role": "system", "content": "word " * 500},
        {"role": "user", "content": "hi"},
    ]}
    plan = plan_context_cache(body, context_tokens=100)
    assert plan["fits"] is False
    assert plan["compaction_possible"] is False
    assert plan["compacted_prompt_tokens"] is None
    assert plan["compaction_removed_turns"] is None
    assert plan["cache_eligible"] is False
    assert plan["prefix_cacheable"] is False


def test_batch_grouping_exact_prefix_miss_and_savings():
    batch = plan_context_cache_batch(
        [req("one"), req("two"), req("one"), req("three", system="Other system.")],
        context_tokens=4096)
    plans = batch["requests"]
    assert [p["classification"] for p in plans] == [
        "miss", "prefix_hit", "exact_hit", "miss"]
    assert plans[0]["saved_tokens"] == 0
    assert plans[1]["saved_tokens"] == plans[1]["prefix_tokens"]
    assert plans[2]["saved_tokens"] == plans[2]["effective_prompt_tokens"]
    assert batch["expected_exact_hits"] == 1
    assert batch["expected_prefix_hits"] == 1
    assert batch["misses"] == 2
    assert batch["unique_prefixes"] == 2
    assert batch["saved_tokens"] == sum(p["saved_tokens"] for p in plans)
    assert batch["saved_fraction"] == pytest.approx(
        batch["saved_tokens"] / batch["effective_prompt_tokens"])
    groups = batch["prefix_groups"]
    assert [g["request_indexes"] for g in groups] == [[0, 1, 2], [3]]
    assert SECRET not in json.dumps(batch)


def test_batch_opt_out_and_unfit_do_not_warm_cache():
    opted = plan_context_cache_batch(
        [req("one"), req("two")], context_tokens=4096,
        headers={"Cache-Control": "no-store"})
    assert [p["classification"] for p in opted["requests"]] == ["opt_out", "opt_out"]
    assert opted["saved_tokens"] == 0
    assert opted["prefix_groups"] == []

    big = {"messages": [
        {"role": "system", "content": "word " * 500},
        {"role": "user", "content": "hi"},
    ]}
    unfit = plan_context_cache_batch([big, copy.deepcopy(big)], context_tokens=100)
    assert [p["classification"] for p in unfit["requests"]] == ["unfit", "unfit"]
    assert unfit["saved_tokens"] == 0


def test_min_prefix_tokens_blocks_prefix_hit_but_not_exact():
    batch = plan_context_cache_batch(
        [req("one"), req("two"), req("one")], context_tokens=4096,
        min_prefix_tokens=10_000)
    assert [p["classification"] for p in batch["requests"]] == [
        "miss", "miss", "exact_hit"]


def test_empty_messages_and_empty_batch():
    plan = plan_context_cache({"messages": []}, context_tokens=128)
    assert plan["fits"] is True
    assert plan["prompt_tokens"] == 0
    assert plan["prefix_cacheable"] is False
    batch = plan_context_cache_batch([], context_tokens=128)
    assert batch["request_count"] == 0
    assert batch["saved_tokens"] == 0
    assert batch["saved_fraction"] == 0.0
    assert batch["prefix_groups"] == []


def test_messages_list_shorthand():
    plan = plan_context_cache([{"role": "user", "content": "hi"}], context_tokens=128)
    assert plan["message_count"] == 1
    assert plan["fits"] is True


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, "4096",
                                 0, -1, 1.5, None, 10 ** 30])
def test_bad_context_tokens_rejected(bad):
    with pytest.raises(ValueError):
        plan_context_cache(req(), context_tokens=bad)


@pytest.mark.parametrize("bad", [math.nan, math.inf, True, -1, "10"])
def test_bad_reserved_and_min_prefix_rejected(bad):
    with pytest.raises(ValueError):
        plan_context_cache(req(), context_tokens=4096, reserved_output=bad)
    with pytest.raises(ValueError):
        plan_context_cache(req(), context_tokens=4096, min_prefix_tokens=bad)


@pytest.mark.parametrize("body", [
    None, 42, "hello", {}, {"messages": "hi"}, {"messages": [42]},
    {"messages": [{"content": "no role"}]},
    {"messages": [{"role": 7, "content": "hi"}]},
    {"messages": [{"role": "user", "content": object()}]},
    {"messages": [{"role": "user", "content": "\ud800"}]},
    {"messages": [{"role": "user", "content": "hi"}], "temperature": math.nan},
    {"messages": [{"role": "user", "content": "hi"}], "tools": [{"x": {1, 2}}]},
])
def test_malformed_requests_rejected_without_echo(body):
    with pytest.raises(ValueError) as exc:
        plan_context_cache(body, context_tokens=4096)
    assert SECRET not in str(exc.value)


def test_cyclic_and_deep_and_huge_inputs_rejected():
    cyclic = {"role": "user", "content": []}
    cyclic["content"].append(cyclic)
    with pytest.raises(ValueError):
        plan_context_cache({"messages": [cyclic]}, context_tokens=4096)

    deep = cur = []
    for _ in range(200):
        nxt = []
        cur.append(nxt)
        cur = nxt
    with pytest.raises(ValueError):
        plan_context_cache(
            {"messages": [{"role": "user", "content": deep}]}, context_tokens=4096)

    with pytest.raises(ValueError) as exc:
        plan_context_cache(
            {"messages": [{"role": "user", "content": SECRET + "x" * 20_000_000}]},
            context_tokens=10 ** 9)
    assert SECRET not in str(exc.value)


def test_batch_malformed_item_names_index_not_content():
    with pytest.raises(ValueError) as exc:
        plan_context_cache_batch(
            [req(), {"messages": [{"role": "user", "content": SECRET + "\ud800"}]}],
            context_tokens=4096)
    assert "requests[1]" in str(exc.value)
    assert SECRET not in str(exc.value)
    with pytest.raises(ValueError):
        plan_context_cache_batch("not-a-batch", context_tokens=4096)


def test_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan_context_cache_batch([req("one"), req("two")], context_tokens=4096)
    assert list(tmp_path.iterdir()) == []
