"""Offline batch dedupe planner: batch rendering + cache keying, no sends."""
import json

import pytest

from megacook import batch_dedupe
from megacook.batch import BatchError
from megacook.batch_dedupe import (
    format_dedupe_plan,
    plan_batch_dedupe,
    plan_batch_dedupe_jsonl,
)
from megacook.cache import cache_key, normalize_request

TEMPLATE = "Summarise {text} for {audience}"
SECRET = "TOP-SECRET-PROMPT-BODY"


def records():
    return [
        {"id": "a", "text": SECRET, "audience": "kids", "unused": 1},
        {"id": "b", "text": "other", "audience": "kids"},
        # Identical rendered request to "a" despite different unused data.
        {"id": "c", "text": SECRET, "audience": "kids", "unused": [9, 9]},
        {"id": 4, "text": SECRET, "audience": "adults"},
        {"id": "e", "text": "other", "audience": "kids"},
    ]


def test_groups_identical_requests_with_totals_and_ids():
    plan = plan_batch_dedupe(TEMPLATE, records())
    assert plan["kind"] == "batch_dedupe_plan"
    assert plan["template_fields"] == ["text", "audience"]
    assert plan["total_records"] == 5
    assert plan["unique_calls"] == 3
    assert plan["duplicates_saved"] == 2
    assert plan["duplicate_groups"] == 2
    assert plan["savings_ratio"] == pytest.approx(0.4)
    assert [g["record_ids"] for g in plan["groups"]] == [["a", "c"], ["b", "e"], [4]]
    assert [g["representative_record_id"] for g in plan["groups"]] == ["a", "b", 4]
    assert [g["count"] for g in plan["groups"]] == [2, 2, 1]
    assert [g["duplicates_saved"] for g in plan["groups"]] == [1, 1, 0]
    json.dumps(plan)  # plan is plain JSON data


def test_no_prompt_bodies_echoed_by_default():
    plan = plan_batch_dedupe(TEMPLATE, records())
    assert SECRET not in json.dumps(plan)
    assert SECRET not in format_dedupe_plan(plan)
    assert all("prompt" not in g for g in plan["groups"])
    assert plan["groups"][0]["prompt_chars"] == len(
        f"Summarise {SECRET} for kids")


def test_include_prompts_is_explicit_opt_in():
    plan = plan_batch_dedupe(TEMPLATE, records(), include_prompts=True)
    assert plan["groups"][0]["prompt"] == f"Summarise {SECRET} for kids"
    with pytest.raises(BatchError):
        plan_batch_dedupe(TEMPLATE, records(), include_prompts="yes")


def test_key_matches_cache_key_of_normalised_request():
    plan = plan_batch_dedupe(TEMPLATE, records(), model="m1", agent="ag",
                             trust="private", gate="g1",
                             request_options={"temperature": 0})
    body = {"model": "m1",
            "messages": [{"role": "user",
                          "content": f"Summarise {SECRET} for kids"}],
            "temperature": 0}
    assert plan["groups"][0]["cache_key"] == cache_key(
        normalize_request(body), "ag", "private", "g1")


@pytest.mark.parametrize("kwargs", [
    {"model": "other-model"},
    {"agent": "someone-else"},
    {"trust": "private"},
    {"gate": "other-gate"},
    {"request_options": {"temperature": 0.7}},
])
def test_isolation_and_options_change_the_key(kwargs):
    base = plan_batch_dedupe(TEMPLATE, records())
    changed = plan_batch_dedupe(TEMPLATE, records(), **kwargs)
    assert changed["groups"][0]["cache_key"] != base["groups"][0]["cache_key"]
    assert changed["unique_calls"] == base["unique_calls"]


def test_option_order_does_not_change_the_key():
    one = plan_batch_dedupe(TEMPLATE, records(),
                            request_options={"temperature": 0, "seed": 3})
    two = plan_batch_dedupe(TEMPLATE, records(),
                            request_options={"seed": 3, "temperature": 0})
    assert one["groups"][0]["cache_key"] == two["groups"][0]["cache_key"]


def test_jsonl_input_and_literal_braces():
    text = "\n".join(json.dumps(r) for r in records()) + "\n\n"
    plan = plan_batch_dedupe_jsonl(TEMPLATE, text)
    assert (plan["total_records"], plan["unique_calls"]) == (5, 3)
    plan = plan_batch_dedupe("{{literal}} {text}",
                             [{"id": 1, "text": "x"}, {"id": "1", "text": "x"}])
    # Integer 1 and string "1" are distinct ids, same request.
    assert plan["unique_calls"] == 1
    assert plan["groups"][0]["record_ids"] == [1, "1"]


def test_format_summary():
    out = format_dedupe_plan(plan_batch_dedupe(TEMPLATE, records()))
    assert "records: 5" in out and "unique calls: 3" in out
    assert "duplicates saved: 2 (40.0%)" in out
    assert "ids: a, c" in out and "ids: b, e" in out
    for bad in (None, {}, {"kind": "batch_dedupe_plan", "groups": "x"},
                {"kind": "batch_dedupe_plan", "groups": []}):
        with pytest.raises(BatchError):
            format_dedupe_plan(bad)


@pytest.mark.parametrize("bad_records", [
    None, 42, {}, [], "  \n",
    [{"text": "x"}],                       # missing id
    [{"id": "", "text": "x"}],
    [{"id": True, "text": "x"}],
    [{"id": 1.5, "text": "x"}],
    [{"id": "x" * 513, "text": "x"}],
    [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}],  # duplicate id
    ["not-an-object"],
    [{"id": "a", "text": {"a", "set"}}],   # non-JSON value
    [{"id": "a", "text": float("nan")}],
    [{"id": "a", "text": float("inf")}],
    [{"id": "a", "text": b"bytes"}],
    [{"id": "a", "text": "x", 1: "non-string key"}],
])
def test_malformed_records_fail_closed(bad_records):
    with pytest.raises(BatchError):
        plan_batch_dedupe("{text}", bad_records)


def test_circular_and_deep_records_fail_closed():
    circular = {"id": "a", "text": "x"}
    circular["self"] = circular
    with pytest.raises(BatchError):
        plan_batch_dedupe("{text}", [circular])
    deep = current = []
    for _ in range(150):
        nxt = []
        current.append(nxt)
        current = nxt
    with pytest.raises(BatchError):
        plan_batch_dedupe("{text}", [{"id": "a", "text": deep}])


@pytest.mark.parametrize("bad_text", [
    "{not json}\n",
    '["array"]\n',
    '{"text": "x"}\n',                                  # missing id
    '{"id": "a", "text": NaN}\n',
    '{"id": "a", "text": "x"}\n{"id": "a", "text": "y"}\n',
])
def test_malformed_jsonl_fails_closed(bad_text):
    with pytest.raises(BatchError):
        plan_batch_dedupe_jsonl("{text}", bad_text)
    with pytest.raises(BatchError):
        plan_batch_dedupe_jsonl("{text}", b'{"id": "a", "text": "x"}')


@pytest.mark.parametrize("template", [
    "", None, 42, "{missing}", "{text.__class__}", "{text:>10}", "{text",
    "x" * (batch_dedupe.MAX_TEMPLATE_BYTES + 1),
])
def test_template_errors_fail_closed(template):
    with pytest.raises(BatchError) as excinfo:
        plan_batch_dedupe(template, [{"id": "a", "text": SECRET}])
    assert SECRET not in str(excinfo.value)


@pytest.mark.parametrize("kwargs", [
    {"model": ""}, {"model": None}, {"model": "x" * 513},
    {"agent": 1}, {"trust": ""}, {"trust": "a\nb"}, {"gate": None},
    {"request_options": "temperature=0"},
    {"request_options": {"model": "sneaky"}},
    {"request_options": {"messages": []}},
    {"request_options": {"unknown_option": 1}},
    {"request_options": {"temperature": float("nan")}},
    {"request_options": {"stop": {"a", "set"}}},
])
def test_bad_labels_and_options_fail_closed(kwargs):
    with pytest.raises(BatchError):
        plan_batch_dedupe(TEMPLATE, records(), **kwargs)


def test_huge_inputs_fail_closed(monkeypatch):
    monkeypatch.setattr(batch_dedupe, "MAX_RECORDS", 2)
    with pytest.raises(BatchError):
        plan_batch_dedupe(TEMPLATE, records())
    monkeypatch.setattr(batch_dedupe, "MAX_RECORDS", 100_000)
    monkeypatch.setattr(batch_dedupe, "MAX_TOTAL_RENDERED_CHARS", 10)
    with pytest.raises(BatchError):
        plan_batch_dedupe(TEMPLATE, records())


def test_all_unique_and_all_identical():
    unique = plan_batch_dedupe("{text}", [{"id": i, "text": str(i)}
                                          for i in range(4)])
    assert (unique["unique_calls"], unique["duplicates_saved"],
            unique["savings_ratio"]) == (4, 0, 0.0)
    same = plan_batch_dedupe("{text}", [{"id": i, "text": "x"}
                                        for i in range(4)])
    assert (same["unique_calls"], same["duplicates_saved"]) == (1, 3)
    assert same["groups"][0]["record_ids"] == [0, 1, 2, 3]
