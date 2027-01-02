"""Offline prompt budget/split planner (chocolate).

Composes context.estimate_* with config model limits: per-model fit,
balanced split/chunk plan, reserved-output accounting, batch packing.
Prompt content is never echoed (hash/size only); nothing is sent.
"""
import hashlib
import math

import pytest

from megacook.context import estimate_text_tokens
from megacook.prompt_budget import (
    MAX_PROMPT_BYTES,
    PromptBudgetError,
    format_plan,
    models_from_config,
    plan_prompt_budget,
)

MODELS = [
    {"provider": "free-a", "id": "small", "context_tokens": 100,
     "max_output_tokens": 20},
    {"provider": "free-b", "id": "big", "context_tokens": 1000,
     "max_output_tokens": 100},
]


def test_per_model_fit_reserved_output_and_recommendation():
    plan = plan_prompt_budget(["x" * 300], MODELS)  # ~100 tokens
    assert plan["totals"]["prompts"] == 1
    assert plan["totals"]["estimated_tokens"] == estimate_text_tokens("x" * 300)
    small, big = plan["models"]
    # Reserved defaults to each model's max_output_tokens (router semantics).
    assert small["reserved_output_tokens"] == 20
    assert small["usable_prompt_tokens"] == 80
    assert small["fits_all_single"] is False
    assert small["prompts"][0]["overflow_tokens"] == 20
    assert big["fits_all_single"] is True
    assert big["prompts"][0]["headroom_tokens"] == 1000 - 100 - 100
    assert plan["recommended_model"] == "free-b/big"
    assert plan["sends_nothing"] is True


def test_split_plan_is_balanced_and_repeats_shared_overhead_per_chunk():
    # 250 tokens, usable = 100 - 20 reserved - 10 overhead - 20 shared = 50.
    plan = plan_prompt_budget(
        [{"id": "doc", "tokens": 250}], MODELS[:1],
        overhead_tokens=10, shared_prefix=20)
    m = plan["models"][0]
    assert m["usable_prompt_tokens"] == 50
    assert m["prompts"][0]["chunks"] == 5
    assert m["prompts"][0]["chunk_tokens"] == [50, 50, 50, 50, 50]
    assert m["chunks_total"] == 5
    assert m["feasible"] is True and m["fits_all_single"] is False
    # Balanced, not full-then-remainder.
    plan2 = plan_prompt_budget([{"tokens": 101}], MODELS[:1],
                               overhead_tokens=10, shared_prefix=20)
    assert plan2["models"][0]["prompts"][0]["chunk_tokens"] == [34, 34, 33]


def test_reserved_output_capped_by_model_and_floored_by_min():
    models = [{"id": "m", "context_tokens": 500, "max_output_tokens": 64,
               "min_output_tokens": 32}]
    capped = plan_prompt_budget(["hi"], models, reserved_output_tokens=999)
    assert capped["models"][0]["reserved_output_tokens"] == 64
    assert capped["models"][0]["reserved_capped"] is True
    floored = plan_prompt_budget(["hi"], models, reserved_output_tokens=1)
    assert floored["models"][0]["reserved_output_tokens"] == 32
    assert floored["models"][0]["reserved_capped"] is False


def test_batch_packing_next_fit_and_oversize_listed():
    models = [{"id": "m", "context_tokens": 120, "max_output_tokens": 20}]
    plan = plan_prompt_budget(
        [{"id": "a", "tokens": 60}, {"id": "b", "tokens": 40},
         {"id": "c", "tokens": 90}, {"id": "d", "tokens": 500}], models)
    packing = plan["models"][0]["batch_packing"]
    # usable 100/request: a+b packed, c alone, d oversize (needs split).
    assert [b["prompt_ids"] for b in packing["bins"]] == [["a", "b"], ["c"]]
    assert packing["oversize_ids"] == ["d"]
    assert packing["requests"] == 2


def test_content_never_echoed_hash_and_size_only():
    secret = "SECRET-PROMPT-CONTENT-xyzzy"
    plan = plan_prompt_budget([secret], MODELS, shared_prefix="SHARED-SECRET")
    blob = repr(plan) + format_plan(plan)
    assert secret not in blob and "SHARED-SECRET" not in blob
    assert plan["prompts"][0]["sha256"] == hashlib.sha256(
        secret.encode()).hexdigest()
    assert plan["prompts"][0]["bytes"] == len(secret.encode())
    assert plan["shared_prefix"]["sha256"] == hashlib.sha256(
        b"SHARED-SECRET").hexdigest()


def test_messages_body_uses_context_estimator():
    body = {"messages": [{"role": "user", "content": "hello world"}],
            "tools": [{"type": "function", "function": {"name": "f"}}]}
    from megacook.context import estimate_request_tokens
    plan = plan_prompt_budget([body], MODELS)
    assert plan["prompts"][0]["estimated_tokens"] == estimate_request_tokens(body)
    assert plan["prompts"][0]["sha256"]  # hash of canonical form, no content
    assert "hello world" not in repr(plan)


def test_models_from_config_skips_disabled_and_unknown_context_infeasible():
    cfg = {"providers": {"p": {"models": [
        {"id": "on", "context_tokens": 4096, "max_output_tokens": 512},
        {"id": "off", "context_tokens": 4096, "enabled": False},
        {"id": "unknown"},
    ]}}}
    models = models_from_config(cfg)
    assert [m["id"] for m in models] == ["on", "unknown"]
    plan = plan_prompt_budget(["hi"], cfg)  # cfg dict accepted directly
    unknown = plan["models"][1]
    assert unknown["feasible"] is False
    assert unknown["reason"] == "unknown_context"
    assert unknown["usable_prompt_tokens"] is None
    assert plan["recommended_model"] == "p/on"


def test_empty_batch_and_empty_prompt():
    plan = plan_prompt_budget([], MODELS)
    assert plan["totals"] == {"prompts": 0, "estimated_tokens": 0,
                              "bytes": 0, "max_prompt_tokens": 0}
    assert plan["recommended_model"] is None
    assert all(m["reason"] == "empty_batch" for m in plan["models"])
    plan = plan_prompt_budget([""], MODELS[:1])
    assert plan["prompts"][0]["estimated_tokens"] == 0
    assert plan["models"][0]["prompts"][0]["chunk_tokens"] == [0]
    assert plan["models"][0]["fits_all_single"] is True


def test_infeasible_when_reserve_eats_window():
    models = [{"id": "tiny", "context_tokens": 10, "max_output_tokens": 20}]
    plan = plan_prompt_budget(["hi"], models)
    m = plan["models"][0]
    assert m["feasible"] is False and m["reason"] == "no_usable_tokens"
    assert m["prompts"][0]["chunks"] is None
    assert plan["recommended_model"] is None


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, "100",
                                 1.5, -5, 0, 2 ** 70])
def test_bad_context_limits_fail_closed(bad):
    with pytest.raises(PromptBudgetError):
        plan_prompt_budget(["hi"], [{"id": "m", "context_tokens": bad}])


@pytest.mark.parametrize("kwargs", [
    {"reserved_output_tokens": math.nan},
    {"reserved_output_tokens": -1},
    {"overhead_tokens": math.inf},
    {"overhead_tokens": True},
    {"shared_prefix": -3},
    {"shared_prefix": b"\xff\xfe not utf8"},
])
def test_bad_budget_inputs_fail_closed(kwargs):
    with pytest.raises(PromptBudgetError):
        plan_prompt_budget(["hi"], MODELS, **kwargs)


def test_non_utf8_and_huge_and_bad_prompts_fail_closed_without_echo():
    with pytest.raises(PromptBudgetError) as exc:
        plan_prompt_budget([b"\xffSECRETBYTES"], MODELS)
    assert "SECRETBYTES" not in str(exc.value)
    with pytest.raises(PromptBudgetError):
        plan_prompt_budget(["x" * (MAX_PROMPT_BYTES + 1)], MODELS)
    for bad in ([None], [1.5], [True], [-1], [{"tokens": math.nan}],
                [{"id": "a", "tokens": 1}, {"id": "a", "tokens": 2}],
                [{"bogus": 1}], [{"text": "x", "tokens": 3}]):
        with pytest.raises(PromptBudgetError):
            plan_prompt_budget(bad, MODELS)
    with pytest.raises(PromptBudgetError):
        plan_prompt_budget(["hi"], [])
    with pytest.raises(PromptBudgetError):  # duplicate model key
        plan_prompt_budget(["hi"], MODELS + MODELS[:1])


def test_huge_split_counted_not_enumerated():
    plan = plan_prompt_budget([{"tokens": 10 ** 9}], MODELS[:1])
    p = plan["models"][0]["prompts"][0]
    assert p["chunks"] == math.ceil(10 ** 9 / 80)
    assert p["chunk_tokens"] is None  # summary only, no giant list
    assert p["chunk_tokens_max"] == 80


def test_format_plan_is_counts_only():
    text = format_plan(plan_prompt_budget(["hello"], MODELS))
    assert "free-b/big" in text and "recommended" in text
    assert "hello" not in text
