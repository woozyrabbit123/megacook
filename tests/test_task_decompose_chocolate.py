"""Offline task-decomposition plan: context-fit chunks, waves, merge tree.

No dispatch, no prompt echo.  Models are plain declared specs, as in config.
"""
import copy
import hashlib
import json
import math

import pytest

from megacook import task_decompose as td
from megacook.batch import MAX_PROMPT_CHARS
from megacook.context import MESSAGE_OVERHEAD_TOKENS, estimate_text_tokens

SECRET = "SECRET-PROMPT-MARKER-9f3a"


def model(provider, mid, context, **kw):
    return {"provider": provider, "id": mid, "context_tokens": context, **kw}


def big_text(paras=120):
    return "\n\n".join(
        f"Paragraph {i} {SECRET} " + ("word " * 60) for i in range(paras))


MODELS = [model("alpha", "big", 4000), model("beta", "mid", 2000),
          model("gamma", "small", 900)]


_DEFAULT = object()


def plan(text=_DEFAULT, models=_DEFAULT, **kw):
    kw.setdefault("reserved_output_tokens", 200)
    kw.setdefault("overhead_tokens", 50)
    return td.plan_task_decomposition(
        big_text() if text is _DEFAULT else text,
        copy.deepcopy(MODELS) if models is _DEFAULT else models, **kw)


def test_oversized_task_splits_into_fitting_chunks_with_merge_and_waves():
    text = big_text()
    p = plan(text)
    assert p["dispatched"] is False
    assert p["fits_single_model"] is False
    assert p["description"]["chars"] == len(text)
    assert p["description"]["sha256"] == hashlib.sha256(
        text.encode()).hexdigest()
    assert p["description"]["estimated_tokens"] == estimate_text_tokens(text)
    chunks = p["sub_jobs"]
    assert len(chunks) > 3
    # Exact partition of the description, in dependency (offset) order.
    assert chunks[0]["start"] == 0 and chunks[-1]["end"] == len(text)
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur["start"] == prev["end"]
    specs = {f"{m['provider']}/{m['model']}": m for m in p["eligible_models"]}
    for c in chunks:
        piece = text[c["start"]:c["end"]]
        assert c["chars"] == len(piece)
        assert c["sha256"] == hashlib.sha256(piece.encode()).hexdigest()
        assert c["estimated_tokens"] == estimate_text_tokens(piece)
        assert c["depends_on"] == []
        # Fits its primary model and every model listed as eligible.
        assert c["eligible_models"]
        for key in c["eligible_models"]:
            spec = specs[key]
            assert c["estimated_tokens"] <= spec["usable_input_tokens"]
            assert (c["estimated_tokens"] + MESSAGE_OVERHEAD_TOKENS + 50
                    + spec["reserved_output_tokens"]
                    <= spec["context_tokens"])
        assert f"{c['model']['provider']}/{c['model']['model']}" \
            in c["eligible_models"]
    # Merge tree: final merge transitively depends on every chunk, all
    # dependencies sit in strictly earlier waves, waves respect capacity
    # and one job per model per wave.
    assert p["merge_jobs"] and p["merge_job_id"] == p["merge_jobs"][-1]["id"]
    jobs = {j["id"]: j for j in chunks + p["merge_jobs"]}
    seen, stack = set(), [p["merge_job_id"]]
    while stack:
        jid = stack.pop()
        if jid not in seen:
            seen.add(jid)
            stack.extend(jobs[jid]["depends_on"])
    assert {c["id"] for c in chunks} <= seen
    for j in jobs.values():
        for dep in j["depends_on"]:
            assert jobs[dep]["wave"] < j["wave"]
    flat = [jid for wave in p["waves"] for jid in wave]
    assert sorted(flat) == sorted(jobs)
    for wave in p["waves"]:
        assert len(wave) <= p["totals"]["max_parallel"]
        keys = [f"{jobs[j]['model']['provider']}/{jobs[j]['model']['model']}"
                for j in wave]
        assert len(keys) == len(set(keys))
        assert all(jobs[j]["wave"] == p["waves"].index(wave) for j in wave)
    for m in p["merge_jobs"]:
        spec = specs[f"{m['model']['provider']}/{m['model']['model']}"]
        assert m["estimated_input_tokens"] <= spec["usable_input_tokens"]
        assert m["input_count"] == len(m["depends_on"]) >= 2
    assert p["totals"]["total_jobs"] == len(jobs)
    assert p["totals"]["estimated_calls"] == len(jobs)
    json.dumps(p)  # plain JSON-serialisable plan


def test_prompt_text_never_echoed_in_plan_or_errors():
    p = plan()
    assert SECRET not in json.dumps(p)
    with pytest.raises(td.DecompositionError) as exc:
        plan(models=[model("alpha", "big", float("nan"))])
    assert SECRET not in str(exc.value)


def test_task_that_fits_is_one_job_without_merge():
    p = plan("short task", [model("alpha", "big", 4000),
                            model("beta", "mid", 2000)])
    assert p["fits_single_model"] is True
    assert len(p["sub_jobs"]) == 1 and p["merge_jobs"] == []
    assert p["merge_job_id"] is None and p["waves"] == [[p["sub_jobs"][0]["id"]]]
    assert set(p["sub_jobs"][0]["eligible_models"]) == {"alpha/big", "beta/mid"}


def test_models_that_cannot_fit_or_have_unknown_context_are_excluded():
    models = [model("alpha", "big", 4000),
              model("tiny", "wee", 260),          # usable < minimum chunk
              {"provider": "mystery", "id": "unknown"},  # no context declared
              model("beta", "mid", 2000)]
    p = plan(models=models)
    reasons = {f"{m['provider']}/{m['model']}": m["reason"]
               for m in p["excluded_models"]}
    assert reasons == {"tiny/wee": "context_too_small",
                       "mystery/unknown": "missing_context_tokens"}
    used = {f"{j['model']['provider']}/{j['model']['model']}"
            for j in p["sub_jobs"] + p["merge_jobs"]}
    assert used <= {"alpha/big", "beta/mid"}


def test_no_eligible_model_fails_closed():
    with pytest.raises(td.DecompositionError):
        plan(models=[model("tiny", "wee", 260)])
    with pytest.raises(td.DecompositionError):
        plan(models=[])


def test_max_output_tokens_caps_reserved_output_like_router():
    p = plan("x " * 500, [model("alpha", "big", 1000, max_output_tokens=64)],
             reserved_output_tokens=500)
    spec = p["eligible_models"][0]
    assert spec["reserved_output_tokens"] == 64
    assert spec["usable_input_tokens"] == \
        1000 - 64 - 50 - MESSAGE_OVERHEAD_TOKENS


def test_task_class_from_routing_and_provider_allowlist_exclusion():
    cfg = {"routing": {}, "providers": {
        "alpha": {"allowed_classes": ["chat"]},
        "beta": {"allowed_classes": ["code", "chat"]}}}
    text = "def f():\n    return 1\n" + ("# pad\n" * 400)
    p = plan(text, [model("alpha", "big", 4000), model("beta", "mid", 2000)],
             cfg=cfg)
    assert p["task_class"] == "code"
    assert [m["provider"] for m in p["eligible_models"]] == ["beta"]
    assert p["excluded_models"][0]["reason"] == "task_class_not_allowed"


def test_hierarchical_merge_when_many_chunks():
    models = [model("alpha", "a", 700), model("beta", "b", 700)]
    p = plan(big_text(60), models, merge_input_tokens_per_job=128)
    assert len(p["sub_jobs"]) >= 8
    assert len(p["merge_jobs"]) >= 3  # tree, not one impossible merge
    assert p["merge_jobs"][-1]["depends_on"]


def test_max_parallel_one_serialises_waves():
    p = plan(max_parallel=1)
    assert all(len(w) == 1 for w in p["waves"])
    assert len(p["waves"]) == p["totals"]["total_jobs"]


def test_non_ascii_chunks_still_fit():
    text = "漢字テスト。" * 3000
    p = plan(text, [model("alpha", "big", 1500), model("beta", "mid", 1200)])
    assert len(p["sub_jobs"]) > 1
    for c in p["sub_jobs"]:
        assert c["estimated_tokens"] == estimate_text_tokens(
            text[c["start"]:c["end"]])
        assert c["bytes"] == len(text[c["start"]:c["end"]].encode())


def test_deterministic_and_inputs_not_mutated():
    models = copy.deepcopy(MODELS)
    cfg = {"routing": {}, "providers": {"alpha": {}, "beta": {}, "gamma": {}}}
    before = (copy.deepcopy(models), copy.deepcopy(cfg))
    a = plan(models=models, cfg=cfg)
    b = plan(models=copy.deepcopy(MODELS), cfg=copy.deepcopy(cfg))
    assert a == b and (models, cfg) == before


@pytest.mark.parametrize("bad", ["", "   \n\t", None, 123, b"bytes", ["x"]])
def test_empty_or_non_text_description_fails_closed(bad):
    with pytest.raises(td.DecompositionError):
        plan(bad)


def test_huge_description_fails_closed():
    with pytest.raises(td.DecompositionError):
        plan("x" * (MAX_PROMPT_CHARS + 1))


@pytest.mark.parametrize("kw", [
    {"reserved_output_tokens": float("nan")},
    {"reserved_output_tokens": float("inf")},
    {"reserved_output_tokens": True},
    {"reserved_output_tokens": -1},
    {"reserved_output_tokens": 10 ** 400},
    {"overhead_tokens": float("nan")},
    {"overhead_tokens": "50"},
    {"max_parallel": 0},
    {"max_parallel": float("nan")},
    {"max_parallel": 10 ** 400},
    {"max_parallel": 65},
    {"merge_input_tokens_per_job": 0},
    {"merge_input_tokens_per_job": float("inf")},
    {"task_class": "nonsense"},
    {"task_class": 7},
])
def test_bad_numeric_or_class_inputs_fail_closed(kw):
    with pytest.raises(td.DecompositionError):
        plan(**kw)


@pytest.mark.parametrize("models", [
    [model("alpha", "big", float("nan"))],
    [model("alpha", "big", float("inf"))],
    [model("alpha", "big", True)],
    [model("alpha", "big", "4000")],
    [model("alpha", "big", 10 ** 400)],
    [model("alpha", "big", 0)],
    [model("alpha", "big", -5)],
    [model("alpha", "big", 4000, max_output_tokens=float("nan"))],
    [model("alpha", "big", 4000), model("alpha", "big", 2000)],  # duplicate
    [model("", "big", 4000)],
    [model("alpha", "", 4000)],
    [model("al pha", "big", 4000)],
    [{"provider": "alpha", "context_tokens": 4000}],  # no id
    ["alpha/big"],
    [None],
    "alpha/big",
    None,
])
def test_bad_model_specs_fail_closed(models):
    with pytest.raises(td.DecompositionError):
        plan(models=models)


def test_bad_cfg_fails_closed_without_echo():
    for cfg in ("nope", {"providers": []}, {"routing": []},
                {"providers": {"alpha": "nope"}}):
        with pytest.raises(td.DecompositionError):
            plan(cfg=cfg)


def test_chunk_count_cap_fails_closed(monkeypatch):
    monkeypatch.setattr(td, "MAX_SUB_JOBS", 3)
    with pytest.raises(td.DecompositionError):
        plan()


def test_module_dispatches_nothing():
    import pathlib
    src = pathlib.Path(td.__file__).read_text()
    for banned in ("urllib", "socket", "subprocess", "requests", "http.client"):
        assert banned not in src
    assert not math.isnan(plan()["totals"]["total_jobs"])


def test_unknown_provider_in_cfg_is_excluded_not_assumed_allowed():
    cfg = {"routing": {}, "providers": {"beta": {}}}
    p = plan(models=[model("alpha", "big", 4000), model("beta", "mid", 2000)],
             cfg=cfg)
    assert [m["provider"] for m in p["eligible_models"]] == ["beta"]
    assert p["excluded_models"][0]["reason"] == "unknown_provider"


def test_merge_cap_shrinks_to_fit_largest_window():
    # Usable = 400-200-50-4 = 146; requested cap 10_000 cannot merge two.
    p = plan(big_text(20), [model("alpha", "a", 400), model("beta", "b", 400)],
             merge_input_tokens_per_job=10_000)
    assert p["merge_jobs"]
    for m in p["merge_jobs"]:
        assert m["merge_input_cap_tokens"] == 73
        assert m["estimated_input_tokens"] <= 146


def test_single_chunk_only_lists_models_that_fit_it():
    p = plan("word " * 400, [model("alpha", "big", 4000),
                              model("beta", "mid", 600)])
    assert len(p["sub_jobs"]) == 1
    assert p["sub_jobs"][0]["eligible_models"] == ["alpha/big"]
