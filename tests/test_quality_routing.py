"""Quality-aware routing (#250): eval runner, scoring, reorder, privacy."""
import json

import pytest

from megacook.config import state_dir
from megacook.quality import (
    BUILTIN_CASES, EvalCallError, QualityError, QualityStore, explain_order,
    grade_response, load_cases, normalize_category, quality_order, run_eval,
)

A = "openrouter/recursive/flint-v1.1:free"
B = "openrouter/example/second:free"
PAIR_A = ("openrouter", "recursive/flint-v1.1:free")
PAIR_B = ("openrouter", "example/second:free")


def resp(content="yes", model=None, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    out = {"choices": [{"message": message, "finish_reason": "stop"}]}
    if model:
        out["model"] = model
    return out


def seed(store, model, category, scores, catastrophic=0):
    for i, score in enumerate(scores):
        store.record(model, category, score, source="eval",
                     catastrophic=i < catastrophic)


@pytest.fixture
def qstore(tmp_path, clock):
    return QualityStore(tmp_path / "quality.json", clock=clock)


# --- built-in set + grading ---------------------------------------------------

def test_builtin_set_covers_required_categories_and_grades():
    categories = {c["category"] for c in BUILTIN_CASES}
    assert {"code", "extraction", "reasoning", "tool_calling",
            "summarising"} <= categories
    by_id = {c["id"]: c for c in load_cases()}
    assert grade_response(by_id["reason-logic"], resp("yes"))[0]
    assert not grade_response(by_id["reason-logic"], resp("no"))[0]
    assert grade_response(
        by_id["extract-json-fields"],
        resp('{"name": "Ada Lovelace", "age": 36, "city": "London"}'))[0]
    assert grade_response(
        by_id["code-add-function"],
        resp("def add(a, b):\n    return a + b"))[0]
    assert grade_response(
        by_id["summarise-key-facts"],
        resp("In 1969 Houston landed astronauts on the Moon."))[0]
    good_tool = resp("", tool_calls=[{"function": {
        "name": "get_weather", "arguments": '{"city": "Paris"}'}}])
    assert grade_response(by_id["tool-weather-call"], good_tool) == (True, "ok", False)
    # Invalid tool calls are catastrophic, not ordinary failures.
    passed, _, catastrophic = grade_response(by_id["tool-weather-call"], resp("sunny"))
    assert not passed and catastrophic
    bad_args = resp("", tool_calls=[{"function": {
        "name": "get_weather", "arguments": "not json"}}])
    assert grade_response(by_id["tool-weather-call"], bad_args)[2]


def test_user_set_extends_builtin_and_aliases_normalise(tmp_path):
    path = tmp_path / "mine.jsonl"
    path.write_text(json.dumps({
        "id": "my-coding-check", "category": "coding", "prompt": "say ok",
        "oracle": {"type": "equals", "expected": "ok"}}) + "\n")
    cases = load_cases(path)
    assert len(cases) == len(BUILTIN_CASES) + 1
    assert cases[-1]["category"] == "code"
    assert normalize_category("summarisation") == "summarising"
    with pytest.raises(QualityError):
        load_cases(path, include_builtin=False) and load_cases(
            _dup(path, tmp_path))


def _dup(path, tmp_path):
    dup = tmp_path / "dup.jsonl"
    dup.write_text(path.read_text() + path.read_text())
    return dup


# --- eval runner: cap, resume, mismatch, quota --------------------------------

def test_eval_run_respects_cap_and_resumes(qstore):
    cases = load_cases()[:4]
    calls = []

    def caller(model, case):
        calls.append((model, case["id"]))
        return resp("yes", model=model)

    first = run_eval([A], cases, max_calls=2, quality_store=qstore, caller=caller)
    assert first["calls"] == 2 and first["stopped_reason"] == "max_calls"
    assert first["remaining"] == 2
    second = run_eval([A], cases, max_calls=10, quality_store=qstore, caller=caller)
    assert second["calls"] == 2 and second["skipped_completed"] == 2
    assert second["stopped_reason"] == "complete" and second["remaining"] == 0
    assert len(calls) == 4  # completed cases never spend another call
    with pytest.raises(QualityError):
        run_eval([A], cases, max_calls=0, quality_store=qstore, caller=caller)


def test_eval_mismatch_is_skipped_not_credited_and_retried_on_resume(qstore):
    cases = load_cases()[:1]

    def failover(model, case):
        return resp("yes", model="someone/else:free")

    out = run_eval([A], cases, max_calls=5, quality_store=qstore, caller=failover)
    assert out["skipped_mismatch"] == 1 and out["passed"] == 0
    assert qstore.summary(A, cases[0]["category"])["samples"] == 0
    # Not marked completed: a resume retries it and can credit the right model.
    out = run_eval([A], cases, max_calls=5, quality_store=qstore,
                   caller=lambda m, c: resp("def add(a, b):\n    return a + b",
                                            model=m))
    assert out["passed"] == 1
    assert qstore.summary(A, "code")["samples"] == 1


def test_eval_quota_exhaustion_stops_and_resumes(qstore):
    cases = load_cases()[:3]
    state = {"n": 0}

    def flaky(model, case):
        state["n"] += 1
        if state["n"] == 2:
            raise EvalCallError("router HTTP 429: quota", status=429)
        return resp("yes", model=model)

    out = run_eval([A], cases, max_calls=10, quality_store=qstore, caller=flaky)
    assert out["stopped_reason"] == "quota_exhausted" and out["calls"] == 2
    out = run_eval([A], cases, max_calls=10, quality_store=qstore,
                   caller=lambda m, c: resp("yes", model=m))
    assert out["skipped_completed"] == 1 and out["calls"] == 2
    assert out["stopped_reason"] == "complete"


def test_eval_store_has_scores_counts_timestamps_and_no_text(qstore, clock):
    cases = load_cases()[:2]
    run_eval([A], cases, max_calls=5, quality_store=qstore,
             caller=lambda m, c: resp("secret answer text", model=m))
    raw = qstore.path.read_text()
    assert "secret answer text" not in raw
    assert cases[0]["prompt"] not in raw
    summary = qstore.summary(A, "code")
    assert summary["samples"] == 2 and summary["last_at"] == clock.now


# --- scoring: decay, minimum samples, catastrophic scope ----------------------

def test_scores_decay_toward_prior_and_below_min_samples(qstore, clock):
    seed(qstore, A, "code", [1.0] * 6)
    fresh = qstore.summary(A, "code", half_life_seconds=100, min_samples=3)
    assert fresh["quality"] > 0.9 and fresh["sufficient"]
    clock.advance(100 * 10)  # ten half-lives
    stale = qstore.summary(A, "code", half_life_seconds=100, min_samples=3)
    assert abs(stale["quality"] - 0.5) < 0.01
    assert not stale["sufficient"]


def test_minimum_samples_keep_existing_order(qstore):
    seed(qstore, B, "code", [1.0, 1.0])  # below the default minimum of 3
    rows = explain_order([PAIR_A, PAIR_B], category="code",
                         quality_store=qstore, cfg={})
    assert [r["model"] for r in rows] == [A, B]
    assert rows[1]["sufficient"] is False
    seed(qstore, B, "code", [1.0, 1.0, 1.0])
    rows = explain_order([PAIR_A, PAIR_B], category="code",
                         quality_store=qstore, cfg={})
    assert [r["model"] for r in rows] == [B, A]


def test_different_orders_for_different_task_classes(qstore):
    seed(qstore, A, "code", [1.0] * 5)
    seed(qstore, B, "code", [0.0] * 5)
    seed(qstore, A, "summarising", [0.0] * 5)
    seed(qstore, B, "summarising", [1.0] * 5)
    assert quality_order([PAIR_B, PAIR_A], category="code",
                         quality_store=qstore, cfg={})[0] == PAIR_A
    assert quality_order([PAIR_A, PAIR_B], category="summarising",
                         quality_store=qstore, cfg={})[0] == PAIR_B


def test_catastrophic_tool_calls_demote_only_that_class(qstore):
    seed(qstore, A, "tool_calling", [1.0] * 5)
    seed(qstore, B, "tool_calling", [0.0, 0.0, 1.0, 1.0, 1.0], catastrophic=2)
    seed(qstore, B, "code", [1.0] * 5)
    seed(qstore, A, "code", [0.0] * 5)
    rows = explain_order([PAIR_B, PAIR_A], category="tool_calling",
                         quality_store=qstore, cfg={})
    assert rows[0]["model"] == A
    assert rows[1]["catastrophic"] == 2 and rows[1]["catastrophic_factor"] == 0.5
    # The same model is untouched for coding.
    assert quality_order([PAIR_A, PAIR_B], category="code",
                         quality_store=qstore, cfg={})[0] == PAIR_B


def test_explain_shows_quality_latency_and_health(qstore):
    seed(qstore, A, "code", [1.0] * 4)
    rows = explain_order(
        [PAIR_A, PAIR_B], category="code", quality_store=qstore, cfg={},
        base_scores={A: 0.9, B: 0.9},
        health={"openrouter": {"score": 0.8, "demoted": False}},
        latencies={A: 1.5, B: 2.5})
    row = rows[0]
    assert row["model"] == A and row["quality"] > 0.8
    assert row["p50_latency_seconds"] == 1.5 and row["health_score"] == 0.8
    assert row["combined"] > rows[1]["combined"]


# --- router integration ---------------------------------------------------------

def only(cfg, *names):
    for name, provider in cfg["providers"].items():
        provider["enabled"] = name in names


def two_openrouter_models(cfg):
    only(cfg, "openrouter")
    models = cfg["providers"]["openrouter"]["models"]
    models.append({**models[0], "id": "example/second:free"})
    cfg["ranking"]["quality_aware"] = True
    cfg["routing"]["prefer"] = {}


def qstore_for(cfg, clock):
    return QualityStore(state_dir(cfg) / "quality.json", clock=clock)


def test_auto_uses_quality_but_explicit_model_unchanged(cfg, router, upstream, clock):
    two_openrouter_models(cfg)
    seed(qstore_for(cfg, clock), B, "chat", [1.0] * 5)
    seed(qstore_for(cfg, clock), A, "chat", [0.0] * 5)
    selected, _ = router.complete(
        {"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert selected == B
    selected, _ = router.complete(
        {"model": A, "messages": [{"role": "user", "content": "hi"}]})
    assert selected == A  # explicit requests are never reordered


def test_quality_aware_off_keeps_existing_order(cfg, router, upstream, clock):
    two_openrouter_models(cfg)
    cfg["ranking"]["quality_aware"] = False
    seed(qstore_for(cfg, clock), B, "chat", [1.0] * 5)
    seed(qstore_for(cfg, clock), A, "chat", [0.0] * 5)
    selected, _ = router.complete(
        {"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert selected == A


def test_privacy_still_filters_highest_scoring_model(cfg, router, upstream, clock):
    only(cfg, "openrouter", "groq")
    cfg["ranking"]["quality_aware"] = True
    cfg["routing"]["prefer"] = {}
    cfg["security"]["private_providers"] = ["groq"]
    groq_model = "groq/" + cfg["providers"]["groq"]["models"][0]["id"]
    # The openrouter model is by far the best measured; privacy must win.
    seed(qstore_for(cfg, clock), A, "chat", [1.0] * 6)
    seed(qstore_for(cfg, clock), groq_model, "chat", [0.0] * 6)
    selected, _ = router.complete(
        {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        headers={"X-Megacook-Trust": "private"})
    assert selected.startswith("groq/")
    assert selected != A
    assert {c["provider"] for c in upstream.calls} == {"groq"}


def test_rank_explain_via_router(cfg, router, clock):
    two_openrouter_models(cfg)
    seed(qstore_for(cfg, clock), B, "code", [1.0] * 5)
    rows = router.explain_rank("code")
    assert rows[0]["model"] == B
    assert {"quality", "health_score", "p50_latency_seconds",
            "combined", "samples"} <= set(rows[0])


# --- CLI + live outcomes --------------------------------------------------------

def test_cli_eval_requires_max_calls(capsys):
    from megacook.cli import main
    with pytest.raises(SystemExit) as exc:
        main(["eval", "run", "--models", A])
    assert exc.value.code == 2


def test_live_task_outcome_updates_quality_without_text(cfg, router, clock):
    only(cfg, "openrouter")
    cfg["ranking"]["quality_live_outcomes"] = True
    from megacook.server import make_server
    import threading
    import urllib.request
    server = make_server(router, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        body = json.dumps({
            "task_id": "t1", "success": True, "model": A,
            "task_class": "coding", "prompt": "do not store me",
            "response": "or me"}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/megacook/task", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=5) as response:
            payload = json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()
    assert payload["quality_recorded"] is True
    store = qstore_for(cfg, clock)
    assert store.summary(A, "code")["samples"] == 1
    raw = store.path.read_text()
    assert "do not store me" not in raw and "or me" not in raw


def test_live_outcome_ignored_without_opt_in(cfg, router, clock):
    only(cfg, "openrouter")
    cfg["ranking"]["quality_live_outcomes"] = False
    from megacook.server import make_server
    import threading
    import urllib.request
    server = make_server(router, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        body = json.dumps({"task_id": "t2", "success": True, "model": A,
                           "task_class": "code"}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/megacook/task", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=5) as response:
            payload = json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()
    assert payload["quality_recorded"] is False
    assert qstore_for(cfg, clock).summary(A, "code")["samples"] == 0
