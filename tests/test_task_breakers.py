import copy

import pytest

from megacook.config import validate
from megacook.router import RequestError

OR = "recursive/flint-v1.1:free"


def request(model="auto", content="hi", **kw):
    return {"model": model, "messages": [{"role": "user", "content": content}], **kw}


def completion(usage=None):
    body = {"id": "fake", "object": "chat.completion", "model": "x",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                         "finish_reason": "stop"}]}
    if usage:
        body["usage"] = usage
    return body


def test_identical_request_loop_stops_after_three(router, upstream):
    upstream.responses["openrouter"] = [{"body": completion({"total_tokens": 5})}] * 6
    for _ in range(3):
        router.complete(request("openrouter/" + OR), task_id="loop-1")
    with pytest.raises(RequestError) as ei:
        router.complete(request("openrouter/" + OR), task_id="loop-1")
    assert ei.value.status == 429
    assert ei.value.code == "task_identical_loop"
    # Another task id is unaffected.
    assert router.complete(request("openrouter/" + OR), task_id="loop-2")


def test_identical_loop_counts_only_same_request(router, upstream):
    upstream.responses["openrouter"] = [{"body": completion({"total_tokens": 5})}] * 10
    for i in range(5):
        router.complete(request("openrouter/" + OR, content=f"question {i}"), task_id="loop-3")
    # Distinct content never trips the identical-request breaker.


def test_failover_attempts_do_not_count_as_repeated_requests(router, upstream):
    first = router.resolve("auto")[0][0]
    upstream.responses[first] = [{"status": 500}]
    for _ in range(3):
        router.complete(request(), task_id="fo-1")  # first one fails over (2 attempts, 1 request)
    with pytest.raises(RequestError) as ei:
        router.complete(request(), task_id="fo-1")
    assert ei.value.status == 429
    assert ei.value.code == "task_identical_loop"


def test_attempt_budget_exhausted(router, upstream):
    router.cfg["limits"]["max_attempts_per_task"] = 2
    for name in router.cfg["providers"]:
        upstream.responses[name] = [{"status": 500}] * 40
    with pytest.raises(RequestError) as ei:
        router.complete(request(), task_id="budget-1")
    assert ei.value.status == 429
    assert ei.value.code == "task_attempt_limit"
    assert "2 failed upstream attempts" in str(ei.value)


def test_successful_calls_do_not_consume_attempt_budget(router, upstream):
    router.cfg["limits"]["max_attempts_per_task"] = 2
    upstream.responses["openrouter"] = [{"body": completion({"total_tokens": 5})}] * 10
    for i in range(4):  # 4 good calls: a success must not count against the breaker
        router.complete(request("openrouter/" + OR, content=f"turn {i}"), task_id="good-1")
    assert router.stats()["usage"]["requests"] == 4


def test_without_task_id_no_limit(router, upstream):
    upstream.responses["openrouter"] = [{"body": completion({"total_tokens": 5})}] * 10
    for _ in range(6):
        router.complete(request("openrouter/" + OR))
    assert router.stats()["usage"]["requests"] == 6


def test_limits_config_defaults():
    from megacook.config import DEFAULT_TEMPLATE, load

    cfg = copy.deepcopy(load(DEFAULT_TEMPLATE))
    assert cfg["limits"] == {"max_attempts_per_task": 6, "max_identical_requests_per_task": 3}
    del cfg["limits"]
    filled = validate(cfg)
    assert filled["limits"] == {"max_attempts_per_task": 6,
                                "max_identical_requests_per_task": 3}
