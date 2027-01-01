"""Per worker call: a model call that hits 429 or 503 retries with short backoff
or fails over to the next free model instead of failing the call.

Contract:
- an explicitly requested model is tried first; on a transient 429/503 the
  router fails over to the next free model in the normal order (task class,
  ranking, adaptive health), skipping cohere;
- any other error answer from an explicitly requested model (400, 404, hard
  disable, model-not-found, out of local quota/budget) is reported as before —
  the call does not quietly drift to another model;
- a call that only saw 429/503 waits out the shortest cooldown (when it is at
  most retry.max_wait_seconds) and walks the chain again, up to
  retry.max_retries times;
- failover targets pass exactly the same policy gates as an auto request, and
  a refused private request is never rescued by a failover target.
"""
import tomllib

import pytest

from megacook.config import DEFAULT_TEMPLATE, ConfigError, validate
from megacook.router import RequestError, Router
from megacook.store import Store

OR = "recursive/flint-v1.1:free"
SECOND = "example/second:free"
GEMINI = "gemini-3.5-flash-lite"
PINNED = "openrouter/" + OR
LABEL = {"X-Megacook-Content-Source": "code"}


def request(model="auto", content="print(1)", **kw):
    body = {"model": model, "messages": [{"role": "user", "content": content}]}
    body.update(kw)
    return body


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


def add_model(cfg, mid=SECOND, provider="openrouter"):
    models = cfg["providers"][provider]["models"]
    models.append({**models[0], "id": mid})


# --------------------------------------------------------------- config

def test_retry_config_defaults_and_validation():
    with DEFAULT_TEMPLATE.open("rb") as fh:
        raw = tomllib.load(fh)
    cfg = validate(raw)
    assert cfg["retry"] == {"enabled": True, "max_retries": 2, "max_wait_seconds": 8.0,
                            "queue_when_exhausted": False, "queue_max_wait_seconds": 0}

    raw.pop("retry")  # absent section still gets the same defaults
    assert validate(raw)["retry"] == cfg["retry"]

    for section, bad in (("max_retries", -1), ("max_retries", 11),
                         ("max_wait_seconds", -1.0), ("max_wait_seconds", 61.0),
                         ("enabled", "yes")):
        with DEFAULT_TEMPLATE.open("rb") as fh:
            broken = tomllib.load(fh)
        broken["retry"][section] = bad
        with pytest.raises(ConfigError):
            validate(broken)


# ------------------------------------------------- pinned model failover

def test_pinned_429_fails_over_to_the_next_free_model(cfg, router, store, upstream, clock, sleeps):
    only(cfg, "openrouter")
    add_model(cfg)
    upstream.responses["openrouter"] = [{"status": 429}]
    selected, _ = router.complete(request(PINNED))
    assert selected == "openrouter/" + SECOND
    assert [c["body"]["model"] for c in upstream.calls] == [OR, SECOND]
    assert store.status("openrouter", OR)["cooling_until"] - clock.now == 2.0
    assert sleeps == []  # failover answered at once, nothing to wait for


def test_pinned_503_fails_over_to_the_next_provider(cfg, router, upstream, sleeps):
    only(cfg, "openrouter", "gemini")
    upstream.responses["openrouter"] = [{"status": 503}]
    selected, _ = router.complete(request(PINNED))
    assert selected == "gemini/" + GEMINI
    assert [c["provider"] for c in upstream.calls] == ["openrouter", "gemini"]
    assert sleeps == []


def test_pinned_go_model_429_fails_over_to_the_next_go_model(cfg, upstream, clock):
    only(cfg, "opencode-go")
    store = Store(cfg, clock)
    router = Router(cfg, store, transport=upstream.transport,
                    env={"OPENCODE_GO_API_KEY": "test-opencode-go"}, rand=lambda: 0.5,
                    sleep=lambda s: None)
    upstream.responses["opencode-go"] = [{"status": 429, "headers": {"Retry-After": "30"}}]
    selected, _ = router.complete(request("opencode-go/deepseek-v4.1-flash"), headers=LABEL)
    assert selected == "opencode-go/hy4-flash"
    assert [c["body"]["model"] for c in upstream.calls] == ["deepseek-v4.1-flash", "hy4-flash"]


def test_pinned_model_cooling_from_an_earlier_429_still_fails_over(
        cfg, router, upstream, sleeps):
    only(cfg, "openrouter")
    add_model(cfg)
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "30"}}]
    first, _ = router.complete(request(PINNED))  # OR 429s -> SECOND answers
    assert first == "openrouter/" + SECOND
    seen = len(upstream.calls)
    second, _ = router.complete(request(PINNED))  # OR still cooling: not called again
    assert second == "openrouter/" + SECOND
    assert [c["body"]["model"] for c in upstream.calls[seen:]] == [SECOND]
    assert sleeps == []


def test_pinned_call_retries_the_same_model_after_a_short_cooldown(
        cfg, router, upstream, clock, sleeps):
    only(cfg, "openrouter")  # single free model: no other target, so retry is the only way
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "1"}},
                                        {"status": 200}]
    selected, _ = router.complete(request(PINNED))
    assert selected == PINNED
    assert [c["body"]["model"] for c in upstream.calls] == [OR, OR]
    assert sleeps == [2.0]  # backoff_base 2.0 * jitter 1.0, longer than Retry-After 1


def test_pinned_streaming_call_fails_over_after_429(cfg, router, upstream, sleeps):
    only(cfg, "openrouter", "gemini")
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "30"}}]
    selected, events = router.complete(request(PINNED, stream=True))
    assert selected == "gemini/" + GEMINI
    assert events
    assert sleeps == []


# ------------------------------------- pinned model: real errors are reported

def test_pinned_400_is_reported_and_not_answered_by_another_model(
        cfg, router, upstream, sleeps):
    only(cfg, "openrouter", "gemini")
    upstream.responses["openrouter"] = [{"status": 400}]
    with pytest.raises(RequestError) as err:
        router.complete(request(PINNED))
    assert err.value.status == 503
    assert "400" in str(err.value)
    assert [c["provider"] for c in upstream.calls] == ["openrouter"]
    assert sleeps == []


def test_pinned_model_not_found_is_not_failed_over(cfg, router, upstream, sleeps):
    only(cfg, "openrouter", "gemini")
    upstream.responses["openrouter"] = [{"status": 404}]
    with pytest.raises(RequestError) as err:
        router.complete(request(PINNED))
    assert err.value.status == 503
    assert [c["provider"] for c in upstream.calls] == ["openrouter"]
    assert sleeps == []


def test_pinned_model_out_of_daily_budget_is_not_failed_over(cfg, router, store, upstream, sleeps):
    cf = "@cf/openai/gpt-oss-20b"
    only(cfg, "cloudflare", "gemini")
    router.complete(request("cloudflare/" + cf))
    used = store.quota_snapshot()["cloudflare"]["buckets"]["neurons:cloudflare"]["daily_used"]
    cfg["providers"]["cloudflare"]["neurons_daily"] = int(used)
    upstream.responses["gemini"] = [{"status": 200}]
    with pytest.raises(RequestError) as err:
        router.complete(request("cloudflare/" + cf))
    assert err.value.status == 503
    assert [c["provider"] for c in upstream.calls] == ["cloudflare"]  # gemini never asked
    assert sleeps == []


# ----------------------------------------------------- auto call retry path

def test_auto_call_waits_out_a_short_cooldown_and_retries(cfg, router, upstream, sleeps):
    only(cfg, "openrouter")
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "1"}},
                                        {"status": 200}]
    selected, _ = router.complete(request())
    assert selected == "openrouter/" + OR
    assert [c["body"]["model"] for c in upstream.calls] == [OR, OR]
    assert sleeps == [2.0]


def test_no_retry_when_the_cooldown_exceeds_the_wait_cap(cfg, router, upstream, sleeps):
    only(cfg, "openrouter")
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "30"}}]
    with pytest.raises(RequestError) as err:
        router.complete(request())
    assert err.value.status == 503
    assert err.value.code == "no_free_model_available"
    assert len(upstream.calls) == 1
    assert sleeps == []


def test_retries_are_bounded_by_max_retries(cfg, router, upstream, sleeps):
    only(cfg, "openrouter")
    cfg["retry"]["max_retries"] = 1
    upstream.responses["openrouter"] = [{"status": 503}, {"status": 503}, {"status": 503}]
    with pytest.raises(RequestError) as err:
        router.complete(request())
    assert err.value.status == 503
    assert len(upstream.calls) == 2  # first pass + one retry
    assert sleeps == [2.0]


def test_max_retries_zero_means_no_wait(cfg, router, upstream, sleeps):
    only(cfg, "openrouter")
    cfg["retry"]["max_retries"] = 0
    upstream.responses["openrouter"] = [{"status": 429}, {"status": 200}]
    with pytest.raises(RequestError):
        router.complete(request())
    assert len(upstream.calls) == 1
    assert sleeps == []


def test_non_transient_errors_are_never_retried(cfg, router, upstream, sleeps):
    only(cfg, "openrouter")
    upstream.responses["openrouter"] = [{"status": 500}, {"status": 200}]
    with pytest.raises(RequestError):
        router.complete(request())
    assert len(upstream.calls) == 1
    assert sleeps == []


def test_retry_can_be_switched_off(cfg, router, upstream, sleeps):
    only(cfg, "openrouter")
    cfg["retry"]["enabled"] = False
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "1"}},
                                        {"status": 200}]
    with pytest.raises(RequestError):
        router.complete(request())
    assert len(upstream.calls) == 1
    assert sleeps == []


def test_pinned_failover_can_be_switched_off(cfg, router, upstream, sleeps):
    only(cfg, "openrouter", "gemini")
    cfg["retry"]["enabled"] = False
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "1"}}]
    with pytest.raises(RequestError):
        router.complete(request(PINNED))
    assert [c["provider"] for c in upstream.calls] == ["openrouter"]
    assert sleeps == []


# ---------------------------------------------- policy gates on failover targets

def test_pinned_failover_never_crosses_into_a_provider_refused_for_the_request(
        cfg, router, upstream, sleeps):
    only(cfg, "openrouter", "zai")  # zai needs a non-personal content label
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "30"}}]
    with pytest.raises(RequestError) as err:
        router.complete(request(PINNED))
    assert err.value.status == 503
    assert [c["provider"] for c in upstream.calls] == ["openrouter"]
    assert sleeps == []


def test_pinned_failover_never_crosses_into_a_provider_refused_for_the_task_class(
        cfg, router, upstream, sleeps):
    only(cfg, "openrouter", "zai")  # zai is only allowed for drafting/summarising/extraction
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "30"}}]
    headers = {**LABEL, "X-Megacook-Task": "chat"}
    with pytest.raises(RequestError) as err:
        router.complete(request(PINNED), headers=headers)
    assert err.value.status == 503
    assert [c["provider"] for c in upstream.calls] == ["openrouter"]
    assert sleeps == []


def test_refused_private_request_is_not_rescued_by_a_failover_target(cfg, router, upstream):
    only(cfg, "openrouter", "gemini")
    cfg["security"]["private_providers"] = ["gemini"]
    upstream.responses["openrouter"] = [{"status": 429}]
    with pytest.raises(RequestError) as err:
        router.complete(request(PINNED),
                        headers={"X-Megacook-Trust": "private", "X-Megacook-Agent": "ag"})
    assert err.value.code == "private_provider_required"
    assert upstream.calls == []


def test_cohere_is_never_a_failover_target(cfg, router, upstream, sleeps):
    only(cfg, "openrouter", "cohere")
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "30"}}]
    with pytest.raises(RequestError) as err:
        router.complete(request(PINNED))
    assert err.value.status == 503
    assert [c["provider"] for c in upstream.calls] == ["openrouter"]
    assert sleeps == []


# ------------------------------------- per-task attempt budget is honoured

def _all_three_429(upstream):
    upstream.responses["openrouter"] = [{"status": 429} for _ in range(20)]
    upstream.responses["gemini"] = [{"status": 429} for _ in range(20)]


@pytest.mark.parametrize("budget", [3, 4, 5, 6])
def test_retry_loop_honours_task_attempt_budget(cfg, router, upstream, sleeps, budget):
    """Task-scoped 3-candidate 429 storm: retries never exceed the budget and
    fail with the same 503 no_free_model_available as a call with retry off."""
    only(cfg, "openrouter", "gemini")
    add_model(cfg)  # openrouter x2 + gemini: three candidates
    _all_three_429(upstream)
    cfg["limits"]["max_attempts_per_task"] = budget
    with pytest.raises(RequestError) as err:
        router.complete(request(), task_id="budget-on")
    assert len(upstream.calls) <= budget
    assert err.value.status == 503
    assert err.value.code == "no_free_model_available"
    assert "task_attempt_limit" not in str(err.value)

    # Same request, retry off, fresh task id: identical final error.
    cfg["retry"]["enabled"] = False
    with pytest.raises(RequestError) as off:
        router.complete(request(), task_id="budget-off")
    assert (off.value.status, off.value.code) == (err.value.status, err.value.code)


def test_retry_loop_default_budget_makes_six_calls_not_seven(
        cfg, router, upstream, sleeps):
    """Sentinel's repro: default budget 6, 3 candidates all 429. The retry
    passes stay inside the budget (6 upstream calls), then the call fails with
    the 503 — never a third pass tripping task_attempt_limit."""
    only(cfg, "openrouter", "gemini")
    add_model(cfg)
    _all_three_429(upstream)
    with pytest.raises(RequestError) as err:
        router.complete(request(), task_id="budget-default")
    assert len(upstream.calls) == 6  # never a 7th attempt past the budget
    assert err.value.status == 503
    assert err.value.code == "no_free_model_available"
    assert "task_attempt_limit" not in str(err.value)
    # adaptive demotion skips the second openrouter model after the first 429,
    # so pass 2 makes 2 calls and pass 3 the last one: sleeps are both short waits.
    assert sleeps == [2.0, 4.0]


def test_first_pass_budget_exhaustion_still_trips_the_breaker(
        cfg, router, upstream, sleeps):
    """Budget 1: the first pass itself hits the breaker; retry off agrees —
    same error, same single upstream call."""
    budget = 1
    only(cfg, "openrouter", "gemini")
    add_model(cfg)
    _all_three_429(upstream)
    cfg["limits"]["max_attempts_per_task"] = budget
    with pytest.raises(RequestError) as err:
        router.complete(request(), task_id="breaker-on")
    on_calls = len(upstream.calls)
    assert on_calls == budget
    assert err.value.status == 429
    assert err.value.code == "task_attempt_limit"
    assert sleeps == []

    cfg["retry"]["enabled"] = False
    seen = len(upstream.calls)
    with pytest.raises(RequestError) as off:
        router.complete(request(), task_id="breaker-off")
    assert (off.value.status, off.value.code) == (err.value.status, err.value.code)
    assert len(upstream.calls) - seen == on_calls


# -------------------------------------------- cohere: retried, never failed over

def test_pinned_cohere_is_retried_after_its_cooldown_but_never_a_failover_target(
        cfg, router, upstream, sleeps):
    only(cfg, "cohere", "openrouter")
    upstream.responses["cohere"] = [{"status": 429}, {"status": 200}]
    upstream.responses["openrouter"] = [{"status": 200}]
    headers = {**LABEL, "X-Megacook-Task": "code"}
    selected, _ = router.complete(request("cohere/command-a-03-2025"), headers=headers)
    assert selected == "cohere/command-a-03-2025"
    assert [c["provider"] for c in upstream.calls] == ["cohere", "cohere"]
    assert [c["body"]["model"] for c in upstream.calls] == ["command-a-03-2025"] * 2
    assert sleeps == [2.0]


def test_pinned_cohere_gives_up_instead_of_failing_over(cfg, router, upstream, sleeps):
    only(cfg, "cohere", "openrouter")
    upstream.responses["cohere"] = [{"status": 429, "headers": {"Retry-After": "30"}},
                                    {"status": 200}]
    upstream.responses["openrouter"] = [{"status": 200}]
    headers = {**LABEL, "X-Megacook-Task": "code"}
    with pytest.raises(RequestError) as err:
        router.complete(request("cohere/command-a-03-2025"), headers=headers)
    assert err.value.status == 503
    assert err.value.code == "no_free_model_available"
    assert [c["provider"] for c in upstream.calls] == ["cohere"]  # openrouter never asked
    assert sleeps == []  # 30s cooldown exceeds max_wait_seconds


# -------------------------------------------------- queue on exhaustion
def test_exhaustion_queue_when_cooling(cfg, router, store, upstream, clock, sleeps):
    """queue_when_exhausted + a bound longer than retry.max_wait_seconds: every free
    lane is cooling for 20s, the router waits it out in slices, rechecks, then serves
    the request on the freed lane and records the queued seconds."""
    only(cfg, "openrouter")
    add_model(cfg)  # openrouter x2: OR and SECOND
    cfg["retry"]["queue_when_exhausted"] = True
    cfg["retry"]["queue_max_wait_seconds"] = 30
    store.cool("openrouter", retry_after=20)  # 20s > retry.max_wait_seconds (8)
    upstream.responses["openrouter"] = [{"status": 200}]
    selected, _ = router.complete(request())
    assert selected.startswith("openrouter/")
    assert sleeps and abs(sum(sleeps) - 20) < 0.5, sleeps
    assert router.last_flags["queued_seconds"] == round(sum(sleeps), 2)
    assert [c["provider"] for c in upstream.calls] == ["openrouter"]


def test_bound_refusal_when_queue_exceeded(cfg, router, store, upstream, sleeps):
    """The cooldown is longer than queue_max_wait_seconds: refuse at once with 503,
    code free_lanes_exhausted_queued and Retry-After set to the real remaining wait."""
    only(cfg, "openrouter")
    add_model(cfg)
    cfg["retry"]["queue_when_exhausted"] = True
    cfg["retry"]["queue_max_wait_seconds"] = 2
    store.cool("openrouter", retry_after=30)
    upstream.responses["openrouter"] = [{"status": 200}]
    with pytest.raises(RequestError) as err:
        router.complete(request())
    assert err.value.status == 503
    assert err.value.code == "free_lanes_exhausted_queued"
    assert err.value.retry_after == 30
    assert sleeps == []  # refused without waiting
    assert upstream.calls == []


def test_queue_never_turns_a_spent_task_budget_into_a_429(
        cfg, router, store, upstream, clock, sleeps):
    """Sentinel's #217 probe: every lane cooling and the task attempt budget
    already spent by the first pass, queueing enabled. Refuse at once with the
    documented 503 free_lanes_exhausted_queued + Retry-After — never a 429
    task_attempt_limit after a pointless wait."""
    only(cfg, "openrouter", "gemini")
    add_model(cfg)  # three candidates
    _all_three_429(upstream)
    cfg["limits"]["max_attempts_per_task"] = 3  # exactly one pass of budget
    cfg["retry"]["queue_when_exhausted"] = True
    cfg["retry"]["queue_max_wait_seconds"] = 30
    with pytest.raises(RequestError) as err:
        router.complete(request(), task_id="queue-budget")
    assert err.value.status == 503
    assert err.value.code == "free_lanes_exhausted_queued"
    assert err.value.retry_after and err.value.retry_after > 0
    assert "task_attempt_limit" not in str(err.value)
    assert sleeps == []  # refused without waiting: no attempt could follow
    assert len(upstream.calls) == 3


def test_queue_then_budget_spent_still_reports_the_queue_error(
        cfg, router, store, upstream, clock, sleeps):
    """Budget left for one more attempt: the post-queue pass spends it on
    another 429 and stops at the budget (retry_pass) — the call still ends with
    the 503 queue error and Retry-After, not a 429 breaker."""
    only(cfg, "openrouter", "gemini")
    add_model(cfg)
    _all_three_429(upstream)
    cfg["limits"]["max_attempts_per_task"] = 4
    cfg["retry"]["queue_when_exhausted"] = True
    cfg["retry"]["queue_max_wait_seconds"] = 30
    with pytest.raises(RequestError) as err:
        router.complete(request(), task_id="queue-budget-2")
    assert (err.value.status, err.value.code) == (503, "free_lanes_exhausted_queued")
    assert err.value.retry_after and err.value.retry_after > 0
    assert "task_attempt_limit" not in str(err.value)
    assert len(upstream.calls) == 4  # budget honoured exactly
    assert sleeps  # it did wait for the cooldown before that last attempt


def test_queue_header_enables_and_is_clamped(cfg, router, store, upstream, sleeps):
    """x-megacook-queue asks for a bounded wait per request, clamped by
    retry.queue_max_wait_seconds; with queue_when_exhausted off it still works."""
    only(cfg, "openrouter")
    cfg["retry"]["queue_max_wait_seconds"] = 30
    store.cool("openrouter", retry_after=10)
    upstream.responses["openrouter"] = [{"status": 200}]
    selected, _ = router.complete(request(), headers={"X-Megacook-Queue": "60"})
    assert selected.startswith("openrouter/")
    assert abs(sum(sleeps) - 10) < 0.5  # waited out the 10s cooldown, clamped to <= 30
    # a header longer than the config bound cannot exceed it
    store.cool("openrouter", retry_after=40)
    with pytest.raises(RequestError) as err:
        router.complete(request(), headers={"X-Megacook-Queue": "999"})
    assert err.value.code == "free_lanes_exhausted_queued"
    assert err.value.retry_after == 40
    # a non-numeric header is a 400, never a silent queue
    with pytest.raises(RequestError) as err:
        router.complete(request(), headers={"X-Megacook-Queue": "soon"})
    assert err.value.status == 400


def test_no_queue_by_default(cfg, router, store, upstream, sleeps):
    """Default config never queues: a cooldown beyond max_wait_seconds still fails fast."""
    only(cfg, "openrouter")
    store.cool("openrouter", retry_after=30)
    upstream.responses["openrouter"] = [{"status": 200}]
    with pytest.raises(RequestError) as err:
        router.complete(request())
    assert err.value.code == "no_free_model_available"
    assert sleeps == []


def test_private_request_never_queued(cfg, router, store, upstream, sleeps):
    """A private request with no local model is refused immediately,
    never queued, never sent to a free cloud lane."""
    only(cfg, "openrouter", "gemini")
    cfg["security"]["private_providers"] = ["gemini"]
    cfg["retry"]["queue_when_exhausted"] = True
    cfg["retry"]["queue_max_wait_seconds"] = 30
    store.cool("openrouter", retry_after=5)
    with pytest.raises(RequestError) as err:
        router.complete(request(PINNED),
                        headers={"X-Megacook-Trust": "private", "X-Megacook-Agent": "ag"})
    assert err.value.code == "private_provider_required"
    assert upstream.calls == []
    assert sleeps == []


# -------------------------------------------------- load spread
def test_spread_two_consecutive_auto_requests(cfg, router, upstream, clock, sleeps):
    """Two consecutive auto requests start at different providers when both are
    free and equally ranked, proving the bounded spread distributes load."""
    only(cfg, "openrouter", "gemini")
    upstream.responses["openrouter"] = [{"status": 200}, {"status": 200}]
    upstream.responses["gemini"] = [{"status": 200}, {"status": 200}]
    first, _ = router.complete(request())
    second, _ = router.complete(request())
    assert first.split("/")[0] != second.split("/")[0], (first, second)


def test_spread_keeps_explicit_model_and_task_preference(cfg, router, upstream, sleeps):
    """Explicit model requests are never rotated; a task-preferred model stays first."""
    only(cfg, "openrouter", "gemini")
    upstream.responses["openrouter"] = [{"status": 200}, {"status": 200}]
    upstream.responses["gemini"] = [{"status": 200}, {"status": 200}]
    for _ in range(3):
        selected, _ = router.complete(request(PINNED))
        assert selected == PINNED
    cfg["routing"]["prefer"]["chat"] = ["gemini/" + GEMINI]
    for _ in range(3):
        selected, _ = router.complete(request(), headers={"X-Megacook-Task": "chat"})
        assert selected == "gemini/" + GEMINI
