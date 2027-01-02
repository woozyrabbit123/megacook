"""Offline route audit: past routes vs the free wall + allowed classes.

Composes store history (events/usage), routing task classes and
config.check_free. No network, no prompts in the output.
"""
import json
import math

import pytest

from megacook.route_audit import RouteAuditError, audit_routes, audit_store, format_report
from megacook.store import Store

SECRET = "PROMPT-SECRET-do-not-leak"


def cfg():
    return {
        "providers": {
            "openrouter": {
                "enabled": True,
                "allowed_classes": ["chat", "code"],
                "models": [{"id": "acme/small:free", "free": True}],
            },
            "groq": {
                "enabled": True,
                "models": [{"id": "llama-free", "free": True}],
            },
            "zai": {
                "enabled": True,
                "models": [{"id": "glm-4.7-flash", "free": True}],
            },
        }
    }


def row(model, task_class=None, **kw):
    out = {"model": model, "ts": 1000.0, "success": 1, "prompt": SECRET}
    if task_class is not None:
        out["task_class"] = task_class
    out.update(kw)
    return out


def kinds(report):
    return [v["kind"] for v in report["violations"]]


def test_clean_history_verdict_and_counts():
    report = audit_routes(cfg(), [
        row("openrouter/acme/small:free", "code"),
        row("openrouter/acme/small:free", "chat", success=0),
        row("groq/llama-free", "reasoning"),  # no allowed_classes: all allowed
        row("zai/glm-4.7-flash"),  # no class recorded: unchecked, not a violation
    ])
    assert report["verdict"] == "clean"
    assert report["violations"] == []
    assert report["routes"] == 4
    assert report["class_checked"] == 3
    assert report["unchecked_class"] == 1
    assert report["by_model"]["openrouter/acme/small:free"] == {
        "routes": 2, "successes": 1, "failures": 1, "violations": 0}
    assert SECRET not in json.dumps(report)


def test_paid_wrong_class_and_unknown_model_violations():
    report = audit_routes(cfg(), [
        row("nous/upstage/solar-mini-4-5:free", "chat"),       # paid provider
        row("openrouter/acme/small", "chat"),                   # not :free, unconfigured
        row("openrouter/acme/small:free", "security"),          # wrong class
        row("groq/never-configured", "chat"),                   # unknown model
        row("zai/glm-9-paid", "chat"),                          # not allowlisted free id
        row("groq/llama-free", "chat", cost=0.01),              # recorded spend
        row("groq/llama-free", "telepathy"),                    # unknown class
    ])
    assert report["verdict"] == "violations"
    assert kinds(report).count("paid") == 4  # nous, non-:free, zai id, cost
    assert kinds(report).count("wrong_class") == 1
    assert kinds(report).count("unknown_model") >= 3
    assert kinds(report).count("unknown_class") == 1
    assert report["violation_count"] == len(report["violations"])
    assert report["by_kind"]["paid"] == 4
    assert SECRET not in json.dumps(report)
    text = format_report(report)
    assert "violations" in text and SECRET not in text


def test_configured_but_not_free_spec_is_paid():
    bad = cfg()
    bad["providers"]["groq"]["models"] = [{"id": "llama-free", "free": False}]
    report = audit_routes(bad, [row("groq/llama-free", "chat")])
    assert kinds(report) == ["paid"]


def test_malformed_rows_fail_closed_without_leaking():
    report = audit_routes(cfg(), [
        "not-a-row",
        {"model": 42},
        {"model": "groq/llama-free", "ts": math.nan, "success": 1},
        {"model": "groq/llama-free", "ts": math.inf},
        {"model": "groq/llama-free", "cost": math.nan},
        {"model": "groq/llama-free", "cost": -1},
        {"model": f"groq/{SECRET}\nwith space"},
        {"provider": "groq", "model_id": "llama-free", "task_class": "chat"},
    ])
    assert report["verdict"] == "violations"
    assert kinds(report).count("malformed") == 7
    assert report["routes"] == 8
    assert SECRET not in json.dumps(report)
    assert report["by_model"]["groq/llama-free"]["routes"] == 1


def test_role_only_counts_as_class_when_it_is_one():
    report = audit_routes(cfg(), [
        {"model": "openrouter/acme/small:free", "role": "security"},
        {"model": "openrouter/acme/small:free", "role": "planner-bot"},
    ])
    assert kinds(report) == ["wrong_class"]
    assert report["class_checked"] == 1
    assert report["unchecked_class"] == 1
    assert "planner-bot" not in json.dumps(report)


def test_row_cap_truncates_instead_of_consuming_forever():
    def gen():
        while True:
            yield row("groq/llama-free", "chat")
    report = audit_routes(cfg(), gen(), max_rows=25)
    assert report["routes"] == 25
    assert report["truncated"] is True
    with pytest.raises(RouteAuditError):
        audit_routes(cfg(), [], max_rows=0)
    with pytest.raises(RouteAuditError):
        audit_routes({"providers": []}, [])


def test_hostile_rows_and_config_fail_closed():
    class Evil(dict):
        def get(self, *args):
            raise RuntimeError(SECRET)
    report = audit_routes(cfg(), [
        Evil(model="groq/llama-free"),
        {"model": "groq/llama-free", "ts": 10 ** 400},
        {"model": "groq/llama-free", "cost": 10 ** 400},
        {"model": "nous/x:free", "cost": 1.0},  # one paid flag, two reasons
    ])
    assert kinds(report).count("malformed") == 3
    assert kinds(report).count("paid") == 1
    assert SECRET not in json.dumps(report)

    bad = cfg()
    bad["providers"]["openrouter"]["allowed_classes"] = "chat"  # substring trap
    report = audit_routes(bad, [row("openrouter/acme/small:free", "chat")])
    assert kinds(report) == ["wrong_class"]


def test_audit_store_reads_events_and_usage(tmp_path):
    conf = cfg()
    conf["server"] = {"state_dir": str(tmp_path)}
    store = Store(conf)
    store.record("groq", "llama-free", True, 0.1,
                 usage={"prompt_tokens": 3, "total_tokens": 5}, role="chat")
    store.record("nous", "upstage/solar-mini-4-5:free", True, 0.1)
    report = audit_store(conf, store)
    assert report["verdict"] == "violations"
    assert "paid" in kinds(report)
    assert {v["source"] for v in report["violations"]} <= {"events", "usage"}
    assert report["by_model"]["groq/llama-free"]["routes"] >= 1
    with pytest.raises(RouteAuditError):
        audit_store(conf, store, limit=True)
