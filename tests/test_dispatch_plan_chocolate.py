import copy
import json

from megacook.dispatch_plan import dispatch_plan


def test_dispatch_plan_picks_free_fitting_model_without_echoing_prompt(cfg):
    body = {"messages": [{"role": "user", "content": "summarise this public doc SECRET-TEXT"}]}
    plan = dispatch_plan(cfg, body)
    assert plan["verdict"] == "ready"
    assert plan["chosen"] is not None
    assert plan["task"] == "summarising"
    assert "SECRET-TEXT" not in json.dumps(plan)
    assert all(c["free"] for c in plan["candidates"] if c["eligible"])


def test_dispatch_plan_excludes_paid_and_disabled(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["providers"]["groq"]["models"][0]["free"] = False
    plan = dispatch_plan(cfg, {"messages": [{"role": "user", "content": "hello"}]})
    paid = [c for c in plan["candidates"] if c["provider"] == "groq"]
    assert paid and not paid[0]["eligible"]
    assert "not_free" in paid[0]["reasons"]


def test_dispatch_plan_private_blocks_cloud(cfg):
    body = {"messages": [{"role": "user", "content": "my health record is bad, summarise it"}]}
    plan = dispatch_plan(cfg, body)
    assert plan["local_only"] is True
    assert plan["verdict"] == "blocked"
    assert plan["chosen"] is None
    assert "health record" not in json.dumps(plan)


def test_dispatch_plan_malformed_fails_closed():
    plan = dispatch_plan(None, None)
    assert plan["verdict"] == "blocked"
    assert plan["chosen"] is None
