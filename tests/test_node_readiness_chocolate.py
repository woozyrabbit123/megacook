"""Offline node join-readiness: verdicts, peer states, capacity, secrets."""
from __future__ import annotations

import copy
import json
import math

import pytest

from megacook import provision
from megacook.heartbeat import encode_message
from megacook.node_readiness import assess_node_readiness, format_readiness

NOW = 1_700_000_000.0
SECRET = "heartbeat-secret-value-do-not-echo"
TEMPLATE = """\
[autoscaler]
min_workers = 1
max_workers = 2
worker_mb = 512
reserve_mb = 1024

[security]
kill_switch_path = "/etc/megacook/kill-switch"
"""
HEARTBEAT = {"enabled": True, "node_id": "newnode", "peer_id": "bigz",
             "interval_seconds": 15, "miss_threshold": 3,
             "down_threshold": 6, "max_skew_seconds": 60,
             "secret_env": "MEGACOOK_HEARTBEAT_SECRET"}


def facts(**overrides):
    base = {
        "platform": "Linux", "arch": "x86_64", "flavor": "linux",
        "init": "systemd", "container": False, "wsl": False,
        "cpu": {"logical": 8, "physical": 4, "model": None},
        "memory": {"total_mb": 16384, "available_mb": 8192,
                   "swap_total_mb": 0, "cgroup_limit_mb": None,
                   "effective_total_mb": 16384},
        "gpu": {"vendor": None, "name": None, "count": 0,
                "vram_mb": None, "vram_source": None},
        "keys": {"present": ["GROQ_API_KEY"], "ready_providers": ["groq"],
                 "waiting_providers": []},
    }
    base.update(overrides)
    return base


def peer_message(ts=NOW - 5, status=None, secret=SECRET, node="bigz"):
    return encode_message(node, ts, 7, status or {"router": "ok"}, secret)


def ready_kwargs(**overrides):
    kwargs = {
        "now": NOW, "facts": facts(),
        "peers": [{"node_id": "bigz", "message": peer_message(),
                   "capacity_workers": 4}],
        "env": {"MEGACOOK_HEARTBEAT_SECRET": SECRET,
                "GROQ_API_KEY": "groq-key-do-not-echo"},
        "required_secrets": ["GROQ_API_KEY"],
        "heartbeat": dict(HEARTBEAT),
        "installed_units": list(provision.UNITS),
        "config_template": TEMPLATE,
    }
    kwargs.update(overrides)
    return kwargs


def test_ready_node_authenticated_peer_and_capacity():
    report = assess_node_readiness(**ready_kwargs())
    assert report["verdict"] == "ready"
    assert report["missing_steps"] == []
    assert report["peer_states"] == [{
        "node_id": "bigz", "state": "healthy", "age_seconds": 5.0,
        "authenticated": True, "router": "ok", "capacity_workers": 4}]
    # 8 logical CPUs / 16 GiB -> local plan 4 workers, plus 4 healthy peer.
    assert report["capacity"]["local_max_workers"] == 4
    assert report["capacity"]["peer_workers_healthy"] == 4
    assert report["capacity"]["total_workers"] == 8
    assert report["capacity"]["providers_ready"] == ["groq"]
    assert report["provision"]["config_renders"] is True
    assert report["provision"]["units_missing"] == []
    json.dumps(report, allow_nan=False)
    assert "ready" in format_readiness(report)


def test_facts_may_be_injected_detect_callable():
    report = assess_node_readiness(**ready_kwargs(facts=lambda: facts()))
    assert report["verdict"] == "ready"


def test_secrets_never_echoed_names_and_present_absent_only():
    report = assess_node_readiness(**ready_kwargs(
        required_secrets=["GROQ_API_KEY", "OPENROUTER_API_KEY"]))
    blob = json.dumps(report) + format_readiness(report)
    assert SECRET not in blob
    assert "groq-key-do-not-echo" not in blob
    assert report["secrets"] == [
        {"name": "GROQ_API_KEY", "present": True},
        {"name": "OPENROUTER_API_KEY", "present": False},
        {"name": "MEGACOOK_HEARTBEAT_SECRET", "present": True}]
    assert report["verdict"] == "blocked"
    assert any("OPENROUTER_API_KEY" in step for step in report["missing_steps"])


def test_stale_and_degraded_peers_degrade_not_block():
    stale = assess_node_readiness(**ready_kwargs(peers=[
        {"node_id": "bigz", "last_ts": NOW - 15 * 6, "capacity_workers": 4}]))
    assert stale["peer_states"][0]["state"] == "down"
    assert stale["verdict"] == "degraded"
    assert stale["capacity"]["peer_workers_healthy"] == 0
    assert stale["capacity"]["total_workers"] == 4

    missing = assess_node_readiness(**ready_kwargs(peers=[
        {"node_id": "bigz", "last_ts": NOW - 15 * 3}]))
    assert missing["peer_states"][0]["state"] == "degraded"
    assert missing["verdict"] == "degraded"


def test_bad_mac_and_missing_secret_peer_states():
    forged = assess_node_readiness(**ready_kwargs(peers=[
        {"node_id": "bigz", "message": peer_message(secret="wrong")}]))
    assert forged["peer_states"][0]["state"] == "invalid"
    assert forged["peer_states"][0]["authenticated"] is False
    assert forged["verdict"] == "degraded"
    assert SECRET not in json.dumps(forged)

    no_secret = assess_node_readiness(**ready_kwargs(env={}))
    assert no_secret["peer_states"][0]["state"] == "unknown"
    assert no_secret["verdict"] == "blocked"


@pytest.mark.parametrize("bad_ts", [math.nan, math.inf, -math.inf, True,
                                    "1700000000", 10 ** 400])
def test_malformed_peer_timestamp_fails_closed(bad_ts):
    report = assess_node_readiness(**ready_kwargs(peers=[
        {"node_id": "bigz", "last_ts": bad_ts, "capacity_workers": 4}]))
    assert report["peer_states"][0]["state"] == "down"
    assert report["peer_states"][0]["age_seconds"] is None
    assert report["capacity"]["peer_workers_healthy"] == 0
    json.dumps(report, allow_nan=False)


def test_future_peer_timestamp_is_not_healthy():
    report = assess_node_readiness(**ready_kwargs(peers=[
        {"node_id": "bigz", "last_ts": NOW + 3600, "capacity_workers": 4}]))
    assert report["peer_states"][0]["state"] == "down"
    assert report["verdict"] == "degraded"


@pytest.mark.parametrize("bad_capacity", [math.nan, math.inf, True, "4",
                                          -1, 2.5, 10 ** 9, None])
def test_malformed_peer_capacity_excluded(bad_capacity):
    report = assess_node_readiness(**ready_kwargs(peers=[
        {"node_id": "bigz", "last_ts": NOW - 5,
         "capacity_workers": bad_capacity}]))
    assert report["peer_states"][0]["capacity_workers"] is None
    assert report["capacity"]["peer_workers_healthy"] == 0
    assert report["verdict"] == "degraded"
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("bad_facts", [
    None, [], "facts",
    facts(memory={"total_mb": math.nan, "effective_total_mb": math.nan}),
    facts(cpu={"logical": "8"}),
    facts(memory={"total_mb": -5, "effective_total_mb": -5}),
    facts(gpu={"vram_mb": math.inf, "vram_source": "dedicated"}),
])
def test_malformed_probe_data_blocks_without_echoing(bad_facts):
    report = assess_node_readiness(**ready_kwargs(facts=bad_facts))
    assert report["verdict"] == "blocked"
    assert report["capacity"]["local_max_workers"] is None
    assert report["capacity"]["total_workers"] is None
    json.dumps(report, allow_nan=False)


def test_no_ready_provider_blocks_and_names_waiting():
    no_keys = facts(keys={"present": [], "ready_providers": [],
                          "waiting_providers": ["groq", "openrouter"]})
    report = assess_node_readiness(**ready_kwargs(facts=no_keys))
    assert report["verdict"] == "blocked"
    assert any("groq" in step for step in report["missing_steps"])


def test_malformed_key_names_dropped_not_echoed():
    planted = facts(keys={"present": ["GROQ_API_KEY", SECRET],
                          "ready_providers": ["groq", SECRET],
                          "waiting_providers": []})
    report = assess_node_readiness(**ready_kwargs(facts=planted))
    assert SECRET not in json.dumps(report)
    assert report["capacity"]["providers_ready"] == ["groq"]
    assert report["verdict"] == "degraded"


def test_missing_units_and_unrenderable_config():
    report = assess_node_readiness(**ready_kwargs(
        installed_units=list(provision.UNITS[:-1])))
    assert report["verdict"] == "degraded"
    assert report["provision"]["units_missing"] == [provision.UNITS[-1]]

    broken = assess_node_readiness(**ready_kwargs(
        config_template="[security]\nkill_switch_path = \"/x\"\n"))
    assert broken["verdict"] == "blocked"
    assert broken["provision"]["config_renders"] is False


def test_heartbeat_disabled_and_no_peers_degrade():
    off = assess_node_readiness(**ready_kwargs(
        heartbeat={**HEARTBEAT, "enabled": False}, peers=[]))
    assert off["verdict"] == "degraded"
    assert any("heartbeat" in step for step in off["missing_steps"])

    alone = assess_node_readiness(**ready_kwargs(peers=[]))
    assert alone["verdict"] == "degraded"
    assert alone["peer_states"] == []


def test_nan_now_and_non_linux_block():
    report = assess_node_readiness(**ready_kwargs(now=math.nan))
    assert report["verdict"] == "blocked"
    json.dumps(report, allow_nan=False)

    mac = assess_node_readiness(**ready_kwargs(facts=facts(platform="Darwin")))
    assert mac["verdict"] == "blocked"


def test_peer_flood_capped_and_inputs_not_mutated():
    peers = [{"node_id": f"peer{i}", "last_ts": NOW - 5} for i in range(200)]
    kwargs = ready_kwargs(peers=peers)
    snapshot = copy.deepcopy(kwargs)
    report = assess_node_readiness(**kwargs)
    assert len(report["peer_states"]) == 64
    assert report["verdict"] == "degraded"
    assert kwargs == snapshot


def test_min_workers_and_tiny_ram():
    report = assess_node_readiness(**ready_kwargs(min_workers=99))
    assert report["verdict"] == "blocked"

    tiny = facts(memory={"total_mb": 512, "available_mb": 256,
                         "swap_total_mb": 0, "cgroup_limit_mb": None,
                         "effective_total_mb": 512})
    report = assess_node_readiness(**ready_kwargs(facts=tiny))
    assert report["capacity"]["ram_cap"] == 0
    assert report["verdict"] == "degraded"


def test_duplicate_peer_capacity_not_double_counted():
    peer = {"node_id": "bigz", "last_ts": NOW - 5, "capacity_workers": 4}
    report = assess_node_readiness(**ready_kwargs(peers=[peer, dict(peer)]))
    assert report["capacity"]["peer_workers_healthy"] == 4
    assert report["verdict"] == "degraded"


def test_huge_timestamps_stay_json_finite():
    report = assess_node_readiness(**ready_kwargs(
        now=1e308, peers=[{"node_id": "bigz", "last_ts": -1e308}]))
    json.dumps(report, allow_nan=False)
