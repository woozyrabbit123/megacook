"""Offline redacted incident-bundle manifest (chocolate).

crashlog writes records, health reports component verdicts and heartbeat
classifies the peer, but nothing composes them into one shareable summary.
The bundle must be safe to paste into a bug report: counts and verdicts
only, never log lines, prompts, secrets or paths beyond basenames, and it
must write and send nothing.
"""
from __future__ import annotations

import json
import os

import pytest

from megacook.incident_bundle import (
    build_incident_bundle,
    build_incident_bundle_from_state_dir,
    format_incident_bundle,
)

NOW = 1_700_000_000.0
HEALTH_OK = {
    "ok": True,
    "quota": {"ok": True, "status": "ok"},
    "router": {"ok": True, "status": "ok"},
    "autoscaler": {"ok": True, "status": "ok", "age_seconds": 12.0},
}


def _crash(unit="megacook-router.service", result="exit-code",
           ts="2023-11-14T22:13:20Z", **extra):
    record = {"timestamp": ts, "unit": unit, "result": result,
              "exit_code": "exited", "exit_status": "1",
              "log_lines": ["boom"]}
    record.update(extra)
    return record


def test_healthy_bundle_is_ok_with_no_action_step():
    bundle = build_incident_bundle(
        crash_records=[], health=HEALTH_OK,
        peer={"peer_status": "healthy", "peer_id": "node-b"}, now=NOW)
    assert bundle["schema"] == "megacook.incident-bundle/1"
    assert bundle["generated_at"] == "2023-11-14T22:13:20Z"
    assert bundle["verdict"] == "ok"
    assert bundle["components"]["router"]["verdict"] == "ok"
    assert bundle["components"]["peer"]["verdict"] == "ok"
    assert bundle["peer"] == {"status": "ok", "peer": "node-b",
                               "age_seconds": None}
    assert bundle["crashes"]["total"] == 0
    assert bundle["next_steps"] == [
        "No action needed; keep this bundle with the incident notes."]
    assert bundle["redaction"]["log_lines_included"] is False
    json.dumps(bundle)  # manifest is plain JSON data


def test_crash_counts_by_kind_and_unit_with_latest():
    bundle = build_incident_bundle(
        crash_records=[
            _crash(),
            _crash(ts="2023-11-14T22:14:20Z"),
            _crash(unit="megacook-autoscaler.service", result="signal",
                   ts="2023-11-14T22:15:20Z"),
            _crash(result="something-unlisted", ts="not-a-time"),
        ],
        health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["crashes"]["total"] == 4
    assert bundle["crashes"]["by_kind"] == {
        "exit-code": 2, "other": 1, "signal": 1}
    assert bundle["crashes"]["by_unit"] == {
        "megacook-autoscaler.service": 1, "megacook-router.service": 3}
    assert bundle["crashes"]["latest"] == {
        "timestamp": "2023-11-14T22:15:20Z",
        "unit": "megacook-autoscaler.service", "kind": "signal"}
    assert bundle["verdict"] == "degraded"
    assert any("crash loop" in step for step in bundle["next_steps"])


def test_router_down_and_peer_down_are_critical_and_steps_ordered():
    health = {"ok": False,
              "quota": {"ok": False, "status": "missing"},
              "router": {"ok": False, "status": "down", "error": "URLError"},
              "autoscaler": {"ok": False, "status": "stale",
                             "age_seconds": 999.0}}
    bundle = build_incident_bundle(
        crash_records=[_crash()], health=health,
        peer={"peer_status": "down", "peer_id": "node-b"}, now=NOW)
    assert bundle["verdict"] == "critical"
    assert bundle["components"]["quota"]["verdict"] == "down"
    assert bundle["components"]["autoscaler"]["verdict"] == "stale"
    assert bundle["peer"]["status"] == "down"
    steps = bundle["next_steps"]
    # Spend-wall (quota) first, then router, then peer, then autoscaler.
    assert "quota" in steps[0]
    assert "router" in steps[1]
    assert "peer" in steps[2]
    assert "autoscaler" in steps[3]


def test_missing_health_and_peer_are_unknown_not_healthy():
    bundle = build_incident_bundle(crash_records=[], now=NOW)
    assert bundle["verdict"] == "degraded"
    for name in ("quota", "router", "autoscaler"):
        assert bundle["components"][name]["verdict"] == "unknown"
    assert bundle["peer"]["status"] == "unknown"


def test_inconsistent_health_ok_flag_fails_closed():
    health = dict(HEALTH_OK)
    health["router"] = {"ok": True, "status": "down"}
    health["quota"] = {"ok": "yes", "status": "ok"}
    bundle = build_incident_bundle(
        crash_records=[], health=health, peer="disabled", now=NOW)
    assert bundle["components"]["router"]["verdict"] == "down"
    assert bundle["components"]["quota"]["verdict"] == "unknown"
    assert bundle["verdict"] == "critical"


def test_peer_classified_from_timestamps_and_stale_cannot_be_masked():
    peer = {"peer_status": "healthy", "peer_id": "node-b",
            "last_peer_ts": NOW - 1000, "interval_seconds": 10,
            "miss_threshold": 3, "down_threshold": 6}
    bundle = build_incident_bundle(
        crash_records=[], health=HEALTH_OK, peer=peer, now=NOW)
    assert bundle["peer"]["status"] == "down"
    assert bundle["peer"]["age_seconds"] == 1000.0

    peer["last_peer_ts"] = NOW - 40  # past miss, before down
    bundle = build_incident_bundle(
        crash_records=[], health=HEALTH_OK, peer=peer, now=NOW)
    assert bundle["peer"]["status"] == "stale"
    assert bundle["verdict"] == "degraded"

    peer["last_peer_ts"] = NOW + 5000  # future clock: untrustworthy
    bundle = build_incident_bundle(
        crash_records=[], health=HEALTH_OK, peer=peer, now=NOW)
    assert bundle["peer"]["status"] == "unknown"
    assert bundle["peer"]["age_seconds"] is None


def test_no_secrets_prompts_paths_or_log_lines_leak():
    secret = "sk-FAKESECRETVALUE123456"
    bundle = build_incident_bundle(
        crash_records=[_crash(
            unit="/home/peter/private/megacook-router.service",
            log_lines=[f"prompt: my diary {secret}"],
            prompt="my diary", api_key=secret)],
        health={"quota": {"ok": False, "status": secret, "error": secret},
                "router": {"ok": False, "status": "down",
                           "error": f"/home/peter/{secret}"},
                "autoscaler": {"ok": True, "status": "ok"}},
        peer={"peer_status": "down",
              "peer_id": f"/home/peter/{secret}"},
        now=NOW)
    blob = json.dumps(bundle) + format_incident_bundle(bundle)
    assert secret not in blob
    assert "diary" not in blob
    assert "/home/peter" not in blob
    assert "megacook-router.service" in blob  # basename is allowed
    assert bundle["peer"]["peer"] == "peer"


def test_corrupt_records_counted_never_crash():
    lines = "\n".join([
        json.dumps(_crash()),
        "{not json",
        '{"unit": "a.service", "unit": "b.service"}',  # duplicate keys
        '{"unit": "a.service", "result": NaN}',
        "[1, 2, 3]",
        "",
        json.dumps(_crash(unit="megacook-autoscaler.service")),
    ])
    bundle = build_incident_bundle(
        crash_records=lines, health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["crashes"]["total"] == 2
    assert bundle["crashes"]["corrupt"] == 4
    assert bundle["verdict"] == "degraded"
    assert any("corrupt" in step for step in bundle["next_steps"])


def test_hostile_input_shapes_fail_closed():
    for bad in (None, 42, object(), {"quota": "ok"}, [[]], "x" * 10):
        bundle = build_incident_bundle(
            crash_records=bad, health=bad, peer=bad, now="soon")
        assert bundle["generated_at"] is None
        assert bundle["verdict"] in ("degraded", "critical")
        json.dumps(bundle)
    deep = {}
    node = deep
    for _ in range(200):
        node["x"] = {}
        node = node["x"]
    bundle = build_incident_bundle(
        crash_records=[deep, _crash()], health=HEALTH_OK,
        peer="disabled", now=float("nan"))
    assert bundle["crashes"]["total"] == 1


def test_record_input_is_bounded():
    def endless():
        while True:
            yield _crash()
    bundle = build_incident_bundle(
        crash_records=endless(), health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["crashes"]["truncated"] is True
    assert bundle["crashes"]["total"] <= 2000


def test_format_is_deterministic_and_sanitises_foreign_manifests():
    bundle = build_incident_bundle(
        crash_records=[_crash()], health=HEALTH_OK,
        peer={"peer_status": "degraded", "peer_id": "node-b"}, now=NOW)
    text = format_incident_bundle(bundle)
    assert text == format_incident_bundle(bundle)
    assert "verdict: degraded" in text
    assert "peer: stale" in text
    assert "exit-code=1" in text
    foreign = dict(bundle, next_steps=["run rm -rf /home/peter; sk-FAKE"],
                   extra="sk-FAKESECRET")
    cleaned = format_incident_bundle(foreign)
    assert "sk-FAKE" not in cleaned
    assert "/home/peter" not in cleaned
    with pytest.raises(ValueError):
        format_incident_bundle("not a manifest")


def _write_state(tmp_path):
    (tmp_path / "crash.log").write_text(
        json.dumps(_crash()) + "\n{corrupt\n"
        + json.dumps(_crash(unit="megacook-autoscaler.service",
                            result="watchdog")) + "\n")
    (tmp_path / "heartbeat-state-node-a.json").write_text(json.dumps(
        {"seq": 3, "peer_seq": 2, "peer_ts": NOW - 40,
         "peer_role": {"takeover_priority": "primary"}}))
    return tmp_path


def test_from_state_dir_composes_files_and_writes_nothing(tmp_path):
    _write_state(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    bundle = build_incident_bundle_from_state_dir(
        tmp_path, health=HEALTH_OK, now=NOW,
        peer={"peer_id": "node-b", "interval_seconds": 10,
              "miss_threshold": 3, "down_threshold": 6})
    after = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert before == after
    assert bundle["crashes"]["total"] == 2
    assert bundle["crashes"]["corrupt"] == 1
    assert bundle["peer"]["status"] == "stale"
    assert bundle["peer"]["age_seconds"] == 40.0
    sources = {s["name"]: s["status"] for s in bundle["sources"]}
    assert sources["crash.log"] == "ok"
    assert sources["heartbeat-state-node-a.json"] == "ok"
    assert str(tmp_path) not in json.dumps(bundle)


def test_from_state_dir_missing_dir_and_latest_fallback(tmp_path):
    missing = build_incident_bundle_from_state_dir(
        tmp_path / "nope", health=HEALTH_OK, peer="disabled", now=NOW)
    assert missing["verdict"] == "degraded"
    assert missing["sources"][0]["status"] == "missing"

    (tmp_path / "crash-latest.json").write_text(json.dumps(_crash()))
    bundle = build_incident_bundle_from_state_dir(
        tmp_path, health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["crashes"]["total"] == 1
    assert {s["name"] for s in bundle["sources"]} >= {"crash-latest.json"}


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX only")
def test_from_state_dir_refuses_symlink_fifo_and_hardlink(tmp_path):
    outside = tmp_path / "outside.log"
    outside.write_text(json.dumps(_crash()) + "\n")
    state = tmp_path / "state"
    state.mkdir()
    (state / "crash.log").symlink_to(outside)
    bundle = build_incident_bundle_from_state_dir(
        state, health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["crashes"]["total"] == 0
    assert {s["name"]: s["status"] for s in bundle["sources"]}[
        "crash.log"] == "refused"

    (state / "crash.log").unlink()
    os.mkfifo(state / "crash.log")
    bundle = build_incident_bundle_from_state_dir(
        state, health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["crashes"]["total"] == 0
    assert {s["name"]: s["status"] for s in bundle["sources"]}[
        "crash.log"] == "refused"

    (state / "crash.log").unlink()
    os.link(outside, state / "crash.log")
    bundle = build_incident_bundle_from_state_dir(
        state, health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["crashes"]["total"] == 0

    link_dir = tmp_path / "link-state"
    link_dir.symlink_to(state, target_is_directory=True)
    bundle = build_incident_bundle_from_state_dir(
        link_dir, health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["sources"][0]["status"] == "refused"
    assert bundle["crashes"]["total"] == 0


def test_from_state_dir_oversized_crash_log_refused(tmp_path):
    (tmp_path / "crash.log").write_bytes(b"x" * (1024 * 1024 + 1))
    bundle = build_incident_bundle_from_state_dir(
        tmp_path, health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["crashes"]["total"] == 0
    assert {s["name"]: s["status"] for s in bundle["sources"]}[
        "crash.log"] == "refused"


def test_fresh_state_dir_and_unseen_peer_are_not_incidents(tmp_path):
    bundle = build_incident_bundle_from_state_dir(
        tmp_path, health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["verdict"] == "ok"
    assert bundle["sources"] == [{"name": "crash.log", "status": "absent"}]
    (tmp_path / "heartbeat-state-node-a.json").write_text(
        json.dumps({"seq": 1, "peer_ts": None}))
    bundle = build_incident_bundle_from_state_dir(
        tmp_path, health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["verdict"] == "ok"


def test_endless_corrupt_and_raising_record_sources_are_bounded():
    def endless_corrupt():
        while True:
            yield "{bad"
    bundle = build_incident_bundle(
        crash_records=endless_corrupt(), health=HEALTH_OK,
        peer="disabled", now=NOW)
    assert bundle["crashes"]["truncated"] is True
    assert bundle["crashes"]["corrupt"] <= 2000

    def raising():
        yield _crash()
        raise RuntimeError("boom")
    bundle = build_incident_bundle(
        crash_records=raising(), health=HEALTH_OK,
        peer="disabled", now=NOW)
    assert bundle["crashes"]["total"] == 1
    assert bundle["crashes"]["corrupt"] == 1


def test_distinct_units_are_capped():
    records = [_crash(unit=f"unit-{i}.service") for i in range(200)]
    bundle = build_incident_bundle(
        crash_records=records, health=HEALTH_OK, peer="disabled", now=NOW)
    assert bundle["crashes"]["total"] == 200
    assert len(bundle["crashes"]["by_unit"]) <= 65
    assert sum(bundle["crashes"]["by_unit"].values()) == 200
