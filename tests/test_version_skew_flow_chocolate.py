import io
import json

import pytest

from megacook.routing import TASK_CLASSES
from megacook.version_skew_flow import PlanError, main, parse_version, plan_version_skew


def payload(**over):
    base = {
        "minimum_supported_version": "1.2.0",
        "maximum_supported_version": "2.9.9",
        "target_version": "2.0.0",
        "quorum": 2,
        "job_classes": [
            {"id": "code", "minimum_version": "1.5.0"},
            {"id": "chat"},
            {"id": "legacy", "maximum_version": "1.9.9"},
        ],
        "peers": [
            {"node_id": "rig-a", "status": {"version": "1.4.0",
                                            "domain": "rack-1",
                                            "live_leases": 2}},
            {"id": "rig-b", "version": "2.0.0", "domain": "rack-2"},
            {"id": "rig-c", "version": "1.0.0", "domain": "rack-1"},
            {"id": "rig-d", "version": "3.0.0", "domain": "rack-2"},
            {"id": "rig-e", "domain": "rack-3"},
        ],
    }
    base.update(over)
    return base


def test_parse_version_strict():
    assert parse_version("1.2") == (1, 2, 0, 0)
    assert parse_version("0.0.1.4") == (0, 0, 1, 4)
    for bad in ["", "v1.2", "1.2-rc1", "01.2", "1..2", "1.2.3.4.5",
                " 1.2", "-1.2", "9999999.0", "1.2\n", 1.2, 2, True, None,
                ["1.2"], {"v": 1}]:
        assert parse_version(bad) is None, bad


def test_matrix_too_old_too_new_unknown_and_class_windows():
    report = plan_version_skew(payload())
    matrix = report["compatibility_matrix"]
    # rig-a 1.4.0: above global min, below code's class min, legacy ok
    assert matrix["rig-a"]["code"] == {"claimable": False,
                                       "reason": "below_class_minimum"}
    assert matrix["rig-a"]["chat"]["claimable"] is True
    assert matrix["rig-a"]["legacy"]["claimable"] is True
    # rig-b at target: legacy window closed
    assert matrix["rig-b"]["legacy"]["reason"] == "above_class_maximum"
    assert matrix["rig-b"]["code"]["claimable"] is True
    # too old / too new / unknown claim nothing, each flagged distinctly
    assert {c["reason"] for c in matrix["rig-c"].values()} == {"too_old"}
    assert {c["reason"] for c in matrix["rig-d"].values()} == {"too_new"}
    assert {c["reason"] for c in matrix["rig-e"].values()} == {"unknown_version"}
    peers = {p["id"]: p for p in report["peers"]}
    assert peers["rig-e"]["version"] is None
    assert peers["rig-e"]["eligible"] is False
    assert peers["rig-d"]["skew"] == "ahead_of_target"
    assert report["summary"]["unknown_version"] == 1
    assert report["class_coverage"]["code"]["eligible_peer_ids"] == ["rig-b"]
    assert report["fully_compatible"] is False
    # unknown peer blocks rolling even though quorum arithmetic passes
    assert report["safe_to_roll"] is False
    assert {"peer_id": "rig-e", "reason": "unknown_version"} in \
        report["blocked_peers"]
    assert {"peer_id": "rig-d", "reason": "too_new_no_downgrade"} in \
        report["blocked_peers"]


def test_rolling_order_one_domain_at_a_time_quorum_and_drain():
    data = payload(peers=[
        {"id": "a1", "version": "1.3.0", "domain": "rack-1", "live_leases": 3},
        {"id": "a2", "version": "1.9.0", "domain": "rack-1"},
        {"id": "b1", "version": "1.2.0", "domain": "rack-2"},
        {"id": "c1", "version": "2.0.0", "domain": "rack-3"},
        {"id": "c2", "version": "2.0.0", "domain": "rack-3"},
    ])
    report = plan_version_skew(data)
    steps = report["upgrade_steps"]
    # rack-2 holds the oldest peer so it goes first; domains never interleave
    assert [s["peer_id"] for s in steps] == ["b1", "a1", "a2"]
    assert [s["domain"] for s in steps] == ["rack-2", "rack-1", "rack-1"]
    drain = steps[1]
    assert drain["action"] == "drain_then_upgrade"
    assert drain["drain_required"] is True
    assert drain["live_leases_to_finish"] == 3
    assert steps[0]["drain_required"] is False
    assert all(s["quorum_ok"] and s["eligible_during"] >= 2 for s in steps)
    assert report["safe_to_roll"] is True
    assert report["summary"]["live_leases_to_drain"] == 3
    assert report["summary"]["projected_eligible"] == 5


def test_quorum_breach_marks_plan_unsafe():
    data = payload(quorum=2, peers=[
        {"id": "a", "version": "1.9.0", "domain": "d1"},
        {"id": "b", "version": "2.0.0", "domain": "d2"},
    ])
    report = plan_version_skew(data)
    assert report["upgrade_steps"][0]["eligible_during"] == 1
    assert report["upgrade_steps"][0]["quorum_ok"] is False
    assert report["safe_to_roll"] is False


def test_defaults_task_classes_target_and_majority_quorum():
    report = plan_version_skew({
        "minimum_supported_version": "1.0.0",
        "peers": [{"id": "a", "version": "1.5.0"},
                  {"id": "b", "version": "1.2.0"},
                  {"id": "c", "version": "1.5.0"}],
    })
    assert [c["id"] for c in report["job_classes"]] == list(TASK_CLASSES)
    assert report["target_version"] == "1.5.0"
    assert report["quorum"] == 2
    assert [s["peer_id"] for s in report["upgrade_steps"]] == ["b"]


def test_allowlist_and_leases_list_shape():
    data = payload(peers=[
        {"id": "a", "version": "2.0.0", "allowed_classes": ["chat"],
         "leases": [{"lease_id": "secret-ish"}, {"lease_id": "x"}]},
        {"id": "b", "version": "2.0.0", "allowed_classes": []},
        {"id": "c", "version": "2.0.0"},
    ])
    report = plan_version_skew(data)
    assert report["compatibility_matrix"]["a"]["code"]["reason"] == \
        "not_in_peer_allowlist"
    assert report["compatibility_matrix"]["b"]["code"]["claimable"] is True
    assert {p["id"]: p["live_leases"] for p in report["peers"]}["a"] == 2
    assert "secret-ish" not in json.dumps(report)


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(minimum_supported_version="banana"),
    lambda d: d.update(minimum_supported_version=True),
    lambda d: d.update(target_version="1.0.0"),          # below minimum
    lambda d: d.update(target_version="3.0.0"),          # above maximum
    lambda d: d.update(maximum_supported_version="1.0.0"),
    lambda d: d.update(quorum=True),
    lambda d: d.update(quorum=0),
    lambda d: d.update(quorum=99),
    lambda d: d.update(quorum=1.5),
    lambda d: d.update(peers=[]),
    lambda d: d.update(peers=[{"id": "a"}, {"id": "a"}]),
    lambda d: d.update(peers=[{"id": "bad id!"}]),
    lambda d: d.update(peers=[{"id": "a\n"}]),
    lambda d: d.update(peers=[{"id": "a", "live_leases": True}]),
    lambda d: d.update(peers=[{"id": "a", "live_leases": -1}]),
    lambda d: d.update(peers=[{"id": "a", "live_leases": 10 ** 9}]),
    lambda d: d.update(peers=[{"id": "a", "status": "nope"}]),
    lambda d: d.update(peers=[{"id": "a", "version": "1.0.0",
                               "status": {"version": "2.0.0"}}]),
    lambda d: d.update(peers=[{"id": "a", "allowed_classes": ["nope"]}]),
    lambda d: d.update(job_classes=[{"id": "x"}, {"id": "x"}]),
    lambda d: d.update(job_classes=[{"id": "x",
                                     "minimum_version": "2.0.0",
                                     "maximum_version": "1.0.0"}]),
    lambda d: d.update(job_classes=[{"id": "x",
                                     "minimum_version": "junk"}]),
    lambda d: d.pop("minimum_supported_version"),
])
def test_malformed_config_fails_closed(mutate):
    data = payload()
    mutate(data)
    with pytest.raises(PlanError):
        plan_version_skew(data)


def run_cli(raw, *args):
    return main(list(args), stdin=io.BytesIO(raw))


def test_cli_json_round_trip(capsys):
    assert run_cli(json.dumps(payload()).encode(), "--json") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["spend_gbp"] == 0 and report["executes_nothing"] is True


@pytest.mark.parametrize("raw", [
    b"not json",
    b"[1,2]",
    b'{"minimum_supported_version": NaN, "peers": []}',
    b'{"minimum_supported_version": Infinity, "peers": []}',
    b'{"a": 1, "a": 2}',
    b'{"minimum_supported_version": "1.0.0", "peers": '
    b'[{"id": "a", "live_leases": 999999999999999999999}]}',
    b"\xff\xfe{}",
    b"[" * 5000 + b"]" * 5000,
    b"x" * 1_000_001,
])
def test_cli_malformed_input_exit2_ids_counts_only(raw, capsys):
    assert run_cli(raw, "--json") == 2
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"error"}
    assert "999999" not in out["error"]


def test_cli_human_output(capsys):
    assert run_cli(json.dumps(payload()).encode()) == 0
    out = capsys.readouterr().out
    assert "safe_to_roll=False" in out
    assert "blocked: rig-e unknown_version" in out
