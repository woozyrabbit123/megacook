"""Chocolate: worker-node registry capacity wired into autoscaler/doctor.

Connected (non-stale) nodes' advertised cpu/ram capacity is counted as
cluster worker capacity; stale and malformed nodes contribute zero
(fail closed).  No dispatch: the local autoscaler target is unchanged by
node capacity, it is counted/reported (cluster cap + absorbable demand)
and shown in doctor unlocks.
"""
from __future__ import annotations

import math

import pytest

from megacook import doctor
from megacook.autoscaler import Autoscaler
from megacook.config import DEFAULT_TEMPLATE
from megacook.store import Store, summarize_node_capacity

GOOD = {"cpu_logical": 8, "ram_mb": 16384}  # cpu cap 4, ram cap 28 -> 4 workers


def register(store, node_id="n1", caps=None, name="box-1"):
    return store.register_node(node_id, name, "node-token", None,
                               GOOD if caps is None else caps)


class FakeAdapter:
    def __init__(self, depth=30, current=2):
        self.depth = depth
        self.current = current
        self.changes = []

    def queue_depth(self):
        return self.depth

    def current_workers(self):
        return self.current

    def set_workers(self, n):
        self.changes.append(n)
        self.current = n


def memory(available=3072):
    return {"available_mb": available, "total_mb": 64000,
            "swap_total_mb": 1000, "swap_free_mb": 1000}


# -- store registry read ----------------------------------------------------

def test_connected_node_capacity_counted_stale_excluded(store, clock):
    register(store, "old", {"cpu_logical": 4, "ram_mb": 8192}, name="old-box")
    clock.advance(100)  # past the 90s stale window
    register(store, "fresh", GOOD, name="fresh-box")
    cap = store.node_capacity()
    assert cap["connected_nodes"] == 1
    assert cap["stale_nodes"] == 1
    assert cap["malformed_nodes"] == 0
    assert cap["node_workers"] == 4
    by_id = {n["node_id"]: n for n in cap["nodes"]}
    assert by_id["fresh"]["workers"] == 4 and by_id["fresh"]["stale"] is False
    assert by_id["old"]["workers"] == 0 and by_id["old"]["stale"] is True
    # A heartbeat makes the stale node count again.
    store.heartbeat_node("old", "node-token")
    cap = store.node_capacity()
    assert cap["connected_nodes"] == 2 and cap["node_workers"] == 6


@pytest.mark.parametrize("caps", [
    {},
    {"cpu_logical": "8", "ram_mb": 16384},
    {"cpu_logical": True, "ram_mb": 16384},
    {"cpu_logical": 8.5, "ram_mb": 16384},
    {"cpu_logical": -8, "ram_mb": 16384},
    {"cpu_logical": 0, "ram_mb": 16384},
    {"cpu_logical": 8, "ram_mb": float("nan")},
    {"cpu_logical": 8, "ram_mb": float("inf")},
    {"cpu_logical": 8, "ram_mb": -16384},
    {"cpu_logical": 8},                                   # ram missing
    {"ram_mb": 16384},                                    # cpu missing
    {"cpu_logical": 10 ** 9, "ram_mb": 16384},            # lying probe
    {"cpu_logical": 8, "ram_mb": 10 ** 15},               # lying probe
    {"workers": "4"},
    {"workers": -1},
    {"workers": True},
    {"workers": 2.5},
    {"workers": float("nan")},
])
def test_malformed_capacity_fails_closed(store, caps):
    try:
        register(store, caps=caps)
    except ValueError:
        # Registry bounds refuse unsafe capabilities at registration: even
        # stronger fail-closed, and capacity must still count zero.
        assert store.node_capacity()["node_workers"] == 0
        return
    cap = store.node_capacity()
    assert cap["connected_nodes"] == 1
    assert cap["malformed_nodes"] == 1
    assert cap["node_workers"] == 0


def test_explicit_and_derived_capacity_take_the_minimum(store):
    register(store, "a", {"workers": 3}, name="a-box")
    register(store, "b", {"workers": 10, "cpu_logical": 4, "ram_mb": 8192},
             name="b-box")
    register(store, "c", {"cpu": 4, "ram_mb": 8192}, name="c-box")  # cpu alias
    cap = store.node_capacity()
    by_id = {n["node_id"]: n["workers"] for n in cap["nodes"]}
    assert by_id == {"a": 3, "b": 2, "c": 2}
    assert cap["node_workers"] == 7


def test_future_or_garbage_last_seen_excluded_and_list_nodes_survives(store, clock):
    register(store, "future", GOOD, name="future-box")
    register(store, "garbage", GOOD, name="garbage-box")
    with store.tx() as db:
        db.execute("UPDATE nodes SET last_seen=? WHERE node_id='future'",
                   (clock.now + 10000,))
        db.execute("UPDATE nodes SET last_seen='not-a-time' WHERE node_id='garbage'")
    cap = store.node_capacity()
    assert cap["connected_nodes"] == 0
    assert cap["node_workers"] == 0
    listed = {n["node_id"]: n for n in store.list_nodes()}
    assert listed["future"]["stale"] is True
    assert listed["garbage"]["stale"] is True


def test_summarize_rejects_malformed_stale_window():
    nodes = [{"node_id": "n1", "name": "box", "capabilities": GOOD,
              "last_seen": 1000.0}]
    for stale_after in (float("nan"), float("inf"), -1, "90", None):
        cap = summarize_node_capacity(nodes, now=1000.0, stale_after=stale_after)
        assert cap["connected_nodes"] == 0 and cap["node_workers"] == 0


# -- autoscaler -------------------------------------------------------------

def test_autoscaler_counts_node_capacity_without_raising_local_target(cfg, store, env):
    register(store)
    scaler = Autoscaler(cfg, store, FakeAdapter(depth=30, current=2),
                        lambda: memory(), env)
    d = scaler.tick()
    assert d["ram_cap"] == 4 and d["target_workers"] == 4  # local cap unchanged
    assert d["connected_nodes"] == 1
    assert d["stale_nodes"] == 0 and d["malformed_nodes"] == 0
    assert d["node_workers"] == 4
    assert d["cluster_capacity_workers"] == 8  # local ram cap 4 + node 4
    assert d["node_absorbable_workers"] == 4   # unmet demand nodes could take


def test_autoscaler_stale_node_adds_nothing(cfg, store, env, clock):
    register(store)
    clock.advance(1000)
    scaler = Autoscaler(cfg, store, FakeAdapter(depth=30, current=2),
                        lambda: memory(), env)
    d = scaler.tick()
    assert d["connected_nodes"] == 0 and d["stale_nodes"] == 1
    assert d["node_workers"] == 0
    assert d["cluster_capacity_workers"] == 4
    assert d["node_absorbable_workers"] == 0


# -- doctor -----------------------------------------------------------------

def _doctor_report(tmp_path, node_capacity):
    return doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE),
        env={"GROQ_API_KEY": "gsk-test-value-1234"},
        env_file=str(tmp_path / "missing"),
        gpu_probe=lambda: {"available": False, "tool": None,
                           "reason": "nvidia-smi not found; no NVIDIA driver"},
        node_capacity=node_capacity)


def test_doctor_unlocks_report_connected_node_capacity(tmp_path, store):
    register(store)
    report = _doctor_report(tmp_path, store.node_capacity())
    node = next(a for a in report["additions"] if a["name"] == "another_machine")
    assert node["status"] == "ok"
    assert "1 worker node" in node["connected_now"]
    assert "4" in node["connected_now"]
    assert "+4 worker capacity" in node["unlocks"]
    assert report["node_capacity"]["node_workers"] == 4


def test_doctor_without_nodes_is_honest_about_dispatch(tmp_path, store):
    report = _doctor_report(tmp_path, store.node_capacity())
    node = next(a for a in report["additions"] if a["name"] == "another_machine")
    assert "none connected" in node["connected_now"]
    assert "node join --work" in node["connected_now"]
    assert "dispatched" in node["unlocks"]
    assert report["node_capacity"]["node_workers"] == 0


def test_doctor_registry_read_is_read_only(cfg, tmp_path):
    # Missing database: no directory/database is created by asking.
    cfg["server"]["state_dir"] = str(tmp_path / "absent-state")
    assert doctor._read_node_capacity(cfg) is None
    assert not (tmp_path / "absent-state").exists()
    # Existing registry: capacity is read without opening a Store.
    cfg["server"]["state_dir"] = str(tmp_path / "state")
    live = Store(cfg)  # real clock, so the node is connected "now"
    register(live)
    cap = doctor._read_node_capacity(cfg)
    assert cap["connected_nodes"] == 1 and cap["node_workers"] == 4
    assert math.isfinite(cap["nodes"][0]["age_seconds"])


# -- shepherd hardening vs upstream registry bounds --------------------------

def test_summarize_huge_stale_window_clamps_to_a_day():
    nodes = [{"node_id": "n1", "name": "box", "capabilities": GOOD,
              "last_seen": 1000.0}]
    cap = summarize_node_capacity(nodes, now=1000.0 + 90000,
                                  stale_after=10 ** 9)
    assert cap["connected_nodes"] == 0 and cap["node_workers"] == 0
    assert cap["stale_nodes"] == 1


def test_summarize_sanitises_identity_and_bounds_rows():
    nodes = [{"node_id": "bad\nid", "name": "x" * 500, "capabilities": GOOD,
              "last_seen": 1000.0}] * 600
    cap = summarize_node_capacity(nodes, now=1000.0, stale_after=90)
    assert len(cap["nodes"]) == 512
    assert cap["nodes"][0]["node_id"] == "" and cap["nodes"][0]["name"] == ""
    assert cap["node_workers"] == 512 * 4


def test_doctor_refuses_symlinked_registry(cfg, tmp_path):
    cfg["server"]["state_dir"] = str(tmp_path / "state")
    live = Store(cfg)
    register(live)
    real = tmp_path / "state" / "megacook.sqlite3"
    moved = tmp_path / "elsewhere.sqlite3"
    real.rename(moved)
    real.symlink_to(moved)
    cap = doctor._read_node_capacity(cfg)
    assert cap["node_workers"] == 0 and cap["connected_nodes"] == 0
    assert "planted link" in cap["error"]


def test_doctor_planted_oversized_caps_and_control_name_fail_closed(cfg, tmp_path):
    cfg["server"]["state_dir"] = str(tmp_path / "state")
    live = Store(cfg)
    register(live)
    with live.tx() as db:
        db.execute("UPDATE nodes SET name=?, capabilities=?",
                   ("evil\nname", "x" * 100000))
    cap = doctor._read_node_capacity(cfg)
    assert cap["node_workers"] == 0 and cap["malformed_nodes"] == 1
    assert cap["nodes"][0]["name"] == ""


def test_autoscaler_malformed_node_summary_counts_zero(cfg, store, env, monkeypatch):
    register(store)
    monkeypatch.setattr(store, "node_capacity", lambda **kw: {
        "connected_nodes": 1, "stale_nodes": 0, "malformed_nodes": 0,
        "node_workers": 10 ** 9})
    scaler = Autoscaler(cfg, store, FakeAdapter(depth=30, current=2),
                        lambda: memory(), env)
    d = scaler.tick()
    assert d["node_workers"] == 0
    assert d["cluster_capacity_workers"] == d["ram_cap"]
    assert d["node_capacity_error"] == "ValueError"
    assert d["target_workers"] == 4  # local target unchanged
