"""Remainder of #296 after #352 (merged, closes #319).

#352 bounded discarded hook output via DEVNULL, but two regressions
remained (Milk review of #352):

1. DEVNULL + ``proc.wait()`` returns as soon as the leader exits, so a
   backgrounded child in the hook's own process group kept running
   unsupervised -- the sendguard reservation was consumed and heartbeat
   takeover marked done while the send was still in flight.  Before
   #352, pipe EOF supervised the whole group.  #296 requires no
   zombie/orphan processes.
2. The new 3600s hook-timeout cap was not aligned with config/alert
   validation: a config-valid ``alert.timeout_seconds=7200`` burned the
   sendguard reservation and the hook never ran.
"""

import copy
import os
import time
from pathlib import Path

import pytest

from megacook.alert import raise_alert, read_alerts
from megacook.config import ConfigError, validate
from megacook.heartbeat import Heartbeat
from megacook.hooks import run_command


def test_leader_exit_waits_for_same_group_grandchild(tmp_path):
    done = tmp_path / "done"
    start = time.monotonic()
    rc = run_command(
        f"sh -c 'sleep 0.6; touch {done}' & exit 0", 10)
    elapsed = time.monotonic() - start
    assert rc == 0
    # Caller must not report success while the backgrounded send lives.
    assert done.exists()
    assert elapsed >= 0.5


def test_lingering_grandchild_killed_at_timeout(tmp_path):
    pid_file = tmp_path / "pid"
    done = tmp_path / "done"
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        run_command(
            f"sh -c 'echo $$ > {pid_file}; sleep 5; touch {done}' & exit 0",
            0.5)
    assert time.monotonic() - start < 3
    pid = int(pid_file.read_text())
    # Killed: gone, or a zombie awaiting init's reap (holds nothing open).
    for _ in range(50):
        try:
            state = Path(f"/proc/{pid}/stat").read_bytes() \
                .rsplit(b")", 1)[1].split()[0]
        except (OSError, IndexError):
            break
        if state == b"Z":
            break
        time.sleep(0.02)
    else:
        raise AssertionError(f"grandchild {pid} still running")
    assert not done.exists()


def test_nonzero_leader_still_supervises_grandchild(tmp_path):
    done = tmp_path / "done"
    with pytest.raises(RuntimeError, match="status 3"):
        run_command(f"sh -c 'sleep 0.6; touch {done}' & exit 3", 10)
    assert done.exists()


def test_alert_timeout_over_cap_does_not_burn_sendguard(cfg, tmp_path):
    marker = tmp_path / "hook-ran"
    cfg["alert"] = {"hook": f"touch {marker}", "timeout_seconds": 7200}
    assert raise_alert(cfg, "k1", "boom") is True
    # Incident is still recorded (fail closed, not lost) ...
    assert read_alerts(cfg)["k1"]["open"] is True
    # ... but the hook is skipped before any sendguard reservation.
    assert not marker.exists()
    state = Path(cfg["server"]["state_dir"])
    assert not (state / "sendguard.sqlite3").exists()


@pytest.mark.parametrize("timeout", [7200, 1e308, 10**400])
def test_alert_huge_timeout_never_crashes_or_reserves(cfg, tmp_path, timeout):
    marker = tmp_path / "hook-ran"
    cfg["alert"] = {"hook": f"touch {marker}", "timeout_seconds": timeout}
    assert raise_alert(cfg, "k2", "boom") is True
    assert not marker.exists()
    state = Path(cfg["server"]["state_dir"])
    assert not (state / "sendguard.sqlite3").exists()


def test_config_rejects_hook_timeouts_over_cap(cfg):
    bad_alert = copy.deepcopy(cfg)
    bad_alert["alert"]["timeout_seconds"] = 7200
    with pytest.raises(ConfigError, match="timeout_seconds"):
        validate(bad_alert)

    bad_heartbeat = copy.deepcopy(cfg)
    bad_heartbeat["heartbeat"]["hook_timeout_seconds"] = 7200
    with pytest.raises(ConfigError, match="hook_timeout_seconds"):
        validate(bad_heartbeat)

    # The cap itself stays valid.
    ok = copy.deepcopy(cfg)
    ok["alert"]["timeout_seconds"] = 3600
    ok["heartbeat"]["hook_timeout_seconds"] = 3600
    validate(ok)


def test_heartbeat_over_cap_timeout_does_not_burn_sendguard(cfg, tmp_path):
    marker = tmp_path / "hook-ran"
    cfg["alert"] = {"hook": "", "timeout_seconds": 15}
    cfg["heartbeat"]["on_peer_down"] = f"touch {marker}"
    cfg["heartbeat"]["takeover_command"] = ""
    cfg["heartbeat"]["hook_timeout_seconds"] = 7200
    hb = Heartbeat.__new__(Heartbeat)
    hb.cfg, hb.h, hb.env = cfg, cfg["heartbeat"], {}
    hb.clock = lambda: 1000.0
    hb.last_peer_ts, hb.watch_started = 900.0, 800.0
    hb.takeover_disabled = hb.takeover_done = False
    hb.peer_role_verified, hb.down_ticks = False, 0
    hb.last_peer_status = None
    hb._on_down()
    assert not marker.exists()
    state = Path(cfg["server"]["state_dir"])
    assert not (state / "sendguard.sqlite3").exists()
