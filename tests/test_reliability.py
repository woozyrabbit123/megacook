import json
from pathlib import Path

from megacook.alert import clear_alert, raise_alert, read_alerts
from megacook.autoscaler import Autoscaler
from megacook.crashlog import record_crash
from megacook.store import Store


OR = "recursive/flint-v1.1:free"


class FakeAdapter:
    def __init__(self, depth=0, current=1):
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


def memory(available=8300, swap_free=1000):
    return {"available_mb": available, "swap_total_mb": 1000, "swap_free_mb": swap_free}


def test_record_crash_writes_exit_status_and_log_lines(cfg, tmp_path):
    path = record_crash(
        cfg, "megacook-router.service",
        result="exit-code", exit_code="exited", exit_status="1",
        log_lines=["router failed to bind", "quota database error"],
        clock=lambda: 1_700_000_000.0,
    )
    text = Path(path).read_text()
    assert "megacook-router.service" in text
    assert "exit-code" in text
    assert "exited" in text
    assert "router failed to bind" in text
    latest = json.loads((Path(cfg["server"]["state_dir"]) / "crash-latest.json").read_text())
    assert latest["unit"] == "megacook-router.service"
    assert latest["exit_status"] == "1"


def test_failed_unit_alert_is_deduplicated(cfg, tmp_path):
    hook = tmp_path / "hook"
    hook.write_text("#!/bin/sh\nprintf '%s\\n' \"$MEGACOOK_ALERT_KEY\" >> \"$1\"\n")
    hook.chmod(0o755)
    out = tmp_path / "hook.out"
    cfg["alert"] = {"hook": [str(hook), str(out)], "timeout_seconds": 5}
    env = {"OPENROUTER_API_KEY": "must-not-leak"}
    assert raise_alert(cfg, "unit-failed:megacook-router.service", "start limit hit", env=env) is True
    assert raise_alert(cfg, "unit-failed:megacook-router.service", "start limit hit again", env=env) is False
    assert out.read_text().splitlines() == ["unit-failed:megacook-router.service"]
    assert read_alerts(cfg)["unit-failed:megacook-router.service"]["open"] is True
    clear_alert(cfg, "unit-failed:megacook-router.service")
    assert raise_alert(cfg, "unit-failed:megacook-router.service", "new incident", env=env) is True
    assert out.read_text().splitlines() == [
        "unit-failed:megacook-router.service",
        "unit-failed:megacook-router.service",
    ]


def test_alert_hook_does_not_receive_provider_secrets(cfg, tmp_path):
    hook = tmp_path / "hook"
    hook.write_text("#!/bin/sh\nprintf '%s' \"${OPENROUTER_API_KEY-missing}\" > \"$1\"\n")
    hook.chmod(0o755)
    out = tmp_path / "secret.out"
    cfg["alert"] = {"hook": [str(hook), str(out)], "timeout_seconds": 5}
    raise_alert(cfg, "unit-failed:megacook-autoscaler.service", "failed",
                env={"OPENROUTER_API_KEY": "leaked-key"})
    assert out.read_text() == "missing"


def test_autoscaler_starts_low_after_restart(cfg, store, env):
    cfg["autoscaler"]["dry_run"] = False
    adapter = FakeAdapter(depth=30, current=6)
    scaler = Autoscaler(cfg, store, adapter, lambda: memory(), env, ramp_on_start=True)
    decision = scaler.tick()
    assert decision["target_workers"] == cfg["autoscaler"]["min_workers"]
    assert adapter.current == cfg["autoscaler"]["min_workers"]
    assert decision.get("restart_ramp") is True


def test_restart_does_not_replay_requests_or_reset_quota(cfg, store, router, upstream):
    selected, _ = router.complete({"model": "openrouter/" + OR, "messages": [{"role": "user", "content": "hi"}]})
    assert selected == "openrouter/" + OR
    calls = len(upstream.calls)
    used = store.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]
    restarted = Store(cfg, store.clock)
    assert restarted.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"] == used
    assert len(upstream.calls) == calls
