"""Behavioural tests for megacook.cli: subcommand wiring, output and error exits."""
from __future__ import annotations

import fcntl
import io
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from megacook import cli
from megacook.heartbeat import SPLIT_BRAIN_WARNING, Heartbeat
from megacook.opencode_workers import DeadLetterError
from megacook.store import Store


class StatsServer:
    """Loopback HTTP server for the running-router /stats probe."""

    def __init__(self, payload):
        body = json.dumps(payload).encode() if not isinstance(payload, bytes) else payload
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                outer.paths.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.paths = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


class FakeRouter:
    def __init__(self, models, statuses):
        self.models = models
        self.statuses = statuses
        self.store = self

    def stats(self):
        return {"models": [dict(m) for m in self.models]}

    def status(self, provider, model_id):
        return {"available": self.statuses[(provider, model_id)]}


def run(cfg, monkeypatch, argv):
    monkeypatch.setattr(cli, "load", lambda path=None: cfg)
    return cli.main(argv)


# -- live_or_local ---------------------------------------------------------------


def test_live_or_local_prefers_healthy_running_router(cfg):
    payload = {"free_only": True, "models": [{"id": "m1"}], "usage": {"requests": 3}}
    with StatsServer(payload) as srv:
        cfg["server"]["port"] = srv.port
        out = cli.live_or_local(cfg, router=None)
        assert srv.paths == ["/stats"]
    assert out == payload


def test_live_or_local_falls_back_to_local_and_marks_unconfigured(cfg):
    cfg["server"]["port"] = 1
    router = FakeRouter(
        models=[
            {"provider": "p1", "id": "m1", "configured": False},
            {"provider": "p2", "id": "m2", "configured": False},
            {"provider": "p3", "id": "m3", "configured": True, "available": True},
        ],
        statuses={("p1", "m1"): False, ("p2", "m2"): True, ("p3", "m3"): False},
    )
    out = cli.live_or_local(cfg, router)
    by_id = {row["id"]: row for row in out["models"]}
    assert by_id["m1"]["available"] is False
    assert by_id["m2"]["available"] is None
    assert by_id["m3"]["available"] is True

    with StatsServer({"free_only": False, "models": []}) as srv:
        cfg["server"]["port"] = srv.port
        out2 = cli.live_or_local(cfg, router)
    assert out2["models"][0]["id"] == "m1"


def test_live_or_local_invalid_json_falls_back(cfg):
    cfg["server"]["port"] = 1
    router = FakeRouter(models=[], statuses={})
    with StatsServer(b"not json") as srv:
        cfg["server"]["port"] = srv.port
        assert cli.live_or_local(cfg, router) == {"models": []}


def test_service_health_reports_three_status_strings(cfg, store):
    out = cli._service_health(cfg, store)
    assert set(out) == {"router", "autoscaler", "quota"}
    assert all(isinstance(v, str) for v in out.values())


# -- secgate ---------------------------------------------------------------------


def test_secgate_reads_text_file_and_stdin(cfg, tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr("megacook.secgate.run_cli", lambda kind, text: calls.append((kind, text)) or 7)
    artifact = tmp_path / "a.txt"
    artifact.write_text("FILEDATA", encoding="utf-8")

    rc = cli.main(["secgate", "--kind", "merge", "--text", "TXT", "--file", str(artifact)])
    assert rc == 7
    assert calls[-1] == ("merge", f"TXT\n### FILE {artifact}\nFILEDATA")

    monkeypatch.setattr("sys.stdin", io.StringIO("FROM STDIN"))
    assert cli.main(["secgate", "--kind", "code"]) == 7
    assert calls[-1] == ("code", "FROM STDIN")

    missing = tmp_path / "missing.txt"
    assert cli.main(["secgate", "--file", str(missing)]) == 30
    assert "cannot read" in capsys.readouterr().err
    assert len(calls) == 2


# -- config loading and wrappers -------------------------------------------------


def test_config_equals_form_and_split_brain_warning(cfg, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli, "load", lambda path=None: seen.append(path) or cfg)
    rc = cli.main(["check-config", "--config=/tmp/example.toml"])
    assert rc == 0
    assert seen == ["/tmp/example.toml"]
    assert capsys.readouterr().out.strip() == "configuration OK"

    cfg["heartbeat"]["takeover_command"] = "echo switch"
    rc = cli.main(["check-config"])
    out = capsys.readouterr().out
    assert rc == 0
    assert SPLIT_BRAIN_WARNING in out
    assert out.rstrip().endswith("configuration OK")


def test_wrapper_subcommands_forward_help_and_exit_codes(cfg, monkeypatch):
    import megacook.consult.cli as consult_cli
    import megacook.remote_queue as rq
    import megacook.selfbuild.cli as selfbuild_cli

    seen = []
    monkeypatch.setattr(selfbuild_cli, "main", lambda args: seen.append(("sb", args)) or 0)
    monkeypatch.setattr(consult_cli, "main", lambda args: seen.append(("cs", args)) or 4)
    monkeypatch.setattr(rq, "main", lambda args: seen.append(("rq", args)) or 0)

    assert cli.main(["selfbuild", "status"]) == 0
    assert cli.main(["consult", "seats"]) == 4
    assert cli.main(["remote-queue", "status"]) == 0
    assert seen == [("sb", ["status"]), ("cs", ["seats"]), ("rq", ["status"])]

    assert cli.main(["selfbuild", "--help"]) == 0
    assert cli.main(["consult", "--help"]) == 4
    assert cli.main(["remote-queue", "--help"]) == 0
    assert seen[-3:] == [("sb", ["--help"]), ("cs", ["--help"]), ("rq", ["--help"])]

    assert cli.main(["selfbuild"]) == 2
    assert cli.main(["consult"]) == 2
    assert cli.main(["remote-queue"]) == 2

    def boom(code):
        raise SystemExit(code)

    monkeypatch.setattr(selfbuild_cli, "main", lambda args: boom(2))
    monkeypatch.setattr(consult_cli, "main", lambda args: boom(None))
    monkeypatch.setattr(rq, "main", lambda args: boom(3))
    assert cli.main(["selfbuild", "bogus"]) == 2
    assert cli.main(["consult", "bogus"]) == 2
    assert cli.main(["remote-queue", "bogus"]) == 3


def test_doctor_dispatches_with_config_and_json(cfg, monkeypatch):
    seen = []
    monkeypatch.setattr("megacook.doctor.run_cli",
                        lambda config, as_json=False: seen.append((config, as_json)) or 1)
    assert cli.main(["doctor", "--json", "--config", "/tmp/d.toml"]) == 1
    assert seen == [("/tmp/d.toml", True)]


# -- record-crash / alert --------------------------------------------------------


def test_record_crash_writes_log_and_reports_path(cfg, monkeypatch, capsys):
    monkeypatch.setenv("SERVICE_RESULT", "exit-code")
    rc = run(cfg, monkeypatch, ["record-crash", "--unit", "demo.service"])
    out = capsys.readouterr().out.strip()
    assert rc == 0
    path = Path(out)
    assert path.name == "crash.log"
    record = json.loads(path.read_text().splitlines()[-1])
    assert record["unit"] == "demo.service"
    assert record["result"] == "exit-code"


def test_alert_raises_then_clears(cfg, monkeypatch):
    from megacook.alert import read_alerts

    assert run(cfg, monkeypatch, ["alert", "--unit", "u.service", "--reason", "boom"]) == 0
    alerts = read_alerts(cfg)
    key = "unit-failed:u.service"
    assert alerts[key]["open"] is True
    assert "boom" in alerts[key]["message"]

    assert run(cfg, monkeypatch, ["alert", "--unit", "u.service", "--clear"]) == 0
    assert read_alerts(cfg)[key]["open"] is False


# -- backup / restore / verify ---------------------------------------------------


def test_backup_then_verify_cli_round_trip(cfg, monkeypatch, tmp_path, capsys):
    cfg["backup"]["dir"] = str(tmp_path / "backups")
    cfg["backup"]["keep"] = 2
    config_file = tmp_path / "config.toml"
    config_file.write_text("# test config\n", encoding="utf-8")
    monkeypatch.setattr(cli, "config_path", lambda path: config_file)
    monkeypatch.setattr(cli, "load", lambda path=None: cfg)
    Store(cfg)  # create the quota database that backup snapshots
    assert cli.main(["backup", "--config", str(config_file)]) == 0
    snapshot = Path(capsys.readouterr().out.strip())
    assert snapshot.is_dir()
    assert (snapshot / "megacook.sqlite3").exists()

    assert cli.main(["verify", "--config", str(config_file)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True


def test_restore_without_snapshots_fails_as_backup_error(cfg, monkeypatch, capsys):
    import megacook.backup as backup_mod

    monkeypatch.setattr(backup_mod, "assert_owner_restore", lambda *a, **k: None)
    monkeypatch.setattr(backup_mod, "list_backups", lambda cfg: [])
    rc = run(cfg, monkeypatch, ["restore", "--latest"])
    assert rc == 2
    assert "no backups available to restore" in capsys.readouterr().err


# -- opencode workers CLI --------------------------------------------------------


class FakePool:
    def __init__(self, cfg, store):
        self.cfg = cfg
        self.queue_file = None
        self.job_timeout = 30.0
        self.ran = []
        self.forever = False

    def run_job(self, job):
        self.ran.append(job)
        if job["prompt"] == "fail":
            return {"success": False, "error": "model exploded"}
        answer = Path(self.cfg["server"]["state_dir"]) / "answer.txt"
        answer.parent.mkdir(parents=True, exist_ok=True)
        answer.write_text("the answer\n", encoding="utf-8")
        return {"success": True, "answer_file": str(answer), "id": job["id"]}

    def enqueue(self, fields):
        self.ran.append(("enqueue", fields))
        return {"id": fields.get("id") or "job-1"}

    def run_once(self, max_jobs=None, desired=None):
        self.ran.append(("once", max_jobs, desired))
        return {"processed": 1}

    def run_forever(self, max_jobs=None):
        self.ran.append(("forever", max_jobs))
        self.forever = True

    def summary(self):
        return {"queued": 0, "state": "idle"}

    def requeue_dead_letter(self, job_id):
        return {"id": job_id} if job_id == "known" else None


@pytest.fixture
def fake_opencode(monkeypatch):
    import megacook.opencode_workers as oc

    monkeypatch.setattr(oc, "WorkerPool", FakePool)
    monkeypatch.setattr(oc, "discover_models", lambda binary: ["raw/model"])
    monkeypatch.setattr(oc, "resolve_models", lambda configured, discovered: ["opencode/free-1", "opencode/free-2"])
    return oc


def test_opencode_models_run_and_failure(cfg, monkeypatch, fake_opencode, capsys):
    assert run(cfg, monkeypatch, ["opencode", "models"]) == 0
    assert capsys.readouterr().out.splitlines() == ["opencode/free-1", "opencode/free-2"]

    rc = run(cfg, monkeypatch, ["opencode", "run", "hello", "--model", "opencode/free-1",
                                "--workdir", "/tmp/w", "--timeout", "12.5"])
    assert rc == 0
    assert capsys.readouterr().out.strip() == "the answer"

    assert run(cfg, monkeypatch, ["opencode", "run", "hello", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["success"] is True

    assert run(cfg, monkeypatch, ["opencode", "run", "fail"]) == 1
    assert "opencode worker failed: model exploded" in capsys.readouterr().err


def test_opencode_submit_pool_status_requeue(cfg, monkeypatch, fake_opencode, capsys, tmp_path):
    assert run(cfg, monkeypatch, ["opencode", "submit", "do it", "--id", "j7", "--out", "o.txt"]) == 0
    assert capsys.readouterr().out.strip() == "j7"

    queue = tmp_path / "q.jsonl"
    assert run(cfg, monkeypatch, ["opencode", "pool", "--once", "--queue", str(queue),
                                  "--workers", "3", "--max-jobs", "5"]) == 0
    assert json.loads(capsys.readouterr().out) == {"processed": 1}

    assert run(cfg, monkeypatch, ["opencode", "pool", "--max-jobs", "1"]) == 0

    assert run(cfg, monkeypatch, ["opencode", "status"]) == 0
    assert json.loads(capsys.readouterr().out) == {"queued": 0, "state": "idle"}

    assert run(cfg, monkeypatch, ["opencode", "requeue", "known"]) == 0
    assert capsys.readouterr().out.strip() == "known"
    assert run(cfg, monkeypatch, ["opencode", "requeue", "missing"]) == 1
    assert "no parked opencode job" in capsys.readouterr().err

    assert cli._opencode(cfg, SimpleNamespace(opencode_command="bogus")) == 2


def test_opencode_dead_letter_error_exits_2(cfg, monkeypatch, fake_opencode, capsys):
    def broken_enqueue(self, fields):
        raise DeadLetterError("dead-letter file is corrupt")

    monkeypatch.setattr(FakePool, "enqueue", broken_enqueue)
    assert run(cfg, monkeypatch, ["opencode", "submit", "x"]) == 2
    assert "dead-letter file is corrupt" in capsys.readouterr().err


# -- autoscaler / heartbeat / enable-provider -----------------------------------


def test_autoscaler_once_unconfigured_passes_then_configured_runs(cfg, monkeypatch, capsys):
    assert run(cfg, monkeypatch, ["autoscaler", "--once"]) == 2
    assert "TODO: configure autoscaler.adapter" in capsys.readouterr().err

    adapter = cfg["autoscaler"]["adapter"]
    adapter["queue_depth"]["command"] = "echo 2"
    adapter["current_workers"]["command"] = "echo 0"
    adapter["set_workers"]["command"] = "echo 0"
    assert run(cfg, monkeypatch, ["autoscaler", "--once"]) == 0
    decision = json.loads(capsys.readouterr().out)
    assert "target_workers" in decision and "queue_depth" in decision


def test_autoscaler_lock_contention_exits_2(cfg, monkeypatch, capsys):
    state = Path(cfg["server"]["state_dir"])
    state.mkdir(parents=True, exist_ok=True)
    lock_path = state / "autoscaler.lock"
    with lock_path.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run(cfg, monkeypatch, ["autoscaler", "--once"]) == 2
        assert "another megacook autoscaler is running" in capsys.readouterr().err


def test_heartbeat_once_and_missing_secret(cfg, monkeypatch, capsys):
    cfg["heartbeat"]["enabled"] = False
    assert run(cfg, monkeypatch, ["heartbeat", "--once"]) == 0
    assert isinstance(json.loads(capsys.readouterr().out), dict)

    cfg["heartbeat"]["enabled"] = True
    secret_env = cfg["heartbeat"]["secret_env"]
    monkeypatch.delenv(secret_env, raising=False)
    assert run(cfg, monkeypatch, ["heartbeat", "--once"]) == 2
    assert "is missing" in capsys.readouterr().err


def test_heartbeat_service_wires_watchdog_health_check(cfg, monkeypatch):
    cfg["heartbeat"]["enabled"] = False
    watchers = []
    monkeypatch.setattr("megacook.watchdog.start_watchdog",
                        lambda check, interval: watchers.append((check, interval)))

    def fake_run(self):
        self.last_tick = self.clock()

    monkeypatch.setattr(Heartbeat, "run", fake_run)
    assert run(cfg, monkeypatch, ["heartbeat"]) == 0
    assert len(watchers) == 1
    check, interval = watchers[0]
    assert interval == cfg["health"]["watchdog_interval_seconds"]
    assert check() is True
    node = next(c.cell_contents for c in check.__closure__ if hasattr(c.cell_contents, "last_tick"))
    stale = max(30.0, cfg["heartbeat"]["interval_seconds"] * 3)
    node.last_tick = node.clock() - stale - 1
    assert check() is False


def test_enable_provider_clears_flag_and_rejects_unknown(cfg, monkeypatch, capsys, store):
    name = sorted(cfg["providers"])[0]
    store.set_state(f"hard_disabled:{name}", "1")
    assert run(cfg, monkeypatch, ["enable-provider", name]) == 0
    assert f"{name} hard-disable cleared" in capsys.readouterr().out
    assert store.get_state(f"hard_disabled:{name}") == ""

    assert run(cfg, monkeypatch, ["enable-provider", "no-such-provider"]) == 2
    assert "unknown provider no-such-provider" in capsys.readouterr().err


# -- rank / stats / usage output ------------------------------------------------


def sample_live():
    return {
        "free_only": True,
        "models": [
            {"model": "p/m1", "score": 0.91234, "success_rate": 0.5,
             "p50_latency_seconds": 1.25, "p95_latency_seconds": None,
             "requests": 12, "available": True, "last_error": {"error": "429"}},
            {"model": "p/m2", "score": None, "success_rate": None,
             "p50_latency_seconds": None, "p95_latency_seconds": 3.0,
             "requests": 0, "available": None, "last_error": None},
        ],
        "usage": {
            "requests": 4, "successful": 3, "total_tokens": 100,
            "tokens_per_success": 33.333, "prompt_tokens": 40, "completion_tokens": 60,
            "reasoning_tokens": 0, "cached_tokens": 5,
            "by_model": {"p/m1": {"requests": 4, "successful": 3, "total_tokens": 100,
                                  "tokens_per_success": None}},
        },
        "tasks": {
            "tasks": 2, "successful": 1, "requests": 5, "total_tokens": 50,
            "requests_per_successful_task": 2.5, "retries_per_successful_task": None,
            "by_role": {"worker": {"tasks": 2, "successful": 1, "requests": 5,
                                   "requests_per_successful_task": None,
                                   "retries_per_successful_task": 0.5,
                                   "total_tokens": 50}},
        },
        "provider_usage": {
            "p": {"requests": 4, "successes": 3, "rate_limits": 1, "total_tokens": 100,
                  "mean_latency_seconds": 0.5, "today": {"requests": 2}},
            "q": {"requests": 0, "successes": 0, "rate_limits": 0, "total_tokens": 0,
                  "mean_latency_seconds": None},
        },
        "provider_health": {"p": {"demoted": True, "reasons": ["429s", "latency"],
                                  "rate_limit_rate": 0.25},
                            "q": {"demoted": False}},
    }


def test_stats_and_rank_json_and_table(cfg, monkeypatch, capsys):
    live = sample_live()
    monkeypatch.setattr(cli, "live_or_local", lambda cfg, router: live)
    store = Store(cfg)
    monkeypatch.setattr("megacook.store.Store", lambda cfg: store)

    assert run(cfg, monkeypatch, ["stats"]) == 0
    assert json.loads(capsys.readouterr().out)["free_only"] is True

    assert run(cfg, monkeypatch, ["rank", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["model"] for r in rows] == ["p/m1", "p/m2"]

    assert run(cfg, monkeypatch, ["rank"]) == 0
    table = capsys.readouterr().out
    assert "p/m1" in table and "0.912" in table and "429" in table
    assert "p/m2" in table and "?" in table


def test_usage_json_and_human_tables(cfg, monkeypatch, capsys):
    live = sample_live()
    monkeypatch.setattr(cli, "live_or_local", lambda cfg, router: live)
    monkeypatch.setattr("megacook.store.Store", lambda cfg: Store(cfg))

    assert run(cfg, monkeypatch, ["usage", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["usage"]["requests"] == 4
    assert data["tasks"]["tasks"] == 2
    assert data["providers"]["p"]["rate_limits"] == 1

    assert run(cfg, monkeypatch, ["usage"]) == 0
    out = capsys.readouterr().out
    assert "MODEL" in out and "TOTAL" in out and "p/m1" in out
    assert "TASKS" in out and "worker" in out and "ALL" in out
    assert "PROVIDER" in out and "demoted:429s,latency" in out


# -- router service wiring and top-level exception mapping ---------------------


def test_router_command_starts_watchdog_and_serves(cfg, monkeypatch):
    from megacook import health as health_mod
    from megacook import server as server_mod
    from megacook import watchdog as watchdog_mod

    store = Store(cfg)
    monkeypatch.setattr("megacook.store.Store", lambda cfg: store)
    calls = []
    monkeypatch.setattr(health_mod, "check_router", lambda cfg: {"ok": True})
    monkeypatch.setattr(watchdog_mod, "start_watchdog",
                        lambda check, interval: calls.append(("watchdog", check, interval)))
    monkeypatch.setattr(server_mod, "serve", lambda router: calls.append(("serve", router)))
    assert run(cfg, monkeypatch, ["router"]) == 0
    assert calls[0][0] == "watchdog"
    assert calls[0][1]() is True
    assert calls[0][2] == cfg["health"]["watchdog_interval_seconds"]
    assert calls[1][0] == "serve"


def test_quota_database_error_maps_to_exit_2(cfg, monkeypatch, capsys):
    class BrokenStore:
        def __init__(self, cfg):
            raise sqlite3.OperationalError("database disk image is malformed")

    monkeypatch.setattr("megacook.store.Store", BrokenStore)
    assert run(cfg, monkeypatch, ["stats"]) == 2
    err = capsys.readouterr().err
    assert "quota database error" in err and "refusing to start" in err


def test_unexpected_exception_is_not_swallowed(cfg, monkeypatch):
    def boom(cfg, router):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(cli, "live_or_local", boom)
    store = Store(cfg)
    monkeypatch.setattr("megacook.store.Store", lambda cfg: store)
    with pytest.raises(RuntimeError, match="kaboom"):
        run(cfg, monkeypatch, ["stats"])
