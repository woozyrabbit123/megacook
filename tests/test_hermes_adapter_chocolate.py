"""Built-in Hermes autoscaler adapter (megacook.hermes_adapter).

INSTALL.md section 6 was a TODO and the generic command adapter runs shell
strings without respecting dry_run itself. These tests drive the plugin
adapter with fake Hermes commands (small Python scripts) and prove: argv
only (no shell injection), dry-run spawns no set command, secrets are
stripped from children, and every failure mode fails closed instead of
guessing a count. On upstream main the module does not exist, so every
test here fails there.
"""
import copy
import json
import sys
import time

import pytest

from megacook.autoscaler import AdapterNotConfigured, Autoscaler, make_adapter
from megacook.hermes_adapter import (
    HermesAdapter,
    HermesAdapterError,
    HermesAdapterNotConfigured,
)


def write_fake(tmp_path, name, body):
    path = tmp_path / name
    path.write_text(body)
    return [sys.executable, str(path)]


def stateful_fake(tmp_path):
    """A fake Hermes whose worker cap lives in a file, like a real CLI."""
    state = tmp_path / "workers"
    state.write_text("2")
    calls = tmp_path / "set-calls.jsonl"
    queue = write_fake(tmp_path, "queue.py", "print(7)\n")
    current = write_fake(
        tmp_path, "current.py",
        f"print(open({str(state)!r}).read().strip())\n")
    setter = write_fake(tmp_path, "set.py", (
        "import json, os, sys\n"
        f"open({str(calls)!r}, 'a').write(json.dumps("
        "{'argv': sys.argv[1:], 'env_workers': os.environ.get('MEGACOOK_WORKERS')}) + '\\n')\n"
        f"open({str(state)!r}, 'w').write(sys.argv[1])\n"))
    return state, calls, queue, current, setter


def adapter_cfg(queue, current, setter, **over):
    cfg = {
        "dry_run": False,
        "max_workers": 8,
        "adapter_timeout_seconds": 5,
        "adapter": {
            "type": "plugin",
            "plugin": "megacook.hermes_adapter:HermesAdapter",
            "queue_depth": {"command": queue},
            "current_workers": {"command": current},
            "set_workers": {"command": setter + ["{n}"]},
        },
    }
    cfg.update(over)
    return cfg


def simple_cfg(tmp_path, queue_body="print(3)\n", current_body="print(1)\n",
               set_body="pass\n", **over):
    return adapter_cfg(
        write_fake(tmp_path, "q.py", queue_body),
        write_fake(tmp_path, "c.py", current_body),
        write_fake(tmp_path, "s.py", set_body), **over)


# --------------------------------------------------------------- happy path

def test_plugin_adapter_reads_and_sets_via_fake_hermes(tmp_path):
    state, calls, queue, current, setter = stateful_fake(tmp_path)
    cfg = {"autoscaler": adapter_cfg(queue, current, setter)}
    adapter = make_adapter(cfg)
    assert isinstance(adapter, HermesAdapter)
    assert adapter.queue_depth() == 7
    assert adapter.current_workers() == 2
    adapter.set_workers(5)
    assert adapter.current_workers() == 5
    assert state.read_text() == "5"
    recorded = [json.loads(line) for line in calls.read_text().splitlines()]
    assert recorded == [{"argv": ["5"], "env_workers": "5"}]
    assert adapter.last_desired_workers == 5


def test_json_output_with_json_path_and_embedded_placeholder(tmp_path):
    queue = write_fake(tmp_path, "q.py",
                       "import json; print(json.dumps({'data': {'ready': 4}}))\n")
    current = write_fake(tmp_path, "c.py", "print('[2]')\n")
    seen = tmp_path / "seen"
    setter = write_fake(tmp_path, "s.py",
                        f"import sys; open({str(seen)!r}, 'w').write(sys.argv[1])\n")
    cfg = adapter_cfg(queue, current, setter)
    cfg["adapter"]["queue_depth"]["json_path"] = "data.ready"
    cfg["adapter"]["current_workers"]["json_path"] = "0"
    cfg["adapter"]["set_workers"]["command"] = setter + ["workers={n}"]
    adapter = HermesAdapter(cfg)
    assert adapter.queue_depth() == 4
    assert adapter.current_workers() == 2
    adapter.set_workers(0)  # zero is a real target (quota/RAM emergency)
    assert seen.read_text() == "workers=0"


def test_full_config_dict_is_accepted_for_direct_use(tmp_path):
    cfg = simple_cfg(tmp_path)
    assert HermesAdapter({"autoscaler": cfg}).queue_depth() == 3


# ------------------------------------------------------------------ dry-run

def test_dry_run_is_the_default_and_set_workers_spawns_nothing(tmp_path):
    state, calls, queue, current, setter = stateful_fake(tmp_path)
    cfg = adapter_cfg(queue, current, setter)
    del cfg["dry_run"]
    adapter = HermesAdapter(cfg)
    assert adapter.dry_run is True
    # Reads still run so the autoscaler can log its would-be decision.
    assert adapter.queue_depth() == 7 and adapter.current_workers() == 2
    adapter.set_workers(6)
    assert adapter.last_desired_workers == 6
    assert not calls.exists() and state.read_text() == "2"


@pytest.mark.parametrize("bad", ["false", "true", 0, 1, None])
def test_non_boolean_dry_run_fails_closed_at_construction(tmp_path, bad):
    with pytest.raises(ValueError, match="dry_run"):
        HermesAdapter(simple_cfg(tmp_path, dry_run=bad))


def test_dry_run_still_validates_the_worker_count(tmp_path):
    adapter = HermesAdapter(simple_cfg(tmp_path, dry_run=True))
    with pytest.raises(ValueError):
        adapter.set_workers(99)
    assert adapter.last_desired_workers is None


def test_autoscaler_tick_dry_then_live_with_hermes_adapter(cfg, store, env,
                                                           tmp_path):
    state, calls, queue, current, setter = stateful_fake(tmp_path)
    c = copy.deepcopy(cfg)
    c["autoscaler"].update(dry_run=True, min_workers=1, max_workers=8,
                           scale_up_cycles=1)
    c["autoscaler"]["adapter"] = adapter_cfg(queue, current, setter)["adapter"]
    memory = lambda: {"available_mb": 50000, "total_mb": 64000,
                      "swap_total_mb": 0, "swap_free_mb": 0}
    scaler = Autoscaler(c, store, make_adapter(c), memory, env,
                        loadavg=lambda: 0.5)
    decision = scaler.tick()
    assert decision["dry_run"] is True and decision["applied"] is False
    assert decision["queue_depth"] == 7
    assert not calls.exists()  # dry-run changed nothing in Hermes

    c["autoscaler"]["dry_run"] = False
    scaler = Autoscaler(c, store, make_adapter(c), memory, env,
                        loadavg=lambda: 0.5)
    decision = scaler.tick()
    assert decision["applied"] is True
    assert int(state.read_text()) == decision["target_workers"]


# ------------------------------------------------------- no shell injection

@pytest.mark.parametrize("bad", ["3; touch pwned", "3", 3.0, True, -1, 9])
def test_set_workers_rejects_non_integer_or_out_of_range(tmp_path, bad):
    state, calls, queue, current, setter = stateful_fake(tmp_path)
    adapter = HermesAdapter(adapter_cfg(queue, current, setter))
    with pytest.raises(ValueError):
        adapter.set_workers(bad)
    assert not calls.exists()


def test_metacharacters_are_one_literal_argv_entry(tmp_path):
    pwned = tmp_path / "pwned"
    seen = tmp_path / "argv.json"
    setter = write_fake(
        tmp_path, "argv_set.py",
        f"import json, sys; open({str(seen)!r}, 'w').write(json.dumps(sys.argv[1:]))\n")
    cfg = simple_cfg(tmp_path)
    cfg["adapter"]["set_workers"]["command"] = setter + [
        f"3; touch {pwned}", "$(touch %s)" % pwned, "{n}"]
    HermesAdapter(cfg).set_workers(3)
    assert json.loads(seen.read_text()) == [
        f"3; touch {pwned}", f"$(touch {pwned})", "3"]
    assert not pwned.exists()


def test_shell_string_command_is_refused_with_migration_hint(tmp_path):
    cfg = simple_cfg(tmp_path)
    cfg["adapter"]["queue_depth"]["command"] = "hermes queue; echo 3"
    with pytest.raises(ValueError, match="argument array"):
        HermesAdapter(cfg)


@pytest.mark.parametrize("where,command", [
    ("queue_depth", ["hermes", "{n}"]),          # reads get no count
    ("set_workers", ["hermes", "{workers}"]),    # unknown placeholder
    ("set_workers", ["hermes", "{}"]),
    ("queue_depth", ["./hermes", "queue"]),      # cwd-dependent program
    ("queue_depth", ["hermes", "queue\ndepth"]),
])
def test_dangerous_or_ambiguous_commands_are_refused(tmp_path, where, command):
    cfg = simple_cfg(tmp_path)
    cfg["adapter"][where]["command"] = command
    with pytest.raises(ValueError):
        HermesAdapter(cfg)


# ------------------------------------------------------------ fail closed

@pytest.mark.parametrize("mutate", [
    lambda c: c["adapter"]["queue_depth"].update(command=""),
    lambda c: c["adapter"]["current_workers"].update(command=[]),
    lambda c: c["adapter"]["set_workers"].pop("command"),
    lambda c: c["adapter"].pop("queue_depth"),
    lambda c: c["adapter"]["queue_depth"].update(command=["TODO", "x"]),
    lambda c: c.pop("adapter"),
])
def test_unconfigured_adapter_raises_not_configured(tmp_path, mutate):
    cfg = simple_cfg(tmp_path)
    mutate(cfg)
    with pytest.raises(HermesAdapterNotConfigured):
        HermesAdapter(cfg)
    # The autoscaler loop special-cases AdapterNotConfigured (log in
    # dry-run, exit live), so the subclass relationship is load-bearing.
    assert issubclass(HermesAdapterNotConfigured, AdapterNotConfigured)


@pytest.mark.parametrize("mutate", [
    lambda c: c["adapter"].update(typo_key=True),
    lambda c: c["adapter"]["queue_depth"].update(typo_key=True),
    lambda c: c["adapter"]["queue_depth"].update(url="http://127.0.0.1:9/x"),
    lambda c: c["adapter"]["queue_depth"].update(token_env="HERMES_TOKEN"),
    lambda c: c["adapter"]["queue_depth"].update(method="POST"),
    lambda c: c["adapter"]["set_workers"].update(method="GET"),
    lambda c: c["adapter"]["set_workers"].update(body_field="count"),
    lambda c: c["adapter"]["queue_depth"].update(json_path="data..count"),
    lambda c: c["adapter"]["set_workers"].update(json_path="data.count"),
    lambda c: c.update(max_workers=33),
    lambda c: c.update(max_workers=0),
    lambda c: c.update(max_workers=True),
    lambda c: c.update(adapter_timeout_seconds=0),
    lambda c: c.update(adapter_timeout_seconds=float("inf")),
    lambda c: c["adapter"].update(verify_set_workers="yes"),
    lambda c: c["adapter"].update(pass_env="HERMES_TOKEN"),
    lambda c: c["adapter"].update(pass_env=["LD_PRELOAD"]),
    lambda c: c["adapter"].update(pass_env=["MEGACOOK_HEARTBEAT_SECRET"]),
    lambda c: c["adapter"].update(type="command"),
    lambda c: c["adapter"].update(plugin="other.module:Other"),
])
def test_malformed_config_fails_at_construction(tmp_path, mutate):
    cfg = simple_cfg(tmp_path)
    mutate(cfg)
    with pytest.raises(ValueError):
        HermesAdapter(cfg)


@pytest.mark.parametrize("body", [
    "pass\n",                                  # prints nothing
    "print('')\n",
    "print('abc')\n",
    "print('-1')\n",
    "print('3.0')\n",
    "print('true')\n",
    "print('3 tasks')\n",
    "print('1000000001')\n",                   # absurd count
    "import sys; sys.stdout.buffer.write(b'\\xff\\xfe')\n",
    "print('x' * 200000)\n",                   # output flood
    "raise SystemExit(3)\n",                   # non-zero exit
    "print('[' * 30000 + ']' * 30000)\n",      # deep JSON nesting
])
def test_unusable_read_output_fails_closed(tmp_path, body):
    cfg = simple_cfg(tmp_path, queue_body=body)
    with pytest.raises(HermesAdapterError):
        HermesAdapter(cfg).queue_depth()


def test_json_path_missing_or_wrong_type_fails_closed(tmp_path):
    cfg = simple_cfg(tmp_path, queue_body="print('{\"data\": {\"ready\": \"4\"}}')\n")
    cfg["adapter"]["queue_depth"]["json_path"] = "data.ready"
    with pytest.raises(HermesAdapterError):
        HermesAdapter(cfg).queue_depth()
    cfg["adapter"]["queue_depth"]["json_path"] = "data.missing"
    with pytest.raises(HermesAdapterError):
        HermesAdapter(cfg).queue_depth()


def test_missing_binary_and_timeout_fail_closed(tmp_path):
    cfg = simple_cfg(tmp_path)
    cfg["adapter"]["queue_depth"]["command"] = ["megacook-no-such-hermes-xyz"]
    with pytest.raises(HermesAdapterError, match="could not be started"):
        HermesAdapter(cfg).queue_depth()

    cfg = simple_cfg(tmp_path, queue_body="import time; time.sleep(30)\n")
    cfg["adapter"]["queue_depth"]["timeout_seconds"] = 0.2
    start = time.monotonic()
    with pytest.raises(HermesAdapterError, match="timed out"):
        HermesAdapter(cfg).queue_depth()
    assert time.monotonic() - start < 10

    cfg = simple_cfg(
        tmp_path,
        queue_body="import os, time; os.close(1); time.sleep(30)\n")
    cfg["adapter"]["queue_depth"]["timeout_seconds"] = 0.2
    start = time.monotonic()
    with pytest.raises(HermesAdapterError, match="timed out"):
        HermesAdapter(cfg).queue_depth()
    assert time.monotonic() - start < 10


def test_set_workers_failure_raises_and_verify_catches_mismatch(tmp_path):
    cfg = simple_cfg(tmp_path, set_body="raise SystemExit(1)\n")
    with pytest.raises(HermesAdapterError, match="exited with status 1"):
        HermesAdapter(cfg).set_workers(3)

    # Setter "succeeds" but Hermes still reports the old cap.
    cfg = simple_cfg(tmp_path, current_body="print(1)\n")
    cfg["adapter"]["verify_set_workers"] = True
    with pytest.raises(HermesAdapterError, match="reports 1"):
        HermesAdapter(cfg).set_workers(4)


# ------------------------------------------------------------- secret hygiene

def test_secrets_and_loader_hooks_are_stripped_from_children(tmp_path,
                                                             monkeypatch):
    dump = tmp_path / "env.json"
    body = (f"import json, os; open({str(dump)!r}, 'w').write("
            "json.dumps(dict(os.environ))); print(3)\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "canary-key")
    monkeypatch.setenv("HERMES_TOKEN", "canary-token")
    monkeypatch.setenv("MEGACOOK_HEARTBEAT_SECRET", "canary-heartbeat")
    monkeypatch.setenv("LD_PRELOAD", "/tmp/canary.so")
    monkeypatch.setenv("PYTHONPATH", "/tmp/canary")
    monkeypatch.setenv("MEGACOOK_CUSTOM_HIDE", "canary-hide")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "canary-account")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "canary-access")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/canary.sock")
    monkeypatch.setenv("MEGACOOK_PLAIN", "visible")
    cfg = simple_cfg(tmp_path, queue_body=body)
    cfg["adapter"]["hide_env"] = ["MEGACOOK_CUSTOM_HIDE"]
    assert HermesAdapter(cfg).queue_depth() == 3
    child = json.loads(dump.read_text())
    for name in ("OPENROUTER_API_KEY", "HERMES_TOKEN",
                 "MEGACOOK_HEARTBEAT_SECRET", "LD_PRELOAD", "PYTHONPATH",
                 "MEGACOOK_CUSTOM_HIDE", "CLOUDFLARE_ACCOUNT_ID",
                 "AWS_ACCESS_KEY_ID", "SSH_AUTH_SOCK"):
        assert name not in child, name
    assert child["MEGACOOK_PLAIN"] == "visible"
    assert "canary" not in json.dumps(child)


def test_pass_env_readds_only_the_named_variable(tmp_path, monkeypatch):
    dump = tmp_path / "env.json"
    body = (f"import json, os; open({str(dump)!r}, 'w').write("
            "json.dumps(dict(os.environ))); print(3)\n")
    monkeypatch.setenv("HERMES_TOKEN", "hermes-own-token")
    monkeypatch.setenv("GROQ_API_KEY", "canary-key")
    cfg = simple_cfg(tmp_path, queue_body=body)
    cfg["adapter"]["pass_env"] = ["HERMES_TOKEN"]
    assert HermesAdapter(cfg).queue_depth() == 3
    child = json.loads(dump.read_text())
    assert child["HERMES_TOKEN"] == "hermes-own-token"
    assert "GROQ_API_KEY" not in child
