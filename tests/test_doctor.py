"""`megacook doctor`: env, keys (present/absent only), providers, GPU - all read-only."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace
from pathlib import Path

import pytest

import megacook.cli as cli_mod
from megacook import doctor
from megacook.config import DEFAULT_TEMPLATE, config_path, load, validate
from megacook import privacy

SECRET = "sk-or-canary-VALUE-9f3a2b7c1111"


def _lock(path: Path) -> Path:
    os.chmod(path, 0o444)
    os.chmod(path.parent, 0o555)
    return path


def _write_config(tmp_path: Path, text: str) -> Path:
    d = tmp_path / "cfgdir"
    d.mkdir(mode=0o755)
    p = d / "config.toml"
    p.write_text(text, encoding="utf-8")
    return _lock(p)


def _template_text() -> str:
    return DEFAULT_TEMPLATE.read_text(encoding="utf-8")


def _fake_gpu():
    return {"available": True, "tool": "nvidia-smi",
            "devices": [{"name": "Fake RTX", "memory": "8192", "driver": "999.1"}]}


_KEY_VARS = ("OPENROUTER_API_KEY", "GROQ_API_KEY", "NVIDIA_API_KEY",
             "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "GEMINI_API_KEY",
             "COHERE_API_KEY", "ZAI_API_KEY", "OPENCODE_GO_API_KEY", "NOUS_API_KEY",
             "MEGACOOK_HEARTBEAT_SECRET", "MEGACOOK_OWNER_EMAIL", "MEGACOOK_CONFIG",
             "MEGACOOK_ENV_FILE")


def _clear_key_vars(monkeypatch):
    for var in _KEY_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def no_keys(monkeypatch):
    _clear_key_vars(monkeypatch)


def _rows(report, name):
    return [c for c in report["checks"] if c["name"] == name]


def test_report_structure_keys_present_absent_and_no_values(tmp_path):
    env_file = tmp_path / "env-missing"
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE),
        env={"GROQ_API_KEY": SECRET},
        env_file=str(env_file),
        gpu_probe=_fake_gpu,
    )
    assert report["object"] == "megacook.doctor"
    assert report["ok"] is True
    assert report["config"]["source"] == "file"

    groq = next(k for k in report["keys"] if k["provider"] == "groq")
    assert groq["vars"] == [{"name": "GROQ_API_KEY", "state": "present", "source": "environment"}]
    assert groq["status"] == "ok"
    openrouter = next(k for k in report["keys"] if k["provider"] == "openrouter")
    assert openrouter["vars"] == [{"name": "OPENROUTER_API_KEY", "state": "absent", "source": "absent"}]
    assert openrouter["status"] == "warn"
    nvidia = next(k for k in report["keys"] if k["provider"] == "nvidia")
    assert nvidia["status"] == "info"  # disabled provider, key absent

    prow = {r["name"]: r for r in report["providers"]}
    assert prow["groq"]["routable"] is True and prow["groq"]["key_present"] is True
    assert prow["openrouter"]["routable"] is False and prow["openrouter"]["key_present"] is False
    assert prow["nvidia"]["enabled"] is False and prow["nvidia"]["status"] == "info"
    assert _rows(report, "providers.paid_deny")[0]["status"] == "ok"

    blob = json.dumps(report)
    assert SECRET not in blob
    assert "sk-or-canary" not in blob
    # Every key entry carries only name/state/source/note - never a value field.
    for k in report["keys"]:
        for st in k["vars"]:
            assert set(st) <= {"name", "state", "source", "note"}


def test_xdg_config_is_reported_and_its_custom_kill_switch_is_honored(
        tmp_path, monkeypatch):
    config_dir = tmp_path / "xdg" / "megacook"
    config_dir.mkdir(parents=True)
    switch_dir = tmp_path / "switches"
    switch_dir.mkdir()
    switch_path = switch_dir / "kill-switch"
    config_file = config_dir / "config.toml"
    config_file.write_text(
        _template_text().replace(
            'kill_switch_path = "/etc/megacook/kill-switch"',
            f'kill_switch_path = "{switch_path}"',
        ),
        encoding="utf-8",
    )
    config_file.chmod(0o444)
    config_dir.chmod(0o555)
    switch_dir.chmod(0o555)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("MEGACOOK_CONFIG", raising=False)
    monkeypatch.setenv("MEGACOOK_DEV_CONFIG", "1")
    monkeypatch.setattr(privacy, "SYSTEM_KILL_SWITCH", str(tmp_path / "system-switch"))

    try:
        assert config_path() == config_file
        cfg = load()
        assert privacy.kill_switch_on(cfg) is False
        report = doctor.run_doctor(
            env=dict(os.environ), env_file=str(tmp_path / "missing-env"),
            gpu_probe=_fake_gpu,
        )
        assert report["config"]["path"] == str(config_file)
        assert str(config_file) in doctor.render(report)

        switch_dir.chmod(0o755)
        switch_path.write_text("1\n", encoding="utf-8")
        switch_path.chmod(0o444)
        switch_dir.chmod(0o555)
        assert privacy.kill_switch_on(cfg) is True
    finally:
        switch_dir.chmod(0o755)
        config_dir.chmod(0o755)


def test_zero_routable_providers_fails(tmp_path):
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={}, env_file=str(tmp_path / "missing"),
        gpu_probe=_fake_gpu)
    assert report["ok"] is False
    row = _rows(report, "providers.routable")[0]
    assert row["status"] == "fail"
    assert "0 enabled providers are routable" in row["detail"]
    assert _rows(report, "env.config")[0]["status"] == "ok"


def test_env_file_fills_missing_but_explicit_env_wins(tmp_path):
    env_file = tmp_path / "env"
    env_file.write_text(
        "GROQ_API_KEY=from-file-secret\n"
        "CLOUDFLARE_API_TOKEN=cf-token-secret\n"
        "CLOUDFLARE_ACCOUNT_ID=acct-123\n", encoding="utf-8")
    os.chmod(env_file, 0o600)
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE),
        env={"GROQ_API_KEY": "from-env-secret"},
        env_file=str(env_file), gpu_probe=_fake_gpu)
    keys = {k["provider"]: k for k in report["keys"]}
    assert keys["groq"]["vars"][0]["source"] == "environment"
    cf = {v["name"]: v for v in keys["cloudflare"]["vars"]}
    assert cf["CLOUDFLARE_API_TOKEN"] == {"name": "CLOUDFLARE_API_TOKEN",
                                          "state": "present", "source": "env-file"}
    assert cf["CLOUDFLARE_ACCOUNT_ID"]["state"] == "present"
    assert keys["cloudflare"]["status"] == "ok"
    blob = json.dumps(report)
    for value in ("from-file-secret", "from-env-secret", "cf-token-secret", "acct-123"):
        assert value not in blob
    assert _rows(report, "env.key_file")[0]["status"] == "ok"
    assert "mode 0600" in _rows(report, "env.key_file")[0]["detail"]


def test_key_file_world_readable_warns(tmp_path):
    env_file = tmp_path / "env"
    env_file.write_text("GROQ_API_KEY=file-secret\n", encoding="utf-8")
    os.chmod(env_file, 0o644)
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={"GROQ_API_KEY": "x"}, env_file=str(env_file),
        gpu_probe=_fake_gpu)
    row = _rows(report, "env.key_file")[0]
    assert row["status"] == "warn"
    assert "chmod 600" in row["detail"]
    assert "file-secret" not in json.dumps(report)


def test_missing_key_file_is_info_not_failure(tmp_path):
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={"GROQ_API_KEY": "x"},
        env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu)
    row = _rows(report, "env.key_file")[0]
    assert row["status"] == "info"
    assert "not found" in row["detail"]
    assert report["ok"] is True


def test_doctor_reports_user_unit_installation_and_activity(tmp_path, monkeypatch):
    unit_dir = tmp_path / ".config/systemd/user"
    unit_dir.mkdir(parents=True)
    for unit in doctor.USER_SERVICE_UNITS:
        (unit_dir / unit).write_text("[Service]\n", encoding="utf-8")

    def systemctl(args, **kwargs):
        state = "enabled" if args[2] == "is-enabled" else "active"
        return SimpleNamespace(returncode=0, stdout=state, stderr="")

    unit_status = doctor._user_unit_status
    monkeypatch.setattr(
        doctor, "_user_unit_status",
        lambda env: unit_status(env, which=lambda name: "/usr/bin/systemctl", run=systemctl),
    )
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={"HOME": str(tmp_path)},
        env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu,
    )

    assert report["services"] == [
        {"unit": unit, "installed": True, "enabled": True, "active": True, "error": None}
        for unit in doctor.USER_SERVICE_UNITS
    ]
    for unit in doctor.USER_SERVICE_UNITS:
        assert _rows(report, f"service.{unit}")[0]["status"] == "ok"
        assert f"service.{unit}" in doctor.render(report)


def test_user_unit_status_honours_absolute_xdg_config_home(tmp_path):
    xdg = tmp_path / "xdg"
    unit_dir = xdg / "systemd/user"
    unit_dir.mkdir(parents=True)
    for unit in doctor.USER_SERVICE_UNITS:
        (unit_dir / unit).write_text("[Service]\n", encoding="utf-8")

    calls = []

    def systemctl(args, **kwargs):
        calls.append((args, kwargs))
        state = "enabled" if args[2] == "is-enabled" else "active"
        return SimpleNamespace(returncode=0, stdout=state, stderr="")

    # HOME has no units: only the absolute XDG_CONFIG_HOME can find them, and
    # systemctl must be told about the same HOME/XDG context doctor inspected
    # -- via an allowlisted child env, never the whole inspected environ.
    rows = doctor._user_unit_status(
        {"HOME": str(tmp_path / "elsewhere"),
         "XDG_CONFIG_HOME": str(xdg),
         "XDG_RUNTIME_DIR": "/run/user/1000",
         "UNRELATED_VAR": "not-forwarded"},
        which=lambda name: "/usr/bin/systemctl", run=systemctl,
    )
    assert rows == [
        {"unit": unit, "installed": True, "enabled": True, "active": True,
         "error": None}
        for unit in doctor.USER_SERVICE_UNITS
    ]
    assert calls
    for _args, kwargs in calls:
        assert kwargs["env"]["HOME"] == str(tmp_path / "elsewhere")
        assert kwargs["env"]["XDG_CONFIG_HOME"] == str(xdg)
        assert kwargs["env"]["XDG_RUNTIME_DIR"] == "/run/user/1000"
        assert "UNRELATED_VAR" not in kwargs["env"]


def test_user_unit_status_ignores_relative_xdg_config_home(tmp_path):
    unit_dir = tmp_path / ".config/systemd/user"
    unit_dir.mkdir(parents=True)
    for unit in doctor.USER_SERVICE_UNITS:
        (unit_dir / unit).write_text("[Service]\n", encoding="utf-8")

    calls = []

    def systemctl(args, **kwargs):
        calls.append((args, kwargs))
        state = "enabled" if args[2] == "is-enabled" else "active"
        return SimpleNamespace(returncode=0, stdout=state, stderr="")

    # A relative XDG_CONFIG_HOME is invalid per the XDG spec (systemd ignores
    # it): fall back to $HOME/.config and do not forward the relative value.
    rows = doctor._user_unit_status(
        {"HOME": str(tmp_path), "XDG_CONFIG_HOME": "relative/cfg"},
        which=lambda name: "/usr/bin/systemctl", run=systemctl,
    )
    assert [row["installed"] for row in rows] == [True, True]
    assert calls
    for _args, kwargs in calls:
        assert "XDG_CONFIG_HOME" not in kwargs["env"]
        assert kwargs["env"]["HOME"] == str(tmp_path)


def test_user_unit_status_permission_error_is_unknown_not_absent(tmp_path, monkeypatch):
    real_stat = Path.stat

    def denied(self, *args, **kwargs):
        if self.name in doctor.USER_SERVICE_UNITS:
            raise PermissionError(13, "Permission denied")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    rows = doctor._user_unit_status(
        {"HOME": str(tmp_path)},
        which=lambda name: "/usr/bin/systemctl",
        run=lambda *a, **k: pytest.fail(
            "systemctl must not run when installation is unknown"),
    )
    assert rows == [
        {"unit": unit, "installed": None, "enabled": None, "active": None,
         "error": "installed: PermissionError"}
        for unit in doctor.USER_SERVICE_UNITS
    ]


def test_user_unit_status_hostile_env_never_crashes_or_inspects_real_home(tmp_path):
    # Unusable explicit HOME values are unknown -- never a crash, and never
    # a silent fallback to inspecting the real user's units.
    for env in ({"HOME": "/tmp/bad\x00home"}, {"HOME": 123},
                {"HOME": b"/tmp"}, {"HOME": "~nosuchuser99/x"}):
        rows = doctor._user_unit_status(
            env, which=lambda name: "/usr/bin/systemctl",
            run=lambda *a, **k: pytest.fail("systemctl must not run"))
        assert rows == [
            {"unit": unit, "installed": None, "enabled": None, "active": None,
             "error": "home directory unavailable"}
            for unit in doctor.USER_SERVICE_UNITS
        ], env
    # Invalid XDG / allowlisted values are dropped, not coerced or forwarded.
    unit_dir = tmp_path / ".config/systemd/user"
    unit_dir.mkdir(parents=True)
    for unit in doctor.USER_SERVICE_UNITS:
        (unit_dir / unit).write_text("[Service]\n", encoding="utf-8")
    calls = []

    def systemctl(args, **kwargs):
        calls.append(kwargs["env"])
        state = "enabled" if args[2] == "is-enabled" else "active"
        return SimpleNamespace(returncode=0, stdout=state, stderr="")

    rows = doctor._user_unit_status(
        {"HOME": str(tmp_path), "XDG_CONFIG_HOME": "/tmp/bad\x00xdg",
         "PATH": "/usr/bin\x00evil", "XDG_RUNTIME_DIR": 123,
         "DBUS_SESSION_BUS_ADDRESS": b"unix:path=/x"},
        which=lambda name: "/usr/bin/systemctl", run=systemctl)
    assert [row["installed"] for row in rows] == [True, True]
    assert calls
    for child_env in calls:
        assert child_env["HOME"] == str(tmp_path)
        assert "XDG_CONFIG_HOME" not in child_env
        assert "PATH" not in child_env
        assert "XDG_RUNTIME_DIR" not in child_env
        assert "DBUS_SESSION_BUS_ADDRESS" not in child_env


def test_doctor_warns_when_user_unit_installation_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(
        doctor, "_user_unit_status",
        lambda env: [
            {"unit": unit, "installed": None, "enabled": None, "active": None,
             "error": "installed: PermissionError"}
            for unit in doctor.USER_SERVICE_UNITS
        ],
    )
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={"HOME": str(tmp_path)},
        env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu,
    )
    for unit in doctor.USER_SERVICE_UNITS:
        row = _rows(report, f"service.{unit}")[0]
        assert row["status"] == "warn"
        assert "installed=unknown" in row["detail"]


def test_invalid_config_fails_but_still_reports_parsed_providers(tmp_path):
    text = _template_text() + (
        "\n[providers.nous]\nenabled = true\n"
        "base_url = \"https://api.nousresearch.com/v1\"\napi_key_env = \"NOUS_API_KEY\"\n"
    )
    path = _write_config(tmp_path, text)
    report = doctor.run_doctor(config_file=str(path), env={"GROQ_API_KEY": "x"},
                               env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu)
    assert report["ok"] is False
    cfg_row = _rows(report, "env.config")[0]
    assert cfg_row["status"] == "fail"
    assert "paid provider refused" in cfg_row["detail"]
    assert report["config"]["source"] == "raw file"
    nous = next(r for r in report["providers"] if r["name"] == "nous")
    assert nous["enabled"] is True and nous["paid_blocked"] is True
    assert nous["status"] == "fail"
    assert _rows(report, "providers.paid_deny")[0]["status"] == "fail"


def test_missing_config_fails_and_falls_back_to_defaults(tmp_path):
    report = doctor.run_doctor(config_file=str(tmp_path / "nope.toml"),
                               env={"GROQ_API_KEY": "x"},
                               env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu)
    assert report["ok"] is False
    row = _rows(report, "env.config")[0]
    assert row["status"] == "fail"
    assert "built-in defaults" in row["detail"]
    assert report["config"]["source"] == "built-in defaults"
    assert any(r["name"] == "openrouter" for r in report["providers"])


def test_writable_config_fails(tmp_path):
    d = tmp_path / "wd"
    d.mkdir()
    p = d / "config.toml"
    p.write_text(_template_text(), encoding="utf-8")
    os.chmod(p, 0o644)
    report = doctor.run_doctor(config_file=str(p), env={"GROQ_API_KEY": "x"},
                               env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu)
    row = _rows(report, "env.config")[0]
    assert row["status"] == "fail"
    assert "must not be writable" in row["detail"]


def _template_cfg():
    import tomllib
    with DEFAULT_TEMPLATE.open("rb") as fh:
        return validate(tomllib.load(fh))


def test_provider_with_key_but_no_enabled_free_model_warns():
    cfg = _template_cfg()
    for m in cfg["providers"]["groq"]["models"]:
        m["enabled"] = False
    provider_rows, key_rows = doctor._inspect_providers(
        cfg, {"GROQ_API_KEY": "present-secret"}, {})
    groq = next(r for r in provider_rows if r["name"] == "groq")
    assert groq["key_present"] is True
    assert groq["models_usable"] == 0
    assert groq["status"] == "warn" and groq["routable"] is False
    assert "no enabled free model" in groq["detail"]


def test_cloudflare_requires_both_token_and_account_id():
    cfg = _template_cfg()
    rows, keys = doctor._inspect_providers(
        cfg, {"CLOUDFLARE_API_TOKEN": "tok-secret", "CLOUDFLARE_ACCOUNT_ID": "bad account!"}, {})
    cf = next(r for r in rows if r["name"] == "cloudflare")
    assert cf["key_present"] is False and cf["routable"] is False
    states = {v["name"]: v for v in next(k for k in keys if k["provider"] == "cloudflare")["vars"]}
    assert states["CLOUDFLARE_ACCOUNT_ID"]["state"] == "invalid"


def test_unknown_provider_enabled_is_flagged_not_allowed():
    raw = {"providers": {"bogus": {"enabled": True, "base_url": "https://example.invalid/v1",
                                   "api_key_env": "BOGUS_KEY",
                                   "models": [{"id": "bogus/model", "free": True}]}}}
    rows, keys = doctor._inspect_providers(raw, {"BOGUS_KEY": "secret-value"}, {})
    bogus = rows[0]
    assert bogus["allowed"] is False and bogus["enabled"] is True
    assert bogus["status"] == "fail" and bogus["routable"] is False
    assert "free allowlist" in bogus["detail"]


def test_extra_provider_is_allowed_when_declared():
    raw = {"extra_providers": {"custom": "https://free.example.invalid/v1"},
           "providers": {"custom": {"enabled": True, "base_url": "https://free.example.invalid/v1",
                                    "api_key_env": "CUSTOM_KEY",
                                    "models": [{"id": "custom/free-model", "free": True}]}}}
    rows, keys = doctor._inspect_providers(raw, {"CUSTOM_KEY": "secret-value"}, {})
    custom = rows[0]
    assert custom["allowed"] is True and custom["key_present"] is True
    assert custom["routable"] is True and custom["status"] == "ok"


def test_probe_gpu_parses_nvidia_smi():
    class R:
        returncode = 0
        stdout = "NVIDIA GeForce RTX 3060, 12288, 595.11\nNVIDIA GeForce RTX 4090, 24564, 595.11\n"

    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return R()

    gpu = doctor.probe_gpu(which=lambda name: "/usr/bin/nvidia-smi",
                           run=fake_run, exists=lambda p: False)
    assert gpu["available"] is True and gpu["tool"] == "nvidia-smi"
    assert [d["name"] for d in gpu["devices"]] == ["NVIDIA GeForce RTX 3060", "NVIDIA GeForce RTX 4090"]
    assert gpu["devices"][0]["memory"] == "12288"
    assert gpu["devices"][1]["driver"] == "595.11"
    assert calls and calls[0][0] == "/usr/bin/nvidia-smi"
    assert any("noheader" in a and "nounits" in a for a in calls[0])


def test_probe_gpu_absent_and_failures():
    absent = doctor.probe_gpu(which=lambda name: None, run=None, exists=lambda p: False)
    assert absent["available"] is False and absent["tool"] is None
    assert "no NVIDIA driver" in absent["reason"]

    class Fail:
        returncode = 9
        stdout = ""

    failed = doctor.probe_gpu(which=lambda name: "/usr/bin/nvidia-smi",
                              run=lambda cmd, **kw: Fail(), exists=lambda p: False)
    assert failed["available"] is False and failed["error"] == "exit 9"

    def boom(cmd, **kw):
        raise OSError("denied")

    err = doctor.probe_gpu(which=lambda name: "/usr/bin/nvidia-smi", run=boom, exists=lambda p: False)
    assert err["available"] is False and err["error"] == "OSError"

    proc = doctor.probe_gpu(which=lambda name: None, run=None,
                            exists=lambda p: p == doctor._NVIDIA_PROC,
                            read_text=lambda p, **kw: "NVRM version: NVIDIA UNIX x86_64 Kernel Module 595.11\n")
    assert proc["available"] is True and proc["tool"] == "proc"
    assert "595.11" in proc["driver"]


def test_gpu_row_statuses(tmp_path):
    ok = doctor.run_doctor(config_file=str(DEFAULT_TEMPLATE), env={"GROQ_API_KEY": "x"},
                           env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu)
    row = _rows(ok, "gpu.nvidia")[0]
    assert row["status"] == "ok" and "Fake RTX" in row["detail"] and "8192 MiB" in row["detail"]

    none = doctor.run_doctor(config_file=str(DEFAULT_TEMPLATE), env={"GROQ_API_KEY": "x"},
                             env_file=str(tmp_path / "missing"),
                             gpu_probe=lambda: {"available": False, "tool": None,
                                                "reason": "nvidia-smi not found; no NVIDIA driver"})
    row = _rows(none, "gpu.nvidia")[0]
    assert row["status"] == "info"
    assert none["ok"] is True  # a GPU is optional for cloud-only routing

    bad = doctor.run_doctor(config_file=str(DEFAULT_TEMPLATE), env={"GROQ_API_KEY": "x"},
                            env_file=str(tmp_path / "missing"),
                            gpu_probe=lambda: {"available": False, "tool": "nvidia-smi",
                                               "error": "exit 9"})
    row = _rows(bad, "gpu.nvidia")[0]
    assert row["status"] == "warn" and "exit 9" in row["detail"]


def test_render_contains_sections_and_no_secret(tmp_path):
    report = doctor.run_doctor(config_file=str(DEFAULT_TEMPLATE),
                               env={"GROQ_API_KEY": SECRET},
                               env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu)
    text = doctor.render(report)
    assert "megacook doctor" in text
    assert "Keys (present/absent only; values are never printed)" in text
    assert "GROQ_API_KEY" in text and "present" in text
    assert "Providers" in text and "GPU" in text
    assert SECRET not in text
    assert "OK:" in text


def test_cli_text_and_json_redact_secret_values(tmp_path, monkeypatch, capsys):
    env_file = tmp_path / "env"
    env_file.write_text(f"GROQ_API_KEY={SECRET}\n", encoding="utf-8")
    os.chmod(env_file, 0o600)
    monkeypatch.setenv("MEGACOOK_ENV_FILE", str(env_file))
    for var in ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "CLOUDFLARE_API_TOKEN",
                "CLOUDFLARE_ACCOUNT_ID", "NVIDIA_API_KEY", "COHERE_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    rc = cli_mod.main(["doctor", "--config", str(DEFAULT_TEMPLATE), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert data["object"] == "megacook.doctor" and data["ok"] is True
    assert SECRET not in out

    rc = cli_mod.main(["doctor", "--config", str(DEFAULT_TEMPLATE)])
    text = capsys.readouterr().out
    assert rc == 0
    assert "GROQ_API_KEY" in text and "present" in text
    assert SECRET not in text


def test_cli_returns_1_on_failure(tmp_path, monkeypatch, capsys, no_keys):
    monkeypatch.setenv("MEGACOOK_ENV_FILE", str(tmp_path / "missing"))
    rc = cli_mod.main(["doctor", "--config", str(DEFAULT_TEMPLATE)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAILED:" in out


def test_cli_failure_is_independent_of_ambient_provider_keys(
        tmp_path, monkeypatch, capsys, no_keys):
    """Host-exported keys make the default template routable (rc 0); the same
    clearing the hermetic test does via no_keys restores rc 1."""
    monkeypatch.setenv("MEGACOOK_ENV_FILE", str(tmp_path / "missing"))
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-ambient-token-value")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-ambient-123")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-ambient-key-value")

    # With the ambient keys in place cloudflare is routable, hence rc 0: this is
    # exactly the host-env effect the hermetic test must not depend on.
    assert cli_mod.main(["doctor", "--config", str(DEFAULT_TEMPLATE)]) == 0
    assert "OK:" in capsys.readouterr().out

    # Clearing them (what no_keys does for test_cli_returns_1_on_failure) restores
    # the zero-routable failure regardless of what the host exports.
    _clear_key_vars(monkeypatch)
    monkeypatch.setenv("MEGACOOK_ENV_FILE", str(tmp_path / "missing"))
    rc = cli_mod.main(["doctor", "--config", str(DEFAULT_TEMPLATE)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAILED:" in out
    assert "0 enabled providers are routable" in out


def test_run_cli_redacts_known_secret_values_even_if_report_leaks(monkeypatch, capsys):
    monkeypatch.setenv("MEGACOOK_HEARTBEAT_SECRET", SECRET)
    fake = {"object": "megacook.doctor", "ok": True,
            "counts": {"ok": 1, "info": 0, "warn": 0, "fail": 0},
            "checks": [{"name": "leak", "status": "ok", "detail": f"oops {SECRET}"}],
            "keys": [], "providers": [], "gpu": {"available": False, "tool": None},
            "config": {"path": "x", "source": "x", "error": None}}
    monkeypatch.setattr(doctor, "run_doctor", lambda config_file=None: fake)
    assert doctor.run_cli(as_json=False) == 0
    out = capsys.readouterr().out
    assert "oops [redacted]" in out and SECRET not in out


@pytest.mark.parametrize("canary", [
    'sk-"quoted"-true-value',
    "true",
    'secret\\with-"both"-true',
])
def test_run_cli_json_redacts_structure_before_dumps(canary, monkeypatch, capsys, no_keys):
    """JSON mode redacts the report dict before json.dumps, so canaries with
    quotes/backslashes/JSON literals stay masked and the output still re-parses."""
    monkeypatch.setenv("MEGACOOK_HEARTBEAT_SECRET", canary)
    fake = {"object": "megacook.doctor", "ok": True,
            "counts": {"ok": 1, "info": 0, "warn": 0, "fail": 0},
            "checks": [{"name": "leak", "status": "ok",
                        "detail": f"oops {canary} end"}],
            "keys": [], "providers": [], "gpu": {"available": False, "tool": None},
            "config": {"path": "x", "source": "x", "error": None}}
    monkeypatch.setattr(doctor, "run_doctor", lambda config_file=None: fake)
    assert doctor.run_cli(as_json=True) == 0
    out = capsys.readouterr().out
    data = json.loads(out)  # must be valid JSON despite the canary's quotes/"true"
    assert data["ok"] is True and data["gpu"]["available"] is False
    assert data["object"] == "megacook.doctor"
    detail = data["checks"][0]["detail"]
    assert detail == "oops [redacted] end"
    if canary != "true":
        assert canary not in out
        assert canary.replace('"', '\\"') not in out

    # Text mode keeps its existing behaviour for the same canary.
    assert doctor.run_cli(as_json=False) == 0

    out = capsys.readouterr().out
    assert "oops [redacted] end" in out
    if canary != "true":
        assert canary not in out


def test_zero_cost_ready_when_free_key_present(tmp_path):
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE),
        env={"GROQ_API_KEY": "gsk-test-value-1234"},
        env_file=str(tmp_path / "missing"),
        gpu_probe=lambda: {"available": False, "tool": None, "reason": "nvidia-smi not found; no NVIDIA driver"})
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: READY"
    assert z["status"] == "ok"
    assert z["ok"] is True
    assert "groq" in z["free_providers_routable"]
    assert z["paid_providers_enabled"] == []
    assert z["requires_paid"] is False
    assert z["default_template_zero_cost"]["ok"] is True
    row = _rows(report, "zero_cost.mode")[0]
    assert row["status"] == "ok"
    assert "£0 mode: READY" in row["detail"]


def test_zero_cost_warn_when_no_free_key(tmp_path):
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={}, env_file=str(tmp_path / "missing"),
        gpu_probe=lambda: {"available": False, "tool": None, "reason": "nvidia-smi not found; no NVIDIA driver"})
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: WARN"
    assert z["status"] == "warn"
    assert z["ok"] is True  # verdict itself is not a FAIL
    assert z["requires_paid"] is False
    assert "no free key yet" in z["reason"]
    assert "megacook starts, but requests are refused" in z["reason"]
    row = _rows(report, "zero_cost.mode")[0]
    assert row["status"] == "warn"
    # the shipped default template is still £0-valid even with no keys configured
    assert z["default_template_zero_cost"]["ok"] is True
    dt = _rows(report, "zero_cost.default_template")[0]
    assert dt["status"] == "ok"
    assert "zero provider keys" in dt["detail"]


def test_zero_cost_fail_when_paid_provider_enabled(tmp_path):
    text = _template_text() + (
        "\n[providers.nous]\nenabled = true\n"
        "base_url = \"https://api.nousresearch.com/v1\"\napi_key_env = \"NOUS_API_KEY\"\n"
    )
    path = _write_config(tmp_path, text)
    report = doctor.run_doctor(config_file=str(path), env={"GROQ_API_KEY": "x"},
                               env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu)
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: NOT READY"
    assert z["status"] == "fail"
    assert z["ok"] is False
    assert z["requires_paid"] is True
    assert "nous" in z["paid_providers_enabled"]
    row = _rows(report, "zero_cost.mode")[0]
    assert row["status"] == "fail"
    assert "paid provider enabled" in row["detail"]


def test_zero_cost_warn_with_local_gpu_only(tmp_path):
    # A local GPU can size a tier, but no local model lane is wired into the router
    # and there is no free key -> WARN, never READY (requests would 403 task_class_refused).
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={}, env_file=str(tmp_path / "missing"),
        gpu_probe=_fake_gpu)
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: WARN"
    assert z["status"] == "warn"
    assert z["ready"] is False
    assert z["local_model_available"] is True
    assert z["requires_paid"] is False
    assert "enable [local_models] to wire it into the router" in z["reason"]
    assert "requests are refused" in z["reason"]


def test_zero_cost_warn_on_gpu_below_local_tier(tmp_path):
    # A GPU that fits no local tier is NOT a £0 lane: 2048 MiB -> WARN, never READY.
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={}, env_file=str(tmp_path / "missing"),
        gpu_probe=lambda: {"available": True, "tool": "nvidia-smi",
                           "devices": [{"name": "Small GPU", "memory": "2048", "driver": "999.1"}]})
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: WARN"
    assert z["status"] == "warn"
    assert z["ready"] is False
    assert z["local_model_available"] is False
    assert z["requires_paid"] is False
    assert "no local model tier" in z["reason"]
    row = _rows(report, "zero_cost.mode")[0]
    assert row["status"] == "warn"
    gpu = next(a for a in report["additions"] if a["name"] == "gpu")
    assert gpu["status"] == "warn"
    assert "no local model tier" in gpu["unlocks"]
    assert "unlocks local model sized to VRAM" not in gpu["unlocks"]


def test_zero_cost_warn_on_driver_only_gpu_unknown_vram(tmp_path):
    # Driver present but no devices / VRAM unknown -> no local tier -> WARN, never READY.
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={}, env_file=str(tmp_path / "missing"),
        gpu_probe=lambda: {"available": True, "tool": None, "devices": []})
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: WARN"
    assert z["ready"] is False
    assert z["local_model_available"] is False
    assert "no local model tier" in z["reason"]
    gpu = next(a for a in report["additions"] if a["name"] == "gpu")
    assert "unlocks local model sized to VRAM" not in gpu["unlocks"]
    assert "no local model tier" in gpu["unlocks"]


def test_zero_cost_small_gpu_with_free_key_still_ready_via_key(tmp_path):
    # A sub-tier GPU does not block READY when a free key lane exists.
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={"GROQ_API_KEY": "gsk-test-value-1234"},
        env_file=str(tmp_path / "missing"),
        gpu_probe=lambda: {"available": True, "tool": "nvidia-smi",
                           "devices": [{"name": "Small GPU", "memory": "2048", "driver": "999.1"}]})
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: READY"
    assert z["local_model_available"] is False
    assert "groq" in z["reason"]
    assert "local GPU also available" not in z["reason"]


def test_zero_cost_non_allowlisted_provider_reason_not_mislabeled_paid(tmp_path):
    text = _template_text() + "\n[providers.mystery]\nenabled = true\n"
    path = _write_config(tmp_path, text)
    report = doctor.run_doctor(config_file=str(path), env={},
                               env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu)
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: NOT READY"
    assert z["paid_providers_enabled"] == []
    assert "non-allowlisted provider enabled (refused): mystery" in z["reason"]
    assert "paid provider enabled" not in z["reason"]


def test_additions_block_content(tmp_path):
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE),
        env={"GROQ_API_KEY": "gsk-test-value-1234"},
        env_file=str(tmp_path / "missing"),
        gpu_probe=lambda: {"available": False, "tool": None, "reason": "nvidia-smi not found; no NVIDIA driver"})
    adds = report["additions"]
    names = [a["name"] for a in adds]
    assert names == ["gpu", "free_keys", "paid_key", "another_machine", "cpu_ram"]
    gpu = adds[0]
    assert "none" in gpu["connected_now"]
    assert "walk-up" in gpu["unlocks"]
    assert "local models sized to VRAM" in gpu["unlocks"]
    keys = adds[1]
    assert "missing keys for" in keys["connected_now"]
    assert "openrouter" in keys["connected_now"]  # no key provided
    # groq has a key so it must not be listed as missing
    missing_part = keys["connected_now"].split("; ready now")[0]
    assert "groq" not in missing_part
    assert "groq" in keys["connected_now"]  # reported as ready now
    assert "extra free lanes" in keys["unlocks"]
    paid = adds[2]
    assert "refused by policy" in paid["connected_now"]
    assert "hard-denied" in paid["unlocks"]
    assert "booster" not in paid["unlocks"]
    assert "trial credit" not in keys["unlocks"]
    node = adds[3]
    assert "node join --work" in node["connected_now"]
    assert "dispatched" in node["unlocks"]
    cpu = adds[4]
    assert "logical CPU" in cpu["connected_now"]
    assert "worker plan" in cpu["connected_now"]
    assert "max_workers=" in cpu["connected_now"]
    assert "more RAM/CPU" in cpu["unlocks"]


def test_additions_gpu_present_reports_size_class(tmp_path):
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={"GROQ_API_KEY": "x"},
        env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu)
    gpu = next(a for a in report["additions"] if a["name"] == "gpu")
    assert "connected: 1 GPU(s): Fake RTX (8192 MiB)" == gpu["connected_now"]
    assert "8B" in gpu["unlocks"]
    assert "8192 MiB VRAM" in gpu["unlocks"]


def test_render_shows_zero_cost_and_additions(tmp_path):
    report = doctor.run_doctor(config_file=str(DEFAULT_TEMPLATE),
                               env={"GROQ_API_KEY": "gsk-test-value-1234"},
                               env_file=str(tmp_path / "missing"),
                               gpu_probe=lambda: {"available": False, "tool": None, "reason": "nvidia-smi not found; no NVIDIA driver"})
    text = doctor.render(report)
    assert "Zero-cost mode" in text
    assert "£0 mode: READY" in text
    assert "default template £0-valid: ok" in text
    assert "ADDITIONS (connected now -> what it unlocks)" in text
    assert "walk-up" in text
    assert "node join --work" in text
    assert "paid providers are hard-denied" in text
    assert "optional booster lane" not in text
    assert "worker plan" in text


def test_zero_cost_and_additions_never_leak_secrets(tmp_path, monkeypatch, capsys):
    secret = "sk-or-canary-LEAK-9999"
    env_file = tmp_path / "env"
    env_file.write_text(f"GROQ_API_KEY={secret}\n", encoding="utf-8")
    os.chmod(env_file, 0o600)
    monkeypatch.setenv("MEGACOOK_ENV_FILE", str(env_file))
    for var in ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "CLOUDFLARE_API_TOKEN",
                "CLOUDFLARE_ACCOUNT_ID", "NVIDIA_API_KEY", "COHERE_API_KEY", "ZAI_API_KEY",
                "OPENCODE_GO_API_KEY", "NOUS_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    rc = cli_mod.main(["doctor", "--config", str(DEFAULT_TEMPLATE), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert data["zero_cost"]["verdict"] == "£0 mode: READY"
    assert isinstance(data["additions"], list) and data["additions"]
    assert secret not in out

    rc = cli_mod.main(["doctor", "--config", str(DEFAULT_TEMPLATE)])
    text = capsys.readouterr().out
    assert rc == 0
    assert "£0 mode: READY" in text
    assert "ADDITIONS" in text
    assert secret not in text


def test_run_cli_reports_internal_error_instead_of_traceback(monkeypatch, capsys):
    def boom(config_file=None):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(doctor, "run_doctor", boom)
    assert doctor.run_cli() == 1
    err = capsys.readouterr().err
    assert "internal error (RuntimeError: kaboom)" in err


def test_run_cli_redacts_secret_in_internal_error_stderr(monkeypatch, capsys, no_keys):
    """The catch-all stderr line must be redacted too, not just stdout."""
    canary = 'sk-"quoted"-true-stderr-secret'
    monkeypatch.setenv("MEGACOOK_HEARTBEAT_SECRET", canary)

    def boom(config_file=None):
        raise RuntimeError(f"kaboom while reading {canary}")

    monkeypatch.setattr(doctor, "run_doctor", boom)
    assert doctor.run_cli() == 1
    err = capsys.readouterr().err
    assert "internal error (RuntimeError: kaboom while reading [redacted])" in err
    assert canary not in err
    assert canary.replace('"', '\\"') not in err


def test_doctor_help_is_listed():
    with pytest.raises(SystemExit) as e:
        cli_mod.main(["doctor", "--help"])
    assert e.value.code == 0


def test_doctor_reads_real_config_file_via_validate(tmp_path):
    # A literal config file written from the template loads and is reported as valid.
    path = _write_config(tmp_path, _template_text())
    cfg = load(str(path))
    assert cfg["server"]["port"] == 8787
    report = doctor.run_doctor(config_file=str(path), env={"GROQ_API_KEY": "k-secret"},
                               env_file=str(tmp_path / "missing"), gpu_probe=_fake_gpu)
    assert _rows(report, "env.config")[0]["status"] == "ok"
    assert report["config"]["path"] == str(path)
