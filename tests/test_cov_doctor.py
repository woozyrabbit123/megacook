"""Behavioural coverage for megacook.doctor edge cases and diagnostics."""
from __future__ import annotations

import json
import tomllib

from megacook import doctor
from megacook.config import DEFAULT_TEMPLATE, validate


def _template_cfg():
    with DEFAULT_TEMPLATE.open("rb") as fh:
        return validate(tomllib.load(fh))


def _fake_gpu():
    return {"available": True, "tool": "nvidia-smi",
            "devices": [{"name": "Fake RTX", "memory": "8192", "driver": "999.1"}]}


def _rows(report, name):
    return [c for c in report["checks"] if c["name"] == name]


def test_secret_names_skips_non_dict_providers_and_invalid_env_names():
    names = doctor._secret_names({
        "broken": "not-a-table",
        "p": {"api_key_env": "lowercase", "account_id_env": "BAD-NAME"},
        "ok": {"api_key_env": "GOOD_API_KEY", "account_id_env": "GOOD_ACCOUNT_ID"},
    })
    assert names == {"GOOD_API_KEY", "GOOD_ACCOUNT_ID", "MEGACOOK_HEARTBEAT_SECRET"}


def test_key_state_blank_env_falls_through_to_env_file():
    assert doctor._key_state(
        "GROQ_API_KEY", {"GROQ_API_KEY": "   "}, {"GROQ_API_KEY": "file-secret"}
    ) == {"name": "GROQ_API_KEY", "state": "present", "source": "env-file"}
    assert doctor._key_state(
        "GROQ_API_KEY", {"GROQ_API_KEY": " "}, {"GROQ_API_KEY": ""}
    ) == {"name": "GROQ_API_KEY", "state": "absent", "source": "absent"}


def test_key_state_newline_is_invalid():
    assert doctor._key_state(
        "GROQ_API_KEY", {"GROQ_API_KEY": "line1\nline2"}, {}
    ) == {"name": "GROQ_API_KEY", "state": "invalid", "source": "environment",
          "note": "contains a newline"}


def test_inspect_providers_handles_non_dict_providers_and_stanzas():
    assert doctor._inspect_providers({"providers": []}, {}, {}) == ([], [])
    assert doctor._inspect_providers("not-a-dict", {}, {}) == ([], [])

    rows, keys = doctor._inspect_providers({"providers": {"mystery": "not-a-table"}}, {}, {})
    assert len(rows) == 1
    row = rows[0]
    assert row["name"] == "mystery"
    assert row["enabled"] is True
    assert row["status"] == "fail"
    assert "free allowlist" in row["detail"]
    assert row["key_present"] is False
    assert row["models_total"] == 0
    assert keys == []


def test_inspect_providers_skips_paid_models_when_counting_usable():
    cfg = _template_cfg()
    base_rows, _ = doctor._inspect_providers(cfg, {"GROQ_API_KEY": "x"}, {})
    base = next(r for r in base_rows if r["name"] == "groq")

    cfg["providers"]["groq"]["models"].append(
        {"id": "openai/gpt-4o", "paid": True, "enabled": True})
    rows, _ = doctor._inspect_providers(cfg, {"GROQ_API_KEY": "x"}, {})
    groq = next(r for r in rows if r["name"] == "groq")

    assert groq["models_usable"] == base["models_usable"]
    assert groq["models_total"] == base["models_total"] + 1
    assert groq["models_enabled"] == base["models_enabled"] + 1


def test_probe_gpu_smi_success_without_devices_reports_error():
    class R:
        returncode = 0
        stdout = "onlyname\n"

    gpu = doctor.probe_gpu(which=lambda name: "/usr/bin/nvidia-smi",
                           run=lambda cmd, **kw: R(), exists=lambda p: False)
    assert gpu == {"available": False, "tool": "nvidia-smi", "error": "no GPU reported"}


def test_probe_gpu_proc_reads_version_file(tmp_path, monkeypatch):
    proc = tmp_path / "nvidia-version"
    proc.write_text("NVRM version: NVIDIA UNIX x86_64 Kernel Module 595.11\n", encoding="utf-8")
    monkeypatch.setattr(doctor, "_NVIDIA_PROC", str(proc))
    gpu = doctor.probe_gpu(which=lambda name: None, run=None,
                           exists=lambda p: p == str(proc), read_text=None)
    assert gpu["available"] is True and gpu["tool"] == "proc"
    assert gpu["driver"].startswith("NVRM version:") and "595.11" in gpu["driver"]


def test_probe_gpu_proc_read_oserror_is_unavailable():
    def boom(path, **kwargs):
        raise OSError("denied")

    gpu = doctor.probe_gpu(which=lambda name: None, run=None,
                           exists=lambda p: True, read_text=boom)
    assert gpu == {"available": False, "tool": None,
                   "reason": "nvidia-smi not found; no NVIDIA driver"}


def test_gpu_row_driver_present_but_no_devices_warns():
    row = doctor._gpu_row({"available": True, "tool": "proc", "devices": []})
    assert row["name"] == "gpu.nvidia" and row["status"] == "warn"
    assert "NVIDIA driver present" in row["detail"]


def test_run_doctor_env_file_stat_error_warns(tmp_path, monkeypatch):
    class Unstatable:
        def __str__(self):
            return str(tmp_path / "env")

        def is_file(self):
            return True

        def stat(self):
            raise PermissionError("nope")

    monkeypatch.setattr(doctor, "env_file_path", lambda env_file=None: Unstatable())
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE),
        env={"GROQ_API_KEY": "x"},
        env_file=str(tmp_path / "missing"),
        gpu_probe=_fake_gpu,
    )
    row = _rows(report, "env.key_file")[0]
    assert row["status"] == "warn"
    assert "cannot stat (PermissionError)" in row["detail"]
    assert report["env"]["env_file_exists"] is True
    assert report["env"]["env_file_mode"] is None


def test_run_doctor_reports_config_override_info(tmp_path):
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE),
        env={"GROQ_API_KEY": "x", "MEGACOOK_CONFIG": "/some/override.toml"},
        env_file=str(tmp_path / "missing"),
        gpu_probe=_fake_gpu,
    )
    row = _rows(report, "env.config_override")[0]
    assert row["status"] == "info"
    assert "MEGACOOK_CONFIG overrides" in row["detail"]


def test_run_doctor_with_no_configured_providers_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor, "load", lambda config_file=None: {"providers": {}})
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE),
        env={},
        env_file=str(tmp_path / "missing"),
        gpu_probe=_fake_gpu,
    )
    row = _rows(report, "providers.configured")[0]
    assert row["status"] == "fail"
    assert row["detail"] == "no providers are configured"
    assert report["ok"] is False


def test_render_shows_proc_driver_without_devices():
    report = {
        "ok": True,
        "counts": {"ok": 0, "info": 0, "warn": 0, "fail": 0},
        "checks": [],
        "keys": [],
        "providers": [],
        "gpu": {"available": True, "tool": "proc", "devices": [],
                "driver": "NVRM version 595.11"},
    }
    text = doctor.render(report)
    assert "driver: NVRM version 595.11 (nvidia-smi not found)" in text
    assert text.rstrip().endswith("OK: 0 ok, 0 info, 0 warn, 0 fail")
