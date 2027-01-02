"""Offline credential hygiene audit (megacook.credential_hygiene).

Composes config env *names*, the freekeys guide and private_fs-style
permissions.  Credential values are never read or echoed, nothing is
changed, and no network is touched.
"""
import json
import os
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from megacook import credential_hygiene as ch

REPO = Path(__file__).resolve().parents[1]
NOW = 1_800_000_000.0
SECRET = "sk-live-DO-NOT-ECHO-1234567890"


def cfg():
    return {
        "providers": {
            "groq": {"enabled": True, "api_key_env": "GROQ_API_KEY"},
            "openrouter": {"enabled": True, "api_key_env": "OPENROUTER_API_KEY"},
            "nvidia": {"enabled": False, "api_key_env": "NVIDIA_API_KEY"},
            "cloudflare": {"enabled": True, "api_key_env": "CLOUDFLARE_API_TOKEN",
                           "account_id_env": "CLOUDFLARE_ACCOUNT_ID"},
            "ovh": {"enabled": True, "anonymous": True},
        },
        "heartbeat": {"enabled": True, "secret_env": "MEGACOOK_HEARTBEAT_SECRET"},
        "sendguard": {"owner_email_env": "MEGACOOK_OWNER_EMAIL"},
    }


def env_file(tmp_path, mode=0o600, age_days=10, content=f"GROQ_API_KEY={SECRET}\n"):
    p = tmp_path / "env"
    p.write_text(content, encoding="utf-8")
    os.chmod(p, mode)
    os.chmod(tmp_path, 0o700)
    when = NOW - age_days * 86400
    os.utime(p, (when, when))
    return p


def audit(tmp_path, present=("GROQ_API_KEY",), **kw):
    kw.setdefault("env_file", env_file(tmp_path))
    kw.setdefault("now", NOW)
    return ch.audit(cfg(), present_names=set(present), **kw)


# -- missing / present, names only ------------------------------------------

def test_present_and_missing_names_with_guide_signup(tmp_path):
    r = audit(tmp_path, present=("GROQ_API_KEY", "CLOUDFLARE_API_TOKEN"))
    assert r["present"] == ["CLOUDFLARE_API_TOKEN", "GROQ_API_KEY"]
    missing = {m["env"]: m for m in r["missing"]}
    assert missing["OPENROUTER_API_KEY"]["enabled"] is True
    assert missing["OPENROUTER_API_KEY"]["signup"] == "https://openrouter.ai/keys"
    assert missing["NVIDIA_API_KEY"]["enabled"] is False  # disabled: listed, not a warning
    assert missing["CLOUDFLARE_ACCOUNT_ID"]["providers"] == ["cloudflare"]
    assert "MEGACOOK_HEARTBEAT_SECRET" in missing
    assert "MEGACOOK_OWNER_EMAIL" in missing
    assert not any(m["env"] == "OVH_API_KEY" for m in r["missing"])  # anonymous: no key
    codes = {(f["severity"], f["code"], f["subject"]) for f in r["findings"]}
    assert ("warn", "missing-credential", "OPENROUTER_API_KEY") in codes
    assert not any(s == "NVIDIA_API_KEY" and sev == "warn" for sev, _, s in codes)
    assert r["ok"] is False
    assert SECRET not in json.dumps(r)


def test_values_never_read_from_present_mapping(tmp_path):
    class Exploding(dict):
        def __getitem__(self, k):
            raise AssertionError("value read")

        def get(self, *a):
            raise AssertionError("value read")

        def values(self):
            raise AssertionError("value read")

        def items(self):
            raise AssertionError("value read")

    present = Exploding(GROQ_API_KEY=SECRET)
    r = ch.audit(cfg(), present_names=present, env_file=env_file(tmp_path), now=NOW)
    assert r["present"] == ["GROQ_API_KEY"]
    assert SECRET not in json.dumps(r)


def test_env_file_contents_never_opened(tmp_path, monkeypatch):
    p = env_file(tmp_path)
    real_open = open

    def guarded(file, *a, **k):
        if Path(file) == p:
            raise AssertionError("env file opened")
        return real_open(file, *a, **k)

    monkeypatch.setattr("builtins.open", guarded)
    monkeypatch.setattr(Path, "read_text", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("read_text called")))
    r = ch.audit(cfg(), present_names={"GROQ_API_KEY"}, env_file=p, now=NOW)
    assert r["files"][0]["mode"] == "0o600"
    assert SECRET not in json.dumps(r)


def test_all_present_private_fresh_is_ok(tmp_path):
    names = [e["env"] for e in ch.expected_env_names(cfg()) if e["enabled"]]
    r = audit(tmp_path, present=names)
    # Disabled nvidia missing is info-only; everything enabled present.
    assert r["ok"] is True
    assert r["summary"]["present"] == len(names)


# -- permissions (private_fs standard: 0600 file / 0700 dir) ----------------

def test_over_permissive_env_file_and_parent_dir(tmp_path):
    p = env_file(tmp_path, mode=0o644)
    os.chmod(tmp_path, 0o755)
    r = ch.audit(cfg(), present_names={"GROQ_API_KEY"}, env_file=p, now=NOW)
    files = {f["path"]: f for f in r["files"]}
    assert files[str(p)]["over_permissive"] is True
    assert files[str(p)]["mode"] == "0o644"
    assert files[str(tmp_path)]["over_permissive"] is True
    assert files[str(tmp_path)]["kind"] == "directory"
    codes = {f["code"] for f in r["findings"]}
    assert "over-permissive" in codes
    assert r["ok"] is False
    # Audit changes nothing.
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o644
    assert p.read_text(encoding="utf-8") == f"GROQ_API_KEY={SECRET}\n"


def test_symlink_and_hardlink_and_missing_files_flagged(tmp_path):
    target = env_file(tmp_path)
    link = tmp_path / "env-link"
    link.symlink_to(target)
    hard = tmp_path / "env-hard"
    os.link(target, hard)
    r = ch.audit(cfg(), present_names={"GROQ_API_KEY"}, env_file=link,
                 extra_paths=[hard, tmp_path / "nope"], now=NOW)
    by_path = {f["path"]: f for f in r["files"]}
    assert by_path[str(link)]["kind"] == "symlink"
    assert by_path[str(hard)]["hardlinks"] == 2
    assert by_path[str(tmp_path / "nope")]["exists"] is False
    codes = {f["code"] for f in r["findings"]}
    assert {"symlink", "hardlink", "missing-file"} <= codes
    assert stat.S_IMODE(os.stat(target).st_mode) == 0o600  # untouched


def test_extra_private_file_is_clean(tmp_path):
    extra = tmp_path / "state.json"
    extra.write_text("{}", encoding="utf-8")
    os.chmod(extra, 0o600)
    r = audit(tmp_path, extra_paths=[extra])
    entry = [f for f in r["files"] if f["path"] == str(extra)][0]
    assert entry["over_permissive"] is False and entry["kind"] == "file"


# -- rotation due order -------------------------------------------------------

def test_rotation_order_exposed_then_overdue_then_unknown_then_fresh(tmp_path):
    old = env_file(tmp_path, mode=0o644, age_days=200)
    r = ch.audit(cfg(), present_names={"GROQ_API_KEY", "OPENROUTER_API_KEY"},
                 env_file=old, now=NOW, rotation_max_age_days=90)
    rot = r["rotation"]
    assert [x["env"] for x in rot] == ["GROQ_API_KEY", "OPENROUTER_API_KEY"]
    assert all(x["due"] for x in rot)
    assert any("over-permissive" in reason for reason in rot[0]["reasons"])
    assert any("200 days" in reason for reason in rot[0]["reasons"])


def test_rotation_fresh_private_not_due_and_missing_not_rotated(tmp_path):
    r = audit(tmp_path, present=("GROQ_API_KEY",))
    assert [x["env"] for x in r["rotation"]] == ["GROQ_API_KEY"]
    assert r["rotation"][0]["due"] is False
    assert r["rotation"][0]["age_days"] == 10


def test_rotation_unknown_age_when_no_env_file(tmp_path):
    r = ch.audit(cfg(), present_names={"GROQ_API_KEY", "OPENROUTER_API_KEY"},
                 env_file=tmp_path / "absent", now=NOW)
    assert all(x["age_days"] is None for x in r["rotation"])
    assert all(any("age unknown" in reason for reason in x["reasons"])
               for x in r["rotation"])
    # Deterministic tie-break by env name.
    assert [x["env"] for x in r["rotation"]] == ["GROQ_API_KEY", "OPENROUTER_API_KEY"]


def test_shared_env_name_across_providers_flagged(tmp_path):
    c = cfg()
    c["providers"]["groq"]["api_key_env"] = "SHARED_API_KEY"
    c["providers"]["openrouter"]["api_key_env"] = "SHARED_API_KEY"
    r = ch.audit(c, present_names={"SHARED_API_KEY"},
                 env_file=env_file(tmp_path), now=NOW)
    assert r["present"] == ["SHARED_API_KEY"]  # de-duplicated
    shared = [f for f in r["findings"] if f["code"] == "shared-credential"]
    assert shared and "groq" in shared[0]["detail"]
    assert r["rotation"][0]["providers"] == ["groq", "openrouter"]


# -- guide drift / hostile config --------------------------------------------

def test_guide_drift_and_invalid_names_never_echoed(tmp_path):
    c = cfg()
    c["providers"]["groq"]["api_key_env"] = "MY_GROQ_KEY"  # differs from guide
    c["providers"]["evil\x1b[31m"] = {"enabled": True, "api_key_env": SECRET}
    c["providers"]["gemini"] = {"enabled": True, "api_key_env": "not a name!"}
    r = ch.audit(c, present_names={"MY_GROQ_KEY"}, env_file=env_file(tmp_path), now=NOW)
    blob = json.dumps(r)
    assert SECRET not in blob and "\x1b" not in blob and "not a name" not in blob
    codes = {f["code"] for f in r["findings"]}
    assert "guide-mismatch" in codes and "invalid-env-name" in codes
    assert r["summary"]["invalid_entries"] >= 2


def test_malformed_config_shapes_fail_closed_not_crash(tmp_path):
    for bad in (None, [], {"providers": []}, {"providers": {"groq": "x"}},
                {"providers": {"groq": {"api_key_env": 42}}},
                {"heartbeat": "x", "sendguard": 3}):
        r = ch.audit(bad, present_names=set(), env_file=env_file(tmp_path), now=NOW)
        assert isinstance(r["findings"], list)
        assert SECRET not in json.dumps(r)


def test_bounds_validated():
    with pytest.raises(ValueError):
        ch.audit(cfg(), present_names=set(), now=float("nan"))
    with pytest.raises(ValueError):
        ch.audit(cfg(), present_names=set(), now=True)
    with pytest.raises(ValueError):
        ch.audit(cfg(), present_names=set(), rotation_max_age_days=0)
    with pytest.raises(ValueError):
        ch.audit(cfg(), present_names=set(), rotation_max_age_days=10 ** 9)
    with pytest.raises(ValueError):
        ch.audit(cfg(), present_names=set(), extra_paths=[Path("/tmp")] * 65)


def test_no_network_and_no_mutation(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network")

    monkeypatch.setattr(socket, "socket", boom)
    p = env_file(tmp_path)
    before = (p.read_bytes(), stat.S_IMODE(os.stat(p).st_mode), os.stat(p).st_mtime)
    ch.audit(cfg(), present_names={"GROQ_API_KEY"}, env_file=p, now=NOW)
    after = (p.read_bytes(), stat.S_IMODE(os.stat(p).st_mode), os.stat(p).st_mtime)
    assert before == after


# -- CLI ----------------------------------------------------------------------

def write_config(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(
        '[providers.groq]\nenabled = true\napi_key_env = "GROQ_API_KEY"\n'
        '[providers.openrouter]\nenabled = true\napi_key_env = "OPENROUTER_API_KEY"\n',
        encoding="utf-8")
    return p


def test_cli_json_names_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    rc = ch.main(["--config", str(write_config(tmp_path)),
                   "--env-file", str(env_file(tmp_path)), "--json"])
    out = capsys.readouterr().out
    data = json.loads(out)
    assert SECRET not in out
    assert data["present"] == ["GROQ_API_KEY"]
    assert any(m["env"] == "OPENROUTER_API_KEY" for m in data["missing"])
    assert rc == 1  # missing enabled credential


def test_cli_text_and_module_entrypoint(tmp_path):
    env = dict(os.environ, GROQ_API_KEY=SECRET)
    env.pop("OPENROUTER_API_KEY", None)
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.credential_hygiene",
         "--config", str(write_config(tmp_path)),
         "--env-file", str(env_file(tmp_path, age_days=0))],
        capture_output=True, text=True, cwd=REPO, env=env, timeout=30)
    assert SECRET not in proc.stdout + proc.stderr
    assert "GROQ_API_KEY" in proc.stdout
    assert "OPENROUTER_API_KEY" in proc.stdout
    assert proc.returncode == 1


def test_sendguard_owner_email_set_directly_needs_no_env(tmp_path):
    c = cfg()
    c["sendguard"] = {"owner_email": "owner@example.invalid",
                      "owner_email_env": "MEGACOOK_OWNER_EMAIL"}
    r = ch.audit(c, present_names=set(), env_file=env_file(tmp_path), now=NOW)
    assert not any(m["env"] == "MEGACOOK_OWNER_EMAIL" for m in r["missing"])
    assert "owner@example.invalid" not in json.dumps(r)


def test_heartbeat_non_bool_enabled_fails_closed(tmp_path):
    c = cfg()
    c["heartbeat"] = {"enabled": "yes", "secret_env": "MEGACOOK_HEARTBEAT_SECRET"}
    r = ch.audit(c, present_names=set(), env_file=env_file(tmp_path), now=NOW)
    assert any(m["env"] == "MEGACOOK_HEARTBEAT_SECRET" and m["enabled"]
               for m in r["missing"])


def test_shared_credential_rotates_first_within_rank(tmp_path):
    c = cfg()
    c["providers"]["groq"]["api_key_env"] = "ZZZ_SHARED_KEY"
    c["providers"]["openrouter"]["api_key_env"] = "ZZZ_SHARED_KEY"
    r = ch.audit(c, present_names={"ZZZ_SHARED_KEY", "CLOUDFLARE_API_TOKEN"},
                 env_file=env_file(tmp_path), now=NOW)
    assert r["rotation"][0]["env"] == "ZZZ_SHARED_KEY"


def test_audit_does_not_mutate_config_and_rejects_empty_env_file(tmp_path):
    import copy
    c = cfg()
    before = copy.deepcopy(c)
    ch.audit(c, present_names=set(), env_file=env_file(tmp_path), now=NOW)
    assert c == before
    with pytest.raises(ValueError):
        ch.audit(c, present_names=set(), env_file="", now=NOW)

    class Hostile:
        def __contains__(self, name):
            raise RuntimeError(SECRET)

    with pytest.raises(ValueError) as excinfo:
        ch.audit(c, present_names=Hostile(), env_file=env_file(tmp_path), now=NOW)
    assert SECRET not in str(excinfo.value)


def test_unicode_path_preserved_control_chars_stripped(tmp_path):
    d = tmp_path / "clé"
    d.mkdir()
    os.chmod(d, 0o700)
    p = d / "env"
    p.write_text("x", encoding="utf-8")
    os.chmod(p, 0o600)
    r = ch.audit(cfg(), present_names=set(), env_file=p, now=NOW)
    assert r["files"][0]["path"] == str(p)


def test_cli_oversized_config_refused_without_echo(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ch, "MAX_CONFIG_BYTES", 10)
    rc = ch.main(["--config", str(write_config(tmp_path)), "--json"])
    out = capsys.readouterr().out
    assert rc == 2 and json.loads(out)["ok"] is False


def test_cli_bad_config_path_is_clean_error(tmp_path, capsys):
    rc = ch.main(["--config", str(tmp_path / "missing.toml"), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert SECRET not in captured.out + captured.err
    json.loads(captured.out)  # still machine-readable
