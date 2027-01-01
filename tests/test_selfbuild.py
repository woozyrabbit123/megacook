"""Self-build service: checkpoint, sandbox, worker, build loop, gates, PR, service.

Everything here runs against a throwaway git repo and a scripted worker; the
real opencode/bwrap/gh paths are exercised by the argv/probe tests and the
live service, not by the unit suite.
"""
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from megacook.selfbuild import checkpoint, cli, runner, sandbox, service, worker
from megacook.selfbuild.checkpoint import (
    CheckpointError,
    JobStore,
    job_id_for,
    job_title,
    new_job,
)
from megacook.selfbuild.runner import (
    BuildConfig,
    GitError,
    build_prompt,
    commit_job,
    failure_signature,
    prepare_worktree,
    run_job,
)
from megacook.selfbuild.sandbox import SandboxError, bwrap_argv, probe
from megacook.selfbuild.service import SelfbuildService, Watchdog, sd_notify
from megacook.selfbuild.worker import (
    DEFAULT_MODELS,
    CommandWorker,
    OpencodeCodeWorker,
    WorkerError,
    WorkerResult,
)

REQUEST = "Add a mul(a, b) function to calc.py so the existing tests pass."

CALC_BASE = "def add(a, b):\n    return a + b\n"
CALC_GOOD = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n"
CALC_BAD = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a + b\n"  # test_mul fails
CALC_BAD_ALT = "def add(a, b):\n    return a + b\n\n\n# attempt\ndef mul(a, b):\n    return a - b\n"
TEST_CALC = (
    "from calc import add, mul\n\n\n"
    "def test_add():\n    assert add(2, 3) == 5\n\n\n"
    "def test_mul():\n    assert mul(2, 3) == 6\n"
)


# --------------------------------------------------------------------------- helpers

def sh(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True,
                          check=False)


def write_exec(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


@pytest.fixture
def origin(tmp_path):
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(bare)], check=True)
    return bare


@pytest.fixture
def repo(tmp_path, origin):
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(r)], check=True)
    (r / "calc.py").write_text(CALC_BASE, encoding="utf-8")
    (r / "tests").mkdir()
    (r / "tests" / "test_calc.py").write_text(TEST_CALC, encoding="utf-8")
    (r / "pytest.ini").write_text("[pytest]\npythonpath = .\n", encoding="utf-8")
    (r / ".gitignore").write_text("__pycache__/\n*.pyc\n.pytest_cache/\ngate-*.log\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-qm", "base"], check=True)
    subprocess.run(["git", "-C", str(r), "remote", "add", "origin", str(origin)], check=True)
    subprocess.run(["git", "-C", str(r), "push", "-q", "origin", "main"], check=True)
    return r


@pytest.fixture
def fake_bin(tmp_path):
    """Fake gh / gitleaks / secgate executables that log their argv."""
    d = tmp_path / "bin"
    d.mkdir()
    log = tmp_path / "gh.log"
    gh = write_exec(d / "gh", f"""#!/bin/sh
echo "$@" >> {log}
if [ "$1 $2" = "pr list" ]; then
  if [ -n "${{FAKE_GH_OPEN_PR:-}}" ]; then
    echo '[{{"url": "'"$FAKE_GH_OPEN_PR"'"}}]'
  else
    echo '[]'
  fi
  exit 0
fi
if [ "$1 $2" = "pr create" ]; then
  echo "https://github.com/woozyrabbit123/megacook/pull/4242"
  exit 0
fi
exit 1
""")
    # Gate binaries run inside bwrap with a private /tmp, so they log into the
    # worktree (the one writable bind) instead of the host tmp_path.
    gitleaks = write_exec(d / "gitleaks", """#!/bin/sh
echo "gitleaks $@" >> gate-gitleaks.log
exit 0
""")
    secgate = write_exec(d / "secgate", """#!/bin/sh
echo "secgate $@" >> gate-secgate.log
exit 0
""")
    return {"dir": d, "log": log, "gh": gh, "gitleaks": gitleaks, "secgate": secgate}


def set_fake_rc(fake_bin, name, rc):
    """Rewrite a sandboxed fake gate binary with a fixed exit code.

    The sandbox clears FAKE_*_RC from the environment, so the exit code has to
    be baked into the script rather than inherited from monkeypatch.setenv.
    """
    assert name in ("gitleaks", "secgate")
    write_exec(Path(fake_bin[name]), f"""#!/bin/sh
echo "{name} $@" >> gate-{name}.log
exit {rc}
""")


class ScriptedWorker:
    """A worker whose every round is a function: step(worktree, prompt) -> None | WorkerResult."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []

    def run_with_failover(self, prompt, *, workdir, rotate=0):
        idx = len(self.calls)
        self.calls.append({"prompt": prompt, "rotate": rotate, "workdir": str(workdir)})
        step = self.steps[min(idx, len(self.steps) - 1)]
        out = step(Path(workdir), prompt) if callable(step) else step
        if isinstance(out, WorkerResult):
            return out
        return WorkerResult(model="scripted", ok=True, rc=0, seconds=0.05, answer="changed calc.py")


def edit_calc(text):
    def step(worktree, prompt):
        (worktree / "calc.py").write_text(text, encoding="utf-8")
    return step


def make_cfg(repo, fake_bin, tmp_path, **over):
    cfg = BuildConfig(
        repo=repo, base="main", base_branch="main",
        work_root=tmp_path / "worktrees",
        test_cmd=f"{sys.executable} -m pytest -q",
        gates=("tests", "gitleaks", "secgate"),
        gitleaks_bin=fake_bin["gitleaks"],
        secgate_cmd=(fake_bin["secgate"], "{patch}"),
        fork_remote="origin", fork_owner="Woozyrabbit",
        pr_repo="woozyrabbit123/megacook", gh_bin=fake_bin["gh"],
    )
    for key, value in over.items():
        setattr(cfg, key, value)
    return cfg


def new_store(tmp_path):
    return JobStore(tmp_path / "state")


# --------------------------------------------------------------------------- checkpoint

def test_job_id_is_stable_normalised_and_prefixed():
    a = job_id_for("  Add a mul(a, b) function\n to calc.py  ")
    b = job_id_for("Add a mul(a, b) function to calc.py")
    assert a == b and a.startswith("sb-") and len(a) == 13
    assert job_id_for("something else") != a


def test_job_id_rejects_empty_request():
    with pytest.raises(CheckpointError):
        job_id_for("   \n ")


def test_job_title_is_one_short_line():
    title = job_title("Add a mul(a, b) function to calc.py. Also tidy the README.")
    assert title == "Add a mul(a, b) function to calc.py"
    assert len(job_title("x " * 200)) <= 68


def test_checkpoint_roundtrip_is_atomic(tmp_path):
    store = new_store(tmp_path)
    job = store.create(REQUEST, repo="/r", base="main", base_branch="main")
    assert store.path(job["id"]).exists()
    assert not list(store.jobs_dir.glob("*.tmp"))
    store.update(job, stage="prepared")
    store.event(job, "note", value=1)
    again = store.require(job["id"])
    assert again["stage"] == "prepared"
    assert again["events"][-1]["kind"] == "note"
    assert again["events"][-1]["value"] == 1
    # The same request is the same job, never a second one.
    assert store.create(REQUEST)["id"] == job["id"]
    assert len(store.all()) == 1


def test_checkpoint_rejects_unknown_stage(tmp_path):
    store = new_store(tmp_path)
    store.path("sb-x").write_text(json.dumps({"id": "sb-x", "stage": "invented"}), encoding="utf-8")
    with pytest.raises(CheckpointError):
        store.load("sb-x")


def test_checkpoint_missing_require_raises(tmp_path):
    with pytest.raises(CheckpointError):
        new_store(tmp_path).require("sb-nope")


def test_new_job_defaults():
    job = new_job("Do the thing")
    assert job["status"] == "active" and job["stage"] == "queued"
    assert job["branch"] == f"selfbuild/{job['id']}"


# --------------------------------------------------------------------------- sandbox

def _has_flag(argv, flag, value=None):
    for i, part in enumerate(argv):
        if part == flag and (value is None or (i + 1 < len(argv) and argv[i + 1] == value)):
            return True
    return False


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_bwrap_argv_masks_home_and_clears_env(tmp_path):
    work = tmp_path / "wt"
    work.mkdir()
    home = str(tmp_path / "sandbox-home")
    argv = bwrap_argv(["opencode", "run", "hi"], workdir=work, home=home)
    joined = " ".join(argv)
    assert argv[0] == "bwrap"
    assert ["--ro-bind", "/", "/"] == argv[1:4]
    assert _has_flag(argv, "--tmpfs", home)
    # Sibling homes are masked individually; a tmpfs over /home itself would
    # hide the real path of the run's own home on CI.
    assert not _has_flag(argv, "--tmpfs", "/home")
    home_root = Path("/home")
    if home_root.is_dir():
        for sibling in sorted(home_root.iterdir()):
            if sibling.is_dir() and sibling != Path(home):
                assert _has_flag(argv, "--tmpfs", str(sibling))
    assert _has_flag(argv, "--tmpfs", "/root")
    # /run carries the user + system D-Bus sockets and systemd control paths:
    # a read-only / does not stop connect() to a unix socket, so it is masked.
    assert _has_flag(argv, "--tmpfs", "/run")
    assert _has_flag(argv, "--tmpfs", "/tmp")
    assert _has_flag(argv, "--tmpfs", "/var/tmp")
    if Path("/etc/megacook").exists():
        assert _has_flag(argv, "--tmpfs", "/etc/megacook")
    assert _has_flag(argv, "--bind", str(work))
    # Mount ordering: every mask above must come before the explicit worktree
    # bind, because a later bwrap mount is what wins at the same path.
    def _pos(*flag):
        for i, part in enumerate(argv):
            if [part, *argv[i + 1:i + len(flag)]] == list(flag):
                return i
        return -1

    bind_pos = _pos("--bind", str(work))
    assert bind_pos > _pos("--tmpfs", "/tmp")
    assert bind_pos > _pos("--tmpfs", "/var/tmp")
    for sibling in sorted(Path("/home").iterdir()) if Path("/home").is_dir() else []:
        if sibling.is_dir() and sibling != Path("/home/someone"):
            assert bind_pos > _pos("--tmpfs", str(sibling)), sibling
    assert _pos("--ro-bind", "/", "/") == 1
    assert "--clearenv" in argv and "--unshare-pid" in argv and "--die-with-parent" in argv
    assert "--unshare-net" not in argv  # the model API needs the network
    assert "--setenv" in argv and "HOME" in argv
    assert not any(".ssh" in part or ".config/gh" in part for part in argv)
    assert argv[-4:] == ["--", "opencode", "run", "hi"]


def test_bwrap_argv_rebinds_only_listed_ro_files(tmp_path):
    work = tmp_path / "wt"
    work.mkdir()
    argv = bwrap_argv(["opencode"], workdir=work, home=str(tmp_path / "home"),
                      ro_files=[("/opt/oc/opencode", "/opt/oc/opencode"),
                                ("/cred/auth.json", "/cred/auth.json")])
    tmpfs_i = argv.index("--tmpfs")
    assert argv[tmpfs_i + 1] == str(tmp_path / "home")
    rebound = [argv[i + 1] for i, part in enumerate(argv) if part == "--ro-bind"]
    # root is the first ro-bind; the two allowed files are the last two; the
    # only possible extra is the systemd-resolved dir kept for DNS.
    assert rebound[0] == "/"
    assert rebound[-2:] == ["/opt/oc/opencode", "/cred/auth.json"]
    assert [p for p in rebound[1:-2] if not p.startswith("/run/systemd/resolve")] == []
    assert not any(p.startswith("/run/user") or p.startswith("/run/dbus") for p in rebound)


def test_bwrap_argv_rejects_empty_command(tmp_path):
    with pytest.raises(SandboxError):
        bwrap_argv([], workdir=tmp_path)


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_sandbox_probe_hides_home_secret_and_allows_worktree(tmp_path):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_ed25519").write_text("PRIVATE KEY\n")
    work = tmp_path / "wt"
    work.mkdir()
    result = probe(workdir=work, home=home)
    assert result["ok"] is True, result
    assert result["home_hidden"] is True
    assert result["worktree_writable"] is True
    assert (work / ".sb-write-probe").exists()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_sandbox_blocks_user_dbus_and_systemd_run(tmp_path):
    """Negative control: the user D-Bus socket is gone inside the sandbox and
    both a direct busctl call and systemd-run --user fail there."""
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "wt"
    work.mkdir()
    uid = os.getuid()
    bus = f"/run/user/{uid}/bus"
    script = (
        "set -u; "
        f"if [ -e {bus} ]; then echo BUS_VISIBLE; else echo BUS_HIDDEN; fi; "
        f"if busctl --user --address=unix:path={bus} list >/dev/null 2>&1; "
        "then echo DBUS_ALLOWED; else echo DBUS_BLOCKED; fi; "
        f"if DBUS_SESSION_BUS_ADDRESS=unix:path={bus} XDG_RUNTIME_DIR=/run/user/{uid} "
        "systemd-run --user --wait --collect /bin/true >/dev/null 2>&1; "
        "then echo SYSTEMD_RUN_ALLOWED; else echo SYSTEMD_RUN_BLOCKED; fi"
    )
    proc = sandbox.run_sandboxed(["/bin/sh", "-c", script], workdir=work, home=home,
                                 timeout=30)
    out = (proc.stdout or "").strip()
    assert "BUS_HIDDEN" in out and "BUS_VISIBLE" not in out, (proc.returncode, out, proc.stderr)
    assert "DBUS_BLOCKED" in out and "DBUS_ALLOWED" not in out, (out, proc.stderr)
    assert "SYSTEMD_RUN_BLOCKED" in out and "SYSTEMD_RUN_ALLOWED" not in out, (out, proc.stderr)


@pytest.mark.skipif(shutil.which("bwrap") is None or shutil.which("busctl") is None
                    or not Path(f"/run/user/{os.getuid()}/bus").exists(),
                    reason="no user D-Bus session on this rig")
def test_control_user_dbus_and_systemd_run_work_outside_sandbox():
    """Positive control for the test above: on this rig the same D-Bus call and
    systemd-run succeed outside bwrap, so the failures inside are the sandbox."""
    uid = os.getuid()
    bus = f"/run/user/{uid}/bus"
    env = dict(os.environ, DBUS_SESSION_BUS_ADDRESS=f"unix:path={bus}",
               XDG_RUNTIME_DIR=f"/run/user/{uid}")
    dbus = subprocess.run(["busctl", "--user", "--address", f"unix:path={bus}", "list"],
                          capture_output=True, text=True, env=env, timeout=30)
    assert dbus.returncode == 0, (dbus.stdout, dbus.stderr)
    if shutil.which("systemd-run"):
        sd = subprocess.run(["systemd-run", "--user", "--wait", "--collect", "/bin/true"],
                            capture_output=True, text=True, env=env, timeout=60)
        assert sd.returncode == 0, (sd.stdout, sd.stderr)


# --------------------------------------------------------------------------- worker

def test_opencode_worker_only_accepts_free_model_ids():
    with pytest.raises(WorkerError):
        OpencodeCodeWorker(models=["opencode-go/deepseek-v4.1-flash"])
    with pytest.raises(WorkerError):
        OpencodeCodeWorker(models=["gpt-4o"])
    # an empty list means "use the free-model priority list", not "no models"
    assert OpencodeCodeWorker(models=[]).models == list(DEFAULT_MODELS)


def test_default_models_are_free_slugs():
    assert DEFAULT_MODELS and all(m.startswith("opencode/") and "/" not in m[9:] for m in DEFAULT_MODELS)


def test_opencode_worker_argv_is_sandboxed_and_auto(tmp_path):
    home = tmp_path / "home"
    work = tmp_path / "wt"
    work.mkdir()
    w = OpencodeCodeWorker(home=home, binary=sys.executable, auth_file=home / "auth.json")
    argv = w.argv("opencode/big-pickle", "do it", workdir=work)
    assert argv[0] == "bwrap"
    joined = " ".join(argv)
    assert "--tmpfs " + str(home) in joined
    assert "--bind " + str(work) in joined
    # run --format json --auto --model opencode/big-pickle <prompt>
    tail = argv[argv.index("--"):]
    assert tail[1:3] == [str(w.resolved_binary()), "run"]
    assert tail[3:6] == ["--format", "json", "--auto"]
    assert tail[6:8] == ["--model", "opencode/big-pickle"]
    assert tail[-1] == "do it"


def test_opencode_worker_without_sandbox_keeps_secrets_out_of_env(tmp_path, monkeypatch):
    work = tmp_path / "wt"
    work.mkdir()
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-paid")
    monkeypatch.setenv("HERMES_TOKEN", "t")
    # Stub the binary so the test does not depend on opencode being installed.
    w = OpencodeCodeWorker(sandbox=False, models=["opencode/big-pickle"],
                           binary=sys.executable)
    env = w.env()
    assert "OPENCODE_GO_API_KEY" not in env and "HERMES_TOKEN" not in env
    assert w.argv("opencode/big-pickle", "p", workdir=work)[0] == str(w.resolved_binary())


def test_command_worker_runs_and_edits_the_worktree(tmp_path):
    work = tmp_path / "wt"
    work.mkdir()
    script = tmp_path / "worker.py"
    script.write_text(
        "import sys, pathlib\n"
        "prompt = sys.argv[-1]\n"
        "pathlib.Path('changed.txt').write_text(prompt[:40])\n"
        "print('ok', len(prompt))\n",
        encoding="utf-8",
    )
    w = CommandWorker([sys.executable, str(script)], sandbox=False, timeout=30)
    res = w.run_with_failover("hello world", workdir=work)
    assert res.ok and res.model.startswith("cmd:")
    assert (work / "changed.txt").read_text() == "hello world"
    assert "ok 11" in res.answer


def test_command_worker_reports_failure(tmp_path):
    work = tmp_path / "wt"
    work.mkdir()
    script = tmp_path / "fail.py"
    script.write_text("import sys; sys.stderr.write('boom'); sys.exit(3)\n", encoding="utf-8")
    res = CommandWorker([sys.executable, str(script)], sandbox=False, timeout=30) \
        .run_with_failover("p", workdir=work)
    assert not res.ok and "boom" in (res.error or "")


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_command_worker_runs_inside_sandbox(tmp_path):
    work = tmp_path / "wt"
    work.mkdir()
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_rsa").write_text("SECRET")
    # the worker script lives inside the bound worktree: only that directory
    # (and the read-only system) exists inside the sandbox
    script = work / "worker.py"
    script.write_text(
        "import os, pathlib\n"
        "seen = pathlib.Path(os.environ['HOME'], '.ssh', 'id_rsa').exists()\n"
        "pathlib.Path('inside.txt').write_text('yes' if not seen else 'leaked')\n"
        "print('done')\n",
        encoding="utf-8",
    )
    # The worker binary must live outside the masked home (the sandbox masks
    # sibling homes and only re-binds the binary, not its stdlib tree), so use
    # the system python here rather than this suite's venv under $HOME.
    py = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else shutil.which("python3")
    assert py
    w = CommandWorker([py, str(script)], sandbox=True, home=home, timeout=60)
    res = w.run_with_failover("p", workdir=work)
    assert res.ok, res.error
    assert res.sandboxed is True
    assert (work / "inside.txt").read_text() == "yes"


# --------------------------------------------------------------------------- prompt & signature

def test_build_prompt_carries_request_rules_and_failure_feedback():
    job = new_job(REQUEST)
    p1 = build_prompt(job, 1, None, "python3 -m pytest -q")
    assert REQUEST in p1
    assert "Never run git commit" in p1 and "python3 -m pytest -q" in p1
    assert "PREVIOUS ATTEMPT" not in p1
    p2 = build_prompt(job, 2, "FAILED tests/test_calc.py::test_mul", "python3 -m pytest -q")
    assert "PREVIOUS ATTEMPT" in p2 and "test_mul" in p2


def test_failure_signature_is_stable_and_distinguishes_failures():
    a = failure_signature("...\nFAILED tests/test_calc.py::test_mul - assert 5 == 6\n1 failed, 1 passed")
    b = failure_signature("different preamble\nFAILED tests/test_calc.py::test_mul - assert 4 == 6\n")
    c = failure_signature("FAILED tests/test_calc.py::test_add\n")
    assert a["sig"] == b["sig"] and "test_mul" in a["text"]
    assert c["sig"] != a["sig"]


def test_failure_signature_falls_back_to_summary_line():
    sig = failure_signature("Traceback...\n3 passed, 2 failed in 0.1s\n")
    assert "2 failed" in sig["text"]
    assert failure_signature("")["text"] == "empty-output"


def test_test_env_scrubs_secrets_and_keeps_tmp_off_system_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-secret")
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-secret")
    monkeypatch.setenv("GH_TOKEN", "gh-secret")
    monkeypatch.setenv("TMPDIR", "/tmp")
    wt = tmp_path / "worktrees" / "sb-x"
    wt.mkdir(parents=True)
    env = runner.test_env(wt)
    assert "CLOUDFLARE_API_TOKEN" not in env and "NVIDIA_API_KEY" not in env
    assert "GH_TOKEN" not in env
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["TMPDIR"] == str(wt.parent / ".testtmp" / "sb-x")
    assert Path(env["TMPDIR"]).is_dir()
    assert env["TMPDIR"] != "/tmp"
    assert Path(env["TMPDIR"]).parent.name == ".testtmp"  # next to the worktree, never /tmp itself


def test_run_tests_hides_service_secrets_from_pytest(repo, fake_bin, tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-secret")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "oc-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    monkeypatch.setenv("TMPDIR", "/tmp")
    wt = tmp_path / "wt-env"
    (wt / "tests").mkdir(parents=True)
    (wt / "tests" / "test_envprobe.py").write_text(
        "import os\n\n\n"
        "def test_clean_env():\n"
        "    for key in ('CLOUDFLARE_API_TOKEN', 'OPENCODE_GO_API_KEY', 'OPENROUTER_API_KEY'):\n"
        "        assert key not in os.environ, key\n"
        "    assert os.environ['TMPDIR'] == '/tmp'\n"
        "    assert os.environ['HOME'] == " + repr(str(Path.home())) + "\n"
        "    home = os.environ['HOME']\n"
        "    assert not os.path.exists(os.path.join(home, '.ssh'))\n"
        "    assert not os.path.exists(os.path.join(home, '.bashrc'))\n"
        "    for name in os.listdir(home):\n"
        "        assert os.path.isdir(os.path.join(home, name)), name\n",
        encoding="utf-8",
    )
    cfg = make_cfg(repo, fake_bin, tmp_path, test_cmd=f"{sys.executable} -m pytest -q")
    result = runner.run_tests(wt, cfg)
    assert result["ok"] is True, result["output_tail"]


# --------------------------------------------------------------------------- happy path and failures

def test_plain_request_becomes_draft_pr_without_touching_main(repo, origin, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    main_before = sh(repo, "rev-parse", "main").stdout.strip()
    job = store.create(REQUEST, repo=repo, base="main", base_branch="main")
    job = run_job(job, store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]))

    saved = store.require(job["id"])
    assert saved["status"] == "done" and saved["stage"] == "done"
    assert saved["rounds"] == 1
    assert saved["changed_files"] == ["calc.py"]
    assert saved["pr_url"] == "https://github.com/woozyrabbit123/megacook/pull/4242"
    assert saved["tests"]["ok"] is True and saved["tests"]["round"] == 1
    assert saved["gates"]["tests"]["ok"] and saved["gates"]["gitleaks"]["ok"] \
        and saved["gates"]["secgate"]["ok"]

    # branch pushed to the fork remote, main untouched there too
    remote_branch = sh(origin, "rev-parse", f"refs/heads/{saved['branch']}")
    assert remote_branch.returncode == 0
    assert sh(origin, "rev-parse", "refs/heads/main").stdout.strip() == main_before
    assert sh(repo, "rev-parse", "main").stdout.strip() == main_before
    log = sh(origin, "log", "-1", "--format=%s", saved["branch"]).stdout.strip()
    assert log.startswith(f"selfbuild({saved['id']}): ")

    # the working tree is committed and clean
    assert sh(tmp_path / "worktrees" / saved["id"], "status", "--porcelain").stdout.strip() == ""

    # the PR is a draft against main from the fork owner's branch
    gh_calls = fake_bin["log"].read_text().splitlines()
    creates = [line for line in gh_calls if line.startswith("pr create")]
    assert len(creates) == 1
    assert "--draft" in creates[0]
    assert "--repo woozyrabbit123/megacook" in creates[0]
    assert f"--head Woozyrabbit:{saved['branch']}" in creates[0]
    assert "--base main" in creates[0]

    # gates and the security artifact ran
    wt = tmp_path / "worktrees" / saved["id"]
    assert "diff" in (store.jobs_dir / f"{saved['id']}.diff").name
    assert "secgate" in (wt / "gate-secgate.log").read_text()
    assert "gitleaks" in (wt / "gate-gitleaks.log").read_text()
    body = (store.jobs_dir / f"{saved['id']}.pr.md").read_text()
    assert REQUEST in body and "Gates" in body


def test_failing_round_feeds_back_and_second_round_passes(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    w = ScriptedWorker([edit_calc(CALC_BAD), edit_calc(CALC_GOOD)])
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, w)
    assert job["status"] == "done"
    assert job["rounds"] == 2
    assert len(w.calls) == 2
    assert "PREVIOUS ATTEMPT" not in w.calls[0]["prompt"]
    assert "PREVIOUS ATTEMPT" in w.calls[1]["prompt"]
    assert "test_mul" in w.calls[1]["prompt"]
    assert job["attempts"][0]["tests_rc"] != 0
    assert job["attempts"][1]["tests_rc"] == 0


def test_worker_that_changes_nothing_parks_as_stuck(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    w = ScriptedWorker([lambda wt, prompt: None])  # no file changes ever
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, w)
    assert job["status"] == "parked"
    assert "changed nothing" in job["parked_reason"]
    assert job["rounds"] == 2  # stuck_after=2, not max_rounds=3
    assert not (tmp_path / "gh.log").exists() or "pr create" not in (tmp_path / "gh.log").read_text()
    assert job["commit"] is None


def test_same_failure_twice_parks_as_stuck(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    w = ScriptedWorker([edit_calc(CALC_BAD), edit_calc(CALC_BAD_ALT), edit_calc(CALC_GOOD)])
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, w)
    assert job["status"] == "parked"
    assert "stuck: same failure 2x" in job["parked_reason"]
    assert job["rounds"] == 2 and len(w.calls) == 2
    assert job["gates"] == {}


def test_max_rounds_parks_when_tests_never_go_green(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path, max_rounds=3, stuck_after=5)
    sleeps = 0
    w = ScriptedWorker([edit_calc(CALC_BAD + f"# {i}\n") for i in range(3)])
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, w)
    assert job["status"] == "parked"
    assert job["rounds"] == 3
    assert "after 3 round(s)" in job["parked_reason"]


def test_opencode_worker_failover_rotates_and_stops_on_rate_limit(tmp_path, monkeypatch):
    work = tmp_path / "wt"
    work.mkdir()
    w = OpencodeCodeWorker(models=["opencode/a", "opencode/b", "opencode/c"], sandbox=False)
    calls = []

    def fake_run(prompt, *, workdir, model=None):
        calls.append(model)
        if model == "opencode/a":
            return WorkerResult(model=model, ok=False, rc=1, seconds=1, error="boom")
        return WorkerResult(model=model, ok=True, rc=0, seconds=1, answer="ok")

    monkeypatch.setattr(w, "run", fake_run)
    res = w.run_with_failover("p", workdir=work, rotate=0)
    assert res.ok and res.model == "opencode/b"
    assert calls == ["opencode/a", "opencode/b"]
    calls.clear()

    def limited(prompt, *, workdir, model=None):
        calls.append(model)
        return WorkerResult(model=model, ok=False, rc=1, seconds=1, error="429",
                            rate_limited=True, retry_after=30.0)

    monkeypatch.setattr(w, "run", limited)
    res2 = w.run_with_failover("p", workdir=work, rotate=0)
    assert not res2.ok and res2.rate_limited and res2.retry_after == 30.0
    assert calls == ["opencode/a"]  # the free tier is one per-IP bucket: stop rotating


def test_worker_error_parks_job(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)

    def boom(wt, prompt):
        return WorkerResult(model="opencode/x", ok=False, rc=1, seconds=0.1, error="model down")

    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([boom]))
    assert job["status"] == "parked"
    assert "worker failed the same way 2x" in job["parked_reason"]


def test_worker_exception_parks_job_instead_of_escaping(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)

    def boom(wt, prompt):
        raise WorkerError("worker binary not found: 'opencode'")

    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([boom]))
    assert job["status"] == "parked"
    assert "worker binary not found" in job["parked_reason"]
    saved = store.require(job["id"])
    assert saved["status"] == "parked"
    assert "worker binary not found" in saved["parked_reason"]
    assert not (tmp_path / "gh.log").exists() or "pr create" not in (tmp_path / "gh.log").read_text()


@pytest.mark.parametrize("exc, needle", [
    (OSError("spawn failed"), "spawn failed"),
    (subprocess.TimeoutExpired(["git", "push"], 300), "timed out"),
])
def test_os_error_and_timeout_park_job(repo, fake_bin, tmp_path, exc, needle):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)

    def boom(wt, prompt):
        raise exc

    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([boom]))
    assert job["status"] == "parked"
    assert needle in job["parked_reason"]
    assert store.require(job["id"])["status"] == "parked"


# --------------------------------------------------------------------------- gates

def test_gitleaks_failure_parks_before_commit_and_push(repo, origin, fake_bin, tmp_path):
    set_fake_rc(fake_bin, "gitleaks", 1)
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]))
    assert job["status"] == "parked"
    assert "gate failed: gitleaks" in job["parked_reason"]
    assert job["stage"] == "built" and job["commit"] is None and job["pushed"] is False
    assert sh(origin, "rev-parse", "--verify", f"refs/heads/{job['branch']}").returncode != 0
    assert not fake_bin["log"].exists() or "pr create" not in fake_bin["log"].read_text()


def test_secgate_block_parks_job(repo, fake_bin, tmp_path):
    set_fake_rc(fake_bin, "secgate", 20)
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]))
    assert job["status"] == "parked"
    assert "gate failed: secgate" in job["parked_reason"]
    assert job["gates"]["secgate"]["ok"] is False
    assert job["gates"]["secgate"]["verdict"] == "block"


def test_secgate_warn_is_recorded_and_allowed(repo, fake_bin, tmp_path):
    set_fake_rc(fake_bin, "secgate", 10)
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]))
    assert job["status"] == "done"
    assert job["gates"]["secgate"]["ok"] is True
    assert job["gates"]["secgate"]["verdict"] == "warn"


def test_missing_gate_binary_fails_closed_unless_allowed(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path, gitleaks_bin=str(tmp_path / "no-such-gitleaks"))
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]))
    assert job["status"] == "parked" and "gitleaks" in job["parked_reason"]
    assert job["gates"]["gitleaks"]["missing"] is True

    cfg2 = make_cfg(repo, fake_bin, tmp_path, gitleaks_bin=str(tmp_path / "no-such-gitleaks"),
                    allow_missing_gates=True)
    job2 = run_job(store.create(REQUEST + " (allowed)", repo=repo, base="main", base_branch="main"),
                   store, cfg2, ScriptedWorker([edit_calc(CALC_GOOD)]))
    assert job2["status"] == "done" and job2["gates"]["gitleaks"]["missing"] is True


def test_dry_run_stops_after_gates(repo, origin, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]), dry_run=True)
    assert job["status"] == "dry-run" and job["stage"] == "gated"
    assert job["commit"] is None and job["pushed"] is False
    assert sh(origin, "rev-parse", "--verify", f"refs/heads/{job['branch']}").returncode != 0
    assert not fake_bin["log"].exists() or "pr create" not in fake_bin["log"].read_text()


def test_no_pr_config_commits_without_push(repo, origin, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path, pr_repo=None)
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]))
    assert job["status"] == "done" and job["pr_url"] is None and job["pushed"] is False
    assert job["commit"]
    assert sh(origin, "rev-parse", "--verify", f"refs/heads/{job['branch']}").returncode != 0


# --------------------------------------------------------------------------- resume and idempotence

def _finished_job(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]))
    assert job["status"] == "done"
    return store, cfg, job


def test_resume_from_pushed_opens_pr_without_rerunning_worker(repo, fake_bin, tmp_path):
    store, cfg, job = _finished_job(repo, fake_bin, tmp_path)
    rewound = store.update(job, stage="pushed", status="active", pr_url=None)
    (tmp_path / "gh.log").unlink()

    class NoWorker:
        def run_with_failover(self, *a, **k):
            raise AssertionError("the worker must not run again for a pushed job")

    resumed = run_job(rewound, store, cfg, NoWorker())
    assert resumed["status"] == "done"
    assert resumed["pr_url"].endswith("/pull/4242")
    creates = [l for l in (tmp_path / "gh.log").read_text().splitlines()
               if l.startswith("pr create")]
    assert len(creates) == 1


def test_existing_pr_is_reused_not_duplicated(repo, fake_bin, tmp_path, monkeypatch):
    store, cfg, job = _finished_job(repo, fake_bin, tmp_path)
    rewound = store.update(job, stage="pushed", status="active", pr_url=None)
    (tmp_path / "gh.log").unlink()
    monkeypatch.setenv("FAKE_GH_OPEN_PR", "https://github.com/woozyrabbit123/megacook/pull/77")
    resumed = run_job(rewound, store, cfg, ScriptedWorker([lambda *a: None]))
    assert resumed["pr_url"] == "https://github.com/woozyrabbit123/megacook/pull/77"
    assert "pr create" not in (tmp_path / "gh.log").read_text()


def test_resume_from_committed_pushes_then_opens_pr(repo, origin, fake_bin, tmp_path):
    store, cfg, job = _finished_job(repo, fake_bin, tmp_path)
    rewound = store.update(job, stage="committed", status="active", pushed=False, pr_url=None)
    # pretend the push never happened
    subprocess.run(["git", "-C", str(origin), "update-ref", "-d",
                    f"refs/heads/{job['branch']}"], check=True)
    resumed = run_job(rewound, store, cfg, ScriptedWorker([lambda *a: None]))
    assert resumed["status"] == "done" and resumed["pushed"] is True
    assert sh(origin, "rev-parse", f"refs/heads/{job['branch']}").returncode == 0


def test_committed_job_is_not_rebuilt(repo, fake_bin, tmp_path):
    store, cfg, job = _finished_job(repo, fake_bin, tmp_path)
    resumed = run_job(store.require(job["id"]), store, cfg, ScriptedWorker([lambda *a: None]))
    assert resumed["status"] == "done" and resumed["rounds"] == 1


def test_prepare_refuses_protected_branch(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    job = store.create(REQUEST)
    job["branch"] = "main"
    with pytest.raises(GitError):
        prepare_worktree(job, store, cfg)


# --------------------------------------------------------------------------- service

def test_service_takes_inbox_request_runs_it_and_moves_it_to_done(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    inbox = store.root / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "first.request").write_text(REQUEST, encoding="utf-8")
    seen = []
    svc = SelfbuildService(store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]), once=True,
                           notify_fn=lambda s: seen.append(s), log=lambda m: None)
    assert svc.run() == 0
    job = store.require(job_id_for(REQUEST))
    assert job["status"] == "done"
    assert list((store.root / "done").glob("*.request"))
    assert not list(inbox.glob("*.request")) and not list((store.root / "active").glob("*.request"))
    assert "READY=1" in seen and "WATCHDOG=1" in seen and "STOPPING=1" in seen
    assert (store.root / "service.heartbeat").exists()


def test_service_resumes_active_job_before_taking_a_new_request(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    inbox = store.root / "inbox"
    inbox.mkdir(parents=True)
    # An active job that crashed at the "prepared" stage, and a newer inbox request.
    job = store.create(REQUEST, repo=repo, base="main", base_branch="main")
    job["stage"] = "prepared"
    job["worktree"] = str(prepare_worktree(job, store, cfg))
    store.save(job)
    (inbox / "z-second.request").write_text("Second request that should wait.", encoding="utf-8")
    svc = SelfbuildService(store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]),
                           notify_fn=lambda s: None, log=lambda m: None)
    nxt = svc.next_job()
    assert nxt["id"] == job["id"] and nxt["stage"] == "prepared"
    (inbox / "z-second.request").unlink()


def test_service_does_not_rebuild_a_finished_request(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    inbox = store.root / "inbox"
    inbox.mkdir(parents=True)
    done_job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                       store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]))
    assert done_job["status"] == "done"
    (inbox / "again.request").write_text(REQUEST, encoding="utf-8")

    class NoWorker:
        def run_with_failover(self, *a, **k):
            raise AssertionError("finished request must not be rebuilt")

    svc = SelfbuildService(store, cfg, NoWorker(), notify_fn=lambda s: None, log=lambda m: None)
    assert svc.next_job() is None
    assert list((store.root / "done").glob("*.request"))  # the duplicate moved out of the inbox
    assert not list(inbox.glob("*.request"))


def test_service_claim_refusal_parks_without_running(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    inbox = store.root / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "r.request").write_text("Claim me.", encoding="utf-8")
    refuse = write_exec(tmp_path / "claim.sh", "#!/bin/sh\nexit 1\n")
    svc = SelfbuildService(store, cfg, ScriptedWorker([lambda *a: None]),
                           claim_cmd=[refuse, "{id}"], notify_fn=lambda s: None, log=lambda m: None)
    assert svc.next_job() is None
    job = store.require(job_id_for("Claim me."))
    assert job["status"] == "parked" and job["parked_reason"] == "claim refused"
    assert list((store.root / "parked").glob("*.request"))


def test_service_lock_prevents_two_instances(repo, fake_bin, tmp_path):
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    svc = SelfbuildService(store, cfg, ScriptedWorker([lambda *a: None]),
                           notify_fn=lambda s: None, log=lambda m: None)
    svc.ensure_dirs()
    import fcntl
    fd = os.open(str(store.root / "service.lock"), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert svc.run() == 0
        assert svc._stopping is False  # it returned immediately, never started the loop
    finally:
        os.close(fd)


def test_sd_notify_sends_ready_watchdog_stopping(tmp_path, monkeypatch):
    # AF_UNIX paths are limited to ~100 bytes: bind a short relative name.
    monkeypatch.chdir(tmp_path)
    socks = "notify.sock", "missing.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    srv.bind(socks[0])
    srv.settimeout(2)
    try:
        assert sd_notify("READY=1", sock_path=socks[0]) is True
        assert srv.recv(128) == b"READY=1"
        assert sd_notify("WATCHDOG=1", sock_path=socks[0]) is True
        assert srv.recv(128) == b"WATCHDOG=1"
    finally:
        srv.close()
    assert sd_notify("READY=1", sock_path=socks[1]) is False


def test_watchdog_does_not_shadow_thread_internals(tmp_path):
    # Thread.join() calls self._stop() on Python <=3.12, so storing an Event
    # under that name turns join() into TypeError: 'Event' is not callable.
    # Assert no Watchdog instance attribute shadows a callable Thread member.
    wd = Watchdog(interval=1.0, notify_fn=lambda *_: None)
    for name in dir(threading.Thread):
        if name in vars(wd) and callable(getattr(threading.Thread, name, None)):
            assert callable(vars(wd)[name]), f"Watchdog shadows Thread.{name}"
    assert "_stop" not in vars(wd)
    assert isinstance(wd._stop_event, threading.Event)
    wd.start()
    wd.stop()
    wd.join(timeout=2)
    assert not wd.is_alive()


def test_watchdog_thread_ticks_until_stopped(tmp_path):
    seen = []
    heart = tmp_path / "service.heartbeat"
    wd = Watchdog(interval=0.05, notify_fn=seen.append, heartbeat_path=heart)
    wd.start()
    try:
        # Wait for two ticks on a deadline instead of a fixed 0.25s sleep: a
        # starved container can delay the watchdog thread past 0.25s and red
        # the whole suite on a healthy implementation.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and seen.count("WATCHDOG=1") < 2:
            time.sleep(0.02)
    finally:
        wd.stop()
        wd.join(timeout=2)
    assert seen.count("WATCHDOG=1") >= 2
    assert heart.exists() and "T" in heart.read_text()  # cross-process liveness


# --------------------------------------------------------------------------- CLI

def test_cli_run_builds_from_a_plain_request_with_a_command_worker(repo, tmp_path, capsys):
    worker_script = tmp_path / "worker.py"
    worker_script.write_text(
        "import pathlib, sys\n"
        "pathlib.Path('calc.py').write_text(" + repr(CALC_GOOD) + ")\n"
        "print('added mul')\n",
        encoding="utf-8",
    )
    state = tmp_path / "cli-state"
    rc = cli.main([
        "run", REQUEST,
        "--repo", str(repo), "--base", "main", "--state", str(state),
        "--test-cmd", f"{sys.executable} -m pytest -q",
        "--gates", "tests", "--no-pr", "--no-sandbox",
        "--worker-cmd", f"{sys.executable} {worker_script}",
        "--json",
    ])
    out = capsys.readouterr().out
    payload = json.loads(out[out.index("{"):])
    assert rc == 0
    assert payload["status"] == "done" and payload["stage"] == "done"
    assert payload["rounds"] == 1 and payload["tests"]["ok"] is True
    # running the same request again is a no-op, not a second build
    rc2 = cli.main(["run", REQUEST, "--repo", str(repo), "--state", str(state),
                    "--test-cmd", f"{sys.executable} -m pytest -q", "--gates", "tests",
                    "--no-pr", "--no-sandbox", "--json"])
    assert rc2 == 0
    again = json.loads(capsys.readouterr().out)
    assert again["id"] == payload["id"] and again["status"] == "done"


def test_cli_submit_and_status(tmp_path, capsys):
    state = tmp_path / "cli-state"
    assert cli.main(["submit", REQUEST, "--state", str(state)]) == 0
    assert job_id_for(REQUEST) in capsys.readouterr().out
    assert list((state / "inbox").glob("*.request"))
    assert cli.main(["submit", REQUEST, "--state", str(state)]) == 0
    assert "already queued" in capsys.readouterr().out
    assert cli.main(["status", "--state", str(state), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["jobs"] == []


def test_cli_serve_once_processes_one_request_and_exits(repo, fake_bin, tmp_path, capsys):
    state = tmp_path / "cli-state"
    inbox = state / "inbox"
    assert cli.main(["submit", REQUEST, "--state", str(state)]) == 0
    capsys.readouterr()
    worker_script = tmp_path / "worker.py"
    worker_script.write_text(
        "import pathlib\npathlib.Path('calc.py').write_text(" + repr(CALC_GOOD) + ")\n",
        encoding="utf-8",
    )
    rc = cli.main([
        "serve", "--once", "--repo", str(repo), "--base", "main", "--state", str(state),
        "--test-cmd", f"{sys.executable} -m pytest -q", "--gates", "tests",
        "--no-pr", "--no-sandbox", "--worker-cmd", f"{sys.executable} {worker_script}",
    ])
    assert rc == 0
    assert not list(inbox.glob("*.request"))
    assert list((state / "done").glob("*.request"))
    capsys.readouterr()  # drop the service log lines
    assert cli.main(["status", "--state", str(state), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["jobs"][0]["status"] == "done" and data["jobs"][0]["rounds"] == 1


def test_megacook_cli_dispatches_selfbuild(capsys):
    from megacook.cli import main as megacook_main
    assert megacook_main(["selfbuild"]) == 2  # prints usage, no job
    capsys.readouterr()
    assert megacook_main(["selfbuild", "--help"]) == 0
    out = capsys.readouterr().out
    assert "usage: megacook selfbuild" in out
    assert "(try: megacook selfbuild --help)" not in out


# --------------------------------------------------------------------------- secgate bypasses

def test_staged_gitattributes_parks_before_the_secgate_diff_runs(repo, fake_bin, tmp_path):
    """A worker-written .gitattributes can hide a file from `git diff --cached`."""
    def step(worktree, prompt):
        (worktree / "calc.py").write_text(CALC_GOOD, encoding="utf-8")
        (worktree / ".gitattributes").write_text("*.py -diff\n", encoding="utf-8")
        (worktree / "notes.py").write_text("value = 'looks private'\n", encoding="utf-8")

    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([step]))

    assert job["status"] == "parked"
    assert "gate failed: secgate" in job["parked_reason"]
    assert job["gates"]["secgate"]["ok"] is False
    assert job["gates"]["secgate"]["verdict"] == "block"
    assert "gitattributes" in job["gates"]["secgate"]["error"]
    # the gate binary was never handed a diff the worker could make incomplete
    wt = tmp_path / "worktrees" / job["id"]
    assert not (wt / "gate-secgate.log").exists()
    assert job["commit"] is None


def test_staged_non_utf8_file_does_not_crash_the_gates(repo, fake_bin, tmp_path):
    """A latin-1 byte in a staged file must fail closed, not raise UnicodeDecodeError."""
    def step(worktree, prompt):
        (worktree / "calc.py").write_text(CALC_GOOD, encoding="utf-8")
        (worktree / "notes.txt").write_bytes(b"caf\xe9 token=placeholder\n")

    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([step]))

    assert job["status"] == "done", job.get("parked_reason")
    assert job["gates"]["secgate"]["ok"] is True
    # the undecodable byte was replaced, and the rest of the file reached the scan
    patch = (store.jobs_dir / f"{job['id']}.diff").read_text(encoding="utf-8", errors="replace")
    assert "notes.txt" in patch and "caf" in patch and "placeholder" in patch


def test_commit_refuses_when_the_tree_changed_after_the_secgate_scan(repo, fake_bin, tmp_path):
    """The commit must be the tree the gate scanned, not whatever is staged later."""
    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]), dry_run=True)
    assert job["stage"] == "gated"
    assert job["gates"]["secgate"]["tree"]

    wt = tmp_path / "worktrees" / job["id"]
    (wt / "calc.py").write_text(CALC_GOOD + "\n# added after the scan\n", encoding="utf-8")
    with pytest.raises(GitError, match="changed after the security gate"):
        commit_job(job, store, cfg)
    assert job["commit"] is None and job["stage"] == "gated"

    # unchanged tree still commits
    (wt / "calc.py").write_text(CALC_GOOD, encoding="utf-8")
    sha = commit_job(job, store, cfg)
    assert len(sha) == 40 and job["commit"] == sha


def test_secgate_diff_ignores_existing_diff_attributes(repo, fake_bin, tmp_path):
    """A .gitattributes already on main cannot hide a staged file from the gate."""
    (repo / ".gitattributes").write_text("*.py -diff\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-qm", "attributes"], check=True)

    store = new_store(tmp_path)
    cfg = make_cfg(repo, fake_bin, tmp_path)
    job = run_job(store.create(REQUEST, repo=repo, base="main", base_branch="main"),
                  store, cfg, ScriptedWorker([edit_calc(CALC_GOOD)]))

    assert job["status"] == "done", job.get("parked_reason")
    patch = (store.jobs_dir / f"{job['id']}.diff").read_text(encoding="utf-8", errors="replace")
    assert "def mul" in patch  # the .py content is in the scanned diff despite `-diff`
