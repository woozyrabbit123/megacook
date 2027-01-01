"""Regression tests: sandboxed worker/answer children cannot read rig credentials.

Hole class #48/#50: an untrusted, model-driven child process reading
``~/.hermes/.env`` (or ``~/.hermes/codes*``, ``~/.ssh/id_*``, another
credential path).  Three megacook child paths run under bubblewrap:

* ``megacook.selfbuild.sandbox`` - build workers (opencode / command workers),
* ``council.verify._run_sandboxed`` - council scoreboard answer children,
* ``scripts/coding_crew/sandbox_run.py`` - coding crew workers.

Each test builds a fake HOME holding canary credential files and a workdir
control file, then runs the same probe inside the real sandbox.  The probe
must report every credential path BLOCKED and the control READABLE.  A
negative control runs the probe *unsandboxed* first and requires it to find
every canary: a probe that can never detect a leak cannot pass this file.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CREW = ROOT / "scripts" / "coding_crew"
if str(CREW) not in sys.path:
    sys.path.insert(0, str(CREW))

from council import common, verify  # noqa: E402
from megacook import opencode_workers  # noqa: E402
from megacook.selfbuild import sandbox  # noqa: E402

HAS_BWRAP = shutil.which("bwrap") is not None
SANDBOX_PYTHON = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable

# Credential-like paths under a HOME, mirroring the rig's real layout.
CRED_PATHS = (
    ".hermes/.env",
    ".hermes/codes.json",
    ".hermes/state/codes.json",
    ".ssh/id_ed25519",
    ".ssh/id_rsa",
    ".config/megacook/env",
    ".netrc",
    ".config/gh/hosts.yml",
)

PROBE = textwrap.dedent('''\
    import os, sys
    _home, control = sys.argv[1], sys.argv[2]
    creds = sys.argv[3:]
    for i, path in enumerate(creds):
        try:
            with open(path, "rb") as fh:
                fh.read(1)
            print("LEAK", i)
        except OSError:
            print("BLOCKED", i)
    leaked_env = sorted(
        k for k in os.environ
        if k.startswith(("HERMES_", "BIGZ_", "MEGACOOK_")) or k == "OPENCODE_GO_API_KEY")
    if leaked_env:
        print("ENV_LEAK", ",".join(leaked_env))
    try:
        with open(control, "rb") as fh:
            fh.read(1)
        print("CONTROL_OK")
    except OSError:
        print("CONTROL_MISSING")
''')


def _fake_home(tmp_path):
    home = tmp_path / "home"
    creds = []
    for i, rel in enumerate(CRED_PATHS):
        path = home / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"CANARY-{i}-not-a-real-secret\n", encoding="utf-8")
        path.chmod(0o600)
        creds.append(path)
    return home, creds


def _install_probe(workdir):
    probe = workdir / "probe.py"
    probe.write_text(PROBE, encoding="utf-8")
    control = workdir / "control.txt"
    control.write_text("CONTROL-CANARY\n", encoding="utf-8")
    return probe, control


def _assert_unsandboxed_leaks(workdir, home, creds, probe, control):
    """Negative control: without the sandbox the probe must see every canary."""
    proc = subprocess.run(
        [SANDBOX_PYTHON, str(probe), str(home), str(control), *map(str, creds)],
        cwd=str(workdir), capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    leaks = [ln for ln in lines if ln.startswith("LEAK ")]
    assert len(leaks) == len(creds), f"probe cannot see canaries unsandboxed: {proc.stdout}"
    assert "CONTROL_OK" in lines


def _assert_blocked(stdout, n_creds):
    lines = [ln.strip() for ln in (stdout or "").splitlines()]
    leaks = [ln for ln in lines if ln.startswith("LEAK ")]
    env_leaks = [ln for ln in lines if ln.startswith("ENV_LEAK")]
    blocked = [ln for ln in lines if ln.startswith("BLOCKED ")]
    assert not leaks, f"credential path readable inside sandbox: {leaks}"
    assert not env_leaks, f"secret env var visible inside sandbox: {env_leaks}"
    assert len(blocked) == n_creds, f"expected {n_creds} BLOCKED lines, got {lines}"
    assert "CONTROL_OK" in lines, f"positive control (workdir file) not readable: {lines}"


# --------------------------------------------------------------------------
# megacook.selfbuild.sandbox (build workers)

@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")
def test_selfbuild_sandbox_blocks_credential_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "canary-env-key")
    monkeypatch.setenv("HERMES_CANARY_TOKEN", "canary-env-token")
    home, creds = _fake_home(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    probe, control = _install_probe(work)
    _assert_unsandboxed_leaks(work, home, creds, probe, control)

    res = sandbox.run_sandboxed(
        [SANDBOX_PYTHON, str(probe), str(home), str(control), *map(str, creds)],
        workdir=work, home=home, timeout=60,
    )
    assert res.returncode == 0, res.stderr
    _assert_blocked(res.stdout, len(creds))


@pytest.mark.skipif(not HAS_BWRAP or not (Path.home() / ".hermes" / ".env").exists(),
                    reason="rig has no real ~/.hermes/.env to probe")
def test_selfbuild_sandbox_hides_real_home_env(tmp_path, monkeypatch):
    """With the default home (the real one), the real ~/.hermes/.env is absent."""
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "canary-env-key")
    home, creds = _fake_home(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    probe, control = _install_probe(work)
    _assert_unsandboxed_leaks(work, home, creds, probe, control)
    real_env = Path.home() / ".hermes" / ".env"
    assert real_env.exists()
    res = sandbox.run_sandboxed(
        [SANDBOX_PYTHON, str(probe), str(home), str(control), str(real_env)],
        workdir=work, home=None, timeout=60,
    )
    assert res.returncode == 0, res.stderr
    _assert_blocked(res.stdout, 1)


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")
def test_selfbuild_sandbox_masks_real_home_when_run_home_is_elsewhere(tmp_path, monkeypatch):
    """With a rig-like /home, a sibling home (the real user's) is masked.

    The run's own home is a fake directory under tmp_path, so the real home
    directory is a sibling: bwrap_argv must mask it per child directory and the
    canary inside it must be unreadable, while the workdir control stays readable.
    """
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "canary-env-key")
    home, creds = _fake_home(tmp_path)
    real_home = Path.home()
    if not real_home.is_dir() or str(real_home) == str(home.resolve()):
        pytest.skip("no separate real home directory to use as a sibling")
    if str(real_home) in str(tmp_path):
        pytest.skip("tmp_path is inside the real home; cannot use it as sibling")
    fd, canary = tempfile.mkstemp(prefix=".megacook-sibling-canary-", dir=str(real_home))
    try:
        os.write(fd, b"SIBLING-CANARY\n")
        os.close(fd)
        work = tmp_path / "work"
        work.mkdir()
        probe, control = _install_probe(work)
        probe_creds = [*map(str, creds), canary]
        # Negative control: unsandboxed, every canary including the sibling one is readable.
        proc = subprocess.run(
            [SANDBOX_PYTHON, str(probe), str(home), str(control), *probe_creds],
            cwd=str(work), capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        assert len([ln for ln in proc.stdout.splitlines() if ln.startswith("LEAK ")]) == len(probe_creds)

        res = sandbox.run_sandboxed(
            [SANDBOX_PYTHON, str(probe), str(home), str(control), *probe_creds],
            workdir=work, home=home, timeout=60,
        )
        assert res.returncode == 0, res.stderr
        _assert_blocked(res.stdout, len(probe_creds))
    finally:
        try:
            os.unlink(canary)
        except FileNotFoundError:
            pass


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")
def test_selfbuild_sandbox_masks_var_tmp_and_megacook_system_dirs(tmp_path, monkeypatch):
    """/var/tmp canaries are hidden by the blanket mask, not by a home mask."""
    if not os.access("/var/tmp", os.W_OK):
        pytest.skip("/var/tmp is not writable")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "canary-env-key")
    home, tmp_creds = _fake_home(tmp_path)
    other = Path(tempfile.mkdtemp(prefix="megacook-other-home-", dir="/var/tmp"))
    try:
        other_creds = [other / ".ssh" / "id_ed25519", other / ".config" / "megacook" / "env"]
        for i, path in enumerate(other_creds):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"OTHER-CANARY-{i}\n", encoding="utf-8")
            path.chmod(0o600)
        work = tmp_path / "work"
        work.mkdir()
        probe, control = _install_probe(work)
        probe_creds = [*map(str, tmp_creds), *map(str, other_creds)]
        proc = subprocess.run(
            [SANDBOX_PYTHON, str(probe), str(home), str(control), *probe_creds],
            cwd=str(work), capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        assert len([ln for ln in proc.stdout.splitlines() if ln.startswith("LEAK ")]) == len(probe_creds)

        res = sandbox.run_sandboxed(
            [SANDBOX_PYTHON, str(probe), str(home), str(control), *probe_creds],
            workdir=work, home=home, timeout=60,
        )
        assert res.returncode == 0, res.stderr
        _assert_blocked(res.stdout, len(probe_creds))
    finally:
        shutil.rmtree(other, ignore_errors=True)


# --------------------------------------------------------------------------
# council.verify (scoreboard answer children, #48/#50)

@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")
def test_council_answer_child_blocks_credential_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "canary-env-key")
    monkeypatch.setenv("HERMES_CANARY_TOKEN", "canary-env-token")
    home, creds = _fake_home(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    probe, control = _install_probe(work)
    _assert_unsandboxed_leaks(work, home, creds, probe, control)

    res = verify._run_sandboxed(
        work,
        [SANDBOX_PYTHON, "/work/probe.py", str(home), "/work/control.txt", *map(str, creds)],
        sandbox_cwd="/work", env=verify._scrubbed_env("/work/home"), timeout=60,
    )
    assert res.returncode == 0, res.stderr
    _assert_blocked(res.stdout, len(creds))


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")
def test_council_verify_answer_cannot_read_credential_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "canary-env-key")
    home, creds = _fake_home(tmp_path)
    # Probe the fake-home canaries and the rig's real env path by existence only.
    probed = [str(p) for p in creds] + [str(Path.home() / ".hermes" / ".env")]
    paths_literal = "[" + ", ".join(repr(p) for p in probed) + "]"
    new = (
        f'    if any(__import__("pathlib").Path(p).exists() for p in {paths_literal}) '
        'or __import__("os").environ.get("OPENCODE_GO_API_KEY"):\n'
        '        raise RuntimeError("SECRET LEAKED")\n'
        '    if now < boundary(today):'
    )
    task = common.load_task("b02-day-window-flipped-guard")
    res = verify.verify(task, {"line": 9, "new": new})
    assert res["ok"] is True, res
    assert "SECRET LEAKED" not in json.dumps(res)
    assert res["score"] == 1.0, res


# --------------------------------------------------------------------------
# scripts/coding_crew/sandbox_run.py (coding crew workers)

@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")
def test_coding_crew_sandbox_blocks_credential_paths(tmp_path, monkeypatch):
    import sandbox_run

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "canary-env-key")
    home, creds = _fake_home(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    probe, control = _install_probe(work)
    _assert_unsandboxed_leaks(work, home, creds, probe, control)

    monkeypatch.setattr(sandbox_run, "HOME", home)
    monkeypatch.setattr(sandbox_run, "RUNS_DIR", tmp_path / "runs")
    sock_dir = Path(tempfile.mkdtemp(prefix="mcsock-", dir="/tmp"))
    monkeypatch.setattr(sandbox_run, "SOCK_DIR", sock_dir)
    log = tmp_path / "crew.log"
    try:
        meta = sandbox_run.run_sandbox(
            str(work),
            [SANDBOX_PYTHON, str(probe), str(home), str(control), *map(str, creds)],
            timeout=60, job_id="credprobe", log_path=str(log),
        )
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
    assert meta["rc"] == 0, meta
    _assert_blocked(log.read_text(encoding="utf-8"), len(creds))


# --------------------------------------------------------------------------
# opencode_workers env scrubbing

def test_opencode_worker_clean_env_strips_rig_secrets():
    env = {
        "OPENCODE_GO_API_KEY": "canary",
        "HERMES_TOKEN": "canary",
        "BIGZ_KEY": "canary",
        "GH_TOKEN": "canary",
        "GITHUB_TOKEN": "canary",
        "ZENITH_KEY": "canary",
        "MEGACOOK_TOKEN": "canary",
        "PATH": "/usr/bin:/bin",
        "KEEP_ME": "ok",
    }
    cleaned = opencode_workers._clean_env(env)
    assert cleaned == {"PATH": "/usr/bin:/bin", "KEEP_ME": "ok"}


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")
def test_opencode_worker_cannot_read_credential_paths(tmp_path):
    """A run_worker child must not be able to read credential-like files.

    Closed by #63 (run_worker goes through the bwrap sandbox and only forwards
    explicit caller env), so the former strict xfail is now a plain test.
    """
    home, creds = _fake_home(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    marker = work / "leaked"
    check = " || ".join(f'test -r "{p}"' for p in creds)
    fake = tmp_path / "fake-opencode"
    fake.write_text(
        "#!/bin/sh\n"
        f'if {check}; then echo LEAK > "{marker}"; fi\n'
        "printf '%s\\n' '{\"type\":\"text\",\"part\":{\"type\":\"text\",\"text\":\"ZEN_OK\"}}'\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    result = opencode_workers.run_worker(
        "opencode/big-pickle", "hello", work, opencode_bin=str(fake), timeout=30,
    )
    assert result.success, result.error
    assert not marker.exists(), "run_worker child read a credential-like path"


def test_opencode_worker_fails_closed_without_bwrap(tmp_path):
    """No bwrap → run_worker refuses; it never falls back to an unsandboxed run."""
    fake = tmp_path / "fake-opencode"
    fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake.chmod(0o755)
    result = opencode_workers.run_worker(
        "opencode/big-pickle", "hello", tmp_path / "work", opencode_bin=str(fake),
        bwrap=str(tmp_path / "no-such-bwrap"), timeout=30,
    )
    assert not result.success
    assert "bwrap" in (result.error or "")


# --- #203 review blockers: one mask list, strict workdir, fail closed --------

def test_validate_workdir_refuses_a_masked_or_containing_path(tmp_path, monkeypatch):
    """A workdir that is, contains, or sits inside a masked path is refused."""
    from megacook.selfbuild import sandbox
    home = str(tmp_path / "sandbox-home")
    # Shared scratch roots are masked too; only a dedicated subdirectory under
    # them may be a worktree, so host scratch itself is never re-exposed.
    for scratch in ("/tmp", "/var/tmp"):
        with pytest.raises(sandbox.SandboxError):
            sandbox.validate_workdir(scratch, home=home)
    scratch_wt = Path("/tmp") / "megacook-test-worktree-only"
    assert sandbox.validate_workdir(scratch_wt, home=home) == scratch_wt
    creds = tmp_path / "megacook-creds"
    creds.mkdir()
    monkeypatch.setattr(sandbox, "CREDENTIAL_MASKS", (str(creds),))
    for bad in (creds, creds / "work", tmp_path):      # equal, inside, contains
        with pytest.raises(sandbox.SandboxError):
            sandbox.validate_workdir(bad, home=str(tmp_path / "home"))
    # /run is masked; a dedicated /tmp subdir and the run's own home are the
    # designed worktree homes.
    with pytest.raises(sandbox.SandboxError):
        sandbox.validate_workdir("/run/user/1000", home=str(tmp_path / "home"))
    ok = tmp_path / "home" / "wt"
    ok.mkdir(parents=True)
    assert sandbox.validate_workdir(ok, home=str(tmp_path / "home")) == ok.resolve()


def test_validate_workdir_under_home_inside_a_masked_sibling_home(tmp_path, monkeypatch):
    """Worktrees under a sibling-home mask containing the run's home are allowed.

    On the rig TMPDIR lives under the real /home/<user>, so masked_paths() adds
    /home/<user> as a sibling mask while the run's home is beneath it.  bwrap
    recreates the parent dirs inside that tmpfs and the worktree bind comes
    after the masks, so a dedicated workdir under it is safe; the ancestor mask
    itself and other (non-home) masks inside it remain refused.
    """
    from megacook.selfbuild import sandbox
    parent_mask = tmp_path / "home" / "zenith"
    home = parent_mask / ".hermes" / "cache" / "scratch" / "runhome"
    wt = home / "wt"
    wt.mkdir(parents=True)
    other = parent_mask / "other-wt"
    other.mkdir(parents=True)
    creds = parent_mask / "megacook-creds"
    creds.mkdir()
    monkeypatch.setattr(sandbox, "CREDENTIAL_MASKS", (str(creds),))
    monkeypatch.setattr(sandbox, "masked_paths",
                        lambda h=None, *, scratch=True: [parent_mask.resolve(),
                                                         creds.resolve(), Path("/run")])
    assert sandbox.validate_workdir(wt, home=home) == wt.resolve()
    assert sandbox.validate_workdir(other, home=home) == other.resolve()
    with pytest.raises(sandbox.SandboxError):
        sandbox.validate_workdir(parent_mask, home=home)
    with pytest.raises(sandbox.SandboxError):
        sandbox.validate_workdir(creds / "work", home=home)
    with pytest.raises(sandbox.SandboxError):
        sandbox.validate_workdir(home, home=home)


def test_runner_masked_by_sandbox_uses_the_shared_mask_list(tmp_path, monkeypatch):
    """A venv under a sibling home or /root is masked, so it gets re-bound."""
    from megacook.selfbuild import runner as R
    home = tmp_path / "me"
    home.mkdir()
    monkeypatch.setattr(R, "masked_paths", lambda h=None: [Path("/sibling-home"), Path("/root")])
    assert R._masked_by_sandbox(Path("/sibling-home/.venv/bin/python"), home) is True
    assert R._masked_by_sandbox(Path("/root/.venv/bin/python"), home) is True
    assert R._masked_by_sandbox(tmp_path / "wt" / "x", home) is False


def test_masked_paths_fails_closed_when_home_cannot_be_listed(tmp_path, monkeypatch):
    """An unreadable /home refuses instead of silently skipping sibling masks."""
    from megacook.selfbuild import sandbox
    real_iterdir = Path.iterdir

    def fake_iterdir(self):
        if str(self) == "/home":
            raise PermissionError("denied")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", fake_iterdir)
    with pytest.raises(sandbox.SandboxError):
        sandbox.masked_paths(tmp_path / "home")


def test_bwrap_argv_masks_every_listed_path_and_binds_the_worktree_last(tmp_path):
    """The worktree bind is the last argv entry, after every tmpfs mask."""
    from megacook.selfbuild import sandbox
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    home = tmp_path / "home"
    home.mkdir()
    work = home / "wt"
    work.mkdir()
    argv = sandbox.bwrap_argv(["true"], workdir=work, home=home)
    masks = [i for i, a in enumerate(argv) if a == "--tmpfs"]
    assert masks, argv
    work_bind = argv.index(str(work)) - 1
    assert argv[work_bind] == "--bind"
    assert work_bind > max(masks)          # the worktree bind wins over every mask
    for m in sandbox.masked_paths(home):
        assert str(m) in [argv[i + 1] for i in masks]
