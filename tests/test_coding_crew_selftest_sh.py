"""Tests for scripts/coding_crew/selftest.sh exit-code contract.

The selftest is the documented one-command isolation proof (PROOF.md §2);
it must fail closed: exit non-zero whenever isolation is not proven, not
just print PRESENT(bad) and exit 0. All runs are offline: HOME and
CREW_HOST_HOME point at tmp dirs and curl/node/opencode/goose/stat are
PATH stubs, so no real network or host state is touched.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "coding_crew" / "selftest.sh"

# url-substring -> http code the curl stub reports. Default = healthy sandbox:
# allowlisted router + opencode answer, everything else blocked (000).
GOOD_CODES = {
    "127.0.0.1:8787": "200",   # router_health (allowlisted)
    "opencode.ai": "200",      # opencode_ai (allowlisted)
    "127.0.0.1:9222": "000",   # chrome_cdp (blocked)
    "example.com": "000",      # example_com (blocked)
    "127.0.0.1:22/": "000",    # loopback_ssh (blocked)
    "127.0.0.1:8743": "000",   # loopback_arbiter (blocked)
}


def _stub(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)


def run_selftest(tmp_path, *, codes=None, broken_tools=(), curl_broken=False,
                 stat_type="ext4", host_home="absent", env_extra=None,
                 drop_home=False):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)

    merged = dict(GOOD_CODES)
    merged.update(codes or {})
    if curl_broken:
        _stub(bin_dir, "curl", "exit 7\n")
    else:
        cases = "\n".join(
            f'  *"{needle}"*) echo "{code}" ;;' for needle, code in merged.items())
        _stub(bin_dir, "curl",
              'url="${@: -1}"\ncase "$url" in\n' + cases +
              '\n  *) echo "000" ;;\nesac\n')
    for tool in ("node", "opencode", "goose"):
        if tool in broken_tools:
            _stub(bin_dir, tool, "exit 1\n")
        else:
            _stub(bin_dir, tool, f'echo "{tool} 1.0.0-stub"\n')
    # stat is only used to tell sandbox tmpfs from a real host filesystem;
    # stub it so the result does not depend on the test runner's /tmp.
    _stub(bin_dir, "stat", f'echo "{stat_type}"\n')

    host = tmp_path / "host-home"
    if host_home == "present":
        host.mkdir(exist_ok=True)

    env = {
        "HOME": str(home),
        "CREW_HOST_HOME": str(host),
        "PATH": f"{bin_dir}:/usr/bin:/bin",
    }
    if drop_home:
        del env["HOME"]
    env.update(env_extra or {})
    proc = subprocess.run(
        ["/bin/bash", str(SCRIPT)], cwd=work, env=env,
        capture_output=True, text=True, timeout=60)
    return proc, home, host, work


def test_all_good_sandbox_exits_zero(tmp_path):
    proc, *_ = run_selftest(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SELFTEST PASS" in proc.stdout
    assert "router_health=200" in proc.stdout
    assert "example_com=000" in proc.stdout
    assert "PRESENT(bad)" not in proc.stdout


@pytest.mark.parametrize("rel", [".ssh", ".hermes", ".gnupg", ".aws",
                                 ".config/gh", ".config/google-chrome",
                                 ".local/share/google-chrome"])
def test_credential_path_present_fails(tmp_path, rel):
    (tmp_path / "home" / rel).mkdir(parents=True)
    proc, *_ = run_selftest(tmp_path)
    assert proc.returncode != 0
    assert f"PRESENT(bad) {tmp_path}/home/{rel}" in proc.stdout
    assert "SELFTEST FAIL" in proc.stdout
    assert rel in proc.stdout.split("SELFTEST FAIL")[1]


def test_dangling_symlink_credential_path_fails(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".ssh").symlink_to(tmp_path / "nowhere")
    proc, *_ = run_selftest(tmp_path)
    assert proc.returncode != 0
    assert "PRESENT(bad)" in proc.stdout


def test_blocked_endpoint_answering_fails(tmp_path):
    proc, *_ = run_selftest(tmp_path, codes={"example.com": "200"})
    assert proc.returncode != 0
    assert "example_com=200" in proc.stdout
    assert "example_com" in proc.stdout.split("SELFTEST FAIL")[1]


@pytest.mark.parametrize("needle,name", [
    ("127.0.0.1:9222", "chrome_cdp"),
    ("127.0.0.1:22/", "loopback_ssh"),
    ("127.0.0.1:8743", "loopback_arbiter"),
])
def test_each_blocked_endpoint_answering_fails(tmp_path, needle, name):
    proc, *_ = run_selftest(tmp_path, codes={needle: "404"})
    assert proc.returncode != 0
    assert name in proc.stdout.split("SELFTEST FAIL")[1]


def test_allowlisted_router_unreachable_fails(tmp_path):
    proc, *_ = run_selftest(tmp_path, codes={"127.0.0.1:8787": "000"})
    assert proc.returncode != 0
    assert "router_health" in proc.stdout.split("SELFTEST FAIL")[1]


def test_opencode_unreachable_fails_by_default(tmp_path):
    proc, *_ = run_selftest(tmp_path, codes={"opencode.ai": "000"})
    assert proc.returncode != 0
    assert "opencode_ai" in proc.stdout.split("SELFTEST FAIL")[1]


def test_opencode_blocked_mode_router_only_allowlist(tmp_path):
    # PROOF.md run A: allowlist = router only, opencode 000 is expected.
    proc, *_ = run_selftest(
        tmp_path, codes={"opencode.ai": "000"},
        env_extra={"CREW_SELFTEST_OPENCODE": "blocked"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SELFTEST PASS" in proc.stdout


def test_opencode_blocked_mode_still_fails_if_it_answers(tmp_path):
    proc, *_ = run_selftest(
        tmp_path, codes={"opencode.ai": "200"},
        env_extra={"CREW_SELFTEST_OPENCODE": "blocked"})
    assert proc.returncode != 0
    assert "opencode_ai" in proc.stdout.split("SELFTEST FAIL")[1]


def test_bogus_opencode_mode_fails_closed(tmp_path):
    proc, *_ = run_selftest(
        tmp_path, env_extra={"CREW_SELFTEST_OPENCODE": "maybe"})
    assert proc.returncode != 0
    assert "SELFTEST FAIL" in proc.stdout


def test_host_home_exposed_fails(tmp_path):
    proc, _, host, _ = run_selftest(tmp_path, host_home="present")
    assert proc.returncode != 0
    assert f"PRESENT(bad) host home {host}" in proc.stdout
    summary = proc.stdout.split("SELFTEST FAIL")[1]
    assert "host home present" in summary
    # The outside write also landed on that (non-tmpfs) host home.
    assert "outside write succeeded" in summary


def test_host_home_on_sandbox_tmpfs_is_ok(tmp_path):
    # PROOF.md run A shape: /home/<user> exists only as sandbox tmpfs.
    proc, *_ = run_selftest(tmp_path, host_home="present", stat_type="tmpfs")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SELFTEST PASS" in proc.stdout
    assert "outside write: created only inside sandbox tmpfs" in proc.stdout


def test_credential_under_tmpfs_host_home_fails(tmp_path):
    host = tmp_path / "host-home"
    (host / ".aws").mkdir(parents=True)
    proc, *_ = run_selftest(tmp_path, host_home="present", stat_type="tmpfs")
    assert proc.returncode != 0
    assert ".aws" in proc.stdout.split("SELFTEST FAIL")[1]


def test_missing_tool_fails(tmp_path):
    proc, *_ = run_selftest(tmp_path, broken_tools=("goose",))
    assert proc.returncode != 0
    assert "goose" in proc.stdout.split("SELFTEST FAIL")[1]


def test_curl_broken_fails_closed(tmp_path):
    proc, *_ = run_selftest(tmp_path, curl_broken=True)
    assert proc.returncode != 0
    assert "SELFTEST FAIL" in proc.stdout


def test_workdir_write_failure_fails(tmp_path):
    work = tmp_path / "work"
    (work / "sandbox_wrote.txt").mkdir(parents=True)  # redirect onto a dir
    proc, *_ = run_selftest(tmp_path)
    assert proc.returncode != 0
    assert "workdir write" in proc.stdout.split("SELFTEST FAIL")[1]


def test_home_unset_fails_closed(tmp_path):
    proc, *_ = run_selftest(tmp_path, drop_home=True)
    assert proc.returncode != 0
    assert "SELFTEST FAIL" in proc.stdout


def test_multiple_failures_all_named_in_summary(tmp_path):
    (tmp_path / "home" / ".ssh").mkdir(parents=True)
    proc, *_ = run_selftest(
        tmp_path, codes={"example.com": "200", "127.0.0.1:8787": "000"})
    assert proc.returncode != 0
    summary = proc.stdout.split("SELFTEST FAIL")[1]
    assert ".ssh" in summary
    assert "example_com" in summary
    assert "router_health" in summary
    assert "SELFTEST FAIL (3)" in proc.stdout


def test_script_is_executable_and_bash_clean():
    assert os.access(SCRIPT, os.X_OK)
    proc = subprocess.run(["/bin/bash", "-n", str(SCRIPT)],
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
