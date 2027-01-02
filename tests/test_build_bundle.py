"""Black-box tests for scripts/build_bundle.py.

Each test builds a throwaway git repo, copies the real script into it
(so ROOT is that repo), and runs it as a subprocess.  That keeps the
tests valid against both the old and the fixed script: on the old
script the secret-leak / injection / partial-write assertions fail.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_bundle.py"
DATE = "20270101"
MAX_FILE_BYTES = 16 * 1024 * 1024


def _env(tmp_path):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = dict(os.environ)
    env.update(
        HOME=str(home),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="Test",
        GIT_AUTHOR_EMAIL="test@example.invalid",
        GIT_COMMITTER_NAME="Test",
        GIT_COMMITTER_EMAIL="test@example.invalid",
    )
    return env


def _git(repo, env, *args):
    subprocess.run(
        ["git", *args], cwd=repo, env=env, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def make_repo(tmp_path, files=None, add=True):
    """Repo with the script + install/uninstall stubs + given tracked files."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copyfile(SCRIPT, repo / "scripts" / "build_bundle.py")
    (repo / "install.sh").write_text("#!/usr/bin/env bash\ntrue\n")
    (repo / "uninstall.sh").write_text("#!/usr/bin/env bash\ntrue\n")
    for name, data in (files or {}).items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_text(data)
    env = _env(tmp_path)
    _git(repo, env, "init", "-q")
    if add:
        _git(repo, env, "add", "-A")
    return repo, env


def run_bundle(repo, env, *args):
    return subprocess.run(
        [sys.executable, str(repo / "scripts" / "build_bundle.py"), *args],
        cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=120,
    )


def outputs(repo):
    out = repo / "dist-bundle"
    return sorted(p.name for p in out.iterdir()) if out.is_dir() else []


def assert_refused_cleanly(repo, result):
    assert result.returncode != 0, result.stdout + result.stderr
    assert not (repo / "dist-bundle").exists(), (
        "refusal must happen before writing anything, not even dist-bundle/"
    )


def test_normal_bundle_round_trip(tmp_path):
    repo, env = make_repo(tmp_path, {
        "README.md": "hello\n",
        "sub/dir/code.py": "print('hi')\n",
        "empty.txt": "",
    })
    result = run_bundle(repo, env, DATE)
    assert result.returncode == 0, result.stderr
    assert outputs(repo) == [
        "SHA256SUMS",
        f"megacook-bundle-{DATE}.tar.gz",
        f"megacook-install-{DATE}.sh",
    ]
    archive = repo / "dist-bundle" / f"megacook-bundle-{DATE}.tar.gz"
    with tarfile.open(archive, "r:gz") as tar:
        names = tar.getnames()
        assert "megacook/README.md" in names
        assert "megacook/sub/dir/code.py" in names
        assert tar.extractfile("megacook/README.md").read() == b"hello\n"
    installer = repo / "dist-bundle" / f"megacook-install-{DATE}.sh"
    subprocess.run(["bash", "-n", str(installer)], check=True)
    dest = tmp_path / "extracted"
    subprocess.run(
        ["bash", str(installer), "--extract-only", str(dest)],
        cwd=tmp_path, env=env, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert (dest / "README.md").read_text() == "hello\n"
    assert (dest / "sub/dir/code.py").read_text() == "print('hi')\n"
    assert (dest / "empty.txt").read_bytes() == b""
    sums = (repo / "dist-bundle" / "SHA256SUMS").read_text().splitlines()
    assert len(sums) == 2
    for line in sums:
        digest, name = line.split("  ")
        data = (repo / "dist-bundle" / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest


def test_untracked_secret_is_not_bundled(tmp_path):
    repo, env = make_repo(tmp_path, {"README.md": "hello\n"})
    (repo / "secret.txt").write_text("TOP-SECRET-VALUE\n")
    (repo / "notes.md").write_text("untracked notes\n")
    result = run_bundle(repo, env, DATE)
    assert result.returncode == 0, result.stderr
    archive = repo / "dist-bundle" / f"megacook-bundle-{DATE}.tar.gz"
    with tarfile.open(archive, "r:gz") as tar:
        assert not any("secret" in n or "notes" in n for n in tar.getnames())
    installer = (repo / "dist-bundle" / f"megacook-install-{DATE}.sh").read_text()
    assert "TOP-SECRET-VALUE" not in installer
    assert "secret.txt" not in installer


def test_tracked_symlink_to_outside_file_is_refused(tmp_path):
    repo, env = make_repo(tmp_path, {"README.md": "hello\n"})
    outside = tmp_path / "outside-key.txt"
    outside.write_text("OUTSIDE-SECRET\n")
    (repo / "link.txt").symlink_to(outside)
    _git(repo, env, "add", "link.txt")
    result = run_bundle(repo, env, DATE)
    assert_refused_cleanly(repo, result)


def test_tracked_symlink_inside_repo_is_refused(tmp_path):
    repo, env = make_repo(tmp_path, {"real.txt": "data\n"})
    (repo / "alias.txt").symlink_to("real.txt")
    _git(repo, env, "add", "alias.txt")
    result = run_bundle(repo, env, DATE)
    assert_refused_cleanly(repo, result)


def test_quote_filename_cannot_inject_shell(tmp_path):
    evil = "a';touch PWNED;echo '.txt"
    repo, env = make_repo(tmp_path, {evil: "payload file\n", "README.md": "hi\n"})
    result = run_bundle(repo, env, DATE)
    assert result.returncode == 0, result.stderr
    installer = repo / "dist-bundle" / f"megacook-install-{DATE}.sh"
    subprocess.run(["bash", "-n", str(installer)], check=True)
    dest = tmp_path / "extracted"
    subprocess.run(
        ["bash", str(installer), "--extract-only", str(dest)],
        cwd=tmp_path, env=env, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert (dest / evil).read_text() == "payload file\n"
    assert not (dest / "PWNED").exists()
    assert not (tmp_path / "PWNED").exists()
    assert not (repo / "PWNED").exists()


def test_quote_and_dollar_dirname_cannot_inject_shell(tmp_path):
    dirname = "d'$(touch PWNED2)"
    repo, env = make_repo(tmp_path, {f"{dirname}/f.txt": "inside\n"})
    result = run_bundle(repo, env, DATE)
    assert result.returncode == 0, result.stderr
    installer = repo / "dist-bundle" / f"megacook-install-{DATE}.sh"
    dest = tmp_path / "extracted"
    subprocess.run(
        ["bash", str(installer), "--extract-only", str(dest)],
        cwd=tmp_path, env=env, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert (dest / dirname / "f.txt").read_text() == "inside\n"
    assert not (dest / "PWNED2").exists()
    assert not (tmp_path / "PWNED2").exists()


@pytest.mark.parametrize("date", [
    "../evil",
    "/../../evil",
    "20270101/evil",
    "2027-01-01",
    "20270230",
    "20271301",
    "2027010",
    "202701011",
    "abcdefgh",
    "",
    "20270101 ",
])
def test_invalid_date_is_refused_and_writes_nothing(tmp_path, date):
    repo, env = make_repo(tmp_path, {"README.md": "hello\n"})
    result = run_bundle(repo, env, date)
    assert_refused_cleanly(repo, result)
    assert not (tmp_path / "evil.tar.gz").exists()
    assert not (repo / "evil.tar.gz").exists()


def test_extra_argv_is_refused(tmp_path):
    repo, env = make_repo(tmp_path, {"README.md": "hello\n"})
    result = run_bundle(repo, env, DATE, "extra")
    assert_refused_cleanly(repo, result)


def test_non_utf8_tracked_file_refused_before_writing(tmp_path):
    repo, env = make_repo(tmp_path, {
        "README.md": "hello\n",
        "img.png": b"\x89PNG\r\n\x1a\n\x00\xff\xfe binary \x80\x81\n",
    })
    result = run_bundle(repo, env, DATE)
    assert_refused_cleanly(repo, result)


def test_no_trailing_newline_refused_before_writing(tmp_path):
    repo, env = make_repo(tmp_path, {"data.txt": "no newline at eof"})
    result = run_bundle(repo, env, DATE)
    assert_refused_cleanly(repo, result)


def test_delimiter_collision_refused_before_writing(tmp_path):
    # README.md sorts after install.sh/scripts/...; use a name that sorts
    # first so its delimiter index is predictable only loosely: embed
    # several candidate delimiters as whole lines.
    body = "".join(f"MEGACOOK_FILE_{i:03d}_END\n" for i in range(8))
    repo, env = make_repo(tmp_path, {"aaa.txt": body})
    result = run_bundle(repo, env, DATE)
    assert_refused_cleanly(repo, result)


def test_deleted_tracked_file_refused_before_writing(tmp_path):
    repo, env = make_repo(tmp_path, {"gone.txt": "was here\n"})
    (repo / "gone.txt").unlink()
    result = run_bundle(repo, env, DATE)
    assert_refused_cleanly(repo, result)


def test_no_tracked_files_refused(tmp_path):
    repo, env = make_repo(tmp_path, {}, add=False)
    result = run_bundle(repo, env, DATE)
    assert_refused_cleanly(repo, result)


@pytest.mark.parametrize("name", ["bad\nname.txt", "bad\\name.txt", "bad\tname.txt"])
def test_unrepresentable_filename_refused(tmp_path, name):
    repo, env = make_repo(tmp_path, {"README.md": "hello\n"})
    (repo / name).write_text("x\n")
    _git(repo, env, "add", "--", name)
    result = run_bundle(repo, env, DATE)
    assert_refused_cleanly(repo, result)


def test_oversized_tracked_file_refused_before_writing(tmp_path):
    repo, env = make_repo(tmp_path, {"README.md": "hello\n"})
    big = repo / "big.txt"
    big.write_bytes(b"a" * MAX_FILE_BYTES + b"\n")
    _git(repo, env, "add", "big.txt")
    result = run_bundle(repo, env, DATE)
    assert_refused_cleanly(repo, result)


def test_refusal_leaves_existing_outputs_untouched(tmp_path):
    repo, env = make_repo(tmp_path, {"README.md": "hello\n"})
    out = repo / "dist-bundle"
    out.mkdir()
    sentinel = out / f"megacook-bundle-{DATE}.tar.gz"
    sentinel.write_bytes(b"previous bundle")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n")
    (repo / "link.txt").symlink_to(outside)
    _git(repo, env, "add", "link.txt")
    result = run_bundle(repo, env, DATE)
    assert result.returncode != 0
    assert sentinel.read_bytes() == b"previous bundle"
    assert outputs(repo) == [sentinel.name]


def test_dist_bundle_symlink_is_refused(tmp_path):
    repo, env = make_repo(tmp_path, {"README.md": "hello\n"})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (repo / "dist-bundle").symlink_to(elsewhere, target_is_directory=True)
    result = run_bundle(repo, env, DATE)
    assert result.returncode != 0
    assert list(elsewhere.iterdir()) == []
