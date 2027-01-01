"""open_private_lock must never follow a planted link to another file.

The lock paths live in the state directory. If something plants a symlink
(or hardlink/FIFO) at a lock path, opening it must fail closed instead of
fchmod-ing the target to 0600 and handing callers a flock on a file that
is not the lock file they think it is.
"""
import os
import stat

import pytest

from megacook.private_fs import atomic_write_text, open_private_lock


def mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def test_lock_symlink_to_existing_file_refused_target_untouched(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    lock = tmp_path / "service.lock"
    lock.symlink_to(victim)

    with pytest.raises(OSError):
        open_private_lock(lock)

    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert mode(victim) == 0o644
    assert lock.is_symlink()


def test_lock_dangling_symlink_refused_target_not_created(tmp_path):
    target = tmp_path / "elsewhere" / "created.lock"
    target.parent.mkdir()
    lock = tmp_path / "service.lock"
    lock.symlink_to(target)

    with pytest.raises(OSError):
        open_private_lock(lock)

    assert not target.exists()
    assert lock.is_symlink()


def test_lock_hardlink_refused_other_name_untouched(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    lock = tmp_path / "service.lock"
    os.link(victim, lock)

    with pytest.raises(OSError):
        open_private_lock(lock)

    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert mode(victim) == 0o644


def test_lock_fifo_refused(tmp_path):
    lock = tmp_path / "service.lock"
    os.mkfifo(lock, 0o644)
    os.chmod(lock, 0o644)

    with pytest.raises(OSError):
        open_private_lock(lock)

    assert stat.S_ISFIFO(os.stat(lock).st_mode)
    assert mode(lock) == 0o644


def test_lock_created_private_and_reopenable(tmp_path):
    lock = tmp_path / "nested" / "service.lock"
    with open_private_lock(lock) as fh:
        fh.write("x")
    assert mode(lock) == 0o600
    with open_private_lock(lock) as fh:
        fh.seek(0)
        assert fh.read() == "x"
    assert mode(lock) == 0o600


def test_lock_existing_wide_regular_file_tightened(tmp_path):
    lock = tmp_path / "service.lock"
    lock.write_text("", encoding="utf-8")
    os.chmod(lock, 0o666)
    with open_private_lock(lock):
        pass
    assert mode(lock) == 0o600


def test_atomic_write_replaces_symlink_not_target(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    dest = tmp_path / "state.json"
    dest.symlink_to(victim)

    atomic_write_text(dest, "new\n")

    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert mode(victim) == 0o644
    assert not dest.is_symlink()
    assert dest.read_text(encoding="utf-8") == "new\n"
    assert mode(dest) == 0o600
