"""zc private-key files: planted links and loose permissions fail closed (#339).

The Ed25519 seed at ``<keydir>/<bot>.ed25519`` is documented 0600, but the
write used a predictable ``<path>.tmp.<pid>`` temp with no O_EXCL/O_NOFOLLOW
and chmodded only after writing the seed, the key dir was never tightened,
and ``_load_private`` happily used a symlinked or 0644 world-readable seed.
"""
import base64
import json
import os
import stat
import threading

import pytest

from megacook import zc

SEED = bytes.fromhex("11" * 32)


@pytest.fixture
def umask_022():
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


@pytest.fixture
def keyenv(tmp_path, monkeypatch):
    keydir = tmp_path / "zckeys"
    monkeypatch.setenv("ZC_KEY_DIR", str(keydir))
    monkeypatch.setenv("ZC_DIR", str(tmp_path / "coord"))
    monkeypatch.delenv("ZC_BOT", raising=False)
    monkeypatch.delenv("ZC_WHO", raising=False)
    return tmp_path / "coord", keydir


def mode_of(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


def plant_tmp_symlink(path, victim):
    victim.write_text("important\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    os.symlink(victim, f"{path}.tmp.{os.getpid()}")


# ---------------------------------------------------------------- write path

def test_private_write_ignores_planted_temp_symlink(tmp_path, umask_022):
    keydir = tmp_path / "keys"
    keydir.mkdir()
    path = keydir / "atlas.ed25519"
    victim = tmp_path / "victim.txt"
    plant_tmp_symlink(path, victim)

    zc._write_private_path(str(path), SEED)

    assert victim.read_text(encoding="utf-8") == "important\n"
    assert mode_of(victim) == 0o644
    assert not path.is_symlink()
    assert stat.S_ISREG(os.lstat(path).st_mode)
    assert os.lstat(path).st_nlink == 1
    assert mode_of(path) == 0o600
    assert path.read_text(encoding="ascii") == SEED.hex() + "\n"


def test_private_write_ignores_planted_temp_hardlink_and_loose_file(tmp_path, umask_022):
    keydir = tmp_path / "keys"
    keydir.mkdir()
    path = keydir / "atlas.ed25519"
    victim = tmp_path / "victim.txt"
    victim.write_text("important\n", encoding="utf-8")
    os.link(victim, f"{path}.tmp.{os.getpid()}")

    zc._write_private_path(str(path), SEED)

    assert victim.read_text(encoding="utf-8") == "important\n"
    assert os.lstat(path).st_nlink == 1
    assert mode_of(path) == 0o600

    # A pre-existing loose regular file at the predictable temp name must not
    # be truncated into service holding the seed world-readable.
    path2 = keydir / "bigz.ed25519"
    planted = tmp_path / "keys" / f"bigz.ed25519.tmp.{os.getpid()}"
    planted.write_text("planted\n", encoding="utf-8")
    os.chmod(planted, 0o644)
    zc._write_private_path(str(path2), SEED)
    assert planted.read_text(encoding="utf-8") == "planted\n"
    assert mode_of(path2) == 0o600
    assert path2.read_text(encoding="ascii") == SEED.hex() + "\n"


def test_private_write_tightens_loose_key_dir(tmp_path, umask_022):
    keydir = tmp_path / "keys"
    keydir.mkdir()
    os.chmod(keydir, 0o755)
    path = keydir / "atlas.ed25519"

    zc._write_private_path(str(path), SEED)

    assert mode_of(keydir) == 0o700
    assert mode_of(path) == 0o600


def test_private_write_refuses_symlinked_key_dir(tmp_path, umask_022):
    real = tmp_path / "real-keys"
    real.mkdir()
    os.chmod(real, 0o755)
    link = tmp_path / "keys"
    os.symlink(real, link)

    with pytest.raises(zc.Usage):
        zc._write_private_path(str(link / "atlas.ed25519"), SEED)

    assert list(real.iterdir()) == []
    assert mode_of(real) == 0o755  # not chmodded through the link


def test_pub_write_ignores_planted_temp_symlink(tmp_path, umask_022):
    keys = tmp_path / "coord" / "keys"
    keys.mkdir(parents=True)
    path = keys / "atlas.pub"
    victim = tmp_path / "victim.txt"
    plant_tmp_symlink(path, victim)

    zc._write_pub(str(path), b"\x01" * 32)

    assert victim.read_text(encoding="utf-8") == "important\n"
    assert mode_of(victim) == 0o644
    assert not path.is_symlink()
    assert mode_of(path) == 0o644  # public: other bots must still read it
    assert base64.b64decode(path.read_text(encoding="ascii")) == b"\x01" * 32


# ---------------------------------------------------------------- load path

def _write_key(keydir, mode=0o600):
    keydir.mkdir(parents=True, exist_ok=True)
    priv = keydir / "atlas.ed25519"
    priv.write_text(SEED.hex() + "\n", encoding="ascii")
    os.chmod(priv, mode)
    return priv


def test_load_private_accepts_owner_only_key(keyenv):
    _d, keydir = keyenv
    _write_key(keydir, 0o600)
    assert zc._load_private("atlas") == SEED
    os.chmod(keydir / "atlas.ed25519", 0o400)
    assert zc._load_private("atlas") == SEED


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o660])
def test_load_private_refuses_group_or_world_accessible_key(keyenv, mode):
    _d, keydir = keyenv
    _write_key(keydir, mode)
    assert zc._load_private("atlas") is None


def test_load_private_refuses_symlink_and_hardlink(keyenv, tmp_path):
    _d, keydir = keyenv
    priv = _write_key(keydir, 0o600)
    elsewhere = tmp_path / "elsewhere.ed25519"
    elsewhere.write_text(SEED.hex() + "\n", encoding="ascii")
    os.chmod(elsewhere, 0o600)

    priv.unlink()
    os.symlink(elsewhere, priv)
    assert zc._load_private("atlas") is None

    priv.unlink()
    os.link(elsewhere, priv)
    assert os.lstat(priv).st_nlink == 2
    assert zc._load_private("atlas") is None


def test_load_private_refuses_fifo_without_hanging(keyenv):
    _d, keydir = keyenv
    keydir.mkdir(parents=True)
    os.mkfifo(keydir / "atlas.ed25519")
    result = {}
    t = threading.Thread(
        target=lambda: result.setdefault("seed", zc._load_private("atlas")),
        daemon=True)
    t.start()
    t.join(timeout=5)
    assert not t.is_alive(), "_load_private blocked on a FIFO"
    assert result.get("seed") is None


# ---------------------------------------------------------------- end to end

def test_keygen_with_loose_dir_and_planted_temp_then_signs(keyenv, tmp_path, umask_022):
    d, keydir = keyenv
    keydir.mkdir(parents=True)
    os.chmod(keydir, 0o755)
    victim = tmp_path / "victim.txt"
    plant_tmp_symlink(keydir / "atlas.ed25519", victim)

    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0

    assert victim.read_text(encoding="utf-8") == "important\n"
    assert mode_of(keydir) == 0o700
    priv = keydir / "atlas.ed25519"
    assert not priv.is_symlink() and mode_of(priv) == 0o600
    # The freshly generated key still signs and verifies.
    assert zc.main(["--dir", str(d), "--bot", "atlas", "event", "signed hello"]) == 0
    ev = [json.loads(x) for x in (d / "timeline.jsonl").read_text().splitlines() if x.strip()][-1]
    assert zc._verify_entry(str(d), ev) == "signed-ok"


def test_loose_private_key_is_refused_for_signing(keyenv, umask_022):
    d, keydir = keyenv
    assert zc.main(["--dir", str(d), "keygen", "atlas"]) == 0
    os.chmod(keydir / "atlas.ed25519", 0o644)
    assert zc.main(["--dir", str(d), "--bot", "atlas", "event", "loose key"]) == 12


def test_rotate_refuses_to_retire_symlinked_old_key(keyenv, tmp_path, umask_022):
    d, keydir = keyenv
    assert zc.main(["--dir", str(d), "keygen", "sentinel"]) == 0
    priv = keydir / "sentinel.ed25519"
    old_seed = bytes.fromhex(priv.read_text(encoding="ascii").strip())
    old_fp = zc._fingerprint(zc.ed_public(old_seed))
    new_seed = bytes.fromhex("22" * 32)
    new_pub = zc.ed_public(new_seed)
    new_fp = zc._fingerprint(new_pub)
    sig = zc._pub_b64(zc.ed_sign(
        old_seed, zc._rotation_message("sentinel", old_fp, new_fp).encode("utf-8")))

    victim = tmp_path / "victim.txt"
    victim.write_text("important\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    priv.unlink()
    os.symlink(victim, priv)

    rc = zc.main(["--dir", str(d), "rotate-key", "sentinel",
                  "--new-pub", new_pub.hex(), "--sig", sig])

    assert rc == 12
    assert victim.read_text(encoding="utf-8") == "important\n"
    assert mode_of(victim) == 0o644
    board = json.loads((d / "board.json").read_text(encoding="utf-8"))
    assert board["keys"]["sentinel"]["fingerprint"] == old_fp
