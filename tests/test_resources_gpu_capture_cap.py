"""GPU probe capture must be capped *while* reading, not after.

``capture_output=True`` buffers a lying/compromised ``nvidia-smi``'s whole
stdout *and* stderr in memory before any length check runs, so the
post-hoc ``MAX_PROBE_OUTPUT_CHARS`` check in ``_probe_stdout`` cannot stop
an OOM during install/doctor.  The real (non-injected) probe path must
stream with a hard cap, discard stderr, kill the child on overflow or
timeout, and fail closed (no GPU) in every bad case.
"""
import os
import stat
import sys
import time

from megacook import resources


def _script(tmp_path, body):
    path = tmp_path / "nvidia-smi"
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _probe(path, **kwargs):
    return resources.probe_nvidia(which=lambda name: path, **kwargs)


def test_real_probe_normal_output_still_works(tmp_path):
    smi = _script(tmp_path, "print('NVIDIA GeForce RTX 3060, 12288')")
    assert _probe(smi) == [{"vendor": "nvidia", "name": "NVIDIA GeForce RTX 3060",
                             "vram_mb": 12288, "vram_source": "dedicated"}]


def test_stdout_flood_is_killed_at_cap_not_buffered(tmp_path):
    # Floods far past the cap, then sleeps: a buffering capture waits for
    # the full timeout (and holds every byte); a capped reader kills the
    # child as soon as the cap is crossed.
    smi = _script(tmp_path,
                  "import sys, time\n"
                  "sys.stdout.write('G' * (8 * 1024 * 1024))\n"
                  "sys.stdout.flush()\n"
                  "time.sleep(30)\n")
    start = time.monotonic()
    assert _probe(smi, timeout=10) == []
    assert time.monotonic() - start < 5


def test_stderr_flood_does_not_block_or_buffer(tmp_path):
    smi = _script(tmp_path,
                  "import sys\n"
                  "sys.stderr.write('E' * (8 * 1024 * 1024))\n"
                  "print('NVIDIA A, 8192')\n")
    start = time.monotonic()
    gpus = _probe(smi, timeout=10)
    assert [g["vram_mb"] for g in gpus] == [8192]
    assert time.monotonic() - start < 5


def test_slow_probe_times_out_and_is_killed(tmp_path):
    smi = _script(tmp_path, "import time\ntime.sleep(30)\n")
    start = time.monotonic()
    assert _probe(smi, timeout=0.5) == []
    assert time.monotonic() - start < 5


def test_nonzero_exit_is_no_gpu(tmp_path):
    smi = _script(tmp_path, "print('NVIDIA A, 8192')\nraise SystemExit(9)\n")
    assert _probe(smi) == []


def test_missing_binary_is_no_gpu(tmp_path):
    assert _probe(str(tmp_path / "no-such-smi")) == []


def test_bounded_probe_exact_cap_and_over_cap(tmp_path):
    ok = _script(tmp_path,
                 "import sys\nsys.stdout.write('x' * %d)\n"
                 % resources.MAX_PROBE_OUTPUT_CHARS)
    assert resources._bounded_probe([ok], timeout=10) == \
        "x" * resources.MAX_PROBE_OUTPUT_CHARS
    over = _script(tmp_path,
                   "import sys\nsys.stdout.write('x' * %d)\n"
                   % (resources.MAX_PROBE_OUTPUT_CHARS + 1))
    assert resources._bounded_probe([over], timeout=10) is None


def test_bounded_probe_non_utf8_fails_closed(tmp_path):
    smi = _script(tmp_path,
                  "import sys\nsys.stdout.buffer.write(b'GPU \\xff, 1024\\n')\n")
    assert resources._bounded_probe([smi], timeout=10) is None


def test_apple_probe_uses_bounded_capture(monkeypatch, tmp_path):
    # probe_apple has no `which` injection; point PATH at a fake sysctl
    # that floods stdout then sleeps.  Bounded capture kills it at the
    # cap instead of buffering until the timeout.
    sysctl = tmp_path / "sysctl"
    sysctl.write_text(
        f"#!{sys.executable}\n"
        "import sys, time\n"
        "sys.stdout.write('Apple ' + 'x' * (8 * 1024 * 1024))\n"
        "sys.stdout.flush()\n"
        "time.sleep(30)\n", encoding="utf-8")
    sysctl.chmod(sysctl.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(tmp_path))
    start = time.monotonic()
    assert resources.probe_apple("arm64", timeout=10) == []
    assert time.monotonic() - start < 5
    assert os.environ["PATH"] == str(tmp_path)


def test_installer_default_detect_uses_bounded_capture(tmp_path):
    from megacook import provision
    installer = provision.Installer(src=tmp_path, home=tmp_path / "home",
                                    env={"HOME": str(tmp_path)})
    # bounded_run = resources' capped streaming capture, not capture_output.
    assert installer._detect_kwargs()["run"] is resources.bounded_run
    fake = object()
    injected = provision.Installer(src=tmp_path, home=tmp_path / "home",
                                   env={"HOME": str(tmp_path)}, run=fake)
    assert injected._detect_kwargs()["run"] is fake
