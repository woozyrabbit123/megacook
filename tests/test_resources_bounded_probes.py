"""Resource probes must fail closed on unbounded input.

``read_text`` feeds /proc, /sys cgroup files and the config template;
``probe_nvidia``/``probe_apple`` parse captured subprocess output.  A
planted huge file (bind mount, symlink target), a FIFO, or a lying /
compromised probe binary emitting megabytes must not be read whole into
memory or turned into an unbounded GPU list during install/doctor.
"""
import os
from types import SimpleNamespace


from megacook import resources


def fake_run(stdout, returncode=0):
    def run(args, **kwargs):
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")
    return run


# -- read_text --------------------------------------------------------------

def test_read_text_reads_small_file(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal: 1024 kB\n", encoding="utf-8")
    assert resources.read_text(p) == "MemTotal: 1024 kB\n"


def test_read_text_missing_is_none(tmp_path):
    assert resources.read_text(tmp_path / "missing") is None


def test_read_text_oversize_file_is_none_not_whole_read(tmp_path):
    p = tmp_path / "huge"
    p.write_bytes(b"x" * (resources.MAX_PROBE_BYTES + 1))
    assert resources.read_text(p) is None


def test_read_text_at_cap_is_read(tmp_path):
    p = tmp_path / "exact"
    p.write_bytes(b"y" * resources.MAX_PROBE_BYTES)
    assert resources.read_text(p) == "y" * resources.MAX_PROBE_BYTES


def test_read_text_fifo_is_none_not_blocking(tmp_path):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    assert resources.read_text(fifo) is None


def test_read_text_directory_is_none(tmp_path):
    assert resources.read_text(tmp_path) is None


def test_read_text_non_utf8_replaced(tmp_path):
    p = tmp_path / "bin"
    p.write_bytes(b"a\xffb")
    assert resources.read_text(p) == "a\ufffdb"


# -- probe output bounds ------------------------------------------------------

def test_probe_nvidia_oversize_stdout_is_no_gpu():
    out = ("GPU, 1024\n" * (resources.MAX_GPU_DEVICES + 1))
    assert resources.probe_nvidia(which=lambda n: "/usr/bin/nvidia-smi",
                                  run=fake_run(out)) == []


def test_probe_nvidia_huge_single_line_is_no_gpu():
    out = "G" * (resources.MAX_PROBE_OUTPUT_CHARS + 1) + ", 1024\n"
    assert resources.probe_nvidia(which=lambda n: "/usr/bin/nvidia-smi",
                                  run=fake_run(out)) == []


def test_probe_nvidia_non_text_stdout_is_no_gpu():
    for out in (b"GPU, 1024\n", None, 42):
        assert resources.probe_nvidia(which=lambda n: "/usr/bin/nvidia-smi",
                                      run=fake_run(out)) == []


def test_probe_nvidia_absurd_name_is_no_gpu():
    out = "G" * 257 + ", 1024\n"
    assert resources.probe_nvidia(which=lambda n: "/usr/bin/nvidia-smi",
                                  run=fake_run(out)) == []


def test_probe_nvidia_reasonable_multi_gpu_still_works():
    out = "NVIDIA A, 8192\nNVIDIA B, 16384\n"
    gpus = resources.probe_nvidia(which=lambda n: "/usr/bin/nvidia-smi",
                                  run=fake_run(out))
    assert [g["vram_mb"] for g in gpus] == [8192, 16384]


def test_probe_apple_oversize_brand_is_no_gpu():
    out = "Apple " + "x" * resources.MAX_PROBE_OUTPUT_CHARS
    assert resources.probe_apple("arm64", run=fake_run(out)) == []


def test_probe_apple_non_text_stdout_is_no_gpu():
    for out in (b"Apple M2\n", None, 42):
        assert resources.probe_apple("arm64", run=fake_run(out)) == []


def test_probe_apple_normal_brand_still_works():
    assert resources.probe_apple("arm64", run=fake_run("Apple M2\n"))[0]["name"] == "Apple M2"
