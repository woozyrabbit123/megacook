"""Unit tests for scripts/bench_local_llama.py (no GPU, no server started)."""
import importlib.util
import pathlib
import socket
import subprocess

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "bench_local_llama.py"


def _load():
    spec = importlib.util.spec_from_file_location("bench_local_llama", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prompts_are_deterministic_and_fixed_size():
    m = _load()
    a, b = m.make_prompts(), m.make_prompts()
    assert a == b
    assert len(a["short"]) == 2656
    assert a["long"].count("\nEntry ") == 189
    assert a["max_tokens"] == {"short": 256, "long": 64, "conc": 128}


def test_build_argv_overrides_base_flags_in_place():
    m = _load()
    argv = m.build_argv(8761, "/bin/llama-server", "/models/q.gguf", "/models/mm.gguf",
                        {"ubatch-size": "2048", "ctx-size": "98304", "parallel": "4"},
                        "--spec-type draft-mtp")
    assert argv[0] == "/bin/llama-server"
    assert argv[-2:] == ["--port", "8761"]
    for flag, val in (("--ubatch-size", "2048"), ("--ctx-size", "98304"),
                      ("--parallel", "4"), ("--spec-type", "draft-mtp"),
                      ("--model", "/models/q.gguf"), ("--mmproj", "/models/mm.gguf")):
        assert argv[argv.index(flag) + 1] == val
    assert argv.count("--ubatch-size") == 1 and argv.count("--parallel") == 1


def test_nvidia_raises_when_nvidia_smi_missing(monkeypatch):
    m = _load()

    def boom(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(m.subprocess, "run", boom)
    with pytest.raises(m.GpuUnavailable) as ei:
        m.nvidia()
    assert "nvidia-smi" in str(ei.value)


def test_nvidia_raises_on_bad_exit_or_na_and_returns_value(monkeypatch):
    m = _load()
    monkeypatch.setattr(
        m.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 9, "", "Failed to initialize NVML"))
    with pytest.raises(m.GpuUnavailable):
        m.nvidia()
    monkeypatch.setattr(
        m.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, "[N/A]\n", ""))
    with pytest.raises(m.GpuUnavailable):
        m.nvidia()
    monkeypatch.setattr(
        m.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, "9877\n", ""))
    assert m.nvidia() == "9877"


def test_port_status_reports_busy_then_free():
    m = _load()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        busy = m.port_status(port)
        assert busy and "listening" in busy
    assert m.port_status(port) is None


def test_classify_start_failure_distinguishes_oom(tmp_path):
    m = _load()
    log = tmp_path / "srv.log"
    log.write_text("ggml_init_cublas: found 1 CUDA devices\nCUDA error: out of memory\n")
    err = m.classify_start_failure(1, m.log_tail(str(log)))
    assert err.startswith("oom:") and "rc=1" in err
    log.write_text("model loaded\n")
    assert m.classify_start_failure(1, m.log_tail(str(log))) == "process exited rc=1"


def test_wait_health_reports_oom_from_log(tmp_path):
    m = _load()
    log = tmp_path / "srv.log"
    log.write_text("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 432 MiB\n"
                   "CUDA error: out of memory\n")

    class DeadProc:
        returncode = 1

        def poll(self):
            return 1

    ok, _elapsed, err = m.wait_health(0, DeadProc(), deadline=5, logpath=str(log))
    assert not ok
    assert err.startswith("oom:")


def test_main_refuses_without_gpu_or_when_port_busy(tmp_path, monkeypatch, capsys):
    m = _load()
    out = tmp_path / "rows.jsonl"
    argv = ["bench_local_llama.py", "--name", "t", "--port", "8761", "--out", str(out)]

    def no_gpu(*a, **k):
        raise m.GpuUnavailable("nvidia-smi could not be run")

    monkeypatch.setattr(m, "nvidia", no_gpu)
    monkeypatch.setattr(m.sys, "argv", argv)
    assert m.main() == 2
    assert "no usable NVIDIA GPU" in capsys.readouterr().err
    assert not out.exists()

    monkeypatch.setattr(m, "nvidia", lambda *a, **k: "100")
    monkeypatch.setattr(
        m, "port_status",
        lambda port, *a, **k: f"something is already listening on 127.0.0.1:{port}")
    launched = []
    monkeypatch.setattr(m.subprocess, "Popen", lambda *a, **k: launched.append(1))
    assert m.main() == 2
    assert "not free" in capsys.readouterr().err
    assert not launched and not out.exists()
