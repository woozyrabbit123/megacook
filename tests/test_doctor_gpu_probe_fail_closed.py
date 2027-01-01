"""Doctor GPU probe must fail closed on forged/unbounded tool output.

``nvidia-smi`` is found on PATH and its stdout (plus the /proc driver
string) flows into the human report, the JSON report and the £0 local-model
tier sizing.  A planted or broken tool must not be able to inject terminal
escapes into the report, balloon it without bound, or crash doctor (or
inflate the VRAM tier) with non-finite / absurd memory values.  Doctor is
the read-only diagnosis a user trusts before enabling anything, so its
probe output is untrusted input.
"""
import pytest

from megacook import doctor


class _Result:
    def __init__(self, stdout, returncode=0):
        self.stdout = stdout
        self.returncode = returncode


def _probe(stdout):
    return doctor.probe_gpu(
        which=lambda name: "/usr/bin/nvidia-smi",
        run=lambda cmd, **kw: _Result(stdout),
        exists=lambda p: False,
    )


def _assert_no_controls(text):
    assert all(ord(c) >= 0x20 and ord(c) != 0x7F for c in text), repr(text)


# -- terminal-escape / control injection ------------------------------------

@pytest.mark.parametrize("stdout", [
    "\x1b[31mEVIL GPU\x1b[0m, 8192, 595.11\n",
    "GPU\x1b]8;;https://example.invalid\x07click\x1b]8;;\x07, 8192, 595.11\n",
    "GPU\x00\x07\x08\x0b\x0c\x7f, 8192, 595.11\n",
    "GPU\u202eevil\u2066, 8192, 595.11\n",          # bidi overrides
    "GPU\ud800, 8192, 595.11\n",                    # lone surrogate
    "Real GPU, 8192, 595.11\x1b[2J\n",              # escape in driver field
    "Real GPU, 8192, 595.11\rEVIL\n",
])
def test_forged_device_fields_never_reach_report_with_controls(stdout):
    gpu = _probe(stdout)
    for dev in gpu.get("devices") or []:
        for value in dev.values():
            _assert_no_controls(str(value))
    row = doctor._gpu_row(gpu)
    _assert_no_controls(row["detail"])


def test_clean_device_row_still_parsed_exactly():
    gpu = _probe("NVIDIA GeForce RTX 3060, 12288, 595.11\n")
    assert gpu["available"] is True
    assert gpu["devices"] == [
        {"name": "NVIDIA GeForce RTX 3060", "memory": "12288", "driver": "595.11"}]


# -- bounds ------------------------------------------------------------------

def test_huge_stdout_fails_closed_not_ballooned():
    gpu = _probe("GPU, 8192, 595.11\n" * 100_000)
    assert gpu["available"] is False
    assert not gpu.get("devices")


def test_too_many_devices_fails_closed():
    gpu = _probe("GPU, 8192, 595.11\n" * 500)
    assert gpu["available"] is False
    assert not gpu.get("devices")


def test_overlong_fields_are_not_carried_into_report():
    gpu = _probe("A" * 100_000 + ", 8192, " + "9" * 100_000 + "\n")
    assert gpu["available"] is False
    assert not gpu.get("devices")


@pytest.mark.parametrize("stdout", [
    "GPU, 8192\n",                       # missing column
    "GPU, 8192, 595.11, extra\n",        # extra column
    ", 8192, 595.11\n",                  # empty name
    "GPU, not-a-number, 595.11\n",       # memory not numeric
    "GPU, -8192, 595.11\n",              # negative memory
    "GPU, 1e999, 595.11\n",              # non-finite memory
    "GPU, 99999999999999999999, 595.11\n",  # absurd memory
    "GPU, 8192, \n",                     # empty driver
])
def test_malformed_device_rows_are_refused(stdout):
    gpu = _probe(stdout)
    assert gpu["available"] is False
    assert not gpu.get("devices")


def test_one_malformed_row_does_not_hide_a_clean_device():
    gpu = _probe("EVIL\x1b[31m, 8192, 595.11\nReal GPU, 8192, 595.11\n")
    assert gpu["available"] is True
    assert [d["name"] for d in gpu["devices"]] == ["Real GPU"]


@pytest.mark.parametrize("stdout", [b"GPU, 8192, 595.11\n", None, 12345])
def test_non_text_stdout_fails_closed_without_raising(stdout):
    gpu = _probe(stdout)
    assert gpu["available"] is False
    assert not gpu.get("devices")


# -- VRAM sizing: never crash, never inflate the tier ------------------------

@pytest.mark.parametrize("memory", [
    "1e999", "inf", "-inf", "nan", "-5", "0", "999999999999999999999",
    "8_192", "+8192", "8192.9", "0x2000", "", "  ", None, True, False,
    float("inf"), float("nan"), -8192, 0, 10 ** 30,
])
def test_absurd_vram_is_unknown_not_a_tier(memory):
    gpu = {"available": True, "devices": [{"name": "GPU", "memory": memory}]}
    assert doctor._gpu_vram_mb(gpu) is None
    local = doctor._local_model_for_gpu(gpu)
    assert local["recommended"] is False
    assert local["tier"] is None
    assert local["vram_mb"] is None


@pytest.mark.parametrize("memory,expected", [
    ("8192", 8192), (" 8192 ", 8192), (8192, 8192), (8192.0, 8192),
    ("2048", 2048), ("24576", 24576),
])
def test_plausible_vram_still_sizes_tier(memory, expected):
    gpu = {"available": True, "devices": [{"name": "GPU", "memory": memory}]}
    assert doctor._gpu_vram_mb(gpu) == expected


@pytest.mark.parametrize("gpu", [
    {"available": True, "devices": "GPU"},
    {"available": True, "devices": [None, "x", 42]},
    {"available": True, "devices": None},
    {"available": True},
    {},
])
def test_malformed_gpu_shape_never_raises(gpu):
    assert doctor._gpu_vram_mb(gpu) is None
    assert doctor._local_model_for_gpu(gpu)["recommended"] is False


# -- /proc driver fallback ----------------------------------------------------

def test_proc_driver_string_is_sanitised_and_bounded():
    gpu = doctor.probe_gpu(
        which=lambda name: None, run=None,
        exists=lambda p: p == doctor._NVIDIA_PROC,
        read_text=lambda p, **kw: "\x1b[31mNVRM\x1b[0m " + "A" * 100_000 + "\nsecond\n")
    assert gpu["available"] is True
    _assert_no_controls(gpu["driver"])
    assert len(gpu["driver"]) <= 120


@pytest.mark.parametrize("text", [b"NVRM 595.11\n", None, 12345])
def test_proc_non_text_driver_never_raises(text):
    gpu = doctor.probe_gpu(
        which=lambda name: None, run=None,
        exists=lambda p: p == doctor._NVIDIA_PROC,
        read_text=lambda p, **kw: text)
    assert isinstance(gpu, dict)
    if gpu.get("driver"):
        _assert_no_controls(str(gpu["driver"]))


def test_probe_never_raises_when_exists_blows_up():
    def boom(path):
        raise RuntimeError("planted")

    gpu = doctor.probe_gpu(which=lambda name: None, run=None, exists=boom)
    assert gpu["available"] is False
