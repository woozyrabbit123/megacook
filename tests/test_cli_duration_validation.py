"""CLI duration flags must fail closed at parse time (#329).

argparse ``type=float`` accepts ``nan``/``inf``/``1e999``/``1e308`` and
negatives.  Handed downstream those silently defeat the bound each flag
exists to enforce: a NaN/inf subprocess timeout never fires, an inf batch
``--max-wait-seconds`` deadline never exhausts, and an inf node heartbeat
interval crashes in ``time.sleep`` after registering.  Every duration flag
in ``megacook/cli.py`` must reject them as a usage error (exit 2) before
any registration, config load or worker start, while keeping the values
that already mean something (``0`` = default/no-wait where it did before,
fractional seconds, generous finite values) working.
"""
import json

import pytest

from megacook import cli

BAD = ["nan", "inf", "-inf", "1e999", "1e308", "-1", "604801"]


def _argv(flag, value, tmp_path):
    # "-inf" as a separate token is not a negative-number lookalike to
    # argparse, so it never reaches the type callable; use = form so the
    # validator itself is what rejects it.
    def opt(name):
        return [f"{name}={value}"] if value == "-inf" else [name, value]

    if flag == "--interval":
        return ["node", "join", "http://127.0.0.1:8787", *opt("--interval")]
    if flag == "--timeout-opencode":
        return ["opencode", "run", "prompt", *opt("--timeout")]
    if flag in ("--timeout-vibe", "--test-timeout"):
        name = "--timeout" if flag == "--timeout-vibe" else "--test-timeout"
        return ["vibe", "build", str(tmp_path), "--repo", str(tmp_path),
                *opt(name)]
    if flag == "--max-wait-seconds":
        inp = tmp_path / "in.jsonl"
        inp.write_text(json.dumps({"id": "1", "text": "hi"}) + "\n")
        prompt = tmp_path / "p.txt"
        prompt.write_text("{text}")
        return ["batch", "run", str(inp), "--prompt-file", str(prompt),
                "--out", str(tmp_path / "out.json"), "--dry-run",
                *opt("--max-wait-seconds")]
    raise AssertionError(flag)


@pytest.fixture(autouse=True)
def _no_side_effects(monkeypatch):
    """If parsing (wrongly) succeeds, handlers must not touch the world."""
    monkeypatch.setattr(cli, "_node_command", lambda args: 0)
    monkeypatch.setattr(cli, "_opencode", lambda cfg, args: 0)
    monkeypatch.setattr(cli, "load", lambda path=None: {})
    import megacook.vibe.cli as vibe_cli
    monkeypatch.setattr(vibe_cli, "vibe_command", lambda args: 0)


@pytest.mark.parametrize("flag", ["--interval", "--timeout-opencode",
                                  "--timeout-vibe", "--test-timeout",
                                  "--max-wait-seconds"])
@pytest.mark.parametrize("value", BAD)
def test_duration_flags_reject_nonfinite_negative_and_huge(flag, value,
                                                           tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(_argv(flag, value, tmp_path))
    assert exc.value.code == 2
    assert "seconds" in capsys.readouterr().err


@pytest.mark.parametrize("flag,value", [
    ("--interval", "0"),          # 0 already meant "use the default"
    ("--interval", "0.5"),
    ("--timeout-opencode", "0"),  # 0 already meant "use the default"
    ("--timeout-opencode", "12.5"),
    ("--timeout-vibe", "900"),
    ("--test-timeout", "0.5"),
    ("--max-wait-seconds", "0"),  # 0 already meant "no wait"
    ("--max-wait-seconds", "604800"),  # the cap itself is allowed
])
def test_duration_flags_keep_valid_values(flag, value, tmp_path):
    assert cli.main(_argv(flag, value, tmp_path)) == 0


@pytest.mark.parametrize("flag", ["--timeout-vibe", "--test-timeout"])
def test_vibe_timeouts_reject_zero(flag, tmp_path, capsys):
    # Unlike the flags above, 0 never meant "default" here: it expired the
    # worker/test instantly.  Reject it as a usage error instead.
    with pytest.raises(SystemExit) as exc:
        cli.main(_argv(flag, "0", tmp_path))
    assert exc.value.code == 2
    assert "seconds" in capsys.readouterr().err
