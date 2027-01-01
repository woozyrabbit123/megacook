"""`megacook <cmd> --help` must reach the real subcommand parser, not the wrapper stub."""
import pytest

from megacook import cli


@pytest.mark.parametrize("argv,needle", [
    (["selfbuild", "--help"], "usage: megacook selfbuild"),
    (["selfbuild", "-h"], "usage: megacook selfbuild"),
    (["consult", "--help"], "Ask 2-3 browser chatbot seats"),
    (["remote-queue", "--help"], "usage: megacook remote-queue"),
])
def test_wrapper_subcommand_help_reaches_real_parser(argv, needle, capsys):
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert needle in out
    assert "(try: megacook" not in out


@pytest.mark.parametrize("cmd,needle", [
    ("selfbuild", "usage: megacook selfbuild"),
    ("consult", "Ask 2-3 browser chatbot seats"),
    ("remote-queue", "Shared lease-based megacook job queue"),
])
def test_wrapper_subcommand_no_args_prints_usage_and_exits_2(cmd, needle, capsys):
    assert cli.main([cmd]) == 2
    assert needle in capsys.readouterr().out
