"""`megacook cli-reference list|check`: command inventory + docs drift check.

The inventory is derived from the live argparse tree (never a hand-kept
list), and `check` compares it against docs/cli-reference.md so a command
added without docs -- or docs naming a command that no longer exists --
fails loudly instead of drifting silently.
"""
import json
from pathlib import Path

from megacook import cli

ROOT = Path(__file__).resolve().parent.parent


def _paths(inventory):
    return {" ".join(row["path"]) for row in inventory}


def test_inventory_covers_nested_and_passthrough_commands():
    inventory = cli.command_inventory()
    paths = _paths(inventory)
    for expected in ("router", "batch run", "batch cancel", "opencode requeue",
                     "vibe build", "node join", "node leave", "freekeys",
                     "remote-queue", "consult", "selfbuild",
                     "cli-reference list", "cli-reference check"):
        assert expected in paths, expected
    by_path = {" ".join(r["path"]): r for r in inventory}
    # Passthrough wrappers delegate to their own parsers; flagged as such.
    assert by_path["remote-queue"]["passthrough"] is True
    assert by_path["batch run"]["passthrough"] is False
    assert by_path["batch run"]["leaf"] is True
    assert by_path["batch"]["leaf"] is False
    # Arguments are inventoried, not just names.
    run_args = {a["name"] for a in by_path["batch run"]["arguments"]}
    assert {"input", "--prompt-file", "--out", "--max-calls"} <= run_args
    assert all(r["help"] for r in inventory if r["leaf"])


def test_check_reports_missing_and_unknown(tmp_path):
    doc = tmp_path / "cli-reference.md"
    doc.write_text(
        "# CLI\n\n"
        "## megacook router\n\n`megacook stats` and `megacook enable-provider zai`.\n\n"
        "```bash\nmegacook --config /etc/megacook.toml health\n"
        "megacook batch run in.jsonl --out out.jsonl\n```\n\n"
        "## megacook frobnicate\n\n`megacook opencode bogus` does not exist.\n",
        encoding="utf-8")
    report = cli.check_cli_reference(doc)
    assert report["ok"] is False
    assert "router" not in report["missing"]
    assert "stats" not in report["missing"]
    assert "health" not in report["missing"]  # --config value is not a command
    assert "batch run" not in report["missing"]
    assert "enable-provider" not in report["missing"]  # zai is an argument
    assert "freekeys" in report["missing"]
    assert "batch cancel" in report["missing"]
    assert report["unknown"] == ["frobnicate", "opencode bogus"]


def test_check_passes_when_every_leaf_is_documented(tmp_path):
    leaves = sorted(" ".join(r["path"]) for r in cli.command_inventory()
                    if r["leaf"])
    doc = tmp_path / "cli-reference.md"
    doc.write_text("\n".join(f"## megacook {leaf}\n" for leaf in leaves),
                   encoding="utf-8")
    report = cli.check_cli_reference(doc)
    assert report == {"ok": True, "path": str(doc), "missing": [],
                      "unknown": [], "documented": leaves}


def test_real_docs_drift_is_exactly_the_known_gap():
    """Pin current drift: fixing the docs must update this pin, and any new
    undocumented command (or stale documented one) breaks it immediately."""
    report = cli.check_cli_reference(ROOT / "docs" / "cli-reference.md")
    assert report["unknown"] == []
    assert report["missing"] == [
        "ask", "cli-reference check", "cli-reference list",
        "freekeys", "node join", "node leave"]


def test_cli_list_and_check_exit_codes(tmp_path, capsys):
    assert cli.main(["cli-reference", "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert "batch run" in _paths(listed["commands"])

    assert cli.main(["cli-reference", "list"]) == 0
    assert "megacook batch run" in capsys.readouterr().out

    doc = tmp_path / "ref.md"
    doc.write_text("## megacook router\n", encoding="utf-8")
    assert cli.main(["cli-reference", "check", "--path", str(doc),
                     "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and "freekeys" in report["missing"]

    leaves = sorted(" ".join(r["path"]) for r in cli.command_inventory()
                    if r["leaf"])
    doc.write_text("\n".join(f"`megacook {leaf}`" for leaf in leaves),
                   encoding="utf-8")
    assert cli.main(["cli-reference", "check", "--path", str(doc)]) == 0
    assert "no drift" in capsys.readouterr().out

    # Unreadable reference: usage error, not a drift verdict.
    assert cli.main(["cli-reference", "check", "--path",
                     str(tmp_path / "nope.md")]) == 2
    assert "cannot read" in capsys.readouterr().err
    assert cli.main(["cli-reference", "check", "--path",
                     str(tmp_path)]) == 2  # a directory
    capsys.readouterr()
    doc.write_bytes(b"\xff\xfe not utf-8")
    assert cli.main(["cli-reference", "check", "--path", str(doc)]) == 2
    capsys.readouterr()


def test_heading_sibling_list_documents_each_named_command(tmp_path):
    doc = tmp_path / "ref.md"
    doc.write_text("## megacook opencode submit, status and requeue\n",
                   encoding="utf-8")
    report = cli.check_cli_reference(doc)
    for name in ("opencode submit", "opencode status", "opencode requeue"):
        assert name in report["documented"]
    assert "opencode run" in report["missing"]


def test_check_refuses_fifo_and_oversized_reference(tmp_path, capsys):
    import os
    fifo = tmp_path / "ref.md"
    os.mkfifo(fifo)  # must not hang the check
    assert cli.main(["cli-reference", "check", "--path", str(fifo)]) == 2
    assert "cannot read" in capsys.readouterr().err
    big = tmp_path / "big.md"
    big.write_bytes(b"# megacook doctor\n" + b"x" * 2_000_001)
    assert cli.main(["cli-reference", "check", "--path", str(big)]) == 2
    capsys.readouterr()
