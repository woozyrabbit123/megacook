import os

from council.verify import protected_report


def test_report_lists_default_protected_paths_without_contents():
    report = protected_report()
    paths = [row["path"] for row in report["paths"]]
    assert any(p.endswith("scoreboard.jsonl") for p in paths)
    assert report["count"] == len(paths) >= 3
    for row in report["paths"]:
        assert row["kind"] in {"file", "dir", "symlink", "other", "missing"}
        assert "content" not in row and "bytes" not in row


def test_report_extra_missing_and_symlink(tmp_path):
    target = tmp_path / "real.txt"
    target.write_text("secret-body")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    report = protected_report(extra=[tmp_path / "nope.txt", link, target])
    by_name = {os.path.basename(r["path"]): r for r in report["paths"]}
    assert by_name["nope.txt"]["kind"] == "missing"
    assert by_name["link.txt"]["kind"] == "symlink"
    assert by_name["real.txt"]["kind"] == "file"
    assert by_name["real.txt"]["size"] == len("secret-body")
    assert "secret-body" not in str(report)
    assert report["missing"] >= 1
