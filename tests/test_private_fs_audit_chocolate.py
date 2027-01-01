import os
from megacook.private_fs import atomic_write_text, audit, main

def test_audit_private_tree_ok(tmp_path):
    state = tmp_path / "state"; state.mkdir(); os.chmod(state, 0o700)
    atomic_write_text(state / "a.txt", "secret-body")
    out = audit([state], recursive=True)
    assert out["ok"] and out["checked"] == 2 and "secret-body" not in str(out)

def test_audit_flags_loose_modes_symlink_and_missing(tmp_path):
    loose = tmp_path / "loose.txt"; loose.write_text("x"); os.chmod(loose, 0o644)
    link = tmp_path / "link"; link.symlink_to(loose)
    out = audit([loose, link, tmp_path / "nope"])
    assert not out["ok"] and out["problem_count"] == 3
    kinds = {r["kind"] for r in out["rows"]}
    assert kinds == {"file", "symlink", "missing"}

def test_audit_limit_truncates_and_creates_nothing(tmp_path):
    for i in range(5):
        (tmp_path / f"f{i}").write_text("x")
    before = sorted(p.name for p in tmp_path.iterdir())
    out = audit([tmp_path], recursive=True, limit=3)
    assert out["truncated"] and out["checked"] == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == before

def test_cli_exit_codes(tmp_path, capsys):
    f = tmp_path / "a"; atomic_write_text(f, "x")
    assert main(["audit", str(f)]) == 0
    os.chmod(f, 0o640)
    assert main(["audit", str(f)]) == 1

def test_audit_recursive_limit_exact_and_sorted(tmp_path):
    state = tmp_path / "state"; state.mkdir(); os.chmod(state, 0o700)
    for name in ("c", "a", "b"):
        atomic_write_text(state / name, "x")
    out = audit([state], recursive=True, limit=4)
    assert out["ok"] and out["checked"] == 4 and not out["truncated"]
    assert [r["path"].rsplit("/", 1)[-1] for r in out["rows"][1:]] == ["a", "b", "c"]
    out = audit([state], recursive=True, limit=2)
    assert out["truncated"] and out["checked"] == 2 and not out["ok"]
