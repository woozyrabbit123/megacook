"""Changed-file -> related-test selection (megacook.test_selection).

Selection is read-only and runs nothing: it composes test naming
conventions with an AST import scan, always includes the safety-critical
test set, and fails closed to a full-suite suggestion for anything it
cannot classify or scan.
"""
import os
from pathlib import Path

import pytest

from megacook.test_selection import SAFETY_CRITICAL_MODULES, select_tests

SAFETY = ["config", "privacy", "private_fs", "secgate", "sendguard", "store"]


def make_repo(root: Path) -> Path:
    (root / "megacook" / "consult").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "megacook" / "__init__.py").write_text("")
    (root / "megacook" / "cache.py").write_text("X = 1\n")
    (root / "megacook" / "router.py").write_text(
        "from megacook.cache import X\n")
    (root / "megacook" / "consult" / "__init__.py").write_text("")
    (root / "megacook" / "consult" / "reader.py").write_text("Y = 2\n")
    for name in SAFETY:
        (root / "megacook" / f"{name}.py").write_text("Z = 3\n")
        (root / "tests" / f"test_{name}.py").write_text(
            f"from megacook.{name} import Z\n")
    (root / "tests" / "conftest.py").write_text("")
    (root / "tests" / "test_cache.py").write_text(
        "from megacook.cache import X\n")
    (root / "tests" / "test_cache_bounds.py").write_text("def test_b(): pass\n")
    (root / "tests" / "test_cov_cache.py").write_text("def test_c(): pass\n")
    (root / "tests" / "test_router.py").write_text(
        "from megacook import router\n")
    (root / "tests" / "test_consult_reader.py").write_text(
        "def test_r(): pass\n")
    (root / "tests" / "test_cov_consult_reader.py").write_text(
        "import megacook.consult.reader\n")
    (root / "tests" / "test_unrelated.py").write_text(
        "def test_u(): pass\n")
    return root


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path)


def test_direct_import_linked_and_transitive(repo):
    sel = select_tests(repo, ["megacook/cache.py"])
    assert not sel.full_suite and sel.unknown == ()
    assert set(sel.direct) == {
        "tests/test_cache.py", "tests/test_cache_bounds.py",
        "tests/test_cov_cache.py"}
    # router imports cache, so its tests are import-linked (transitive).
    assert sel.import_linked == ("tests/test_router.py",)
    assert "tests/test_unrelated.py" not in sel.selected
    assert list(sel.selected) == sorted(sel.selected)
    assert set(sel.selected) == (
        set(sel.direct) | set(sel.import_linked) | set(sel.always_run))
    reasons = dict(sel.reasons)
    assert "direct-name" in reasons["tests/test_cache_bounds.py"]
    assert "import-linked" in reasons["tests/test_router.py"]
    assert sel.suggested_command[-len(sel.selected):] == sel.selected


def test_safety_critical_always_run_even_for_docs(repo):
    assert SAFETY_CRITICAL_MODULES == frozenset(
        f"megacook.{name}" for name in SAFETY)
    sel = select_tests(repo, ["README.md", "docs/guide.md"])
    assert not sel.full_suite and sel.direct == () and sel.import_linked == ()
    assert set(sel.always_run) == {
        f"tests/test_{name}.py" for name in SAFETY}
    assert sel.selected == sel.always_run


def test_changed_test_selects_itself_and_deleted_source_still_maps(repo):
    sel = select_tests(repo, ["tests/test_unrelated.py"])
    assert sel.direct == ("tests/test_unrelated.py",)
    assert "changed-test" in dict(sel.reasons)["tests/test_unrelated.py"]
    (repo / "megacook" / "cache.py").unlink()  # deleted in the change
    sel = select_tests(repo, ["megacook/cache.py"])
    assert not sel.full_suite
    assert "tests/test_cache.py" in sel.direct


def test_subpackage_naming_and_imports(repo):
    sel = select_tests(repo, ["megacook/consult/reader.py"])
    assert set(sel.direct) == {
        "tests/test_consult_reader.py",
        "tests/test_cov_consult_reader.py"}
    assert not sel.full_suite


@pytest.mark.parametrize("changed", [
    "pyproject.toml", "megacook/config.toml", "tests/conftest.py",
    "megacook/__init__.py", "megacook/consult/__init__.py",
    "megacook/__main__.py", "scripts/deploy.sh", "tests/fixtures/x.json",
    "tests/helper.py", "tests/test_gone.py", "megacook/cache.txt",
    ".github/workflows/ci.yml", "setup.py",
])
def test_unclassifiable_or_shared_files_fail_closed(repo, changed):
    sel = select_tests(repo, [changed])
    assert sel.full_suite
    assert sel.unknown
    assert "tests/test_unrelated.py" in sel.selected  # full suite
    assert sel.suggested_command[-1] == "tests"


@pytest.mark.parametrize("changed", [
    "../outside.py", "megacook/../megacook/cache.py", "/etc/passwd",
    "megacook\\cache.py", "megacook/cache.py\x00.png", "", "  ",
    "megacook//cache.py", "./megacook/cache.py",
])
def test_traversal_and_hostile_names_fail_closed(repo, changed):
    sel = select_tests(repo, [changed])
    assert sel.full_suite and sel.unknown
    for entry in sel.unknown:
        assert len(entry) <= 200 and "\x00" not in entry


def test_empty_nonstring_and_huge_changed_lists_fail_closed(repo):
    assert select_tests(repo, []).full_suite
    assert select_tests(repo, [123, b"megacook/cache.py", None]).full_suite

    def hostile():
        for i in range(5000):
            yield f"megacook/mod{i}.py"
        raise AssertionError("generator consumed past the bound")

    sel = select_tests(repo, hostile())
    assert sel.full_suite and len(sel.unknown) <= 51
    sel = select_tests(repo, ["megacook/cache.py"] * 50)
    assert not sel.full_suite  # duplicates dedupe, not a huge list

    def endless_duplicates():
        while True:
            yield "megacook/cache.py"

    assert select_tests(repo, endless_duplicates()).full_suite
    assert select_tests(repo, ["x" * 1_000_000]).full_suite

    class Hostile:
        def __repr__(self):
            raise AssertionError("repr called")

    assert select_tests(repo, [Hostile()]).full_suite


def test_symlinks_are_never_followed(repo, tmp_path):
    outside = tmp_path / "outside_secret.py"
    outside.write_text("from megacook.cache import X\n")
    os.symlink(outside, repo / "megacook" / "link.py")
    sel = select_tests(repo, ["megacook/link.py"])
    assert sel.full_suite and sel.unknown
    os.symlink(outside, repo / "tests" / "test_link.py")
    sel = select_tests(repo, ["megacook/cache.py"])
    assert sel.full_suite  # unscannable test file: fail closed


def test_unparseable_or_oversized_test_file_fails_closed(repo):
    (repo / "tests" / "test_broken.py").write_text("def broken(:\n")
    assert select_tests(repo, ["README.md"]).full_suite
    (repo / "tests" / "test_broken.py").unlink()
    sel = select_tests(repo, ["README.md"], max_file_bytes=8)
    assert sel.full_suite


def test_selection_runs_nothing(repo):
    marker = repo / "ran.txt"
    (repo / "tests" / "test_side_effect.py").write_text(
        f"open({str(marker)!r}, 'w').write('ran')\n"
        "from megacook.cache import X\n")
    sel = select_tests(repo, ["megacook/cache.py"])
    assert "tests/test_side_effect.py" in sel.selected
    assert not marker.exists()


def test_bad_root_and_bounds_raise(repo):
    with pytest.raises(ValueError):
        select_tests(repo / "nope", ["README.md"])
    with pytest.raises(ValueError):
        select_tests(repo, ["README.md"], max_changed=0)


def test_real_repo_cache_change_is_a_strict_subset():
    root = Path(__file__).resolve().parents[1]
    sel = select_tests(root, ["megacook/cache.py"])
    assert not sel.full_suite, sel.unknown
    assert "tests/test_cache.py" in sel.selected
    assert "tests/test_sendguard_external_sends.py" in sel.always_run
    all_tests = {p.relative_to(root).as_posix()
                 for p in (root / "tests").glob("test_*.py")}
    assert set(sel.selected) < all_tests
