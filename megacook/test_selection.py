"""Changed-file -> related-test selection. Read-only; runs nothing.

Given the files a change touched, suggest the smallest test set that can
plausibly catch a regression, composing three signals:

- **direct**: repo test naming -- ``megacook/cache.py`` maps to
  ``tests/test_cache.py``, ``tests/test_cache_*.py`` and
  ``tests/test_cov_cache*.py``; subpackages join with underscores
  (``megacook/consult/reader.py`` -> ``test_consult_reader``).  A changed
  test file selects itself.
- **import-linked**: an AST scan (never an import, so nothing executes)
  of ``megacook/`` and ``tests/`` builds the import graph, including
  relative imports and string-literal dynamic imports of
  ``megacook.*``.  A test is linked when it imports a changed module or
  any module that transitively imports one.
- **always-run**: the direct-named tests for the safety-critical
  modules (spend wall, send guard, secrets/privacy, leases) are
  included in every selection, however unrelated the change looks.
  (Import-linked-to-safety would be most of the suite -- everything
  imports config -- and would defeat selection.)

Anything that cannot be classified or scanned fails closed to a
full-suite suggestion: unknown/shared/config files, package
``__init__``/``__main__``, traversal or hostile names, symlinks (never
followed), unparseable or oversized files, and every bound below.
Known-inert files (Markdown, ``docs/``, licence/readme) select only the
always-run set.  Deleted source files still map by name and by the
imports other files still make of them.

All work is bounded: the changed list, the number of files scanned,
each file's size and the walk depth are capped, and exceeding a cap
fails closed instead of scanning on.
"""
from __future__ import annotations

import ast
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

# £0 spend wall / kill switch (config), external-send guard, secret and
# privacy gates, private filesystem, quota leases (store).
SAFETY_CRITICAL_MODULES = frozenset({
    "megacook.config",
    "megacook.privacy",
    "megacook.private_fs",
    "megacook.secgate",
    "megacook.sendguard",
    "megacook.store",
})

_MAX_UNKNOWN = 50
_MAX_UNKNOWN_CHARS = 200
_MODULE_LITERAL = re.compile(r"megacook(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
_INERT_NAMES = frozenset({"LICENSE", "LICENCE", "NOTICE", ".gitignore"})


@dataclass(frozen=True)
class TestSelection:
    """A suggested test set. ``selected`` is the union to run."""

    direct: tuple[str, ...]
    import_linked: tuple[str, ...]
    always_run: tuple[str, ...]
    selected: tuple[str, ...]
    unknown: tuple[str, ...]
    full_suite: bool
    reasons: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def suggested_command(self) -> tuple[str, ...]:
        """A pytest invocation for the selection. Never executed here."""
        targets = ("tests",) if self.full_suite else self.selected
        return (sys.executable, "-m", "pytest", "-q", *targets)


def _sanitised(value: object) -> str:
    if not isinstance(value, str):
        return f"<{type(value).__name__}>"  # never call a hostile repr
    text = value[:_MAX_UNKNOWN_CHARS]
    return "".join(c if 0x20 <= ord(c) < 0x7F else "?" for c in text)


class _Unknown:
    def __init__(self) -> None:
        self.entries: list[str] = []
        self.overflow = False

    def add(self, value: object) -> None:
        if len(self.entries) < _MAX_UNKNOWN:
            self.entries.append(_sanitised(value))
        else:
            self.overflow = True

    def tuple(self) -> tuple[str, ...]:
        out = list(dict.fromkeys(self.entries))
        if self.overflow:
            out.append("...(more unknown files)")
        return tuple(out)


def _imports_of(source: bytes, package: str) -> set[str] | None:
    """megacook.* modules a file imports, or None if unparseable."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "megacook" or alias.name.startswith(
                        "megacook."):
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".") if package else []
                keep = len(parts) - (node.level - 1)
                if keep < 0:
                    continue
                base = ".".join(parts[:keep] + ([base] if base else []))
            if base != "megacook" and not base.startswith("megacook."):
                continue
            found.add(base)
            for alias in node.names:  # from megacook import cache
                if alias.name != "*":
                    found.add(f"{base}.{alias.name}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _MODULE_LITERAL.fullmatch(node.value):
                found.add(node.value)
    return found


def _scan(root: Path, sub: str, budget: list[int], max_bytes: int,
           max_depth: int, unknown: _Unknown) -> dict[str, set[str]]:
    """Map repo-relative .py path -> imported megacook modules.

    Symlinks, non-regular files, oversized/unparseable files and budget
    exhaustion are recorded as unknown (fail closed), never followed.
    """
    base = root / sub
    out: dict[str, set[str]] = {}
    if not base.is_dir() or base.is_symlink():
        unknown.add(f"{sub}/ (missing or symlinked)")
        return out
    stack: list[tuple[Path, int]] = [(base, 0)]
    entries_left = [max(64, budget[0] * 8)]
    while stack:
        directory, depth = stack.pop()
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name)
        except OSError:
            unknown.add(directory.relative_to(root).as_posix())
            continue
        for entry in entries:
            entries_left[0] -= 1
            if entries_left[0] < 0:
                unknown.add("...(scan budget exhausted)")
                return out
            path = Path(entry.path)
            rel = path.relative_to(root).as_posix()
            try:
                mode = entry.stat(follow_symlinks=False).st_mode
            except OSError:
                unknown.add(rel)
                continue
            if stat.S_ISLNK(mode):
                unknown.add(rel + " (symlink)")
                continue
            if stat.S_ISDIR(mode):
                if entry.name == "__pycache__":
                    continue
                if depth >= max_depth:
                    unknown.add(rel + " (too deep)")
                else:
                    stack.append((path, depth + 1))
                continue
            if not stat.S_ISREG(mode) or not entry.name.endswith(".py"):
                if sub == "tests" and entry.name.endswith(".py"):
                    unknown.add(rel)
                continue
            if budget[0] <= 0:
                unknown.add("...(scan budget exhausted)")
                return out
            budget[0] -= 1
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as handle:
                    data = handle.read(max_bytes + 1)
            except OSError:
                unknown.add(rel)
                continue
            if len(data) > max_bytes:
                unknown.add(rel + " (too large to scan)")
                continue
            parts = PurePosixPath(rel).parts[:-1]
            package = ".".join(parts) if sub == "megacook" else ""
            imports = _imports_of(data, package)
            if imports is None:
                unknown.add(rel + " (unparseable)")
                continue
            out[rel] = imports
    return out


def _module_of(rel: str) -> str:
    return rel[:-len(".py")].replace("/", ".")


def _direct_names(module: str) -> tuple[str, str]:
    """Test-stem prefixes for a module, per repo naming conventions."""
    stem = module.removeprefix("megacook.").replace(".", "_")
    return (f"test_{stem}", f"test_cov_{stem}")


def _is_direct(test_rel: str, module: str) -> bool:
    stem = PurePosixPath(test_rel).stem
    return any(stem == prefix or stem.startswith(prefix + "_")
               for prefix in _direct_names(module))


def _classify(root: Path, raw: object, unknown: _Unknown,
              changed_modules: set[str], changed_tests: set[str]) -> None:
    if isinstance(raw, os.PathLike):
        raw = os.fspath(raw)
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 4096:
        unknown.add(raw)
        return
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in raw) or "\\" in raw:
        unknown.add(raw)
        return
    path = PurePosixPath(raw)
    if path.is_absolute():
        try:
            path = PurePosixPath(
                Path(raw).resolve().relative_to(root).as_posix())
        except (ValueError, OSError, RuntimeError):
            unknown.add(raw)
            return
    parts = path.parts
    if (not parts or any(p in ("", ".", "..") for p in parts)
            or path.as_posix() != raw.rstrip("/")
            and not PurePosixPath(raw).is_absolute()):
        unknown.add(raw)
        return
    rel = path.as_posix()
    on_disk = root.joinpath(*parts)
    try:
        hostile = on_disk.is_symlink() or (
            on_disk.exists() and not on_disk.is_file())
    except OSError:
        hostile = True
    if hostile:
        unknown.add(raw)
        return
    if rel in _INERT_NAMES or rel.endswith(".md") or (
            parts[0] == "docs" and rel.endswith((".md", ".txt", ".rst"))):
        return
    if parts[0] == "megacook" and rel.endswith(".py") and len(parts) >= 2:
        if parts[-1] in ("__init__.py", "__main__.py"):
            unknown.add(raw)  # package/entry-point: affects everything
        else:
            changed_modules.add(_module_of(rel))
        return
    if (len(parts) == 2 and parts[0] == "tests"
            and parts[1].startswith("test_") and rel.endswith(".py")
            and on_disk.is_file()):
        changed_tests.add(rel)
        return
    unknown.add(raw)


def select_tests(root: str | os.PathLike, changed_files, *,
                 max_changed: int = 1000,
                 max_scanned_files: int = 4096,
                 max_file_bytes: int = 1_000_000,
                 max_depth: int = 8) -> TestSelection:
    """Suggest tests for ``changed_files`` (repo-relative paths).

    Read-only and bounded; see module docstring.  Raises ValueError for
    a non-directory ``root`` or non-positive bounds; every other
    problem fails closed to ``full_suite``.
    """
    for name, value in (("max_changed", max_changed),
                        ("max_scanned_files", max_scanned_files),
                        ("max_file_bytes", max_file_bytes),
                        ("max_depth", max_depth)):
        if not isinstance(value, int) or isinstance(value, bool) \
                or value <= 0:
            raise ValueError(f"{name} must be a positive int")
    root_path = Path(root)
    if not root_path.is_dir():
        raise ValueError(f"root is not a directory: {root!r}")
    root_path = root_path.resolve()

    unknown = _Unknown()
    changed_modules: set[str] = set()
    changed_tests: set[str] = set()
    seen: set[str] = set()
    count = 0
    iterations = 0
    iteration_cap = max(10_000, max_changed * 10)
    iterator = iter(changed_files)
    while True:
        try:
            raw = next(iterator)
        except StopIteration:
            break
        iterations += 1
        if iterations > iteration_cap:
            unknown.add("...(too many changed files)")
            break
        if isinstance(raw, str) and len(raw) <= 4096:
            if raw in seen:
                continue
            seen.add(raw)
        count += 1
        if count > max_changed:
            unknown.add("...(too many changed files)")
            break
        _classify(root_path, raw, unknown, changed_modules, changed_tests)
    if count == 0:
        unknown.add("(no changed files)")

    budget = [max_scanned_files]
    sources = _scan(root_path, "megacook", budget, max_file_bytes,
                    max_depth, unknown)
    tests = _scan(root_path, "tests", budget, max_file_bytes,
                  max_depth, unknown)
    test_paths = sorted(p for p in tests
                        if PurePosixPath(p).name.startswith("test_"))

    # Affected modules: changed, plus everything importing them
    # (transitively) -- a change to cache reaches router's tests.
    importers: dict[str, set[str]] = {}
    for rel, imports in sources.items():
        for imported in imports:
            importers.setdefault(imported, set()).add(_module_of(rel))
    affected = set(changed_modules)
    queue = list(changed_modules)
    while queue:
        module = queue.pop()
        for importer in importers.get(module, ()):
            if importer not in affected:
                affected.add(importer)
                queue.append(importer)
        # Importing megacook.consult.reader also executes its parents;
        # a changed submodule reaches tests importing the submodule
        # itself, handled by exact match below.

    def linked(test_rel: str, modules: set[str]) -> bool:
        return bool(tests[test_rel] & modules)

    reasons: dict[str, set[str]] = {}

    def mark(test_rel: str, reason: str) -> None:
        reasons.setdefault(test_rel, set()).add(reason)

    direct: set[str] = set()
    for test_rel in test_paths:
        if test_rel in changed_tests:
            direct.add(test_rel)
            mark(test_rel, "changed-test")
        elif any(_is_direct(test_rel, m) for m in changed_modules):
            direct.add(test_rel)
            mark(test_rel, "direct-name")
    import_linked: set[str] = set()
    always_run: set[str] = set()
    for test_rel in test_paths:
        if test_rel not in direct and linked(test_rel, affected):
            import_linked.add(test_rel)
            mark(test_rel, "import-linked")
        if any(_is_direct(test_rel, m)
               for m in SAFETY_CRITICAL_MODULES):
            always_run.add(test_rel)
            mark(test_rel, "always-run")

    full_suite = bool(unknown.entries or unknown.overflow)
    if full_suite:
        selected = set(test_paths)
        for test_rel in selected:
            mark(test_rel, "full-suite")
    else:
        selected = direct | import_linked | always_run
    return TestSelection(
        direct=tuple(sorted(direct)),
        import_linked=tuple(sorted(import_linked)),
        always_run=tuple(sorted(always_run)),
        selected=tuple(sorted(selected)),
        unknown=unknown.tuple(),
        full_suite=full_suite,
        reasons=tuple((p, tuple(sorted(reasons[p])))
                      for p in sorted(reasons) if p in selected),
    )
