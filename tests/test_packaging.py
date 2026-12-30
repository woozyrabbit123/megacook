"""Packaging metadata invariants: package data, subpackages, sdist assets."""
from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_package_data_files_exist():
    data = _pyproject()["tool"]["setuptools"]["package-data"]
    for pkg, patterns in data.items():
        for pattern in patterns:
            assert (ROOT / pkg.replace(".", "/") / pattern).is_file(), (pkg, pattern)


def test_all_subpackages_are_listed():
    declared = set(_pyproject()["tool"]["setuptools"]["packages"])
    discovered = {
        ".".join(p.parent.relative_to(ROOT).parts)
        for p in (ROOT / "megacook").rglob("__init__.py")
        if p.parent != ROOT / "megacook"
    }
    assert discovered <= declared, discovered - declared


def test_sdist_manifest_keeps_offline_installer_assets():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    for name in ("install.sh", "uninstall.sh", "systemd"):
        assert name in manifest
    for p in (ROOT / "install.sh", ROOT / "uninstall.sh", ROOT / "systemd"):
        assert p.exists()
