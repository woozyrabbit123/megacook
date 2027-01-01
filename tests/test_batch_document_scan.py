"""Batch document scan must fail closed (offline, no router calls).

A document directory scan that silently skips an unreadable subtree, or
reads a planted hardlink / swapped-in symlink / FIFO, processes a partial
or foreign document as if it were the operator's input.  Every such case
must raise BatchError instead.  Stable symlinks keep the documented
skip-and-count behaviour (see test_batch.py::test_document_symlinks_not_followed).
"""
import os
from pathlib import Path

import pytest

from megacook import batch
from megacook.batch import BatchError


def test_walk_error_fails_closed_not_partial_document(tmp_path, monkeypatch):
    src = tmp_path / "docs"
    src.mkdir()
    (src / "a.md").write_text("readable part")

    def fake_walk(top, topdown=True, onerror=None, followlinks=False):
        # Mirror os.walk: a scandir failure goes to onerror if given,
        # otherwise it is silently swallowed and the subtree is skipped.
        err = PermissionError(13, "Permission denied", str(src / "locked"))
        if onerror is not None:
            onerror(err)
        yield (str(src), [], ["a.md"])

    monkeypatch.setattr(batch.os, "walk", fake_walk)
    with pytest.raises(BatchError, match="cannot be scanned"):
        batch.dry_run_document(src, "summarise")


def test_hardlink_inside_document_dir_refused(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("outside content")
    src = tmp_path / "docs"
    src.mkdir()
    (src / "inside.md").write_text("inside content")
    os.link(outside / "secret.md", src / "leak.md")
    with pytest.raises(BatchError, match="single-link"):
        batch.dry_run_document(src, "summarise")


def test_hardlink_single_document_file_refused(tmp_path):
    (tmp_path / "secret.md").write_text("outside content")
    doc = tmp_path / "doc.md"
    os.link(tmp_path / "secret.md", doc)
    with pytest.raises(BatchError, match="single-link"):
        batch.dry_run_document(doc, "summarise")


def test_fifo_document_entry_refused_not_skipped(tmp_path):
    src = tmp_path / "docs"
    src.mkdir()
    (src / "inside.md").write_text("inside content")
    os.mkfifo(src / "pipe.md")
    with pytest.raises(BatchError, match="regular"):
        batch.dry_run_document(src, "summarise")
    with pytest.raises(BatchError, match="not a regular"):
        batch.dry_run_document(src / "pipe.md", "summarise")


def test_symlink_swapped_in_after_check_refused(tmp_path, monkeypatch):
    src = tmp_path / "docs"
    src.mkdir()
    (src / "a.md").write_text("original content")
    (src / "b.md").write_text("swapped target content")
    orig_is_symlink = Path.is_symlink
    swapped = []

    def racy_is_symlink(self):
        if self.name == "a.md" and not swapped:
            swapped.append(True)
            self.unlink()
            self.symlink_to(src / "b.md")
            return False  # the check saw the pre-swap regular file
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", racy_is_symlink)
    with pytest.raises(BatchError, match="cannot be read"):
        batch.dry_run_document(src, "summarise")


def test_read_document_entry_refuses_links_fifo_and_oversize(tmp_path):
    (tmp_path / "real.md").write_text("0123456789")
    assert batch._read_document_entry(tmp_path / "real.md", 10) == b"0123456789"
    with pytest.raises(BatchError, match="too large"):
        batch._read_document_entry(tmp_path / "real.md", 4)
    (tmp_path / "link.md").symlink_to(tmp_path / "real.md")
    with pytest.raises(BatchError, match="cannot be read"):
        batch._read_document_entry(tmp_path / "link.md", 100)
    os.link(tmp_path / "real.md", tmp_path / "hard.md")
    with pytest.raises(BatchError, match="single-link"):
        batch._read_document_entry(tmp_path / "hard.md", 100)
    os.mkfifo(tmp_path / "pipe.md")
    with pytest.raises(BatchError, match="regular"):
        batch._read_document_entry(tmp_path / "pipe.md", 100)


def test_oversize_document_still_refused(tmp_path, monkeypatch):
    doc = tmp_path / "doc.md"
    doc.write_text("0123456789")
    monkeypatch.setattr(batch, "MAX_DOCUMENT_BYTES", 4)
    with pytest.raises(BatchError, match="too large"):
        batch.dry_run_document(doc, "summarise")


def test_nested_regular_files_and_symlink_skip_preserved(tmp_path):
    src = tmp_path / "docs"
    (src / "sub").mkdir(parents=True)
    (src / "a.md").write_text("alpha")
    (src / "sub" / "b.txt").write_text("beta")
    (src / "link.md").symlink_to(src / "a.md")
    report = batch.dry_run_document(src, "summarise")
    assert report["files"] == 2 and report["skipped_symlinks"] == 1
