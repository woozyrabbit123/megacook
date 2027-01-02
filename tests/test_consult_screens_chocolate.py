"""Offline inventory/report for saved consult screenshots (no image dump)."""
from __future__ import annotations

import hashlib
import os
import struct
import zlib

import pytest

from megacook.consult import screens


def _chunk(kind: bytes, data: bytes, *, crc_ok: bool = True) -> bytes:
    crc = zlib.crc32(kind + data) & 0xFFFFFFFF
    if not crc_ok:
        crc ^= 1
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def png(width: int = 2, height: int = 3) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x01\x02\x03" * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b""))


def test_inventory_valid_sorted_duplicates_and_no_leakage(tmp_path):
    data = png()
    (tmp_path / "b.png").write_bytes(data)
    (tmp_path / "a.PNG").write_bytes(data)
    (tmp_path / "notes.txt").write_text("secret prompt")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    report = screens.inventory_screens(tmp_path)

    assert [s["name"] for s in report["screens"]] == ["a.PNG", "b.png"]
    first, second = report["screens"]
    assert first == {
        "name": "a.PNG", "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(), "png_valid": True,
        "width": 2, "height": 3, "error": None, "duplicate_of": None,
    }
    assert second["duplicate_of"] == "a.PNG" and second["png_valid"] is True
    assert report["summary"] == {
        "files": 2, "valid": 2, "invalid": 0, "bytes": 2 * len(data),
        "duplicates": 1, "skipped_non_png": 1,
    }
    # Read-only, basename-only, and no image/content dump anywhere.
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert str(tmp_path) not in repr(report)
    assert "secret prompt" not in repr(report)


def test_inventory_empty_dir(tmp_path):
    report = screens.inventory_screens(tmp_path)
    assert report["screens"] == []
    assert report["summary"]["files"] == 0
    assert "0 screen(s)" in screens.format_inventory(report)


@pytest.mark.parametrize("blob", [
    b"not a png at all",
    png()[:20],                                   # truncated
    png() + b"trailing",                          # junk after IEND
    png(width=0),                                 # zero dimension
    b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0), crc_ok=False)
    + _chunk(b"IEND", b""),                       # bad CRC
    b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 10**9) + b"IHDR" + b"x" * 13,  # chunk overrun
    b"\x89PNG\r\n\x1a\n" + _chunk(b"IDAT", b"x") + _chunk(b"IEND", b""),    # IHDR not first
    b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)),  # no IEND
    # CRC-correct but undecodable / wrong-sized IDAT payload
    b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    + _chunk(b"IDAT", b"not zlib at all") + _chunk(b"IEND", b""),
    b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
    + _chunk(b"IDAT", zlib.compress(b"\x00\x01")) + _chunk(b"IEND", b""),
])
def test_corrupt_png_fails_closed_but_is_inventoried(tmp_path, blob):
    (tmp_path / "bad.png").write_bytes(blob)
    (entry,) = screens.inventory_screens(tmp_path)["screens"]
    assert entry["png_valid"] is False
    assert entry["error"] == "png_invalid"
    assert entry["width"] is None and entry["height"] is None
    assert entry["sha256"] == hashlib.sha256(blob).hexdigest()
    assert entry["bytes"] == len(blob)


def test_symlink_fifo_dir_and_hardlink_never_opened(tmp_path):
    outside = tmp_path.parent / "outside.png"
    outside.write_bytes(png())
    shots = tmp_path / "shots"
    shots.mkdir()
    os.symlink(outside, shots / "link.png")
    os.mkfifo(shots / "pipe.png")
    (shots / "dir.png").mkdir()
    (shots / "real.png").write_bytes(png())
    os.link(shots / "real.png", shots / "hard.png")

    report = screens.inventory_screens(shots)  # must not hang on the FIFO
    by_name = {s["name"]: s for s in report["screens"]}
    assert by_name["link.png"]["error"] == "symlink"
    assert by_name["pipe.png"]["error"] == "not_regular"
    assert by_name["dir.png"]["error"] == "not_regular"
    assert by_name["hard.png"]["error"] == "hardlink"
    assert by_name["real.png"]["error"] == "hardlink"  # nlink=2: fail closed
    for entry in by_name.values():
        assert entry["png_valid"] is False and entry["sha256"] is None
    assert hashlib.sha256(png()).hexdigest() not in repr(report)


def test_bounds_file_size_total_count_and_scan(tmp_path):
    (tmp_path / "a.png").write_bytes(png())
    (tmp_path / "b.png").write_bytes(png(4, 4))

    report = screens.inventory_screens(tmp_path, max_file_bytes=10)
    assert [s["error"] for s in report["screens"]] == ["too_large", "too_large"]
    assert all(s["sha256"] is None and not s["png_valid"] for s in report["screens"])

    size = len(png())
    report = screens.inventory_screens(tmp_path, max_total_bytes=size)
    assert report["screens"][0]["png_valid"] is True
    assert report["screens"][1]["error"] == "total_budget_exceeded"
    assert report["screens"][1]["sha256"] is None

    with pytest.raises(ValueError):
        screens.inventory_screens(tmp_path, max_files=1)
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(ValueError):
        screens.inventory_screens(tmp_path, max_entries=2)


@pytest.mark.parametrize("kwargs", [
    {"max_files": 0}, {"max_files": True}, {"max_files": 10**9},
    {"max_file_bytes": 0}, {"max_file_bytes": 10**12},
    {"max_total_bytes": -1}, {"max_entries": 0}, {"max_entries": "3"},
])
def test_invalid_bounds_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        screens.inventory_screens(tmp_path, **kwargs)


def test_missing_file_and_symlink_directory_rejected(tmp_path):
    with pytest.raises((FileNotFoundError, ValueError)):
        screens.inventory_screens(tmp_path / "nope")
    plain = tmp_path / "plain.png"
    plain.write_bytes(png())
    with pytest.raises((NotADirectoryError, ValueError)):
        screens.inventory_screens(plain)
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "linkdir"
    os.symlink(real, link)
    with pytest.raises(ValueError):
        screens.inventory_screens(link)


def test_size_change_during_read_fails_closed(tmp_path, monkeypatch):
    (tmp_path / "a.png").write_bytes(png())
    real_read = os.read
    calls = {"n": 0}

    def lying_read(fd, n):
        calls["n"] += 1
        if calls["n"] == 1:
            return real_read(fd, n) + b"extra"
        return b""

    monkeypatch.setattr(screens.os, "read", lying_read)
    (entry,) = screens.inventory_screens(tmp_path)["screens"]
    assert entry["error"] == "changed_during_read"
    assert entry["png_valid"] is False and entry["sha256"] is None


def test_format_inventory_escapes_names_and_shows_no_path(tmp_path):
    (tmp_path / "evil\nname.png").write_bytes(png())
    (tmp_path / "bad.png").write_bytes(b"junk")
    text = screens.format_inventory(screens.inventory_screens(tmp_path))
    assert str(tmp_path) not in text
    assert "evil\\nname.png" in text          # newline escaped, no forged lines
    assert len(text.splitlines()) == 3        # header + 2 entries
    assert "INVALID png_invalid" in text
    assert "2x3" in text
    assert hashlib.sha256(png()).hexdigest() in text
