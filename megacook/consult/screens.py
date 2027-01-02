"""Screenshot evidence for consult runs."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import struct
import zlib
from pathlib import Path

from ..private_fs import atomic_write_bytes

__all__ = ["save_png", "inventory_screens", "format_inventory"]

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# Hard ceilings: callers may tighten the bounds, never loosen them past these,
# so a report can never be turned into an unbounded read of a directory.
_MAX_FILES_CEILING = 1024
_MAX_ENTRIES_CEILING = 16384
_MAX_FILE_BYTES_CEILING = 64 * 1024 * 1024
_MAX_TOTAL_BYTES_CEILING = 512 * 1024 * 1024
_MAX_DIMENSION = 100_000
_MAX_PIXELS = 100_000_000


def save_png(tab, path: Path | str) -> dict:
    """Capture the tab viewport to ``path``; return size/sha256 for the run manifest."""
    p = Path(path)
    data = tab.screenshot_png()
    if not data.startswith(_PNG_MAGIC):
        raise ValueError("screenshot is not a PNG")
    atomic_write_bytes(p, data, mkdir=True)
    return {"path": str(p), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _check_bound(name: str, value, ceiling: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= ceiling:
        raise ValueError(f"{name} must be an integer in [1, {ceiling}]")
    return value


def _entry(name: str, **kw) -> dict:
    base = {"name": name, "bytes": None, "sha256": None, "png_valid": False,
            "width": None, "height": None, "error": None, "duplicate_of": None}
    base.update(kw)
    return base


def _png_dimensions(data: bytes) -> tuple[int, int] | None:
    """(width, height) if ``data`` is a structurally sound PNG, else None.

    Checks the signature, chunk framing/CRCs, a sane IHDR first, at least one
    IDAT, and IEND exactly at EOF -- so truncated, padded or bit-flipped
    screenshots fail closed instead of passing on magic bytes alone.
    """
    if len(data) < len(_PNG_MAGIC) + 12 or not data.startswith(_PNG_MAGIC):
        return None
    offset = len(_PNG_MAGIC)
    width = height = None
    expected_raw = None
    idat: list[bytes] = []
    first = True
    while offset < len(data):
        if offset + 12 > len(data):
            return None
        (length,) = struct.unpack_from(">I", data, offset)
        kind = data[offset + 4:offset + 8]
        end = offset + 12 + length
        if end > len(data) or not kind.isalpha():
            return None
        body = data[offset + 8:offset + 8 + length]
        (crc,) = struct.unpack_from(">I", data, offset + 8 + length)
        if zlib.crc32(kind + body) & 0xFFFFFFFF != crc:
            return None
        if first and kind != b"IHDR":
            return None
        if kind == b"IHDR":
            if not first or length != 13:
                return None
            width, height, depth, colour, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", body)
            if (not 1 <= width <= _MAX_DIMENSION
                    or not 1 <= height <= _MAX_DIMENSION
                    or width * height > _MAX_PIXELS
                    or depth not in (1, 2, 4, 8, 16)
                    or colour not in (0, 2, 3, 4, 6)
                    or comp != 0 or filt != 0 or interlace not in (0, 1)):
                return None
            channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[colour]
            bits_per_pixel = channels * depth
            passes = [(0, 0, 1, 1)] if interlace == 0 else [
                (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
                (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
            expected_raw = 0
            for x0, y0, dx, dy in passes:
                pw = max(0, (width - x0 + dx - 1) // dx)
                ph = max(0, (height - y0 + dy - 1) // dy)
                if pw and ph:
                    expected_raw += ph * (1 + (pw * bits_per_pixel + 7) // 8)
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            if length != 0 or end != len(data) or not idat or width is None:
                return None
            # The IDAT zlib stream must decode to exactly the raw scanline
            # size the IHDR implies; stream it in bounded pieces and discard
            # output, so a crafted file cannot expand unboundedly in memory.
            inflater = zlib.decompressobj()
            produced = 0
            try:
                for piece in idat:
                    pending = piece
                    while pending:
                        out = inflater.decompress(pending, 65536)
                        produced += len(out)
                        if produced > expected_raw:
                            return None
                        if inflater.unconsumed_tail == pending and not out:
                            return None
                        pending = inflater.unconsumed_tail
                while True:
                    out = inflater.flush(65536)
                    produced += len(out)
                    if produced > expected_raw or len(out) < 65536:
                        break
            except zlib.error:
                return None
            if (produced != expected_raw or not inflater.eof
                    or inflater.unused_data):
                return None
            return width, height
        first = False
        offset = end
    return None  # ran out of chunks before IEND


def _read_screen(dir_fd: int, name: str, info: os.stat_result,
                 max_file_bytes: int) -> bytes | str:
    """Bytes of one screenshot, or an error code string. Never follows links."""
    try:
        fd = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0), dir_fd=dir_fd)
    except OSError:
        return "unreadable"
    try:
        opened = os.fstat(fd)
        if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                or (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino)
                or opened.st_size != info.st_size):
            return "changed_during_read"
        chunks: list[bytes] = []
        remaining = min(info.st_size, max_file_bytes) + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        after = os.fstat(fd)
        data = b"".join(chunks)
        if (len(data) != info.st_size or after.st_size != info.st_size
                or after.st_mtime_ns != opened.st_mtime_ns):
            return "changed_during_read"
        return data
    except OSError:
        return "unreadable"
    finally:
        os.close(fd)


def inventory_screens(directory: Path | str, *, max_files: int = 64,
                      max_entries: int = 4096,
                      max_file_bytes: int = 32 * 1024 * 1024,
                      max_total_bytes: int = 256 * 1024 * 1024) -> dict:
    """Offline, read-only inventory of the ``*.png`` screenshots in a directory.

    Returns basename/size/sha256/PNG-validity (plus dimensions and duplicate
    detection) for each top-level screenshot -- never image bytes, never the
    directory path, never anything from non-PNG files. Bounded on every axis
    (entries scanned, files reported, per-file and total bytes read); exceeding
    the scan/file-count bounds raises ``ValueError`` rather than returning a
    silently partial report. Symlinks, FIFOs, directories and hardlinks named
    ``*.png`` are reported invalid without being opened, so a planted link
    cannot leak the hash of a file outside the directory.
    """
    _check_bound("max_files", max_files, _MAX_FILES_CEILING)
    _check_bound("max_entries", max_entries, _MAX_ENTRIES_CEILING)
    _check_bound("max_file_bytes", max_file_bytes, _MAX_FILE_BYTES_CEILING)
    _check_bound("max_total_bytes", max_total_bytes, _MAX_TOTAL_BYTES_CEILING)
    if not isinstance(directory, (str, Path)):
        raise ValueError("directory must be a path")
    try:
        dir_fd = os.open(str(directory),
                         os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                         | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        # Linux reports ENOTDIR (not ELOOP) for O_DIRECTORY|O_NOFOLLOW on a link.
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            try:
                if stat.S_ISLNK(os.lstat(str(directory)).st_mode):
                    raise ValueError(
                        "screens directory must not be a symlink") from None
            except OSError:
                pass
        raise
    try:
        names: list[str] = []
        skipped = 0
        scanned = 0
        with os.scandir(os.dup(dir_fd)) as it:
            for entry in it:
                scanned += 1
                if scanned > max_entries:
                    raise ValueError(
                        f"more than {max_entries} entries in screens directory")
                if entry.name.lower().endswith(".png"):
                    names.append(entry.name)
                    if len(names) > max_files:
                        raise ValueError(
                            f"more than {max_files} screenshots in directory")
                else:
                    skipped += 1
        names.sort()

        screens: list[dict] = []
        seen_hashes: dict[str, str] = {}
        total_read = 0
        for name in names:
            try:
                info = os.lstat(name, dir_fd=dir_fd)
            except OSError:
                screens.append(_entry(name, error="unreadable"))
                continue
            if stat.S_ISLNK(info.st_mode):
                screens.append(_entry(name, error="symlink"))
                continue
            if not stat.S_ISREG(info.st_mode):
                screens.append(_entry(name, error="not_regular"))
                continue
            if info.st_nlink != 1:
                screens.append(_entry(name, error="hardlink"))
                continue
            if info.st_size > max_file_bytes:
                screens.append(_entry(name, bytes=info.st_size, error="too_large"))
                continue
            if total_read + info.st_size > max_total_bytes:
                screens.append(_entry(name, bytes=info.st_size,
                                      error="total_budget_exceeded"))
                continue
            result = _read_screen(dir_fd, name, info, max_file_bytes)
            if isinstance(result, str):
                screens.append(_entry(name, error=result))
                continue
            total_read += len(result)
            digest = hashlib.sha256(result).hexdigest()
            dims = _png_dimensions(result)
            screens.append(_entry(
                name, bytes=len(result), sha256=digest,
                png_valid=dims is not None,
                width=dims[0] if dims else None,
                height=dims[1] if dims else None,
                error=None if dims else "png_invalid",
                duplicate_of=seen_hashes.get(digest)))
            seen_hashes.setdefault(digest, name)
    finally:
        os.close(dir_fd)

    valid = sum(1 for s in screens if s["png_valid"])
    return {
        "screens": screens,
        "summary": {
            "files": len(screens),
            "valid": valid,
            "invalid": len(screens) - valid,
            "bytes": sum(s["bytes"] or 0 for s in screens),
            "duplicates": sum(1 for s in screens if s["duplicate_of"] is not None),
            "skipped_non_png": skipped,
        },
    }


def format_inventory(report: dict) -> str:
    """One-line-per-screen text rendering of :func:`inventory_screens` output.

    Names and errors are JSON-escaped so a hostile filename cannot forge extra
    report lines; counts are recomputed from the entries, not trusted.
    """
    if not isinstance(report, dict) or not isinstance(report.get("screens"), list):
        raise ValueError("report must be an inventory_screens() result")
    entries = report["screens"]
    if len(entries) > _MAX_FILES_CEILING:
        raise ValueError("report has too many entries")
    valid = sum(1 for s in entries if isinstance(s, dict) and s.get("png_valid") is True)
    lines = [f"{len(entries)} screen(s): {valid} valid, {len(entries) - valid} invalid"]
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("report entries must be dicts")
        name = json.dumps(str(entry.get("name", "?")), ensure_ascii=True)
        size = entry.get("bytes")
        size = size if isinstance(size, int) and not isinstance(size, bool) else None
        digest = entry.get("sha256")
        digest = digest if (isinstance(digest, str) and len(digest) == 64
                            and all(c in "0123456789abcdef" for c in digest)) else "-"
        if entry.get("png_valid") is True:
            width, height = entry.get("width"), entry.get("height")
            dims = (f"{width}x{height}" if isinstance(width, int)
                    and not isinstance(width, bool) and isinstance(height, int)
                    and not isinstance(height, bool) else "?x?")
            line = f"{name} bytes={size} sha256={digest} {dims}"
        else:
            error = json.dumps(str(entry.get("error") or "invalid"), ensure_ascii=True)
            line = f"{name} bytes={size} sha256={digest} INVALID {error[1:-1]}"
        if entry.get("duplicate_of") is not None:
            line += f" duplicate_of={json.dumps(str(entry['duplicate_of']))}"
        lines.append(line)
    return "\n".join(lines)
