#!/usr/bin/env python3
"""Build reproducible tar.gz and plain-text self-extracting installer.

Fail-closed rules (the bundle is handed to other people, so anything
unexpected must stop the build before any output is written):

* Only git-tracked files (``git ls-files --cached``) are bundled.
  Untracked files -- e.g. a credential file that is not gitignored --
  are never packed.
* Symlinks, non-regular files, and paths resolving outside the repo
  are refused, so a tracked symlink cannot smuggle in an outside file.
* Filenames are shell-quoted in the generated installer, and names
  that cannot be represented safely (control characters, backslash,
  ``..``/empty components, non-UTF-8) are refused.
* The date argument must be a real ``YYYYMMDD`` date; it becomes a
  path component, so anything else is refused.
* Every file is read and validated (UTF-8 text, trailing newline,
  size bounds, no installer-delimiter collision) before anything is
  written, and outputs are written to temp files then renamed, so a
  refusal or crash never leaves a partial bundle behind.
"""
import gzip
import hashlib
import io
import os
import secrets
import shlex
import stat
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]

# Generous bounds vs the current tree (~460 files, ~7 MB total,
# largest ~0.5 MB): they exist so a huge tracked blob fails closed
# instead of being read whole into memory / the installer.
MAX_FILES = 10_000
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024

_INSTALLER_HEAD = r"""#!/usr/bin/env bash
# megacook plain-text self-extracting installer.
# Usage: bash this-file.sh [--extract-only] [destination]
set -euo pipefail
extract_only=0
if [[ "$#" -gt 0 && "$1" == "--extract-only" ]]; then
  extract_only=1
  shift
fi
if [[ $# -gt 1 ]]; then
  echo "Usage: $0 [--extract-only] [destination]" >&2
  exit 2
fi
DEST=./megacook
if [[ $# -eq 1 ]]; then DEST="$1"; fi
if [[ -e "$DEST" ]]; then
  echo "Destination already exists: $DEST. Choose another destination." >&2
  exit 1
fi
mkdir -p "$DEST"
cd "$DEST"
"""

_INSTALLER_TAIL = """chmod +x install.sh uninstall.sh scripts/build_bundle.py
echo "Extracted and verified megacook in $(pwd)"
if [[ "$extract_only" -eq 0 ]]; then
  bash install.sh
fi
"""


class BundleError(Exception):
    """Refuse to build; nothing has been written."""


def validate_date(date):
    if not isinstance(date, str) or len(date) != 8 or not date.isascii() \
            or not date.isdigit():
        raise BundleError(f"date must be YYYYMMDD, got {date!r}")
    try:
        datetime.strptime(date, "%Y%m%d")
    except ValueError:
        raise BundleError(f"date is not a real calendar date: {date!r}") from None
    return date


def _validate_name(name):
    if not name or name.startswith("/") or "\\" in name:
        raise BundleError(f"unsafe filename: {name!r}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
        raise BundleError(f"filename contains control characters: {name!r}")
    if any(part in ("", ".", "..") for part in name.split("/")):
        raise BundleError(f"unsafe filename: {name!r}")
    return name


def tracked_files(root):
    """Sorted git-tracked filenames under root; untracked never included."""
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "-z"],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BundleError(f"could not list tracked files: {exc}") from None
    if proc.returncode != 0:
        raise BundleError("git ls-files failed; refusing to bundle")
    names = []
    for chunk in proc.stdout.split(b"\0"):
        if not chunk:
            continue
        try:
            name = chunk.decode("utf-8")
        except UnicodeDecodeError:
            raise BundleError("tracked filename is not valid UTF-8") from None
        if name.startswith("dist-bundle/"):
            continue
        if name == "dist-bundle":
            raise BundleError("tracked file 'dist-bundle' blocks the output directory")
        names.append(_validate_name(name))
    names.sort()
    if not names:
        raise BundleError("no tracked files to bundle")
    if len(names) > MAX_FILES:
        raise BundleError(f"too many tracked files: {len(names)} > {MAX_FILES}")
    if len(set(names)) != len(names):
        raise BundleError("duplicate tracked filenames")
    return names


def read_tracked(root, name):
    """Read one tracked file, refusing symlinks and anything non-regular."""
    parts = name.split("/")
    current = root
    for part in parts[:-1]:
        current = current / part
        try:
            info = os.lstat(current)
        except OSError as exc:
            raise BundleError(f"cannot stat directory for {name!r}: {exc}") from None
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise BundleError(f"parent of {name!r} is not a real directory")
    path = root / name
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise BundleError(f"cannot open tracked file {name!r}: {exc}") from None
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise BundleError(f"tracked path is not a regular file: {name!r}")
        if before.st_size > MAX_FILE_BYTES:
            raise BundleError(
                f"tracked file too large: {name!r} is {before.st_size} bytes "
                f"(limit {MAX_FILE_BYTES})"
            )
        chunks = []
        remaining = MAX_FILE_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        after = os.fstat(fd)
    except OSError as exc:
        raise BundleError(f"cannot read tracked file {name!r}: {exc}") from None
    finally:
        os.close(fd)
    if len(data) > MAX_FILE_BYTES:
        raise BundleError(f"tracked file too large: {name!r}")
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
    ) or len(data) != before.st_size:
        raise BundleError(f"tracked file changed while reading: {name!r}")
    return data


def load_bundle(root):
    """Read and validate every file before anything is written."""
    entries = []
    total = 0
    for index, name in enumerate(tracked_files(root)):
        data = read_tracked(root, name)
        total += len(data)
        if total > MAX_TOTAL_BYTES:
            raise BundleError(f"bundle too large: over {MAX_TOTAL_BYTES} bytes total")
        if b"\0" in data:
            raise BundleError(f"tracked file contains NUL bytes: {name!r}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise BundleError(
                f"tracked file is not UTF-8 text, cannot embed in the "
                f"plain-text installer: {name!r}"
            ) from None
        if text and not text.endswith("\n"):
            raise BundleError(f"tracked file lacks a trailing newline: {name!r}")
        delim = "MEGACOOK_FILE_%03d_END" % index
        if delim in text.splitlines():
            raise BundleError(f"tracked file collides with installer delimiter: {name!r}")
        entries.append((name, data, text, delim))
    return entries


def render_archive(entries):
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name, data, _text, _delim in entries:
                info = tarfile.TarInfo("megacook/" + name)
                info.size = len(data)
                info.mode = 0o755 if name.endswith(".sh") \
                    or name == "scripts/build_bundle.py" else 0o644
                info.mtime = 0
                tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def render_installer(entries):
    parts = [_INSTALLER_HEAD]
    dirs = sorted({
        str(Path(name).parent)
        for name, _data, _text, _delim in entries
        if str(Path(name).parent) != "."
    })
    for directory in dirs:
        parts.append("mkdir -p -- " + shlex.quote(directory) + "\n")
    sums = []
    for name, data, text, delim in entries:
        if text:
            parts.append(
                "cat > " + shlex.quote(name) + " <<'" + delim + "'\n"
                + text + delim + "\n"
            )
        else:
            parts.append(": > " + shlex.quote(name) + "\n")
        sums.append(hashlib.sha256(data).hexdigest() + "  " + name + "\n")
    parts.append("sha256sum --check --status <<'MEGACOOK_CHECKSUMS'\n")
    parts.extend(sums)
    parts.append("MEGACOOK_CHECKSUMS\n")
    parts.append(_INSTALLER_TAIL)
    return "".join(parts).encode("utf-8")


def write_outputs(root, date, outputs):
    """Write (filename, bytes) outputs via temp files + rename.

    The output directory itself must be a real directory, not a
    symlink, and all temp files are complete and fsynced before any
    rename, so a crash cannot leave a half-written bundle file.
    SHA256SUMS is renamed last so a crash mid-rename is detectable
    as a checksum mismatch rather than a silently mixed bundle.
    """
    out = root / "dist-bundle"
    try:
        info = os.lstat(out)
    except FileNotFoundError:
        info = None
    except OSError as exc:
        raise BundleError(f"cannot stat output directory: {exc}") from None
    if info is not None and (stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode)):
        raise BundleError("dist-bundle exists and is not a real directory")
    if info is None:
        try:
            os.mkdir(out, 0o755)
        except OSError as exc:
            raise BundleError(f"cannot create output directory: {exc}") from None
    try:
        dir_fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise BundleError(f"cannot open output directory: {exc}") from None
    temps = []
    try:
        for filename, data in outputs:
            tmp_name = f".{filename}.tmp-{secrets.token_hex(8)}"
            fd = os.open(
                tmp_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o644,
                dir_fd=dir_fd,
            )
            temps.append((tmp_name, filename))
            try:
                view = memoryview(data)
                while view:
                    view = view[os.write(fd, view):]
                os.fsync(fd)
            finally:
                os.close(fd)
        for tmp_name, filename in temps:
            os.rename(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        temps = []
        os.fsync(dir_fd)
    except OSError as exc:
        raise BundleError(f"cannot write bundle output: {exc}") from None
    finally:
        for tmp_name, _filename in temps:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)
    return out


def build(root, date):
    root = Path(root).resolve()
    date = validate_date(date)
    entries = load_bundle(root)
    archive_name = f"megacook-bundle-{date}.tar.gz"
    installer_name = f"megacook-install-{date}.sh"
    archive = render_archive(entries)
    installer = render_installer(entries)
    checksums = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in ((archive_name, archive), (installer_name, installer))
    ).encode("utf-8")
    out = write_outputs(root, date, [
        (archive_name, archive),
        (installer_name, installer),
        ("SHA256SUMS", checksums),
    ])
    for name, data in ((archive_name, archive), (installer_name, installer)):
        digest = hashlib.sha256(data).hexdigest()
        print(f"{out / name}  {len(data)} bytes  sha256={digest}")
    return out


def main(argv=None, root=ROOT):
    args = sys.argv[1:] if argv is None else argv
    if len(args) > 1:
        print("Usage: build_bundle.py [YYYYMMDD]", file=sys.stderr)
        return 2
    date = args[0] if args else datetime.now(
        ZoneInfo("Europe/London")).strftime("%Y%m%d")
    try:
        build(root, date)
    except BundleError as exc:
        print(f"build_bundle: refusing to build: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
