"""Fail-closed regressions for the consult guard (#363).

Lower-case / hyphenated NI numbers and dot-separated NHS numbers must be
flagged, non-finite / bool / non-int pack limits must be refused before any
file is read, and read_context must bound its reads by the remaining char
budget instead of buffering whole files.
"""
import math
import os

import pytest

from megacook.consult import guard
from megacook.consult.errors import PolicyRefusal, UsageError

# Built at runtime so no ID-shaped literal is stored in the test file.
NI_LOWER = "ab" + "123456" + "c"
NI_HYPHEN = "AB-" + "12-34-56" + "-C"
NI_LOWER_HYPHEN = "ab-" + "12-34-56" + "-c"
NI_SPACED_LOWER = "ab " + "12 34 56" + " c"
NHS_DOT = "123" + ".456." + "7890"


@pytest.mark.parametrize("text", [NI_LOWER, NI_HYPHEN, NI_LOWER_HYPHEN, NI_SPACED_LOWER])
def test_scan_and_redact_flag_ni_variants(text):
    findings = guard.scan(f"ref {text} end")
    assert [f.rule for f in findings] == ["national-insurance"]
    out = guard.redact(f"ref {text} end")
    assert text not in out
    assert guard.scan(out) == []


def test_scan_and_redact_flag_dot_separated_nhs():
    findings = guard.scan(f"ref {NHS_DOT} end")
    assert [f.rule for f in findings] == ["nhs-number"]
    out = guard.redact(f"ref {NHS_DOT} end")
    assert NHS_DOT not in out
    assert guard.scan(out) == []


@pytest.mark.parametrize("text", [
    "version 1.2.3 of the tool",
    "xy-12-34-56-e is not an NI suffix",
    "the assert statement is stripped by -O",
    "password = os.environ['DB_PASS']",
])
def test_scan_still_allows_clean_text(text):
    assert guard.scan(text) == []


BAD_LIMITS = [True, False, 0, -1, 1.0, 10.5, math.nan, math.inf, -math.inf, "10", None]


@pytest.mark.parametrize("limit", BAD_LIMITS)
def test_check_pack_size_rejects_bad_limits(limit):
    with pytest.raises(UsageError, match="limit must be positive"):
        guard.check_pack_size("x", limit=limit)


@pytest.mark.parametrize("limit", BAD_LIMITS)
def test_check_pack_rejects_bad_limits(limit):
    with pytest.raises(UsageError, match="limit must be positive"):
        guard.check_pack("clean text", limit=limit)


@pytest.mark.parametrize("limit", BAD_LIMITS)
def test_read_context_rejects_bad_limits_before_reading(tmp_path, limit):
    # A missing file proves the limit is validated before any file access:
    # the refusal must be about the limit, not the absent path.
    with pytest.raises(UsageError, match="limit must be positive"):
        guard.read_context([str(tmp_path / "absent.txt")], max_total=limit)


def test_read_context_bounds_reads_by_remaining_budget(tmp_path, monkeypatch):
    big = tmp_path / "big.txt"
    big.write_text("x" * 200_000, encoding="utf-8")
    real_read = os.read
    read_bytes_total = 0

    def counting_read(fd, n):
        nonlocal read_bytes_total
        chunk = real_read(fd, n)
        read_bytes_total += len(chunk)
        return chunk

    monkeypatch.setattr(guard.os, "read", counting_read)
    with pytest.raises(PolicyRefusal, match="over the 100-char limit"):
        guard.read_context([str(big)], max_total=100)
    assert 0 < read_bytes_total <= 200


def test_read_context_multibyte_exact_limit_and_oversize(tmp_path):
    exact = tmp_path / "exact.txt"
    exact.write_text("\U0001F600" * 10, encoding="utf-8")  # 10 chars, 40 bytes
    assert guard.read_context([str(exact)], max_total=10)[0][1] == "\U0001F600" * 10

    over = tmp_path / "over.txt"
    over.write_text("\U0001F600" * 11, encoding="utf-8")
    with pytest.raises(PolicyRefusal, match="over the 10-char limit"):
        guard.read_context([str(over)], max_total=10)


def test_read_context_preserves_exact_and_multi_file_totals(tmp_path):
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("abcdef", encoding="utf-8")
    second.write_text("ghijkl", encoding="utf-8")
    with pytest.raises(PolicyRefusal, match="total 12 chars"):
        guard.read_context([str(first), str(second)], max_total=10)
    got = guard.read_context([str(first), str(second)], max_total=12)
    assert [text for _, text in got] == ["abcdef", "ghijkl"]


def test_read_context_preserves_missing_binary_and_non_utf8(tmp_path):
    with pytest.raises(UsageError, match="context file not found"):
        guard.read_context([str(tmp_path / "absent.txt")])
    binary = tmp_path / "blob.bin"
    binary.write_bytes(b"\x00\x01\x02")
    with pytest.raises(PolicyRefusal, match="binary"):
        guard.read_context([str(binary)])
    bad = tmp_path / "latin1.txt"
    bad.write_bytes(b"\xff\xfe\xfd not utf-8")
    with pytest.raises(PolicyRefusal, match="not UTF-8 text"):
        guard.read_context([str(bad)])


def test_read_context_refuses_non_regular_file_swapped_in(tmp_path, monkeypatch):
    # Simulate a swap after the existence check: is_file() said yes, but the
    # opened path is a character device, not a regular file.
    monkeypatch.setattr(guard.Path, "is_file", lambda self: True)
    with pytest.raises(UsageError, match="context file not found"):
        guard.read_context(["/dev/null"])


def test_read_context_unreadable_file_is_usage_error(tmp_path, monkeypatch):
    target = tmp_path / "locked.txt"
    target.write_text("content", encoding="utf-8")
    real_open = os.open

    def failing_open(path, flags, *args, **kwargs):
        if str(path) == str(target):
            raise PermissionError("permission denied")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(guard.os, "open", failing_open)
    with pytest.raises(UsageError, match="cannot read context file"):
        guard.read_context([str(target)])


def _short_reads(monkeypatch, size=3):
    real_read = os.read
    monkeypatch.setattr(
        guard.os, "read", lambda fd, n: real_read(fd, min(n, size)))


def test_read_context_short_reads_are_not_eof(tmp_path, monkeypatch):
    # POSIX: a short read on a regular file (/proc, FUSE, NFS) is not EOF.
    # Treating it as EOF would silently truncate the file, skipping later
    # content from the size check and the privacy scan.
    _short_reads(monkeypatch)
    target = tmp_path / "context.txt"
    target.write_text("abcdefghij" * 10, encoding="utf-8")
    assert guard.read_context([str(target)], max_total=100)[0][1] == (
        "abcdefghij" * 10)
    with pytest.raises(PolicyRefusal, match="over the 50-char limit"):
        guard.read_context([str(target)], max_total=50)


def test_read_context_short_reads_split_multibyte_char(tmp_path, monkeypatch):
    # A short read splitting a multi-byte char must not finalise the
    # decoder mid-character and spuriously reject valid UTF-8.
    _short_reads(monkeypatch, size=1)
    target = tmp_path / "emoji.txt"
    target.write_text("\U0001F600" * 10, encoding="utf-8")
    assert guard.read_context([str(target)], max_total=10)[0][1] == (
        "\U0001F600" * 10)


def test_read_context_refuses_symlink_swapped_in(tmp_path, monkeypatch):
    # TOCTOU: guard_path()/is_file() saw a regular file, then the path was
    # swapped for a symlink to a private file before os.open.  O_NOFOLLOW
    # must refuse it instead of following it past the fstat check.
    target = tmp_path / "notes.txt"
    target.write_text("innocuous", encoding="utf-8")
    private = tmp_path / "private.txt"
    private.write_text("secret contents", encoding="utf-8")
    real_is_file = guard.Path.is_file

    def swap_then_is_file(self):
        if str(self) == str(target) and not self.is_symlink():
            self.unlink()
            self.symlink_to(private)
        return real_is_file(self)

    monkeypatch.setattr(guard.Path, "is_file", swap_then_is_file)
    with pytest.raises(UsageError, match="cannot read context file"):
        guard.read_context([str(target)])


def test_read_context_refuses_plain_symlink(tmp_path):
    private = tmp_path / "private.txt"
    private.write_text("secret contents", encoding="utf-8")
    link = tmp_path / "notes.txt"
    link.symlink_to(private)
    with pytest.raises(UsageError, match="cannot read context file"):
        guard.read_context([str(link)])
