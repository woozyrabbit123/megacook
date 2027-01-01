"""Denylist loading must fail closed (#351).

``load_denylist`` runs on the request path; its callers
(``content_private`` and the router) treat ``OSError`` as "denylist
unreadable, stay private".  Anything else escaping -- a raw
``UnicodeDecodeError``/``TypeError``/``AttributeError`` -- crashes the
privacy gate instead of failing closed, and an unbounded, link-following
read lets a huge or planted file be buffered whole on every request.
"""
from __future__ import annotations

import os
import stat
import types

import pytest

from megacook import privacy
from megacook.privacy import content_private, load_denylist

CAP = 1024 * 1024


def _cfg(path=None, terms=None):
    sec = {"redact_denylist": [] if terms is None else terms,
           "redact_denylist_file": "" if path is None else str(path),
           "private_markers": [], "private_patterns": []}
    return {"security": sec}


def test_cap_is_named_and_matches_alerts_crashlog_bound():
    assert privacy.MAX_DENYLIST_BYTES == CAP


def test_non_utf8_denylist_raises_oserror_and_stays_private(tmp_path):
    path = tmp_path / "deny.txt"
    path.write_bytes(b"goodterm\n\xff\xfe bad\n")
    cfg = _cfg(path)
    with pytest.raises(OSError):
        load_denylist(cfg)
    body = {"messages": [{"role": "user", "content": "hello"}]}
    assert content_private(body, cfg) is True


def test_symlinked_denylist_is_refused_not_followed(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("linkedterm\n", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    cfg = _cfg(link)
    with pytest.raises(OSError):
        load_denylist(cfg)
    body = {"messages": [{"role": "user", "content": "hello"}]}
    assert content_private(body, cfg) is True


def test_hardlinked_denylist_is_refused(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("linkedterm\n", encoding="utf-8")
    hard = tmp_path / "hard.txt"
    os.link(target, hard)
    with pytest.raises(OSError, match="not a private regular file"):
        load_denylist(_cfg(hard))


@pytest.mark.parametrize("kind", ["fifo", "directory"])
def test_non_regular_denylist_is_refused_without_hanging(tmp_path, kind):
    path = tmp_path / kind
    if kind == "fifo":
        os.mkfifo(path)
    else:
        path.mkdir()
    with pytest.raises(OSError, match="not a private regular file"):
        load_denylist(_cfg(path))


def test_oversized_denylist_is_refused(tmp_path):
    path = tmp_path / "deny.txt"
    path.write_bytes(b"a" * (CAP + 1) + b"\n")
    cfg = _cfg(path)
    with pytest.raises(OSError, match="cap"):
        load_denylist(cfg)
    body = {"messages": [{"role": "user", "content": "hello"}]}
    assert content_private(body, cfg) is True


def test_denylist_growing_past_cap_after_fstat_is_refused(tmp_path, monkeypatch):
    # The size check must not be the only bound: a file that grows (or
    # lies) between fstat and read is still read with a hard cap.
    path = tmp_path / "deny.txt"
    path.write_bytes(b"b" * (CAP + 100) + b"\n")
    real_fstat = os.fstat

    def lying_fstat(fd):
        info = real_fstat(fd)
        return types.SimpleNamespace(
            st_mode=stat.S_IFREG | 0o600, st_nlink=1, st_size=10,
            st_uid=info.st_uid, st_gid=info.st_gid)

    monkeypatch.setattr(os, "fstat", lying_fstat)
    with pytest.raises(OSError, match="cap"):
        load_denylist(_cfg(path))


def test_denylist_exactly_at_cap_still_loads(tmp_path):
    path = tmp_path / "deny.txt"
    filler = b"#" + b"x" * (CAP - len(b"\nterm\n") - 1)
    path.write_bytes(filler + b"\nterm\n")
    assert path.stat().st_size == CAP
    assert load_denylist(_cfg(path)) == ["term"]


def test_missing_denylist_still_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="is missing"):
        load_denylist(_cfg(tmp_path / "nope.txt"))


@pytest.mark.parametrize("cfg", [
    None,
    [],
    "cfg",
    {"security": "x"},
    {"security": ["redact_denylist"]},
    {"security": {"redact_denylist": "abc"}},
    {"security": {"redact_denylist": [123]}},
    {"security": {"redact_denylist": ["ok", None]}},
    {"security": {"redact_denylist_file": 123}},
    {"security": {"redact_denylist_file": True}},
    {"security": {"redact_denylist_file": "a\x00b"}},
])
def test_malformed_denylist_config_raises_oserror(cfg):
    with pytest.raises(OSError):
        load_denylist(cfg)


def test_well_formed_denylist_unchanged(tmp_path):
    path = tmp_path / "deny.txt"
    path.write_text("# comment\n\nalpha\n  longer-term  \nalpha\n",
                    encoding="utf-8")
    cfg = _cfg(path, terms=["beta", ""])
    # Longest first so overlapping terms redact completely.
    assert load_denylist(cfg) == ["longer-term", "alpha", "beta"]
    assert load_denylist({"security": None}) == []
    assert load_denylist({"security": {}}) == []
    assert load_denylist(_cfg(terms=("tuple-term",))) == ["tuple-term"]


def test_bom_denylist_first_term_and_comment(tmp_path):
    # Milk review #379: utf-8 decode left U+FEFF on the first line, so the
    # first term never redacted and a BOM comment became a bogus term.
    path = tmp_path / "deny.txt"
    path.write_bytes(b"\xef\xbb\xbfsecretterm\nsecond\n")
    assert load_denylist(_cfg(path)) == ["secretterm", "second"]
    path.write_bytes(b"\xef\xbb\xbf# note\nsecretterm\n")
    assert load_denylist(_cfg(path)) == ["secretterm"]


@pytest.mark.parametrize("cfg", [None, [], "cfg"])
def test_content_private_malformed_cfg_fails_closed(cfg):
    body = {"messages": [{"role": "user", "content": "hello"}]}
    assert content_private(body, cfg) is True
