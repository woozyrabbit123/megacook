"""Offline cache-integrity audit: hash-only, deletes nothing, fail closed."""
from __future__ import annotations

import hashlib
import json
import os
import stat

import pytest

from megacook.cache import ResponseCache
from megacook.cache_integrity import audit_cache_directory, format_cache_integrity_report

NOW = 1_700_000_000.0
SECRET = "zebra-answer-content-9173"


def record(key="key-a", expires=NOW + 100, content="a public answer", **extra):
    rec = {
        "key": key,
        "expires": expires,
        "value": {
            "model": "prov/model-x",
            "body": {"choices": [{"message": {"role": "assistant", "content": content}}]},
        },
    }
    rec.update(extra)
    return rec


def write(directory, rec, name=None, mode=0o600):
    if name is None:
        name = hashlib.sha256(rec["key"].encode()).hexdigest() + ".json"
    path = directory / name
    path.write_text(json.dumps(rec), encoding="utf-8")
    os.chmod(path, mode)
    return path


def snapshot(directory):
    out = {}
    for path in sorted(directory.iterdir()):
        info = path.lstat()
        out[path.name] = (stat.S_IFMT(info.st_mode), info.st_size,
                          path.read_bytes() if stat.S_ISREG(info.st_mode) else None)
    return out


def reasons(report):
    return sorted(r for entry in report["entries"] for r in entry["reasons"])


def test_legit_persisted_entry_is_kept_and_nothing_is_echoed(tmp_path):
    cache = ResponseCache(ttl_seconds=300, clock=lambda: NOW, directory=tmp_path)
    cache.put("opaque-key-1", {"model": "prov/model-x", "body": {
        "choices": [{"message": {"role": "assistant", "content": SECRET}}]}})
    before = snapshot(tmp_path)
    report = audit_cache_directory(tmp_path, now=NOW + 1, ttl_seconds=300)
    assert report["ok"] is True
    assert report["plan"]["keep"] and report["plan"]["quarantine"] == []
    assert report["deletes_nothing"] is True and report["content_echoed"] is False
    blob = json.dumps(report) + format_cache_integrity_report(report)
    assert SECRET not in blob and "opaque-key-1" not in blob and "model-x" not in blob
    assert str(tmp_path) not in blob
    assert snapshot(tmp_path) == before


def test_expired_and_beyond_ttl_are_quarantined_not_deleted(tmp_path):
    write(tmp_path, record("old", expires=NOW - 1))
    write(tmp_path, record("forever", expires=NOW + 10_000))
    write(tmp_path, record("fresh"))
    before = snapshot(tmp_path)
    report = audit_cache_directory(tmp_path, now=NOW, ttl_seconds=300)
    assert report["ok"] is False
    assert report["counts"]["expired"] == 1
    assert report["counts"]["expiry_beyond_ttl"] == 1
    assert len(report["plan"]["keep"]) == 1
    assert len(report["plan"]["quarantine"]) == 2
    assert snapshot(tmp_path) == before


def test_orphans_filename_mismatch_stray_file_and_unknown_key(tmp_path):
    write(tmp_path, record("known"))
    write(tmp_path, record("mismatch"), name="0" * 64 + ".json")
    write(tmp_path, record("stray"), name="notes.txt")
    report = audit_cache_directory(tmp_path, now=NOW, known_keys={"known", "mismatch"})
    # mismatch + stray are filename orphans; stray is also not a known key.
    assert report["counts"]["orphan"] == 2
    assert len(report["plan"]["keep"]) == 1
    # Without a known-key set the same stray is still an orphan by name.
    report2 = audit_cache_directory(tmp_path, now=NOW)
    assert report2["counts"]["orphan"] == 2


def test_corrupt_entries_are_counted_never_crash(tmp_path):
    (tmp_path / ("a" * 64 + ".json")).write_text("{not json", encoding="utf-8")
    dup = tmp_path / ("b" * 64 + ".json")
    dup.write_text('{"key": "x", "key": "y", "expires": 1, "value": {}}', encoding="utf-8")
    nan = record("nan", expires=float("nan"))
    write(tmp_path, nan)  # json.dumps emits the NaN literal strict parsing rejects
    bad = record("badbody")
    bad["value"]["body"] = {"error": {"message": SECRET}, "choices": []}
    write(tmp_path, bad)
    write(tmp_path, record("huge", content="x" * 5000))
    for path in tmp_path.iterdir():
        os.chmod(path, 0o600)
    report = audit_cache_directory(tmp_path, now=NOW, max_bytes=1024)
    assert report["counts"]["corrupt"] >= 4
    assert report["counts"]["oversized"] == 1
    assert report["plan"]["keep"] == []
    assert SECRET not in json.dumps(report)


def test_symlink_and_fifo_are_refused_without_following_or_blocking(tmp_path):
    outside = tmp_path.parent / "outside-secret.txt"
    outside.write_text(SECRET, encoding="utf-8")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    os.symlink(outside, cache_dir / ("c" * 64 + ".json"))
    os.mkfifo(cache_dir / ("d" * 64 + ".json"))
    write(cache_dir, record("good"))
    before = snapshot(cache_dir)
    report = audit_cache_directory(cache_dir, now=NOW)
    assert report["counts"]["refused_symlink"] == 1
    assert report["counts"]["refused_non_regular"] == 1
    assert len(report["plan"]["keep"]) == 1
    assert SECRET not in json.dumps(report)
    assert snapshot(cache_dir) == before
    assert outside.read_text(encoding="utf-8") == SECRET


def test_private_answer_and_persisted_prompt_flagged_not_shown(tmp_path):
    write(tmp_path, record("priv", content="my health has been bad, mail me at a.person@example.org"))
    write(tmp_path, record("prompt", request={
        "messages": [{"role": "user", "content": SECRET + " my diagnosis"}]}))
    report = audit_cache_directory(tmp_path, now=NOW)
    assert report["counts"]["private_content"] == 2
    assert report["counts"]["unexpected_fields"] == 1
    assert report["plan"]["keep"] == []
    blob = json.dumps(report) + format_cache_integrity_report(report)
    assert SECRET not in blob and "example.org" not in blob and "diagnosis" not in blob


def test_opt_out_and_private_trust_provenance_are_violations(tmp_path):
    write(tmp_path, record("optout", request={"cache": False, "messages": []},
                           headers={"Cache-Control": "no-store"}))
    write(tmp_path, record("trust", metadata={"trust": "private"}))
    write(tmp_path, record("clean"))
    report = audit_cache_directory(tmp_path, now=NOW)
    assert report["counts"]["opt_out_violation"] == 1
    assert report["counts"]["private_content"] == 1
    assert len(report["plan"]["keep"]) == 1
    assert "no-store" not in json.dumps(report)


def test_permissive_mode_and_hardlink_and_duplicate_key(tmp_path):
    write(tmp_path, record("loose"), mode=0o644)
    write(tmp_path, record("dup"))
    write(tmp_path, record("dup"), name="f" * 64 + ".json")
    first = write(tmp_path, record("linked"))
    os.link(first, tmp_path / ("e" * 64 + ".json"))
    report = audit_cache_directory(tmp_path, now=NOW)
    assert report["counts"]["permissive_mode"] == 1
    assert report["counts"]["hardlink"] == 2
    assert report["counts"]["duplicate_key"] == 1
    assert len(report["plan"]["keep"]) == 1  # first copy of the duplicated key


def test_over_capacity_keeps_newest_suffix_only(tmp_path):
    paths = []
    for i in range(3):
        path = write(tmp_path, record(f"k{i}", content="x" * 200))
        os.utime(path, (NOW + i, NOW + i))
        paths.append(path)
    report = audit_cache_directory(tmp_path, now=NOW, max_entries=2, max_bytes=10_000)
    assert report["counts"]["over_capacity"] == 1
    assert len(report["plan"]["keep"]) == 2
    # Byte cap: newest fits, everything older is excess (no skipping).
    report = audit_cache_directory(tmp_path, now=NOW, max_entries=10, max_bytes=400)
    assert len(report["plan"]["keep"]) == 1
    assert report["counts"]["over_capacity"] == 2


def test_directory_states_and_empty_directory(tmp_path):
    missing = audit_cache_directory(tmp_path / "nope", now=NOW)
    assert missing["ok"] is False and missing["directory_status"] == "missing"
    assert missing["entries"] == []
    real = tmp_path / "real"
    real.mkdir()
    os.chmod(real, 0o700)
    assert audit_cache_directory(real, now=NOW)["ok"] is True
    link = tmp_path / "link"
    os.symlink(real, link)
    linked = audit_cache_directory(link, now=NOW)
    assert linked["directory_status"] == "symlink" and linked["ok"] is False
    a_file = tmp_path / "file"
    a_file.write_text("x", encoding="utf-8")
    assert audit_cache_directory(a_file, now=NOW)["directory_status"] == "not_directory"


def test_truncation_is_reported_and_validation_fails_closed(tmp_path):
    for i in range(3):
        write(tmp_path, record(f"t{i}"))
    report = audit_cache_directory(tmp_path, now=NOW, max_scan=2)
    assert report["truncated"] is True and report["ok"] is False
    assert report["scanned"] == 2
    for kwargs in ({"ttl_seconds": 0}, {"ttl_seconds": float("nan")},
                   {"max_entries": 0}, {"max_bytes": True}, {"now": float("inf")},
                   {"max_scan": 0}, {"cfg": []}):
        with pytest.raises(ValueError):
            audit_cache_directory(tmp_path, **{"now": NOW, **kwargs})


def test_format_is_deterministic_hash_only_and_rejects_forged_reports(tmp_path):
    write(tmp_path, record("good"))
    write(tmp_path, record("old", expires=NOW - 5))
    report = audit_cache_directory(tmp_path, now=NOW)
    text = format_cache_integrity_report(report)
    assert text == format_cache_integrity_report(report)
    assert "quarantine" in text and "expired" in text
    forged = json.loads(json.dumps(report))
    forged["entries"][0]["reasons"] = [SECRET]
    with pytest.raises(ValueError):
        format_cache_integrity_report(forged)
    forged = json.loads(json.dumps(report))
    forged["directory_status"] = SECRET
    with pytest.raises(ValueError):
        format_cache_integrity_report(forged)


def test_hostile_huge_expiry_prompt_field_and_nested_opt_out(tmp_path):
    os.chmod(tmp_path, 0o700)
    huge = record("huge-exp")
    huge["expires"] = 10 ** 400
    write(tmp_path, huge)
    write(tmp_path, record("promptfield", prompt=SECRET))
    write(tmp_path, record("nested", metadata={"headers": {"X-Megacook-Cache": "bypass"}}))
    report = audit_cache_directory(tmp_path, now=NOW)
    assert report["counts"]["corrupt"] == 1
    assert report["counts"]["private_content"] == 1
    assert report["counts"]["opt_out_violation"] == 1
    assert SECRET not in json.dumps(report)
    json.dumps(report, allow_nan=False)  # report is strict-JSON safe


def test_permissive_directory_is_flagged(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    os.chmod(real, 0o755)
    report = audit_cache_directory(real, now=NOW)
    assert report["directory_mode_permissive"] is True
    assert report["ok"] is False
    os.chmod(real, 0o700)
    assert audit_cache_directory(real, now=NOW)["ok"] is True
