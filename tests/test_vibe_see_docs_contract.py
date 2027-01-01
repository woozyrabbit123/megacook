"""Pin the documented SEE contract (docs/vibe-see.md) against the code.

The docs promise exit codes 0 PASS / 1 FAIL / 2 UNVERIFIED-or-error and
absolute screenshot paths in the report.  A requested review that errors
must never exit 0 just because the deterministic capture passed: that
would let a caller treat an unreviewed page as reviewed-and-passed.
"""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from megacook.vibe import see, visual_review

DOCS = Path(__file__).parents[1] / "docs" / "vibe-see.md"


def _report(verdict="PASS"):
    return {"stage": "see", "url": "http://127.0.0.1:9/",
            "deterministic_verdict": verdict,
            "screenshots": {"desktop": "x.png"}, "flow": {"desktop": [{"ok": True}]},
            "console_errors": [], "page_errors": [], "issues": [],
            "ok": verdict == "PASS"}


def _main(monkeypatch, tmp_path, verdict="PASS", spec=True, review=None):
    monkeypatch.setattr(see, "capture", lambda url, out, flow=None: _report(verdict))
    argv = ["--url", "http://127.0.0.1:9/", "--out", str(tmp_path)]
    if spec:
        spec_path = tmp_path / "spec.md"
        spec_path.write_text("A1 works", encoding="utf-8")
        argv += ["--spec", str(spec_path)]
    if review is not None:
        monkeypatch.setattr(visual_review, "review", review)
    return see.main(argv)


def _review_raises(report, spec_text, **kw):
    raise visual_review.ReviewError("no reviewer model returned a valid verdict")


@pytest.mark.parametrize("verdict,expected", [("PASS", 2), ("FAIL", 1)])
def test_requested_review_error_never_exits_pass(monkeypatch, tmp_path, capsys,
                                                verdict, expected):
    # Deterministic FAIL is already proved, so it stays 1; a deterministic
    # PASS with no review is UNVERIFIED/error (2), never PASS (0).
    rc = _main(monkeypatch, tmp_path, verdict=verdict, review=_review_raises)
    assert rc == expected
    assert "REVIEW ERROR:" in capsys.readouterr().err


def test_unreadable_spec_is_an_error_not_a_pass(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(see, "capture", lambda url, out, flow=None: _report("PASS"))
    rc = see.main(["--url", "http://127.0.0.1:9/", "--out", str(tmp_path),
                   "--spec", str(tmp_path / "missing-spec.md")])
    assert rc == 2
    assert "REVIEW ERROR:" in capsys.readouterr().err


@pytest.mark.parametrize("verdict,expected", [("PASS", 0), ("FAIL", 1),
                                              ("UNVERIFIED", 2)])
def test_review_verdict_exit_codes(monkeypatch, tmp_path, verdict, expected):
    def fake_review(report, spec_text, **kw):
        return {"verdict": verdict, "mode": "structure", "model": None, "issues": []}

    assert _main(monkeypatch, tmp_path, review=fake_review) == expected


@pytest.mark.parametrize("verdict,expected", [("PASS", 0), ("FAIL", 1)])
def test_capture_only_exit_codes(monkeypatch, tmp_path, verdict, expected):
    assert _main(monkeypatch, tmp_path, verdict=verdict, spec=False) == expected


def test_capture_report_paths_are_absolute_for_relative_out_dir(monkeypatch, tmp_path):
    page = SimpleNamespace(handlers={}, calls=[])
    page.set_default_timeout = lambda t: None
    page.on = lambda ev, cb: page.handlers.__setitem__(ev, cb)
    page.wait_for_timeout = lambda ms: None
    page.screenshot = lambda path=None, full_page=True: page.calls.append(path)
    page.goto = lambda url, wait_until=None, timeout=None: None
    page.evaluate = lambda js: {"document": {}, "clipped": [], "covered": [],
                                "offscreen": [], "low_contrast": [], "viewport": {}}
    context = SimpleNamespace(new_page=lambda: page, close=lambda: None)
    browser = SimpleNamespace(new_context=lambda **kw: context, close=lambda: None)
    pw = SimpleNamespace(chromium=SimpleNamespace(launch=lambda headless=True: browser))

    class _CM:
        def __enter__(self):
            return pw

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(see, "_playwright", lambda: (lambda: _CM()))
    monkeypatch.chdir(tmp_path)
    report = see.capture("http://127.0.0.1:9/", "shots", viewports=["desktop"],
                         wait_ms=0)
    assert Path(report["report_path"]).is_absolute()
    assert report["screenshots"], "expected at least the before-flow screenshot"
    assert all(Path(p).is_absolute() for p in report["screenshots"].values())
    assert all(Path(p).is_absolute() for p in page.calls)


def test_every_see_cli_flag_is_documented(capsys):
    documented = DOCS.read_text(encoding="utf-8")
    for main in (see.main, visual_review.main):
        with pytest.raises(SystemExit):
            main(["--help"])
        help_text = capsys.readouterr().out
        for flag in sorted(set(re.findall(r"--[a-z][a-z-]*", help_text))):
            if flag == "--help":
                continue
            assert flag in documented, f"{flag} is not mentioned in docs/vibe-see.md"
