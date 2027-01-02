"""Proof tests for eval/lib/app_static.mjs offline/bounds hardening.

On main these fail: unquoted src / srcset / form action / meta refresh /
JS fetch sail through the offline check, dot-entries are skipped,
index.html symlinks to host files are read as the candidate page, and
the walk/read/`node --check` are unbounded. After the fix every fixture
fails closed quickly and the golden apps still pass.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

# Every test drives app_static.mjs through node; the clean-container CI
# job (python:3.12-slim) has no node, so skip there instead of failing
# with FileNotFoundError. Jobs with node still run the full checks.
pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="node not installed"
)

REPO = Path(__file__).resolve().parents[1]
APP_STATIC = REPO / "eval" / "lib" / "app_static.mjs"

PAGE = (
    "<html><head><title>t</title></head><body>"
    + "<p>hello world, this is a candidate app page with enough text.</p>" * 3
    + "{extra}</body></html>"
)


def run_checks(workdir: Path) -> dict:
    script = (
        f'import {{ staticChecks }} from {json.dumps(APP_STATIC.as_uri())};'
        f"const out = staticChecks({json.dumps(str(workdir))}, 't');"
        "console.log(JSON.stringify(out));"
    )
    res = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True, text=True, timeout=30,
    )
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    return {c["id"].removeprefix("t-"): c for c in out["checks"]}


def make_app(tmp_path: Path, extra: str = "", files: dict | None = None) -> Path:
    app = tmp_path / "app"
    app.mkdir()
    (app / "index.html").write_text(PAGE.format(extra=extra))
    for name, content in (files or {}).items():
        p = app / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    return app


@pytest.mark.parametrize("extra", [
    "<script src=https://evil.example/x.js></script>",          # unquoted
    "<script src='//evil.example/x.js'></script>",              # protocol-relative
    "<img srcset='https://evil.example/y.png 1x'>",             # srcset
    "<form action='https://evil.example/submit'></form>",       # form action
    "<base href='https://evil.example/'>",                      # base
    "<meta http-equiv='refresh' content='0;url=https://evil.example/'>",
    "<style>@import 'https://evil.example/a.css';</style>",     # CSS import
    "<style>body{background:url(//evil.example/a.png)}</style>",
    "<script>fetch('https://evil.example/api')</script>",       # inline JS
    "<button onclick=\"fetch('https://evil.example/x')\">go</button>",
])
def test_offline_bypasses_fail(tmp_path, extra):
    checks = run_checks(make_app(tmp_path, extra))
    assert checks["offline"]["ok"] is False
    assert "evil.example" in checks["offline"]["detail"]


def test_js_file_fetch_fails_offline(tmp_path):
    app = make_app(tmp_path, files={"app.js": "import('https://evil.example/m.js');\n"})
    checks = run_checks(app)
    assert checks["offline"]["ok"] is False
    assert "evil.example" in checks["offline"]["detail"]


def test_hidden_dir_is_checked(tmp_path):
    app = make_app(tmp_path, files={
        ".hidden/evil.html": "<script src=https://evil.example/x.js></script>",
    })
    checks = run_checks(app)
    assert checks["offline"]["ok"] is False


def test_index_symlink_to_host_file_refused(tmp_path):
    sentinel = tmp_path / "sentinel.html"
    sentinel.write_text(PAGE.format(extra="SENTINEL-SECRET"))
    app = tmp_path / "app"
    app.mkdir()
    os.symlink(sentinel, app / "index.html")
    checks = run_checks(app)
    assert checks["index-html"]["ok"] is False
    assert all("SENTINEL-SECRET" not in c["detail"] for c in checks.values())


def test_symlinked_file_refused_not_read(tmp_path):
    sentinel = tmp_path / "sentinel.html"
    sentinel.write_text("<script src='https://evil.example/x.js'></script>SENTINEL")
    app = make_app(tmp_path)
    os.symlink(sentinel, app / "link.html")
    checks = run_checks(app)
    assert checks["workdir-bounds"]["ok"] is False
    assert all("SENTINEL" not in c["detail"] for c in checks.values())


def test_oversized_and_wide_workdir_fails_closed(tmp_path):
    app = make_app(tmp_path)
    (app / "big.html").write_text("x" * (3 * 1024 * 1024))
    checks = run_checks(app)
    assert checks["workdir-bounds"]["ok"] is False

    wide = tmp_path / "wide"
    wide.mkdir()
    (wide / "index.html").write_text(PAGE.format(extra=""))
    for i in range(600):
        (wide / f"f{i}.js").write_text("const x = 1;\n")
    checks = run_checks(wide)
    assert checks["workdir-bounds"]["ok"] is False
    assert checks["js-syntax"]["ok"] is False


def test_deep_tree_fails_closed(tmp_path):
    app = make_app(tmp_path)
    deep = app
    for i in range(12):
        deep = deep / f"d{i}"
    deep.mkdir(parents=True)
    (deep / "evil.html").write_text("<script src=https://evil.example/x.js></script>")
    checks = run_checks(app)
    assert checks["workdir-bounds"]["ok"] is False


def test_plain_text_url_mention_still_passes(tmp_path):
    app = make_app(
        tmp_path,
        "<p>Docs live at https://example.com/docs for reference.</p>"
        "<script>const label = 'see https://example.com for help';</script>",
    )
    checks = run_checks(app)
    assert checks["offline"]["ok"] is True
    assert checks["index-html"]["ok"] is True


def test_golden_apps_still_pass():
    goldens = sorted((REPO / "eval" / "tasks").glob("a0*/golden"))
    assert len(goldens) == 4
    for golden in goldens:
        checks = run_checks(golden)
        assert all(c["ok"] for c in checks.values()), (golden, checks)
