"""Fail-closed containment for eval/lib/browser.mjs.

The grader serves an untrusted candidate workdir to headless Chromium and
writes screenshots into an artifacts dir. The static server must not serve
sibling-prefix or symlinked host files, screenshot names must not traverse
out of the artifacts dir, and a failed launch must reject promptly without
leaking the server, Chrome, or its temp profile dir.

These tests drive the real module with Node (skipped if Node is absent).
No Chromium is needed: launch-failure cases use a bogus/fake binary.
"""
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BROWSER = REPO / "eval" / "lib" / "browser.mjs"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not available")


def _run_node(tmp_path, script, env_extra=None, timeout=30):
    script_path = tmp_path / "probe.mjs"
    script_path.write_text(textwrap.dedent(script), encoding="utf-8")
    env = dict(os.environ)
    env["HOME"] = str(tmp_path / "home")
    env["TMPDIR"] = str(tmp_path / "tmp")
    (tmp_path / "home").mkdir(exist_ok=True)
    (tmp_path / "tmp").mkdir(exist_ok=True)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["node", str(script_path)],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        cwd=REPO,
    )


def test_static_server_refuses_sibling_prefix_and_symlink_escape(tmp_path):
    work = tmp_path / "work"
    evil = tmp_path / "work-evil"
    work.mkdir()
    evil.mkdir()
    (work / "index.html").write_text("<h1>app</h1>", encoding="utf-8")
    (work / "app.js").write_text("console.log(1)", encoding="utf-8")
    (evil / "secret.txt").write_text("SENTINEL-SECRET", encoding="utf-8")
    # Symlink file and symlinked dir planted in the candidate workdir.
    (work / "link.txt").symlink_to(evil / "secret.txt")
    (work / "linkdir").symlink_to(evil, target_is_directory=True)
    # Oversized regular file (sparse) and a FIFO must not be served/hang.
    with open(work / "huge.bin", "wb") as fh:
        fh.truncate(64 * 1024 * 1024)
    os.mkfifo(work / "pipe")
    (work / "subdir").mkdir()

    result = _run_node(
        tmp_path,
        f"""
        import http from "node:http";
        import {{ startStaticServer }} from {BROWSER.as_uri()!r};
        const {{ server, url }} = await startStaticServer({str(work)!r});
        const port = new URL(url).port;
        function raw(path) {{
          return new Promise((resolve, reject) => {{
            const req = http.request(
              {{ host: "127.0.0.1", port, path, method: "GET", timeout: 5000 }},
              (res) => {{
                let body = "";
                res.on("data", (c) => (body += c));
                res.on("end", () => resolve({{ status: res.statusCode, body }}));
              }},
            );
            req.on("timeout", () => req.destroy(new Error("request timeout: " + path)));
            req.on("error", reject);
            req.end();
          }});
        }}
        try {{
          const cases = {{}};
          for (const p of [
            "/index.html",
            "/app.js",
            "/some/spa/route",
            "/subdir",
            "/..%2fwork-evil%2fsecret.txt",
            "/%2e%2e%2fwork-evil%2fsecret.txt",
            "/link.txt",
            "/linkdir/secret.txt",
            "/huge.bin",
            "/pipe",
            "/missing.js",
            "/%E0%A4%A",
            "/%00",
          ]) {{
            const r = await raw(p);
            cases[p] = [r.status, r.body.includes("SENTINEL-SECRET"), r.body.slice(0, 40)];
          }}
          console.log(JSON.stringify(cases));
        }} finally {{
          server.closeAllConnections?.();
          await new Promise((r) => server.close(r));
        }}
        """,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    import json

    cases = json.loads(result.stdout.strip().splitlines()[-1])
    assert cases["/index.html"][0] == 200
    assert cases["/app.js"][0] == 200
    assert cases["/some/spa/route"][0] == 200  # SPA fallback preserved
    assert cases["/subdir"][0] == 200  # contained dir -> SPA fallback, as before
    for path in (
        "/..%2fwork-evil%2fsecret.txt",
        "/%2e%2e%2fwork-evil%2fsecret.txt",
        "/link.txt",
        "/linkdir/secret.txt",
    ):
        assert cases[path][0] in (403, 404), (path, cases[path])
        assert cases[path][1] is False, (path, cases[path])
    assert cases["/huge.bin"][0] == 413
    assert cases["/pipe"][0] in (403, 404)
    assert cases["/missing.js"][0] == 404
    assert cases["/%E0%A4%A"][0] == 400
    assert cases["/%00"][0] == 400


def test_screenshot_write_refuses_traversal_and_symlink_target(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    outside = tmp_path / "outside.png"
    outside.write_text("ORIGINAL", encoding="utf-8")
    (artifacts / "linked.png").symlink_to(outside)

    result = _run_node(
        tmp_path,
        f"""
        import {{ writeScreenshotFile }} from {BROWSER.as_uri()!r};
        const dir = {str(artifacts)!r};
        const png = Buffer.from("fake-png-bytes");
        const out = {{}};
        for (const name of ["../escape", "..%2fescape", "sub/shot", "/abs/shot", "", ".", "..", "linked", "ok-shot"]) {{
          try {{
            out[name] = ["ok", await writeScreenshotFile(dir, name, png)];
          }} catch (err) {{
            out[name] = ["err", String(err.message || err)];
          }}
        }}
        console.log(JSON.stringify(out));
        """,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    import json

    out = json.loads(result.stdout.strip().splitlines()[-1])
    for name in ("../escape", "..%2fescape", "sub/shot", "/abs/shot", "", ".", "..", "linked"):
        assert out[name][0] == "err", (name, out[name])
    assert out["ok-shot"][0] == "ok"
    assert (artifacts / "ok-shot.png").read_bytes() == b"fake-png-bytes"
    assert not (tmp_path / "escape.png").exists()
    assert outside.read_text(encoding="utf-8") == "ORIGINAL"


def test_launch_bogus_chromium_rejects_fast_and_leaks_no_profile_dir(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "index.html").write_text("<h1>app</h1>", encoding="utf-8")

    result = _run_node(
        tmp_path,
        f"""
        import {{ launchApp }} from {BROWSER.as_uri()!r};
        const started = Date.now();
        try {{
          await launchApp({str(work)!r}, {{ launchTimeoutMs: 3000 }});
          console.log(JSON.stringify({{ ok: true }}));
        }} catch (err) {{
          console.log(JSON.stringify({{ ok: false, ms: Date.now() - started, err: String(err.message || err) }}));
        }}
        """,
        env_extra={"EVAL_CHROMIUM": str(tmp_path / "no-such-chromium")},
        timeout=25,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    import json

    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["ok"] is False
    assert out["ms"] < 10000, out
    leaked = list((tmp_path / "tmp").glob("eval-chrome-*"))
    assert leaked == [], leaked


def test_launch_ws_handshake_hang_times_out_and_kills_chrome(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "index.html").write_text("<h1>app</h1>", encoding="utf-8")
    pid_file = tmp_path / "fake-chrome.pid"
    fake = tmp_path / "fake-chromium"
    # Fake Chrome: writes DevToolsActivePort pointing at a TCP listener that
    # accepts but never speaks WebSocket, then sleeps. Launch must time out,
    # kill this process, and remove the profile dir.
    fake.write_text(
        "#!/usr/bin/env node\n"
        + textwrap.dedent(
            f"""
            import net from "node:net";
            import fs from "node:fs";
            import path from "node:path";
            fs.writeFileSync({str(pid_file)!r}, String(process.pid));
            const dirArg = process.argv.find((a) => a.startsWith("--user-data-dir="));
            const dir = dirArg.slice("--user-data-dir=".length);
            const srv = net.createServer((sock) => {{ sock.on("error", () => {{}}); }});
            srv.listen(0, "127.0.0.1", () => {{
              fs.writeFileSync(path.join(dir, "DevToolsActivePort"),
                srv.address().port + "\\n/devtools/browser/fake\\n");
            }});
            setInterval(() => {{}}, 1000);
            """
        ),
        encoding="utf-8",
    )
    fake.chmod(0o755)

    result = _run_node(
        tmp_path,
        f"""
        import {{ launchApp }} from {BROWSER.as_uri()!r};
        const started = Date.now();
        try {{
          await launchApp({str(work)!r}, {{ launchTimeoutMs: 8000 }});
          console.log(JSON.stringify({{ ok: true }}));
        }} catch (err) {{
          console.log(JSON.stringify({{ ok: false, ms: Date.now() - started, err: String(err.message || err) }}));
        }}
        """,
        env_extra={"EVAL_CHROMIUM": str(fake)},
        timeout=25,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    import json
    import time

    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["ok"] is False
    assert out["ms"] < 14000, out
    assert list((tmp_path / "tmp").glob("eval-chrome-*")) == []
    pid = int(pid_file.read_text(encoding="utf-8"))
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        raise AssertionError(f"fake chrome pid {pid} still running after failed launch")
