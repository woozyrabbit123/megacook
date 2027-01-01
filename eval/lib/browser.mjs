// Minimal headless-Chromium harness for grading static web apps.
// Pure Node (>=22) built-ins only: node:http, node:child_process, global fetch and WebSocket.
// No npm packages, no Playwright install required. It speaks Chrome DevTools Protocol directly.
//
// Public API (used by eval/tasks/*/grade/run.mjs):
//   const app = await launchApp(workdir, {artifactsDir, taskId});
//   await app.fill(testid, text); await app.click(testid); await app.text(testid);
//   await app.eval(expr); await app.reload(); await app.setViewport(w,h); await app.screenshot(name);
//   app.consoleErrors; await app.close();
//
// Containment: the workdir is untrusted candidate code. The static server
// only serves regular files whose real path stays inside the resolved
// workdir (no sibling-prefix, symlink, FIFO or oversized escapes), screenshot
// names are basename-only and never follow a symlinked target, and every
// launch failure cleans up server + Chrome + profile dir within a bounded
// time. Note: candidate JS network access is not policed here (--no-sandbox
// Chromium is required in this environment); goto() is same-origin only.

import http from "node:http";
import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import { spawn } from "node:child_process";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".htm": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
};

const MAX_STATIC_BYTES = 16 * 1024 * 1024;
const MAX_SCREENSHOT_BYTES = 64 * 1024 * 1024;
const MAX_CONSOLE_ERRORS = 100;
const MAX_CONSOLE_ERROR_CHARS = 2000;
const DEFAULT_LAUNCH_TIMEOUT_MS = 20000;

function isContained(root, file) {
  if (root === path.sep) return file.startsWith(path.sep);
  return file === root || file.startsWith(root + path.sep);
}

export function findChromium() {
  if (process.env.EVAL_CHROMIUM) return process.env.EVAL_CHROMIUM;
  const cache = path.join(os.homedir(), ".cache", "ms-playwright");
  let entries = [];
  try {
    entries = fs.readdirSync(cache);
  } catch {
    return null;
  }
  const candidates = [];
  for (const e of entries) {
    if (e.startsWith("chromium_headless_shell-")) {
      candidates.push(path.join(cache, e, "chrome-headless-shell-linux64", "chrome-headless-shell"));
    }
    if (e.startsWith("chromium-")) {
      candidates.push(path.join(cache, e, "chrome-linux64", "chrome"));
    }
  }
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return null;
}

// Read one file that must stay inside rootReal after symlink resolution.
// Returns {status, data?, ext?}; never follows a final-component symlink,
// never opens non-regular files (FIFO/device/dir), never reads oversized.
async function readContainedFile(rootReal, file) {
  let real;
  try {
    real = await fsp.realpath(file);
  } catch (err) {
    if (err && (err.code === "ENOENT" || err.code === "ENOTDIR")) return { status: 404 };
    return { status: 403 };
  }
  if (!isContained(rootReal, real)) return { status: 403 };
  let handle;
  try {
    // O_NONBLOCK so opening a FIFO refuses via stat instead of hanging.
    const flags = fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW || 0) | (fs.constants.O_NONBLOCK || 0);
    handle = await fsp.open(real, flags);
    const st = await handle.stat();
    // A contained directory is a 404 so extension-less routes keep their
    // SPA fallback; FIFO/device/socket targets are refused outright.
    if (st.isDirectory()) return { status: 404 };
    if (!st.isFile()) return { status: 403 };
    if (st.size > MAX_STATIC_BYTES) return { status: 413 };
    const data = await handle.readFile();
    if (data.length > MAX_STATIC_BYTES) return { status: 413 };
    return { status: 200, data, ext: path.extname(real).toLowerCase() };
  } catch (err) {
    if (err && (err.code === "ENOENT" || err.code === "ENOTDIR")) return { status: 404 };
    return { status: 403 };
  } finally {
    if (handle) await handle.close().catch(() => {});
  }
}

// Exported for tests; grader call sites go through launchApp().
export async function startStaticServer(root) {
  const rootReal = await fsp.realpath(path.resolve(String(root)));
  const rootStat = await fsp.stat(rootReal);
  if (!rootStat.isDirectory()) throw new Error("workdir is not a directory");
  const server = http.createServer(async (req, res) => {
    const fail = (status, text) => {
      if (!res.headersSent) res.writeHead(status, { "content-type": "text/plain" });
      res.end(req.method === "HEAD" ? undefined : text);
    };
    try {
      if (req.method !== "GET" && req.method !== "HEAD") {
        fail(405, "method not allowed");
        return;
      }
      let rel;
      try {
        rel = decodeURIComponent(new URL(req.url, "http://127.0.0.1").pathname);
      } catch {
        fail(400, "bad request");
        return;
      }
      if (rel.includes("\0")) {
        fail(400, "bad request");
        return;
      }
      if (rel === "/favicon.ico") {
        res.writeHead(200, { "content-type": "image/x-icon", "cache-control": "max-age=60" });
        res.end(req.method === "HEAD" ? undefined : Buffer.alloc(0));
        return;
      }
      if (rel.endsWith("/")) rel += "index.html";
      // Resolve against the real root, then require a separator boundary:
      // a bare startsWith(root) would admit sibling dirs like work-evil/.
      const file = path.resolve(rootReal, `.${rel.startsWith("/") ? rel : `/${rel}`}`);
      if (!isContained(rootReal, file)) {
        fail(403, "forbidden");
        return;
      }
      let result = await readContainedFile(rootReal, file);
      if (result.status === 404 && !path.extname(rel)) {
        // SPA fallback to index.html for extension-less paths, through the
        // same containment checks (a symlinked index.html must not escape).
        result = await readContainedFile(rootReal, path.join(rootReal, "index.html"));
        if (result.status !== 200) {
          fail(404, "not found");
          return;
        }
      }
      if (result.status !== 200) {
        fail(result.status, result.status === 413 ? "too large" : result.status === 403 ? "forbidden" : "not found");
        return;
      }
      res.writeHead(200, {
        "content-type": MIME[result.ext] || "application/octet-stream",
        "content-length": result.data.length,
      });
      res.end(req.method === "HEAD" ? undefined : result.data);
    } catch {
      fail(500, "internal error");
    }
  });
  server.headersTimeout = 10000;
  server.requestTimeout = 30000;
  server.maxConnections = 128;
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      server.removeListener("error", reject);
      resolve();
    });
  });
  const port = server.address().port;
  return { server, url: `http://127.0.0.1:${port}/` };
}

function screenshotFileName(name) {
  const raw = String(name ?? "");
  const fileName = raw.endsWith(".png") ? raw : `${raw}.png`;
  // Basename-only, conservative charset: refuses separators, "..", absolute
  // paths, %-encoded traversal and dotfiles. Grader names look like
  // "a01-habit-tracker-desktop.png".
  if (
    fileName.length > 255 ||
    !/^[A-Za-z0-9][A-Za-z0-9._-]*\.png$/.test(fileName) ||
    fileName.includes("..")
  ) {
    throw new Error(`invalid screenshot name: ${JSON.stringify(raw)}`);
  }
  return fileName;
}

// Exported for tests; app.screenshot() captures then delegates here.
export async function writeScreenshotFile(artifactsDir, name, data) {
  const fileName = screenshotFileName(name);
  if (!Buffer.isBuffer(data) || data.length > MAX_SCREENSHOT_BYTES) {
    throw new Error("invalid screenshot data");
  }
  const dirInput = path.resolve(String(artifactsDir || os.tmpdir()));
  await fsp.mkdir(dirInput, { recursive: true });
  const dirReal = await fsp.realpath(dirInput);
  if (!(await fsp.stat(dirReal)).isDirectory()) throw new Error("artifacts dir is not a directory");
  const file = path.join(dirReal, fileName);
  if (!isContained(dirReal, file)) throw new Error(`invalid screenshot name: ${JSON.stringify(String(name))}`);
  // O_NOFOLLOW: refuse a pre-planted symlinked target instead of writing
  // through it; O_TRUNC only ever truncates a regular file inside dirReal.
  const flags =
    fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_TRUNC | (fs.constants.O_NOFOLLOW || 0) | (fs.constants.O_NONBLOCK || 0);
  const handle = await fsp.open(file, flags, 0o600);
  try {
    if (!(await handle.stat()).isFile()) throw new Error("screenshot target is not a regular file");
    await handle.writeFile(data);
  } finally {
    await handle.close().catch(() => {});
  }
  return file;
}

class CDP {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = [];
    ws.addEventListener("message", (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject, timer } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        clearTimeout(timer);
        if (msg.error) reject(new Error(`${msg.error.message} (${msg.error.code})`));
        else resolve(msg.result ?? {});
      } else if (msg.method) {
        for (const l of this.listeners) l(msg);
      }
    });
    ws.addEventListener("close", () => {
      for (const { reject, timer } of this.pending.values()) {
        clearTimeout(timer);
        reject(new Error("CDP websocket closed"));
      }
      this.pending.clear();
    });
  }
  send(method, params = {}, sessionId) {
    const id = this.nextId++;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error(`CDP timeout: ${method}`));
        }
      }, 20000);
      this.pending.set(id, { resolve, reject, timer });
      try {
        this.ws.send(JSON.stringify(payload));
      } catch (err) {
        this.pending.delete(id);
        clearTimeout(timer);
        reject(err);
      }
    });
  }
  on(fn) {
    this.listeners.push(fn);
  }
}

function boundedTimeoutMs(value) {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) return DEFAULT_LAUNCH_TIMEOUT_MS;
  return Math.min(Math.max(Math.floor(n), 100), 60000);
}

function waitForExit(proc, ms) {
  if (!proc || proc.exitCode !== null || proc.signalCode !== null) return Promise.resolve();
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    proc.once("exit", () => {
      clearTimeout(timer);
      resolve();
    });
    proc.once("error", () => {
      clearTimeout(timer);
      resolve();
    });
  });
}

async function closeServer(server) {
  if (!server) return;
  try {
    server.closeAllConnections?.();
  } catch {}
  await Promise.race([
    new Promise((resolve) => {
      try {
        server.close(() => resolve());
      } catch {
        resolve();
      }
    }),
    new Promise((resolve) => setTimeout(resolve, 2000).unref?.()),
  ]);
}

export async function launchApp(workdir, opts = {}) {
  if (!opts || typeof opts !== "object" || Array.isArray(opts)) throw new Error("invalid launch options");
  const chrome = findChromium();
  if (!chrome) {
    const err = new Error("no chromium binary found (set EVAL_CHROMIUM or install Playwright chromium)");
    err.code = "NO_CHROMIUM";
    throw err;
  }
  const launchTimeoutMs = boundedTimeoutMs(opts.launchTimeoutMs);
  let server = null;
  let userDataDir = null;
  let proc = null;
  let ws = null;
  const cleanup = async () => {
    try {
      ws?.close();
    } catch {}
    if (proc && proc.exitCode === null && proc.signalCode === null) {
      try {
        proc.kill("SIGKILL");
      } catch {}
      await waitForExit(proc, 5000);
    }
    await closeServer(server);
    if (userDataDir) await fsp.rm(userDataDir, { recursive: true, force: true }).catch(() => {});
  };
  try {
    const started = await startStaticServer(path.resolve(String(workdir)));
    server = started.server;
    const url = started.url;
    userDataDir = await fsp.mkdtemp(path.join(os.tmpdir(), "eval-chrome-"));
    proc = spawn(
      chrome,
      [
        "--remote-debugging-port=0",
        `--user-data-dir=${userDataDir}`,
        "--no-sandbox",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        "--hide-scrollbars",
        "--no-first-run",
        "--disable-extensions",
        "--window-size=1280,800",
        "about:blank",
      ],
      { stdio: "ignore" },
    );
    let spawnError = null;
    let procExited = false;
    proc.on("error", (err) => {
      spawnError = err;
    });
    proc.on("exit", () => {
      procExited = true;
    });

    const portFile = path.join(userDataDir, "DevToolsActivePort");
    let browserWs = null;
    const deadline = Date.now() + launchTimeoutMs;
    while (Date.now() < deadline) {
      if (spawnError) throw new Error(`failed to launch chromium: ${spawnError.message}`);
      if (procExited) throw new Error("chromium exited before exposing a DevTools endpoint");
      try {
        const text = fs.readFileSync(portFile, "utf8").split("\n");
        const port = (text[0] || "").trim();
        const wsPath = (text[1] || "").trim();
        if (/^\d+$/.test(port) && Number(port) >= 1 && Number(port) <= 65535 && /^\/[^\s]*$/.test(wsPath)) {
          browserWs = `ws://127.0.0.1:${port}${wsPath}`;
          break;
        }
      } catch {}
      await new Promise((r) => setTimeout(r, 50));
    }
    if (!browserWs) throw new Error("chromium did not expose a DevTools endpoint");

    ws = new WebSocket(browserWs);
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("CDP websocket handshake timeout")), Math.min(launchTimeoutMs, 5000));
      ws.addEventListener(
        "open",
        () => {
          clearTimeout(timer);
          resolve();
        },
        { once: true },
      );
      ws.addEventListener(
        "error",
        () => {
          clearTimeout(timer);
          reject(new Error("CDP websocket error"));
        },
        { once: true },
      );
      ws.addEventListener(
        "close",
        () => {
          clearTimeout(timer);
          reject(new Error("CDP websocket closed during handshake"));
        },
        { once: true },
      );
    });
    const cdp = new CDP(ws);

    const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
    const send = (method, params = {}) => cdp.send(method, params, sessionId);

    const consoleErrors = [];
    const pushConsoleError = (text) => {
      if (consoleErrors.length >= MAX_CONSOLE_ERRORS) return;
      consoleErrors.push(String(text).slice(0, MAX_CONSOLE_ERROR_CHARS));
    };
    cdp.on((msg) => {
      if (msg.sessionId !== sessionId) return;
      if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") {
        pushConsoleError(
          (msg.params.args || [])
            .map((a) => a.value ?? a.description ?? a.unserializableValue ?? "")
            .join(" "),
        );
      } else if (msg.method === "Runtime.exceptionThrown") {
        const d = msg.params.exceptionDetails || {};
        pushConsoleError(`exception: ${d.text || ""} ${d.exception?.description || ""}`.trim());
      } else if (msg.method === "Log.entryAdded") {
        const e = msg.params.entry || {};
        if (e.level === "error") pushConsoleError(`log: ${e.text || ""}`);
      }
    });

    await send("Page.enable");
    await send("Runtime.enable");
    await send("Log.enable");

    let loadResolvers = [];
    cdp.on((msg) => {
      if (msg.sessionId === sessionId && msg.method === "Page.loadEventFired") {
        const rs = loadResolvers;
        loadResolvers = [];
        for (const r of rs) r();
      }
    });
    const waitLoad = (ms = 10000) =>
      new Promise((resolve) => {
        const done = () => {
          clearTimeout(t);
          resolve();
        };
        const t = setTimeout(done, ms);
        loadResolvers.push(done);
      });

    await send("Page.addScriptToEvaluateOnNewDocument", {
      source: `
        window.__evalConsole = window.__evalConsole || [];
      `,
    });

    let closePromise = null;
    const app = {
      url,
      consoleErrors,
      async goto(rel = "") {
        const target = new URL(String(rel), url);
        if (target.origin !== new URL(url).origin) {
          throw new Error(`goto refused for non-local URL: ${target.origin}`);
        }
        const p = waitLoad();
        await send("Page.navigate", { url: target.href });
        await p;
        // settle: wait until document.readyState is complete
        await app
          .eval("document.readyState")
          .then((s) => {
            if (s !== "complete") return new Promise((r) => setTimeout(r, 150));
          })
          .catch(() => {});
        await new Promise((r) => setTimeout(r, 60));
      },
      async eval(expression) {
        const res = await send("Runtime.evaluate", {
          expression,
          returnByValue: true,
          awaitPromise: true,
          userGesture: true,
        });
        if (res.exceptionDetails) {
          const d = res.exceptionDetails;
          throw new Error(`page eval failed: ${d.text || ""} ${d.exception?.description || ""}`.trim());
        }
        return res.result ? res.result.value : undefined;
      },
      async setViewport(width, height) {
        await send("Emulation.setDeviceMetricsOverride", {
          width,
          height,
          deviceScaleFactor: 1,
          mobile: width < 600,
        });
      },
      async reload() {
        const p = waitLoad();
        await send("Page.reload", { ignoreCache: true });
        await p;
        await new Promise((r) => setTimeout(r, 60));
      },
      async screenshot(name) {
        screenshotFileName(name); // fail fast before capturing
        const shot = await send("Page.captureScreenshot", { format: "png" });
        if (!shot || typeof shot.data !== "string") throw new Error("screenshot capture returned no data");
        return writeScreenshotFile(opts.artifactsDir || os.tmpdir(), name, Buffer.from(shot.data, "base64"));
      },
      async close() {
        if (!closePromise) {
          closePromise = (async () => {
            try {
              await Promise.race([
                cdp.send("Target.closeTarget", { targetId }),
                new Promise((resolve) => setTimeout(resolve, 2000).unref?.()),
              ]);
            } catch {}
            await cleanup();
          })();
        }
        return closePromise;
      },
    };
    return app;
  } catch (err) {
    await cleanup();
    throw err;
  }
}

// --- convenience DOM helpers expressed via Runtime.evaluate -------------------

export function testidSelector(testid) {
  return `[data-testid="${String(testid).replace(/"/g, '\\"')}"]`;
}

export async function fill(app, testid, text) {
  const sel = JSON.stringify(testidSelector(testid));
  const val = JSON.stringify(String(text));
  const out = await app.eval(`(() => {
    const el = document.querySelector(${sel});
    if (!el) return { ok: false, err: "missing element ${testid}" };
    el.focus();
    const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, "value").set;
    setter.call(el, ${val});
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
    el.dispatchEvent(new Event("keyup", { bubbles: true }));
    return { ok: true, value: el.value };
  })()`);
  if (!out || !out.ok) throw new Error(out?.err || `fill failed for ${testid}`);
  return out;
}

export async function click(app, testid, index = 0) {
  const sel = JSON.stringify(testidSelector(testid));
  const out = await app.eval(`(() => {
    const els = Array.from(document.querySelectorAll(${sel}));
    const el = els[${index}];
    if (!el) return { ok: false, err: "missing element ${testid}[${index}]", count: els.length };
    if (el.disabled) return { ok: false, err: "element ${testid}[${index}] is disabled" };
    el.click();
    return { ok: true, count: els.length };
  })()`);
  if (!out || !out.ok) throw new Error(out?.err || `click failed for ${testid}`);
  return out;
}

export async function count(app, testid) {
  return app.eval(`document.querySelectorAll(${JSON.stringify(testidSelector(testid))}).length`);
}

export async function text(app, testid, index = 0) {
  const sel = JSON.stringify(testidSelector(testid));
  return app.eval(`(() => {
    const els = Array.from(document.querySelectorAll(${sel}));
    const el = els[${index}];
    return el ? (el.innerText ?? el.textContent ?? "") : null;
  })()`);
}

export async function html(app, testid) {
  const sel = JSON.stringify(testidSelector(testid));
  return app.eval(`(() => {
    const el = document.querySelector(${sel});
    return el ? el.innerHTML : null;
  })()`);
}

export async function value(app, testid) {
  const sel = JSON.stringify(testidSelector(testid));
  return app.eval(`(() => {
    const el = document.querySelector(${sel});
    return el ? el.value : null;
  })()`);
}
