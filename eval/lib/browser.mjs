// Minimal headless-Chromium harness for grading static web apps.
// Pure Node (>=22) built-ins only: node:http, node:child_process, global fetch and WebSocket.
// No npm packages, no Playwright install required. It speaks Chrome DevTools Protocol directly.
//
// Public API (used by eval/tasks/*/grade/run.mjs):
//   const app = await launchApp(workdir, {artifactsDir, taskId});
//   await app.fill(testid, text); await app.click(testid); await app.text(testid);
//   await app.eval(expr); await app.reload(); await app.setViewport(w,h); await app.screenshot(name);
//   app.consoleErrors(); await app.close();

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

async function startStaticServer(root) {
  const server = http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url, "http://127.0.0.1");
      let rel = decodeURIComponent(url.pathname);
      if (rel === "/favicon.ico") {
        res.writeHead(200, { "content-type": "image/x-icon", "cache-control": "max-age=60" });
        res.end(Buffer.from("", "utf8"));
        return;
      }
      if (rel.endsWith("/")) rel += "index.html";
      const file = path.join(root, rel);
      if (!file.startsWith(path.resolve(root))) {
        res.writeHead(403).end("forbidden");
        return;
      }
      let data;
      try {
        data = await fsp.readFile(file);
      } catch {
        // SPA fallback to index.html for extension-less paths
        if (!path.extname(rel)) {
          data = await fsp.readFile(path.join(root, "index.html"));
        } else {
          res.writeHead(404).end("not found");
          return;
        }
      }
      res.writeHead(200, { "content-type": MIME[path.extname(file)] || "application/octet-stream" });
      res.end(data);
    } catch (err) {
      res.writeHead(500).end(String(err));
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;
  return { server, url: `http://127.0.0.1:${port}/` };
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
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(`${msg.error.message} (${msg.error.code})`));
        else resolve(msg.result ?? {});
      } else if (msg.method) {
        for (const l of this.listeners) l(msg);
      }
    });
  }
  send(method, params = {}, sessionId) {
    const id = this.nextId++;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify(payload));
      setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error(`CDP timeout: ${method}`));
        }
      }, 20000);
    });
  }
  on(fn) {
    this.listeners.push(fn);
  }
}

export async function launchApp(workdir, opts = {}) {
  const chrome = findChromium();
  if (!chrome) {
    const err = new Error("no chromium binary found (set EVAL_CHROMIUM or install Playwright chromium)");
    err.code = "NO_CHROMIUM";
    throw err;
  }
  const { server, url } = await startStaticServer(path.resolve(workdir));
  const userDataDir = await fsp.mkdtemp(path.join(os.tmpdir(), "eval-chrome-"));
  const proc = spawn(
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

  const portFile = path.join(userDataDir, "DevToolsActivePort");
  let browserWs = null;
  const deadline = Date.now() + 20000;
  while (Date.now() < deadline) {
    if (fs.existsSync(portFile)) {
      const text = fs.readFileSync(portFile, "utf8").split("\n");
      const port = text[0].trim();
      const wsPath = (text[1] || "").trim();
      if (port && wsPath) {
        browserWs = `ws://127.0.0.1:${port}${wsPath}`;
        break;
      }
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  if (!browserWs) {
    proc.kill("SIGKILL");
    server.close();
    throw new Error("chromium did not expose a DevTools endpoint");
  }

  const ws = new WebSocket(browserWs);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, { once: true });
    ws.addEventListener("error", () => reject(new Error("CDP websocket error")), { once: true });
  });
  const cdp = new CDP(ws);

  const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
  const send = (method, params = {}) => cdp.send(method, params, sessionId);

  const consoleErrors = [];
  cdp.on((msg) => {
    if (msg.sessionId !== sessionId) return;
    if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") {
      consoleErrors.push(
        (msg.params.args || [])
          .map((a) => a.value ?? a.description ?? a.unserializableValue ?? "")
          .join(" "),
      );
    } else if (msg.method === "Runtime.exceptionThrown") {
      const d = msg.params.exceptionDetails || {};
      consoleErrors.push(`exception: ${d.text || ""} ${d.exception?.description || ""}`.trim());
    } else if (msg.method === "Log.entryAdded") {
      const e = msg.params.entry || {};
      if (e.level === "error") consoleErrors.push(`log: ${e.text || ""}`);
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

  const app = {
    url,
    consoleErrors,
    async goto(rel = "") {
      const p = waitLoad();
      await send("Page.navigate", { url: new URL(rel, url).href });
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
      const shot = await send("Page.captureScreenshot", { format: "png" });
      const dir = opts.artifactsDir || os.tmpdir();
      await fsp.mkdir(dir, { recursive: true });
      const file = path.join(dir, name.endsWith(".png") ? name : `${name}.png`);
      await fsp.writeFile(file, Buffer.from(shot.data, "base64"));
      return file;
    },
    async close() {
      try {
        await cdp.send("Target.closeTarget", { targetId });
      } catch {}
      try {
        ws.close();
      } catch {}
      proc.kill("SIGKILL");
      server.close();
      await fsp.rm(userDataDir, { recursive: true, force: true }).catch(() => {});
    },
  };
  return app;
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
