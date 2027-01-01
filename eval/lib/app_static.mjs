// Static (non-browser) acceptance checks shared by the four app tasks.
//
// Hardened: the candidate workdir is untrusted. The walk is bounded
// (depth / file count / total bytes), dot-entries are checked rather than
// silently skipped (the browser server would serve them), symlinks and
// non-regular files are refused instead of followed/read, every read is
// size-capped, `node --check` runs with a timeout and a file-count cap,
// and the offline gate covers unquoted attributes, srcset, form actions,
// <base>, meta refresh, CSS @import/url() and JS string literals that
// point at http(s):// or protocol-relative URLs. Anything over a cap or
// refused fails a check (fail closed) instead of hanging the grader or
// echoing host-file content into check details.
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";

const MAX_DEPTH = 8;
const MAX_FILES = 500;
const MAX_TOTAL_BYTES = 10 * 1024 * 1024;
const MAX_FILE_BYTES = 2 * 1024 * 1024;
const MAX_JS_FILES = 100;
const JS_CHECK_TIMEOUT_MS = 5000;
const MAX_DETAILS = 20;

function clean(s) {
  return String(s).replace(/[^\x20-\x7e]/g, "?").slice(0, 80);
}

// Bounded read of a file already known (via lstat) to be a regular,
// non-symlink file inside the workdir. Returns null when over the cap.
function readCapped(file, size) {
  if (size > MAX_FILE_BYTES) return null;
  const fd = fs.openSync(file, "r");
  try {
    const st = fs.fstatSync(fd);
    if (!st.isFile() || st.size > MAX_FILE_BYTES) return null;
    const buf = Buffer.alloc(st.size);
    let off = 0;
    while (off < st.size) {
      const n = fs.readSync(fd, buf, off, st.size - off, off);
      if (n === 0) break;
      off += n;
    }
    return buf.toString("utf8", 0, off);
  } finally {
    fs.closeSync(fd);
  }
}

// Bounded, symlink-refusing walk. Returns { files: [{abs, rel, size}],
// violations: [string] }. Dot-entries are included: they are served by
// the browser server, so they must be checked like everything else.
function walk(root) {
  const files = [];
  const violations = [];
  let totalBytes = 0;
  let truncated = false;
  const note = (msg) => {
    if (violations.length < MAX_DETAILS) violations.push(msg);
  };
  const stack = [{ dir: root, depth: 0 }];
  while (stack.length && !truncated) {
    const { dir, depth } = stack.pop();
    let entries;
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      note(`unreadable directory: ${clean(path.relative(root, dir) || ".")}`);
      continue;
    }
    entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    for (const entry of entries) {
      const abs = path.join(dir, entry.name);
      const rel = path.relative(root, abs);
      let st;
      try {
        st = fs.lstatSync(abs);
      } catch {
        note(`unstatable entry refused: ${clean(rel)}`);
        continue;
      }
      if (st.isSymbolicLink()) {
        note(`symlink refused: ${clean(rel)}`);
        continue;
      }
      if (st.isDirectory()) {
        if (depth + 1 > MAX_DEPTH) {
          note(`directory deeper than ${MAX_DEPTH} refused: ${clean(rel)}`);
          continue;
        }
        stack.push({ dir: abs, depth: depth + 1 });
        continue;
      }
      if (!st.isFile()) {
        note(`non-regular file refused: ${clean(rel)}`);
        continue;
      }
      // Containment: no symlink components were followed, but verify the
      // resolved path still sits under the root before it is ever read.
      const resolved = path.resolve(abs);
      if (resolved !== root && !resolved.startsWith(root + path.sep)) {
        note(`path escapes workdir refused: ${clean(rel)}`);
        continue;
      }
      files.push({ abs, rel, size: st.size });
      totalBytes += st.size;
      if (st.size > MAX_FILE_BYTES) {
        note(`file over ${MAX_FILE_BYTES} bytes refused: ${clean(rel)}`);
      }
      if (files.length > MAX_FILES || totalBytes > MAX_TOTAL_BYTES) {
        note(
          files.length > MAX_FILES
            ? `more than ${MAX_FILES} files refused`
            : `workdir over ${MAX_TOTAL_BYTES} bytes refused`,
        );
        truncated = true;
        break;
      }
    }
  }
  return { files, violations };
}

function decodeEntities(v) {
  return v
    .replace(/&#x([0-9a-f]+);?/gi, (_, h) => String.fromCodePoint(parseInt(h, 16)))
    .replace(/&#(\d+);?/g, (_, d) => String.fromCodePoint(parseInt(d, 10)))
    .replace(/&sol;/gi, "/")
    .replace(/&colon;/gi, ":")
    .replace(/&tab;/gi, "\t")
    .replace(/&newline;/gi, "\n");
}

// Would a browser resolve this attribute/URL value off-box?
function isExternal(raw) {
  if (raw == null) return false;
  // Browsers strip tab/CR/LF from URLs and treat backslashes as slashes
  // for special schemes; normalise the same way before judging.
  const v = decodeEntities(String(raw))
    .replace(/[\t\r\n]/g, "")
    .replace(/\\/g, "/")
    .replace(/^[\x00-\x20]+/, "");
  return /^(?:https?|wss?|ftp):/i.test(v) || /^\/\//.test(v);
}

const ATTR_RE =
  /\b(src|href|action|formaction|poster|background|data|cite|longdesc|manifest|ping|xlink:href)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'`>]+))/gi;
const SRCSET_RE =
  /\b(?:srcset|imagesrcset)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'`>]+))/gi;
const CSS_URL_RE = /url\(\s*(?:"([^"]*)"|'([^']*)'|([^)]*?))\s*\)/gi;
const CSS_IMPORT_RE = /@import\s+(?:"([^"]*)"|'([^']*)')/gi;
const META_TAG_RE = /<meta\b[^>]*>/gi;
const SCRIPT_BLOCK_RE = /<script\b[^>]*>([\s\S]*?)<\/script\s*>/gi;
const EVENT_ATTR_RE = /\bon\w+\s*=\s*(?:"([^"]*)"|'([^']*)')/gi;
const JS_STRING_RE = /(["'`])((?:\\.|(?!\1)[\s\S])*?)\1/g;
const JS_NET_CALL_RE =
  /\b(?:fetch|import|sendBeacon|WebSocket|EventSource|open)\s*\(\s*(["'`])((?:\\.|(?!\1)[\s\S])*?)\1/g;

function scanJs(text, rel, external) {
  let m;
  JS_STRING_RE.lastIndex = 0;
  while ((m = JS_STRING_RE.exec(text))) {
    // A literal that *starts* with a network URL is a resource reference
    // (fetch/import/src assignment/...). A URL merely mentioned inside a
    // longer UI string is plain text and stays allowed.
    if (isExternal(m[2].trim())) external.push(`${rel}: ${clean(m[0])}`);
  }
  JS_NET_CALL_RE.lastIndex = 0;
  while ((m = JS_NET_CALL_RE.exec(text))) {
    if (/:\/\//.test(m[2]) || isExternal(m[2].trim())) {
      const hit = `${rel}: ${clean(m[0])}`;
      if (!external.includes(hit)) external.push(hit);
    }
  }
}

function scanHtmlCss(text, rel, external) {
  let m;
  ATTR_RE.lastIndex = 0;
  while ((m = ATTR_RE.exec(text))) {
    const value = m[2] ?? m[3] ?? m[4] ?? "";
    if (isExternal(value)) external.push(`${rel}: ${clean(m[0])}`);
  }
  SRCSET_RE.lastIndex = 0;
  while ((m = SRCSET_RE.exec(text))) {
    const value = m[1] ?? m[2] ?? m[3] ?? "";
    for (const candidate of value.split(",")) {
      const url = candidate.trim().split(/\s+/)[0] || "";
      if (url && !/^data:/i.test(url) && isExternal(url)) {
        external.push(`${rel}: srcset ${clean(url)}`);
      }
    }
  }
  CSS_URL_RE.lastIndex = 0;
  while ((m = CSS_URL_RE.exec(text))) {
    const value = (m[1] ?? m[2] ?? m[3] ?? "").trim();
    if (isExternal(value)) external.push(`${rel}: ${clean(m[0])}`);
  }
  CSS_IMPORT_RE.lastIndex = 0;
  while ((m = CSS_IMPORT_RE.exec(text))) {
    const value = m[1] ?? m[2] ?? "";
    if (isExternal(value)) external.push(`${rel}: ${clean(m[0])}`);
  }
  META_TAG_RE.lastIndex = 0;
  while ((m = META_TAG_RE.exec(text))) {
    const tag = m[0];
    if (!/http-equiv\s*=\s*(?:"refresh"|'refresh'|refresh\b)/i.test(tag)) continue;
    const content = /\bcontent\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'`>]+))/i.exec(tag);
    const value = content ? (content[1] ?? content[2] ?? content[3] ?? "") : "";
    const urlPart = /url\s*=\s*(.+)$/i.exec(value);
    const target = (urlPart ? urlPart[1] : value).trim().replace(/^["']|["']$/g, "");
    if (isExternal(target)) external.push(`${rel}: meta refresh ${clean(target)}`);
  }
  SCRIPT_BLOCK_RE.lastIndex = 0;
  while ((m = SCRIPT_BLOCK_RE.exec(text))) scanJs(m[1], rel, external);
  EVENT_ATTR_RE.lastIndex = 0;
  while ((m = EVENT_ATTR_RE.exec(text))) scanJs(m[1] ?? m[2] ?? "", rel, external);
}

export function staticChecks(workdir, taskId) {
  const checks = [];
  const root = path.resolve(workdir);

  // The workdir itself must be a real directory, not a symlink elsewhere.
  let rootOk = false;
  try {
    const st = fs.lstatSync(root);
    rootOk = st.isDirectory() && !st.isSymbolicLink();
  } catch {
    rootOk = false;
  }
  const { files, violations } = rootOk
    ? walk(root)
    : { files: [], violations: ["workdir is missing or not a real directory"] };
  const byRel = new Map(files.map((f) => [f.rel, f]));

  // 1. index.html exists and is a real page (regular file, size-capped;
  // a symlink to a host file is refused by the walk and never read).
  let indexOk = false;
  let indexDetail = "index.html is missing";
  const indexEntry = byRel.get("index.html");
  if (indexEntry) {
    let htmlText = null;
    try {
      htmlText = readCapped(indexEntry.abs, indexEntry.size);
    } catch {
      htmlText = null;
    }
    if (htmlText == null) {
      indexDetail = "index.html is unreadable or over the size cap";
    } else {
      indexOk =
        htmlText.trim().length >= 100 &&
        /<html[\s>]/i.test(htmlText) &&
        /<body[\s>]/i.test(htmlText);
      indexDetail = indexOk
        ? `${htmlText.length} bytes`
        : "index.html is too small or has no <html>/<body>";
    }
  } else if (violations.some((v) => v.includes("index.html"))) {
    indexDetail = "index.html refused (symlink, non-regular or over caps)";
  }
  checks.push({ id: `${taskId}-index-html`, ok: indexOk, detail: indexDetail });

  // 2. workdir bounds: no symlinks / non-regular files / cap breaches.
  checks.push({
    id: `${taskId}-workdir-bounds`,
    ok: violations.length === 0,
    detail:
      violations.length === 0
        ? `${files.length} file(s) within bounds`
        : violations.join("; "),
  });

  // 3. offline: no external network resources in HTML/CSS/JS.
  const external = [];
  for (const f of files) {
    if (external.length >= MAX_DETAILS) break;
    const isHtmlCss = /\.(html?|css)$/i.test(f.rel);
    const isJs = /\.(m?js)$/i.test(f.rel);
    if (!isHtmlCss && !isJs) continue;
    let text = null;
    try {
      text = readCapped(f.abs, f.size);
    } catch {
      text = null;
    }
    if (text == null) continue; // over-cap already failed check 2
    if (isHtmlCss) scanHtmlCss(text, f.rel, external);
    if (isJs) scanJs(text, f.rel, external);
  }
  const shownExternal = external.slice(0, MAX_DETAILS);
  checks.push({
    id: `${taskId}-offline`,
    ok: external.length === 0,
    detail:
      external.length === 0
        ? "no external resources"
        : shownExternal.join("; "),
  });

  // 4. every .js/.mjs file parses (bounded count, per-file timeout).
  const jsFiles = files.filter((f) => /\.(m?js)$/i.test(f.rel));
  const bad = [];
  if (jsFiles.length > MAX_JS_FILES) {
    bad.push(`more than ${MAX_JS_FILES} js files refused (${jsFiles.length})`);
  } else {
    for (const f of jsFiles) {
      const res = spawnSync(process.execPath, ["--check", f.abs], {
        encoding: "utf8",
        timeout: JS_CHECK_TIMEOUT_MS,
        maxBuffer: 64 * 1024,
      });
      if (res.error && res.error.code === "ETIMEDOUT") {
        bad.push(`${f.rel}: node --check timed out`);
      } else if (res.status !== 0) {
        bad.push(`${f.rel}: ${clean((res.stderr || "").split("\n")[0])}`);
      }
      if (bad.length >= MAX_DETAILS) break;
    }
  }
  checks.push({
    id: `${taskId}-js-syntax`,
    ok: bad.length === 0,
    detail:
      jsFiles.length === 0
        ? "no separate js files (inline script)"
        : bad.length
          ? bad.join("; ")
          : `${jsFiles.length} js file(s) parse`,
  });

  return { checks, files: files.map((f) => f.rel) };
}
