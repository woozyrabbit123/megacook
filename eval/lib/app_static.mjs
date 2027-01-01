// Static (non-browser) acceptance checks shared by the four app tasks.
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";

function walk(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith(".")) continue;
    const p = path.join(dir, entry.name);
    if (entry.isDirectory()) walk(p, out);
    else out.push(p);
  }
  return out;
}

export function staticChecks(workdir, taskId) {
  const checks = [];
  const root = path.resolve(workdir);
  const indexFile = path.join(root, "index.html");

  // 1. index.html exists and is a real page
  let htmlText = "";
  let indexOk = false;
  let indexDetail = "";
  if (fs.existsSync(indexFile)) {
    htmlText = fs.readFileSync(indexFile, "utf8");
    indexOk = htmlText.trim().length >= 100 && /<html[\s>]/i.test(htmlText) && /<body[\s>]/i.test(htmlText);
    indexDetail = indexOk ? `${htmlText.length} bytes` : "index.html is too small or has no <html>/<body>";
  } else {
    indexDetail = "index.html is missing";
  }
  checks.push({ id: `${taskId}-index-html`, ok: indexOk, detail: indexDetail });

  // 2. offline: no external network resources in HTML/CSS
  const files = fs.existsSync(root) ? walk(root) : [];
  const external = [];
  for (const f of files) {
    if (!/\.(html?|css)$/i.test(f)) continue;
    const text = fs.readFileSync(f, "utf8");
    const rel = path.relative(root, f);
    const attrRe = /\b(?:src|href)\s*=\s*["'](https?:\/\/|\/\/)[^"']*["']/gi;
    let m;
    while ((m = attrRe.exec(text))) external.push(`${rel}: ${m[0].slice(0, 80)}`);
    const urlRe = /url\(\s*["']?https?:\/\/[^)]*\)/gi;
    while ((m = urlRe.exec(text))) external.push(`${rel}: ${m[0].slice(0, 80)}`);
  }
  checks.push({
    id: `${taskId}-offline`,
    ok: external.length === 0,
    detail: external.length === 0 ? "no external resources" : external.join("; "),
  });

  // 3. every .js/.mjs file parses
  const jsFiles = files.filter((f) => /\.(m?js)$/i.test(f));
  const bad = [];
  for (const f of jsFiles) {
    const res = spawnSync(process.execPath, ["--check", f], { encoding: "utf8" });
    if (res.status !== 0) bad.push(`${path.relative(root, f)}: ${(res.stderr || "").split("\n")[0]}`);
  }
  checks.push({
    id: `${taskId}-js-syntax`,
    ok: bad.length === 0,
    detail: jsFiles.length === 0 ? "no separate js files (inline script)" : bad.length ? bad.join("; ") : `${jsFiles.length} js file(s) parse`,
  });

  return { checks, files: files.map((f) => path.relative(root, f)) };
}
