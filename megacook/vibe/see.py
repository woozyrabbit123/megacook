"""SEE stage for the vibe-coding pipeline.

For anything with a screen this stage proves what a person would see:

* headless Playwright loads the page at a desktop and a mobile viewport,
* takes a screenshot before and after the main flow,
* clicks through the main flow recorded as small JSON steps,
* collects console errors, uncaught page errors and failed requests,
* reads page structure (headings, controls, clipped text, off-screen elements,
  covered controls, low-contrast text, horizontal overflow) so a reviewer can
  still judge the page when no vision model is available.

The module never imports Playwright at module import time, so the rest of
megacook keeps working without the optional ``see`` extra::

    uv pip install playwright && python -m playwright install chromium

Command line (capture + optional review against a spec)::

    python -m megacook.vibe.see --url http://127.0.0.1:8000 --out shots \\
        --spec spec.md --flow flow.json

An existing ``see-report.json`` can also be summarised offline -- no browser,
no model, no writes, and no page text / screenshot paths / URL credentials
echoed back (counts and verdict metadata only)::

    python -m megacook.vibe.see --report shots/see-report.json [--json]

Exit codes: 0 = PASS, 1 = FAIL, 2 = UNVERIFIED or an SEE error.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


class SeeError(RuntimeError):
    """The SEE stage could not produce evidence."""


VIEWPORTS = {
    "desktop": {"width": 1280, "height": 800, "device_scale_factor": 1,
                "is_mobile": False, "has_touch": False},
    "mobile": {"width": 390, "height": 844, "device_scale_factor": 2,
               "is_mobile": True, "has_touch": True},
}

FLOW_OPS = ("click", "fill", "select", "press", "wait", "expect_text",
            "expect_visible", "screenshot")

# Steps whose target must be a non-empty string.
_SELECTOR_OPS = ("click", "fill", "select", "press", "expect_visible")

SEVERITIES = ("blocker", "major", "minor")

MAX_STRUCTURE_CHARS = 6000

# Offline report summary bounds: a real see-report.json is well under this,
# and summarising must never walk an unbounded crafted structure.
MAX_REPORT_BYTES = 16 * 1024 * 1024
MAX_SUMMARY_ITEMS = 10000
_MAX_FAILED_STEPS_SHOWN = 50
_KNOWN_VIEWPORT_KEYS = ("desktop", "mobile", "desktop_after", "mobile_after")
_KNOWN_ISSUE_KINDS = (
    "flow_step_failed", "page_error", "console_error", "request_failed",
    "horizontal_overflow", "text_clipped", "control_covered",
    "offscreen_control", "offscreen_text", "offscreen_element", "low_contrast",
)


def validate_flow(flow) -> list[dict]:
    """Validate a main-flow step list and return it unchanged.

    A step is a dict with ``op`` in :data:`FLOW_OPS` plus the op's fields:
    ``click``/``expect_visible`` need ``selector``; ``fill``/``select`` need
    ``selector`` and ``value``; ``press`` needs ``selector`` and ``key``;
    ``wait`` needs ``ms`` (0-60000); ``expect_text`` needs ``text``;
    ``screenshot`` may name ``name``.
    """
    if flow is None:
        return []
    if not isinstance(flow, list):
        raise SeeError("flow must be a JSON list of step objects")
    out = []
    for i, step in enumerate(flow):
        if not isinstance(step, dict):
            raise SeeError(f"flow[{i}] must be an object")
        op = step.get("op")
        if op not in FLOW_OPS:
            raise SeeError(f"flow[{i}]: unknown op {op!r} (allowed: {', '.join(FLOW_OPS)})")
        if op in _SELECTOR_OPS:
            if not isinstance(step.get("selector"), str) or not step["selector"].strip():
                raise SeeError(f"flow[{i}] ({op}) needs a non-empty string 'selector'")
        if op in ("fill", "select"):
            if not isinstance(step.get("value"), str) or step["value"] == "":
                raise SeeError(f"flow[{i}] ({op}) needs a non-empty string 'value'")
        if op == "press":
            if not isinstance(step.get("key"), str) or not step["key"].strip():
                raise SeeError(f"flow[{i}] (press) needs a non-empty string 'key'")
        if op == "wait":
            ms = step.get("ms")
            if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not (0 <= ms <= 60000):
                raise SeeError(f"flow[{i}] (wait) needs 'ms' between 0 and 60000")
        if op == "expect_text":
            if not isinstance(step.get("text"), str) or not step["text"].strip():
                raise SeeError(f"flow[{i}] (expect_text) needs a non-empty string 'text'")
        if op == "screenshot" and "name" in step and not isinstance(step["name"], str):
            raise SeeError(f"flow[{i}] (screenshot) 'name' must be a string")
        out.append(dict(step))
    return out


# ---------------------------------------------------------------------------
# Page structure probe.  Runs in the browser; must stay plain ES5-compatible.
# ---------------------------------------------------------------------------

_STRUCTURE_JS = r"""
() => {
  var clean = function (s) { return String(s || "").replace(/\s+/g, " ").trim(); };
  var vis = function (el) {
    var cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || cs.visibility === "collapse") return false;
    if (parseFloat(cs.opacity) === 0) return false;
    var r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  var pathOf = function (el) {
    var parts = [], e = el, depth = 0;
    while (e && e.nodeType === 1 && e !== document.body && depth < 5) {
      var part = e.tagName.toLowerCase();
      if (e.id) { parts.unshift(part + "#" + e.id); break; }
      if (e.classList && e.classList.length) {
        part += "." + Array.prototype.slice.call(e.classList, 0, 2).join(".");
      }
      var p = e.parentElement;
      if (p) {
        var sibs = [];
        for (var i = 0; i < p.children.length; i++) {
          if (p.children[i].tagName === e.tagName) sibs.push(p.children[i]);
        }
        if (sibs.length > 1) part += ":nth-of-type(" + (sibs.indexOf(e) + 1) + ")";
      }
      parts.unshift(part);
      e = p;
      depth++;
    }
    return parts.join(" > ");
  };
  var boxOf = function (el) {
    var r = el.getBoundingClientRect();
    return {x: Math.round(r.left), y: Math.round(r.top), width: Math.round(r.width),
            height: Math.round(r.height), right: Math.round(r.right), bottom: Math.round(r.bottom)};
  };
  var parseColor = function (c) {
    var m = String(c || "").match(/rgba?\(([^)]+)\)/);
    if (!m) return null;
    var p = m[1].split(",").map(function (x) { return parseFloat(x); });
    if (p.length < 3 || p.some(function (x) { return !isFinite(x); })) return null;
    return {r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1};
  };
  var bgOf = function (el) {
    var e = el;
    while (e && e.nodeType === 1) {
      var c = parseColor(getComputedStyle(e).backgroundColor);
      if (c && c.a >= 0.5) return c;
      e = e.parentElement;
    }
    return {r: 255, g: 255, b: 255, a: 1};
  };
  var lum = function (c) {
    var f = function (v) { v = v / 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
  };

  var vw = window.innerWidth, vh = window.innerHeight;
  var de = document.documentElement;
  var res = {
    url: location.href, title: document.title, viewport: {width: vw, height: vh},
    document: {scrollWidth: de.scrollWidth, scrollHeight: de.scrollHeight,
               horizontal_overflow: de.scrollWidth > vw + 1},
    headings: [], controls: [], clipped: [], offscreen: [], covered: [], low_contrast: [],
    text: ""
  };

  var hs = document.querySelectorAll("h1,h2,h3,h4,h5,h6");
  for (var i = 0; i < hs.length && res.headings.length < 40; i++) {
    if (vis(hs[i])) res.headings.push({tag: hs[i].tagName.toLowerCase(), text: clean(hs[i].innerText).slice(0, 200)});
  }

  var ctrls = document.querySelectorAll("button, a[href], input, select, textarea, [role='button']");
  for (var j = 0; j < ctrls.length && res.controls.length < 80; j++) {
    var el = ctrls[j];
    if (!vis(el)) continue;
    var b = boxOf(el);
    var label = clean(el.innerText || el.value || el.getAttribute("aria-label") ||
                      el.getAttribute("placeholder") || el.getAttribute("name") || "");
    var rec = {tag: el.tagName.toLowerCase(), path: pathOf(el), text: label.slice(0, 120),
               id: el.id || null, name: el.getAttribute("name"), type: el.getAttribute("type") || null,
               box: b};
    res.controls.push(rec);
    if (b.width > 0 && b.height > 0) {
      if (b.right > vw + 1 || b.left < -1) res.offscreen.push(Object.assign({kind: "control"}, rec));
      var cx = b.x + b.width / 2, cy = b.y + b.height / 2;
      if (cx >= 0 && cy >= 0 && cx < vw && cy < vh) {
        var top = document.elementFromPoint(cx, cy);
        if (top && top !== el && !el.contains(top) && !top.contains(el)) {
          res.covered.push(Object.assign({by: pathOf(top), by_text: clean(top.innerText).slice(0, 60)}, rec));
        }
      }
    }
  }

  var seen = [];
  var walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, null);
  var node;
  while ((node = walker.nextNode())) {
    var t = clean(node.nodeValue);
    if (!t) continue;
    var pel = node.parentElement;
    if (!pel || seen.indexOf(pel) !== -1 || !vis(pel)) continue;
    seen.push(pel);
    var tag = pel.tagName;
    if (tag === "SCRIPT" || tag === "STYLE" || tag === "NOSCRIPT" || tag === "OPTION") continue;
    var cs = getComputedStyle(pel);
    var r = pel.getBoundingClientRect();
    var trec = {path: pathOf(pel), text: clean(pel.innerText || t).slice(0, 120), box: boxOf(pel)};
    if ((pel.scrollWidth > pel.clientWidth + 1 && cs.overflowX !== "visible") ||
        (pel.scrollHeight > pel.clientHeight + 1 && cs.overflowY !== "visible")) {
      res.clipped.push(Object.assign({scrollWidth: pel.scrollWidth, clientWidth: pel.clientWidth,
                                     scrollHeight: pel.scrollHeight, clientHeight: pel.clientHeight}, trec));
    }
    if (r.right > vw + 1 || r.left < -1) res.offscreen.push(Object.assign({kind: "text"}, trec));
    var fg = parseColor(cs.color);
    var bg = bgOf(pel);
    if (fg && fg.a >= 0.5) {
      var L1 = lum(fg), L2 = lum(bg);
      var ratio = (Math.max(L1, L2) + 0.05) / (Math.min(L1, L2) + 0.05);
      var size = parseFloat(cs.fontSize) || 16;
      var bold = (parseInt(cs.fontWeight, 10) || 400) >= 700;
      var minRatio = (size >= 24 || (size >= 18.66 && bold)) ? 3.0 : 4.5;
      if (ratio < minRatio) {
        res.low_contrast.push(Object.assign({
          ratio: Math.round(ratio * 100) / 100, min_ratio: minRatio,
          color: cs.color, background: "rgb(" + bg.r + "," + bg.g + "," + bg.b + ")",
          font_size: size
        }, trec));
      }
    }
  }

  res.text = clean(document.body.innerText).slice(0, 6000);
  return res;
}
"""

_EXPECT_TEXT_JS = r"""
() => String(document.body.innerText || "").replace(/\s+/g, " ").trim()
"""


def _playwright():
    try:
        from playwright.sync_api import sync_playwright  # noqa: WPS433 (optional extra)
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise SeeError(
            "the SEE stage needs Playwright: run `uv pip install playwright` and "
            "`python -m playwright install chromium`"
        ) from e
    return sync_playwright


def _norm(text: str) -> str:
    return " ".join(str(text or "").split())


def _safe_step_name(name, index: int) -> str:
    """Sanitise a flow step's screenshot ``name`` to one path component.

    The name comes from a flow JSON file, so it must never escape ``--out``:
    path separators are dropped by taking the last component, anything outside
    ``[A-Za-z0-9._-]`` becomes ``-``, and empty/``.``/``..`` fall back to
    ``step-<index>``.
    """
    raw = str(name or "").replace("\\", "/")
    tail = raw.rsplit("/", 1)[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", tail)
    cleaned = re.sub(r"\.{2,}", ".", cleaned).strip(".-")[:80].strip(".-")
    return cleaned or f"step-{index}"


def run_flow(page, flow: list[dict], label: str, vp: str, out_dir: Path, wait_ms: int,
             timeout_ms: int, page_errors: list) -> list[dict]:
    """Run one validated flow against a live Playwright page; never raises on a step."""
    results = []
    for i, step in enumerate(flow):
        op = step["op"]
        t0 = time.monotonic()
        rec = {"index": i, "op": op, "ok": False, "error": None}
        if op in ("click", "fill", "select", "press"):
            rec["selector"] = step["selector"]
        elif op == "expect_text":
            rec["text"] = step["text"]
        try:
            if op == "click":
                page.click(step["selector"], timeout=timeout_ms)
            elif op == "fill":
                page.fill(step["selector"], step["value"], timeout=timeout_ms)
            elif op == "select":
                page.select_option(step["selector"], value=step["value"], timeout=timeout_ms)
            elif op == "press":
                page.press(step["selector"], step["key"], timeout=timeout_ms)
            elif op == "wait":
                page.wait_for_timeout(min(int(step["ms"]), 60000))
            elif op == "expect_text":
                body = _norm(page.evaluate(_EXPECT_TEXT_JS))
                if _norm(step["text"]) not in body:
                    raise AssertionError(f"text not found on page: {step['text']!r}")
            elif op == "expect_visible":
                loc = page.locator(step["selector"]).first
                if loc.count() == 0:
                    raise AssertionError(f"selector not found: {step['selector']!r}")
                if not loc.is_visible():
                    raise AssertionError(f"selector is not visible: {step['selector']!r}")
            elif op == "screenshot":
                name = _safe_step_name(step.get("name") or f"step-{i}", i)
                page.screenshot(path=str(out_dir / f"{label}-{vp}-{name}.png"), full_page=True)
            rec["ok"] = True
        except Exception as e:  # a failed step is evidence, not a crash
            rec["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:240]}"
        rec["ms"] = int((time.monotonic() - t0) * 1000)
        results.append(rec)
        if op in ("click", "fill", "select", "press", "wait") and rec["ok"] and wait_ms:
            page.wait_for_timeout(wait_ms)
    return results


def _dedupe_structure(structure: dict) -> dict:
    """Trim duplicate structure rows (same path twice) before reporting."""
    out = dict(structure)
    for key in ("clipped", "offscreen", "covered", "low_contrast"):
        seen = set()
        kept = []
        for row in structure.get(key) or []:
            sig = (row.get("path"), row.get("text"), row.get("by"))
            if sig in seen:
                continue
            seen.add(sig)
            kept.append(row)
        out[key] = kept[:40]
    return out


def deterministic_issues(viewports: dict, flow_results: dict, console_errors: list,
                         page_errors: list, failed_requests: list) -> list[dict]:
    """Facts the browser proves without a model; each one is a real defect.

    ``blocker``: the flow broke, a control is covered, or the page threw
    errors the spec forbids.  ``major``: layout defects such as clipped text,
    horizontal scrolling or off-screen content.  ``minor``: contrast below the
    WCAG AA threshold.
    """
    issues: list[dict] = []

    for vp, steps in (flow_results or {}).items():
        for st in steps:
            if st.get("ok"):
                continue
            issues.append({
                "kind": "flow_step_failed", "severity": "blocker", "where": vp,
                "detail": f"step {st.get('index')} ({st.get('op')}) failed: {st.get('error')}",
            })

    for err in page_errors or []:
        issues.append({"kind": "page_error", "severity": "blocker", "where": err.get("viewport", "page"),
                       "detail": err.get("text", "")[:300]})
    for err in console_errors or []:
        issues.append({"kind": "console_error", "severity": "blocker", "where": err.get("viewport", "page"),
                       "detail": err.get("text", "")[:300]})
    for req in failed_requests or []:
        issues.append({"kind": "request_failed", "severity": "major", "where": req.get("viewport", "page"),
                       "detail": f"{req.get('url')} -> {req.get('status') or req.get('failure')}"[:300]})

    for vp, st in (viewports or {}).items():
        if (st.get("document") or {}).get("horizontal_overflow"):
            issues.append({
                "kind": "horizontal_overflow", "severity": "major", "where": vp,
                "detail": (f"page is {st['document'].get('scrollWidth')}px wide in a "
                           f"{st['viewport'].get('width')}px viewport"),
            })
        for row in st.get("clipped") or []:
            issues.append({
                "kind": "text_clipped", "severity": "major", "where": vp,
                "detail": (f"text {row.get('text')!r} is clipped by {row.get('path')} "
                           f"(scroll {row.get('scrollWidth')}px > box {row.get('clientWidth')}px)"),
            })
        for row in st.get("covered") or []:
            issues.append({
                "kind": "control_covered", "severity": "blocker", "where": vp,
                "detail": (f"{row.get('tag')} {row.get('text')!r} ({row.get('path')}) is covered "
                           f"by {row.get('by')} ({row.get('by_text')!r})"),
            })
        for row in st.get("offscreen") or []:
            issues.append({
                "kind": "offscreen_" + str(row.get("kind") or "element"), "severity": "major",
                "where": vp, "detail": f"{row.get('text')!r} ({row.get('path')}) extends outside the viewport",
            })
        for row in st.get("low_contrast") or []:
            issues.append({
                "kind": "low_contrast", "severity": "minor", "where": vp,
                "detail": (f"text {row.get('text')!r} contrast {row.get('ratio')}:1 is below "
                           f"{row.get('min_ratio')}:1 ({row.get('color')} on {row.get('background')})"),
            })
    return issues


# ---------------------------------------------------------------------------
# Offline report summary.  A captured report is evidence a human or a later
# pipeline stage may need to re-check long after the browser is gone, but the
# raw file carries page text, screenshot paths and a credentialed URL.
# summarize_report() therefore emits verdict metadata and counts only: no
# page text, titles, headings, selectors, error strings, issue details,
# screenshot/report paths, or URL userinfo/query/fragment ever leave it.
# Crafted strings in allowlisted fields are bucketed as "other", never echoed.
# ---------------------------------------------------------------------------

def _redacted_url(url) -> str | None:
    if not isinstance(url, str) or not url or len(url) > 4096:
        return None
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme == "file":
        return "file://"
    if scheme not in ("http", "https", "ws", "wss"):
        return None
    host = (parts.hostname or "").lower()
    if not host or len(host) > 253 or not re.fullmatch(r"[a-z0-9._:\-]+", host):
        return None
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    return f"{scheme}://{host}" + (f":{port}" if port else "")


def _bounded_list(report: dict, key: str) -> list:
    value = report.get(key, [])
    if not isinstance(value, list):
        raise SeeError(f"corrupt SEE report: {key!r} must be a list")
    return value


def _bounded_dict(report: dict, key: str) -> dict:
    value = report.get(key, {})
    if not isinstance(value, dict):
        raise SeeError(f"corrupt SEE report: {key!r} must be an object")
    return value


def summarize_report(report) -> dict:
    """Return a redacted, counts-only summary of a captured SEE report.

    Pure and read-only.  Corrupt state fails closed with :class:`SeeError`;
    a stored ``PASS`` contradicted by blocking evidence in the same report
    (or by evidence too large to inspect in full) is reported as an
    effective ``FAIL`` with ``consistent`` false, never as a pass.
    """
    if not isinstance(report, dict):
        raise SeeError("corrupt SEE report: top level must be an object")
    if report.get("stage", "see") != "see":
        raise SeeError("corrupt SEE report: stage is not 'see'")
    verdict = report.get("deterministic_verdict")
    if verdict not in ("PASS", "FAIL"):
        raise SeeError("corrupt SEE report: deterministic_verdict must be PASS or FAIL")

    truncated = False

    issues = _bounded_list(report, "issues")
    if len(issues) > MAX_SUMMARY_ITEMS:
        truncated = True
    by_severity = {"blocker": 0, "major": 0, "minor": 0, "other": 0}
    by_kind: dict[str, int] = {}
    for issue in issues[:MAX_SUMMARY_ITEMS]:
        if not isinstance(issue, dict):
            raise SeeError("corrupt SEE report: each issue must be an object")
        severity = issue.get("severity")
        by_severity[severity if severity in SEVERITIES else "other"] += 1
        kind = issue.get("kind")
        kind = kind if kind in _KNOWN_ISSUE_KINDS else "other"
        by_kind[kind] = by_kind.get(kind, 0) + 1

    flow = _bounded_dict(report, "flow")
    flow_run = flow_failed = 0
    failed_steps = []
    for vp in sorted(flow, key=str):
        steps = flow[vp]
        if not isinstance(steps, list):
            raise SeeError("corrupt SEE report: flow steps must be a list")
        if len(steps) > MAX_SUMMARY_ITEMS:
            truncated = True
        for step in steps[:MAX_SUMMARY_ITEMS]:
            if not isinstance(step, dict):
                raise SeeError("corrupt SEE report: each flow step must be an object")
            flow_run += 1
            if step.get("ok") is not True:
                flow_failed += 1
                if len(failed_steps) < _MAX_FAILED_STEPS_SHOWN:
                    index = step.get("index")
                    failed_steps.append({
                        "viewport": vp if vp in _KNOWN_VIEWPORT_KEYS else "other",
                        "index": index if isinstance(index, int)
                        and not isinstance(index, bool) and 0 <= index <= MAX_SUMMARY_ITEMS
                        else None,
                        "op": step.get("op") if step.get("op") in FLOW_OPS else "other",
                    })

    console_errors = len(_bounded_list(report, "console_errors"))
    console_warnings = len(_bounded_list(report, "console_warnings"))
    page_errors = len(_bounded_list(report, "page_errors"))

    failed = _bounded_list(report, "failed_requests")
    if len(failed) > MAX_SUMMARY_ITEMS:
        truncated = True
    statuses: dict[str, int] = {}
    for req in failed[:MAX_SUMMARY_ITEMS]:
        if not isinstance(req, dict):
            raise SeeError("corrupt SEE report: each failed request must be an object")
        status = req.get("status")
        key = (str(status) if isinstance(status, int)
               and not isinstance(status, bool) and 100 <= status <= 599 else "other")
        statuses[key] = statuses.get(key, 0) + 1

    structure = _bounded_dict(report, "structure")
    structure_summary = {}
    for vp in _KNOWN_VIEWPORT_KEYS:
        if vp not in structure:
            continue
        entry = structure[vp]
        if not isinstance(entry, dict):
            raise SeeError("corrupt SEE report: structure entries must be objects")
        row = {}
        for key in ("headings", "controls", "clipped", "covered",
                    "offscreen", "low_contrast"):
            value = entry.get(key, [])
            if not isinstance(value, list):
                raise SeeError(f"corrupt SEE report: structure {key!r} must be a list")
            row[key] = min(len(value), MAX_SUMMARY_ITEMS)
        document = entry.get("document", {})
        if not isinstance(document, dict):
            raise SeeError("corrupt SEE report: structure document must be an object")
        row["horizontal_overflow"] = document.get("horizontal_overflow") is True
        structure_summary[vp] = row
    if any(vp not in _KNOWN_VIEWPORT_KEYS for vp in structure):
        truncated = True  # unrecognised evidence we will not echo or trust

    screenshots = _bounded_dict(report, "screenshots")
    viewports = _bounded_dict(report, "viewports")
    viewport_summary = {}
    for vp in ("desktop", "mobile"):
        spec = viewports.get(vp)
        if isinstance(spec, dict):
            dims = {}
            for key in ("width", "height"):
                value = spec.get(key)
                dims[key] = (value if isinstance(value, int)
                             and not isinstance(value, bool) and 0 < value <= 100000
                             else None)
            viewport_summary[vp] = dims

    generated_at = report.get("generated_at")
    if not (isinstance(generated_at, str)
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", generated_at)):
        generated_at = None
    version = report.get("playwright_version")
    if not (isinstance(version, str)
            and re.fullmatch(r"[0-9][0-9A-Za-z.+\-]{0,31}", version)):
        version = None

    evidence_fail = bool(
        by_severity["blocker"] or by_severity["major"] or by_severity["other"]
        or flow_failed or console_errors or page_errors or failed)
    consistent = (verdict == "FAIL") == evidence_fail and not truncated
    effective = "FAIL" if verdict == "FAIL" or evidence_fail or truncated else "PASS"
    if verdict == "FAIL" and not evidence_fail:
        consistent = False

    return {
        "stage": "see",
        "verdict": verdict,
        "effective_verdict": effective,
        "consistent": consistent,
        "url": _redacted_url(report.get("url")),
        "generated_at": generated_at,
        "playwright_version": version,
        "viewports": viewport_summary,
        "screenshots": {
            "count": len(screenshots),
            "viewports": [vp for vp in _KNOWN_VIEWPORT_KEYS if vp in screenshots],
        },
        "flow": {"run": flow_run, "failed": flow_failed,
                 "failed_steps": failed_steps},
        "console_errors": console_errors,
        "console_warnings": console_warnings,
        "page_errors": page_errors,
        "failed_requests": {"count": len(failed), "statuses": statuses},
        "structure": structure_summary,
        "issues": {
            "total": min(len(issues), MAX_SUMMARY_ITEMS),
            "by_severity": by_severity,
            "by_kind": by_kind,
            "truncated": truncated,
        },
    }


def load_report(path) -> dict:
    """Load a ``see-report.json`` read-only, bounded and fail-closed.

    Refuses symlinks, FIFOs/devices/directories and oversize files (opening
    a FIFO would block), duplicate JSON keys and non-finite constants.
    Writes nothing.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except (OSError, TypeError, ValueError) as e:
        raise SeeError(f"could not read SEE report {path}: {e}") from e
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise SeeError(f"SEE report {path} is not a regular file")
        if info.st_size > MAX_REPORT_BYTES:
            raise SeeError(f"SEE report {path} exceeds {MAX_REPORT_BYTES} bytes")
        chunks, total = [], 0
        while total <= MAX_REPORT_BYTES:
            chunk = os.read(fd, min(65536, MAX_REPORT_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > MAX_REPORT_BYTES:
            raise SeeError(f"SEE report {path} exceeds {MAX_REPORT_BYTES} bytes")
    except OSError as e:
        raise SeeError(f"could not read SEE report {path}: {e}") from e
    finally:
        os.close(fd)

    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise SeeError(f"corrupt SEE report {path}: duplicate key {key!r}")
            obj[key] = value
        return obj

    def no_constants(name):
        raise SeeError(f"corrupt SEE report {path}: non-finite constant {name}")

    try:
        report = json.loads(b"".join(chunks).decode("utf-8"),
                            object_pairs_hook=no_duplicates,
                            parse_constant=no_constants)
    except SeeError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise SeeError(f"could not parse SEE report {path}: {e}") from e
    # The C JSON scanner tolerates nesting deep enough to blow the stack of
    # anything that later walks the report recursively; bound it explicitly
    # (iteratively, so the check itself cannot recurse).
    stack, nodes = [(report, 0)], 0
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if depth > 64 or nodes > 2_000_000:
            raise SeeError(f"corrupt SEE report {path}: nesting or size too deep")
        if isinstance(node, dict):
            stack.extend((value, depth + 1) for value in node.values())
        elif isinstance(node, list):
            stack.extend((value, depth + 1) for value in node)
    summarize_report(report)  # validate shape/verdict; corrupt state fails closed
    return report


def format_report_summary(summary: dict) -> str:
    """Human-readable lines for a :func:`summarize_report` summary."""
    issues = summary["issues"]["by_severity"]
    lines = [
        f"SEE {summary['effective_verdict']}: {summary['url'] or '(url withheld)'}",
        f"  stored verdict: {summary['verdict']}"
        + ("" if summary["consistent"] else " (inconsistent with its evidence)"),
        f"  screenshots: {summary['screenshots']['count']} "
        f"({', '.join(summary['screenshots']['viewports']) or 'none'})",
        f"  flow steps: {summary['flow']['run']} run, {summary['flow']['failed']} failed",
        f"  console errors: {summary['console_errors']}, "
        f"page errors: {summary['page_errors']}, "
        f"failed requests: {summary['failed_requests']['count']}",
        f"  issues: {summary['issues']['total']} "
        f"(blocker {issues['blocker']}, major {issues['major']}, "
        f"minor {issues['minor']}, other {issues['other']})"
        + (" [truncated]" if summary["issues"]["truncated"] else ""),
    ]
    for vp, row in summary["structure"].items():
        lines.append(
            f"  {vp}: {row['headings']} headings, {row['controls']} controls, "
            f"{row['clipped']} clipped, {row['covered']} covered, "
            f"{row['offscreen']} offscreen, {row['low_contrast']} low-contrast, "
            f"horizontal_overflow={row['horizontal_overflow']}")
    return "\n".join(lines)


def capture(url: str, out_dir, flow=None, *, viewports=None, wait_ms: int = 200,
            timeout_ms: int = 20000, full_page: bool = True) -> dict:
    """Open ``url`` in headless Chromium and return the SEE evidence report.

    Screenshots land in ``out_dir`` as ``shot-<viewport>.png`` (before the
    flow) and ``shot-<viewport>-after.png`` (after it, when a flow is given);
    ``see-report.json`` is written next to them.  Paths recorded in the
    report (``screenshots``, ``report_path``) are absolute, even when
    ``out_dir`` is relative, so a caller can use them from any directory.
    """
    if not isinstance(url, str) or not url.strip():
        raise SeeError("url must be a non-empty string")
    steps = validate_flow(flow)
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = list(viewports or VIEWPORTS)
    unknown = [n for n in names if n not in VIEWPORTS]
    if unknown:
        raise SeeError(f"unknown viewport(s): {', '.join(unknown)} (known: {', '.join(VIEWPORTS)})")

    sync_playwright = _playwright()
    console_errors: list[dict] = []
    console_warnings: list[dict] = []
    page_errors: list[dict] = []
    failed_requests: list[dict] = []
    flow_results: dict[str, list] = {}
    structures: dict[str, dict] = {}
    screenshots: dict[str, str] = {}

    try:
        pw_cm = sync_playwright()
        pw = pw_cm.__enter__()
    except Exception as e:  # pragma: no cover - browser launch failure path
        raise SeeError(f"could not start Playwright: {type(e).__name__}: {e}") from e

    version = "unknown"
    try:
        try:
            version = pw.chromium._impl_obj._browser_type.name  # not reliable; fall through
        except Exception:
            version = "chromium"
        try:
            from importlib.metadata import version as _pkg_version
            version = _pkg_version("playwright")
        except Exception:
            pass

        try:
            browser = pw.chromium.launch(headless=True)
        except Exception as e:
            raise SeeError(
                "could not launch headless Chromium (run `python -m playwright install chromium`): "
                f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
            ) from e

        try:
            for vp in names:
                spec = dict(VIEWPORTS[vp])
                label = "shot"
                phase = ["load"]
                context = browser.new_context(
                    viewport={"width": spec["width"], "height": spec["height"]},
                    device_scale_factor=spec["device_scale_factor"],
                    is_mobile=spec["is_mobile"], has_touch=spec["has_touch"],
                )
                page = context.new_page()
                page.set_default_timeout(timeout_ms)

                def on_console(msg, _vp=vp, _phase=phase):
                    entry = {"viewport": _vp, "at": _phase[0], "text": str(msg.text)[:500]}
                    if msg.type == "error":
                        console_errors.append(entry)
                    elif msg.type == "warning":
                        console_warnings.append(entry)

                def on_page_error(err, _vp=vp, _phase=phase):
                    page_errors.append({"viewport": _vp, "at": _phase[0],
                                        "text": str(err)[:500]})

                def on_request_failed(req, _vp=vp):
                    failed_requests.append({"viewport": _vp, "url": req.url[:300],
                                            "failure": (req.failure or "failed")[:200]})

                def on_response(resp, _vp=vp):
                    if resp.status >= 400:
                        failed_requests.append({"viewport": _vp, "url": resp.url[:300],
                                                "status": resp.status})

                page.on("console", on_console)
                page.on("pageerror", on_page_error)
                page.on("requestfailed", on_request_failed)
                page.on("response", on_response)

                try:
                    page.goto(url, wait_until="load", timeout=timeout_ms)
                except Exception as e:
                    raise SeeError(
                        f"could not load {url}: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
                    ) from e
                if wait_ms:
                    page.wait_for_timeout(wait_ms)

                before_path = out / f"{label}-{vp}.png"
                page.screenshot(path=str(before_path), full_page=full_page)
                screenshots[vp] = str(before_path)
                structures[vp] = _dedupe_structure(page.evaluate(_STRUCTURE_JS))

                if steps:
                    phase[0] = "flow"
                    flow_results[vp] = run_flow(page, steps, label, vp, out, wait_ms,
                                                timeout_ms, page_errors)
                    if wait_ms:
                        page.wait_for_timeout(wait_ms)
                    after_path = out / f"{label}-{vp}-after.png"
                    page.screenshot(path=str(after_path), full_page=full_page)
                    screenshots[vp + "_after"] = str(after_path)
                    structures[vp + "_after"] = _dedupe_structure(page.evaluate(_STRUCTURE_JS))

                context.close()
        finally:
            try:
                browser.close()
            except Exception:
                pass
    finally:
        try:
            pw_cm.__exit__(None, None, None)
        except Exception:
            pass

    issues = deterministic_issues(structures, flow_results, console_errors, page_errors,
                                  failed_requests)
    blocking = [i for i in issues if i["severity"] in ("blocker", "major")]
    report = {
        "stage": "see",
        "url": url,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "playwright_version": version,
        "viewports": {n: {k: VIEWPORTS[n][k] for k in ("width", "height")} for n in names},
        "screenshots": screenshots,
        "flow": flow_results,
        "flow_steps": len(steps),
        "console_errors": console_errors,
        "console_warnings": console_warnings,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "structure": structures,
        "issues": issues,
        "deterministic_verdict": "FAIL" if blocking else "PASS",
        "ok": not blocking and not console_errors and not page_errors,
    }
    report_path = out / "see-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _flow_from_file(path: str) -> list:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SeeError(f"could not read flow file {path}: {e}") from e


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m megacook.vibe.see",
        description="SEE stage: headless screenshots (desktop+mobile), main-flow click-through, "
                    "console errors and a spec review of the screenshots.")
    parser.add_argument("--url", help="page URL (http:// or file://)")
    parser.add_argument("--out", help="directory for screenshots and see-report.json")
    parser.add_argument("--report",
                        help="existing see-report.json to summarise offline "
                             "(no browser, model or writes; counts only)")
    parser.add_argument("--flow", help="JSON file with the main-flow step list")
    parser.add_argument("--spec", help="spec.md; when given the screenshots are reviewed against it")
    parser.add_argument("--no-vision", action="store_true",
                        help="never send screenshots to a vision model; review page structure only")
    parser.add_argument("--allow-direct-gemini", action="store_true",
                        help="opt in to the direct Gemini free-tier endpoint (refused while the "
                             "kill switch is on or the content is private)")
    parser.add_argument("--no-review", action="store_true", help="capture evidence only")
    parser.add_argument("--router-url", default="http://127.0.0.1:8787")
    parser.add_argument("--json", action="store_true", help="print the full JSON results")
    args = parser.parse_args(argv)

    if args.report:
        if args.url or args.out or args.flow or args.spec:
            print("SEE ERROR: --report is offline and cannot be combined with "
                  "--url/--out/--flow/--spec", file=sys.stderr)
            return 2
        try:
            summary = summarize_report(load_report(args.report))
        except SeeError as e:
            print(f"SEE ERROR: {e}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2) if args.json
              else format_report_summary(summary))
        return 0 if summary["effective_verdict"] == "PASS" else 1

    if not args.url or not args.out:
        print("SEE ERROR: --url and --out are required unless --report is given",
              file=sys.stderr)
        return 2

    try:
        flow = _flow_from_file(args.flow) if args.flow else None
        report = capture(args.url, args.out, flow)
    except SeeError as e:
        print(f"SEE ERROR: {e}", file=sys.stderr)
        return 2

    result = {"report": report}
    review = None
    review_error = None
    if args.spec and not args.no_review:
        from .visual_review import review as run_review, ReviewError  # local import: optional use
        try:
            spec_text = Path(args.spec).read_text(encoding="utf-8")
            review = run_review(report, spec_text, allow_vision=not args.no_vision,
                                allow_direct_gemini=args.allow_direct_gemini,
                                router_url=args.router_url)
            (Path(args.out) / "see-review.json").write_text(
                json.dumps(review, indent=2) + "\n", encoding="utf-8")
        except (OSError, ReviewError) as e:
            print(f"REVIEW ERROR: {e}", file=sys.stderr)
            review = None
            review_error = str(e)
            result["review_error"] = review_error
        else:
            result["review"] = review

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"SEE {report['deterministic_verdict']}: {args.url}")
        print(f"  screenshots: {len(report['screenshots'])} in {args.out}")
        print(f"  flow steps: {sum(len(v) for v in report['flow'].values())} run, "
              f"{sum(1 for v in report['flow'].values() for s in v if not s['ok'])} failed")
        print(f"  console errors: {len(report['console_errors'])}, "
              f"page errors: {len(report['page_errors'])}, "
              f"issues: {len(report['issues'])}")
        if review:
            print(f"REVIEW {review['verdict']} ({review['mode']}, {review.get('model')})")
            for iss in review.get("issues", [])[:8]:
                print(f"  - [{iss.get('severity')}] {iss.get('where')}: {iss.get('what')}")

    if review:
        return {"PASS": 0, "FAIL": 1}.get(review.get("verdict"), 2)
    if review_error is not None:
        # A review was requested but produced no verdict: that is
        # UNVERIFIED/error (2), never a PASS.  A deterministic FAIL is
        # already proved by the browser, so it still exits 1.
        return 1 if report["deterministic_verdict"] == "FAIL" else 2
    return 0 if report["deterministic_verdict"] == "PASS" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
