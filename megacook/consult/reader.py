"""Send a prompt to one browser tab and read the answer honestly.

The rules (paid for already by the playbook):

* Delivery proof is the unique consult marker appearing in the conversation text with the
  composer's own text subtracted -- "composer is empty" is not proof of sending.
* The marker must still be there 2.5s later, otherwise the status is ``sent-transient``.
* Read the DOM, not pixels; slice the answer after the marker and accept it only when the
  text is quiet across several reads.
* Report the status actually held: ``answered`` / ``sent-not-yet`` / ``sent-unverified`` /
  ``sent-transient`` / ``not-sent``.  Nothing failed is upgraded to "participated".
"""
from __future__ import annotations

import json
import re
import time

from .errors import TransportError

READY_TIMEOUT = 25.0
SEND_CONFIRM_DELAY = 1.2
PERSIST_DELAY = 2.5
ANSWER_TIMEOUT = 150.0
POLL = 2.0
QUIET_READS = 3  # consecutive identical non-streaming answer reads after the first
CONFIDENCE_GRACE_READS = 3  # extra identical reads required when CONFIDENCE is missing

_HELPERS = """
const __vis = (e) => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e);
  return r.width > 16 && r.height > 10 && s.display !== 'none' && s.visibility !== 'hidden'; };
const __comps = () => [...document.querySelectorAll('textarea, [contenteditable="true"], [role="textbox"]')].filter(__vis);
const __val = (c) => (c.value !== undefined ? c.value : (c.innerText || ''));
const __nonComposerText = () => { let t = document.body.innerText || '';
  for (const c of __comps()) { const v = __val(c); if (v && v.trim()) t = t.split(v).join(''); } return t; };
"""

READY_JS = "(() => {" + _HELPERS + """
  const body = document.body.innerText || '';
  const capSel = 'iframe[src*="captcha" i], iframe[src*="challenges.cloudflare" i], iframe[title*="captcha" i], [class*="captcha" i], [id*="captcha" i]';
  const captchaEl = [...document.querySelectorAll(capSel)].some(e => __vis(e));
  const challenge = captchaEl || /just a moment|performing security verification|verify you(?:'re| are) human|checking your browser|cf-chl|turnstile/i.test(document.title + ' ' + body.slice(0, 400));
  return {url: location.href, title: document.title, composer: __comps().length > 0,
          challenge: challenge,
          body: body.slice(0, 300)};
})()"""

FOCUS_JS = "(() => {" + _HELPERS + """
  const comps = __comps().sort((a, b) => __val(b).length - __val(a).length);
  if (!comps.length) return 'NO-COMPOSER';
  const c = comps[0];
  c.focus();
  try {
    if (c.tagName === 'TEXTAREA' || c.tagName === 'INPUT') {
      const n = __val(c).length; if (c.setSelectionRange) c.setSelectionRange(n, n);
    } else {
      const r = document.createRange(); r.selectNodeContents(c); r.collapse(false);
      const s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
    }
  } catch (e) {}
  return 'OK:' + c.tagName;
})()"""

COMPOSER_LEN_JS = "(() => {" + _HELPERS + """
  const comps = __comps();
  if (!comps.length) return -1;
  return Math.max(...comps.map(c => __val(c).length));
})()"""

_SEND_SELECTORS = [
    'button[data-testid="send-button"]',
    'button[aria-label="Send message"]',
    'button.send-button',
    'button.sendMessageButton',
    '#send-message-button',
    'ms-run-button button',
    'button[data-testid*="send" i]',
    'button[aria-label*="send" i]',
    'button[class*="send-button" i]',
    'button[type="submit"]',
]

_SEND_FIND = """
  const sels = %s;
  const seen = new Set();
  const ok = (b) => {
    if (!b || seen.has(b)) return null; seen.add(b);
    if (!__vis(b) || b.disabled || b.getAttribute('aria-disabled') === 'true') return null;
    const r = b.getBoundingClientRect();
    if (r.width < 8 || r.height < 8) return null;
    return b;
  };
  for (const sel of sels) {
    for (const b of document.querySelectorAll(sel)) {
      const hit = ok(b); if (hit) return hit;
    }
  }
  for (const b of document.querySelectorAll('button, [role="button"]')) {
    const tag = ((b.getAttribute('aria-label') || '') + ' ' + (b.getAttribute('data-testid') || '')
      + ' ' + (b.className || '') + ' ' + (b.innerText || '')).toString();
    if (!/\\bsend\\b|submit|\\brun\\b/i.test(tag)) continue;
    const hit = ok(b); if (hit) return hit;
  }
  return null;
""" % json.dumps(_SEND_SELECTORS)

SEND_RECT_JS = "(() => {" + _HELPERS + """
  const b = (() => {""" + _SEND_FIND + """})();
  if (!b) return null;
  const r = b.getBoundingClientRect();
  return {x: r.left + r.width / 2, y: r.top + r.height / 2,
          label: ((b.getAttribute('aria-label') || b.getAttribute('data-testid') || b.className || '') + '').slice(0, 80)};
})()"""

JS_SEND_CLICK_JS = "(() => {" + _HELPERS + """
  const b = (() => {""" + _SEND_FIND + """})();
  if (!b) return false;
  b.click();
  return true;
})()"""

EXPAND_JS = """(() => {
  let n = 0;
  for (const e of document.querySelectorAll('button, [role="button"], span, div')) {
    if ((e.innerText || '').trim() !== 'Show more') continue;
    const r = e.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;
    if (e.children.length > 3) continue;
    e.click(); n++;
  }
  return n;
})()"""

STREAMING_JS = "(() => {" + _HELPERS + """
  const bs = [...document.querySelectorAll('button, [role="button"]')];
  return bs.some(b => {
    if (!__vis(b)) return false;
    const s = [b.getAttribute('aria-label') || '', b.getAttribute('data-testid') || '',
               (b.innerText || '').trim()].join(' ');
    return /stop (generating|streaming|responding|search|model)/i.test(s) ||
           /^stop\\b/i.test((b.innerText || '').trim()) || /\\bstop\\b/i.test(b.getAttribute('aria-label') || '');
  });
})()"""


def marker_in_body_js(marker: str, end_marker: str | None = None) -> str:
    return "(() => {" + _HELPERS + """
  const m = %s, e = %s;
  const t = __nonComposerText();
  return t.includes(m) || (e !== "" && t.includes(e));
})()""" % (json.dumps(marker), json.dumps(end_marker or ""))


def slice_js(marker: str, end_marker: str | None = None) -> str:
    return "(() => {" + _HELPERS + """
  const m = %s, e = %s;
  const t = __nonComposerText();
  if (e !== "") { const j = t.lastIndexOf(e); if (j >= 0) return t.slice(j + e.length); }
  const mi = t.lastIndexOf('MECHANISM:');
  if (mi >= 0) return t.slice(mi);
  const i = t.lastIndexOf(m);
  return i < 0 ? null : t.slice(i + m.length);
})()""" % (json.dumps(marker), json.dumps(end_marker or ""))


_CHROME_EXACT = {
    "", "copy", "copied", "copy code", "copy response", "edit", "more", "share", "like",
    "dislike", "good response", "bad response", "regenerate", "regenerate response",
    "retry", "try again", "stop", "stop generating", "send", "response complete",
    "continue", "continue generating", "read aloud", "listen", "report", "save", "pin",
    "download", "feedback", "new chat", "upgrade", "sign in", "log in", "share chat",
    "export", "delete", "rename", "sources", "related", "ask follow-up",
    # surface names / status tokens that render as standalone lines
    "you", "grok", "fast", "expert", "grok finished responding", "chatgpt", "claude",
    "gemini", "deepseek", "qwen", "kimi", "perplexity", "thinking", "thought",
    "searching", "show more", "show less",
}
_CHROME_RE = (
    re.compile(r"^thought for\b.*$", re.I),
    re.compile(r"^thinking\b.*$", re.I),
    re.compile(r"^(?:analyzing|searching|browsing|reading|reasoning|planning|working)\b.*$",
               re.I),
    re.compile(r"^\d+\s+(?:sources?|web results?|citations?|results?)$", re.I),
    re.compile(r"^(?:show|view)\s+(?:more|less)$", re.I),
    re.compile(r"^(?:generated|answered)\s+.*$", re.I),
    re.compile(r"^[\u200b\ufeff\s]+$"),
    re.compile(r"^(?:\.{3}|…)$"),
    re.compile(r"^(?:skip to (?:main )?content|new chat)$", re.I),
    re.compile(r"^(?:searched|searching|browsing|reading) the web\.?$", re.I),
    re.compile(r"^AI-generated content may not be accurate\.?$", re.I),
    re.compile(r"^thinking(?:\.{0,3}|…)?$", re.I),
)
_CHIP_RE = re.compile(
    r"^(?:Explore|Investigate|Explain|Compare|Brainstorm|Outline|Draft|Write|Summarize|"
    r"Analyze|Generate|Create|Tell me|Show me|How to|How do|How can|Run|Test|Check|"
    r"Propose|Challenge|Ask|Try)\b.{0,110}$")


_CITATION_RE = re.compile(r"\s*(?:[a-z0-9-]+\.)+[a-z]{2,}\+\d+\s*")
_TRAILING_CITE_RE = re.compile(r"(?:[a-z0-9-]+\.)+[a-z]{2,}\d*\s*$")
_LABELS = ("MECHANISM", "FALSIFIER", "TEST", "PREDICTION", "CONFIDENCE")
_LABEL_RE = {lab: re.compile(lab + r"\s*:") for lab in _LABELS}
_CONF_TAIL_RES = (
    re.compile(r"\d+\s+sources?\b"),
    re.compile(r"\bSources\b"),
    re.compile(r"\bShow me\b"),
    re.compile(r"\bAsk a follow-up\b"),
    re.compile(r"\bShare\b"),
    re.compile(r"\bSearch\s"),
    re.compile(r"\bComputer\s"),
    re.compile(r"\bModel\s"),
)


def _cut_conf_tail(conf: str) -> str:
    for rx in _CONF_TAIL_RES:
        m = rx.search(conf)
        if m and m.start() > 20:
            conf = conf[:m.start()]
    return _TRAILING_CITE_RE.sub("", conf).rstrip()


def _shape_slice(raw: str) -> str | None:
    """If all five labels are present, rebuild MECHANISM..CONFIDENCE as separate sets."""
    pos = []
    for lab in _LABELS:
        m = _LABEL_RE[lab].search(raw)
        if not m:
            return None
        pos.append(m)
    if any(pos[i].start() >= pos[i + 1].start() for i in range(len(pos) - 1)):
        return None
    segs = []
    for i, lab in enumerate(_LABELS):
        start = pos[i].start()
        end = pos[i + 1].start() if i + 1 < len(pos) else len(raw)
        seg = raw[start:end].strip()
        seg = _TRAILING_CITE_RE.sub("", seg).rstrip()
        segs.append(seg)
    segs[-1] = _cut_conf_tail(segs[-1])
    return "\n".join(segs)


def clean_answer(raw: str | None) -> str:
    """Strip browser chrome from the raw text after the marker."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    shaped = _shape_slice(text)
    if shaped is not None:
        text = shaped
    else:
        for lab in _LABELS:
            text = re.sub(r"\s*(" + lab + r")\s*:", r"\n\1:", text)
    text = _CITATION_RE.sub(" ", text)
    lines = text.split("\n")
    kept: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.lower() in _CHROME_EXACT:
            continue
        if any(rx.match(stripped) for rx in _CHROME_RE):
            continue
        kept.append(line.rstrip())
    text = "\n".join(kept)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return _drop_trailing_chips(text)


def _drop_trailing_chips(text: str) -> str:
    """Drop suggestion-chip lines at the very end (no final punctuation, verb-led, short)."""
    lines = text.split("\n")
    out = list(lines)
    while out:
        last = out[-1].strip()
        if not last:
            out.pop()
            continue
        if _CHIP_RE.match(last) and not last.endswith((".", "!", "?", "`", ":")):
            out.pop()
            continue
        break
    return "\n".join(out).strip()


def _looks_like_answer(text: str) -> bool:
    """An answer either carries the agreed shape labels or is long enough to be real prose."""
    if not text:
        return False
    if all(lab in text for lab in ("MECHANISM", "FALSIFIER", "TEST", "PREDICTION", "CONFIDENCE")):
        return True
    if "MECHANISM" in text and len(text) >= 60:
        return True
    return len(text) >= 120


def wait_ready(tab, timeout: float = READY_TIMEOUT, sleep=time.sleep,
               clock=time.monotonic) -> dict:
    """Poll until the page has a visible composer and is not behind a bot wall."""
    deadline = clock() + timeout
    last: dict = {}
    while True:
        try:
            info = tab.eval(READY_JS) or {}
        except TransportError as exc:
            last = {"error": str(exc)}
            info = {}
        except Exception as exc:  # noqa: BLE001 - navigation in flight destroys the context
            last = {"error": str(exc)}
            info = {}
        if info:
            last = info
        if info.get("challenge"):
            return {"ready": False, "reason": "challenge-wall", **info}
        if info.get("composer"):
            return {"ready": True, "reason": "composer-visible", **info}
        if clock() >= deadline:
            return {"ready": False, "reason": "no-composer", **last}
        sleep(1.0)


def _marker_in_body(tab, marker: str, end_marker: str | None = None) -> bool:
    try:
        return bool(tab.eval(marker_in_body_js(marker, end_marker), timeout=15))
    except Exception:  # noqa: BLE001
        return False


def _wait_persistent(tab, marker: str, end_marker: str | None = None, *,
                     total: float = 12.0, gap: float | None = None,
                     sleep=time.sleep, clock=time.monotonic) -> bool:
    """The marker must be present continuously for ``gap`` seconds before it counts."""
    if gap is None:
        gap = PERSIST_DELAY
    deadline = clock() + total
    seen_at = None
    while clock() < deadline:
        if _marker_in_body(tab, marker, end_marker):
            if seen_at is None:
                seen_at = clock()
            elif clock() - seen_at >= gap:
                return True
        else:
            seen_at = None
        sleep(0.5)
    return False


def submit_prompt(tab, prompt: str, marker: str, end_marker: str | None = None, *,
                  sleep=time.sleep, clock=time.monotonic, sendguard_store=None) -> dict:
    """Type the prompt, submit it (Enter, then trusted click, then JS click), verify marker.

    With ``sendguard_store`` set, the send is reserved through sendguard just
    before submitting, keyed by the consult marker (stable per consult+seat):
    a retried submit of the same consult returns ``duplicate-suppressed``
    instead of posting the prompt to the surface a second time.
    """
    focused = tab.eval(FOCUS_JS) or ""
    if focused == "NO-COMPOSER":
        return {"status": "not-sent", "detail": "no-composer"}
    tab.insert_text(prompt)
    sleep(0.4)
    filled = tab.eval(COMPOSER_LEN_JS)
    if not isinstance(filled, (int, float)) or filled <= 0:
        return {"status": "not-sent", "detail": "composer-empty-after-insert"}
    if sendguard_store is not None:
        from ..sendguard import reserve_external_send
        if not reserve_external_send(sendguard_store, f"consult:{marker}"):
            return {"status": "duplicate-suppressed", "detail": "sendguard-key-already-used",
                    "delivered": False}

    method = "enter"
    tab.press_enter()
    sleep(SEND_CONFIRM_DELAY)
    if not _marker_in_body(tab, marker, end_marker):
        clen = tab.eval(COMPOSER_LEN_JS)
        if isinstance(clen, (int, float)) and clen > 0:
            # Enter inserted a newline instead of sending: click the send button
            rect = tab.eval(SEND_RECT_JS, timeout=15)
            if isinstance(rect, dict) and "x" in rect and "y" in rect:
                method = "click"
                tab.click_xy(float(rect["x"]), float(rect["y"]))
                sleep(SEND_CONFIRM_DELAY)
            if not _marker_in_body(tab, marker, end_marker) and \
                    (tab.eval(COMPOSER_LEN_JS) or 0) > 0:
                if tab.eval(JS_SEND_CLICK_JS, timeout=15):
                    method += "+js"
                    sleep(SEND_CONFIRM_DELAY)

    if not _marker_in_body(tab, marker, end_marker):
        # SPA surfaces navigate to a new chat URL after send; the bubble can take seconds
        if not _wait_persistent(tab, marker, end_marker, total=6.0, sleep=sleep, clock=clock):
            return {"status": "sent-unverified", "detail": "marker-not-in-conversation",
                    "delivered": False, "submit": method}
    if not _wait_persistent(tab, marker, end_marker, sleep=sleep, clock=clock):
        return {"status": "sent-transient", "detail": "marker-vanished", "delivered": False,
                "submit": method}
    return {"status": "delivered", "delivered": True, "submit": method}


_DONE_SIGNAL_RE = re.compile(r"finished responding|finished thinking|response complete|stopped generating", re.I)


def read_answer(tab, marker: str, end_marker: str | None = None, *,
                timeout: float = ANSWER_TIMEOUT, poll: float = POLL,
                quiet_reads: int = QUIET_READS, sleep=time.sleep,
                clock=time.monotonic) -> dict:
    """Wait for a quiet answer after the marker.  Returns ``{status, text, quiet_reads}``."""
    deadline = clock() + timeout
    previous = None
    quiet = 0
    last = ""
    while True:
        try:
            tab.eval(EXPAND_JS, timeout=10)
        except Exception:  # noqa: BLE001
            pass
        try:
            raw = tab.eval(slice_js(marker, end_marker), timeout=20)
        except Exception:  # noqa: BLE001
            raw = None
        current = clean_answer(raw if isinstance(raw, str) else "")
        is_answer = _looks_like_answer(current)
        done = bool(isinstance(raw, str) and _DONE_SIGNAL_RE.search(raw))
        try:
            streaming = bool(tab.eval(STREAMING_JS, timeout=10))
        except Exception:  # noqa: BLE001
            streaming = False
        if is_answer and not streaming and current == previous:
            quiet += 1
        else:
            quiet = 0
        previous = current
        if is_answer:
            last = current
        has_confidence = "CONFIDENCE" in current.upper()
        if is_answer and quiet >= quiet_reads and (has_confidence or done or
                                                   quiet >= quiet_reads + CONFIDENCE_GRACE_READS):
            return {"status": "answered", "text": current, "quiet_reads": quiet}
        if clock() >= deadline:
            break
        sleep(poll)
    if last:
        return {"status": "sent-not-yet", "text": last, "quiet_reads": quiet}
    return {"status": "sent-not-yet", "text": "", "quiet_reads": quiet}


def deliver_and_read(tab, prompt: str, marker: str, end_marker: str | None = None, *,
                     answer_timeout: float = ANSWER_TIMEOUT, poll: float = POLL,
                     sleep=time.sleep, clock=time.monotonic, sendguard_store=None) -> dict:
    """Submit ``prompt`` and read the answer; never raises for surface-level failures."""
    try:
        submitted = submit_prompt(tab, prompt, marker, end_marker, sleep=sleep, clock=clock,
                                  sendguard_store=sendguard_store)
    except Exception as exc:  # noqa: BLE001
        return {"status": "not-sent", "detail": f"{type(exc).__name__}: {exc}",
                "delivered": False}
    if not submitted.get("delivered"):
        return submitted
    result = read_answer(tab, marker, end_marker, timeout=answer_timeout, poll=poll,
                         sleep=sleep, clock=clock)
    return {**submitted, **result}


# -- offline extraction preview ---------------------------------------------------
# Operators debugging a stuck consult previously had to attach to a live tab (or
# re-send) to learn what the reader would extract.  preview_extraction answers
# that from captured conversation text alone: pure, no tab, no sends, no writes.

PREVIEW_MAX_INPUT_CHARS = 200_000
PREVIEW_MAX_EXCERPT_CHARS = 8_000
PREVIEW_DEFAULT_EXCERPT_CHARS = 2_000
_PREVIEW_MAX_MARKER_CHARS = 1_024
_PREVIEW_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]")


def _preview_result(status: str, **overrides) -> dict:
    base = {"status": status, "slice_found": False, "slice_via": None,
            "looks_like_answer": False, "labels_present": [],
            "labels_missing": list(_LABELS), "has_confidence": False,
            "done_signal": False, "raw_chars": 0, "scanned_chars": 0,
            "input_truncated": False, "cleaned_chars": 0, "line_count": 0,
            "excerpt": "", "excerpt_truncated": False}
    base.update(overrides)
    return base


def preview_extraction(body, marker: str | None = None,
                       end_marker: str | None = None, *,
                       max_chars: int = PREVIEW_DEFAULT_EXCERPT_CHARS) -> dict:
    """Preview what :func:`read_answer` would extract from captured text, offline.

    ``body`` is conversation text with composer text already subtracted (the
    same text ``slice_js`` sees).  Slicing mirrors ``slice_js`` precedence
    exactly -- end marker, then ``MECHANISM:``, then marker -- so the preview
    cannot promise an extraction the live reader would not make.  The result
    never echoes the prompt before the slice or the marker/end-marker strings
    themselves (an answer quoting them gets ``[marker]``), strips terminal and
    bidi control characters from the excerpt, and is bounded: input is scanned
    from the tail (latest answer wins, matching ``lastIndexOf``) and the
    excerpt is capped.  Non-string input or an oversized marker fails closed
    as ``invalid-input`` rather than raising into an operator loop.
    """
    if isinstance(max_chars, bool) or not isinstance(max_chars, int):
        raise TypeError("max_chars must be an int")
    max_chars = max(0, min(max_chars, PREVIEW_MAX_EXCERPT_CHARS))
    for m in (marker, end_marker):
        if m is not None and (not isinstance(m, str)
                              or len(m) > _PREVIEW_MAX_MARKER_CHARS):
            return _preview_result("invalid-input")
    if not isinstance(body, str):
        return _preview_result("invalid-input")
    if not body:
        return _preview_result("empty")
    raw_chars = len(body)
    scanned = body[-PREVIEW_MAX_INPUT_CHARS:]
    input_truncated = len(scanned) < raw_chars

    # Mirror slice_js: end marker first, then MECHANISM:, then the marker.
    # Empty markers are treated as absent -- "" would match everywhere and
    # leak the whole body (prompt included) into the excerpt.
    sliced: str | None = None
    via: str | None = None
    if end_marker:
        j = scanned.rfind(end_marker)
        if j >= 0:
            sliced, via = scanned[j + len(end_marker):], "end-marker"
    if sliced is None:
        mi = scanned.rfind("MECHANISM:")
        if mi >= 0:
            sliced, via = scanned[mi:], "mechanism"
    if sliced is None and marker:
        i = scanned.rfind(marker)
        if i >= 0:
            sliced, via = scanned[i + len(marker):], "marker"
    if sliced is None:
        return _preview_result("no-slice", raw_chars=raw_chars,
                               scanned_chars=len(scanned),
                               input_truncated=input_truncated)

    cleaned = clean_answer(sliced)
    for m in (marker, end_marker):
        if m:
            cleaned = cleaned.replace(m, "[marker]")
    cleaned = _PREVIEW_CONTROL_RE.sub("", cleaned)
    looks = _looks_like_answer(cleaned)
    present = [lab for lab in _LABELS if lab in cleaned]
    return _preview_result(
        "would-answer" if looks else "would-wait",
        slice_found=True, slice_via=via, looks_like_answer=looks,
        labels_present=present,
        labels_missing=[lab for lab in _LABELS if lab not in present],
        has_confidence="CONFIDENCE" in cleaned.upper(),
        done_signal=bool(_DONE_SIGNAL_RE.search(sliced)),
        raw_chars=raw_chars, scanned_chars=len(scanned),
        input_truncated=input_truncated, cleaned_chars=len(cleaned),
        line_count=cleaned.count("\n") + 1 if cleaned else 0,
        excerpt=cleaned[:max_chars],
        excerpt_truncated=len(cleaned) > max_chars)
