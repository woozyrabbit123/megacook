# SEE stage — headless screenshots, main-flow run, visual reviewer

Pipeline step 6 of the vibe-coding loop: *"for anything with a screen, use headless
Playwright to screenshot desktop and mobile, click through the main flow, and collect
console errors. A reviewer checks the screenshots against the spec."*

Module: `megacook/vibe/see.py` (capture) and `megacook/vibe/visual_review.py` (reviewer).
Both are stdlib-only at import time; Playwright is an optional extra.

```bash
uv pip install 'megacook[see]'          # or: uv pip install playwright
python -m playwright install chromium   # one-off browser download (~150 MB, free)
```

## Capture

```python
from megacook.vibe.see import capture

report = capture("http://127.0.0.1:8000", "shots", flow=[
    {"op": "fill", "selector": "#desc", "value": "Dinner"},
    {"op": "fill", "selector": "#amount", "value": "60"},
    {"op": "click", "selector": "#add"},
    {"op": "expect_text", "text": "Dinner"},
])
```

What one call does:

* opens the URL in headless Chromium at **desktop 1280×800** and **mobile 390×844**
  (`is_mobile`, touch, DPR 2),
* takes `shot-<vp>.png` before the main flow and, when a flow is given,
  `shot-<vp>-after.png` after it (full page by default), plus
  `shot-<vp>-<name>.png` for any `{"op": "screenshot", "name": ...}` step
  (named-step shots are files in the out directory only: they are not listed
  in `report["screenshots"]` and are not sent to the reviewer),
* runs the flow steps on **both** viewports,
* records `console.error` text, uncaught page errors, failed requests and 4xx/5xx
  responses, tagged with viewport and phase (`load` / `flow`),
* reads page structure at each stage (see below),
* writes `see-report.json` into the out directory and returns the report dict.

Flow ops (`op` + fields): `click{selector}`, `fill{selector,value}`,
`select{selector,value}`, `press{selector,key}`, `wait{ms}` (≤ 60000),
`expect_text{text}` (normalised, case-sensitive substring of visible body text),
`expect_visible{selector}`, `screenshot{name?}`. A failing step never aborts the run;
it is recorded as `{"ok": false, "error": ...}` evidence.

### Deterministic checks (`report["issues"]`, `deterministic_verdict`)

Probed in the browser with no model involved:

| kind | severity | detects |
|---|---|---|
| `flow_step_failed` | blocker | selector missing, click failed, expectation missed |
| `console_error`, `page_error` | blocker | `console.error`, uncaught exceptions |
| `control_covered` | blocker | a button/link/input is underneath another element (`elementFromPoint`) |
| `horizontal_overflow` | major | `document.scrollWidth > innerWidth` |
| `text_clipped` | major | `scrollWidth/scrollHeight > clientWidth/clientHeight` with non-visible overflow |
| `offscreen_control`, `offscreen_text` | major | an element lies partly outside the viewport horizontally |
| `request_failed` | major | failed request or 4xx/5xx response |
| `low_contrast` | minor | WCAG AA contrast shortfall against the resolved background |

`deterministic_verdict` is `FAIL` if any blocker/major issue exists, else `PASS`.

## Review

```bash
python -m megacook.vibe.see --url http://127.0.0.1:8000 --out shots \
    --flow flow.json --spec spec.md
# or, against an existing report:
python -m megacook.vibe.visual_review --report shots/see-report.json --spec spec.md
```

Exit codes: `0` PASS, `1` FAIL, `2` UNVERIFIED / error. That includes a
requested review that produces no verdict (unreadable `--spec`, or no reviewer
model returning a valid reply): it exits `2`, never `0` on the deterministic
verdict alone — unless the deterministic verdict is already FAIL, which stays
`1` because the browser proved it. Capture-only runs (no `--spec`, or
`--no-review`) exit `0`/`1` on the deterministic verdict. `--no-vision` still
captures screenshots, but does not send them to a model: the review uses page
structure + console evidence only. `--no-review` stops after capture (a
`--spec` given with it is ignored). `--allow-direct-gemini` opts in to the
direct Gemini free-tier endpoint (it is refused while the kill switch is on or
content is private). Both CLIs also accept `--router-url` (default
`http://127.0.0.1:8787`) and `--json` (print the full JSON result instead of
the summary); `visual_review` additionally accepts `--out` for where to write
the review JSON (default: `see-review.json` next to the report).

The reviewer sends the spec, the deterministic evidence (flow results, errors,
structure) and the readable screenshots (desktop/mobile, before and — when a
flow ran — after) to a vision model and requires one JSON object:

```json
{"verdict": "PASS|FAIL|UNVERIFIED",
 "checks": [{"id": "A1", "check": "...", "verdict": "pass|fail|unknown",
             "where": "desktop|mobile|both|n/a", "evidence": "..."}],
 "issues": [{"severity": "blocker|major|minor", "where": "desktop|mobile|both|page|n/a",
             "what": "...", "evidence": "..."}]}
```

Rules enforced by `validate_review()` before a reply is accepted (no valid reply → the
next target is tried; the model gets its validation errors back once per target):

* `verdict` must be in `PASS` / `FAIL` / `UNVERIFIED`; at least one check.
* `PASS` needs every check `pass`, no blocker/major issue **and no `unknown` check**.
* `FAIL` needs at least one failed check or a blocker/major issue.
* `UNVERIFIED` is for "no failure found, but something could not be confirmed";
  it is rejected if any check failed or any blocker/major issue is present
  (that is a `FAIL`).
* Checks with `pass`/`fail` need non-empty evidence; the reply must be parseable JSON
  (a fenced ```json block is tolerated).

After validation the deterministic verdict is applied as a hard gate: **any blocker or
major issue proved by the browser forces `verdict: "FAIL"`** even if the model said
PASS (`overridden_by_deterministic: true` records that this happened).

### Review modes and the fire drill

* `mode: "vision"`, `vision: true` — screenshots were attached and a vision model
  answered.
* `mode: "structure"`, `vision: false` — no vision model was reachable (or
  `--no-vision`); the prompt tells the model that it **cannot** confirm anything that
  needs pixels and must answer `unknown` for those checks, so the result can at best
  be `PASS` (when every check is verifiable from the report) or `UNVERIFIED` — never a
  visual PASS by default. `vision_error` records why vision was unavailable.

### Vision backends (free only, in order)

The default chain goes through the local router only:

1. router — `gemini/gemini-3.5-flash-lite`
2. router — `openrouter/nvidia/nemotron-3.5-super-vl:free`
3. router — `openrouter/google/gemma-4-31b-it:free`

Fallback when all three fail: router `auto` in structure mode. No paid provider is
called anywhere.

A direct Gemini free-tier endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`,
model `gemini-3.5-flash-lite`, `Authorization: Bearer $GEMINI_API_KEY`) is **not** in
the default chain because it would bypass the router's controls and quota cap. It is
available only with the explicit `--allow-direct-gemini` CLI flag (or
`allow_direct_gemini=True` in Python), and even then it is refused when the kill
switch is on (`MEGACOOK_KILL_SWITCH` or `/etc/megacook/kill-switch`) or when the
request content is private/private-pattern-matched. `default_vision_targets()` never
includes it without the opt-in, and the refusal is re-checked with the actual
messages before every direct send.

State of the chain when the stage was built (2026-12-30 05:00Z), measured, not assumed:

| backend | image input | result at the time |
|---|---|---|
| direct Gemini `gemini-3.5-flash-lite` (opt-in only) | yes | **works** — read the screenshot text and reported the planted bugs; ~7–10 s |
| router `gemini/gemini-3.5-flash-lite` | yes | HTTP 503 — router's conservative Gemini daily budget was spent (`available: false`) |
| router `openrouter/nvidia/nemotron-3.5-super-vl:free` | intended | HTTP 503 — upstream: "content safety screening is temporarily unavailable" (text works) |
| router `openrouter/google/gemma-4-31b-it:free` / `gemma-4-26b` | yes (catalogue) | upstream 429 shared-pool rate limit |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` direct | — | same 503 safety-screening outage |

The proof run below used the direct Gemini endpoint before it was gated; on the
rebased branch the same evidence collection is reproducible with
`--allow-direct-gemini`, and the default run stays router-only. The router's Gemini
counter stays authoritative for router-routed calls.

## Proof fixtures

`tests/fixtures/see/` holds a small bill-splitter app and three variants:

* `good.html` — clean.
* `buggy_visual.html` — **planted UI bugs only**: amount column capped at 4ch so the
  balances are clipped (`$60.00` → `$60.`), and the "Ben owes" row is near-white on
  white (1.24:1). No console errors; the main flow still passes.
* `buggy_console.html` — **planted JS bugs**: `console.error` on add and an uncaught
  `TypeError` before the totals render.
* `flow.json`, `spec.md` — the main flow (A1–A6) both are written against.

`tests/test_vibe_see.py` covers flow validation, issue mapping, reply validation,
prompt building, the review loop (repair, fallback, override), and real headless runs
of all three fixtures. `MEGACOOK_LIVE_VISION=1 pytest tests/test_vibe_see.py -k vision_reviewer`
runs the real model review end-to-end; without the variable it skips.

## Integration notes

* `summary_markdown(report, review)` renders a PR-comment table (verdict, check
  list, screenshots, machine defects) — attach it with the screenshot PNGs to the PR.
* The screenshots in `report["screenshots"]` (and `report["report_path"]`) are
  absolute paths, even when the out directory was given as a relative path; the
  caller copies them where the PR body can link them
  (`summary_markdown(..., shot_prefix=...)`).
* SEE evidence is evidence for the PR stage, not a merge gate by itself: a `FAIL`
  goes back to the builder like a failing test; the reviewer stays a different model
  from the builder.
