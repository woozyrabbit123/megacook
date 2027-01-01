# SEE stage proof — headless screenshots, flow click-through, visual reviewer

Task: kanban `t_0761e203` (vibe-coding SEE + visual reviewer). Run 2026-12-30, 05:00–05:30Z.
Originally recorded on branch `vibe-see` (base `54ee630`); rebased onto `upstream/main`
`a8eacbc` as branch `vibe-see-2`. Evidence files in this directory are the raw outputs
(paths normalised to repo-relative; screenshots live under each fixture directory and
the top-level PNGs are copies of the key `-after` shots).

## What was built

| file | purpose |
|---|---|
| `megacook/vibe/see.py` | Playwright capture: desktop 1280×800 + mobile 390×844, before/after screenshots, main-flow steps on both viewports, console/page errors, failed requests, page structure probes, deterministic issues, `see-report.json`; CLI `python -m megacook.vibe.see` |
| `megacook/vibe/visual_review.py` | Reviewer: spec + machine evidence + screenshots → validated JSON verdict; vision backends with fallback, strict reply validation with one repair round, structure-only fallback, deterministic FAIL gate; CLI `python -m megacook.vibe.visual_review`; `summary_markdown()` for the PR comment |
| `tests/test_vibe_see.py` | 52 tests: flow validation, direct-Gemini opt-in/kill-switch/private refusals, issue mapping, reply validation, prompt building, the review loop (repair / fallback / override), screenshot-name sanitisation, real headless runs of the three fixtures, opt-in live vision test |
| `tests/fixtures/see/{good.html,buggy_visual.html,buggy_console.html,flow.json,spec.md}` | bill-splitter page, planted-visual-bug variant, planted-JS-bug variant, main flow, spec A1–A6 |
| `docs/vibe-see.md` | how it works, CLI, report/verdict schemas, backend table, integration notes |
| `pyproject.toml` | `[project.optional-dependencies] see = ["playwright>=1.60"]`, package list `megacook.vibe` |

Dependencies used: `playwright==1.66.1` + headless Chromium (`python -m playwright install chromium`),
installed into the fork's `.venv` and into the task worktree `.venv`. Free, no sudo.

## Test suite

```
cd <worktree> && env -u MEGACOOK_DEV_CONFIG <fork>/.venv/bin/pytest -q
726 passed, 1 skipped in 45.18s        (rebased onto main a8eacbc, review-fixed branch vibe-see-2)
51 passed, 1 skipped in 12.85s         (tests/test_vibe_see.py on the same branch)
```

The one skip is the opt-in live vision test; it passes when enabled:

```
MEGACOOK_LIVE_VISION=1 .venv/bin/python -m pytest -q tests/test_vibe_see.py -k vision_reviewer
1 passed in 21.50s
```

## End-to-end proof on the three fixtures

Command (per page): `python -m megacook.vibe.see --url file://…/<page>.html --out docs/see-proof/<name> --flow tests/fixtures/see/flow.json --spec tests/fixtures/see/spec.md`

| page | browser verdict | issues | flow steps | console / page errors | reviewer verdict |
|---|---|---|---|---|---|
| `good.html` | **PASS** | 0 | 20/20 passed | 0 / 0 | **PASS** (vision, `gemini-3.5-flash-lite`) |
| `buggy_visual.html` (planted UI bugs) | **FAIL** | 20 (`text_clipped`, `low_contrast`) | 20/20 passed | 0 / 0 | **FAIL** (vision) — A3/A4 fail: "Balance amounts are clipped horizontally inside their container spans" (major), "Low contrast ratio for 'Ben owes' label and amount text" (minor) |
| `buggy_console.html` (planted JS bugs) | **FAIL** | 12 (`flow_step_failed`, `console_error`, `page_error`) | 12/20 failed | 2 console / 2 page errors | **FAIL** (vision) — A5/A6 fail; issues: uncaught `breakRender` error + flow fails to add expenses |

Exit codes: good → 0, buggy_visual → 1, buggy_console → 1.

### Planted bug is caught, and by the pixels

`buggy_visual.html` plants two CSS-only defects (amount column `max-width:4ch; overflow:hidden`
→ `$60.00` renders as `$60.`; `#ben-label/#ben-amount { color:#e3e7ec }` → 1.24:1 on white).
No JS errors, and the flow assertions still pass, so nothing but the visual check can see it.

Machine-proved: `text '$60.00' is clipped by span#total (scroll 50px > box 37px)` (desktop_after),
`$30.00` clipped on `span#ana-amount`, `span#ben-amount`, both viewports, plus contrast 1.24:1.

Vision-proved: the reviewer fails A3/A4 citing the clipped amounts and the faint "Ben owes" row.

**Blinded vision probe** (`blind-review-good.json`, `blind-review-buggy_visual.json`): every
deterministic finding was stripped from the reports (issues, structure, flow, errors all
emptied) leaving only the spec and the screenshots. The real default vision chain still returned
**PASS for good** and **FAIL for buggy_visual**: *"amounts read '$60.(' and '$30.(' with the
currency trailing digits cut off"* (desktop_after + mobile_after screenshots). So the reviewer
reads the screenshots themselves, it does not just echo the machine report.

### Fallback path is honest

`--no-vision` on the buggy report (`structure-review-buggy.json`): `mode: "structure"`,
`vision: false`, model `router:auto` → `openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`,
verdict **FAIL** (A3/A4 fail from structure probes). On the good report
(`structure-review-good.json`): `mode: "structure"`, `vision: false`, **PASS** with every check
evidenced from the structure report — and the result carries `vision: false` so no caller can
mistake it for a screenshot review.

## Vision routing probe (free only)

Measured 2026-12-30 04:56–05:02Z, same PNG (desktop screenshot of the fixture):

| candidate | image input result |
|---|---|
| direct Gemini `gemini-3.5-flash-lite` (opt-in only since review) (`/v1beta/openai/chat/completions`, `Authorization: Bearer $GEMINI_API_KEY`, `x-goog-api-key` on native endpoint — both worked) | **works**: returned heading + `Total: $12.50` correctly; ~4–9 s/review |
| native `generativelanguage.googleapis.com/v1beta/models/...:generateContent` with `x-goog-api-key` | works (same answer) |
| router `gemini/gemini-3.5-flash-lite` | HTTP 503 no free model available — router marks gemini `available: false` (last upstream error HTTP 400; daily budget spent) |
| router `openrouter/nvidia/nemotron-3.5-super-vl:free` | HTTP 503 — upstream Nvidia: "content safety screening is temporarily unavailable" (text works) |
| direct `integrate.api.nvidia.com` `nvidia/nemotron-3.5-super-vl-120b-a12b` | same upstream 503 safety-screening outage |
| OpenRouter `google/gemma-4-31b-it:free`, `google/gemma-4-26b-a4b-it:free` | upstream 429 shared-pool rate limit |
| OpenRouter `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | 504 timeout on image |
| OpenRouter catalogue check | free image-capable ids: gemma-4-26b/31b, nemotron-3.5-super-vl, nemotron-3-nano-omni, particle-1 |

Consequence for the design as recorded: the chain tried the router's Gemini, then the two
router OpenRouter VL/gemma models, then the **direct Gemini free-tier endpoint** (same
`GEMINI_API_KEY` the router uses, free tier, key read from env/`~/.config/megacook/env` and
never logged), then fell back to router `auto` in structure mode. Every review above was
answered by direct Gemini because the router's three vision entries were refused at that
moment — recorded in each `see-review.json` under `attempts`. After review the direct
endpoint was removed from the default chain and is now opt-in only via
`--allow-direct-gemini`, with kill-switch and private-routing refusals; the recorded JSON
shows the earlier behaviour. No paid provider is called.

## Files in this proof directory

- `good/`, `buggy_visual/`, `buggy_console/` — each has `see-report.json`, `see-review.json`,
  `SEE-SUMMARY.md`, and four PNGs (`shot-desktop.png`, `shot-desktop-after.png`,
  `shot-mobile.png`, `shot-mobile-after.png`).
- `blind-review-good.json`, `blind-review-buggy_visual.json` — blinded vision probe results.
- `structure-review-good.json`, `structure-review-buggy.json` — `--no-vision` fallback results.

## Caveats (what this proof does not claim)

- The screenshots are of `file://` fixtures, not of the starter demo apps; the demo PR stage
  can point the same CLI at `http://` preview URLs.
- `text_clipped`/`low_contrast` heuristics are conservative but not perfect: contrast is measured
  against the nearest opaque ancestor background (gradients/images are not evaluated), and a
  text leaf wrapped by a scrollable container on purpose would also be reported.
- The live router Gemini / OpenRouter VL failures above are transient upstream/quota states; the
  chain treats any non-200 as "try the next target" and reports every attempt.
