# Big Z computer-use recipe library (NCv1 GOAL 10)

Shared, self-healing GUI recipe library for Big Z (this rig) and Sentinel (laptop).

## Layout

- `rec.py` — runner: `run <name> [k=v ...]`, `list`, `show <name>`. Every recipe calls
  `chk(cond, msg)` at each step; a failed check logs `NEEDS_MODEL`, exits 2, and the model
  takes over, finishes the job, repairs the recipe and bumps `VERSION`.
- `recipes/<name>.py` — one recipe per file: `VERSION`, `DESCRIPTION`, `INPUTS`, `run(**inputs)`.
- `lib/xdo.py` — XTEST keyboard/mouse + Gtk clipboard + wmctrl helpers (X11).
- `index.json` — machine index: name, what, inputs, version, last success, success rate,
  time saved (estimate). `runs.jsonl` — every run with seconds and outcome.

## Library index (see `python3 rec.py list`)

| recipe | what | inputs |
|---|---|---|
| open_url_read | launch/find BigZ Firefox (Super search), open URL, select-all copy page text | url, out |
| tab_read | new tab in existing BigZ Firefox, copy page text, close tab (checked) | url, out |
| app_launch | launch any app via Super-key desktop search, verify window appears | query, expect |
| screen_record | ffmpeg x11grab record + big MM:SS timer + live caption file (reload=1), ffprobe check | out, secs, caption, fps |
| typed_roundtrip | type sentinel via XTest into Firefox address bar, copy back, compare | sentinel |
| win_grid (WIP) | tile desktop windows into a grid | desktop, cols |

## Rules baked in

- Read the DOM before pixels (browser_exec first); GUI recipes are for native apps/chrome.
- Prove sends with a marker token; never trust an empty composer; trusted input (XTest/clipboard),
  never JS-set text.
- Verify WHERE before acting (window id/title) and WHAT landed (clipboard/title/geometry).
- No secrets, passwords or personal data in a recipe. Logins use existing sessions only.
- Consumer chatbot sites still run at human pace even when scripted.
- Before any GUI task, check this library first: `python3 rec.py list` / `show <name>`.

## Self-heal log

- open_url_read: v1 chk required the page title to CHANGE (failed on reloading the same URL);
  model took over -> check relaxed to "not blank / not New Tab" -> v2 -> passes (3/4, the one
  failure was v1). Time saved estimate 60s per call vs manual navigating.
- win_grid: v1 combined `wmctrl -e ... -t` misplaced windows; v2 un-maximize; v3 separate wmctrl
  calls; still failing geometry check on calculator (fixed-size window ignores tiling). Parked WIP.
