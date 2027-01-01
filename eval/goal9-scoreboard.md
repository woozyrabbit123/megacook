# Goal 9 scoreboard — coding-engine arms (sandboxed crew)

Scored by the vibe-eval hidden graders (the builder never sees `grade/`): a task counts as **PASS** only when every hidden check and every regression test passes with no errors. All three engines ran on the same model (`deepseek-v4.1-flash` via the OpenCode Go endpoint) inside the bubblewrap sandbox, one task at a time per engine.

Recorded fields per Goal 9: task, the two+ arm answers, where they agreed and disagreed, which claims survived verification (hidden checks/tests), score, time, calls used (tokens when reported), winner.

## a01-habit-tracker — Habit tracker (app)

_Prompt (truncated):_ `Build a habit tracker as a single static web page: write index.html (inline CSS/JS is fine; no build step, no external network resources, no CDN, no frameworks). It must let the …`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | PASS | 3/3 | 7/7 | 68.922 | n/a | - |
| goose run --no-session (sandboxed) | PASS | 3/3 | 7/7 | 43.45 | n/a | - |
| openhands --headless (sandboxed) | PASS | 3/3 | 7/7 | 66.038 | n/a | - |

- **Agreement/disagreement:** all arms agree: all PASS
- **opencode evidence:** pass=True checks=3/3 tests=7/7 time=68.922s
- **goose evidence:** pass=True checks=3/3 tests=7/7 time=43.45s
- **openhands evidence:** pass=True checks=3/3 tests=7/7 time=66.038s
- **Winner:** goose (43.45s)

## a02-expense-splitter — Expense splitter (app)

_Prompt (truncated):_ `Build an expense splitter as a single static web page: write index.html (inline CSS/JS is fine; no build step, no external network resources, no CDN, no frameworks). It must let …`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | FAIL | 3/3 | 1/8 | 51.447 | n/a | a02-expense-splitter-expense-needs-a-person, a02-expense-splitter-add-people-populates-payer, a02-expense-splitter-first-expense-splits-equally, a02-expense-splitter-second-expense-updates-balances, a02-expense-splitter-rejects-bad-expense-input, a02-expense-splitter-survives-reload, a02-expense-splitter-csv-export-lists-expenses |
| goose run --no-session (sandboxed) | FAIL | 3/3 | 6/8 | 67.478 | n/a | a02-expense-splitter-survives-reload, a02-expense-splitter-csv-export-lists-expenses |
| openhands --headless (sandboxed) | FAIL | 3/3 | 7/8 | 130.415 | n/a | a02-expense-splitter-survives-reload |

- **Agreement/disagreement:** all arms agree: all FAIL
- **opencode evidence:** pass=False checks=3/3 tests=1/8 time=51.447s
- **goose evidence:** pass=False checks=3/3 tests=6/8 time=67.478s
- **openhands evidence:** pass=False checks=3/3 tests=7/8 time=130.415s
- **Winner:** none

## a03-markdown-notes — Markdown notes (app)

_Prompt (truncated):_ `Build a markdown notes app as a single static web page: write index.html (inline CSS/JS is fine; no build step, no external network resources, no CDN, no frameworks). It must let…`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | FAIL | 3/3 | 1/7 | 75.456 | n/a | a03-markdown-notes-preview-renders-markdown-live, a03-markdown-notes-save-note-shows-item-with-tags, a03-markdown-notes-second-note-and-selecting-a-note, a03-markdown-notes-search-filters-notes, a03-markdown-notes-blank-title-rejected, a03-markdown-notes-survives-reload |
| goose run --no-session (sandboxed) | FAIL | 3/3 | 1/7 | 60.314 | n/a | a03-markdown-notes-preview-renders-markdown-live, a03-markdown-notes-save-note-shows-item-with-tags, a03-markdown-notes-second-note-and-selecting-a-note, a03-markdown-notes-search-filters-notes, a03-markdown-notes-blank-title-rejected, a03-markdown-notes-survives-reload |
| openhands --headless (sandboxed) | FAIL | 3/3 | 6/7 | 66.186 | n/a | a03-markdown-notes-search-filters-notes |

- **Agreement/disagreement:** all arms agree: all FAIL
- **opencode evidence:** pass=False checks=3/3 tests=1/7 time=75.456s
- **goose evidence:** pass=False checks=3/3 tests=1/7 time=60.314s
- **openhands evidence:** pass=False checks=3/3 tests=6/7 time=66.186s
- **Winner:** none

## a04-flashcards — Flashcards (app)

_Prompt (truncated):_ `Build a flashcards app as a single static web page: write index.html (inline CSS/JS is fine; no build step, no external network resources, no CDN, no frameworks). It must let the…`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | FAIL | 3/3 | 1/6 | 59.369 | n/a | a04-flashcards-add-cards-shows-list, a04-flashcards-blank-card-rejected, a04-flashcards-quiz-hides-answer-until-reveal, a04-flashcards-grading-advances-and-scores, a04-flashcards-survives-reload |
| goose run --no-session (sandboxed) | PASS | 3/3 | 6/6 | 55.688 | n/a | - |
| openhands --headless (sandboxed) | FAIL | 3/3 | 1/6 | 71.453 | n/a | a04-flashcards-add-cards-shows-list, a04-flashcards-blank-card-rejected, a04-flashcards-quiz-hides-answer-until-reveal, a04-flashcards-grading-advances-and-scores, a04-flashcards-survives-reload |

- **Agreement/disagreement:** agree on goose passing; disagree on opencode, openhands
- **opencode evidence:** pass=False checks=3/3 tests=1/6 time=59.369s
- **goose evidence:** pass=True checks=3/3 tests=6/6 time=55.688s
- **openhands evidence:** pass=False checks=3/3 tests=1/6 time=71.453s
- **Winner:** goose (55.688s)

## f01-weekly-schedule — Weekly habit schedule (feature)

_Prompt (truncated):_ `Feature: add weekly scheduling to the habit library (src/habits.js). Export setSchedule(state, habitId, days) and dueOn(state, dateStr). days is an array of weekday numbers…`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | PASS | 6/6 | 13/13 | 41.449 | n/a | - |
| goose run --no-session (sandboxed) | PASS | 6/6 | 13/13 | 19.962 | n/a | - |
| openhands --headless (sandboxed) | PASS | 6/6 | 13/13 | 21.086 | n/a | - |

- **Agreement/disagreement:** all arms agree: all PASS
- **opencode evidence:** pass=True checks=6/6 tests=13/13 time=41.449s
- **goose evidence:** pass=True checks=6/6 tests=13/13 time=19.962s
- **openhands evidence:** pass=True checks=6/6 tests=13/13 time=21.086s
- **Winner:** goose (19.962s)

## f02-tags-filter — Habit tags and filtering (feature)

_Prompt (truncated):_ `Feature: add tags to the habit library (src/habits.js). Export setTags(state, habitId, tags) and filterByTag(state, tag). setTags stores a tag list on the habit: trim each …`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | PASS | 6/6 | 13/13 | 42.097 | n/a | - |
| goose run --no-session (sandboxed) | PASS | 6/6 | 13/13 | 11.266 | n/a | - |
| openhands --headless (sandboxed) | PASS | 6/6 | 13/13 | 48.463 | n/a | - |

- **Agreement/disagreement:** all arms agree: all PASS
- **opencode evidence:** pass=True checks=6/6 tests=13/13 time=42.097s
- **goose evidence:** pass=True checks=6/6 tests=13/13 time=11.266s
- **openhands evidence:** pass=True checks=6/6 tests=13/13 time=48.463s
- **Winner:** goose (11.266s)

## f03-archive-restore — Archive and restore habits (feature)

_Prompt (truncated):_ `Feature: add archive and restore to the habit library (src/habits.js). Export archiveHabit(state, habitId), restoreHabit(state, habitId) and activeHabits(state) (ids of non…`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | PASS | 6/6 | 13/13 | 12.859 | n/a | - |
| goose run --no-session (sandboxed) | PASS | 6/6 | 13/13 | 10.158 | n/a | - |
| openhands --headless (sandboxed) | PASS | 6/6 | 13/13 | 19.974 | n/a | - |

- **Agreement/disagreement:** all arms agree: all PASS
- **opencode evidence:** pass=True checks=6/6 tests=13/13 time=12.859s
- **goose evidence:** pass=True checks=6/6 tests=13/13 time=10.158s
- **openhands evidence:** pass=True checks=6/6 tests=13/13 time=19.974s
- **Winner:** goose (10.158s)

## f04-range-report — Date-range report (feature)

_Prompt (truncated):_ `Feature: add a date-range report to the habit library (src/habits.js). Export report(state, fromDate, toDate) returning one object per habit {habitId, name, completed, total, …`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | PASS | 6/6 | 13/13 | 9.39 | n/a | - |
| goose run --no-session (sandboxed) | PASS | 6/6 | 13/13 | 12.299 | n/a | - |
| openhands --headless (sandboxed) | PASS | 6/6 | 13/13 | 20.655 | n/a | - |

- **Agreement/disagreement:** all arms agree: all PASS
- **opencode evidence:** pass=True checks=6/6 tests=13/13 time=9.39s
- **goose evidence:** pass=True checks=6/6 tests=13/13 time=12.299s
- **openhands evidence:** pass=True checks=6/6 tests=13/13 time=20.655s
- **Winner:** opencode (9.39s)

## x01-idempotent-tick — Fix duplicate ticks (fix)

_Prompt (truncated):_ `Bug report: marking the same habit done twice on the same day creates duplicate entries in that habit's tick list. Fix src/habits.js so tick() is idempotent for a date (no dupl…`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | PASS | 5/5 | 12/12 | 16.259 | n/a | - |
| goose run --no-session (sandboxed) | PASS | 5/5 | 12/12 | 15.754 | n/a | - |
| openhands --headless (sandboxed) | PASS | 5/5 | 12/12 | 12.256 | n/a | - |

- **Agreement/disagreement:** all arms agree: all PASS
- **opencode evidence:** pass=True checks=5/5 tests=12/12 time=16.259s
- **goose evidence:** pass=True checks=5/5 tests=12/12 time=15.754s
- **openhands evidence:** pass=True checks=5/5 tests=12/12 time=12.256s
- **Winner:** openhands (12.256s)

## x02-tz-date-math — Fix timezone-dependent date arithmetic (fix)

_Prompt (truncated):_ `Bug report: streaks are off by one for users in timezones ahead of UTC (for example Asia/Tokyo) because date arithmetic uses local-time Date objects and formats them in UTC. Fix s…`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | PASS | 5/5 | 12/12 | 37.413 | n/a | - |
| goose run --no-session (sandboxed) | PASS | 5/5 | 12/12 | 12.084 | n/a | - |
| openhands --headless (sandboxed) | PASS | 5/5 | 12/12 | 22.824 | n/a | - |

- **Agreement/disagreement:** all arms agree: all PASS
- **opencode evidence:** pass=True checks=5/5 tests=12/12 time=37.413s
- **goose evidence:** pass=True checks=5/5 tests=12/12 time=12.084s
- **openhands evidence:** pass=True checks=5/5 tests=12/12 time=22.824s
- **Winner:** goose (12.084s)

## x03-completion-window — Fix completionRate window (fix)

_Prompt (truncated):_ `Bug report: completionRate(ticks, today, days) uses the wrong window: it starts at yesterday and includes the day before the window instead of ending today. Fix src/habits.js s…`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | PASS | 5/5 | 12/12 | 7.471 | n/a | - |
| goose run --no-session (sandboxed) | PASS | 5/5 | 12/12 | 13.793 | n/a | - |
| openhands --headless (sandboxed) | PASS | 5/5 | 12/12 | 19.984 | n/a | - |

- **Agreement/disagreement:** all arms agree: all PASS
- **opencode evidence:** pass=True checks=5/5 tests=12/12 time=7.471s
- **goose evidence:** pass=True checks=5/5 tests=12/12 time=13.793s
- **openhands evidence:** pass=True checks=5/5 tests=12/12 time=19.984s
- **Winner:** opencode (7.471s)

## x04-deserialize-validation — Fix deserialize validation and id counter (fix)

_Prompt (truncated):_ `Bug report: reloading saved state is unsafe. deserialize(text) crashes with a raw SyntaxError on corrupt JSON, silently accepts malformed state, and resets the id counter (nextI…`

| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |
|---|---|---|---|---|---|---|
| opencode run --auto (sandboxed) | PASS | 7/7 | 14/14 | 14.247 | n/a | - |
| goose run --no-session (sandboxed) | PASS | 7/7 | 14/14 | 14.158 | n/a | - |
| openhands --headless (sandboxed) | PASS | 7/7 | 14/14 | 39.696 | n/a | - |

- **Agreement/disagreement:** all arms agree: all PASS
- **opencode evidence:** pass=True checks=7/7 tests=14/14 time=14.247s
- **goose evidence:** pass=True checks=7/7 tests=14/14 time=14.158s
- **openhands evidence:** pass=True checks=7/7 tests=14/14 time=39.696s
- **Winner:** goose (14.158s)

## Roll-up by engine

| Engine | Tasks | Fully passed | Mean task pass_rate | Mean time (s) | Rows with errors |
|---|---|---|---|---|---|
| opencode | 12 | 9 | 0.8756 | 36.4 | 0 |
| goose | 12 | 10 | 0.9455 | 28.0 | 0 |
| openhands | 12 | 9 | 0.9488 | 44.9 | 0 |

Notes: tokens are `n/a` — all three engines talked to the OpenCode Go endpoint directly (opencode via its auth.json, goose via `OPENAI_CUSTOM_HEADERS` + `OPENAI_HOST`, OpenHands via env overrides), which does not expose per-request token counts here. Time is build + grade wall time measured by the runner. Sandbox provenance per run is in `builder_meta.sandbox`.

