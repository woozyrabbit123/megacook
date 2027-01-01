# Exampleconsultation run — 2026-12-30 21:21Z

One real end-to-end run of `jarvis-consult` against two logged-in browser chatbots
over localhost CDP (headless Chromium on a copy of the operator's profile).
No API keys, no paid endpoints, no captcha solving.

- Run id: `1230-212124-077a`
- Question: *"Sanity check: in Python, is the assert statement stripped when running
  python -O? Reply with the MECHANISM/FALSIFIER/TEST/PREDICTION/CONFIDENCE shape."*
- Seats: `propose:perplexity`, `alternatives:grok`
- Result: **both seats answered**; screenshots captured at read time.

## What the chatbots said

Perplexity (propose seat) — answered, 762 chars:

> MECHANISM: Running python -O sets `__debug__` to False, and the compiler omits assert
> statements entirely, so they do not execute or raise …
> FALSIFIER: If `python -O -c "assert False"` exits nonzero with an AssertionError, the
> mechanism is wrong.
> TEST: Run `python -O -c "assert False; print('ok')"` and check the exit code. Pass
> threshold: exit code 0 and stdout contains ok.
> PREDICTION: The command exits 0 and prints ok …
> CONFIDENCE: high - this is long-documented CPython behavior tied to the -O flag.

Grok (alternatives seat) — answered, 487 chars at capture time, ending mid-sentence:

> MECHANISM: UNVERIFIED: python -O/-OO sets optimize, so the compiler drops assert and
> `__debug__` blocks. Alternatives: (1) plain `if not cond: raise AssertionError(...)`
> — differs by surviving -O; cost: verbosity; test: run both under -O and count raised
> exceptions (threshold: assert=0, if=1). (2) runtime
> `if not cond and not sys.flags.optimize: raise` — differs by explicit flag check;
> cost: call overhead; test: time 1e6 iterations (threshold: <2× plain if).
> (3) framework assertions

**Known limitation shown here:** Grok's answer was read while it was still writing
(its UI pauses long between chunks; the capture returned after ~6–12 s of unchanged
text). Re-reading the same tab a minute later showed the answer had continued to a
full 1,078-char reply with FALSIFIER / TEST / PREDICTION sections. Treat a Grok
answer that ends mid-sentence as a partial read, not a final answer.

Perplexity's answer file includes three follow-up suggestion chips that the UI
appends after the answer; later revisions of `clean_answer()` strip those.

## Local verification of the advice

Both chatbots' claim was checked locally:

```
$ python3 t.py            # assert False; print("ok")
AssertionError            # rc=1
$ python3 -O t.py
ok                        # rc=0
```

Ledger row (recorded with `jarvis-consult log record 1230-212124-077a --result
verified-proposal --verified`): the advice was verified correct, but it did not change
an outcome, so it counts as **0 hits** in the hit-rate ledger (`hit_for` empty).

## Files

- `question.md`, `prompt-*.md`, `answer-*.md` — what was sent and captured per seat
- `run.json` — full machine record of the run (markers, prompts, statuses, responses)
- `screen-perplexity.png`, `screen-grok.png` — screenshots taken at read time
