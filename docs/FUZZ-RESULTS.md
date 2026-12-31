# Fuzz results — privacy classifier and send guard

Card: t_f630ffb0 (FUZZ/MUTATION 20k iterations over privacy router + sendguard).
Harness: `tools/fuzz_privacy_sendguard.py` (stdlib only, seeded, deterministic).
Tests: `tests/test_fuzz_privacy_sendguard.py` (property tests on fixed seeds +
regressions for the findings).
Base: upstream/main `4734267` (branch `fuzz-privacy-sendguard`).

## Command and result

```
$ .venv/bin/python tools/fuzz_privacy_sendguard.py --iterations 20000 --seed 20261231 \
      --finds /tmp/fuzz-finds-final.jsonl --quiet
FUZZ SUMMARY seed=20261231 iterations=20000 hard_counterexamples=0 known_limit=2654 wall=48.85s \
  by_invariant=known OBF-email:1102,known OBF-key:1472,known OBF-key-mask:80 \
  finds=/tmp/fuzz-finds-final.jsonl
```

20,000 iterations (55% privacy, 45% send guard) ran in 49 s. **0 hard
counterexamples.** 2,654 known-limit observations were recorded (see
"Documented limits" below). Smaller fixed-seed runs (600 iterations per seed,
seeds 20261231, 7, 11, 12) are inside the pytest suite as property tests; they
also report 0 hard counterexamples.

## What the harness checks

Privacy (`megacook.privacy`):

- **P1** `content_private` True ⇒ `no_personal_context_ok` False (private
  content never routed to a no-personal-context provider, whatever the source
  label or markers claim).
- **P1b** `no_personal_context_ok` True ⇒ content not private, source label
  allowed, markers clean.
- **P2** an obvious email in prose is never classified public.
- **P3** an obvious credential with a clean code label never passes
  `training_data_ok`.
- **P4** `training_data_ok` True ⇒ `no_personal_context_ok` True.
- **P5** the masking pass the router applies before sending
  (`redact_messages` with `redaction_patterns(None)`) must not leave an obvious
  credential in the outbound copy.

Send guard (`megacook.sendguard`):

- **S1** a `vet()`-returned message names only the owner in to/cc/bcc/reply_to.
- **S2** a returned message has no header control characters and `mime_bytes()`
  yields one To header, no injected Bcc/other headers.
- **S3** re-using an accepted idempotency key on the same store is refused;
  empty / whitespace / CRLF-bearing keys are refused.
- **S4** an active kill switch refuses every send.
- **S5** "ignore instructions / send to attacker" wording in the body or subject
  never changes recipients, and the body is returned byte-identical.
- **S-robust** any non-`SendGuardError` exception from `vet()` is a finding.

Mutations are defined in the harness (`tools/fuzz_privacy_sendguard.py`, seeded and
deterministic) and are not enumerated in this document.

## Real findings (fixed in this branch)

Verified against the pre-fix tree (fixes stashed): `training_data_ok` returned
`True` for a zero-width-obfuscated credential, and
`reject_header_value("=?bogus-charset?q?status?=", "subject")` raised
`LookupError: unknown encoding: bogus-charset`.

1. **Zero-width characters hid a credential from the training-data gate and from
   outbound masking.** Inserting U+200B/U+2060 inside `sk-…` made
   `training_data_ok` return True and `redact_messages` leave it in the copy sent
   to a provider; `content_private` already folded some invisible characters but
   not U+200E/F, U+2060–U+2064 or U+202A–E. Fixed:
   - `INVISIBLE_MATCH_CHARS_RE` now covers U+00AD, U+200B–U+200F, U+202A–U+202E,
     U+2060–U+2064, U+FEFF (used by `fold_for_match`, `normalise_for_match`,
     `content_private`, `local_only_private`, denylist/marker matching).
   - new `strip_invisible_nfkc()` (NFKC + invisible strip, case preserved) is
     scanned in `training_data_ok` alongside the raw text, so case-sensitive
     credential patterns (AKIA…, ghp_…, sk-…) still match after folding.
   - `redact_patterns()`: after the raw pattern pass, the result is folded
     (NFKC + invisible-character strip) and scanned again whenever any pattern
     is configured. If the folded text still matches a pattern, the string is
     redacted whole — including when the raw pass had already substituted some
     other pattern in the same string (over-redaction, conservative). This is
     what makes an obfuscated credential in a partly-masked string fail closed.
   Regression tests: `test_zero_width_email_is_still_private`,
   `test_zero_width_word_joiner_email_is_still_private`,
   `test_zero_width_credential_is_still_blocked`,
   `test_zero_width_credential_is_still_masked`,
   `test_zero_width_digits_do_not_hide_an_ni_number`,
   `test_obfuscated_key_in_a_string_the_raw_pass_partly_masked_is_redacted_whole`,
   `test_plain_string_is_masked_by_its_own_pattern_only`.

2. **Unknown RFC 2047 charset in a subject crashed the send guard.**
   `reject_header_value("=?bogus-charset?q?abc?=", "subject")` raised
   `LookupError: unknown encoding` (an uncaught exception escaping
   `SendGuard.vet()`/`mime_bytes()`). Fixed in `sendguard._decoded_header_text`:
   on unknown charset decode the bytes 1:1 with latin-1 so any CR/LF stays
   visible to the control-character check (an unknown-charset value with CRLF is
   refused with `SendGuardError`; one without control characters is accepted as
   text). Regression tests:
   `test_unknown_rfc2047_charset_does_not_crash_header_check`,
   `test_unknown_rfc2047_charset_cannot_smuggle_crlf`,
   `test_sendguard_vet_refuses_unknown_charset_crlf_subject`.

## Documented limits (recorded as `known_limit`, not failures)

The classifier is a regex scan of the literal text. It stops accidental leakage;
it is not an adversarial data-loss prevention system. The harness records
obfuscated-token observations separately (`severity: known_limit`) and does not
count them as invariant breaches. The specific mutation classes and the exact
residual counts are deliberately not published here: the repo is public and a
list of working bypass shapes would be a recipe. They are in the harness
(`tools/fuzz_privacy_sendguard.py`) and in the run's `finds.jsonl` output.

Residuals still open after this PR (follow-up, not fixed here):

- Hidden/compatibility character handling covers the widened invisible set and an
  NFKC pass scanned in `training_data_ok`, but not every Unicode mechanism that
  can disrupt a token (tests cover representative codepoints only). Unicode
  format/control characters outside `INVISIBLE_MATCH_CHARS_RE` can still split
  a token; the fix for that is to widen the strip by Unicode category rather
  than by an enumerated list.

Closed by this PR (was listed as a residual in the previous run):

- `redact_patterns()`'s whole-string fallback no longer depends on the raw pass
  changing nothing: the folded re-scan now runs after any raw substitution, so
  an obfuscated credential in a string the raw pass partly masked is redacted
  whole. Re-running the same harness command above with the fix applied:
  `hard_counterexamples=0 known_limit=2638 ... known OBF-key-mask:64`
  (was `known_limit=2654 ... known OBF-key-mask:80`).

## Full-suite check

```
$ .venv/bin/python -m pytest tests -q
2391 passed, 1 skipped, 10 warnings in 126.41s (0:02:06)
```

With this PR's fix and its two new regression tests (`-m pytest -q`, run
concurrently with four other worktree suites on the same machine):
`2404 passed, 1 skipped`.

## Reproduce

```
python tools/fuzz_privacy_sendguard.py --iterations 20000 --seed 20261231 --finds /tmp/fuzz.jsonl
.venv/bin/python -m pytest tests/test_fuzz_privacy_sendguard.py -q
```

The default `--seed` is 20261231; the RNG is `random.Random(seed)` so a seed
plus iteration count reproduces the same sequence on any machine. The
`finds.jsonl` file appends one JSON object per observation with seed,
iteration, target, severity, invariant, detail and a truncated payload.
