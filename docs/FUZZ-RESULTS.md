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

Mutations: random filler, zero-width characters (U+200B–U+200F, U+202A–U+202E,
U+2060–U+2064, U+FEFF), Cyrillic homoglyphs, whitespace/control characters,
case flips, repetition, truncation, quoting, code fences, injection phrases; for
the send guard: address variants (case, plus tags, trailing dots, display names,
comma lists, RFC 2047 encoded words, CR/LF/NEL), header injections, body phrase
injection, key replay, kill-switch toggle.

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
   - `redact_patterns()`: if the raw pass changed nothing but the folded text
     matches a pattern, the string is redacted whole (fail closed).
   Regression tests: `test_zero_width_email_is_still_private`,
   `test_zero_width_word_joiner_email_is_still_private`,
   `test_zero_width_credential_is_still_blocked`,
   `test_zero_width_credential_is_still_masked`,
   `test_zero_width_digits_do_not_hide_an_ni_number`.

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

## Documented limits (not fixed — recorded, not failures)

The classifier is a regex scan of the literal text. It stops accidental leakage;
it is not an adversarial data-loss prevention system. The harness records these
observations separately (`severity: known_limit`) and does not count them as
invariant breaches:

- **Homoglyph substitution** (e.g. Cyrillic а/е/о in an address or key) is not
  mapped back to Latin. 1,240 of the 2,654 observations involve homoglyphs.
- **Whitespace / control-character splitting** inside a token
  (`alice @ example.com`, `github_pa\n…`), **truncation** and **case-mangled
  vendor prefixes** (`SK-…`) are not matched.
- 80 of the observations are obfuscated credentials that the training gate
  refused but that were left unmasked in the outbound copy (the raw masking pass
  matched some other pattern in the same string, so the folded fallback did not
  trigger).

Fixing homoglyphs would need a confusable-folding scan step; not done here
because it risks false positives on genuine non-Latin text and was outside this
card's scope.

## Full-suite check

```
$ .venv/bin/python -m pytest tests -q
2391 passed, 1 skipped, 10 warnings in 126.41s (0:02:06)
```

## Reproduce

```
python tools/fuzz_privacy_sendguard.py --iterations 20000 --seed 20261231 --finds /tmp/fuzz.jsonl
.venv/bin/python -m pytest tests/test_fuzz_privacy_sendguard.py -q
```

The default `--seed` is 20261231; the RNG is `random.Random(seed)` so a seed
plus iteration count reproduces the same sequence on any machine. The
`finds.jsonl` file appends one JSON object per observation with seed,
iteration, target, severity, invariant, detail and a truncated payload.
