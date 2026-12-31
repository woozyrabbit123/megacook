# Contributing

Outside pull requests are welcome. Thanks for taking the time.

## How changes are reviewed

- **Every pull request is reviewed by the maintainer's automated reviewers, including
  Breaker.** They run the test suite, the project's own behavioural checks and an
  independent code review.
- **Only the repository owner (@woozyrabbit123) merges.** A green CI run or an approving
  bot is a review, not a merge. Do not merge, do not force-push and do not push to `main`.
- Address review comments in follow-up commits on your branch; do not rewrite history once
  a reviewer has commented.
- `main` is protected: pull request required, review required, no force-push, no deletion.

## Hard rules

Two things will get a pull request closed regardless of quality:

1. **No paid models.** megacook is free-only. Do not add a provider or model that is not on
   a free tier, do not add billing or payment code, and do not add an option that lets a
   paid model be routed.
2. **Do not weaken the allowlist.** Every model must stay explicitly listed with
   `free = true`, and OpenRouter model IDs must keep ending in `:free`. A provider
   outside the built-in free allowlist (e.g. Nous) must stay refused. Do not relax
   that validation, add a wildcard or "any model" escape hatch, or disable the check for
   a provider.

Also:

- Never commit keys, tokens, account IDs, email addresses, hostnames or personal data.
  Keys live in `~/.config/megacook/env` (chmod 600); tests use a fake upstream.
- Keep the runtime dependency list empty: Python 3.11+ standard library only. Test-only
  tools belong in `requirements-dev.txt`.
- Keep `install.sh` offline: it must not download packages.
- Do not change the state or quota file formats in a way that silently resets existing
  users' daily counters. If a format change is unavoidable, migrate it and say so.
- Do not edit `.github/CODEOWNERS` or branch-protection settings in a pull request.

## Before you open a pull request

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

- Add or update tests for the behaviour you change. A bug fix should come with a test that
  fails before it and passes after it.
- If you touched configuration or validation, run `MEGACOOK_DEV_CONFIG=1 python3 -m
  megacook --config ~/.config/megacook/dev/config.toml check-config` (make that read-only
  copy as in the README quickstart; the checkout's `megacook/config.toml` is writable and
  is refused).
- Keep the change focused. One concern per pull request; unrelated cleanup belongs in its
  own pull request.
- Match the existing style: standard library, small functions, explicit validation errors,
  no new frameworks.
- Write the pull request description as: what changed, why, and how you verified it. Say
  plainly if something is untested.

## Licensing

By contributing you agree that your contribution is licensed under the MIT License in
[LICENSE](LICENSE), and that you have the right to submit it.
