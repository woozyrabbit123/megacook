# Security policy

## What megacook enforces

These controls are implemented in this repository. Anything not listed here is **not**
enforced by the router.

- **Loopback only.** The HTTP server binds `127.0.0.1` and rejects unexpected Host and
  Origin headers.
- **Free-only models.** Every model must be listed with `free = true`. OpenRouter
  model IDs must end in `:free`. Request fields that could select another provider or model are
  refused.
- **Untrusted content wrapping.** Tool-role message content is wrapped as delimited data
  before it is forwarded. Delimiter sequences in that content are stripped so the wrapper
  cannot be closed from inside. Call `megacook.untrusted.wrap_untrusted` for any other
  fetched, tool or web content that is injected into a prompt.
- **Send-type tool enforcement.** On every upstream response, including streams, the
  router parses model `tool_calls`. Streamed tool-call deltas are buffered until the call
  is complete and are not released before that check. A call whose name matches
  `security.send_tool_patterns` is checked with the sendguard address normaliser against
  the single owner address from `MEGACOOK_OWNER_EMAIL` or `sendguard.owner_email`.
  Recipient fields are read from `security.send_recipient_paths`. If any recipient is not
  the owner, arguments cannot be parsed, or no recognisable recipient field is present,
  the router fails closed: it replaces that tool call with an assistant refusal and writes
  one deduplicated log alert. The kill switch blocks these send-type tool calls as part of
  refusing external model calls. `security.send_tool_strict` (default off) also refuses a
  request whose tool definitions include a send tool.
- **No-personal-context gate.** Cohere, Z.ai and OpenCode Go have `no_personal_context = true`. Those providers receive a request only when the caller labels the content source as `code`, `technical` or `public_doc`, sets no email/messages/memory/person/contact marker, the request passes the denylist, and it is not private-tagged. Missing or unknown labels fail closed. There is no fallback onto these providers. The gate relies on honest caller labels.
- **Private request routing.** The router masks the outbound payload first (denylist
  terms, `security.private_patterns` and credential shapes — API keys, bearer
  tokens, password assignments — are replaced with `[REDACTED]` in `messages`, client
  tool schemas and the top-level `stop`, `response_format` and `tool_choice` fields)
  and then classifies **what will actually be sent**. A request tagged private
  (`X-Megacook-Trust: private`, `X-Megacook-Private`, metadata), carrying a
  `private_markers` hit, still matching a private pattern after masking, or whose
  denylist could not be read, is sent only to `security.private_providers`. If that
  list is empty or none of those providers can serve the request, the router refuses.
  It does not fall back to a provider outside the list. Health and benefits documents
  (medical/clinical context, fit note, benefit letter, universal credit, PIP, housing
  benefit, NHS letter) and `private_markers` hits are judged on the **raw** request
  before masking: they stay local-only even when masking would have removed the
  terms, and a marker inside a masked email or denylist term still counts. A raw hit
  on the other patterns (email, phone, postcode, NI number, credentials) that the
  masking removed does not make the request private: the provider only ever receives
  the masked text, so a single email in old history no longer refuses every later
  request that carries it. If the masker itself raises, the request is refused
  (`500 masker_failed`) and nothing is forwarded.
- **Private-pattern denylist.** The default `security.private_patterns` list matches UK
  National Insurance number shapes, UK postcodes, phone numbers (UK national `0…` /
  `+44`, US `555-123-4567` / `(555) 123-4567` / `+1 555 123 4567`, Australian
  `(02) 1234 5678` / `+61 412 345 678`, and other E.164 `+49 …` forms), email
  addresses, credential shapes (provider keys, GitHub tokens, Bearer tokens, JWTs,
  `api_key = …` / `password: …` assignments) and generic health and benefits terms. It contains no
  personal data. A hit is replaced with `[REDACTED]` in the outbound payload before
  classification (see above): when no allowlisted provider is needed the masked
  request can use any free model. Integrations must tag memory-derived context as
  private. Known accepted overlap: an 11-digit identifier beginning with `01` (for
  example an order id `01234567890`) has the same shape as a UK national `01xxx`
  number (for example `01234 567890`), so it matches and is redacted. The shapes
  cannot be distinguished without rejecting real UK numbers; callers that need such
  IDs to remain public must not rely on the pattern.
- **Redaction scope.** Denylist terms and private patterns are replaced with
  `[REDACTED]` in `messages` (content, tool calls, tool results, other string fields)
  and in client tool schemas, in the payload that is forwarded upstream and in the
  response-cache key. Tool `name`/`type`/`format`/`pattern` fields are never rewritten
  because they are dispatch keys; a private pattern that survives in a tool name keeps
  the request private. Masking is lossy: the model on the free lane sees `[REDACTED]`
  where the match was, including for ordinary words that the default patterns match
  (for example `diagnosis` with personal context, or `universal credit`). Raw request
  text is not written to logs or state; the prefix guard stores only fingerprints
  (hashes and tool names). Do not put real personal data in the repository.
- **Kill switch.** Default path `/etc/megacook/kill-switch`. If that file exists, the
  configured `security.kill_switch_path` file exists, or `MEGACOOK_KILL_SWITCH` is set
  to anything other than an explicit OFF spelling (`0`, `false`, `no`, `off`, or
  empty/unset, ignoring case and surrounding whitespace), the router refuses every
  external model call. The env flag fails closed: `on`, `enabled`, `2`, `stop`, and
  any unknown or mistyped value all count as ON, and an OFF spelling never shadows
  a kill-switch file. `/etc/megacook/kill-switch` is always
  honoured, so an administrator can stop a router whose kill switch lives at the
  user-layout path (`~/.config/megacook/kill-switch`).
  `megacook.sendguard` uses the same `privacy.kill_switch_on` check, including the
  environment flag and both paths (configured and `/etc/megacook/kill-switch`).
- **Config permissions.** Default config path `/etc/megacook/config.toml`. The loader
  refuses to start unless the config file, its directory, and the kill-switch directory
  are owned by root and have no write bits set. A missing kill-switch directory also
  refuses to start. `MEGACOOK_DEV_CONFIG=1` is the explicit development override for
  those ownership and missing-directory checks. Adapter `command` values run via
  `/bin/sh -c`.

## What megacook does not enforce

- **The router does not send mail.** It only inspects send-type tool calls that a model
  proposes through this chat-completions endpoint. Fixed-target deliveries such as cron
  jobs and notification daemons, and browser form submits, are outside this check. A
  client that ignores the rewritten response can still attempt a send; the sending
  process must also call `megacook.sendguard`.
- **`megacook.sendguard` is a library.** A sending process must call `vet()` (or
  `SendGuard.vet`) inside its single send function and then send the returned
  `VettedMessage` directly. Enforcement exists only where that integration is done.
  The guard normalises addresses (case, whitespace, display names, IDNA, and the
  explicit plus-addressing policy), checks To/CC/BCC/Reply-To against a one-address
  owner allowlist, and persists a caller-supplied idempotency key. The key must be
  derived from the task id. Do not generate a fresh UUID for each attempt. sendguard is
  **at-most-once**: a reserved key is not released after a crash. The caller must send
  the `VettedMessage` verbatim and must not add headers. If MIME is built, CR/LF in the
  subject or any header value is rejected. Non-email sends use
  `sendguard.reserve_external_send` with the same persisted store: the alert hook,
  the heartbeat `on_peer_down`/`takeover_command` hooks, and consult browser submits
  reserve a task-derived key before sending, so a retry cannot go out twice (the key
  is also passed to hooks as `MEGACOOK_IDEMPOTENCY_KEY`). Remote-queue enqueue
  deduplicates on a caller-supplied stable job id / `--idempotency-key`. Provider
  inference POSTs are not delivery sends and are deliberately not at-most-once:
  retry/failover there is quota-managed by the router.
- **Cache identity is asserted, not authenticated.** Cache and coalescing keys include
  the caller-supplied agent identity and trust level. That is not per-agent isolation.
- **Task labels are trusted.** Decision-class blocks rely on honest `X-Megacook-Task` or
  metadata labels. A client that mislabels a request can avoid a class restriction.
- **One node per provider key.** Only one node should hold any given provider key.
  Quota is local to that node's SQLite ledger.
- **Config ownership.** The loader checks owner uid and mode bits. A config that is not
  root-owned, or that has any write bit set, is refused. Root-owned `/etc/megacook` is
  the intended layout.
- **Provider data handling.** Free providers receive prompt text that is not classified
  private. Read each provider's terms before sending anything sensitive.

## Operator rule: personal data

Operator personal data (health, benefits, identity details) must never be placed in this
repository or sent in prompts to outside model providers. Keep such data off disk in
this project, out of issues and pull requests, and out of requests to free tiers.

## Worker node registry (additive scaling)

`/v1/nodes/*` is a **registration and heartbeat registry only**. It does **not**
execute commands on nodes and does **not** dispatch jobs to remote nodes.

- Registration requires `nodes.join_token` from config (or the same value via
  `Authorization: Bearer <token>`). If `join_token` is empty, registration is
  disabled (`403 nodes_disabled`).
- The join response returns a per-node `node_token`; heartbeat and leave require
  both the join token and that node token. Only a SHA-256 digest of the node
  token is stored (compared in constant time); the raw token is shown once, in
  the join response, and is never logged.
- A node is considered stale when its last heartbeat is older than
  `nodes.stale_after_seconds` (default 90s). Stale nodes remain listed but are
  reported as stale; they do not brick status/routing.
- Node capabilities (CPU/RAM/GPU) are self-reported by the joining machine for
  visibility/planning only; treat them as untrusted metadata.
- The router still binds loopback only; exposing it beyond localhost is an operator
  choice and outside this trust model.

## Reporting a vulnerability

Report security problems privately. Do **not** open a public issue, pull request, discussion
or gist for a vulnerability, and never post API keys, tokens, account IDs or other secrets
in any public place.

Preferred route: GitHub's private vulnerability reporting on this repository when it is
enabled — **Security → Report a vulnerability** (GitHub Security Advisories). If that
option is not shown on the repository's Security tab, open a minimal issue containing no
vulnerability details and ask the maintainer to enable private reporting or arrange
another private channel first. Include:

- the affected version, tag or commit;
- the impact you believe it has;
- the smallest reproduction you can give (a failing test is ideal);
- anything you think would fix it.

You should get an acknowledgement, normally within a few days. This is a personal
open-source project maintained best-effort; there is no bug bounty and no guaranteed
response time.

## What is in scope

The code in this repository: the router, quota store, autoscaler, CLI and install scripts.
Of particular interest:

- ways to make megacook call a paid model or bypass the `free = true` / `:free` checks;
- ways to reach the router from outside the loopback interface, or CSRF/DNS-rebinding
  tricks against it;
- leaking provider keys through logs, error messages, `/stats` or the autoscaler;
- command or argument injection through configuration or an adapter;
- quota-ledger bypasses that let a free limit be exceeded.

## What is out of scope

- Vendor services, their rate limits, billing or data handling (report those to the vendor);
- the security of an account or key that was put in a config file and shared by the user;
- denial of service against your own loopback router;
- reports produced only by a scanner with no demonstrated impact.

## If you have exposed a key

Revoke it with the provider first. megacook reads keys from
`~/.config/megacook/env` (mode 600) or the systemd environment; it never needs a key in
`config.toml`, a command line, a bug report, a screenshot or a chat message.
