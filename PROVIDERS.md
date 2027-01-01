# Provider endpoints and limits

Documentation checked on 29 December 2026 (Europe/London). No completion request was sent to any real provider. Each base URL receives `POST {base_url}/chat/completions`.

Limits that live in `megacook/config.toml` can be corrected without code changes. The NVIDIA NIM, Cohere, Z.ai and OpenCode Go Plus adapters ship **disabled** until an owner independently confirms free-tier limits and terms. SambaNova ships no adapter (see below).

| Provider | Base URL | Endpoint source | Limits and reset |
|---|---|---|---|
| OpenRouter | https://openrouter.ai/api/v1 | https://openrouter.ai/docs/quickstart | Verified: 20 RPM, 50 requests/day for free models without purchased credits; daily reset 00:00 UTC. Configured as one shared account bucket. https://openrouter.ai/docs/api-reference/limits and https://openrouter.ai/docs/client-sdks/python/components/freemodeldailyrequests |
| Groq | https://api.groq.com/openai/v1 | https://console.groq.com/docs/openai.md | Verified for `openai/gpt-oss-20b` and `openai/gpt-oss-120b`: 10 RPM, 100 RPD, 8K TPM, 200K TPD per model. https://console.groq.com/docs/rate-limits.md . UTC midnight reset is assumed. |
| NVIDIA NIM (disabled) | https://integrate.api.nvidia.com/v1 | https://build.nvidia.com/llms.txt and https://build.nvidia.com/api/runtime/content/help-center-faq.yaml | Free trial tier: all build.nvidia.com models are free to prototype with, rate-limited only (no per-token billing). Documented up to **40 RPM** and **10,000 requests/day** for most models (https://build.nvidia.com/api/runtime/content/copy.yaml); limits vary per model and other traffic can throttle, so the configured 40 RPM / 10,000 RPD is the documented ceiling, not a guarantee. OpenAI-compatible at `integrate.api.nvidia.com/v1`. Probed live 2026-12-30: `openai/gpt-oss-120b` and `openai/gpt-oss-20b` return **HTTP 410 (end of life)**; the exact id allowlist in code is the three ids that answered 200 with real content: `nvidia/nemotron-3-ultra-550b-a55b` (0.7 s), `nvidia/nemotron-3.5-lightning-30b-a3b` (1.4 s), `qwen/qwen4-35b-a3b` (2.6 s). All three are reasoning models and returned null `content` at 32 tokens, so every model sets `min_output_tokens = 512`. `minimaxai/minimax-m3.1-flash` timed out at 60 s and is NOT allowlisted. Ships disabled; set `enabled = true` with `NVIDIA_API_KEY` set. |
| Cloudflare Workers AI | https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1 | https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/ | Verified: 10,000 Neurons/day, reset 00:00 UTC. https://developers.cloudflare.com/workers-ai/platform/pricing/ . Local defaults of 10 RPM and 50 requests/day are assumptions. Additional estimated budget: 8,000 Neurons/day. |
| Gemini | https://generativelanguage.googleapis.com/v1beta/openai | https://ai.google.dev/gemini-api/docs/openai | Verified: RPD resets at midnight Pacific time. https://ai.google.dev/gemini-api/docs/rate-limits . Gemini 3.5 Flash-Lite is listed as free at https://ai.google.dev/gemini-api/docs/pricing . Local defaults of 5 RPM and 20/day are assumptions; check AI Studio. |
| Cohere (trial, disabled) | https://api.cohere.ai/compatibility/v1 | https://docs.cohere.com/docs/compatibility-api | Verified trial chat: 20 RPM per model and 1,000 calls/month (https://docs.cohere.com/docs/rate-limits). megacook enforces a stricter hard cap of **500 calls per UTC calendar month** and **10 RPM** in the shared persisted quota store. TPM is unpublished (assumed unused). Daily 500 is assumed so one day cannot exceed the monthly cap. Reset is the UTC calendar month. Ordered default models on the OpenAI-compatible endpoint: `command-a-03-2025` then `command-r7b-12-2024`. `north-mini-code-1.0` is optional, **for evaluation**, and not a default; compatibility-endpoint support for that id is **unverified**. If the compatibility endpoint rejects a model, the native Chat V2 endpoint (`https://api.cohere.ai/v2/chat`) is the documented alternative; this adapter uses the compatibility endpoint only. On a 400/404 model-not-found error megacook marks that id unavailable and tries the next configured Cohere model; each attempt counts against the same 500/month and 10 RPM caps. |
| Z.ai (disabled) | https://api.z.ai/api/paas/v4 | https://docs.z.ai/guides/develop/openai/python | Pricing lists GLM-4.7-Flash and GLM-4.6V-Flash as Free (https://docs.z.ai/guides/overview/pricing). API ids used here: `glm-4.7-flash`, `glm-4.6v-flash` (lowercase, matching Z.ai model-code style). Numeric RPM/RPD are unpublished (FAQ points at a signed-in console). Assumed: 5 RPM, 200/day, max concurrency 1, reset 00:00 UTC. |
| OpenCode Go Plus (disabled) | https://opencode.ai/zen/go/v1 | https://opencode.ai/docs/console/go/ | Flat subscription plan (not per-token billing); the Go endpoint only serves Go models. Exact id allowlist in code: `muse-ember-1.1`, `hy4-flash`, `deepseek-v4.1-flash` (no training) and `beam-contributor`, `iceman-contributor-free` (train on request data; limited-time). Usage is a rolling 5-hour / weekly / monthly percentage shown by `hermes usage`; configured caps are local assumptions (12 RPM, 300/day, max_concurrency 3) to keep the allowance from running dry. |
| SambaNova Cloud | — | https://docs.sambanova.ai/docs/en/models/rate-limits and https://docs.sambanova.ai/docs/en/get-started/api-keys-urls | **Excluded: requires payment.** Current English rate-limit docs apply Developer Tier to every account and return HTTP 402 `PAYMENT_METHOD_REQUIRED` without a linked payment method and credits. megacook is free-only, so no SambaNova adapter is shipped. |

Limits count megacook requests only. If other applications use the same free accounts, lower the configured limits accordingly.

OpenRouter model IDs must end in `:free` (Nous is refused outright, below). Every model must be explicitly listed with `free = true`. Cohere, Z.ai, OpenCode Go and NVIDIA also have an exact free-id allowlist in code: paid or unlisted ids are refused even if marked `free = true`. GLM-5.3-Flash and FlashX ids are paid and refused. For Groq, Cloudflare and Gemini, confirm that any newly added model is available on the free plan. New Cloudflare models also need Neuron pricing in their configuration.

Paid providers are refused outright: enabling one (e.g. Nous, whose `:free` model IDs bill the account's paid balance) is a hard config error, and the router never lists or routes a provider that is not on the built-in free allowlist. A disabled `[providers.nous]` stanza is tolerated in an existing file.

Per-provider reset settings: `reset_timezone` and `reset_time` (HH:MM). Default when omitted: UTC 00:00. Cohere's monthly window always resets at 00:00 UTC on the first of the calendar month.
Other OpenAI-compatible free tiers can be added in configuration with an optional `[extra_providers]` table mapping a provider name to its `https` base URL (plain `http` is allowed only for loopback), plus a matching `[providers.<name>]` block. The provider's `base_url` must equal the declared URL (trailing slash ignored); extra providers cannot redefine a built-in name, and every model still requires `free = true`. The `:free` suffix rule applies only to OpenRouter. See the README for an example. A keyless (anonymous, no-auth) extra provider sets `anonymous = true` instead of `api_key_env`: it is listed and routed without a key and the upstream request carries no `Authorization` header. Keyed and anonymous providers both keep the free allowlist, the paid-provider deny and the training-on-data content-source gate. `chat_path` (default `/chat/completions`) overrides the path appended to `base_url`, for endpoints such as Pollinations whose OpenAI-compatible chat route is `/openai`.
Minute limits use persistent token buckets plus a rolling 60-second count, so bursts cannot exceed the configured requests per minute. Daily buckets reset at the configured daily boundary. Monthly buckets reset at the UTC month boundary. Every upstream attempt consumes quota, including failed attempts.

## Cohere trial terms

Use one trial key only. Do not rotate keys, and do not retry a 429 except by honouring `Retry-After` through the existing cooldown. Trial keys are not permitted for production or commercial use (https://cohere.com/pricing). When the 500/month or 10 RPM cap is reached, megacook refuses Cohere-specific requests; it does not reroute those pinned requests to another provider and does not retry past the cap. Cohere may be used only for `code`, `review` and `second_opinion` on non-personal content. Trial terms say do not submit personal information; trial inputs and outputs may be used to improve products after de-identification (https://cohere.com/privacy). Hosted processing for the public API is documented as GCP US-Central in operator review notes; retention for trial content is unknown. The no-personal-context gate is enabled: the caller must label the content source as `code`, `technical` or `public_doc`, must not mark email, messages, memory, person or contact sources, must pass the denylist, and must not tag the request private. Missing or unknown labels fail closed. The gate relies on honest caller labels. Cohere is never on the private-data allowlist.

## Z.ai terms and keys

Z.ai Terms of Use forbid decision-making activities (https://docs.z.ai/legal-agreement/terms-of-use). megacook therefore routes Z.ai only for `drafting`, `summarising` and `extraction` of non-personal content, and never for feedback or rating calls. The same no-personal-context gate applies. API terms say Z.ai does not train on API content except for safety, abuse prevention, security or troubleshooting; retention is the minimum necessary, with no fixed public deletion period; processing is generally in Singapore (https://docs.z.ai/legal-agreement/privacy-policy and https://docs.z.ai/legal-agreement/terms-of-use). The gate relies on honest caller labels. Standard API keys and Coding Plan keys are different products (https://docs.z.ai/devpack/notice/api-key-management): use a Standard key with `https://api.z.ai/api/paas/v4`. A Coding Plan key is the wrong credential for this adapter. Provider error 1302 is treated as a rate-limit backoff. Error 1113 (no balance) hard-disables Z.ai until the owner runs `megacook enable-provider zai`. Z.ai is never on the private-data allowlist.

## OpenCode Go Plus terms, training models and headers

Verified 30 December 2026 against the live catalogue and responses. OpenCode Go Plus is a flat
subscription (no per-token charge at this endpoint), and the Go endpoint refuses ids outside the
plan. Use it for coding-agent traffic only: OpenCode's terms say traffic is monitored for abuse
that degrades the experience for other users.

Every request sends megacook's own client identity: `User-Agent: megacook/<ver> (+opencode-go)`
and a stable `x-opencode-session` header per conversation (the caller's `X-Megacook-Session`,
else the task id, else a hash of the first message). A request without a session id is HTTP 400.
`muse-ember-1.1` is a reasoning model: a tiny `max_tokens` returns null content, so its configured
`min_output_tokens = 512` raises the floor.

`beam-contributor` and `iceman-contributor-free` **train on request data** and are free for a
limited time. They are declared `training = true` in config, and config refuses the file unless
that flag is set for those two ids, is absent for the other three, and the provider sets
`no_personal_context = true`. The router refuses any request to a training model unless it
passes the non-personal label gate (`x-megacook-content-source`: `code`, `technical` or
`public_doc`) AND a hard filter (`privacy.TRAINING_BLOCK_PATTERNS`) over every outbound text
part — message content, tool-call arguments and client tool schemas — for credentials, NHS/NI
numbers, bank details, card numbers, addresses and health/benefits documents. A match refuses the
request (`training_data_refused`, HTTP 403); nothing is redacted and forwarded. The filter fails
closed. Because these models are limited-time, a 400/404 model-not-found answer marks only that
model unavailable (also for any other provider) for an hour (`MODEL_UNAVAILABLE_TTL_SECONDS`),
after which it is tried again; the provider and its other models stay usable.
The gate relies on honest caller labels. Non-string request shapes (dict content, dict tool-call
arguments, `response_format` schemas, `stop`, message `name`) are serialised and scanned too,
and a conversation with no scannable message text is refused rather than treated as clean. The
address rule requires a capitalised street name, so prose like "2 minutes each way" passes.

OpenRouter's auto free router, `openrouter/free` (the one openrouter id without a `:free`
suffix; exact id only), is treated the same way: it picks a free model per call and some free
models train on prompts, so config requires `training = true` on that model and
`no_personal_context = true` on `[providers.openrouter]`. The non-personal label gate and the
hard filter above therefore apply to every request routed through it. Because the router picks
the real model per call, the router also reads the upstream response's top-level `model` field
and accepts the answer only when it names a concrete free id (`vendor/model:free`); a paid or
missing model fails closed — the answer is never returned, the `openrouter/free` model is cooled
for the normal backoff, and an `auto` request moves on to the next free candidate.

## Enable a disabled adapter

After confirming the account is on a free or trial plan that matches these limits:

1. Put the key in `~/.config/megacook/env`.
2. Set `enabled = true` for that provider in `/etc/megacook/config.toml`.
3. Restart the router. Do not add Cohere, Z.ai or OpenCode Go to `security.private_providers`.
