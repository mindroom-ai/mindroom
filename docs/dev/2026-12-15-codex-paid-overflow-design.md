# Paid overflow for a selected Codex subscription

A guarded, named Codex model can opt in with `extra_kwargs.paid_overflow` to the same model on direct OpenAI, then optionally OpenRouter, without changing which subscription was selected.
Ordinary `.fallbacks` are not a billing authorization: cooldowns, refusal memory and skipping an unavailable route could all bypass the required checks or send to a broker before direct OpenAI rejects the request.
Require exact configured model references, official endpoints at configuration and build time, and no routing overrides or nested chains.

The [included-usage guard](2026-12-14-codex-allowance-guard-design.md) is still the only source of authority.
Only a fresh, account-bound check on a recognized included plan can authorize overflow: the primary limit must report `allowed: false` and `limit_reached: true` with valid allowance windows, all additional limits must parse, spend control must be absent or `reached: false`, and the denial type must be absent or `rate_limit_reached`.
Extra-only exhaustion, unverified checks, contradictions, spend-control denials, auth failures and timeouts remain terminal.
The typed pre-send signal retains the ordinary guard's non-reroutable error code; a prior Codex send in the same model step invalidates it, even across a reconnect, optional-tail reissue, or empty output-limit correction.

Never skip a candidate on policy, budget or context-window failure.
Direct OpenAI may advance only on explicit rate-limit, quota or service-unavailable rejection, excluding HTTP 408/409/504, the provider timeout codes `timeout_error`, `upstream_timeout` and `vector_store_timeout`, and provider errors that report an upstream timeout in words.
Any unknown-send outcome or evidence of output, tool/reasoning/hosted work or usage on direct OpenAI rules out OpenRouter for that model step, even across a same-route retry or an empty output-limit correction.
Pinned requests and deferred transient handling cannot overflow; compaction, composer and warm-cache calls cannot opt in through the chat model's configuration.
A fresh model step, including a tool follow-up, starts with the selected subscription again.

Use live policy and budget checks on each paid route, not the ordinary budget fallback exemption; USD caps need pricing on paid models.
OpenRouter is an additional trust boundary: an `openai/` model name does not restrict which upstream provider receives the request.
Prove ordering and non-dispatch with mocked transports and exercise the separate audit/refresh reachability without changing ordinary fallback references.
