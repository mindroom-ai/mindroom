# Paid overflow for a selected Codex subscription

A guarded, named Codex model can opt in with `extra_kwargs.paid_overflow: [alias, ...]`, a nonempty list of distinct configured base model aliases, with no reasoning suffixes, self-reference or nested fallback or overflow chains.
Unlike per-vendor slots, an alias list allows either provider first, three or more destinations, and multiple aliases on one provider with distinct configured credentials.
Each alias uses its own configured credentials and inherits an explicit `@level` where supported; a bare reference uses each alias's own default.
Ordinary `.fallbacks` are not billing authorization: cooldowns, refusal memory and skipping unavailable routes can bypass the checks required for each charge.
For a legacy map, verify each alias against its original provider route key and reject swapped keys before normalizing to the original direct OpenAI then OpenRouter order.
Normalize once on input; only the ordered list reaches runtime.

Only the existing direct OpenAI and OpenRouter routes qualify; unsupported destinations fail closed, with no new integrations or registry.
Provider-owned checks require the same model: strip the Codex CLI prefix and resolve known Codex model aliases, then match the resulting wire ID exactly on direct OpenAI or its `openai/`-prefixed form on OpenRouter.
The configured and effective endpoints must be official at validation and build time; redirects and overrides that can change the model are not allowed.
OpenRouter request-body provider preferences can narrow or order the upstreams for that same model, unlike SDK client `provider` and `data_residency` options, which can redirect the request and remain blocked.
OpenRouter remains a separate trust boundary: the `openai/` prefix names the model, not which upstream serves it.

Only the [included-usage guard](2026-12-14-codex-allowance-guard-design.md) can authorize entry into the paid chain, through a fresh, account-bound pre-send check on a recognized included plan.
The primary limit must report `allowed: false` and `limit_reached: true` with valid allowance windows, all additional limits must parse, spend control must be absent or `reached: false`, and the denial type must be absent or `rate_limit_reached`.
The [official usage payload](https://github.com/openai/codex/blob/3bf328077c76dc25a1112bd0a8eb730b822cb5eb/codex-rs/codex-backend-openapi-models/src/models/rate_limit_status_payload.rs) does not require an account echo: the selected login and its account header bind the authenticated GET; reject a conflicting echo.
Optional `spend_control.individual_limit` details do not change the `reached` decision.
Extra-only exhaustion, unverified checks, contradictions, spend-control denials, auth failures and timeouts remain terminal.
The pre-send exhaustion signal keeps the guard's non-reroutable error code; any prior Codex send in that model step disqualifies overflow.

Only chat reply steps can overflow, not standalone requests, reply helpers such as the participation gate, composer's explicit chain, pinned requests such as compaction and warm-cache calls, or deferred transient handling.
Every new model step, including a tool follow-up, starts with the same selected subscription; provider-bound continuation state does not cross destinations.
Try aliases only in configured order; a config, policy, auth, context-window or budget failure stops the chain rather than skipping the alias.

Before each later paid alias, the prior alias must end on an explicit HTTP rejection from its immediately preceding SDK send, before a stream opens: 402 for quota, 429 for quota or rate limiting, or 503 for service unavailability.
A matching status does not qualify if the error contradicts it or leaves the send uncertain, including timeouts, uncertain server or gateway failures, and ambiguity in a broker's nested upstream error.
Any earlier opened stream, even without output, or ambiguous send in the step bars advancement despite a later qualifying rejection.
Retries, reconnects, optional-tail reissues and output-limit corrections cannot erase those facts or reuse an earlier rejection; ordinary retry rules are unchanged.
Paid overflow on a reissue requires fresh Codex exhaustion and resumes at the exact last paid alias sent; if that alias is absent, it sends to no paid alias.

Recheck policy and USD caps at every paid send, including after retry waits, with no budget fallback exemption and with headroom in any bound run or session ledger.
With monthly budgets enabled, a missing monitor cannot rule out persisted caps; capped usage scans must match the live month, pricing and usage scope.
Every applicable cap needs a price for the actual provider and wire model ID, not the alias: monthly caps require the live table to agree with the retained price, and run caps use the retained run price.
Under either cap, the provider must verify the final body still streams after SDK overrides and that Chat Completions requests a usage chunk.

Keep audit reachability aligned with the reply-only opt-in and strict order, without changing ordinary fallbacks.
