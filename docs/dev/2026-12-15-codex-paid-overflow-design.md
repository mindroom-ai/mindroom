# Paid overflow for a selected Codex subscription

A guarded, named Codex model can opt in with `extra_kwargs.paid_overflow` to the same model on either paid provider alone (direct OpenAI or OpenRouter), or on both with direct OpenAI first, without changing which subscription was selected.
Ordinary `.fallbacks` are not a billing authorization: cooldowns, refusal memory and skipping an unavailable route could bypass the required checks or, when both paid routes are configured, send to OpenRouter without a qualifying rejection from direct OpenAI.
Require exact configured model references, official endpoints at configuration and build time, and no routing overrides or nested chains.

The [included-usage guard](2026-12-14-codex-allowance-guard-design.md) is still the only source of authority.
Only a fresh, account-bound check on a recognized included plan can authorize overflow: the primary limit must report `allowed: false` and `limit_reached: true` with valid allowance windows, all additional limits must parse, spend control must be absent or `reached: false`, and the denial type must be absent or `rate_limit_reached`.
The [official usage payload](https://github.com/openai/codex/blob/3bf328077c76dc25a1112bd0a8eb730b822cb5eb/codex-rs/codex-backend-openapi-models/src/models/rate_limit_status_payload.rs) does not require an account echo: the selected login and its account header bind the authenticated GET; reject a conflicting echo.
Optional `spend_control.individual_limit` details do not change the `reached` decision.
Extra-only exhaustion, unverified checks, contradictions, spend-control denials, auth failures and timeouts remain terminal.
The typed pre-send signal retains the ordinary guard's non-reroutable error code; a prior Codex send in the same model step invalidates it, even across a reconnect, optional-tail reissue, or empty output-limit correction.

Never skip a candidate on policy, budget or context-window failure.
When both paid routes are configured, advance from direct OpenAI to OpenRouter only on a matching HTTP 402/429 quota or rate-limit rejection or HTTP 503 service-unavailable rejection before a stream opens.
A timeout or an uncertain gateway/server failure on direct OpenAI, including HTTP 500/502/504, cannot authorize that second paid send.
Record this at the SDK send boundary, not in SSE decoders: once a stream opens, even a statusless error as the first frame does not prove no work or usage.
One request-owned send history keeps an opened stream or an uncertain send disqualifying across same-route retries, reconnects and corrective reissues, without changing the ordinary retry rules.
A chat-purpose pipeline alone is not permission to incur API charges: only the reply step supplies send history.
Standalone requests and helpers that reuse the reply provider, such as the participation gate, cannot overflow.
Composer uses an explicit chain, and pinned requests such as conversation history compaction and warm-cache calls cannot overflow.
Deferred transient handling cannot overflow.
A fresh model step, including a tool follow-up, starts with the selected subscription again.

Recheck policy and budget eligibility before each paid dispatch, including same-route retries, without the ordinary budget fallback exemption.
When monthly budgets are enabled, a missing monitor cannot distinguish uncapped users from persisted overrides, and a capped user's last scan must match the live month, pricing, and usage scope.
The actual paid route's provider and model ID must be present in every applicable USD cap's effective price table: monthly caps use the live table, and run caps use the retained table that prices the run's usage.
Pricing is keyed by provider and model ID, not by the selected alias.
Any bound run or session ledger must still have headroom at dispatch, including after a retry wait.
Under either cap, the final body must keep streaming enabled after SDK extra-body overrides, and Chat Completions must also request a usage chunk.
OpenRouter is an additional trust boundary: an `openai/` model name does not restrict which upstream provider receives the request.
Prove ordering and non-dispatch with mocked transports and keep audit reachability aligned with the chat-only opt-in without changing ordinary fallbacks.
