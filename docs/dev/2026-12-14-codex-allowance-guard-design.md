# Included usage only for named Codex connections

A named ChatGPT sign-in can opt out of new Codex sends when its included allowance runs out, without changing any billing settings.
Every alias for that sign-in must agree so an explicit fallback to another alias on the same login cannot bypass the guard.
An authored model fallback can use a different login or API provider, but automatic monthly budget substitution cannot enter a named Codex login or switch from a priced named login to another Codex route.
Admission requires an ordinary-usage grant from the official usage endpoint for the exact login selected for the send.
Protected sends stop when verification is required and the usage service is unavailable; the guard cannot reserve allowance or prevent concurrent or in-flight requests from crossing the limit before reporting catches up.

[Codex's backend client](https://github.com/openai/codex/tree/3bf328077c76dc25a1112bd0a8eb730b822cb5eb/codex-rs/backend-client/src) reads `rate_limit.allowed` from `GET /backend-api/wham/usage` as ordinary included-usage permission, independently of displayed percentages (which can show 100% while allowed or 0% while denied).
The [generated payload, rate-limit details and additional limits](https://github.com/openai/codex/tree/3bf328077c76dc25a1112bd0a8eb730b822cb5eb/codex-rs/codex-backend-openapi-models/src/models) describe the required booleans, nullable windows and plan variants.
Unlike the [Codex TUI](https://github.com/openai/codex/blob/3bf328077c76dc25a1112bd0a8eb730b822cb5eb/codex-rs/tui/src/chatwidget/backend_banners.rs), usable credits are never permission.
[Published Codex pricing](https://developers.openai.com/codex/pricing) distinguishes included allowances for personal and fixed-seat Business plans from pay-as-you-go and ambiguous workspace agreements.
Unknown or usage-based plans, contradictory signals, and a missing allowance window cannot authorize a send; without a reliable mapping from model to additional limits, every reported limit must permit the send.

Checking the usage endpoint on every send adds traffic even when a login is far from exhaustion.
Reuse verified grants for at most 15 minutes, only with matching credentials, unreset windows below 90%, and no additional limits.
During that window, Codex CLI or web use on the same ChatGPT account can consume the remaining allowance before the next check.
Codex response headers arrive after dispatch: they can refine or invalidate an existing grant, but never create one or renew its lifetime.
Missing window headers alone do not invalidate a grant; inconsistent windows, changed plans, additional or unrecognized active limits, and exhaustion signals do.
Reset drift is tolerated for matching windows, but headers can only move a verified reset earlier.
An expired grant, a reset, an unsuccessful attempt or a retry brings back strict pre-send verification, including for follow-ups and compaction.
Concurrent checks in the same event loop share one in-flight read for the same login and grant generation, without sharing deadlines or errors between callers.
Verified usage responses also populate display readings, but neither display data nor local token counts authorize a send.
The Usage/Limits panel prefers fresh, unreset readings for the current managed login, while manual refresh and host CLI logins still use active probes.
A managed active probe replaces the displayed reading; only an active snapshot starts the manual-refresh cooldown.
Do not redeem resets, rotate logins, buy credits or change sign-in flows.

Verified primary exhaustion has its own non-retryable, reroutable error code; generic quota exhaustion describes a provider rejection, not an admission decision.
A usage preflight `401 Unauthorized` is evidence of a rejected access token, so it permits one managed-login refresh and requires a fresh allowance check before dispatch.
A missing or definitively rejected refresh token, or another `401` after refresh, yields `AuthenticationFailed` and permits configured failover without granting allowance to the rejected login.
A transient refresh failure preserves the login and remains a `ProviderUnavailable` error, which can also fail over.
HTTP `403`, HTTP `429` rate limits, spend controls, unknown plans, additional-only exhaustion and all other unverified allowance results are terminal under `CODEX_INCLUDED_USAGE_BLOCKED`, so neither fallback nor compaction can turn uncertain admission into a send elsewhere.
The fallback pipeline alone demotes the exhausted route until its earliest relevant positive reset hint (or for two minutes without one).
Do not cache denials in the allowance guard: the last available route must still be able to probe, and reconnect must have only one cooldown to invalidate.
Configured compaction fallbacks follow the same distinction between verified exhaustion and uncertain admission; implicit reuse of the active turn still requires the same connection and guard setting.

Use mock HTTP tests to count actual sends and assert account binding, fail-closed decisions, bounded reuse, fresh permission on retries, and no extra I/O for unprotected routes.
Check config validation, the normal and pinned provider pipelines, and the existing auth, budget, compaction and reload contracts.
