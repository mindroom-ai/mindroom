# Included usage only for named Codex connections

A named ChatGPT sign-in can opt out of new Codex sends when its included allowance runs out, without changing any billing settings.
Every alias for that sign-in must agree, and a protected model cannot use ordinary fallbacks.
[Paid overflow](2026-12-15-codex-paid-overflow-design.md) is a separate opt-in and never changes the selected subscription.
Admission requires a fresh ordinary-usage grant from the official usage endpoint using the exact login selected for that send, even for retries, tool follow-ups and compaction.
This adds one read per attempt and stops protected sends during a usage-service outage; it cannot reserve allowance or prevent concurrent or in-flight requests from crossing the limit before reporting catches up.

[Codex's backend client](https://github.com/openai/codex/tree/3bf328077c76dc25a1112bd0a8eb730b822cb5eb/codex-rs/backend-client/src) reads `rate_limit.allowed` from `GET /backend-api/wham/usage` as ordinary included-usage permission, independently of displayed percentages (which can show 100% while allowed or 0% while denied).
The [generated payload, rate-limit details and additional limits](https://github.com/openai/codex/tree/3bf328077c76dc25a1112bd0a8eb730b822cb5eb/codex-rs/codex-backend-openapi-models/src/models) describe the required booleans, nullable windows and plan variants.
Unlike the [Codex TUI](https://github.com/openai/codex/blob/3bf328077c76dc25a1112bd0a8eb730b822cb5eb/codex-rs/tui/src/chatwidget/backend_banners.rs), usable credits are never permission.
[Published Codex pricing](https://developers.openai.com/codex/pricing) distinguishes included allowances for personal and fixed-seat Business plans from pay-as-you-go and ambiguous workspace agreements.
Unknown or usage-based plans, contradictory signals, and a missing allowance window cannot authorize a send; without a reliable mapping from model to additional limits, every reported limit must permit the send.

Reject cached grants, displayed percentages, and local token counts because none authorizes the next request.
Passive response headers were absent in earlier tests and would in any case arrive after dispatch.
Do not redeem resets, rotate logins, buy credits or change sign-in flows.

Use mock HTTP tests to count actual sends and assert account binding, fail-closed decisions, recovery, fresh permission after success and on retries, and no extra I/O for unprotected routes.
Check config validation, the normal and pinned provider pipelines, and the existing auth, budget, compaction and reload contracts.
