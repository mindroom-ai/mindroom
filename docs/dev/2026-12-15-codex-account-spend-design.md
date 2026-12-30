# Private Codex spend and quota history

## Goal and prior art

A person opening Usage & Limits should be able to compare their Codex connections, see where a week's usage went and tell whether a subscription might run out before reset.
Connections already reports rolling seven-day tokens from retained provider attempts and the current login's last observed quota.
A connection is a named slot, not proof of a particular subscriber across sign-ins.
The administrator's provider snapshot deliberately does not identify personal connections and its totals may already include the same traffic.

## One private read

Give Chat the same private accounting reader as Connections through the existing authenticated client HTTP service (HTTPS or encrypted Matrix HTTP), like reminders.
Only the session's canonical human can read their own configured slots, including the default user slot.
Do not accept a requester, path, model, account or connection override.
Recheck ownership and configuration after long work, return no-store responses, and never expose credential data, generation or scope keys, paths or raw headers.
Keep Connections authentication and its existing response fields intact, projecting only those fields from the private reader.
Slot proof is not permission to disclose responder names: apply the current authenticated viewer’s client-agent discovery policy after accounting and combine hidden or ambiguous entities into one anonymous bucket.
If label discovery exceeds its short deadline, return spend and quota with only anonymous responder attribution.
Do not widen the administrator RPC or cache private rows with its results: that would couple personal data to privileged discovery and to the shared message size budget.
Depending on the Connections sign-in portal would instead require a separate session, restrict runtime reach and tie a read-only report to account management.

## Evidence and cost

Resolve requester-visible stores once, including only their own private stores and permitted aliases.
Select recorded Codex attempts with the exact owner and slot usage proof and a start in the rolling seven days ending at the scan timestamp.
Exclude unscoped host traffic, other owners and API fallback rather than guessing from the current login, model name or requester.
Use the existing attempt evidence reducer across retained runs and helpers, keeping ambiguous source entities unattributed.
Use the recorded model and existing per-request pricing and cache rules to revalue disjoint pieces at current configured rates, never a settled charge.
Report totals and independent breakdowns by UTC start day, model and source agent or team.
The first and last UTC day can be partial.
Distinguish an observed zero, no report, missing prices and partial coverage, including unreadable stores and known missing counters.
Do not infer actual charges, subscription prices, savings, a shared allowance or a dollar value per quota point.

Use one scan for all slots, not one per account, panel or breakdown.
Reuse the isolated SQLite scan process and its cancellation handling; PostgreSQL and credential-bearing discovery stay in the parent.
Bound concurrent work before expensive discovery and coalesce identical work per runtime, configuration, admitted sources and owner.
Slow scans must leave the reply loop responsive and quota readable; expose pending separately from failure, and reuse the completed result on retry.
Chat can take an undelivered, validated source snapshot or completed failure for the same runtime, configuration, owner and aliases without repeating discovery; subsequent Chat reads recheck source admission before reusing spend.
Connections shares in-flight work but starts a fresh accounting read when no scan is running.
Source-incomplete snapshots can finish pending reads but are not reused for fresh reads.
Shutdown closes both carriers before cancelling scans and draining accepted quota reads, while storage is still pinned.
Never start a scan for sidebar discovery or a clock tick.

## Quota observations

Keep quota separate from MindRoom activity: OpenAI's percentages can include other clients.
Collect normalized primary and secondary observations at the existing passive store, from response headers and accepted usage probes, without extra provider traffic or changes to allowance grants, authentication, routing or billing.
Keep bounded history by managed home and login generation, coalesced to the first and latest observations per UTC hour and window for the rolling week.
Preserve the actual observation time on partial updates.
Checkpoint observed history on private report reads in primary-only storage under the owner-derived managed home, outside provider locks and off the event loop.
Use atomic private writes, retain only normalized samples with generation binding and never derive a write path from an incoming scope string.
This avoids per-request disk writes and a new background worker; observations since the last report can be lost on eviction or restart.
A checkpoint is display history, never a grant or evidence of freshness.
Ignore corrupt or mismatched history, expired current windows and signed-out logins; a reconnect starts a new series but does not rewrite slot spend.
Limit the wire series to the first and last observed points per UTC day and window plus the latest comparable hourly pair, retaining resets on each point and omitting history while pending.
This keeps common responses near the encrypted HTTP inline budget; larger reports use the existing encrypted media path.
Plot only observed data, separating reset periods and gaps, and explain that readings update with Codex use.
Show a conditional pace projection only for fresh, increasing, comparable readings in the same active window, never for stale, moving-reset, flat or insufficient data.

## Contract and delivery

`GET /api/client/codex-usage/available` returns only `available`, a boolean indicating configured personal Codex support, without touching usage or login storage.
`GET /api/client/codex-usage` returns `as_of` (UTC scan time or null), `pending` and `accounts`.
Each account carries `connection` (null for default), `reported_tokens_7d`, `api_equivalent_usd_7d`, `incomplete`, `by_day`, `by_model`, `by_agent`, `windows`, `limits_observed_at`, `stale` and `history`.
Breakdown entries carry `label` (null for the anonymous bucket), nullable `tokens`, nullable `api_equivalent_usd` and `incomplete`.
Windows keep the existing normalized display shape; history points carry `id`, `observed_at`, `resets_at` and `used_percent`.
In the private client report, `five_hour` belongs to primary and `seven_day` to secondary; other durations use the slot's `primary` or `secondary` ID for both current windows and history.
Use UTC ISO timestamps, finite numbers and explicit nulls for absent values.
A shared fictional JSON example pins the contract in both repositories.

Chat shows My Codex accounts separate from organization usage, including when the person has no administrative access.
Share lightweight discovery, deduplicate trusted transport candidates, keep separate servers visibly distinct, discard late responses on identity or server change, and fetch only the selected report when viewing the page.
Reuse quota bars, localized amounts and the existing visual language, with expandable details rather than a second dashboard.
Highlight that API-equivalent cost is an estimate, not a bill, and that only tagged MindRoom use counts.
Test scoped attribution and aliases, duplicate attempts, price tiers, unavailable evidence, slow work, quota resets, reconnect and restart, admin isolation, unsupported servers and user switching.
Verify the paired wire example and review the page on narrow and wide screens in light and dark themes.
