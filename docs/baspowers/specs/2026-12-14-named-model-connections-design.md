# Named model connections — design

Let a requester explicitly choose an operator-configured work or personal Codex model alias using existing model routing, sign in to each independently, and see its consumption privately in Connections.
No relay, credential sharing, automatic account selection, or quota rotation.

- `extra_kwargs.connection` selects a stable slug on an official-endpoint, user-scoped Codex model; aliases can share a slot, and the upstream model ID is unchanged.
  Omission alone selects the existing default, with its current credential path and wire contract.
  Named slots cannot use shared/host/API-key/custom-endpoint credentials.
- Automatic fallback cannot enter a named slot unless the requested model belongs to that same slot, or leave a named slot for a different Codex destination, even through a non-Codex intermediate.
  A named slot can still use explicitly configured non-Codex fallbacks subject to existing policy and budget checks; unconfigured fallbacks are never added.
  Existing unnamed chains are unaffected.
  Aliases are not a data boundary: operators must only configure destinations appropriate for the conversation, including approved API fallbacks.
- Resolve a canonical human requester at the existing auth boundary; missing identity grants no more access than a disconnected account.
  Use requester plus slot throughout the primary-only credential, device flow, notices, and cooldowns, without changing the shared Codex or Claude Code owners.
  Removed slots cannot start a new sign-in; list any of the owner's remaining credentials or challenges for cleanup.
- Keep `/api/connections/model-accounts` and `/codex/{action}`; named rows add `connection` and use `/codex/{connection}/{action}` under that prefix.
  Read usage separately at `/codex/usage`: per slot, return fresh existing provider windows when available (with reset and observation time), plus retained MindRoom token reports for the last seven days from configured agents and other visible sessions.
  Polling sign-in status does not trigger usage scans or provider requests.
  Do not expose credential paths, account keys, or private telemetry to other users, Matrix, or admin account reports.
- Stamp an opaque private slot reference at the actual provider attempt, not the requested model, then reuse retained attempt IDs to avoid overlap and double counting.
  Count only observed, attributed reports; do not infer older rows or API fallback usage from model labels or upstream IDs.
  Counters describe a MindRoom connection over time, not a provider allowance; passive windows belong only to the current login generation.

Rejected: a proxy or general tenancy layer, a second billing ledger, treating an upstream model ID or plan name as account identity, and new OAuth or Claude authentication.
Failure modes to verify are ambiguous default, absent owner, failed/revoked login, stale config, cross-slot fallback, stale windows after reconnect, and missing historical attribution.
