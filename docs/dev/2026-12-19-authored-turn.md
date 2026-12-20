# Admit plugin-authored turns without giving plugins another reply owner

Offer an agent-scoped `turn:authored` hook after the conversation lock, authorization, source and participation gates, and existing fixed-response dispositions.
Require a single original Matrix text event whose exact sender, server timestamp, and unedited revision are independently readable, including a human source named by an authenticated steward handoff.
Do not interpret the assembled prompt or a steward's announcement as authorship, and do not let a replay, continuation, or unresolved participation check promote a turn.
The first plugin to return a public-safe fixed reply uses the existing reply settlement, while returning `None` leaves normal generation in charge.
Only the ordinary response path releases a provisional prompt title, and a fixed reply does not claim an ordinary model run.
Bind the same turn to `message:after_response` only when live settlement proves that the final answer reached Matrix, whether it was fixed or generated.
The finished reply's cost is accounted for before this hook runs, so a newly exhausted budget can refuse the isolated capability without switching to an unapproved route.

An isolated completion sends only explicit text to the budgeted agent route that the plugin approved, and it checks the current source, requester, policy, exact destination, and plugin authorization again before the transport sends.
Reuse the provider adapter, one-shot helper, and usage ledger without enabling the normal retry, fallback, history, tool, or request-body logging stages.
Allow only audited direct OpenAI or loopback OpenAI-compatible routes, and do not claim any guarantee about retention on a separately operated endpoint.
The capability is usable only inside its live callbacks and does not make a trusted, in-process plugin a security boundary.

The public [authored-turn contract](../hooks.md#authored-turns) describes the capability, proof sequence, and failure behavior.
