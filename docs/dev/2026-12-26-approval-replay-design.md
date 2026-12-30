# Preserve replay bounds across tool approval

## Why the pause needs a signal

A paused run drops `from_history` copies, so its surviving messages cannot tell resume how much stored history the provider saw.
The fresh-request guard can trim replay even when automatic compaction is disabled, so resolving configured limits again can restore an oversized old run.
A fold can replace inline history with a run-local summary, but removing that inline text does not refund a scheduled history slot.
The first inline user message may predate the actual task, so any post-approval fold must anchor to the prompt recovered from the stored turn input.

## Decision

Record only effective replay restrictions that resume would otherwise lose, in private run metadata with no new Matrix diagnostic or public schema field.
Keep summary-only replay distinct from replay off: the former may read the scope summary without raw runs, while the latter reads neither.
Apply the saved bound in conjunction with current policy and the remaining scheduled allowance so none can widen the others.
Reuse the scheduled replay owner from #5448 rather than adding a second scheduled-team policy.
Keep #5443 separate because preserving fitted consumer budgets for idle compaction and identifying the model that prepared them do not restore a paused turn's bound.
Use the same effective plan for request materialization, native history restoration, and loop hooks so they agree on what can replay.
Tool-output lookup honors whether persisted replay is on or off, but it does not apply the plan’s run or message count limits.
Preserve the plugin's configured-history view for genuine `cut_to_fit` plans without re-enabling that view when the scheduled owner suppresses it.
If the signal is missing or unreadable, fall back to existing configured and scheduled replay behavior without a migration.
Carry the restriction through subsequent pauses of the same run.
This is a same-run continuation bound, not part of the separate CLI recovery report or the fit for a new turn.

## Tradeoffs and checks

Re-fitting after approval would size a different request containing the newly approved tool results, and diagnostics describe estimates rather than enforceable replay limits.
Saving the entire prefix would duplicate history and could retain content the current session no longer permits.
Keeping the original bound avoids widening an otherwise cacheable prefix, but it does not guarantee a provider cache hit.
The signal bounds replay from the current session; it is neither a snapshot of concurrent history nor a new fit for a different provider.
Provider-request regressions cover the verbatim task after a fold for an agent and an ordinary team, the spent scheduled agent slot, and the fitted recent pair for both approval owners.
