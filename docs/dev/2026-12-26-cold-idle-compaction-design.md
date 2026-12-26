# Optional cold idle history compaction

A small scheduled replay can keep its request below the compaction trigger while durable history grows past it, leaving the next ordinary reply to pay the full cost.
Let the operator pay that cost between replies without making healthy warm-cache routes pay for a second request.

- Reuse the reply-finished idle queue, warm fork and checkpoint paths, and the ordinary text summarizer and guarded chunk commits.
- Keep the current warm deadline and threshold when a full warm prefix is usable.
- With `allow_cold`, wait for `idle_seconds` or 60 seconds of quiet when no useful cache deadline exists, then compare the full visible stored replay to the ordinary automatic trigger without borrowing usage from a capped turn.
- A positive scheduled limit is not a scope limit: it can prompt maintenance, but it continues to cap raw history and replay the saved summary as before.
- A prompt-only schedule does not initiate idle compaction, and capped schedules never lend their run-only model to maintenance.
- A capped turn's existing request diagnostics bound publication for its actual model, so a fresh summary cannot take space the same schedule needs for its next capped replay.
- If those diagnostics or a safe replay estimate are missing, leave the history untouched rather than guessing a budget.
- Charge the stored answer's requester and use the currently authorized conversation route and configured summary route, using no alternate route after a failed warm request.
- Fresh summaries do not warm the reply prefix; the next ordinary reply can incur a cache miss where it starts using the summary.
- Long work yields to replies and replacement before the provider deadline, but a storage write already accepted may finish under the existing guard and release the conversation lock with its committed progress intact.
- Reuse the queue rather than sweep at startup or block the scheduled reply, and keep long work out of the short warm worker's slot.
- Publish no new chat notice; reuse the existing completion marker for the next visible reply.

Synthetic regressions cover capped and zero replay, model authority, per-request deadlines, and cancellation at provider and storage boundaries.
