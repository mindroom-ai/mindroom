# Optional cold idle history compaction

A small scheduled replay can keep its request below the compaction trigger while durable history grows past it, leaving the next ordinary reply to pay the full cost.
Let the operator pay that cost between replies without making healthy warm-cache routes pay for a second request.
See [Idle compaction](../configuration/history.md#idle-compaction) for configuration and user-facing behavior.

- Reuse the reply-finished idle queue, warm fork and checkpoint paths, and the ordinary text summarizer and guarded chunk commits.
- Keep the warm threshold and cache proof, but with `allow_cold` check a positive capped turn no later than its cold deadline so an incomplete prefix cannot defer cold work.
- With `allow_cold`, wait for `idle_seconds` or 60 seconds of quiet when no useful cache deadline exists, then compare the effective stored replay, including any usable native checkpoint, to the ordinary automatic trigger without borrowing usage from a capped turn.
- A positive scheduled limit is not a scope limit: it can prompt maintenance, but it continues to cap raw history and replay the saved summary as before.
- A prompt-only schedule does not initiate idle compaction, and capped schedules never lend their run-only model to maintenance.
- Use the latest usable sizing for each stable task, prepared route, effective budget, and positive raw cap, including turns whose payloads were folded, because separate tasks can have different static prompts and a first or unusually busy tick is not a permanent limit.
- An answering fallback also consumes the saved summary but cannot borrow the prepared route's sizing; skip the fold if there is no usable sizing for the fallback at that cap.
- A capped schedule's prompt does not set the ordinary route's budget even if both aliases point at the same upstream model.
- Budget the replacement summary beside the current capped tail and the measured static prompt, without also charging for the summary and tail from the measured request.
- For both ordinary and capped routes, fit under the hard limit when the static prompt alone reaches the soft trigger; otherwise fit under the soft trigger bounded by the hard limit.
- Prefer the largest capped raw suffix when it fits, but retain only the newest run if necessary; a raw message limit is a maximum, not a guaranteed minimum.
- Do not publish a chunk unless its summary fits beside the raw tail that remains after that chunk.
- This is a guard for observed replay shapes, not a prediction of future schedule prompts or configuration changes.
- Charge the stored answer's requester and use the currently authorized conversation route and configured summary route, using no alternate route after a failed warm request.
- Fresh summaries do not warm the reply prefix; the next ordinary reply can incur a cache miss where it starts using the summary.
- Long work yields to replies, authorized manual compaction, and replacement before the provider deadline, but a storage write already accepted may finish under the existing guard.
- Replacement pauses idle dispatch and rechecks undispatched or interrupted work instead of requiring another turn.
- The queue retains work through lock admission and preflight; the first provider send retires that candidate, unless replacement interrupts it before the terminal write.
- An interrupted idle pass still marks the last chunk it actually committed if that summary remains current; foreground failures still report as failures.
- Reuse the queue rather than sweep at startup or block the scheduled reply, and keep long work out of the short warm worker's slot.
- Publish no new chat notice; reuse the existing completion marker for the next visible reply.
