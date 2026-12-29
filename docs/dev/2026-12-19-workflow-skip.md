# Skipping a live workflow reviewer

A straggler should not force the requester to discard completed reviews or edit the record of what ran.
A skip is a request to the current review job's owner to stop and drain that job, not a successful review, a group stop, or a refund.
The request is bound to the live attempt and job, and only the original requester in the original conversation can submit it through the owning bot with current tool access.
The cancellation record owns the reason and request identity; only a proved clean stop becomes a skipped outcome, and a real answer that won the race stays an answer.
Other failures and unknown effects remain failures or indeterminate, and no stopped action is presumed undone.

An intentional skip occupies its original error index in `PartialFailure` and is not a retryable cancellation on ordinary replay.
Explicit reruns and changed calls retain their usual meaning.
For an unprepared script, queue a complete amendment before requesting the skip, then offer it only at an uncaught skip-only fan-out failure after the join.
This cut needs recorded skip evidence, not an exception name supplied by the script, and the candidate must prove the same prefix, including any enclosing saved-source pin, before it can do any new work.
Only the SDK can distinguish handled lane failures from escaping errors, but even handled failures must replay exactly.
A skip-only report with a pending amendment cannot drain as a terminal failure during shutdown, so recovery can still offer a queued rescue without applying an interrupted validation.
A worker that did not negotiate the failure cut cannot skip reviewers, but keeps its ordinary amendment behavior.
A mid-group rewrite could abandon active peers, and treating this as retryable cancellation or building a second replay engine could rerun a reviewer or lose a result.
Without a valid candidate or a handler in the original script, the run still fails with its recorded results intact.

Verify both paths through the job owner and local worker gateway on SQLite and PostgreSQL, including replay, unrelated failure, and indeterminate stops.
