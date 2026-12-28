# When a reply hands work to a shell job

A finished reply is history, not a second progress monitor.
Steering can release a shell while a nested Agent CLI call is still running.
In a live reproduction the old edit still showed that call as pending after the job succeeded and a follow-up reported the result.
The job can outlive the stream that accepted its start, so waiting for the nested completion or editing history on settlement is the wrong ownership model.

## The handoff

Only a managed shell actually handing off ownership may close its own outstanding nested calls this way.
The decision is made at release, not by checking whether the job is still running some time later.
Keep showing starts immediately and preserve any actual result that arrived first.
Seal that invocation's forwarding scope before returning the handle, without waiting for the job, so even later calls in the same shell cannot change this reply.
This applies to a timed release as well as steering, not to a denied start, inline execution or terminal redelivery.
Neither a provider call ID nor adjacency identifies the shell window, and a receipt-shaped string is not evidence of ownership.
Approvals and secret requests stay actionable, including requests made after the handoff that have no visible call to anchor them.

In both the version 2 public trace and stored reply snapshots, close each such start in place with `type: tool_call_completed` and `background_job_id` equal to the full opaque job ID.
This additive field means foreground observation ended by handoff, not that execution finished.
A third type would make older readers reject entire traces on rollback.
Preserve its own `tool_call_id`, tool name, position and safe argument preview, without a pending marker, progress, result or error flag.
The outer shell still returns its ordinary receipt.
The handoff is terminal for presentation but asserts neither success nor failure of the nested command.
Replay must not classify it as a completed or interrupted execution; the real outer receipt speaks for the job.
Keep old traces readable and preserve older clients' tool positions by changing neither the marker syntax nor the number of slots.

## Inspecting the owning job

Chat shows a static “Continued in background” action and keeps live progress in the jobs bar.
An expanded call can show the **shell job's** status, which need not be the outcome of any individual nested call.
The bar is a partial, live-only list in unencrypted room state, and disappearance is not evidence of success.
The job still owns collection, follow-up delivery, cancellation and expiry.

`GET /api/rooms/{room_id}/background-jobs/{job_id}` accepts the original reply sender's Matrix ID as `sender_id` and its resolved `thread_id` where applicable.
Use the original event's thread relation, not a thread view opened on a room-level reply, and route to the original sender's server.
Only the authenticated original human requester, still in the room with current access, may inspect that exact top-level Matrix shell job in that conversation.
Match the authenticated canonical human against the stored requester without reassigning historical ownership through changed aliases.
Check the recipient, session, live grant and visibility, including on cold reads after collection or restart.
Reject silent, inline, private-to-another-user and workflow-node work, and give the same unavailable response for unknown, expired and unauthorized jobs after the room guard.
A trace is a link, never authority.

Return only `job_id`, the literal `tool: "shell"`, and the actual job `status` through the no-store client API over HTTPS or Matrix Olm.
The status is one of `running`, `awaiting_approval`, `cancel_requested`, `completed`, `failed`, `cancelled`, `denied`, or `interrupted`.
Never return output, arguments, progress, payloads, or adapter data, even after the job ends.
The original reply and ordinary job delivery already have their own roles, so inspecting status neither rewrites history nor duplicates the result.
Do not claim, wait for, consume or change the job.
Read on demand from the original trusted message context, not from copies, and never persist fetched details in the timeline.
Older messages without explicit handoffs keep their existing fallback; an unavailable read leaves the historical handoff intact.
