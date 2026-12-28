# When a reply hands work to a shell job

A finished reply records what the foreground observed; it does not track a job's later outcome.
The existing jobs bar shows live progress, and the ordinary follow-up delivers the result without rewriting the original reply.

Seal only the handing-off shell's pending CLI calls at release, because a later status check races completion and a call ID alone does not identify the shell's forwarding scope.
Keep any result that arrived first, and do not feed later nested starts or finishes back into the released reply.
Approval and secret-request cards stay actionable even when there is no foreground call to anchor them.

Close each pending slot in place with the additive `background_job_id` marker on the existing `tool_call_completed` type, so older clients can still read the trace and keep its positions.
The marker means foreground observation ended, not that execution succeeded or failed, and newer clients can render “Continued in background” without looking up the job.
Record the marker as started in the journal so a rolled-back backend cannot tell a replay the call succeeded; a current reader closes the displayed slot without adding an execution outcome.
