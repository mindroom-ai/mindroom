# Internal turn CLI

One response turn owns every `mindroom-agent` call its shell commands make, in [minimal mode](../tools/agent-cli.md) and [code mode](../tools/code-mode.md).
This page records what that ownership guarantees and what is left of it after an interruption.
Commands, exit codes, limits, and deployment requirements are on the user page.

## Ownership

- The CLI adds no execution boundary of its own.
  `mindroom-agent` runs in the agent's own shell, wherever that shell already runs, so the worker remains the only isolation described in the [security posture](security-posture.md).
- A command's only CLI authority is a grant that identifies one response turn.
  No CLI request can therefore choose the requester, agent, worker scope, or credential owner a call runs under.
- Tool calls run inside the response that owns the grant, never in the HTTP handler.
  A call therefore has exactly the authority and approvals of that response, and cannot outlive the response and its background jobs.
- A response's grant does not reach [background scripts](../tools/background-scripts.md), where `mindroom-agent` uses the script run's own capability instead.

## Recovery

Grants and call receipts are never stored, so a crash invalidates every grant at once.
When the response and its background jobs end, or the process dies, queued calls and unsaved results are lost and receipts can no longer be read.
The effects of a call that was interrupted while running may be unknown.

A call that asked for approval is the exception, because it uses the same stored approval continuation as standard mode:

- An approval that still waits, or was decided but not yet acted on, can be recovered.
- An approved attempt that had already started is not started again from its approval.
  The reply finishes with its final answer if it has one, and is otherwise handled as interrupted or failed.
- Recovery never runs the saved Bash command that requested an approval, even when the approval was for that command itself.

Minimal mode keeps the ordinary policy for failed responses and automatic model resumption.
A fresh model call after an interruption can therefore repeat a call whose effects already happened; nothing deduplicates calls by meaning.
