# Internal turn CLI

One response turn owns every `mindroom-agent` call its shell commands make, in [minimal mode](../tools/agent-cli.md) and [code mode](../tools/code-mode.md).
So a call has exactly that response's authority, and only a pending approval survives a crash.

## Ownership

- The CLI adds no execution boundary of its own: it runs in the agent's own shell, so the worker remains the only isolation described in the [security posture](security-posture.md).
- A command's only CLI authority is a grant that identifies one response turn, so no request can choose another requester, agent, worker scope, or credential owner.
- Discovery and new calls also need their Bash call to be still open, so a process a command left behind cannot start work after the model has moved on.
- Tool calls run inside the response, never in the HTTP handler, so its approvals apply to them and they cannot outlive it and its background jobs.
- [Background scripts](../tools/background-scripts.md) use their own capability instead of a grant, because they can outlive the response.

## Recovery

Grants and call receipts exist only in the memory of the MindRoom process that runs the turn.
When the response and its background jobs end, or the process dies, the grant stops working, queued calls and unsaved results are lost, and the effects of interrupted calls may be unknown.
The grant also expires after 24 hours, which bounds how long a leaked grant stays usable.

Only minimal mode has approvals to recover, because standard mode never offers approval-gated tools through the CLI:

- After a restart, an approval that is waiting on its posted card, or decided (`ready`) but not yet claimed, is recovered through the same stored continuation as a standard-mode approval.
- A wait that reaches the grant's expiry suspends the reply, and its approval is recovered the same way.
- If the response is stopped or fails while it waits, the approval fails with it.
- Once an approval is claimed, a crash never runs the call from that approval again, even if the tool had not started.
  Without a final answer, the turn is normally replayed with a fresh model call.
- Recovery never runs the saved Bash command that requested an approval, even when the approval was for that command itself.

Minimal mode otherwise keeps the ordinary policy for failed responses and automatic model resumption, so a fresh model call may repeat a call that already ran.
