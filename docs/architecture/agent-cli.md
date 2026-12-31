# Internal turn CLI

One response turn owns every `mindroom-agent` call its shell commands make, in [minimal mode](../tools/agent-cli.md) and [code mode](../tools/code-mode.md).
So a call has exactly that response's authority, and only a pending approval survives a crash.

## Ownership

- The CLI adds no execution boundary of its own: it runs in the agent's own shell, so the worker remains the only isolation described in the [security posture](security-posture.md).
- A command's only CLI authority is a grant that identifies one response turn, so no request can choose another requester, agent, worker scope, or credential owner.
- Discovery and new calls also need their Bash call to be still open, so a process a command left behind cannot start work after the model has moved on.
- Tool calls run inside the response, never in the HTTP handler, so its approvals apply to them and they cannot outlive it and its background jobs.
- [Background scripts](../tools/background-scripts.md) use their own capability instead of a grant, because they can outlive the response.

## Worker command streams during graceful restart

`mindroom-agent workers run` opts in with `?shutdown_drain=1` on the stream GET, so an old client never sees a new control and a new client can still use an old server.
Only the authenticated CLI listener may end a negotiated stream with the JSON string `"shutdown-drain"`; worker frames are JSON objects, and EOF alone carries no control meaning.
A drain hands the still-active call back to its existing owner without cancelling it or inventing a result, and it does not replace a known command exit, a pending transfer after exit, an explicit cancel, or a terminal receipt.
The CLI closes the stream and stops forwarding stdin, but waits for its shell process group to be stopped so Bash cannot run a continuation merely because the listener drained first.
Graceful signals still cancel normally before the CLI consumes the drain marker; the listener sending it is not a guarantee that the CLI received it.
From the moment the CLI consumes the marker for an active command, it ignores even repeated graceful signals, including while closing the stream, so a Bash `TERM` trap cannot resume the continuation before the owner force-kills the group.
A Bash window that handed off a stream cannot report a completion while waiting for its existing teardown, even if its shell already auto-backgrounded and its nested call has settled.
If the shell owner is lost, the CLI gives up with an unknown outcome after the existing output-unreachable bound, not the worker command's timeout.
The handoff releases a quiet stream, not a blocked connection or a failed remote stop, and does not change who owns teardown or any shutdown deadline.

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
