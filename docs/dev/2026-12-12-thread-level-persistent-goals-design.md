# Thread-Level Persistent Goals (V1)

**Date:** 2026-12-12
**Status:** Approved

## Why a conversation owns the goal

A single-turn obligation is lost when PAUSE or Steer yields to a newer message, even when the next turn promises to carry on.
A scheduled check or background job also arrives as a different reply.
Keep one immutable objective per resolved thread (or room in room mode), owned by one requester and one agent or configured team.
A transient ad hoc team lacks a stable identity to wake later.
Other people, responders and delegated workers do not inherit the obligation.

Use the event journal rather than Matrix room state: a room-state write can fail on permissions, race another writer or outlive a Stop without a matching transactional update.
The goal ID protects a replacement against stale tools; the revision protects concurrent decisions about the same goal.
Binding a reply checks for an earlier Stop under the reply lock, in the same order as Stop itself.
An explicit Stop pauses the bound active or waiting goal in the reply transaction; superseding a reply for a source edit does not.

## User controls

- `/goal` inspects the conversation's slot without a model call.
- `/goal <task>` uses normal targeting to start work in a free or completed slot.
  An explicitly approved `start_goal` must win the same slot and cannot overwrite a concurrent start.
- `/goal pause` and `/goal clear` commit the change, Stop the open goal's bound reply and fence pending approval in one journal transaction, even during an owner reload.
  The requester and room or platform administrators can issue these controls.
- `/goal resume` addresses the saved owner and lets only the requester resume paused or waiting work with a fresh wake allowance.

Controls must match exactly; extra arguments and the reserved words `edit` and `done` get usage guidance rather than launching a task.
Regenerating the original `/goal <task>` after a Matrix edit replaces an active or waiting goal still bound to that reply with a fresh goal ID.
Otherwise, clear and start over to change an objective.
Neither follow-ups nor steers rewrite it.
Natural language remains conversation: no English phrase is a privileged cancellation command.

## Progress and recovery

The owner calls `complete_goal` with `achieved`, `partial` or `blocked`, `pause_goal` for a hard stop, or `wait_goal` to park without spending tokens.
Require `wait_goal` alone so a failed scheduling call cannot be batched with an unconditional wait.
Native receipts, not model prose, identify a fulfilled invocation after a restart.
Restore approval context only for an active goal still bound to that reply.
Headless goals and recovered pre-upgrade goals remain invocation-local.

A requester follow-up can continue active or waiting work; a `requester_only` wait accepts only a new ordinary turn from the requester to the goal owner, not an automated wake or approval.
In threads only, trusted scheduler fires with history, trigger wakes and job follow-ups for the same requester and owner can also continue it.
Exclude restricted tool-free turns, unrelated automation, health and summary origins, and room-wide timers.
Count each automatic wake once across replay; exceeding `defaults.max_automatic_wakes` (default 10) pauses until explicit resume.
A paused goal never wakes automatically.

Settle model-call and tool-step exhaustion, terminal failure and empty replies with the reply, not from a text continuation hook.
Two consecutive empty interactive replies or one empty automated reply pause the goal.
A clean steer or shutdown is not a failure.

Keep the system prefix stable: send instructions and the objective as ephemeral context after history, with the objective framed as untrusted task data.
Exclude these messages from runs, checkpoints and summary forks; use portable rather than native compaction on requests containing them.
Reconstruct them for authorized turns and approval resumes.
A read-only Matrix projection, chat progress controls and cumulative multi-turn budgets remain outside V1.
