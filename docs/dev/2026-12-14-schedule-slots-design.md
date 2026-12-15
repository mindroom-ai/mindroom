# Reusable Matrix schedule slots

> The [startup schedule bridge](2026-12-15-schedule-upgrade-design.md) supersedes the legacy in-place write and dual operational read described below.

## Decision

A completed task must not cost every new client a permanent room-state entry.
A pending task must survive a cold restart without replaying messages, even when it targets a room or a future thread.
Keep one state event per concurrent task and reuse its address after settlement.
An ordinary Matrix server already includes state changes in the timeline; there is no second publication to lose or permanent backend archive to maintain.
Retention, redaction and history visibility therefore govern which old results can be recovered.
The latest settlement can still occupy a slot until reuse; healthy slot counts follow the sum of per-owner peaks, not the number of tasks ever created.
Legacy, redacted and invalid keys are not reusable.

A shared pending map would couple unrelated edits, have no compare-and-swap and eventually exceed Matrix's event size limit.
Thread replies alone would require proving that no cancellation was missed before running a task.
Neither trade-off is necessary, nor do other thread features need to change storage.

## Wire contract and authority

- Existing `com.mindroom.scheduled.task` records keep their state key as task ID and are updated in place, including old recurring tasks.
- New records use `com.mindroom.scheduled.slot`, state key `v1:<slot>`, and `content.task_id` of `s1_<slot>_<generation>`.
  Each token is 16 URL-safe base64 characters from 12 independent random bytes, with no padding; parse by fixed widths since `_` is legal inside a token.
  The opaque ID is command-safe and locates one exact state event without a separate index.
  Only the full ID identifies a task; neither the slot key nor an earlier generation may address its replacement.
  Retain the existing workflow JSON, explicit owner, status, creation time and pending revision fields.
- Require the actual state-event sender to be a managed bot, not a sender inside content, and reject missing or mismatched slot identities.
  For slots require an explicit owner, a recognized status, a matching workflow room and a revision on pending records.
  The owning bot and the room steward that publishes its state need not be the same account.
  Only reuse a valid, trusted `completed`, `cancelled` or `failed` slot belonging to the same owner in this room.
  Unrelated installations draw independent random addresses and do not reuse one another's slots.
  As with existing task execution, each managed bot account belongs to one running deployment; Matrix does not arbitrate two independent schedulers operating the same bot credentials.
  This does not change the worker or file authority described in [the security model](../architecture/security-posture.md).

## Recovery and publication

Discover candidates from current slot state only, not history.
Serialize claims and mutations across the runtime, API and agents by physical address, not generation.
Recheck the candidate under that lock before reuse and hold it through publication, including approval reservation when applicable.
A concurrent winner forces the loser to try the remaining reusable slots before drawing a fresh address; a read error is not evidence of a free slot.
On every subsequent read, including cancellation, bulk operations, the first finalization and delayed retries, check the trusted occupant against the requested ID.
A stale revision must not overwrite an edit, and an old runner must never take over its successor.
Keep cancellation's approval withdrawal before publication, and bind approvals, runners, checkpoints and transaction IDs to the logical ID.

Recovery and ordinary lists read both current types, never timeline history.
Only `GET /api/schedules?include_cancelled=true` additionally walks backward through type-filtered Matrix messages for retained slot settlements.
Use current state for pending work, deduplicate settlements by logical ID, and never reconstruct pending work from a historical version.
Do not use `unsigned.prev_content` as evidence.
Follow advancing pagination tokens even across empty filtered pages, stop at exhaustion, and surface read failures or pagination loops through the existing unreadable-room contract.

## Delivery and proof

Ship the dual reader in Chat first, then upgrade each scheduler as a unit before it creates slots.
A distinct event type prevents an old runtime from executing a slot under its physical key; it also means an old reader cannot see new tasks.
Do not downgrade to a legacy-only scheduler with pending slots.
If a room explicitly grants schedule-specific write power, grant it for the new type too; ordinary state power still works.
No copying pending jobs, rewriting old rooms, excluding legacy state from sync or changing the homeserver.
Old keys remain a fixed cost.

Test independent creators, stale writes after reuse, mixed-format restart, untrusted senders, pre-approved calls and recurring execution.
Check historical pagination, retention gaps and the absence of history traffic on the normal path.
Verify Chat lists, indicators, saved sync and cancellation against replacement of a slot, without a backend read.
