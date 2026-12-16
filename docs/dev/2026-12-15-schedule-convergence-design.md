# Upgrade pending Matrix schedules on room restore

This supersedes the decision to leave recurring work on dedicated state keys in [the slot design](2026-12-14-schedule-slots-design.md).
A recurring schedule might never finish, so waiting for old tasks to drain is not an upgrade strategy.
Use the existing startup and joined-room recovery passes, including rooms kept outside the initial sync window.
A local upgrade stamp cannot certify that every remote room was accessible.

## One publication commits the move

For a trusted pending `com.mindroom.scheduled.task` with key `L`, derive exactly one `com.mindroom.scheduled.slot` generation `S`.
Use SHA-256 of the UTF-8 bytes of Python's default `json.dumps(["mindroom.schedule.upgrade.v1", room_id, L])`; encode the first and second 12-byte chunks separately as unpadded URL-safe base64 to form the two tokens in `s1_<slot>_<generation>`.
This is the pair Chat already recognizes.
Publish the full workflow, owner, pending revision and `legacy_id: L` at that address before clearing the old content to `{}`.
An empty event is not a free slot; only a confirmed missing address is free.
Neither this cleanup nor an ordinary retry is a cancellation.

- Before publication the original is the only task. An unrelated occupant never authorizes a write and must not prevent cancelling the original.
- After publication the exact trusted pair represents one task, even if cleanup failed, the slot was edited, or the slot is already terminal. Project the pair before filtering by status or thread. Retry cleanup, not publication.
- Serialize conversion and mutations on the same physical lock. Recheck current state, not just a startup snapshot.
- Restore one logical runner even if a move failed or could not be observed, but never elect from the room scan. After a failed preflight, read the current pair once for restore only, preferring a trusted slot over the source. Leave still-unreadable state pending.
- A legacy runner resolves its exact paired slot before delivery and settlement; a slot runner needs only its slot. Do not retry an uncertain PUT or retire the source without observing the trusted pair.
- Never reuse a migrated slot while the old pending source could resurface. A later generation does not inherit the old handle, workflow, or execution identity.

Matrix has no compare-and-swap across keys.
Upgrade a deployment as a unit, without another scheduler using its accounts, and do not downgrade to a writer unaware of this pairing.
As with ordinary Matrix writes, a PUT still in flight after a transport failure cannot be fenced against a subsequent edit or cancellation.
Historical settlements remain subject to normal Matrix retention; neither startup nor retry replays history.

## Move storage, not side effects

The generation identifies the new record for lists, edits and cancellation.
The original identifier is the execution identity of that generation alone, validated against its room and full generation, not an arbitrary alias supplied by a writer.
Keep it on the slot through rewrites so a restart needs no old Matrix content to recover a recurring cursor, a prepared delivery, or a scheduled approval.
Changing a task ID can bypass homeserver transaction deduplication; copying a timer cursor alone cannot move transaction memory or an approval already bound to a message.
Do not move a prepared delivery between accounts or devices.

Reuse the existing room admission, owner lifecycle, state writer and runners.
A writer is not necessarily an executor.
A validated inline join is positive evidence for that bot; reported joins still require retention and the current journal epoch.
The restore scan supplies the legacy address and expected owner only. Under their shared lock the exact paired generation wins; otherwise elect and restore from the current pending source, including an edit that won the lock first.
Register its runner after admission and before publishing; its first state read waits for the same lock and follows any observed pair.
A shutdown or membership change can revoke cleanup permission without hiding an already-admitted task from removal settlement.
Only commit router succession to an eligible live agent or team with positive retention evidence and a completed first sync.
An unsynced heir can wait on the legacy source; a later restore can replace that never-used runner if the room now elects a different, ready heir.
For cron and due one-shots, wait for the original room election's first candidate without starting a fallback; its account may own an unacknowledged delivery.
Only future one-shots may skip an unavailable candidate. Changes to membership or send power can still change the historical election; the bridge does not search for or move old delivery state.
An unavailable writer, ambiguous read or unresolved owner must not discard the only copy.
Do not republish on a subsequent restore while the source-address runner is active; it follows the current address until it ends or a cold restore reads the schedule again.

## Removal condition

Audit current accessible room state for outstanding trusted pending sources, including failed cleanup, and account separately for inaccessible rooms before raising the upgrade floor.
Then remove the converter, old-address mutations and redirection, pair suppression and temporary reuse guard together.
An upgraded schedule needs only its slot and ordinary execution storage, including its stable execution identity; it does not require a second scheduler, a checkpoint migration, or a lookup of its former source.
The read-only display of historical events is independent of that cut.
