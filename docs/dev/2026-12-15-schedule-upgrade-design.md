# Upgrade pending schedules on room restore

This supersedes the decision to keep updating old tasks in place in [reusable schedule slots](2026-12-14-schedule-slots-design.md).
An old recurring task might never finish. Waiting for it to drain would make every release a writer of both formats.
Instead, upgrade pending tasks when the scheduler first restores each room, including rooms joined after startup.
No operator command, history replay, homeserver extension or local storage stamp can stand in for inspecting that room's current state.
Leave settled history alone. Emptying a Matrix state key retires its content, not the physical key.

## One execution, one writable address

- The bridge recognizes trusted pending `com.mindroom.scheduled.task` events. The room snapshot nominates candidates; a fresh full event at the original address establishes authorship and the payload. Never infer a sender from content, transfer a workflow across rooms or turn redacted or unusable input into runnable work.
- Derive one normal `s1_<slot>_<generation>` from the room and original key, using domain-separated collision-resistant hashing and the existing token widths. Random allocation on each retry could make one task run twice. The destination is a normal reusable slot, not a new event type or a permanent lookup table.
- Keep the original execution identity for already-issued approvals, embedded call instructions, recurring checkpoints and delivery deduplication. Do not change the workflow serialization to encode a storage move. Do not reissue approvals or reset a prepared occurrence. Saved task handles can resolve to the exact migrated generation, never to a later occupant of the physical slot. Prepared recurring deliveries can be reused only with the same homeserver, Matrix sender and device. The bridge does not move or retry a prepared delivery across accounts; this is an existing checkpoint limitation.
- Preserve the stored owner, using the original managed sender when absent. For router-owned work, resolve the heir from membership, positive room retention, power and mentions before committing the move. A joined responder with a registered bot can be elected before it starts, even while awaiting startup repair, if its room lifecycle already proves retention. Delegated runner admission still requires a live owner. Do not substitute the steward as owner. Without an eligible heir, leave the source for a later restore. Ordinary owner removal, overdue handling and creator membership checks still apply.

## Interruption and retirement

Matrix cannot atomically move two state keys.
Use the scheduler's existing physical-address exclusion and one deployment per managed bot.
Serialize competing restores with normal mutations.
Publish the slot before retiring the source: clearing first risks losing a schedule or hiding it when new-type writes are refused.
Never write to a destination unless it is provably missing.
After an interrupted move, a matching trusted generation wins over the source, including edits, cancellations and completion.
An explicit cancellation of a usable unresolved source can publish a cancelled slot when the exact destination is absent, under the same slot lock.
It preserves the original owner and execution identity, withdraws any bound approval, and writes no pending state or legacy state.
The cancelled slot masks the source immediately, and a later restore retires the source without starting a runner.
An explicit cancellation by old key (including bulk cancellation) can also retire a trusted pending source whose workflow cannot be used.
With both address locks held and the slot provably absent, withdraw approval by the old key, then recheck the destination and the exact old event before writing empty source content.
A source known to belong to another room is not eligible.
This creates no slot or cancellation history; another cancellation by the same key returns not found (HTTP 404).
A different occupant is not free space.
Never reconstruct pending work over it.
Publication uses the Matrix client’s configured retries for explicit rate-limit refusals.
After an ambiguous outcome, the same recovery does not issue another application-level PUT; it verifies the destination with bounded reads even if the acknowledgement was lost.
A later restore can publish if the destination is still provably missing.
Release the destination lock before runner admission.
Best-effort retirement uses the old key’s lock and a fresh trusted read, without nio retries.
For a disconnected pooled connection, aiohttp can reconnect and retry the identical state request while the operation still holds its address lock.
That is not an exactly-once guarantee on the wire.
It must not delay the committed runner or other candidates in the room.
Do not clear an unrelated or changed event.

Normal slot restore, including slots with a legacy ID, admits only the restoring bot's own work, apart from removed-owner settlement.
A recovery batch is one owned task, off the setup path. It reads rooms serially and admits each room's native slots before admitting concurrent legacy conversions into that same batch. Rooms outside the configured join pass recover only if cleanup positively keeps them from the existing inventory. Reported joins use the same recovery path with their exact journal epoch. Cleanup recovery pins any known room epoch before the state read and carries it through conversion. The original event must still match after an awaited heir lookup, and after verified publication and a live owner's retention check before delegation. A stale or missing membership journal entry is not proof of retention: a successful leave can precede journal admission.
While the exact legacy source is still current, the bridge can admit the verified slot for a different live owner that is joined and positively retained; otherwise it leaves the slot pending for its owner.
If the source was retired after the owner's join snapshot, the owner can still recover the matching slot through the normal admission rule.
A due schedule waits for the sending owner's required room state before approval, hooks, or delivery.
Sliding Sync requests a subscription for missing state and waits for the sender's initial room state even in a plaintext room, so the trigger is not classified as initial history by the sender.
Classic keeps its existing uncached delivery path.
A selected cron occurrence stays due during the wait unless the pending task changes.
Ordinary slot writes prefer the cached steward; without one, only the exact calling client's running bot may write, subject to Matrix permissions.
Conversion uses the restoring client's authenticated room snapshot, not another bot's cache: both reader and writer must be joined, not invited, in that exact room, and the writer must be a live, unfenced, persisted managed account on the same homeserver with power for the exact state type.
Rank the eligible writers like stewards and track the one borrowed client for the write; a refused write never switches accounts.
For a later write to a migrated slot, read the exact room's current membership and power once through the caller, since a Sliding cache need not include the state that proves write power.
For migrated removal settlement, the departing owner reads the room and the same election may include the exact still-running bots and clients in the successfully prepared removal batch despite their fences.
Those candidates must still pass the same identity, homeserver, room membership, and power checks as other writers.
This lets a low-power late joiner run a migrated schedule even when the higher-power writer never syncs that room into its cache.

Only slots are runnable. The remaining old event during an interrupted handoff must not become a second editable or executable task. Failure to read or write one candidate must not suppress independent jobs. Report blocked upgrades and retry on room recovery. A bot restoring before its writer is ready must not permanently strand a job that another restoring bot can upgrade. Never wait for first sync inside a callback needed to complete first sync. Legacy conversion stays off the join path; process shutdown cancels and joins the queued batches, including their room reads, settlement work, and legacy source tasks before stopping the approval runtime or the bots.

During the bridge, lists, thread workflow facts and todo-poke suppression use the same single room snapshot of both event types as before the upgrade.
A usable trusted source with no verified matching slot is visible as pending work, not as a second runnable or editable task.
Ordinary lists need only parse settlements that could mask a pending source.

Keep the old-state converter isolated beside scheduling. See the [Matrix room-state retirement checklist](../architecture/migrations.md#matrix-room-state) for when and what to remove. Do not roll back to a scheduler that treats a partially moved pair as two live schedules.

## Evidence required

Exercise mixed rooms, concurrent restores, a failed write on each side of the handoff, restart after an edit or settlement, subsequent reuse, refused or forged state, router and steward ownership, old handles, a real approval binding and a checkpoint. On an isolated homeserver, verify automatic upgrade, another cold start, bot reload, cancellation and a single delivery. No changes to existing installations are part of the test.
