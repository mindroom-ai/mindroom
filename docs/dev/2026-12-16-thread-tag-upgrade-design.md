# Upgrade Matrix thread tags without resolving threads again

A room used to hold all tags on one thread in a single `com.mindroom.thread.tags` state event keyed by the root ID. Today a tag has its own key, the compact JSON pair `[root,tag]`. This prevents unrelated tag edits from overwriting one another. Chat and the workflow view can still display the old map, but canonical-only tools cannot see it. Waiting for someone to touch every old thread is not an upgrade strategy.

## One writer, one format

Use the backend's existing admitted-room recovery, including retained rooms outside the initial sync window and joins after startup. A person running Chat is not a proxy for everyone who has tagged a room. An automatic browser rewrite would attribute other people's tags to the viewer. No new client write path, manual command, local completion stamp or second tag store is needed. The migration must not hold up normal room readiness while rewriting historical rooms.

Only republish native records when the Matrix sender can vouch for the setter: a self-attributed author or a verified managed writer. A name prefix alone does not grant that authority. Require a persisted, joined publisher with permission to write state and a same-homeserver agent name that Chat trusts for the entire joined or invited audience.
An aggregate writer can carry another person’s tag without authority to republish it. An existing valid canonical record or tombstone can cover it; a missing pair stays unpublished and keeps the aggregate in place while eligible siblings import.
Custom-name-only and federated audiences are not assumed to share the same attribution or clock trust.
Conversion supports only rooms observed by one MindRoom deployment, including deployments with pending watches.
In the existing room authority reads, refuse to write if joined or invited generated accounts, a router binding, a roster, or self-keyed service state suggest another deployment.
These are vetoes, not proof of identity or proof that the room has only one deployment. A passive custom-name watcher may leave no room state, absent bots' local stores are not visible, and another deployment can join later.
Verify this deployment boundary before rollout, just as old aggregate writers must be retired first. Do not publish old content into a wider history window: require shared history with proof that the source is covered. An explicit shared policy must be strictly older than the legacy event, with both clocks from the same homeserver.
Without a policy key, authoritative state must establish default shared history from creation.
Leave unsupported payloads, ambiguous addresses and inaccessible rooms intact; skip logs carry reasons, not old tag contents. In particular, do not turn an old `snoozed` label into a scheduled wake; native snooze writers already use per-tag state. A plain old `snoozed` label allows siblings to import, but holds the aggregate until valid native state or a tombstone covers the label. When the destination is absent, report `legacy_snooze_no_destination`.

Even a due or overdue native snooze can still wake, and importing an aggregate-only resolution would suppress its wake or its deferred message retry.
Defer only that missing resolution when the room snapshot and a fresh key read under the mutation lock cannot exclude a native snooze, including ambiguous keys, contradictory reads and removals within the snooze runtime’s stale delivery horizon.
Let unrelated tags import; keep the aggregate until a later recovery establishes coverage for every key.

An occupied canonical key is never free. Existing edits, `{}` removals and draft-reopen removals take precedence regardless of timestamps. Under the existing per-thread mutation lock, check current state before writing a missing pair. Only a confirmed not-found response means absent. Preserve the original setter, date (including millisecond dates), note and data. Check the history policy and the joined or invited audience again for each missing tag: a previous write can outlast a policy change or a federated invite.
Disable nio retries for publication and retirement so nio does not blindly overwrite an intervening edit.
This does not prevent transport-level retries or fence concurrent remote edits.
An explicit rate-limit refusal pauses outside the thread lock and rechecks the source, destinations, room authority, watches and snooze before trying again. Use the Matrix client’s per-source retry budget; if it is exhausted or the wait is unusable, stop the pass. An uncertain write is left for ordinary recovery, not retried after a pause.
Verify canonical coverage before clearing an unchanged source to `{}`. A refused read, failed write, interruption or unverifiable result leaves the source recoverable; the next pass fills only remaining gaps. A matching original timestamp alone is not coverage: a newer aggregate event may have changed the payload within the same millisecond.
Before trusting tag point reads, verify `format=event` against the immutable room creation event from authoritative state.
Matrix has no conditional state PUT. Retire old writers first; a concurrent remote edit between the last read and the write is not fenced. Clearing content does not remove a state key or promise a smaller room.

## An import is not an action

A new Matrix event necessarily has a new server timestamp. Chat uses this clock, not `set_at`, to decide whether news arrived after resolution and which captures were recently resolved. A trusted republication may therefore carry **`io.mindroom.original_ts`**, the original event's server time in integer milliseconds, at the top level of an otherwise ordinary per-tag event’s `content`. Never derive it from the claimed tag date. Only use a valid nonnegative integer no later than the publishing event, from a trusted sender. Ordinary edits do not carry it forward. This is canonical event provenance: it requires no lookup of the old state key. Ship the Chat interpretation before enabling writes.

Only ordinary live and restored trigger processing owns checkpoints and genuine transitions. Authenticated imports are not new additions; the normal observer suppresses them as a backstop for watches registered while a conversion is in flight. A user-supplied stamp cannot suppress automation.

Once legacy state is found, read the room's enabled, unexpired thread-tag watches for both transitions, even with delivery disabled. Defer publication only for missing watched pairs (`watched_thread_tag`); existing canonical records and tombstones can still cover the old map, and unrelated tags and threads proceed. An unreadable watch inventory blocks conversion.
Ordinary room recovery retries after a watch expires, is disabled, or fires and disables itself. A permanently enabled watch on a still-missing canonical pair can keep that map indefinitely. This point-in-time check does not lock out new or re-enabled watches or concurrent Matrix edits; roll out during a quiet period in rooms with one observing deployment.

## Verification and retirement

Test mixed old and new state, both removal forms, impersonation, restricted history, unreadable state, partial writes, restart, live joins and later genuine trigger transitions. Check the same thread's resolution time and subsequent activity before and after conversion. Run a disposable homeserver through restart and reload; verify a second pass makes no changes.

After supported installations have run the bridge, audit for nonempty old maps. Separately account for watched missing pairs, snooze exclusions, unsupported payloads or audiences, inaccessible and Chat-only rooms; none count as converted. After the audit and once no bridge writes are in flight, remove the converter, its room-recovery wiring and full-state snapshot callback, the read-only watch query, import-specific trigger suppression, old-map readers in the backend, Chat and Watch, and the manual script. Canonical timestamps continue to stand alone. Retiring readers is independent of retaining immutable event history.
