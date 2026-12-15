# Linked threads (v1)

A thread may continue elsewhere without becoming a fork or inheriting its context.
Readers need the reason for the connection and the real message where it happened, not a copy of the other thread.
Chat and agent tools read the same Matrix evidence; no state migration, graph service, or backend dependency for Chat.

## Wire contract

The [shared fixture](thread-links-v1.json) contains complete invented Matrix event examples.
Endpoints are `(room_id, root_event_id)` and anchors are real readable events in those threads.
Resolve reply targets to their roots; ignore self, redacted, malformed, inaccessible, and unpaired evidence.

- **Local origin:** The actual new message's original content carries `io.mindroom.origin` with `v`, `thread_id`, and `event_id` in its own room.
  A root means a start, an `m.thread` reply means a send, and an exact unavailable source trigger falls back to the source root.
  Ordinary same-thread or room-timeline sends carry no origin.
- **Remote origin:** The actual message carries only `v` and a random 32-byte lowercase hex `id`.
  The same sender writes one local `io.mindroom.thread.link` marker with `op: origin`, that `id`, the source anchor `event_id`, and an `m.reference` to the source root.
  Resolve only a unique matching marker and message; omit the marker when policy does not permit delivery.
- **Manual:** Two non-state `io.mindroom.thread.link` events with `op: link` share a fresh random ID and a sender, but each references only its own root.
  Accept exactly two distinct endpoints for a sender and ID; an incomplete operation is not a link.
  An `op: unlink` with that ID on either participating root suppresses the manual link irrespective of order or marker sender.
  Unlink does not erase other evidence, even when several IDs describe the same pair.
- **Forks and references:** Reuse existing fork metadata and actual supported Matrix message/thread permalinks.
  Resolve references from effective edited content without quoted reply fallback; withhold stale indexed references when the live original advertises a newer replacement.
  The last deleted reference disappears without deleting other reasons for the connection.

There is no copied title, preview, room selector, or foreign ID/hash in the new metadata.
Read origin and fork data from originals, not edits; do not treat a link as authority to dispatch, read, or inherit context.
Custom events use normal Matrix delivery, with no state power-level requirement or bookkeeping messages.

## Backend boundaries

Follow `thread_tags` for runtime scope and catalog integration, and the history-window and fork-audience owners for authorization.
A friendlier error is not worth leaking whether a hidden counterpart exists.
Read bounded Matrix pages and relations, validate the requester and output audience before returning an endpoint or an anchor, and mark partial results instead of assuming complete room history.
Agent-side listing, linking, unlinking, and automatic origins all require clear rooms on both sides.
Matrix membership and server history establish neither the requester’s nor the audience’s access to historical Megolm keys, even if the bot has those keys.
Unknown or conflicting room state is not proof of a clear room.
Read link evidence from the wire without decrypting it, and omit references whose current revision would need a history repair.
Encrypted links remain available to Chat on devices that can decrypt both sides; the v1 wire format is unchanged.
Mirror an unlink only if the counterpart’s audience can read its prior marker as well as its root.
Scan a bounded batch of rooms per list call, with continuation for additional rooms and targeted verification of requested endpoints.
Within a turn, prioritize the last successful manual pair as a discovery hint; its evidence still comes from live Matrix reads.
No second persistent index or private-derived E2EE plaintext store.

Origin is best-effort and must not change keyed-send admission, v1 receipts, or retry authorization.
The 60-second keyed-send budget covers the ordinary claim and delivery, including its durable receipt.
Origin verification before delivery and marker publication after acknowledgement each have a separate, optional window of up to three seconds outside that budget.
Freeze the ordinary prepared payload for keyed sends, so optional link metadata neither consumes receipt capacity nor breaks strict v1 readers.
Use the origin-bearing envelope only on the first attempt, with the same Matrix transaction ID as any retry.
If the first send is unacknowledged, a retry can deliver or confirm the ordinary message without creating a link or repairing an unpaired origin.
Put origin metadata only on the event envelope if it fits without resizing the ordinary message; a long-message sidecar never carries it, and hydration preserves it only from the envelope.
Verify visibility of any existing destination root before attaching an origin.
Before publishing a source marker after first delivery, verify the destination root and the matching pairing ID on the actual delivered message, and inherit denials from that message as well as the current turn.

Verify all wire variants through the parsers, tool registration and operator approval, both ends of pairing and unlink, edit and redaction, denied room/audience/history cases, bounded coverage, and actual Matrix send/replay orchestration.
