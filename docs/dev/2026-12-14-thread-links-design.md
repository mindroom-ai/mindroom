# Linked threads (v2)

A thread can continue elsewhere without inheriting context or becoming a fork.
Chat and agent tools use the same [Matrix wire format](thread-links-v2.json).
A link is navigation, not authority to read, dispatch, or inherit context.

Two non-state `io.mindroom.thread.link` events with `v: 2` and `op: link` share a sender and a random 64-character lowercase hex ID.
Each relates to its own root with `m.reference` and specifies the opposite root with `peer_room_id` and `peer_thread_id`.
A pair requires a visible half at each of two distinct roots, with all unredacted halves for that sender and ID at each root pointing exclusively to the other.
An unredacted `op: unlink` at either root cancels that ID regardless of sender or visibility, and must not include peer selectors.
Readers ignore v1 markers.
Concurrent writers can leave several IDs for the same pair, which readers group as one link.
Unlink cancels the known active IDs for the pair, not any unobserved IDs.
The only allowed transport fields are push suppression and the delivery boundary's inherited denials stamp, not requester attribution.

Quiet markers require the serving homeservers to run Tuwunel `v2.1.0-mindroom.16` or later.
Older Tuwunel builds may clear unread counts, and other homeservers may notify.
Upgrade Tuwunel first, then deploy the Chat reader before the backend writer.

Agents can list, link, and unlink pairs.
A fresh successful `matrix_message` send from a real thread to a distinct real thread, including a newly sent root, uses the same pair writer.
Same-thread replies, room-timeline sends, edits, reactions, and failed sends do not create links.
A keyed send replay does not create links or repair missing halves.
Pairing is bounded and best-effort; it runs after delivery and outside the keyed-send lock so marker I/O cannot block another send's receipt.
Fork history and pasted links do not create links.

Agent operations require policy scope, known encryption state, and a snapshot showing both the agent and the original human requester currently joined to both rooms.
V2 link markers intentionally store raw peer room and thread root IDs, not conversation text or room names.
Encrypted rooms use the same V2 payload inside `m.room.encrypted`, with `m.relates_to` and push suppression on the envelope.
The requester’s Matrix history visibility governs which roots and markers an agent can use as evidence, even for same-room links.
As in Chat, linking does not require those who can read a marker to have access to the other room, so readers can learn its IDs without gaining access to its content.
Cross-room forks retain their audience rules because they carry conversation context, not just IDs.
Before creating a pair, verify that nio can write in both rooms so a stale encryption cache does not leave a lone half.
If a snapshot reports encryption but nio has not synced it, the write fails rather than sending plaintext.
There is no atomic guard against unseen membership, encryption, or history policy changes between the snapshot and marker writes.
An unlink at either end suffices; write it at both when the counterpart has marker capacity.
Readers use root relations rather than scanning room history, so verification does not depend on which rooms are cached.
In encrypted rooms, the reader scans the newest 300 references, matching the Chat window, and counts only readable link markers toward the 100-marker capacity limit.
Older markers outside that window are not listed, and unrelated references inside it do not consume marker capacity.
Wire and decrypted relations must agree, and legacy plaintext markers in the window still count.
Undecryptable markers are skipped, and an undecryptable root cannot be verified.
An unverified focus is an error, and peers that cannot be verified are omitted from unfiltered lists.
Unencrypted rooms retain the typed query and fail closed at 100 returned relations.
In either room type, a new agent link reserves its own marker and one future unlink per outstanding local ID, including incomplete halves.
This protects sequential agent writes without an index or persistent state; concurrent or external writes can exhaust the bound.
