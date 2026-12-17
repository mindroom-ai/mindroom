# Linked threads (v1)

A thread can continue elsewhere without inheriting context or becoming a fork.
Chat and agent tools use the same [Matrix wire format](thread-links-v1.json).
A link is navigation, not authority to read, dispatch, or inherit context.

Two non-state `io.mindroom.thread.link` events with `v: 1` and `op: link` share a sender and a random 64-character lowercase hex ID.
Each has an `m.reference` to its own local thread root, with no foreign selectors.
Readers recognize a pair only when the observed markers for a sender and ID identify exactly two distinct endpoints.
One observed half is insufficient, and the check cannot rule out writers reusing the ID outside the observed evidence.
An `op: unlink` with the same ID at either endpoint cancels that ID.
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

Agent operations require policy scope and a snapshot showing both rooms unencrypted and the original human requester joined to both.
The history checks use that snapshot for the requester and the whole output audience, including managed agents.
There is no atomic guard against membership or encryption changes between the snapshot and marker writes.
Mirror an unlink only when its destination can read the original marker.
As in Chat, discovery is partial: one recent marker page per room, in the local room and at most eight other joined candidates, without room continuation or inventory hints.
An incomplete Sliding Sync roster cannot rule out a candidate; failed checks are not backfilled, and live history and audience checks govern disclosure.
Known endpoints can be checked directly without discovery.
Root verification fails closed beyond 100 raw marker relations; a new agent link reserves its own marker and one future unlink per outstanding local ID, including incomplete halves.
This protects sequential agent writes without an index or persistent state; concurrent or external writes can exhaust the bound.
