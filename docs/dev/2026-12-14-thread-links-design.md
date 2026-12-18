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

Agent operations require policy scope and a snapshot showing both rooms unencrypted and the original human requester joined to both.
The history checks use that snapshot for the requester and the whole output audience, including managed agents.
Because each half names the opposite root, a link write requires both audiences to be able to read both roots.
New cross-room pairs require `invited` or `joined` history visibility in both rooms at write time.
With `shared` history, a later join to just one room could otherwise expose the private peer selectors from the raw event even when the tool withholds the link.
Managed room creation keeps the Matrix `shared` default because changing it for links would also change history access for unrelated room activity.
There is no atomic guard against membership, encryption, or history policy changes between the snapshot and marker writes.
Mirror an unlink only when its destination can read the original marker.
Readers use root relations rather than scanning recent room history, so verification does not depend on which rooms are cached or how old a marker is.
An unverified focus is an error, and peers that cannot be verified are omitted from unfiltered lists.
Verification fails closed at 100 raw marker relations; a new agent link reserves its own marker and one future unlink per outstanding local ID, including incomplete halves.
This protects sequential agent writes without an index or persistent state; concurrent or external writes can exhaust the bound.
