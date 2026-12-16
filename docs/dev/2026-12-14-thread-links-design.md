# Linked threads (v1)

A thread can continue elsewhere without inheriting context or becoming a fork.
Chat and agent tools use the same [Matrix wire format](thread-links-v1.json).
A link is navigation, not authority to read, dispatch, or inherit context.

Two non-state `io.mindroom.thread.link` events with `v: 1` and `op: link`
share a sender and a random 64-character lowercase hex ID. Each has an
`m.reference` to its own local thread root, with no foreign selectors.
Exactly two distinct endpoints form a pair; an incomplete write does not.
An `op: unlink` with the same ID on either endpoint suppresses that pair.
Markers are silent and do not add to unread counts.
The only allowed transport fields are push suppression and the delivery boundary's inherited denials stamp, not requester attribution.

Agents can list, link, and unlink pairs. A successful `matrix_message` send
from a real thread to a distinct real thread, including a newly sent root,
uses the same pair writer. Same-thread replies, room-timeline sends, edits,
reactions, failed sends, and keyed replays do not create links.
Pairing is bounded and best-effort; it runs after delivery and outside the keyed-send lock so marker I/O cannot block another send's receipt.
Fork history and pasted links do not create links.

Agent operations use bounded marker-only reads and require clear rooms,
policy scope, and history visibility for the requester and the whole output
audience. Withhold inaccessible roots and markers, report partial coverage,
and mirror an unlink only when its destination can read the original marker.
An incomplete Sliding Sync roster cannot rule out a room during discovery; live history and audience checks still govern disclosure.
Room pagination counts only rooms verified for the requester and the output audience, never the bot's raw room inventory.
There is no link index or additional persisted workflow state.
