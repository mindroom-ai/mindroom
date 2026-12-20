# Workflow session forks

A fork branches the conversation, not the execution environment.
A transcript of answers would lose evidence the assistant never repeated, including tool results and their provider call IDs.
Continuing the source child would instead share its mutable history, approvals, peer address, and session state.

Use the ordinary session node so registration, replay, admission, and later `ask()` calls keep the same lifecycle and budget owner.
A fork's replay identity includes its source session and the exact keys, digests, and generations of its settled turn prefix; its wire proof still describes only what the script sent.
Keep the ordered child replay row identities and message fingerprints at settlement, including correction runs, rather than recording another copy of conversation content at registration or looking up the source's latest child on launch.
Seed a fresh, currently authorized child with completed message-only runs so normal replay honors run boundaries and history limits without migrating usage, permissions, working files, or executable tool state.

Forks need a consecutive prefix of successful turns with verifiable completed replay rows.
A removed row, a compacted source session, a pruned tool result in the cut, unpaired tool messages, or media that depends on an external file or URL prevents faithful seeding.
Ordinary sessions whose earlier exchanges were rebuilt as a transcript also cannot be forked across that boundary, since the original typed exchange is no longer in their active conversation.
Verify both the original cut and seeded rows when nesting or rebuilding a branch, because pruning in one replay view does not remove content from another.
A file-backed tool result can replay its stored receipt, not the referenced bytes, which may be inaccessible from the new sandbox.
Pin the requested model, budget fallback, and effective compaction model with their fallback chains because an unchanged alias does not imply an unchanged destination.
Apply that pin before executing new or resumed branch work and when compaction selects a route from reloaded config, not when reading a retained outcome.
This check is conservative: a changed execution policy or missing evidence fails closed rather than granting a branch broader access or recovering older content from an audit archive.
No provider cache reuse is implied.
