# Why graph memory is a plugin

Selecting a memory backend should not change how a reply is delivered or recovered.
The standard provider handoff already decides when to save and what redacted conversation to offer, and the standard memory tool already owns user actions.
A second ingestion queue would give one backend different delivery semantics and make every new reply path responsible for optional storage.
The tradeoff is best-effort learning from the current prompt, not a verified original event, an exactly-once write, or a promise to undo extraction after a redaction.

The historical knowledge graph is not a suitable source of memories because it can ingest old conversations, assistant responses and tools.
Sharing the engine instead of the data preserves its model policy, usage accounting and embedded database lifecycle without making history ingestion a prerequisite.
A physical graph per resolved scope matters because a Graphiti group is not an isolation boundary.

An extraction can produce zero or many facts and may invalidate them later, so it cannot serve as the receipt for an explicit save.
Explicit notes need stable identities independent of the graph's embedding generation, while learned facts need only one authoritative graph.
Editing or deleting a note must not mutate an independent fact solely because their text matches.
