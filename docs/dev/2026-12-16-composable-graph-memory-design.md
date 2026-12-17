# Compose knowledge graph and writable memory for automatic recall

An agent can already search its knowledge graph explicitly, but a normal prompt recalls only its configured memory provider.
Let operators add graph evidence to that same pre-turn retrieval without making the graph another memory writer.

## Configuration and scope

`memory.backend` and `agents.<name>.memory_backend` accept three canonical selectors: `knowledge_graph`, `file+knowledge_graph`, and `mem0+knowledge_graph`.
A single enum value is an atomic override (including for personal-agent templates and users), keeps the existing dashboard control and worker projection scalar, and makes duplicate sources, two writers, and plugin combinations unrepresentable.
The selectors resolve to no writer, File, and Mem0 respectively; team resolution and memory CRUD, extraction, auto-flush, and transcript routing still see only the writer.
A graph selector requires the existing effective `knowledge_graph: true` and a configured graph model, not an implicit change to graph ingestion or the edit switch.
Existing selectors, including `none`, do not opt in even when the graph tooling is enabled.

Automatic graph recall is a primary-process operation on standard, unrestricted agent turns, authorized against the offered graph search tool, call restrictions, plugin tool hooks, and approval policy before searching.
Use the same requester identity and AI destination policy as explicit search.
A private graph has no shared fallback; a shared graph is readable by everyone who can use its agent and must not hold evidence that those users should not see.
Do not project recall into runners or add access to personas, teams, or narrowed turns.
The graph remains evidence, not editable memory IDs; both existing explicit graph lookup routes and graph editing policy stay independent.
Do not transport plugin memory into this path or extend the plugin API.

## Retrieval and cost

Pool bounded writer and graph candidates once, using the providers' own within-source order, interleaving sources without comparing their scores. A normalized duplicate keeps its first interleaved slot and the graph hit's text and provenance.
Select at most five entries within the file recall token budget; an opted-in turn can make one reranker pass on the pool, under its existing policy and deadline, rather than running a file reranker first.
Graph search gets the same short latency budget and supplies current facts with their provenance; superseded facts remain available through explicit lookup.
File entrypoint framing and caching remain separate from retrieval, and a graph outage must not erase the writer's recall or its degradation signal.
Automatic graph evidence is turn-local model input. A paused run saves the selected pool only for its own continuation, which keeps it in place after rechecking graph access and scope.
Finished runs do not store the raw evidence or replay it into later turns. Once a turn supplies graph facts to the model, subsequent attempts of that turn stay marked across approvals, goal activation, model switches, and empty replies, even if they recall no new facts.
Ingestion keeps only human statements and independent document hits from `search_knowledge_base`, excluding its graph and semantic file-memory hits. Hidden continuation notices are visible to the model, not evidence of what the human said.
Generic tool results can repeat model input (for example a `todo` receipt repeats its title), so they are not evidence on those turns. Keep the document source and tool name, not model-authored arguments or their digests. Preserve original cursor offsets across excluded items; tool use and ingestion of turns that did not see graph facts are unchanged.
Ingestion takes replies only from their original stored turns; copies of the agent's own posts in later thread context are not observations, regardless of the current recall setting or which original turns are available.
The embedded API binds the same lazy graph store before serving detached turns, without starting ingestion before Matrix startup maintenance.
Do not add a graph database lifecycle, indexing path, or enterprise access layer.

## Verification

Pin selector validation, overrides and round-tripping, worker projection, and writer-only team/CRUD routing.
Exercise normal prompt assembly, same-requester private scope, restricted and non-opted-in turns, one pooled send, deterministic fallback, timeouts, and evidence exclusion from stored history.
Run related memory, graph, policy, prompt and reload suites and repository gates on an AC-powered remote Mac; live verification belongs to an isolated throwaway deployment, separately from this implementation.
