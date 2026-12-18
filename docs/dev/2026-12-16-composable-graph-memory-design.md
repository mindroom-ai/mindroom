# Compose knowledge graph and writable memory for automatic recall

An agent can already search its knowledge graph explicitly, but a normal prompt recalls only its configured memory provider.
Let operators add graph evidence to that same pre-turn retrieval without making the graph another memory writer.

## Configuration and scope

`memory.backend` and `agents.<name>.memory_backend` select exactly one existing writer, or `none`.
The separate ordered `memory.recall` and `agents.<name>.memory_recall` lists select automatic readers: for example `backend: file` with `recall: [file, knowledge_graph]`, or `backend: none` with `recall: [knowledge_graph]`.
An explicit list includes the selected built-in writer if one exists; it cannot name unrelated storage, repeat sources, or compose with a plugin writer.
An omitted list retains ordinary writer recall unless it inherits an explicit list; a writer override resets inherited recall to its own default unless a list is supplied at the same level, including personal-agent templates and per-user overrides.
The writer remains the only backend visible to teams, CRUD, extraction, auto-flush, transcript storage and workers.
An explicit graph reader requires the existing effective `knowledge_graph: true` and a configured graph model, not an implicit change to graph ingestion or the edit switch.

Automatic graph recall is a primary-process operation on standard, unrestricted agent turns, authorized against the offered graph search tool, call restrictions, plugin tool hooks, and approval policy before searching.
Use the same requester identity and AI destination policy as explicit search.
A private graph has no shared fallback; a shared graph is readable by everyone who can use its agent and must not hold evidence that those users should not see.
Do not project recall into runners or add access to personas, teams, or narrowed turns.
The graph remains evidence, not editable memory IDs; both existing explicit graph lookup routes and graph editing policy stay independent.
Do not transport plugin memory into this path or extend the plugin API.

## Retrieval and cost

Pool bounded candidates in one selection, round-robin by configured source order without comparing provider scores.
A normalized duplicate keeps its first interleaved slot and every applicable source attribution; prefer scoped evidence text so a plain duplicate cannot hide its provenance.
Select at most five entries within the file recall token budget; an opted-in turn can make one reranker pass on the pool, under its existing policy and deadline, rather than running a file reranker first.
Graph search gets the same short latency budget and supplies current facts with their provenance; superseded facts remain available through explicit lookup.
File entrypoint framing and caching remain separate from retrieval, and a graph outage must not erase the writer's recall or its degradation signal.
Automatic scoped evidence is turn-local model input.
A paused run keeps the selected block for its own continuation only if every source still authorizes its original scope.
An unknown, changed or denied scope invalidates the mixed block, including any native compaction output that depended on it.
Only rendered contributions add source exposure; the graph owner uses that exposure for its stricter ingestion policy.
Finished runs do not store the raw evidence or replay it into later turns. Once a turn supplies graph facts to the model, subsequent attempts of that turn stay marked across approvals, goal activation, model switches, and empty replies, even if they recall no new facts.
Ingestion keeps only human statements and independent document hits from `search_knowledge_base`, excluding its graph and semantic file-memory hits. Hidden continuation notices are visible to the model, not evidence of what the human said.
Generic tool results can repeat model input (for example a `todo` receipt repeats its title), so they are not evidence on those turns. Keep the document source and tool name, not model-authored arguments or their digests. Preserve original cursor offsets across excluded items; tool use and ingestion of turns that did not see graph facts are unchanged.
Ingestion takes replies only from their original stored turns; copies of the agent's own posts in later thread context are not observations, regardless of the current recall setting or which original turns are available.
The embedded API binds the same lazy graph store before serving detached turns, without starting ingestion before Matrix startup maintenance.
Do not add a graph database lifecycle, indexing path, or enterprise access layer.

## Verification

Pin list and writer validation, override round-tripping, worker projection, and writer-only team/CRUD routing.
A third test-only reader must use the same selection, prompt and replay paths without provider-specific host logic.
Exercise normal prompt assembly, same-requester private scope, restricted and non-opted-in turns, one pooled send, deterministic fallback, timeouts, and evidence exclusion from stored history.
Run related memory, graph, policy, prompt and reload suites and repository gates on an AC-powered remote Mac; live verification belongs to an isolated throwaway deployment, separately from this implementation.
