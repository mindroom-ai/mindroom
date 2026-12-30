# Memory System

Memory lets agents remember facts, preferences, and context across conversations.
This page covers choosing a memory backend, configuring embeddings and extraction, file-based memory, and the `memory` tool.

| Backend | What it does | Use it when |
|---|---|---|
| `mem0` (default) | Vector memory: relevant memories are retrieved before each standard-mode reply and new ones are extracted automatically after each turn | You want hands-off semantic memory |
| `file` | Markdown files (`MEMORY.md` plus dated notes in `memory/`) that are the source of truth | You want memory you can read and edit, or an OpenClaw-style workspace |
| `none` | No memory through MindRoom's memory system | The agent should keep no memories |
| `plugin:<name>` | Recall, the `memory` tool, and optional conversation saves backed by an enabled [memory plugin](https://docs.mindroom.chat/plugins/#memory-backends) | You want the storage and access rules of a specific provider |

In standard mode, before each reply, the `mem0` and `file` backends add the three memories most relevant to the message to the prompt (in minimal mode, agents read memory files or call the `memory` tool on demand instead).
File memory in `semantic` [search mode](#searching-file-memory) adds up to five of the agent's own semantic matches instead: the closest match and any scored within 0.05 of it, at most 800 tokens together, so a closest match longer than that adds nothing; its teams' three best keyword matches follow, each only if it fits what is left of those 800 tokens, and until the semantic index is ready its own three best keyword matches are used.
With [`rerank`](#searching-file-memory), on by default with an `openai_decisions` or `typesafe` [`reranker`](https://docs.mindroom.chat/knowledge/#reranking), a reranker chooses the semantic matches instead.
`memory(action="search", ...)` returns up to its own `limit` in every mode.

<video controls playsinline preload="metadata" aria-label="The agent remembers each person's diet and plans the week's dinners" style="width: 100%" poster="https://github.com/user-attachments/assets/9046ecb6-3be5-440d-b06e-5917d58d2f59" data-poster-light="https://github.com/user-attachments/assets/9046ecb6-3be5-440d-b06e-5917d58d2f59" data-poster-dark="https://github.com/user-attachments/assets/00d4a4fc-58c3-4968-855a-61089cf19e0b">
  <source src="https://github.com/user-attachments/assets/92f62053-ff1e-4982-80c2-bbbac3c5c757" type="video/mp4" media="(prefers-color-scheme: dark)">
  <source src="https://github.com/user-attachments/assets/f1d8e8ce-8160-46bf-811d-2a3e71cde673" type="video/mp4">
</video>

## Choosing a Backend

Set the global backend with `memory.backend` (default `mem0`), and override it for one agent with `agents.<name>.memory_backend`.
Either field accepts `mem0`, `file`, `none`, or `plugin:<name>`; for example, `memory.backend: plugin:notes` selects `notes` by default, and `memory_backend: file` under one agent keeps that agent on file memory.
A plugin selector is the exact name in the manifest of an enabled plugin that supplies a [memory backend](https://docs.mindroom.chat/plugins/#memory-backends).
Switching backends does not move existing memories or make the new backend search the old one.
`memory: none` is shorthand for `memory: {backend: none}`.
Use `memory.embedder.tags` and `memory.llm.tags` to label the embedding and Mem0 extraction destinations for [AI Policy & Trust Zones](https://docs.mindroom.chat/ai-policy/#tagging-destinations).

```yaml
memory:
  backend: mem0

agents:
  coder:
    display_name: Coder
    role: Write and review code
    memory_backend: file
  scratch:
    display_name: Scratch
    role: Stateless scratchpad agent
    memory_backend: none
```

With `none`, the agent gets no memories in its prompt, stores none after its turns, and does not receive the `memory` tool.
Credential-like values are removed on a best-effort basis before conversation text reaches memory automatically, through `mem0`, a plugin backend, auto-flush, a team's `MEMORY.md`, or a voice-call transcript sent to `mem0`; the transcript file itself is kept as spoken.
What an agent writes itself, with the `memory` tool or in a [dreaming](#dreaming) run, is stored as written.
Conversation history is separate and stays in the session; see [History & Compaction](https://docs.mindroom.chat/configuration/history/).
Memories retrieved for a reply [stay in that conversation's history](https://docs.mindroom.chat/configuration/history/#history-settings), so its later replies can still see them after the memory is deleted.
OpenClaw-compatible agents use this same backend selection.

## Backend: `plugin:graph_memory`

The bundled Graphiti plugin learns facts from new conversations and recalls current matches without enabling the separate [knowledge graph](https://docs.mindroom.chat/knowledge-graph/).
Enable the plugin and select it for an agent:

```yaml
plugins:
  - path: python:mindroom.bundled_plugins.graph_memory
models:
  luna:
    provider: openai
    id: gpt-6-luna
knowledge_graph:
  model: luna
memory:
  embedder:
    provider: openai
    config:
      model: text-embedding-3-small
agents:
  research:
    display_name: Research
    model: luna
    memory_backend: plugin:graph_memory
    tools: [memory]
```

Use a model with reliable structured output for `knowledge_graph.model` and configure access to that model and the [embedder](#embedder).
The graph dependencies load only when learning or searching a graph; install `mindroom[knowledge_graph]` ahead of time when automatic installs are disabled.
The same [AI Policy & Trust Zones](https://docs.mindroom.chat/ai-policy/#tagging-destinations) apply to the extraction model (`memory`) and the embedder (`embedding`).
The plugin does not probe the embedder at startup, and scoped embedding failures affect the operation, not `/api/health`.

The provider learns on a best-effort basis from the final redacted user prompt that MindRoom hands off after an eligible reply, not from appended history, assistant replies, or tool output.
Only the first `knowledge_graph.ingest.max_episode_chars` characters of the prompt are submitted for learning; longer prompts are not split into multiple episodes.
It does not identify a speaker, so it cannot reliably turn a first-person statement into a fact about a particular person unless the text itself names them.
The host decides which turns are eligible, and an eligible prompt can contain commands or ask to save or delete a note.
The graph learns relationships between identifiable entities, such as “Mira Patel leads Project Atlas,” rather than storing arbitrary strings for exact retrieval.
Use explicit notes when you want to save exact text, such as a standalone inscription.
It does not backfill history, guarantee learning, or undo earlier learning after a message is redacted.

Learned facts are read-only through the `memory` tool; search and recall return current matches, not superseded facts.
When both notes and learned facts match, search and recall make room for both, giving the note priority when there is only one slot.
If embedding policy denies automatic recall, the reply can continue with a notice that memory was not checked, without any notes or facts from that search.
Explicit graph search and learning still refuse the operation when policy denies them.
Use `memory` add, list, get, update, or delete for exact editable notes; identical text can exist independently as a note and a fact.
Saving or editing a note does not submit it for extraction, and deleting it does not delete an independent fact.

A shared agent shares its facts and notes across requesters and conversations; private instances keep their own, and the plugin does not save team turns or share team memory.
Each exact agent name owns separate records even when two names normalize to the same primary state path, and a private owner is further scoped by its worker key.
Explicit notes live in a `graph_memory/<opaque owner key>` subdirectory of the owner's primary state directory.
The learned graphs live separately from historical knowledge graphs under `graph_memory/relate/` in the storage directory.
The graph key uses the configured embedding settings, including `memory.embedder.config.host` as written, and `knowledge_graph.generation`; changes to the key select a different graph without backfilling, and returning to an earlier key reopens its graph.
Credential rotation alone keeps the same graph.
Changing an externally resolved endpoint, for example through `OPENAI_BASE_URL` or external Ollama settings, can also keep the same graph if the config is unchanged.
Increase `knowledge_graph.generation` if that endpoint change makes its vectors incompatible with the stored ones.
Explicit notes and their IDs are unchanged.

## Find Anything Embeddings

Set `recall.enabled: true` to let eligible signed-in MindRoom Chat users opt into meaning search using this instance's `memory.embedder`.
After startup or a valid config reload, Chat can discover that meaning search is enabled in rooms where MindRoom advertises a direct API address, but the API still checks eligibility for each request.
The setting is a boolean and defaults to `false`; you can enable it with `memory.backend: none`.
This service supports the `openai` embedder with either a local or hosted OpenAI-compatible endpoint and requires an explicit model and base URL.
Set the base URL in `memory.embedder.config.host` or `OPENAI_BASE_URL`; for a keyed endpoint set an explicit `api_key` or `credentials_service` on that embedder.
Find anything uses only the explicitly configured key or credential service and does not fall back to another key.
The MindRoom backend must be able to reach the provider directly, without HTTP proxies configured through environment variables.
Keep `query_prefix` and `document_prefix` exactly as your model expects, including any trailing spaces.

Keep the raw API listener private behind a trusted HTTPS endpoint and list the Chat origin in `MINDROOM_COMPUTER_ALLOWED_ORIGINS`.
Both operations require a human requester who meets the client-session and composer eligibility rules, and the [embedding policy and tags](https://docs.mindroom.chat/ai-policy/#tagging-destinations) apply.
The per-minute limits of 60 queries and 600 document texts are shared across each person's account and configured aliases.
If a Chat user opts in, the configured provider receives their search text and eligible passages supplied by Chat; a hosted provider may charge or retain text.
MindRoom does not fetch or store the client's history or search index for this feature, and it does not offer the service over Matrix HTTP.
Set `recall.enabled: false` to stop new embedding requests without affecting text search or agent memory.
An invalid config reload leaves the last valid setting in effect.

## Memory Scopes

The built-in backends use these scopes:

| Scope | ID | Contents |
|---|---|---|
| Agent | `agent_<name>` | The agent's preferences and durable user context |
| Team | `team_<agent1>+<agent2>+...` (member names sorted) | Shared memory from team conversations |

Each team fact is kept once: a team fact one member changes or deletes with the `memory` tool changes for every member that reads it.
An agent's memory reads cover its own scope and the scopes of the configured teams it belongs to, searched through the agent's own backend.
A team's replies do not get automatic recall; with built-in memory, its team scope is filled from the conversations it answers, and its members recall it in their own replies.

A configured team picks one backend from the members' effective backends, including inherited values:

- All members use `file`: the team uses file memory.
- All members use `none`: team memory is disabled.
- Any other built-in combination, including `file` plus `none`, uses Mem0 with the configured `memory.embedder` and `memory.llm`.
- If any member uses `plugin:<name>`, all members must resolve to that same selector; mixing it with any built-in (including `none`) or another plugin is invalid.

With built-in backends, a member's `none` setting disables only its own memory, so team conversations it takes part in can still be remembered in the team scope.
A `file` member of a team that uses Mem0 does not see that team's Mem0 memories in its own conversations.
A plugin controls the visibility of its own records and whether it saves completed conversations.
Ad hoc teams do not save shared team memory.

## Backend: `mem0`

Before each standard-mode reply, Mem0 retrieves memories relevant to the message and adds them to the prompt (in minimal mode, automatic recall is skipped; on-demand recall uses the `memory` tool when configured).
After each turn, the [memory LLM](#memory-llm) extracts durable facts into a Chroma vector store under the agent's storage directory, or, for a team's turn, once into the one Mem0 store under `team_memory/` that holds every team's memories, with each team's records kept apart.
The `mem0` and `chromadb` extras install on first use unless `MINDROOM_NO_AUTO_INSTALL_TOOLS=1` is set; otherwise install `mindroom[mem0,chromadb]`.

### Embedder

`memory.embedder` sets the embedding model used by Mem0, semantic file-memory search, and [knowledge bases](https://docs.mindroom.chat/knowledge/#embedder-configuration).
Mem0 supports the `openai` (default), `ollama`, `huggingface`, and `sentence_transformers` providers; semantic file memory and knowledge bases support [their own set](https://docs.mindroom.chat/knowledge/#embedder-configuration), which has `vertex_ai` instead of `huggingface`.
Config load rejects `vertex_ai` if the global backend or an effective agent backend is `mem0`, or if effective backends include both `file` and `none`, since a team mixing those backends uses Mem0.
Selecting a plugin backend does not itself use MindRoom's configured embedder.

| Field | Default | Description |
|---|---|---|
| `provider` | `openai` | Embedding provider |
| `config.model` | `text-embedding-3-small` | Embedding model name |
| `config.host` | `null` | Base URL for OpenAI-compatible endpoints, or the Ollama host; for `openai`, without it the embedder uses [`OPENAI_BASE_URL`](https://docs.mindroom.chat/configuration/#model-providers), else OpenAI's API; for `ollama`, a saved Ollama host (or `OLLAMA_HOST` when no Ollama credential is saved) takes precedence over `host`; the fallback is `http://localhost:11434` |
| `config.dimensions` | `null` | Embedding dimension override (>= 1) for OpenAI-compatible providers and `vertex_ai` |
| `config.api_key` | `null` | Explicit API key for the `openai` provider |
| `config.credentials_service` | `null` | Credential service that supplies the `openai` provider's key |
| `config.query_prefix` | `null` | Text the `openai` and `vertex_ai` providers prepend to search queries |
| `config.document_prefix` | `null` | Text the `openai` and `vertex_ai` providers prepend to indexed documents and stored memories |

Only the `openai` provider reads `api_key` and `credentials_service`, only `openai` and `vertex_ai` read `query_prefix` and `document_prefix`, and only `openai` and `ollama` read `host`; config load rejects a nonblank value in these fields for any other provider.
Config load also rejects `dimensions` for `ollama` and `sentence_transformers`, which always return the model's full-size vectors.

```yaml
memory:
  backend: mem0
  embedder:
    provider: openai
    config:
      model: text-embedding-3-small
      credentials_service: embedder # Optional strict credential binding
      dimensions: null              # Optional, for example 256
```

Fully local embedders:

```yaml
memory:
  embedder:
    provider: sentence_transformers
    config:
      model: sentence-transformers/all-MiniLM-L6-v2
```

```yaml
memory:
  embedder:
    provider: ollama
    config:
      model: nomic-embed-text
      host: http://localhost:11434
```

MindRoom installs the optional `sentence_transformers` extra the first time the `sentence_transformers` or `huggingface` embedder is used.

Some models expect a prompt in front of each text, different for queries and documents.
With a local `sentence_transformers` model, knowledge, file-memory and knowledge-graph searches get the model's own prompts automatically, while Mem0 embeds without them.
For the same model behind an OpenAI-compatible server such as llama.cpp, set the prompts as prefixes; the `openai` provider applies them everywhere, Mem0 included.
For EmbeddingGemma 2:

```yaml
memory:
  embedder:
    provider: openai
    config:
      model: embeddinggemma-2
      host: http://localhost:8080/v1
      dimensions: 768
      query_prefix: "task: search result | query: "
      document_prefix: "title: none | text: "
```

Knowledge-graph texts all get the query prefix, because Graphiti embeds names, facts and searches through the same calls.
Changing the embedder provider, model, host, dimensions, or prefixes switches Mem0 to a separate collection, so memories stored with the previous embedder are no longer retrieved.

The `openai` embedder takes its API key from the first of these that is set:

1. `memory.embedder.config.api_key`.
2. The service named by `memory.embedder.config.credentials_service`; when it has no key, MindRoom does not fall back to another key.
3. When no service is named, the dedicated `embedder` credential (seeded from `EMBEDDER_API_KEY` or `EMBEDDER_API_KEY_FILE`), then the shared `openai` provider key.

Use `credentials_service` when the embedding endpoint needs a different key than chat, voice, or other OpenAI-compatible models.
With no key at all, keyless local OpenAI-compatible endpoints still work, while a keyed endpoint fails with an authentication error.

An Ollama server that requires a key gets `OLLAMA_API_KEY`.
For knowledge bases, the knowledge graph, and semantic file-memory search, MindRoom reads it from the process environment, then the `.env` beside `config.yaml`.
Mem0's own Ollama clients, for its embedder and an `ollama` memory LLM, read it only from the process environment.
For non-plugin memory backends with semantic search, a rejected embedder credential is reported in `memory` tool output and the agent's prompt instead of returning empty results, and `/api/health` includes an `embedder` block until a request succeeds again.

### Memory LLM

`memory.llm` sets the model Mem0 uses to extract memories.
Supported providers are `ollama`, `openai`, `openrouter`, and `anthropic`.
When `memory.llm` is omitted, MindRoom uses `gemma4` on the Ollama server set by `OLLAMA_HOST` (default `http://localhost:11434`).
With `provider: ollama`, `config.host` names the Ollama server only when no `OLLAMA_HOST` is configured, unlike a model's `host`; without either, extraction uses `http://localhost:11434`, and other providers ignore `host`.
With `provider: openai`, use `gpt-6-luna`; other GPT-5 and GPT-6 models that support Chat Completions also work.
With `provider: openai`, `config.openai_base_url` sets the server; without it, extraction uses [`OPENAI_BASE_URL`](https://docs.mindroom.chat/configuration/#model-providers), else OpenAI's API.
With `provider: anthropic`, `config.anthropic_base_url` sets the server; without it, extraction uses [`ANTHROPIC_BASE_URL`](https://docs.mindroom.chat/configuration/#model-providers), else Anthropic's API.
With `provider: anthropic`, Mem0 sends no `temperature`, `top_p`, or `top_k`, which Claude API version `2026-10-21` rejects on every model, so `config` sampling values have no effect.
For GPT-5 and GPT-6 models, with `provider: openai` or as `openai/<model>` with `provider: openrouter`, Mem0 sends no `temperature`, `top_p`, or `max_tokens` from `config` unless `config.is_reasoning_model` is `false`; set `config.reasoning_effort`, for example `low`, to choose their reasoning effort.

```yaml
memory:
  llm:
    provider: ollama
    config:
      model: gemma4
```

OpenRouter-only example, where both the memory LLM and the embeddings use the `openrouter` key:

```yaml
memory:
  embedder:
    provider: openai
    config:
      model: openai/text-embedding-3-small
      host: https://openrouter.ai/api/v1
      credentials_service: openrouter
      dimensions: 1536
  llm:
    provider: openrouter
    config:
      model: openai/gpt-6-luna
```

The LLM uses `memory.llm.config.api_key` when set and not blank, and otherwise the provider's credential (for example `openrouter`, or a dashboard credential stored as `OPENROUTER_API_KEY`).
When `OPENROUTER_API_KEY` is set in the process environment, the `openai` and `openrouter` memory LLMs send that key to OpenRouter, overriding `memory.llm.config.api_key`.

## Backend: `file`

File memory keeps `MEMORY.md` and dated notes under `memory/` in the agent's workspace, and those files are the source of truth.

```yaml
memory:
  backend: file
  search:
    mode: keyword
    include:
      - memory/**/*.md
    include_entrypoint: false
  auto_flush:
    enabled: true
```

For a single agent, the file backend writes memory only when the agent uses the [`memory` tool](#memory) or edits the files, or when [auto-flush](#file-auto-flush-worker) is enabled; it does not extract memories after every turn like `mem0`.
A team whose members all use `file` appends each message it answers to the team's `MEMORY.md`, even without auto-flush.
Before each standard-mode reply, MindRoom inlines `MEMORY.md` into the prompt under a header with its path, so the agent does not need to re-read it, and adds memories that match the message (in minimal mode, agents read `MEMORY.md` and `memory/` or call the `memory` tool on demand instead).
An ongoing conversation's inlined copy can miss lines added to `MEMORY.md` since it last loaded the file, for example from another conversation: lines added anywhere while the file fits the preload limit below, and lines added at the end of a file the limit cuts, until the model route's cache or live session expires from inactivity, or the conversation's history is compacted; edited or deleted lines apply from its next reply, new conversations load the current file (its first lines that fit, when the limit cuts it), and the agent can read the file directly.
On a route that keeps the system prompt unchanged while its cache is warm and sends changes as a system prompt update, such as Claude Opus 5.5/5.6 on Anthropic's direct API, or supported Claude Opus models through OpenRouter, with the hour-long prompt cache, an edited or deleted line that an update can state exactly reaches the conversation as such an update, and the old line can stay quoted in that conversation's later requests until its held prompt starts over: when it idles past the cache lifetime, its history is compacted or its updates alone would need that, the route or model changes, or a change comes that an update cannot state, such as one too long or one whose lines appear more than once in the prompt.
Such a change, and the first request after the hold starts over, sends the current prompt without the old line.
`MEMORY.md` is cut by the rule that cuts every [context file](https://docs.mindroom.chat/configuration/agents/#file-based-context-loading): `defaults.max_preload_file_chars` (default `30000`, minimum `1`) characters per file.
A longer file inlines its first whole lines that fit the limit, counted as they are in the file (only a line feed ends a line), and withholds the rest; only a first line longer than the limit inlines its first characters.
Lines `memory(action="add", ...)` appends past the cut never reach the prompt until the file is condensed, and they leave the inlined copy unchanged.
After a cut, a marker names the file, says the rest is left out of the prompt, and asks the agent to condense it without losing information (moving detail into files it can read or search on demand); it holds no counts, so it stays the same while the file grows.

### File layout

Agent file memory lives in the agent workspace, `agents/<agent>/workspace/` in the storage directory:

- `MEMORY.md`, where `memory(action="add", ...)` writes
- `memory/YYYY-MM-DD.md`, where auto-flush writes

Team file memory lives once per team, in `team_memory/team_<sorted_members>/MEMORY.md` in the storage directory.
A team whose directory name would pass 255 characters gets a shortened one ending in a hash.

Memory files must be regular files; symlinks, FIFOs, and device nodes are ignored when reading and rejected when writing.
Each file is read up to 1 MiB, cut at its last complete line, and updating a truncated or non-UTF-8 file fails so the rest of it is preserved.

### Searching file memory

`memory.search` controls how `memory(action="search", ...)` and per-turn retrieval search file memory, and `agents.<name>.memory_search` overrides it per agent, with omitted fields inherited.

| Field | Default | Description |
|---|---|---|
| `mode` | `keyword` | `keyword` or `semantic` |
| `include` | `[memory/**/*.md]` | Glob patterns relative to the file-memory root that semantic search indexes; must be non-empty |
| `exclude` | `[]` | Glob patterns relative to the file-memory root that semantic search leaves out of `include`, such as `exclude: [memory/archive/**]` for archived notes |
| `include_entrypoint` | `false` | Also index `MEMORY.md` for semantic search |
| `rerank` | unset | In `semantic` mode, rerank the hits with the root [`reranker`](https://docs.mindroom.chat/knowledge/#reranking); unset reranks only when that reranker's `provider` is `openai_decisions` or `typesafe` |

In `keyword` mode, `memory(action="search", ...)` matches structured entries with IDs in `MEMORY.md`, plus entries and plain-text lines in `memory/**/*.md`.
Ordinary prose in `MEMORY.md` reaches the agent through the prompt preload, not keyword search; to reach lines beyond the preload limit, read the file directly or use semantic search with `include_entrypoint: true`.

In `semantic` mode, MindRoom builds a vector index of the `include` files not matched by `exclude` with `memory.embedder` on first use and stores it under `<storage-root>/knowledge_db/` (see [Knowledge storage](https://docs.mindroom.chat/knowledge/#storage)).
Each memory entry (a `- [id=...]` line, or a Markdown section up to `###`) is indexed and returned on its own, split at 1,200 characters; a `#` line inside a fenced code block is code, not a new section.
Until the index is ready, or when embeddings fail, search falls back to keyword results.
Writes through the `memory` tool, auto-flush, and an applied [dreaming](https://docs.mindroom.chat/scheduling/#dreaming) proposal refresh the index, but a ready index does not notice direct file edits until a later such write refreshes it.
Semantic mode covers the agent's own memory; team file memory is always keyword searched.

Reranking is on with `rerank: true`, and with `rerank` unset when the [`reranker`](https://docs.mindroom.chat/knowledge/#reranking) is `openai_decisions` or `typesafe`, the two that improved recall in the benchmark below; `rerank: false` turns it off, globally or in `agents.<name>.memory_search`.
With reranking on and a reranker configured, semantic searches fetch 20 hits, or a `memory(action="search", ...)` call's larger `limit`, and the reranker orders them.
Per-turn recall then adds, in the reranker's order, up to five hits that score at least the reranker's `threshold` (default `0.5`, or `0.3` for [judgment rerankers](https://docs.mindroom.chat/knowledge/#judgment-rerankers)) within the same 800 tokens, instead of the hits within 0.05 of the closest; when no hit reaches the threshold, it adds none.
If the reranker fails or takes more than 2 seconds, recall adds the hits it would add without reranking and logs a warning, so a reranker never holds up a reply.
A hosted reranker, which `vertex_ai`, `typesafe` and `openai_decisions` always are and `cohere` is unless its `url` names your own server, adds its response time to every standard-mode reply.
So with an `openai_decisions` or `typesafe` reranker, every standard-mode reply in `semantic` mode sends about 20 memory entries, clipped and with credential-like values redacted, to OpenAI or System One unless `memory.search.rerank` is `false` (minimal turns skip automatic recall; explicit memory and knowledge searches can still rerank).
With `rerank: true` and a `cohere` or `vertex_ai` reranker, memory entries and the message go to that service unredacted; only the judgment rerankers redact.

On three sets of real conversation turns (132 to 1,247 held-out turns each), judged by a language model for whether recall added a relevant memory, reranked recall at threshold `0.3` compared with recall without a reranker as follows.

| Reranker | Turns with a relevant memory | Relevant memories per 1,000 recalled tokens | Recalled tokens per turn | Added latency (median / 95th percentile) | Cost per turn |
|---|---|---|---|---|---|
| none | 36.6% to 76.2% | baseline | 633 to 701 | none | none |
| `typesafe` | +5.3 to +31.3 points | 1.59 to 2.36 times | 412 to 553 | 118 ms / 178 ms | $0.00023 to $0.00033 |
| `openai_decisions` | +2.0 to +4.8 points | 1.46 to 2.22 times | 410 to 528 | 290 ms / 578 ms | $0.00060 to $0.00088 |

Latency was measured on 200 turns of one set run one at a time, none of which fell back to recall without reranking; a second judge model gave gains of the same sign on that set and on the largest one.
A local `BAAI/bge-reranker-v2-m3` with `sentence_transformers` did not improve recall over recall without a reranker, and its scores bunch near 0, so the default threshold `0.5` makes recall add nothing for most turns; if you turn on `memory.search.rerank` with a local cross-encoder, set `reranker.threshold: 0`.

**Behaviour change:** memory reranking is on by default only with the `openai_decisions` and `typesafe` rerankers, which earlier releases did not offer, so a config from an earlier release recalls as before.
`memory.search.rerank: false` stops reranking in recall and `memory(action="search", ...)`, but `search_knowledge_base` still reranks the agent's semantic file-memory hits with the root reranker.

```yaml
agents:
  coder:
    display_name: Coder
    role: Write and review code
    memory_backend: file
    memory_search:
      mode: semantic
```

Once its semantic index is ready, an agent's file memory also appears as a read-only source in `search_knowledge_base`.
That source is semantic-only, without keyword fallback, team memory, or memory IDs, so use `memory(action="search", ...)` when you need those.

### Per-requester file memory

To give each requester their own file memory from one agent definition, combine `memory_backend: file` with [`private`](https://docs.mindroom.chat/configuration/agents/#private-instances); the requester's private root then becomes the file-memory root.

## File Auto-Flush Worker

Auto-flush periodically turns the new turns of file-backed agents' conversations into durable memories.
It applies only to agents whose effective backend is `file`, including each requester's private instance.

1. Every `flush_interval_seconds`, a background worker looks for conversations with new finished turns that have been quiet for `idle_seconds`.
2. The agent's own model, or `extractor.model` when set, reads the new messages, plus existing memories to avoid duplicates, and writes durable facts; a longer backlog is read in order over later passes.
3. When the model answers with the `no_reply_token`, nothing is written.
4. Results are appended to `memory/YYYY-MM-DD.md`, and a retry never appends the same result twice.

Compacted turns and voice-call turns are included.
Not auto-flushed: turns that [automations](https://docs.mindroom.chat/scheduling/#automations) start, tasks another agent delegated, team conversations, conversations through the OpenAI-compatible API, and context that hooks attach to messages, such as location.
A message redacted before its turn is flushed stays out of memory, and so do the turn that read it and every later turn its redaction removes from [history](https://docs.mindroom.chat/configuration/history/#compacted-history-and-redaction).
A turn that waits for tool approval is flushed once it finishes.
Enabling auto-flush starts with the turns after that; earlier conversation is not flushed, and turning it off and on again flushes the turns in between.
An agent switched to `file` memory later starts with its turns from about one `flush_interval_seconds` before auto-flush first sees it, and its private instances, including new ones, keep all their turns since then.

```yaml
memory:
  backend: file
  auto_flush:
    enabled: true
    flush_interval_seconds: 300
    idle_seconds: 120
    batch:
      max_sessions_per_cycle: 10
    extractor:
      max_messages_per_flush: 20
```

| Field | Default | Description |
|---|---|---|
| `enabled` | `false` | Turn on auto-flush |
| `flush_interval_seconds` | `300` (min 5) | Time between worker passes |
| `idle_seconds` | `120` (min 0) | How long a conversation must be quiet before its new turns are flushed |
| `stale_ttl_seconds` | `86400` (min 60) | Give up on turns whose flush has kept failing for this long |
| `retry_cooldown_seconds` | `30` (min 1) | Wait before retrying a failed flush |
| `max_retry_cooldown_seconds` | `300` (min 1) | Upper bound for the growing retry wait |
| `batch.max_sessions_per_cycle` | `10` (min 1) | Conversations flushed per pass, across all agents |
| `batch.max_sessions_per_agent_per_cycle` | `3` (min 1) | Conversations flushed per pass for one agent or private instance |
| `extractor.model` | none | A key of `models` that runs extraction instead of the agent's own model; set a fast model when extractions time out |
| `extractor.no_reply_token` | `NO_REPLY` | Reply meaning nothing should be saved |
| `extractor.max_messages_per_flush` | `20` (min 1) | New messages read per extraction; a longer backlog is read over later passes |
| `extractor.max_chars_per_flush` | `12000` (min 1) | Message characters read per extraction |
| `extractor.max_extraction_seconds` | `30` (min 1) | Timeout for one extraction, retried in a later pass |
| `extractor.include_memory_context.memory_snippets` | `5` (min 0) | Existing memories shown to the model to avoid duplicates |
| `extractor.include_memory_context.snippet_max_chars` | `400` (min 1) | Characters per existing memory shown |

The retired `max_dirty_age_seconds` and `max_cross_session_reprioritize` settings, which older dashboards saved under `auto_flush`, pass validation but have no effect, and the next dashboard save removes them.

## Prompt Curation

Agents append to `MEMORY.md` and their context files more often than they condense them, so the prompt they send on every turn keeps growing.
Enable the [`prompt_curation`](https://docs.mindroom.chat/scheduling/#prompt_curation) automation to have MindRoom check their size daily and, once they pass a trigger or the preload has to withhold part of one of them, ask the agent in a visible thread to condense them gradually, fold corrections into the entries they correct, and move detail into searchable `memory/` files, then measure the result and ask the agent to re-check a cut outside the bounds.

```yaml
agents:
  mind:
    memory_backend: file
    automations: [prompt_curation]
```

## Dreaming

Facts in `memory/` go stale when a later conversation corrects them.
Enable the [`dreaming`](https://docs.mindroom.chat/scheduling/#dreaming) automation to have the agent reconcile `memory/` nightly with new conversations and daily notes, through a proposal that a second run reviews before MindRoom applies it.

```yaml
memory:
  auto_flush:
    enabled: true           # writes the daily notes dreaming reviews
agents:
  mind:
    memory_backend: file
    thread_exports: true    # also reviews threaded conversations
    automations: [dreaming]
```

## [`memory`]

The `memory` tool lets an agent deliberately remember, look up, correct, or forget something, alongside automatic memory.
It has no tool-specific configuration; it always uses the agent's effective backend and the `memory.search` settings, and agents with `memory_backend: none` do not receive it.

```yaml
agents:
  assistant:
    tools: [memory]
```

```python
memory(action="add", content="The user prefers terse release notes.")
memory(action="search", query="release notes", limit=3)   # default limit 5
memory(action="list", limit=20)                           # default limit 50
memory(action="get", memory_id="abc123")
memory(action="update", memory_id="abc123", content="The user prefers terse release notes with dates.")
memory(action="delete", memory_id="abc123")
```

The tool searches scopes made visible by the selected backend, as described in [Memory Scopes](#memory-scopes).
Mem0 memory IDs and file-backed `file:<path>:<line>` IDs work with `get`, `update`, and `delete`.
Semantic file-memory matches use read-only `semantic:<source_file>:<rank>` locators that those actions do not accept.
After storing with a built-in backend, `memory(action="add", ...)` lists up to three similar existing memories with their IDs, so the agent can rewrite an entry the new memory corrects; file memory finds them by keyword even in `semantic` mode, because semantic matches cannot be edited.
File-memory result metadata includes `search_mode` (`keyword` or `semantic`), showing which search produced each result.
Plugins supply their own IDs and decide whether to offer similar matches instead of saving.
If your provider supports `scope`, you can pass a nonblank hint on `add`, `search`, and `list`; it does not grant access.
Failures are returned as readable error messages rather than raised into the conversation.

A [listening agent](https://docs.mindroom.chat/configuration/agents/#listening) writes memory from a silent turn through this tool when `memory` is in its `listen.tools`, or through a listed tool that writes files (see [What listed tools can do](https://docs.mindroom.chat/configuration/agents/#what-listed-tools-can-do)).
A silent turn stores no run, so neither automatic extraction nor the file auto-flush worker reads what the agent heard.

## UI Configuration

The Dashboard **Memory** page edits the `memory` section: backend, embedder provider, model, credential service, and host, search settings, and all auto-flush settings.
The remaining fields, such as `llm`, are under **More settings**.
Save from the Memory page to write the changes to `config.yaml`.
