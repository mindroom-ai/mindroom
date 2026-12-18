# Knowledge Graph

A knowledge graph gives an agent a model of the people, projects, documents, and events its conversations and tools reveal, with when each fact held and where it came from.
MindRoom builds it with [Graphiti](https://github.com/getzep/graphiti) in the background from the agent's finished conversations, and the agent looks facts up with the `knowledge_graph` tool.
To have the agent also explore its data sources on a schedule, add the [`exploration`](https://docs.mindroom.chat/scheduling/#exploration) automation.
[Memory](https://docs.mindroom.chat/memory/) keeps what is worth remembering as text and a [knowledge base](https://docs.mindroom.chat/knowledge/) searches your documents; the graph links the entities that conversations and tool results reveal, with dated facts, so an agent can answer who owns what, how things connect, and what changed.

To recall graph facts before ordinary turns instead of relying only on explicit lookups, see [Automatic Graph Recall](https://docs.mindroom.chat/memory/#automatic-graph-recall).

## Enable It

```yaml
models:
  luna:
    provider: openai
    id: gpt-6-luna

knowledge_graph:
  model: luna          # extracts entities and facts

agents:
  mind:
    display_name: Mind
    knowledge_graph: true
```

`agents.<name>.knowledge_graph` (bool, default from `defaults.knowledge_graph`, which defaults to `false`) turns the graph on for one agent and gives it the `knowledge_graph` tool.
MindRoom installs the optional `knowledge_graph` extra the first time a graph is used; its embedded database is [RelateDB](https://github.com/relatedb/relate) and needs no separate server.
Extraction needs a model with reliable structured output; small local models often fail it; a failed extraction is retried later, and a part of a conversation is skipped once its extraction output was unusable five times or it kept failing for three days.

## Settings

| Field | Default | Description |
|---|---|---|
| `knowledge_graph.model` | none | A key of `models` that extracts entities and facts; required once any agent enables the graph |
| `knowledge_graph.extraction_instructions` | empty | Text with your own guidance for extraction, added after the built-in instructions, such as which topics, systems, or kinds of facts matter in your organization; it applies to what is added afterwards, or to the last `backfill_days` of conversations once you raise `knowledge_graph.generation` |
| `knowledge_graph.ingest.interval_seconds` | `600` (min 30) | How often MindRoom looks for new turns in a graph whose last ingestion pass added nothing; a pass that added something is followed at once |
| `knowledge_graph.ingest.idle_seconds` | `120` (min 1) | How long a conversation must be quiet before its new turns are added |
| `knowledge_graph.ingest.max_sessions_per_cycle` | `10` (min 1) | Conversations each graph adds per pass; the rest wait for the next |
| `knowledge_graph.ingest.max_episode_chars` | `24000` (1000 to 60000) | Largest piece of a conversation sent for extraction at once; a single longer message is cut to this length |
| `knowledge_graph.ingest.max_tool_result_chars` | `4000` (min 100, at most half of `max_episode_chars`) | Characters kept from each tool result |
| `knowledge_graph.ingest.backfill_days` | `7` (min 0) | A new graph starts from conversations active within this many days |
| `knowledge_graph.aliases` | `{}` | The one name the graph uses for a person, agent, or thing, mapped to its other names; see [Names](#names) |
| `knowledge_graph.generation` | `0` (integer, min 0) | Raise it to start every graph over without restarting MindRoom |

With the defaults, new turns reach the graph 2 to 12 minutes after a conversation goes quiet, plus extraction time, and later when many conversations are waiting.
Up to four agents' graphs are filled at the same time, counting each requester of a private agent separately, so the extraction model can receive requests for four graphs at once; graphs take turns for those places pass by pass, so one graph's long backlog does not hold up the others.
Facts are embedded with [`memory.embedder`](https://docs.mindroom.chat/memory/#embedder).
Each agent or private instance has a separate persistent store under `knowledge_graph/relate/` in the storage directory, and MindRoom keeps only a bounded number open at once.
Changing the embedder, raising `knowledge_graph.generation`, or upgrading from FalkorDB or another incompatible storage format starts empty graphs that rebuild from conversations active within `backfill_days`, which pays for extraction again, charged to each conversation's requester.
Graph edits are not replayed during a rebuild; old graphs and ingestion progress stay on disk, so rolling back the backend or returning to an earlier generation can still use them.
For an in-place RelateDB upgrade, follow the [backup and rollback instructions](https://docs.mindroom.chat/deployment/upgrades/#upgrading-embedded-relatedb-from-101-to-150).
Replies and voice calls already running when you raise the generation keep reading the old graphs until they finish.

## What Goes Into the Graph

- Finished turns of the agent's Matrix conversations: what people said, the agent's original stored answers, and independent tool calls and results.
  The agent's own posts replayed as thread context don't count as evidence, even if the original turn is unavailable.
  When [automatic graph recall](https://docs.mindroom.chat/memory/#automatic-graph-recall) puts facts in a turn's prompt, only what people said and independent document hits from `search_knowledge_base` can become new evidence. Graph and semantic file-memory hits are not independent documents.
  The source names the search, not its arguments. Other tool results, even a successful `todo` receipt that repeats a model-written title, and agent prose are excluded. The tools themselves still work as usual.
- From [`exploration`](https://docs.mindroom.chat/scheduling/#exploration) threads, tasks another agent delegated to it, and an automation's turn inside an ordinary conversation, only the tool calls and their results, never the agent's own summary.

Not added: threads started by other automations such as `dreaming`, graph lookups and edits, including those through a shell, the graph facts that `search_knowledge_base` returns, knowledge searches through a shell, the `reasoning` tool's thoughts, answers from subagents, workflows, and Claude Code, results collected from background jobs, conversations through the OpenAI-compatible API, team conversations, and context that hooks attach to messages, such as location.
Credential-like values are removed on a best-effort basis before anything is sent for extraction.
A turn that waits for tool approval is added once it finishes.

Extraction asks the model to sort what it finds into people, agents, organizations, locations, events, projects, products, documents, and accounts, to leave out what fits none of them, and to keep file paths, URLs, and the like inside the facts that mention them, so pets, foods, hobbies, and topics get no entity of their own.
It records what the agent reports as facts about their subjects and leaves out the agent's own lookups and housekeeping, such as what it searched, read, or saved, its access, accounts, tools, and configuration, and the counts and progress of its own tasks; what the agent did for others, such as filing an issue or sending a message, is kept.
This steers the model rather than filtering its output, so an occasional untyped entity, such as a file that only a fact names, or a fact about the agent's own activity can still appear.

Each fact keeps its sources: `conversation` means someone said it, `tool_results` means it came from a tool call, its arguments or what it returned.
When later evidence contradicts a fact, the graph records when it stopped holding instead of deleting it.
An ongoing fact can also have a known future end date.
Facts are extracted by a model, so they can be wrong; check a fact's source before relying on it.
A message redacted before its conversation is added stays out of the graph, and so do the turn that read it and every later turn its redaction removes from [history](https://docs.mindroom.chat/configuration/history/#compacted-history-and-redaction).
Redacting a message later does not remove facts already extracted from it. Raise `knowledge_graph.generation` to stop new replies and calls from reading the old graphs.
To also delete the old graph data, stop MindRoom, delete `knowledge_graph/` in the storage directory, and raise `knowledge_graph.generation` before restarting.
Paused automatic recall is saved in the session store and checked against the scoped graph name, not the contents of its directory. Deleting the directory alone does not prevent a paused turn from reusing that evidence.
Raising the generation prevents that reuse but does not erase saved session records, logs, or copies already sent to models or people.
In either case the graphs rebuild from the remaining conversations of the last `backfill_days`, without redacted messages.

## Names

Each agent and person gets one name in the graph, so their facts collect on one entity instead of one per spelling.
An agent or team goes by its `display_name`, and a person by the newest display name their messages in the conversation carried, without emoji and other symbols, or else by their Matrix username.
Extraction is told the other names each one goes by, such as their Matrix ID, username, or agent key, and uses the one name for those too.
`knowledge_graph.aliases` gives one name to the other names of a person, agent, or thing:

```yaml
knowledge_graph:
  aliases:
    Alice Smith: ["@alice:example.org", Ali, alice@example.org]   # her Matrix account, nickname, and email
    Scout: [research]                                             # the agent whose key is research
    Project Atlas: [Atlas, Atlas v2]                              # something without an account
```

A Matrix ID or agent key in an entry gives that person or agent the entry's name everywhere, whatever display name they use; a display name never links an entry.
Someone else whose display name is the name of an entry with a Matrix ID or agent key goes by their username, so the two stay apart.
A speaker whose display name is the name of an entry without one shares that entry's entity and its other names, so an entry named after your own display name needs no Matrix ID.
A username that an entry with a Matrix ID or agent key, or an agent, is already named gets its homeserver added, such as `alice work.example`.
Every other alias is a plain name that extraction maps to the entry's name and that `knowledge_graph(action="entity", ...)` finds the entity by.
Each alias belongs to one entry and is not another entry's name, in any letter case; names and aliases use single spaces, and a name cannot contain a colon.
Two people with the same display name, or a person named like an agent, share one entity unless an entry gives one of them a name through their Matrix ID.
Every entry is sent with every piece of a conversation for extraction, so a long list makes each extraction prompt longer.
Entities extracted earlier under other names, such as a Matrix ID, stay separate until you raise `knowledge_graph.generation`, which merges them in the graphs rebuilt from the last `backfill_days`, or an agent with [`knowledge_graph_edits`](#letting-the-agent-fix-its-graph) merges them.

## The `knowledge_graph` Tool

```python
knowledge_graph(action="search", query="who owns Project Atlas", limit=10)  # limit 1 to 50
knowledge_graph(action="entity", query="Project Atlas")
```

The agent decides when to look facts up; ask it to search the graph, or to cite each fact's source and date, when you want to be sure.
A graph-enabled agent's `search_knowledge_base` also returns matching graph facts, labelled `knowledge_graph`, beside its knowledge-base results, so the agent has that tool even without knowledge bases.
Each fact comes back with its validity, for example `valid 2026-01-05 until 2026-03-09`, and its sources with dates.
`knowledge_graph(action="entity", ...)` returns the entity whose name equals the given `query` in any letter case, and the one with the most facts when several do.
A name listed in [`knowledge_graph.aliases`](#names), the username of a Matrix ID listed there, or an agent's key, Matrix ID, or display name finds the entity under its one name, or the entity named exactly as asked when there is none under that name yet.
Without an exact name it returns the closest match and ends with `Other close matches: ...`, up to four more names to look up when the first is not the one meant.
An agent reaches only its own graph; a [private agent](https://docs.mindroom.chat/configuration/agents/#private-instances) has one graph per requester.

## Letting the Agent Fix Its Graph

An agent with a graph can correct it.
`agents.<name>.knowledge_graph_edits` (bool, default from `defaults.knowledge_graph_edits`, which defaults to `true`) turns this off when `false`, which keeps the agent's lookups read-only; setting it to `true` on an agent without `knowledge_graph` is a config error.
With edits on, its lookups show each fact's and entity's id, `knowledge_graph(action="entity", ...)` also takes an id and lists, as `Other entities under this name`, the other entities found under the name it was given, so looking up an alias or Matrix ID shows a duplicate extracted under it, and `knowledge_graph` gains four edit actions:

```python
knowledge_graph(action="delete_fact", fact_id="<fact id>")                            # a fact that never held, or names the wrong person or thing
knowledge_graph(action="delete_entity", entity_id="<entity id>")                      # a file path, URL, or other non-entity, with every fact that touches it
knowledge_graph(action="merge", duplicate_id="<duplicate id>", into_id="<kept id>")   # the duplicate's facts and their sources move to the kept entity
knowledge_graph(action="update_summary", entity_id="<entity id>", summary="...")      # a summary that still states a deleted fact
```

The kept entity keeps its name and summary, and facts between the two merged entities are dropped.
An entity's summary is model-written text that collects what was said about it, so a deleted fact stays in it until the agent rewrites the summary.
Ask the agent to fix what it finds wrong, or let an [`exploration`](https://docs.mindroom.chat/scheduling/#exploration) run do it: with edits on, its prompt also asks the agent to fix the mistakes it found in the graph.
Deleting is permanent, and a later conversation or tool result that states a deleted fact again adds it back; the agent is told to keep a fact that held and later changed, because newer evidence records when it stopped holding.
To approve each edit before it happens, add [`tool_approval`](https://docs.mindroom.chat/tool-approval/) rules for `knowledge_graph` (for example auto-approving `arguments: {action: [search, entity]}` and requiring approval for `knowledge_graph`; timed grants are scoped per `action`).
To keep extraction from creating a merged-away name again, list it in [`knowledge_graph.aliases`](#names).

## Privacy

A shared agent's graph holds what it learned from every requester's conversations, including tool results, and anyone who can talk to that agent can query it.
Unless `knowledge_graph_edits` is `false`, anyone who can talk to a shared agent can also have it delete, merge, or rewrite what that graph holds.
Use a private agent when requesters must not see or change each other's facts.

## Cost and Health

Extraction is reported as `knowledge_graph` in [usage tracking](https://docs.mindroom.chat/usage/#token-usage) and makes about 20 to 25 model calls per piece of a conversation.
Each lookup makes one embedding request.
When ingestion fails, `/api/health` includes a `knowledge_graph` block naming the kind of failure until a later pass succeeds with no conversation still waiting to retry a failed attempt, and the MindRoom log has the details.
