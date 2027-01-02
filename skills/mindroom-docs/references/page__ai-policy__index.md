# AI Policy & Trust Zones

Use AI policy to decide which configured AI destinations MindRoom can call for replies, memory, speech, and other AI tasks.
Use an agent trust zone to make that agent more restrictive than the rest of the instance.

**No destination is trusted by default.** Every destination starts with `tags: []`, including local endpoints; MindRoom never infers trust from the provider or hostname.
An untagged destination still works wherever there is no allowlist.
Tags are operator assertions about the configured destination, checked when MindRoom uses it; they are not a network firewall or a data-isolation boundary.

## Common Setups

### One local-only private agent

Give the private agent a local model and `allow_ai_tags: [local]`, while the general agent uses a cloud model without an agent-level restriction.
This example uses Ollama for chat and semantic memory search, a local OpenAI-compatible service for speech-to-text, and a separate local service for spoken replies.
The local `default` model also keeps the default thread-summary model available to the private agent.

```yaml
models:
  default:
    provider: ollama
    id: qwen3.8:27b
    host: http://localhost:11434
    tags: [local]
  cloud:
    provider: openai
    id: gpt-6.3-astra

agents:
  general:
    display_name: General
    model: cloud
    rooms: [lobby]
  private:
    display_name: Private
    model: default
    rooms: [journal]
    private:
      per: user_agent
    allow_ai_tags: [local]
    tools:
      - matrix_voice_message:
          model: kokoro
          base_url: http://localhost:8880/v1

memory:
  backend: file
  search:
    mode: semantic
  embedder:
    provider: ollama
    config:
      model: nomic-embed-text
      host: http://localhost:11434
    tags: [local]

reranker:
  provider: openai_decisions

voice:
  enabled: true
  stt:
    provider: openai_compatible
    model: whisper-1
    host: http://localhost:8080/v1
    tags: [local]
  intelligence:
    model: cloud

ai_policy:
  default: any
  tool_tags:
    matrix_voice_message: [local]
```

`tool_tags` lets the private agent use the configured [local TTS toolkit](https://docs.mindroom.chat/tools/matrix-and-attachments/#matrix_voice_message) without imposing a tag allowlist on general agents.
The untagged cloud `reranker` is skipped for the private agent, and voice messages in its room use the raw transcript instead of cloud cleanup.
General agents can still use cloud reranking and, in rooms where the sender has no restricted responder, cloud transcript cleanup.

If you configure a cloud `judgments.default` and use `participation` or `mid_turn`, define a local `provider: llm` judgment pointing to `models.default` and select its alias under `agents.private.participation.judgment` and `agents.private.mid_turn.judgment` for the features you use.
Use a private Matrix room and [responder access rules](https://docs.mindroom.chat/authorization/#responder-access) to control who can see the messages or use the agent; the zone does not set room permissions.

### Instance-wide local-only AI

Use a global `[local]` allowlist and deny every AI-service toolkit.
Run Ollama with both models below; tag any other AI destination only after checking that it stays local.

```yaml
models:
  default:
    provider: ollama
    id: qwen3.8:27b
    host: http://localhost:11434
    tags: [local]

agents:
  assistant:
    display_name: Assistant
    rooms: [lobby]

memory:
  backend: file
  search:
    mode: semantic
  embedder:
    provider: ollama
    config:
      model: nomic-embed-text
      host: http://localhost:11434
    tags: [local]

ai_policy:
  default: [local]
  purposes:
    ai_tool: []
```

File memory needs no separate extraction model.
If you use vector memory instead, configure and tag its local `memory.llm` explicitly; the implicit model is untagged and will be blocked.

### Zero-data-retention cloud and local AI

Allow local models and cloud destinations approved for zero data retention (ZDR), but keep embeddings local.
Confirm the retention terms for the actual endpoint, account, and features before applying `zdr`; the label does not change a provider's behavior.

```yaml
models:
  default:
    provider: ollama
    id: qwen3.8:27b
    host: http://localhost:11434
    tags: [local]
  approved_cloud:
    provider: openai
    id: gpt-6.3-astra
    extra_kwargs:
      base_url: https://ai-gateway.example.com/v1
    tags: [zdr]

agents:
  research:
    display_name: Research
    model: approved_cloud
    rooms: [research]
    tools: [gemini]

memory:
  backend: file
  search:
    mode: semantic
  embedder:
    provider: ollama
    config:
      model: nomic-embed-text
      host: http://localhost:11434
    tags: [local]

ai_policy:
  default: [local, zdr]
  purposes:
    embedding: [local]
  tool_tags:
    gemini: [zdr]
```

Replace the example gateway with your approved endpoint.
Keep the `gemini` tool and its tag only if the toolkit's actual service and account are also approved; approving a chat model does not approve a toolkit.
To keep one agent local in this setup, give it a local model and `allow_ai_tags: [local]`.

### Emergency kill switch

Replace the `ai_policy` block with this, leaving no `purposes` overrides:

```yaml
ai_policy: {default: []}
```

Blocked destinations do not prevent an otherwise valid configuration from reloading.
Once the reload takes effect, the new policy refuses every governed AI request checked against it, including requests to local services.
Work that already passed its policy check may finish, and traffic outside the policy's scope is unaffected.

## Tagging Destinations

Tags are lowercase slugs matching `^[a-z0-9][a-z0-9._-]{0,63}$` (1–64 characters after trimming whitespace).
Duplicates are rejected, and `"any"` is reserved for allowlists, not a tag.

| Destination tags | Purpose | Applies to |
| --- | --- | --- |
| `models.<name>.tags` | Depends on use | Any configured model alias, including reply models, LLM judgments, and `voice.intelligence.model` |
| `memory.embedder.tags` | `embedding` | Embeddings for vector memory, semantic file memory, and semantic knowledge bases |
| `memory.llm.tags` | `memory` | Vector memory extraction model; when `memory.llm` is omitted, the implicit Ollama `gemma4` has `tags: []` |
| `judgments.<name>.tags` | `judgment` | `typesafe`, `openai_decisions`, and `gemini_decisions`; `provider: llm` uses the referenced model's tags instead |
| `reranker.tags` | `rerank` | Memory and knowledge reranker, including judgment-based rerankers |
| `voice.stt.tags` | `speech` | Voice-message STT, composer dictation, and call transcription via `voice.stt` |
| `calls.profiles.<name>.tags` | `speech` | `realtime` and `live` call transport |
| `calls.profiles.<name>.stt.tags`, `calls.profiles.<name>.tts.tags` | `speech` | The two services of a `cascaded` call profile; both must be allowed |
| `ai_policy.tool_tags.<toolkit>` | `ai_tool` | Declared AI-service toolkits, by toolkit name |

A `model@level` [reasoning variant](https://docs.mindroom.chat/configuration/models/#reasoning-levels) inherits its base model's tags.
If the primary model is allowed, its `fallbacks` chain skips disallowed models; a policy denial on the primary does not trigger the chain.

These 22 built-in toolkits are governed by `ai_tool`:

- `openai`, `gemini`, `groq`, `cartesia`, `eleven_labs`, `fal`, `replicate`, `modelslabs`, `lumalabs`, `claude_agent`, `mem0`, `zep`
- `matrix_voice_message`, `agentql`, `scrapegraph`, `tavily`, `linkup`, `exa`, `jina`, `firecrawl`, `tinyfish`, `automatio`

[Plugins](https://docs.mindroom.chat/plugins/#decorator-fields) can declare `ai_service_tool=True` to opt a toolkit into the same policy.
Avatar generation also uses `ai_tool`, with tags from `ai_policy.tool_tags.avatar_generation`.
Tool tags apply by toolkit name across agents, not by action or URL, so check every endpoint the toolkit can use before labeling it.

## Instance Policy (`ai_policy`)

Omit `ai_policy` to leave the instance-wide policy off.
A destination passes a concrete allowlist if it carries at least one allowed tag.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `default` | `"any"` or list of tags | required | `"any"` is unrestricted, `[]` denies all, and `[tag, ...]` allows matching destinations |
| `purposes` | map of purpose to `"any"` or list of tags | `{}` | An entry **replaces** `default` for that purpose; it does not extend it |
| `tool_tags` | map of toolkit name to list of tags | `{}` | Labels toolkits; does not enable them or set a separate allowlist |

`default: any` requires at least one `purposes` or `tool_tags` entry.
The same destination can be allowed for one purpose and blocked for another.

| Purpose | What it covers | If blocked |
| --- | --- | --- |
| `chat` | Replies, including automatic and manual history compaction | A blocked reply model refuses the turn; a blocked compaction destination is not used |
| `routing` | Router model and ad hoc team-mode selection without a separate judgment backend | No suggestion from the router model; team-mode selection keeps its provisional mode |
| `judgment` | Decisions such as responder selection, participation, coalescing, contact checks, and trigger triage | The judge returns no decision; the feature follows its [own fallback](https://docs.mindroom.chat/configuration/judgments/#where-judgments-are-used) |
| `summary` | Thread summaries, room topics, and call notes | The blocked model does not generate a title, topic, or notes |
| `memory` | Extraction, file-memory auto-flush, knowledge graph and chunk context, and skill review | The model-backed work is skipped or fails without using the destination |
| `embedding` | Embedding text for memory and knowledge search and indexing | Operations requiring embeddings cannot use them; semantic file-memory search falls back to keywords |
| `rerank` | Reranking memory and knowledge candidates | Results keep their order without reranking |
| `speech` | STT, transcript cleanup, and call speech transport | STT refuses transcription, cleanup keeps the raw transcript, and blocked call profiles are unavailable |
| `ai_tool` | Declared AI-service toolkits and avatar generation | Blocked toolkits are not offered and attempts to invoke them are refused; avatar generation is blocked |

## Agent Trust Zones (`allow_ai_tags`)

Set `agents.<name>.allow_ai_tags` to a list of tags to restrict calls on behalf of that agent, even when the global `ai_policy` is omitted.
Omit it, set it to `null`, or use `"any"` to inherit; `[]` denies all governed AI calls in that zone.

A destination must have a tag in the **intersection** of the instance allowlist for that purpose, the agent's zone, and any active outer restriction.
An unrestricted rule adds no constraint; no nested scope can widen the result, except that another agent's subagent starts from its own zone.
For example, a `[local]` agent under `purposes.embedding: [zdr]` cannot use an embedder even if it carries both tags, because the allowlists have no tag in common.

- **Teams:** Configured and ad hoc teams use the intersection of all participating members' zones, including for coordinator calls, team-mode selection, and summaries.
  A member's copy of itself stays inside that intersection, but a member's subagent of another agent leaves it and runs under that agent's own zone.
- **Subagent zones:** A subagent of another agent uses that agent's zone, even if wider; a self-copy stays in the caller's zone.
  The zone governs AI destinations, not what the child can read.
- **What children can read:** Children get the caller's task and messages, not its conversation history.
  Ordinary standard-mode children recall their own and team memories when enabled; sandboxed children do not.
  Memory plugins may read room state through the calling turn's bot.
  When available, `matrix_message` reads as that bot (the outermost turn's bot for nested children), limited to history the human requester may see, or every joined human when the requester is not a person.
  It can read the starting room, rooms the bot and requester share where the child's agent admits the requester, and, when the requester is the agent's owner and that agent admits them, its contact rooms.
  `matrix_user` acts as the requester.
- **Files:** Supporting tools can use inbound attachments carried in the caller's tool context; workflow agent nodes do not inherit them automatically.
  Inbound attachments are never inlined automatically into the model request.
  The child does not inherit files the caller's turn registered if, under the live instance policy, its zone allows a tag for any purpose that the caller's run does not, even if no destination has that tag.
  A shared worker, shared workspace, or explicit [local directory mount](https://docs.mindroom.chat/tools/execution-and-coding/#local-directory-sandboxed-subagents) can still expose those files.
- **Containment:** `delegate_to` limits direct delegation only; children can delegate through their own lists.
  The [`workflow` tool](https://docs.mindroom.chat/tools/workflows/) can also run agents whose bots are in the run's room and that may answer the requester there.
  Check zones along delegation chains and which agents workflows can reach given room membership and requester access.
  Only the instance `ai_policy` caps governed AI calls for every agent.
- **Personal agents:** Set the zone on `personal_agents.<template>.agent` for every user's agent, or in `personal_agents.<template>.users.<user_id>` for one user's agent.
  A user's zone is intersected with the template's, so it can only narrow it, and `null` or `"any"` keeps the template's zone.
  Key each `users` override by the exact owner `user_id` recorded in `tracking/personal_agents.json` (normally the canonical Matrix ID, not an alias).
  The override applies to that owner's personal agent and any agents it creates.
  `mindroom config ai-policy` does not read that file, so it cannot flag an incorrect ID.
  It cannot be set through `self_config` or edits to a generated agent.
- **Inbound Matrix voice messages:** Before choosing a responder, MindRoom applies the instance policy and the intersection of the zones of all agents and teams available to the sender in the room.
  If `voice.stt` is blocked while voice is enabled, MindRoom does not download or process the audio and posts a Matrix notice where it can reply.
  If only `voice.intelligence.model` is blocked, MindRoom uses the raw transcript without model cleanup.

New, resumed, and detached work uses the live policy when it executes.
Changes to `ai_policy` or destination tags restart bots in active Matrix calls.

**Global policy only:** AI responder selection (both `router.model` with any applicable overrides and router judgments), call speech transport, composer dictation and text edits, Find anything search embeddings, avatar generation, human-to-human call transcripts (and their notes and thread titles), room topics, and shared background knowledge-base refreshes do not use an agent trust zone.
Automatic thread titles for an agent's own call transcript follow that agent's trust zone as well as the global `summary` policy.
In a `realtime` or `live` call, the speech-to-speech model receives the agent's prompt and follows the instance-wide `speech` policy, not the agent's zone.
Within calls, the agent's zone still applies to tool calls and MindRoom responder turns, including `cascaded` replies and `live` delegated turns.

## Auditing Offline (`mindroom config ai-policy`)

Run [`mindroom config ai-policy`](https://docs.mindroom.chat/cli/#config-ai-policy) to see the destinations MindRoom can identify from the config, even before enabling instance policy.
The audit makes no network calls and reads no credentials; it does not resolve live provider settings or load plugins.
It shows authored URLs as `scheme://host[:port]`, without credentials, paths, query strings, or fragments.

For Ollama embeddings, the audit shows `memory.embedder.config.host`, but a saved Ollama host or `OLLAMA_HOST` can take precedence at runtime.
Verify that any such override points to a local service, or clear it, before tagging the embedder `local`.

| Verdict | Meaning |
| --- | --- |
| `ALLOW` | The destination passes the applicable allowlist; this does not test service availability |
| `BLOCK` | An active primary destination is denied |
| `EXCLUDED` | A fallback is disallowed and excluded |
| `UNREACHED` | The fallback cannot be reached because the primary is blocked |

The audit warns about allowed tags that match no configured destination and, when policy is active, destination tags that no allowlist references.
Check these warnings for misspellings when rollout results differ from what you expected.
The **Ungoverned egress** section is informational: it lists known network and code tools, enabled MCP servers, and enabled plugins the audit cannot resolve.

| Flag | Effect |
| --- | --- |
| `--path`, `-p` | Use a specific config file instead of auto-detection |
| `--strict` | Exit `1` if the offline inventory contains any `BLOCK` row; excluded fallbacks and ungoverned egress do not fail this check |
| `--blocked-only` | Show only `BLOCK` and `EXCLUDED` destination rows |
| `--json` | Print the report as JSON |
| `--control-state-path` | Read persisted reactive trigger judgments from this control-state directory; relative paths resolve from the config directory |

The audit checks `reranker` and `voice.intelligence.model` against the instance policy only, not each agent's zone.
A mixed setup can pass `--strict` even if MindRoom skips cloud reranking for a restricted agent or uses the raw transcript for inbound voice in its room.
`--strict` does not list `allowed_subagent_models` for targets a caller can reach only through a workflow.

When policy is active, startup, hot reload, and `mindroom config validate` report non-blocking findings for blocked destinations and unused tags.
For runtime denials, look for the structured log event `ai_policy_blocked`, which names the site, purpose, destination, its tags, the allowed tags, the consequence, and any restricting scope.

## Scope & Boundaries

| Control | What it governs |
| --- | --- |
| `ai_policy` and `allow_ai_tags` | Which tagged destinations MindRoom may use at its AI call sites; does not intercept arbitrary requests from shells, browsers, MCP servers, or unmarked plugins |
| [Agent Keys (`egress_broker`)](https://docs.mindroom.chat/deployment/egress-broker/) | Which matching worker requests get a credential injected, without giving the worker the secret; not a general traffic allowlist |
| [Approved Egress](https://docs.mindroom.chat/deployment/approved-egress/) and OS firewalls | Where network traffic can go; Approved Egress controls dedicated Kubernetes worker HTTP traffic through a hostname allowlist and approved grants |

Trust zones govern execution, not data isolation or taint tracking.
Saved Matrix history, memory files, job results, and workflow reports are not labeled or filtered by zone.
Another authorized agent that reads them uses its own live zone, not the zone of the agent that wrote them.
A separate Matrix room with its own access controls limits who can see the room and its messages, but an agent's memory is not partitioned by room.
For strict data isolation, use separate MindRoom instances or keep agents, teams, and memory stores separate on each side of the boundary.
