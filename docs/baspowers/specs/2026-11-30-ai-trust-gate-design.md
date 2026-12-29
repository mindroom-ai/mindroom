# Tagged AI Destinations & Outbound Policy Gate (PR 1 Design)

- **Date:** 2026-11-30
- **Branch:** `feat/ai-trust-gate`
- **Original size estimate:** ~670–830 net production LOC (~34–36 Python files + `tach.toml`), ~600–750 test LOC
- **Landed PR 1 scope:** Roughly 1,900 net lines across 100 backend source files and 4,000 net test lines, plus dashboard tag editing and schema updates, operator docs, and Tach changes.
  In addition to the original gates and audit, PR 1 covers provider setup and credential probes, worker protocol v16 with per-call policy rather than startup projection, and the retained-handle and reload paths in §5.3.
  §6 defines the follow-up execution-only per-agent trust zones.

## 1. Goal, Threat Model & Scope

Give MindRoom operators explicit, declarative, fail-closed control over which configured AI endpoints MindRoom may send data to, plus an offline audit view showing every outbound AI call site in a deployment.

### Honest boundary (read first)
- **`ai_policy` is a misconfiguration guard for MindRoom's AI call sites — not a data-exfiltration firewall.** It refuses unapproved configured destinations at MindRoom's LLM, embedding, rerank, judgment, speech, call, and AI-service toolkit gates, subject to the reload boundary in §5.3.
- **How it relates to `egress_broker`:** `egress_broker` is a credential-injecting TLS proxy for isolated worker shells (it keeps API secrets out of worker code and tunnels unmatched hosts blind). `ai_policy` governs MindRoom's in-process AI destinations and AI-service toolkits. Hard air-gapped or multi-room exfiltration guarantees against `shell`, `browser`, MCP servers, or custom plugins require an OS/network egress allowlist and/or a dedicated MindRoom instance.

### Design principles
- **Explicit operator trust model:** Nothing is trusted by default — neither hosted cloud APIs nor local loopback endpoints. Every configured AI destination starts with `tags: []` and is only permitted when its tags match `ai_policy`.
- **Positive tag allowlist, fail-closed by default when enabled:** Omitting `ai_policy` leaves policy off (zero breaking change for existing configs). When `ai_policy` is present, `default` is required and anything not matched is denied.
- **Gate at the 6 outbound choke points, not per room:** Zero mutable Matrix room state machines, zero cross-room Mandatory Access Control (MAC) taint-tracking, and zero coupling to Matrix tools, triggers, room-tree, or shared-store history cutoffs.

### Roadmap split
- **PR 1 (this spec):** Destination `tags` on every configured AI endpoint, instance-wide `ai_policy` (`default`, `purposes`, `tool_tags`), fail-closed enforcement at all 6 outbound choke points, startup/`config validate` warnings, and offline `mindroom config ai-policy` audit CLI (including provider/host and ungoverned egress inventory).
- **PR 2:** Agent trust zones (`AgentConfig.allow_ai_tags`), scoped to execution as defined in §6.
- **Out of scope for PR 1:** Changing `thread_summary` model-selection precedence to respect `room_models`. Today `resolve_thread_summary_model_name()` checks `room_thread_summary_models` → `defaults.thread_summary_model` → `"default"`; making `room_models` override `defaults.thread_summary_model` would silently displace an intentional `local-fast` summary model with a cloud coding model. PR 1 strictly audits and gates what MindRoom already selects.

---

## 2. Configuration Schema

### 2.1 Tag type (`AITags`)
Defined in leaf module `src/mindroom/config/ai_policy.py`:
- Type: `list[str]` (YAML-safe for `yaml_io.safe_dump`).
- Validation: each entry is stripped and must match `^[a-z0-9][a-z0-9._-]{0,63}$` (lowercase slugs such as `local`, `zdr`, `eu-zdr`, `self-hosted`).
- Rejects blanks, whitespace, uppercase characters, wildcards, duplicate entries, and the reserved keyword `"any"` (catches `default: [any]` at load time).

### 2.2 Destination `tags` fields
Every configured outbound AI destination gains `tags: AITags = Field(default_factory=list)`:

| Destination | Config Model | File | Notes |
|---|---|---|---|
| Language models (`models.<name>`) | `ModelConfig` | `src/mindroom/config/models.py` | `name@level` variants inherit the base model's `tags` via `at_level()` `model_copy`. Each fallback in `fallbacks` uses its own `tags`. |
| Semantic embedder (`memory.embedder`) | `_MemoryEmbedderConfig` | `src/mindroom/config/memory.py` | Sibling of `provider`/`config` so it works across all embedder providers without touching `_EMBEDDER_FIELDS_BY_PROVIDER` or persisted vector index signatures. |
| Mem0 extraction LLM (`memory.llm`) | `_MemoryLLMConfig` | `src/mindroom/config/memory.py` | Sibling of `provider`/`config`. When `memory.backend == "mem0"` and `memory.llm is None`, the implicit Ollama default has `tags = []` (never implicitly trusted). |
| Reranker (`reranker`) | `KnowledgeRerankerConfig` & `_ProbabilityBackendConfig` | `src/mindroom/config/knowledge.py`, `src/mindroom/config/judgment.py` | `_TypeSafeRerankerConfig` and `_OpenAIDecisionsRerankerConfig` subclass `_ProbabilityBackendConfig`, so all 5 reranker variants inherit `tags`. |
| Probability judgments (`judgments.<alias>`) | `_ProbabilityBackendConfig` | `src/mindroom/config/judgment.py` | `LLMJudgmentConfig` has **no** `tags` field — it references `models.<alias>` and inherits that model's `tags` (prevents an alias from laundering a blocked model). |
| Voice STT & Cascaded Call STT/TTS | `SpeechServiceConfig` | `src/mindroom/config/voice.py` | Single field covers `voice.stt` (`VoiceSTTConfig`), `calls.profiles.<name>.stt`, and `calls.profiles.<name>.tts`. |
| Realtime & Live Call Profiles | `RealtimeCallProfile`, `LiveCallProfile` | `src/mindroom/config/calls.py` | Not on `CascadedCallProfile` (its `stt`, `tts`, and `model` already carry/inherit tags). |

A tag is an operator attestation of a configured destination (covering whatever endpoint that route reaches, including env/dashboard base URLs and provider-side routing), not a hostname firewall.

### 2.3 Root `ai_policy` block (`Config.ai_policy`)

Nine purposes (merging `compaction` into `chat` — see §3):

```python
AIPurpose = Literal[
    "chat",       # Agent/team turns AND history compaction (native, fork, idle, manual)
    "routing",    # Router LLM & ad-hoc team-mode formation LLM
    "judgment",   # Probability judgments & LLM judgments
    "summary",    # Thread summaries, room topics, call transcript notes
    "memory",     # Mem0 LLM, file-memory auto-flush, knowledge graph, chunk context, skill learning
    "embedding",  # Knowledge bases, file-memory semantic search, Mem0 embedder, graph embedder, health probe
    "rerank",     # Cohere, SentenceTransformers, Vertex AI, TypeSafe & OpenAI Decisions rerankers
    "speech",     # Voice STT, dictation, call transcript STT, call TTS/realtime/live, voice.intelligence LLM
    "ai_tool",    # External AI-service toolkits (and CLI avatar generation)
]

AITagAllowlist = Literal["any"] | AITags

class AIPolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default: AITagAllowlist = Field(
        description="Default allowed destination tags for every AI purpose ('any' = unrestricted, [] = deny all)",
    )
    purposes: dict[AIPurpose, AITagAllowlist] = Field(
        default_factory=dict,
        description="Per-purpose allowed tag lists; each entry replaces default for that purpose",
    )
    tool_tags: dict[str, AITags] = Field(
        default_factory=dict,
        description="Explicit operator trust tags for AI-service toolkits, keyed by canonical tool name",
    )
```

On root `Config`:
- `ai_policy: AIPolicyConfig | None = Field(default=None, ...)`
- **Validation guardrails:**
  - `ai_policy: None` (omitted) = policy off (unrestricted).
  - When `ai_policy` is present, `default` is **required** (so omitting `default` can never silently fail open, and `ai_policy: {}` is rejected).
  - `default: any` requires at least one `purposes` or `tool_tags` entry.
  - `tool_tags` keys are canonicalized via `canonical_tool_name()` and reject duplicates after canonicalization.

### 2.4 Evaluation semantics (pure set intersection lattice)

In `src/mindroom/ai_policy.py` (leaf module depending only on `mindroom.config.ai_policy` and `mindroom.logging_config`):

```python
def allowed_tags(policy: AIPolicyConfig | None, purpose: AIPurpose) -> frozenset[str] | None:
    """Return allowed tag set for purpose, or None when unrestricted."""
    entry = "any" if policy is None else policy.purposes.get(purpose, policy.default)
    return None if entry == "any" else frozenset(entry)
```

- A destination with `dest_tags` is permitted iff `allowed is None or bool(frozenset(dest_tags) & allowed)`.
- `allowed == frozenset()` (`[]`) denies every destination, tagged or untagged (kill switch or disabled purpose).
- **Typo & replacement guardrails:**
  - If a destination is blocked on purpose `p` while carrying a tag present in `policy.default` that was omitted from `policy.purposes[p]`, `AIPolicyError` and audit output append a 1-line hint: `purposes.<p> replaces default; include '<tag>' to allow both`.
  - `mindroom config validate`, startup/reload warnings, and `mindroom config ai-policy` warn on any tag referenced in `ai_policy` that zero configured destinations carry (catches `lcoal` / `zrd` typos) and any destination tag never referenced by `ai_policy`.

### 2.5 Concrete YAML examples across all operator workflows

```yaml
# Workflow A: Local only (2 lines)
ai_policy:
  default: [local]

# Workflow B: Local everywhere; ZDR cloud for chat, judgment, rerank (5 lines)
ai_policy:
  default: [local]
  purposes:
    chat: [local, zdr]
    judgment: [local, zdr]
    rerank: [local, zdr]
  tool_tags:
    matrix_voice_message: [local]

# Workflow D: Incremental rollout — lock down embedding & speech to local, keep rest open
ai_policy:
  default: any
  purposes:
    embedding: [local]
    speech: [local]

# Negative exception (local + ZDR everywhere except speech) & disabling AI tools:
ai_policy:
  default: [local, zdr]
  purposes:
    speech: [local]
    ai_tool: []

# Emergency kill switch (blocks newly acquired outbound AI destinations after reload):
ai_policy:
  default: []
```

---

## 3. Purpose Mapping & Why `compaction` Merges into `chat`

`compaction` is merged into **`chat`** because:
1. `compaction.model` defaults to the active reply model (`src/mindroom/history/policy.py:56`).
2. Native provider compaction runs *inside* the reply request (`history/native.py`), cache-warm fork compaction runs on the reply provider (`history/summarizer.py`), and idle compaction (`fork_only=True`) runs exclusively on the active reply model. Separating `compaction` from `chat` would silently bypass a stricter compaction rule on native compaction or trigger delayed silent truncation after ~20 turns (`history/runtime.py:725`).
3. Compaction processes the exact same conversation history already sent on every `chat` turn. A dedicated `compaction.model` and its configured model fallbacks use the same `chat` policy and appear in the audit. Each summary dispatch is pinned to one route.

`build_model_provider(config, runtime_paths, model_name="default", *, execution_identity=None, purpose: AIPurpose = "chat")` stays 100% backwards-compatible for `mindroom.plugin_api.build_model_provider` callers.

| Purpose | Call sites |
|---|---|
| `chat` (default) | `agents.py`, `ai.py`, `teams/members.py`, `history/summarizer.py`, `response_runner.py`, `orchestration/idle_compaction_runtime.py`, `plugin_api` |
| `routing` | `routing.py`, `teams/formation.py` |
| `judgment` | `judgment/llm.py` |
| `summary` | `thread_summary/generation.py`, `topic_generator.py`, `call_transcripts/notes.py` |
| `memory` | `memory/auto_flush.py`, `knowledge_graph/clients.py`, `knowledge/chunk_context.py`, `skill_learning/reviewer.py` |
| `speech` | `voice/handler.py` (`_process_transcription` transcript normalization) |

Two subtle call sites handled explicitly:
1. **`model_token_counter` (`providers/registry.py`)**: selects an encoder or estimate without constructing a provider or resolving its credentials, even for a blocked model. A tokenizer may download its public vocabulary on first use; it does not send the input text.
2. **`skill_learning/reviewer.py::_fork`**: forks `captured.model` (built under `purpose="chat"`). Before returning a fork, check `is_model_allowed(config, captured.model_name, purpose="memory")`; if `memory` disallows it, skip the fork so review goes through the `memory`-gated builder instead.

---

## 4. The 6 Outbound Choke Points & Uniform Violation Behavior

### Exception & diagnostic contract
- **`AIPolicyError(RuntimeError)`** in `src/mindroom/ai_policy.py` with structured fields (`purpose`, `destination`, `destination_tags`, `allowed_tags`, `hint`).
- **Intentionally NOT a `ProviderError` subclass:** none of `retrying_stream`, `guidance_retry_stream`, `media_fallback_stream`, `connectivity_retry_stream`, or `fallback_stream` catch it, so a blocked primary **never retries**, **never fetches remote media**, **never cools down routes**, and **never silently substitutes** an outage fallback.
- Formatted cleanly in `src/mindroom/error_handling.py` (`describe_reply_error`): non-retryable `"Blocked by AI policy"` naming destination, purpose, accepted tags, and optional replacement hint.
- **Uniform observability:** every block across all 6 choke points logs one structured `ai_policy_blocked` event (rate-limited per `(site, purpose, destination)` per config reload) with `site`, `purpose`, `destination`, `destination_tags`, `allowed_tags`, and `consequence`.

### Choke point summary

| # | Boundary & Files | Gate Mechanics | Violation Behavior |
|---|---|---|---|
| **1** | **LLM Pipeline**<br>`providers/registry.py`<br>`error_handling.py`<br>`skill_learning/reviewer.py`<br>8×1L `purpose=` callers | 1. **Build-time check** in `_build_single_provider` *before* `configured_model()` / `_build_adapter()` (prevents credential reads, SDK init, and `claude_code`/`github_copilot` optional dep installs).<br>2. **Fallback filtering:** `allow_fallback` combines the bound config’s AI policy and the route’s budget check, skipping disallowed fallbacks before `member.build()` runs.<br>3. `budgets.fallback_model`, `cold_cache.cheap_model`, and `run_subagent(model=...)` flow through `build_model_provider`. Compaction builds `compaction.model` and its fallback routes individually through `build_single_model_provider`, which enforces the same policy gate without attaching fallback chains. | **Fail-closed (`AIPolicyError`).** Visible error in chat for replies; callers already designed to degrade (`voice._process_transcription` → raw transcript, `teams.formation` → fallback mode, `topic_generator` → `None`, `judgment/llm.py` → abstention) catch it cleanly. |
| **2** | **Embeddings & Mem0**<br>`embeddings/factory.py`<br>`embeddings/embedder_health.py`<br>`memory/config.py` | 1. `create_configured_embedder` enforces `memory.embedder.tags` under `purpose="embedding"` before credential/SDK initialization.<br>2. `embedder_client_signature()` includes `sorted(config.memory.embedder.tags)` and the `embedding` allowlist — invalidates cached runtime read handles on policy/tag hot-reload with **zero re-embedding**.<br>3. `handle_embedder_config_reload` re-probes on embedding policy or tag changes.<br>4. `create_memory_instance` (`memory/config.py`) gates `memory.embedder.tags` (`embedding`) before dependency setup and checks `memory.llm.tags` (`memory`) only for extraction. A missing `memory.llm` is untagged; non-extraction operations do not initialize its LLM client. | **Fail-closed (`AIPolicyError`).** `probe_embedder` reports the policy block without sending a probe request. |
| **3** | **Reranker**<br>`knowledge/rerank.py`<br>`knowledge/utils.py`<br>`knowledge/retrieval.py`<br>`judgment/rerank.py` | `configured_reranker(config, runtime_paths)` passes `config.ai_policy` into `_DeferredReranker` → `build_reranker(..., ai_policy=...)`. Checks `reranker_cfg.tags` under `purpose="rerank"` *before* `_rerank_thread.submit`, `sentence_transformers` install, Google ADC refresh, or `create_judgment_reranker`. | `build_reranker` raises `AIPolicyError`; `retrieve()` catches it cleanly (rate-limited `ai_policy_blocked`, no traceback) and keeps hybrid BM25+vector order. |
| **4** | **Judgments**<br>`judgment/evaluator.py`<br>`judgment/answers.py` | Checks probability backends (`typesafe`, `openai_decisions`) when binding the judgment evaluator under `purpose="judgment"`; the reranker builder checks `purpose="rerank"` before binding its batch evaluator. Catches `AIPolicyError` from `LLMJudgmentConfig` → `JudgmentResult(decision=None, failure="policy_blocked")`. Adds `"policy_blocked"` to `JudgmentFailure`. | **Graceful abstention** (`decision=None`, `failure="policy_blocked"`), matching every judgment consumer's safe-fallback contract. |
| **5** | **Speech & Calls**<br>`voice/handler.py`<br>`voice/readiness.py`<br>`voice/ingress.py`<br>`api/dictation.py`<br>`matrix_rtc/{call_backends,call_manager}.py` | 1. Check `config.voice.stt.tags` under `purpose="speech"` *before* `_voice_normalization_cache` lookup, audio download, key reads, or `httpx.AsyncClient` creation (never cache policy-blocked outcomes). Covers Matrix voice messages, composer dictation, and call transcripts.<br>2. **Close the `voice/readiness.py` raw-audio bypass & surface visible notice:** when `voice.stt` is blocked by policy, `VoiceReadiness._normalize` propagates a policy-blocked outcome instead of falling through to `prepare_raw_voice_fallback_event` (which would forward raw audio to the chat model). `VoiceIngress` skips enqueuing an empty turn and posts one deduplicated user-visible notice (via `journal.claim_room_event`, respecting `send_refused(room_id)`): *"Audio wasn't processed because `voice.stt` is blocked by AI policy (`speech`)."* `api/dictation.py` returns a clear policy-blocked refusal.<br>3. `resolve_voice_backend(..., ai_policy=config.ai_policy)` checks `RealtimeCallProfile.tags` / `LiveCallProfile.tags` or both `CascadedCallProfile.{stt,tts}.tags` under `purpose="speech"` before credential lookup; `call_manager.py` passes `ai_policy` at both probe & join sites. | **Fail-closed unavailability + visible user notice on dropped voice input / dictation; `config_skip` before SFU/OpenAI connect on calls.** |
| **6** | **AI-Service Tools**<br>`tool_system/{declarations,registration,agent_tools,metadata,tool_hooks}.py`<br>`config/worker_projection.py`<br>`avatar_generation.py`<br>`cli/doctor.py` | 1. Add `ai_service_tool: bool = False` to `ToolMetadata` and `register_tool_with_metadata` (for plugins; omitted from `tools_metadata.json` export), backed by centralized `_BUILTIN_AI_SERVICE_TOOLS: frozenset[str]` in `tool_system/declarations.py` covering 20 external AI/hybrid toolkits:<br>• Direct AI / hosted-memory APIs (12): `openai`, `gemini`, `groq`, `cartesia`, `eleven_labs`, `fal`, `replicate`, `modelslabs`, `lumalabs`, `claude_agent`, `mem0`, `zep`.<br>• Hybrid AI search/extract/speech (8): `matrix_voice_message`, `agentql`, `scrapegraph`, `tavily`, `linkup`, `exa`, `jina`, `firecrawl`.<br>*(Non-AI tools like `shell`, `browser`, `duckduckgo`, `serper`, `website`, MCP servers, and internal tools already gated by Choke Points 1–3 are `False` and surfaced under "Ungoverned egress" in the audit.)*<br>2. Filter blocked AI tools in `AgentTools` (`agent_tools.py`) so agents never see or spend prompt tokens on them.<br>3. Enforce in `get_tool_by_name` (`metadata.py`) *before* `ensure_tool_deps` / SDK import / client init, **and** at invocation time in `tool_hooks.py::_execute_bridge` using `registered_toolkit` and live runtime policy when available (otherwise the resolved tool context’s config). Forward `ai_policy` in `worker_projection.py`.<br>4. Gate `avatar_generation.py` under `purpose="ai_tool"` (`tool_tags.get("avatar_generation", ())`) and skip blocked inference probes in `cli/doctor.py`. | **Omitted from `AgentTools`; fail-closed `AIPolicyError` on direct construction, worker execution, or retained-handle invocation.** |

---

## 5. Validation, Hot-Reload & Offline Audit CLI

### 5.1 Config validation vs runtime enforcement
- **Config load (`Config.model_validate`):** rejects syntax/schema errors only (invalid/duplicate tags, reserved `"any"` inside a tag list, missing `default` when `ai_policy` is present, accidental no-op `default: any` with empty `purposes` and `tool_tags`, unknown purpose keys, duplicate canonical `tool_tags`). Never rejects a valid mixed config with blocked destinations — so flipping `ai_policy: { default: [] }` as an emergency kill switch always reloads cleanly.
- **`mindroom config validate` & startup/reload (`orchestration/config_warnings.py`):**
  - Warns on enabled call sites whose primary destination is blocked.
  - Reports excluded disallowed fallbacks (when the primary is allowed) as informational, not a broken deployment.
  - Warns on tags referenced in `ai_policy` matching zero destinations and destination tags never referenced by `ai_policy`.
- **CI / NixOS strict check:** `mindroom config ai-policy --strict` exits `1` if any active primary call site is `BLOCK` (ungoverned egress entries and excluded fallbacks do not fail `--strict`).

### 5.2 Offline audit CLI: `mindroom config ai-policy`
- Command under `config_app` (`rich_help_panel="Inspect"`), options: `--path/-p`, `--json`, `--strict`, `--blocked-only`.
- Backed by `src/mindroom/ai_policy_audit.py` (shared with `orchestration/config_warnings.py`, reusing runtime config resolvers so it stays in sync with runtime selection).
- **Runs even when `ai_policy` is omitted** (Goal C: inventories destinations and evaluates any configured agent zones so operators can inspect their deployment before setting global policy).
- **Strictly offline & secret-free:** resolves no credentials, constructs no SDK clients, contacts no endpoints, and strips userinfo/path/query when formatting configured endpoint hosts (`scheme://host[:port]` or `<provider default>`).
- **Views rendered:**
  1. **Policy summary:** both directions — per-purpose accepted tags (`chat: [local, zdr]`, …) and per-tag granted purposes (`zdr: [chat, judgment, rerank]`, …), plus any unused-tag warnings.
  2. **Active AI destinations table:** `Site | Purpose | Destination | Provider / Host | Tags | Accepted | Verdict` (with explicit rows for `agents.*`, `teams.*`, `room_models.*`, `room_thread_summary_models.*`, `budgets.fallback_model`, `router.model`, active judgments, `defaults.thread_summary_model`, `defaults/agents.*.compaction.model` and its model fallback chain, `calls.transcripts.notes_model`, `memory.embedder`, `memory.llm` including implicit Ollama, `memory.auto_flush`, `knowledge_graph.model`, `knowledge_bases.*.chunk_context_model`, `skill_learning.model`, `reranker`, `voice.stt`, `voice.intelligence.model`, active `calls.agents` profiles, fallback chains, and pre-filter enabled `ai_service_tool`s).
  3. **Ungoverned egress section:** informational list of configured `mcp_servers`, enabled non-AI network/code tools (`shell`, `browser`, `website`, `serper`, `duckduckgo`, etc.), and loaded plugins, with a 1-line note clarifying that `ai_policy` covers MindRoom AI destinations while `egress_broker` / OS firewalls govern general shell/network egress.

### 5.3 Reload boundary
- New turns and call sessions use the published config.
  Providers and their fallback chains check their bound config, and retained probability judgment evaluators are not revalidated against live policy on each evaluation.
- Where live config is available, the tool bridge rechecks AI-service tools at invocation, retained memory tools apply live trust rules without changing stores or destinations, deferred rerankers recheck before scoring, and retained knowledge readers recheck immediately before embedding each search query.
  Under a tag allowlist, a retained destination can rely only on tags it still shares with the live destination and only while the compared settings still match; retagging a replacement does not authorize sending to the old one.
  Without live config, the bridge, memory tools, and deferred rerankers use their captured config, and the knowledge reader relies on the policy check at embedder construction.
- `memory(add)` checks again after the similar-memory lookup and before storing, because the lookup can yield across a reload.
  A memory auto-flush pass leaves the rest of the pass for the new config and checks for supersession after awaited lookups before starting extraction.
- Subsequent knowledge reader acquisitions replace cached clients when embedding policy or destination tags change without invalidating stored vectors.
  The live check in retained knowledge search is not a general live check in every embedder call or SDK retry.
- Before spawning a queued knowledge refresh, the scheduler compares its captured AI settings with the published config when policy is active in either generation and refuses work whose relevant settings changed.
  Already spawned refresh subprocesses keep the snapshot they started with.
- Changes to `ai_policy` or destination tags restart bots in active Matrix calls, and retiring call managers skip teardown Mem0 extraction when the incoming policy denies the retained extraction model or embedder.
  Reload is not a synchronous kill switch for other in-flight requests, active voice sessions, or tool or worker calls that already passed their policy check.

---

## 6. Agent Trust Zones (`AgentConfig.allow_ai_tags`)

`AgentConfig.allow_ai_tags` governs where MindRoom-governed AI requests on behalf of this execution may go, evaluated against live config.
A destination needs at least one tag in the intersection of the instance's allowlist for that purpose, the executing agent's allowlist, and any active in-process restriction.
For a configured or ad hoc team, use the intersection of all participating members' allowlists for every member, the coordinator, mode selection, and team summaries.
A subagent of another agent uses that agent's live allowlist under the instance policy, replacing the caller's and any active parent or team scope.
A retained workflow branch of another agent pinned under a caller with `allow_ai_tags` set (even to `"any"`) is refused after this change and must be started afresh because the old pin recorded the caller's value.
No taint follows data across turns, so the caller's allowlist was no boundary for what it hands over in the task, and intersecting with it only blocked delegation to a wider zone.
A copy of the caller (or an unknown target) keeps the active scope intersected with the caller's allowlist.
The model request omits the caller's conversation history; ordinary standard-mode children recall their own and team memories when enabled, but sandboxed children do not.
The child's tools can use inbound attachments only if they support them and the caller's tool context carries them; workflow agent nodes do not inherit them automatically.
Inbound attachments are never inlined automatically into the model request.
When available, `matrix_message` reads threads in authorized rooms as the calling turn's bot (the outermost turn's bot for nested children), limited to history the human requester may see, or every joined human when the requester is not a person.
The child does not inherit files the caller's turn registered if its zone allows a tag for a purpose that the caller's run does not under the live instance policy, but this does not limit filesystem access on a shared worker.
`null` and `"any"` inherit; `[]` denies all AI destinations, even without a global `ai_policy`.
Only the instance policy caps governed AI calls for every agent.
Operators must check agents reachable through each `delegate_to` in the chain and through `workflow`, which can run an agent outside `delegate_to` if its bot is in the run's room and the agent may answer the requester there.
Detached workflows and scripts use their executing identity's live scope, and approval continuations use the live scope of the entity and recorded team members.
Worker requests receive the effective intersection in their config snapshot, not a saved tag ancestry.

**Out of scope:** No cross-turn data taint tracking: an authorized agent reading Matrix history or a completed job or workflow report uses its own live policy.
For strict data isolation, use a separate room or instance.
There are no frozen ancestry fields, SQLite or JSON migrations, job-disclosure redaction, journal batch pinning, run-history ceilings, or history replay filters.
Zones do not coalesce or cool down shared knowledge refreshes or introduce memory auto-flush backoff loops.
Call speech transport, router judgments, voice-message STT and voice intelligence, call-transcript notes, room topics, and shared background knowledge-base refreshes use only global `ai_policy`.
Agent turns and tools inside a call still use the agent's zone.

---

## 7. Original Verification & Zero-Request Canary Plan (~600–750 test LOC)

Two focused test files matching the ~1:1 test:prod target:

1. **`tests/test_ai_policy.py` (~280–340 LOC):**
   - Tag slug validation, reserved `"any"` rejection, required `default` when `ai_policy` present, accidental no-op `default: any` rejection, canonicalized `tool_tags`, `tags` on all 6 destination models + `name@level` inheritance.
   - All 5 policy workflows: off (`None`), local-only (`default: [local]`), mixed (`default: [local]` + `purposes`), Goal D (`default: any` + `purposes`), negative exceptions & `[]` kill switch; replacement hint when a `default` tag is omitted from `purposes.<p>`; unused-tag warnings.
   - Offline audit tests (with and without `ai_policy`): all active sites, provider + sanitized host (asserting zero secrets/userinfo/query), fallback breakdown, ungoverned egress section, `--json` schema, `--strict` exit codes (`0` vs `1`), `config validate` warnings, and `worker_projection` forwarding `ai_policy`.
2. **`tests/test_ai_policy_enforcement.py` (~320–410 LOC) — Zero-Request Canary:**
   - Shared `forbid_outbound_network` fixture counting and failing any call to `httpx.Client.send`, `httpx.AsyncClient.send`, `httpx2.Client.send`, `httpx2.AsyncClient.send`, `socket.create_connection`, and `ensure_optional_deps`, with seeded fake credentials (so missing-key paths cannot mask a broken gate), counter asserted outside any `try/except`, plus a permitted control proving the spy fires when allowed.
   - Verifies zero outbound requests across all 6 choke points:
     1. LLM: blocked primary (`AIPolicyError`, no retry, no failover, replacement hint), build refusal before client construction or `remote_media_stream`, allowed primary failing over past a blocked fallback to a permitted fallback, blocked `budgets.fallback_model` & `compaction.model`, `skill_learning._fork` skipping stricter `memory` reuse, permitted `model_token_counter`.
     2. Embeddings & Mem0: `create_configured_embedder`, `probe_embedder`, `embedder_client_signature` invalidation on policy reload (with persisted index signature unchanged), `create_memory_instance` (blocked embedder and blocked/implicit `memory.llm`).
     3. Reranker: `build_reranker` (all 5 providers) + `retrieve()` keeping hybrid order without traceback.
     4. Judgments: probability (`typesafe`, `openai_decisions`) and `llm` judgment abstaining cleanly (`None` / `failure="policy_blocked"`).
     5. Speech & Calls: `resolve_stt_connection`, `transcribe_speech`, dictation refusal, **`VoiceReadiness` + `VoiceIngress` suppressing raw-audio fallback and posting one deduplicated user-visible notice**, `_process_transcription` falling back to raw transcript, `resolve_voice_backend` for `realtime`, `live`, and `cascaded` STT/TTS.
     6. AI-service tools: `AgentTools` hiding untagged AI tools while keeping non-AI and tagged tools, `get_tool_by_name` raising `AIPolicyError` before `ensure_tool_deps`, `tool_hooks._execute_bridge` blocking a retained tool handle after policy tightening, `avatar_generation` blocked when policy active.

---

## 8. Original File-by-File Net Prod LOC Budget

| Area | Files | Est. Net Prod LOC |
|---|---|---:|
| Config schema (`src/mindroom/config/ai_policy.py`) | 1 new | 70–85 |
| Runtime policy gate (`src/mindroom/ai_policy.py`) | 1 new | 85–100 |
| Offline audit engine (`src/mindroom/ai_policy_audit.py`) | 1 new | 190–230 |
| Config `tags` / `ai_policy` / `worker_projection` (`config/{models,memory,judgment,knowledge,voice,calls,main,worker_projection}.py`) | 8 | 25–30 |
| Choke Point 1: `providers/registry.py`, `error_handling.py`, `skill_learning/reviewer.py` + 8×1L `purpose=` args | 3 + 8×1L | 45–55 |
| Choke Point 2: `embeddings/factory.py`, `embeddings/embedder_health.py`, `memory/config.py` | 3 | 35–45 |
| Choke Point 3 & 4: `knowledge/{rerank,utils,retrieval}.py`, `judgment/{rerank,evaluator,answers}.py` | 6 | 40–50 |
| Choke Point 5: `voice/{handler,readiness,ingress}.py`, `api/dictation.py`, `matrix_rtc/{call_backends,call_manager}.py` | 6 | 55–75 |
| Choke Point 6: `tool_system/{declarations,registration,agent_tools,metadata,tool_hooks}.py`, `avatar_generation.py`, `cli/doctor.py` | 7 | 50–65 |
| CLI & warnings: `cli/config.py`, `orchestration/config_warnings.py` | 2 | 75–95 |
| **Total net prod LOC** | **~36 Python files** *(incl. 8×1L caller args)* **+ `tach.toml`** | **~670–830 LOC** |

### Module dependency boundaries (`tach.toml`)
- `mindroom.config.ai_policy` → `depends_on = ["mindroom.config.tool_aliases"]`
- `mindroom.ai_policy` → `depends_on = ["mindroom.config.ai_policy", "mindroom.logging_config"]` (leaf; no import of `mindroom.config.main`, zero cycles)
- `mindroom.ai_policy_audit` inventories config and tool declarations without constructing providers or loading plugins. Its direct imports are tracked in `tach.toml`.
